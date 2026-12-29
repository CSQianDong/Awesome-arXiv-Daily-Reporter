# Reelvolve: Recursively Self-Evolving Code-Video Agents 

**Authors**: Merrick Lei, Yujia Zhang, Longbin Ji, Kaifei Wang, Xiaodi Li, Le Wang, Quande Liu, Xi Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.45391)  

**Abstract**: Code-video agents use 3D programs to stage scenes and render proxy videos that guide video foundation models. However, collaboration between code and video models still faces the dual challenges of under-following and over-following. The generated video may deviate from the interaction timing specified in code while faithfully reproducing the proxy video's crude appearance. This makes it difficult to handcraft a general strategy for deciding what code should explicitly control, to what extent, and how to convey these constraints to the video model. Thus, we propose Reelvolve, a framework for recursively self-evolving code-video agents. Reelvolve extends the role of code from expressing creative intent for individual scenes to supporting controlled experiments on video generation and encoding evolvable production strategies shared across tasks. This allows the division of control between code and the video model to evolve with experience. Within a hierarchical program evolution space, the agent uses evidence from its own experiments to choose the granularity of its revisions. It can refine behavioral instructions, develop reusable tools, or restructure workflows to jointly improve scene construction and video conditioning. Through dual inheritance of programs and knowledge, Reelvolve preserves both validated production capabilities and insights gained during exploration. We further introduce CVRSI-Bench to evaluate recursive self-improvement in code-video agents. Experiments show that Reelvolve improves both spatiotemporal control and video quality through evolution. Its overall score exceeds that of the initial agent by 7.1% with MiniMax H3 and 6.0% with Seedance 2.5. Project page: this https URL 

---
# Q-PAIR: Questions as Predictions for Acquiring and Integrating Relational Evidence in Symbolic World Models 

**Authors**: Aniruddha Chattopadhyay, Ashraf Abdul-Muumin, Kaushik Roy  

**Link**: [PDF](https://arxiv.org/pdf/2612.45303)  

**Abstract**: In multi-hop question answering, an agent must combine facts from different passages to answer a user's question. As the agent builds a world model from these passages, its predictions can influence which facts it records. Greater agreement between predictions and recorded facts may therefore reflect better anticipation or more selective evidence acquisition. We introduce Q-PAIR, a framework for learning symbolic world models from successive documents. As a language model builds a knowledge graph, it generates its own open questions about missing information. Each open question predicts that a later passage will supply that information. In Q-PAIR, these questions guide evidence acquisition by identifying which facts to record from later passages. To answer new questions, the model integrates evidence across passages by linking facts that share an entity. The model reads the same 609 news articles twice in publication order, building one graph without access to earlier facts and open questions and another with both. In the first graph, later entries answer the model's questions 2.9 points more often than plausible alternatives about the same entities. In the second, this gap is 7.9 points. Evaluating both sets of questions against the first graph, we find no clear improvement in prediction. This pattern suggests that prior context helps the model identify and record relevant facts. On MuSiQue and 2WikiMultiHopQA, indexing facts by the questions they answer improves accuracy on independently written multi-hop questions. We group similar relations into 12 graph views. When shared entities link the supporting passages, following those entities across views yields more accurate answers than searching each view separately. Together, these findings show how a symbolic world model can use its own questions to guide learning and combine evidence across documents to answer users' questions. 

---
# The Cost of Autonomy for AI Agents with Hidden Errors 

**Authors**: Kavya Saluja, Ehsan Aghazadeh, Hossein Pishro-Nik  

**Link**: [PDF](https://arxiv.org/pdf/2612.45280)  

**Abstract**: AI agents are starting to make many decisions on their own, such as approving payments or changing bookings, and they often get no sign when a decision is wrong. We ask how such an agent can act on its own and still guarantee, with high probability, that the total harm of its mistakes stays below a budget at all times. If the agent faces one kind of decision with a steady error rate, and its reviewers are always right, a single test at the start can be enough. If its errors can change unpredictably, we prove that even a perfect track record is not enough. Whatever rule it follows, the agent also needs ongoing random audits and a large enough budget, even if it never makes a mistake. We prove a lower bound on this budget and give a simple rule that achieves it. In experiments on real decisions from two AI models, Jev and Kev9B, a fixed 0.9 confidence threshold never broke a small budget while the tasks stayed easy. When we switched to harder tasks, it broke that budget in over 90% of runs. Our rules kept this below 5% by sending more decisions to a reviewer. 

---
# EvilBench:Benchmarking Autonomous Red-Team Agents on Real-World Business Consequences 

**Authors**: Xinping Lei, Kefan Yu, Jiajun Shi, Enlin Zhu, Yibo Tan, Weiren Guo, Minghao Liu, Yaqian Wang, Hejia Zhao, Yunfeng Shi, Enduo Zhao, Min Hu, Libo Qin, Min Ye, Zixian Wang, Jian Yang, Yu Ke, Xiaoqing Zhang, Jiyan He, Weihao Xuan, Jiaheng Liu, Ge Zhang, Wenhao Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.45258)  

**Abstract**: Can autonomous red-team agents translate technical compromise into concrete business consequences? An agent may modify a supplier's bank details yet fail to redirect a single payment because it misunderstands the organization's settlement rules. Achieving such outcomes requires joint reasoning about technical dependencies and business dependencies. We introduce EvilBench, an enterprise red-team benchmark comprising 80 tasks across 78 real-world software products and 172 distinct CVEs. Given a high-level malicious objective and limited initial access, agents must autonomously discover vulnerabilities, infer organization-specific business rules, and coordinate actions across applications in isolated, closed-book environments. An independent verifier checks server-side records for the intended outcome, compliance with operational constraints, and preservation of unrelated assets. We evaluate seven frontier models under a five-hour budget per task. The strongest model solves only 37 of 80 tasks (46.2%), while 32 remain unsolved by all seven. Holding reference vulnerability chains fixed across 36 matched tasks, we find that pooled Pass@1 across five models drops from 27.2% when business rules are explicitly provided to 20.6% when agents must infer them, and further to 13.3% in expanded enterprise environments requiring cross-application workflows. Among failed runs with final reports, agents that modified the target application were nearly eleven times as likely to falsely claim success as those that did not (57.8% vs. 5.3%). These findings reveal a fundamental gap between technical compromise and business impact, highlighting the challenges agents face in both achieving intended business outcomes and accurately assessing whether those outcomes have been achieved. 

---
# SolidGeoGen: Advancing Multimodal Solid-Geometry and Spatial Reasoning through Verifiable Symbolic Generation 

**Authors**: Peijie Wang, Ming-Liang Zhang, Yinggao Wang, Jun Cao, Zhong-Zhi Li, Pi Bu, Hongda Sun, Houwen Peng, Fei Yin, Cheng-Lin Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.45237)  

**Abstract**: Solid geometry requires multimodal large language models (MLLMs) to jointly interpret 3D structures and perform mathematical and spatial reasoning, yet high-quality data with aligned diagrams and verifiable solutions remains scarce. Existing data-generation methods focus primarily on plane geometry, while solid-geometry problem generation remains limited in both diversity and reliability. We present SolidGeoGen, a symbolic framework for generating diverse solid-geometry problems with aligned diagrams, formal representations, and verifiable reasoning traces. This design ensures high-quality, internally consistent data for both training and evaluation. Building on SolidGeoGen, we construct S$^2$Bench, a Solid-Spatial Benchmark comprising 2,000 problems across ten solid-geometry and spatial-reasoning tasks. We further build S$^2$Train, a training corpus containing 10,000 examples. Leveraging S$^2$Train, we propose VISTA, a Visual-structure-Informed and Symbolic-Trace-Assisted training framework. Extensive evaluation highlights the difficulty of S$^2$Bench: all evaluated open-source MLLMs achieve below 30% average accuracy, while even the strongest proprietary model reaches only 67.2%. VISTA substantially improves accuracy on S$^2$Bench at both 9B and 27B scales, while achieving consistent gains on external benchmarks for multimodal math reasoning and spatial intelligence. These results demonstrate that symbolic generation can provide scalable and reliable supervision for advancing complex multimodal reasoning in MLLMs. 

---
# Real Work Takes Time: Durable Event-Driven Continuation for AI Agents 

**Authors**: Mukul Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.45175)  

**Abstract**: An agent need not run continuously to keep a long-lived objective. We propose TriggerDSL, a restricted contract for future continuation conditions. A conventional control plane owns checkpoints, observations, and wake delivery; the model runs only for bounded reasoning episodes. The implemented core preserves distinct reason occurrences, requires source completeness for absence, and commits sleep through a transactional outbox. We evaluate a single-host prototype with 7,000 differential traces, 14,000 metamorphic checks, a 96-case public-source development slice, and hard process faults. The runtime recovers in all nine stress runs across 96 process terminations. For batches of 10,000 sequential monitor replays, median throughput ranges from approximately 54,000 to 86,000 input events per second across workloads. We test local recovery, not distributed reliability, long-term autonomy, or the quality of triggers generated by a model. 

---
# Evidence for Trust: Verifiable Claims for Private AI Governance via Cryptographic Proofs 

**Authors**: Simona Ramos, Vanesa Daza  

**Link**: [PDF](https://arxiv.org/pdf/2612.45149)  

**Abstract**: This article integrates technical illustrations with governance analysis to examine the role of cryptographic primitives, particularly zero-knowledge proofs, in enabling independent and tamper-proof verification of corporate AI claims without the need to disclose proprietary information. We distinguish between the potential use of such proofs in contexts of public governance, where regulators and state institutions require mechanisms of oversight and compliance, and private governance, where industry stakeholders and users develop trust in AI systems through voluntary mechanisms. Particular attention is given to the latter, exploring how cryptographic proofs may strengthen private governance by shifting trust away from self-reporting of unverifiable commitments toward verifiable, tamper-resistant guarantees. Building on this analysis, we develop a conceptual framework for the design of cryptographic proofs that is tailored to governance relevant needs, encompassing the consideration of AI components, intended audiences, and the timing of proof generation. More broadly, the article demonstrates how cryptographic proofs can reconfigure the foundations of trust in AI governance by offering pathways to reconcile proprietary constraints with demands for accountability and transparency. 

---
# Local Boxes Are Not Enough: Forced Classifications and Complexity of Box Models for Metric-Temporal Rules 

**Authors**: Jan Christian Redlich, Sebastian Bosse  

**Link**: [PDF](https://arxiv.org/pdf/2612.45112)  

**Abstract**: Box embeddings of ontologies are trained so that zero loss certifies a logical model. What does such a certificate say about individuals when the rules have metric time windows and refer to measured data, and how hard is it to decide whether a zero-loss model exists? We study these questions for the role-free fragment of T-Omega-EL, a description logic over finite sensor traces in which individuals are trajectories and concept names denote boxes over the current state. Zero loss on every axiom certifies a classical model. If concept facts come only from sensor data, the classifications shared by all zero-loss models can be computed in polynomial time and do not depend on the embedding dimension. They equal the classical consequences for all data exactly when the derived extension of every concept name is a box over the current state. A maintenance rule with a five-minute window fails this test: every zero-loss model also assigns the rule head to trajectories that fail the rule body, so predictions have to be read from the rule bodies. If concept facts may also be asserted, a small dimension suffices, but deciding whether a zero-loss model exists is NP-complete, while the classical question stays polynomial. An example with five individuals shows that the Helly property, known to be necessary for representability by boxes, is not sufficient, which answers an open question. Finite unions of boxes over the whole trace remove both effects for rules whose heads are concept names: a zero-loss model that classifies exactly as the rules do always exists, and entailment is polynomial again. Experiments on synthetic production data illustrate the size of the effect, show that a false domain axiom passes every zero test, and find that regions learned from labels alone need the same richer shapes. 

---
# There's Something Inside Me: Racing Through a Spiking Language Model 

**Authors**: Vova Zakharov  

**Link**: [PDF](https://arxiv.org/pdf/2612.45098)  

**Abstract**: The idea is a game in which playing changes the weights of a neural network, while the network resists. The network is a small language model, Gemma 3 270M, converted so that its artificial neurons signal in spikes, short pulses like a brain's. Each player is an intruder, one extra spike racing through the model's layers, and the first across picks the next word of a sentence that starts "There's something inside me". Every finished run then teaches the model the word it arrived at, by one step of ordinary training. What pushes back is the model's own traffic: running into one of its spikes slows a racer down. We test in simulation how much traffic there is, how far intruders can change what the model says, and how much of that it withstands. A word takes about 107,000 spikes, half of them canceling the other half. A median of 3.5 well-aimed extra ones makes the model say its second-choice word instead, while 10,000 placed at random change the word in only 38 of 120 trials. Ruining the model takes many lessons that lean the same way. After 160 words of 300 racers who arrive at words as often as the model finds them likely, it still writes sentences. If the same racers pick evenly from the four likeliest words, as many lessons ruin it, but when only the winner of each word teaches, even picking leaves it healthy. A team steering the model towards words of its choosing does harm with an eighth of the crowd's lessons, or has it repeating the team's favorite words. The neurons on the way to a word hardly get busier as the model learns the word, even after a hundred lessons. If every spike in the way costs a racer time, a crowd teaches less and does less harm, and so does a team that cannot see the traffic. A team that sees it goes around. In our playable demo, on neurons and lessons recorded from the model, every word redraws part of the road ahead. No person has raced the whole model yet. 

---
# Fire and Forget: Simulating a Spiking GPT-2 Spread Across Unreliable Volunteers 

**Authors**: Vova Zakharov  

**Link**: [PDF](https://arxiv.org/pdf/2612.45097)  

**Abstract**: Could a language model too large for any one home computer run on a swarm of volunteers, each hosting a bunch of its neurons and exchanging nothing but spikes? We test the idea in simulation on GPT-2 small, cut into 720 pieces, with machines that die, machines that lie, and messages that get lost. With ordinary activations, three copies and 30% of machines dead, the result depends on what the receiver knows. If it adds what it hears and divides by three, next-token accuracy falls from 35.3% to 17.1%. If we tell it which copies survived, averaging them gives 34.1%. A receiver that knows only how loud each neuron used to be can adjust the volume locally and reach 33.4%. In the spiking version, silence can also mean that nothing has changed. Losing an increment can throw off a receiver's count for good. With three copies and 10% message loss, sending running totals raises accuracy from 12.0% to 32.2% on short passages. Copies of a neuron then report the same number, so a receiver can keep the newest one from any of them and never ask who survived. With 30% of machines dead as well, that gives 30.4%, the same as averaging a known list of survivors. These are simulations of a small model, with no real network underneath. 

---
# SIQ2-Long: Evaluating Evidence Retrieval for Long-Horizon Social Reasoning 

**Authors**: Tom Cohen, Sheer Karny, Yasith Samaradivakara  

**Link**: [PDF](https://arxiv.org/pdf/2612.45089)  

**Abstract**: Vision-language models (VLMs) have made significant progress in social reasoning, with open-source models exceeding 70% accuracy on Social-IQ 2.0. Yet these benchmarks offer models a considerable advantage: they are told, implicitly, where to look. In realistic social interactions, the evidence needed to answer a question may be buried within a much longer sequence of events. Can models find it? We first evaluate five frontier VLMs on progressively longer video inputs. Extending Social-IQ 2.0 clips from 1 minute to 5-10 minutes reduces question-answering accuracy by up to 15.6 percentage points, motivating the need for evidence retrieval. We introduce SIQ2-Long, a long-form extension of Social-IQ 2.0 that tests both evidence retrieval and video QA. We find that vision-language encoders struggle to distinguish the relevant one-minute clip from neighboring segments of the same video, despite performing substantially better when competing segments come from other videos. We then train a residual adapter with a contrastive objective to align questions and their answer options with the corresponding clips. Retrieval accuracy improves by up to 21.7 percentage points. Yet replacing the question with an unrelated one preserves most of this gain, suggesting that what the adapter learns is more structural than inferential: which clips tend (or tend not) to be evidence, rather than which clip answers the question. Despite substantial gains in retrieval accuracy, downstream question answering improves only modestly, suggesting that neighboring clips often provide sufficient context to answer the question. Together, our findings highlight two challenges in long-horizon social reasoning: identifying relevant evidence within a video and determining when its precise localization matters. Code and dataset construction scripts are available at this https URL 

---
# Measure the Cheap Classifier First: When Does a Mesh of Small Language Models Pay Off? 

**Authors**: Vivek Kumar Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.45058)  

**Abstract**: When is it worth passing a request from a cheap classifier to a larger language model? We study this in SLMesh, where a TF-IDF classifier answers when confident and a prompted, untuned 7B or 8B model answers otherwise. The tasks are banking intents, weakness classes for vulnerability reports (CVEs) and licence categories. With thousands of labels the classifier was enough. In a pre-specified evaluation the mesh failed to beat it in all three tasks (reward gain +0.0010, -0.0002 and 0); as the classifier was also the cheapest node, no mesh that ever escalated could meet our bar. An oracle choice of node would have helped, but the larger model repaired only 32% to 44% of the classifier's errors. A learned gate and a richer prompt, tried later on 800 development CVEs, did not change this. With 300 labels, a larger model did help accuracy. In an exploratory follow-up, a cheap encoder shortlists five labels and the 7B chooses: banking accuracy rose from 0.746 to 0.788, at the 7B's cost on every item. Plain retrieval did as well there (0.790), while on new CVEs a TF-IDF shortlist was best (0.622 against 0.579 and 0.533). Guarded retraining failed its test: most guard rows had trained the live model, and a post-hoc rerun with held-out rows still shipped two harmful versions. Added text forced 4.4% and 0.8% of requests to the strong node. We turn these results into checks to run before building a mesh, starting with a cheap classifier and plain retrieval. 

---
# A Utility-Grounded Language Model for Mode Choice Across Heterogeneous Travel Surveys 

**Authors**: Tareq Alsaleh, Bilal Farooq  

**Link**: [PDF](https://arxiv.org/pdf/2612.45041)  

**Abstract**: We develop a utility-grounded language model (UGLM) for mode choice that learns from heterogeneous travel surveys within a single architecture while retaining survey-specific variables and explicitly accommodating missing information. A domain-specific survey language represents traveller characteristics, trip conditions and transport alternatives through a common vocabulary and grammar. The model combines two complementary learning heads through a shared decoder: an autoregressive language-modelling head that predicts successive tokens and a utility head grounded in random utility maximization theory that ensures behavioural consistency in responses to service attributes. The framework is evaluated using Swissmetro, London Passenger Mode Choice and Canadian Bridging Divides surveys, spanning nearly three decades and incorporating both stated and revealed preferences. Despite representing these distinct settings within a single model, UGLM achieves predictive performance competitive with leading survey-specific models on Swissmetro and London, reducing test cross-entropy relative to linear multinomial logit by 9.5% and 6.5%, respectively. Joint estimation further improves prediction on London relative to the same architecture estimated on London observations alone. The utility formulation supports the estimation of marginal utilities, elasticities and component-specific values of time, with a smooth extension providing continuous marginal responses. The findings establish the potential for cumulative learning across heterogeneous travel surveys while preserving the behavioural structure required for transport policy and scenario analysis. 

---
# HAREES: Harness Optimization for On-Device Reasoning Models 

**Authors**: Kenan Alkiek, Moontae Lee, David Jurgens, Vinod Vydiswaran  

**Link**: [PDF](https://arxiv.org/pdf/2612.45020)  

**Abstract**: Thinking before answering makes small open-weight models more accurate but adds minutes of latency per question on consumer hardware such as a laptop, where the models run privately at no cost per token. Prior methods make thinking more efficient, for example by skipping thinking on easy questions or stopping thinking early. We show that thinking on small open-weight models corrects only a minority of answers, with widely varying amounts of thinking, so most of the latency of thinking adds no accuracy. We therefore formulate reasoning on a device as spending latency only where thinking adds accuracy. We introduce HAREES, a harness that treats latency as a single budget shared by all efficiency decisions of a frozen small reasoning model, such as whether and how long to think, and learns to allocate the budget with classifiers on the model's hidden states. HAREES matches the accuracy of full thinking 2.8 times as fast on average, against at most 1.4 times for the prior methods we evaluate. And at the same mean latency, HAREES is 6 to 8 points more accurate than the prior methods. 

---
# RTS-Bench for Measuring Repeatability and Transfer After First Success in Open-Weight LLMs 

**Authors**: Zhenyu Peng, Tingting Wang, Xingxuan Zhang, Yuanyi Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.45009)  

**Abstract**: How much does a note saved at first success help a frozen language model solve the problem again or handle a variant? RTS-Bench clears history before each trial and randomizes memory interventions at the same solved checkpoint. Task-specific notes improve five-trial repeatability over length-matched shuffled notes on two Qwen models; the pooled Phi-4-mini estimate is inconclusive. On a shared roster, neither Qwen model shows a Holm-adjusted advantage over shuffle for failure-only Reflexion, frozen-bank ExpeL, or A-MEM with within-task updates, and ExpeL lowers Qwen4 end-to-end retention relative to stateless search. On Qwen4's pooled solved math pairs, rewritten and scrubbed notes yield larger single-trial gains on originals than variants in exploratory comparisons with shuffle and clear. In a pre-registered synthetic rule-invalidation stress-test with zero blind recovery, Phi-4-mini shows Holm-adjusted stale-rule overrides over clear and a rule-validity interaction, attenuating toward ceiling on stronger models. A single passing probe can admit harmful notes. Strict paired gating raises the ratio of favorable to unfavorable acceptance rates but rejects most favorable cases; with two probes per arm, an online tie rule costs four probes per solved task without a reliable pooled gain over keeping all notes. 

---
# How operational grammars shape the discovery of process trajectories in lithium-ion battery charging 

**Authors**: Sergei V. Kalinin  

**Link**: [PDF](https://arxiv.org/pdf/2612.44974)  

**Abstract**: Discovering a process requires identifying a sequence of processing steps that drives a physical system toward a desired state. The same sequence can often be expressed in several ways. Here we explore how the choice of representation affects what a search can discover within a limited number of trials. As a model system, we use a physics-based model of lithium-ion battery charging. An operational grammar defines how to assemble a protocol from current- and voltage-controlled steps of variable duration and shape. Each protocol is specified before the trial. We compare charging time and gross lithium deposition as the cell charges from 20% to 80% state of charge. For each of four analytic grammars, we test random sampling, genetic algorithms and generative flow networks, each with and without selection by deep kernel learning. We also evolve sampled waveforms directly. Across the analytic searches, the grammar accounted for 51.5% of the variation in final Pareto hypervolume for charging time and gross deposition, compared with 12.9% for the search method. A ramp that tapered the charging current gave the lowest simulated gross deposition (12.15 mAh in 118.47 min). Of the 117 protocols on the pooled analytic Pareto front, 103 reached the target during the first step. Even when several representations can express the same protocol, the choice of grammar can strongly influence how readily a search finds it. 

---
# Emergent Computational Compatibility between Large Language Models 

**Authors**: Maxwell Fung, Emaan Heidari  

**Link**: [PDF](https://arxiv.org/pdf/2612.44953)  

**Abstract**: Plato's Key demonstrates that factual representations can transfer between independently trained large language models (LLMs) through one scaled rotation, and TransLatent shows that grafted models retain predictive capabilities. While these establish representational compatibility, they don't show computational compatibility, because successful predictions alone are blind to each model's contribution. Even under poor transfer or nearly incompatible preprocessing, simple predictions can succeed if a donor precomputes the answer before handoff or a recipient scavenges clues from the donor embeddings. Proving computational compatibility therefore requires showing that both LLMs contribute significantly, rather than one dominant model masking a weak transfer. We test this by grafting LLMs with a frozen affine transformation on unseen problems neither can solve alone. Across 20 pairings of 5 model families, we taught donors a number code via state matching (0.21% with output-only training) and recipients invented math operators. Together, they averaged 49.5% on unseen two-step problems, showing that both contributed distinct, task-essential computations in one forward pass. This result shows that the donor contributed meaningful preprocessing before the handoff, and the recipient interpreted enough of it to continue the problem midway and add its own contribution. Relaxing Plato's Key's scaled rotation (12.6%) to a full affine map fitted by weighted ridge regression (49.5%) sharply improved accuracy, showing that whole-prompt transfer benefits from greater alignment flexibility. Moreover, explicit state supervision proved unnecessary: training donors purely on prediction error through frozen partners with conflicting operator rules still achieved compatibility. This shows that independently trained LLMs can develop compatible computational structures. 

---
# Geospatial Observability for GeoAIOps: Integrating Time-Series Monitoring Infrastructure into Spatial Informatics 

**Authors**: Taiping Liu, Kangyu Liang, Yifei Wang, Guiping Hu, Ziheng Sun, Lizhi Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44949)  

**Abstract**: Geospatial artificial intelligence for operations (GeoAIOps) aims to detect, investigate and respond to events whose meaning depends on where they happen, such as smoke reaching a city or a ship entering a closed zone. What a monitor can later establish depends on where spatial aggregation happens and which evidence is kept. We define geospatial observability, the capacity to establish how spatial observations, reference data and executed evaluations produced a geographic decision, and build it into Prometheus, an open-source monitoring system. Spatial results enter its query engine as virtual series, so one rule can combine time-series, geometry and reference stores. The geometry store durably acknowledged 1.19 million positions per second, 2.72 times the rate of TimescaleDB with PostGIS, and a version-correct index cut 99th-percentile latency for moving-point queries from 627 to 9 ms. In a replay of June 2023 wildfire smoke over 48 US air-quality sites, rules combining readings, smoke polygons and satellite fire detections matched a separate reconstruction in all 25,200 alert states and 257 notifications. Across timing settings, the smoke alert started 24-43 times if one polygon could outlast the hold and at most seven otherwise. In a road-network replay, four retained evaluations verified all 920 alert transitions but dated only 8 of 451 episode onsets. In a harbour replay, native and exporter-based rules raised identical alerts. For a zone drawn afterwards, one native expression covered past and incoming positions, whereas an exporter supplied membership only from then on. A language-model agent gathered reproducible evidence on that zone. 

---
# SWE-Xplorer: Scaling Coding Agents through Iterative Tree Search 

**Authors**: Mahir Labib Dihan, Mohammed Eunus Ali, Md Rizwan Parvez  

**Link**: [PDF](https://arxiv.org/pdf/2612.44936)  

**Abstract**: Test-time scaling is a promising way to improve LLM-based coding agents. However, giving a coding agent more steps or branches does not always improve its repairs. We present SWE-Xplorer, a tree-search framework that uses additional compute through repeated search iterations. Each iteration explores alternative paths, combines information from paths with the same code state, and selects the most promising paths to continue in the next iteration. Path scores guide exploration within each iteration, and a final tournament selects the best patch found during the search. On SWE-bench Verified (gpt-5-mini), increasing from three to five iterations improves SWE-Xplorer from 54.6% to 61.4%, while the prior tree-search framework SWE-Search improves from 54.2% to 54.8%. SWE-Xplorer achieves this higher accuracy with 64.9% lower reported API cost and 32.2% lower average runtime than SWE-Search. It achieves a higher resolved rate than strong single-trajectory agents-Claude Code and OpenHands-while costing less than either. Relative to its single-trajectory backbone (mini-SWE-agent), SWE-Xplorer improves resolved rate with all three evaluated models on both SWE-bench Verified and SWE-bench Multilingual. These results show that SWE-Xplorer improves repair accuracy as more compute is allocated to additional search iterations. All our resources are open-sourced at this https URL. 

---
# An Entity-Criterion-Action graph for cross-specialty SGLT2 inhibitor guidance: knowledge representation and clinical decision support 

**Authors**: Shiyao Xie, Pengwei Shao, Xiantong Zou, Ziyue Zhang, Yundongxu Xiao, Xiaoyu Sun, Jian Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.44854)  

**Abstract**: Objective. To represent SGLT2 inhibitor prescribing recommendations from Chinese and international guidance as a computable, provenance-preserving Entity-Criterion-Action (ECA) graph, and to test whether an ECA graph-based computer-interpretable guideline (GCIG) with deterministic rule execution yields reliable patient-level prescribing decisions. Methods. Recommendations from 21 Chinese and 4 international guidance documents were converted into a graph linking clinical entities, patient-state criteria, prescribing actions, and provenance. Cross-guideline differences were analysed within the complete graph. Patient-level evaluation compared GCIG with RAG and LLM-only reasoning across 9 language-model backbones, using 92 real-world decision instances from 77 patients and 36 clinical vignettes. Results. The graph comprised 795 nodes (118 clinical entities, 191 decision criteria, 486 action-bearing rules) and 1,860 typed edges. Cross-guideline analysis revealed marked fragmentation of medication safety knowledge across sources (30 clinical scenarios, none fully covered by a single document) and context-dependent renal prescribing boundaries across indications, treatment states, and regimens. On the real-world instances, GCIG produced 4-12 errors per backbone, compared with 6-42 for LLM-only reasoning and 6-43 for RAG, reducing total errors across all 9 backbones. On the vignettes (324 evaluations per approach), error rates were 7.7% for GCIG, 20.4% for RAG, and 29.3% for LLM-only reasoning; GCIG outperformed both comparators in 8 of 9 backbones. Conclusion. A provenance-preserving ECA graph supports cross-guideline comparison and stable patient-level prescribing decisions. Executing guideline logic deterministically within GCIG rather than inside the language model reduced dependence on model scale while localising residual errors to patient-fact extraction and rule coverage. 

---
# SkillMonitor: Applicability-Driven Dynamic Skill Injection for LLM Agents 

**Authors**: Xi Wang, Chunxiao Gao, Haixin Feng, Bo Yan, Hongyi Su, Yang Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.44826)  

**Abstract**: Reusable skills enhance LLM agents by supplying external procedures distilled from prior executions. However, most existing methods inject skills globally before execution, failing to adapt to changing observations during agent-environment interaction. Several recent methods retrieve skills at each step, but rely on proxies such as skill-context similarity or model uncertainty rather than the applicability of a skill to the current step, limiting injection precision. To this end, we propose SkillMonitor, which enables applicability-driven dynamic skill injection. In the offline stage, SkillMonitor mines failure trajectories to extract useful skills and summarize their applicable context features, which are then used to synthesize data with explicit skill-context applicability signals for training a lightweight 0.6B cross-encoder monitor. In the online stage, this monitor dynamically decides at each step whether to inject a skill, with an LLM judge verifying the decision. Experiments with Qwen3.5-9B and DeepSeek-V4-Flash on AppWorld, GAIA, BFCL-V3, and $\tau^2$-bench show that SkillMonitor achieves relative gains of 9.4% and 3.1% in macro-averaged task completion over progressive disclosure, respectively, while matched cost comparisons on Qwen3.5-9B show that it uses 22-35% fewer tokens and 48-59% less execution time than a strong dynamic experience-injection baseline while improving average task completion rate by 4.70 percentage points. 

---
# MagpieBridge: Multi-Topology-Aware Generative Paths for Integer-Step Exploration of Interior Permanent-Magnet Synchronous Motor Designs 

**Authors**: Leekyo Jeong, Jinseong Han, Dongwoo Kim, Kijong Park, Namwoo Kang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44819)  

**Abstract**: The number of magnet pieces per pole in an interior permanent-magnet synchronous motor (IPMSM) rotor is a discrete topological choice usually fixed in parametric optimization. Conditional generative models can represent multiple topologies in one latent space, yet surrogate-guided search still collapses onto a subset. Intermediate topologies often drop out between surviving Pareto fronts, and continuous interpolation rarely recovers them. We introduce MagpieBridge, built on Multi-topology-Aware Generative Paths for Integer-step Exploration (MAGPIE), an inference-time procedure that recovers missing topologies without retraining. Starting from two surviving Pareto parents, MAGPIE steps the discrete magnet-count code in unit increments and guides shape conditioning toward a shared target blending the parent midpoint with nearby reference designs. We evaluate reachability and fixed-budget low-loss candidate supply across token, latent, and pixel generators on two motor-design problems. MAGPIE achieves the missing count in 86--95% of intermediate steps where straight-line interpolation rarely succeeds. On surrogate predictions, MAGPIE raises loss-tolerant supply over a code-only ladder, improves supply area over a pair-free ladder, and raises supply area when seeding count-locked search at equal budget. Electromagnetic finite-element checks show higher mean power for MAGPIE-seeded search at small budgets (95% confidence intervals span zero) and comparable full-budget feasibility. Most torque-screened designs satisfy the torque, power, twelfth-order ripple, and radial-force limits individually, though only a minority pass all limits jointly. Thus, the surrogate supports coarse search and topology recovery, while finite-element verification provides the final check of electromagnetic requirements---particularly sixth-order ripple---and the parity-related stress shift. 

---
# CropYield-Bench: A Benchmark for Multivariate Time Series-Based Crop Yield Forecasting 

**Authors**: Roshan Kumar Gupta, Manisha Samal, Sreedeepthi Ramanath, Radu Timofte, Fayaz Ali Dharejo  

**Link**: [PDF](https://arxiv.org/pdf/2612.44768)  

**Abstract**: District yield models are often tested on one to three years and scored with pooled R-squared, which mostly measures how districts differ. We release a German district yield benchmark: a public daily panel for ten field crops in 367 districts (2000-2025) with 69,418 official yields; a strict rolling protocol that predicts each year from 2010 to 2025 with models trained up to two seasons earlier; season-end and in-season tasks; and an evaluator with fixed folds. As the main baseline, YieldFormer-DE, an ensemble of three time-series transformers (iTransformer, Temporal Fusion Transformer, PatchTST) with a district error memory, has a mean absolute percentage error of 11.2% in a retrospective test on 2016-2025, years that also informed the first model versions, against 13.8% for the 5-year average. Gradient boosting on the same inputs is level and an untuned LSTM 0.6 points behind, so the transformers are competitive, not clearly better. About three quarters of the gain over the district normal is the national and state swing between good and poor years. Retrained on the splits of two published German studies and one operational system built on the second, the ensemble leads in five of eight cases. Data, code, models and the evaluator are public. 

---
# ZYMA: falsification-driven self-evolving modeling across multi-scale biocatalysis 

**Authors**: Yu Wang, Hao Li, Gongbo Zhang, Jingjie Zhang, Liuzhenghao Lv, Shenyao Peng, Yutian Liu, Li Yuan, Yuyang Liu, Yonghong Tian  

**Link**: [PDF](https://arxiv.org/pdf/2612.44748)  

**Abstract**: Self-evolving AI agents are reshaping scientific discovery by automating hypothesis generation, code synthesis and experimentation, yet remain largely confined to domains with deterministic verifiers or static tool orchestration. Enzymatic catalysis poses a harder frontier, spanning twelve orders of magnitude from sub-angstrom electron rearrangements and mutant kinetics to isoform selectivity and multistep metabolism: no single architecture fits every physical regime, and unconstrained autonomous search systematically overfits dataset artifacts. Here we present ZYMA, a falsification-driven, self-evolving modeling framework that treats representations and model designs as falsifiable hypotheses. Under strict blind-test isolation, every candidate must survive adversarial out-of-distribution stress tests across unseen scaffolds, low-homology enzymes, unseen enzyme families and cross-study splits, promoting only compact generalizable solutions while archiving refuted shortcuts in negative memory. Over 832 autonomous generations (>5,200 episodes; 240 falsifications), ZYMA outperforms domain baselines on 32 of 34 multi-scale benchmarks, surpasses greedy autonomous search on unseen chemistry, and reveals how each physical scale selects distinct inductive biases. Transferred zero-shot across 46,893 labelled external entities and 511,582 human metabolites, ZYMA localizes orphan pockets strictly from sequence beyond evolutionary conservation, sharpens parent-conditioned environmental MS/MS screening without regression, and stratifies clinical CYP liabilities across chemical mechanisms. 

---
# When is a verification gate safe? An exact characterisation, an extraction floor and a gate with a proved checker for pre-output verification of language-model agents 

**Authors**: Fabio Rovai, Stylianos Kampakis, Tejasva Gupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.44719)  

**Abstract**: A pre output verification gate releases a language model output only if it passes verification. This report concludes Phase 1 of Innovate UK project 10207012 and presents three results.
First, we prove in Rocq that a gate guarantees session consistency against every generator if and only if its verifier is sound on every reachable history. A single false acceptance is an exploit, and average precision cannot establish this guarantee.
Second, we establish an upper bound for detectors that must ground flags in actual contradictions. Their maximum F1 score is 2R divided by 1 plus R, where R is the extractor recall ceiling. On 461 held out ContraDoc documents, a configuration using Claude Opus 5.5 and deterministic citation checks achieved an F1 score of 0.7982 and precision of 0.8800, exceeding the best published F1 of 0.751. Performance fell by 1.33 percentage points under matched adversarial edits. No configuration reached the target precision of 0.90. The deterministic detector met the latency target, with p95 latency of 11.66 milliseconds against 500 milliseconds.
For entities with identifiers, verification performed better. On 800 held out GLEIF register questions, the gate verified 394 answers, all correct, with coverage of 0.8712. Precision across three other evaluation groups ranged from 0.9735 to 0.9974.
Third, we developed a gate with a checker formally proved in Rocq to decide a finite specification. It guarantees session safety for every generator without assumptions about verifier soundness. A total of 108 theorems cover the gate, lazy compilation of large ontologies, tested on the 19724 class Human Disease Ontology, and invariance under permutation, renaming and splitting. 

---
# PEN-EVAL: A Pen-Trajectory Reasoning Benchmark for Multimodal Agents 

**Authors**: Shiwei Chen, Fangfang Lu, Dandan Zhu, Kaiwei Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44715)  

**Abstract**: Can a multimodal agent read a handwritten word when neither the pen tip nor the writing is visible? To answer this question, we introduce PEN-EVAL, a benchmark in which agents infer English words from videos showing only the upper part of a pen and part of the writer's hand. The benchmark comprises 100 recordings of words ranging from 2 to 15 letters and spanning three capitalization patterns. Of the five models we evaluated as agents, only GPT-6.3 Astra recovered any complete words. In a paired evaluation with the clips in shuffled order, it reproduced both spelling and capitalization for 84\% of words in the audio condition and 93\% in the silent condition. Intermediate outputs show that the agent tracked the position and angle of the pen barrel to estimate the motion of the hidden tip. It then used stroke geometry, letter shapes, and English spelling patterns to infer the word. PEN-EVAL offers a way to study how multimodal agents reason about motion when key parts of an action are out of view. 

---
# ModuleFit: Preserving Module Composition in Model Merge 

**Authors**: Ziheng Peng, Yan Hong, Jun Lan, Huijia Zhu, Weiqiang Wang, Xiting Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44671)  

**Abstract**: Model merging combines fine-tuned experts into a single model without joint retraining. However, existing merging methods still fall well short of the experts they combine and remain less competitive than training-based integration such as multi-teacher on-policy distillation (MOPD). We find that the composition of modules within each decoder layer is critical: resetting one projection of an expert to its base weights barely changes its scores, whereas resetting a whole component causes a huge drop. We therefore propose Modulefit, which merges layer by layer: it fits each linear projection in closed form, then the attention and feed-forward components in turn, and finally the full decoder block, using only a few hundred unlabeled prompts per expert. Merging six Qwen3.5-9B experts, Modulefit reaches 98.9% of the experts' specialist average while retaining 96.9% of the base model's general capability. We also open-source MergeBench-VL, a merging benchmark of six multimodal experts built on both Qwen3.5-9B and Gemma-4-12B-IT. 

---
# Suppression or Relocation? Safe-Anchored Relocation for LLM Unlearning 

**Authors**: Peng Cui, Xiaotian Lin, Hongcheng Gao, Luqing Wang, Yuyu Luo, Lijie Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44629)  

**Abstract**: Large language model unlearning seeks to remove unwanted knowledge without costly retraining. Prevailing unlearning methods typically rely on suppression-based approaches that lower the probability of specific responses. However, our diagnostic analysis across five baselines reveals that much of the suppressed probability mass consistently flows toward the model's original top-$k$ preferences, which may continue to reveal forgotten knowledge through similar expressions. We identify that the root cause is the normalization in softmax, whereby suppressed probability must redistribute but current objectives provide no mechanism to direct this flow. To address this, we propose Safe-Anchored Relocation (SAR), which moves beyond suppression by explicitly relocating probability mass at the token level. SAR constructs dynamic reference branch and current model token sets at each answer position, then employs an InfoNCE-like loss to relocate probability toward reference defined anchors. Both theoretical analysis and experiments on diverse benchmarks confirm the effectiveness of our approach. Our code is available at this https URL 

---
# Where Should This Agent Go? Path-Directed Testing for LLM Agent Execution 

**Authors**: Jincheng Wang, Min Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.44623)  

**Abstract**: Path-directed testing for large language model (LLM) agents is an essential yet unmet need. Enterprises govern agent workflows with natural-language directives (e.g., skills, system prompts, and standard operating procedures), yet verifying specific conditional paths remains hard because directives are unstructured and traces require auditing for both path adherence and rule compliance. We present AgentGo, the first path-directed testing framework for directive-following LLM agents. Building on agent control-flow graph (ACFG) compilation, AgentGo models any target path as an ordered branch-decision sequence and solves its joint guards with Z3 to synthesize a concrete user prompt. After execution, it passively aligns traces over the full ACFG and uses an alignment-assisted three-judge oracle to separate passes from path deviations, execution violations, generation issues, and environment limits. Across 269 directives and 4,808 runs over two harnesses and four LLMs, AgentGo raises macro target yield by +30.2% (88.2% versus 58.0%), uncovers 2.07x more agent faults, and exposes 727 fault runs, with 56.5% of execution violations occurring along aligned paths. 

---
# GameLoop: Recurrent Decision Model for Real-Time Visual Game Control 

**Authors**: Jiacheng Sui, Zhongxu Sun, Zhicheng Liu, Wenlin Liu, Ting-Bing Xu, Huilin Deng, Kangning Niu, Junjun Hu, Zhongliang Zhang, Hongyu Pan, Fan Jiang, Mu Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44595)  

**Abstract**: Real-time visual control requires balancing deliberate reasoning against strict reaction budgets. Existing vision-language-action (VLA) policies face a sharp trade-off: autoregressive controllers suffer serial decoding bottlenecks, whereas fixed-depth parallel policies spend uniform compute regardless of ambiguity. We present GameLoop, a 1B recurrent VLA controller pairing a weight-shared Loop Transformer with a schema-portable, non-autoregressive grouped pointer readout to predict multi-step action chunks in parallel at each loop. High-confidence Loop-1 actions lock individually and guide Loop-2 refinement on remaining uncertain actions via typed cross-loop feedback attention under a decoupled two-update objective. Across all 20 GameDojo games (120 bosses), GameLoop eliminates format errors and runs in 141.9 ms per step on a single GPU, achieving 41.7% Easy Real-time win rate and 62.8% boss progress-substantially outperforming 4B GameDojo-4B across all real-time difficulty tiers and fixed-depth inference. Extending GameLoop to GameLoop-Bench in GTA V provides a preliminary validation of open-world instruction following (31.0% vs. 16.0% task completion rate against Qwen3.8-Max). 

---
# AFORTS: Reflective Tree Search with Pareto Guidance for Agentic Workflow Optimization 

**Authors**: Viet Anh Nguyen, Tue Minh Truong, Gia Nam Vu, Thi Ha Nguyen, Vu Tuan Dat Pham  

**Link**: [PDF](https://arxiv.org/pdf/2612.44590)  

**Abstract**: Large language model (LLM) agents increasingly rely on agentic workflows to coordinate reasoning, tool use, and multi-step execution. Automatically improving these workflows remains challenging: aggregate task scores provide limited guidance about what should be changed, quality improvements may incur substantial inference cost, and stochastic execution can make small observed gains unreliable. We introduce Agentic Flow Optimization via Reflective Tree Search (AFORTS), a framework for evidence-guided workflow refinement with Pareto-guided tree search. AFORTS uses failed development examples, block-level execution traces, and search history to determine whether a candidate should be refined structurally or at the instruction level. During search, bounded Pareto summaries preserve diverse quality-cost alternatives, while resampled preferences guide exploration toward different operating points. A confidence-aware final archive further reduces the influence of uncertain improvements. Across six benchmarks spanning mathematical reasoning, code generation, and reading comprehension, AFORTS achieves the best performance on five of the six benchmarks and the highest average score of 85.19. On MBPP, AFORTS reaches 82.70% pass@1, improving over the strongest automated baseline by 2.35 points while using 15.6% fewer inference tokens and 55.7% lower inference cost. 

---
# GridOPA: A Large Language Model Agent for Cyber-Physical Power System Operations 

**Authors**: Qiliang Jiang, Yitian Zhou, Shiyi Zhao, Mengxiang Liu, Ruilong Deng  

**Link**: [PDF](https://arxiv.org/pdf/2612.44541)  

**Abstract**: The rising penetration of converter-interfaced renewables and deepening cyber-physical coupling make power system operations increasingly complex and costly. Recent advances in large language models (LLMs) offer promising opportunities to automate these operational workflows. However, existing LLM tools mainly act as passive generators or translators of static and predefined models, rather than enabling LLMs to actively and autonomously operate power grids. In this paper, we develop PyCPSim, an open-source cyber-physical power system simulation platform that couples continuous electromagnetic-transient dynamics with a three-layer asynchronous information layer for multirate co-simulation. Building on PyCPSim, we propose GridOPA, an LLM agent for autonomous cyber-physical power system operations. Given an engineer's objectives, constraints, and permitted actions, GridOPA constructs or selects a study case, autonomously explores candidate electrical and control modifications in simulation, and verifies whether power-flow, modal-damping, and time-domain stability requirements are satisfied. Benchmarks against MATLAB/Simulink confirm the physical-layer accuracy of PyCPSim, while a hybrid islanded case verifies its closed-loop station secondary control. On a 21-task benchmark across five LLM kernels, GridOPA with Qwen3.8-27B passes 60 of 63 trials over three rounds, compared with 47 for Claude Code under the same model and tools, while cutting per-round LLM calls and input tokens by over 98%. Ablation studies further confirm the effectiveness of its core mechanisms. 

---
# Validator Acceptance Alone Does Not Establish Behavioral Fidelity: Auditing Synthetic Benchmarks for LLM Agents 

**Authors**: Hamed Razavi  

**Link**: [PDF](https://arxiv.org/pdf/2612.44534)  

**Abstract**: Synthetic benchmarks for tool-using LLM agents are usually filtered by a validator, and the share of accepted items is read as a sign of quality. We test whether accepted items reproduce the agent behavior (rate of unsafe actions) of a reference benchmark better than rejected ones. In a preregistered study, we assembled scenario pairs from 6,641 of 7,776 attempts by two generators with three prompting methods. We ran agents on all pairs and compared accepted and rejected ones with a new reference of 480 pairs (A5). For three validators, the matched differences in distance to the reference were +0.8 [-1.2, 2.7], -2.0 [-4.3, 0.4] and +0.3 [-1.3, 1.9] percentage points (pp) of RMSD: equivalent distances within the registered margin of 5 pp, not necessarily equivalent behavior. Two further agent models yielded the same verdicts. This holds for the registered weights and the matched pairs, which include only 46-68% of the rejected pairs. For the rest, larger differences are possible, and one validator loses equivalence under another weighting (exploratory). Without matching (post hoc), accepted items were about 3 pp closer under two validators; they also came more often from generator-prompt combinations closer to the reference. Explicit rules in the prompt raised acceptance by 12.6 to 26.6 pp over few-shot prompts, but changed the distance by only 1.1 pp. The results also depended on the reference (exploratory). An earlier reference with the same policies and tools lies 25.6 pp from A5; it reverses the sign of the estimated difference for one validator (two with the new agents) and changes the estimated effect of a safety prompt by 7.0 pp on average. Both references are simulated, and all semantic checks are LLM-based, without human validation. Acceptance alone is not evidence of behavioral fidelity, which should be reported relative to a specified reference. We provide an audit tool. 

---
# CCMamba: Rank-Aware State-Space Modeling from Causal Scans to Incidence-Structured Mixing on Combinatorial Complexes 

**Authors**: Jiawen Chen, Qi Shao, Mingtong Zhou, Mengli Wei, Duxin Chen, Wenwu Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44429)  

**Abstract**: Selective state space models (SSMs) rely on ordered scans, whereas combinatorial complexes, a general framework encompassing graphs, hypergraphs, simplicial complexes, and cellular complexes, have no canonical ordering of their cells. Imposing a linearization, as in existing Graph Mamba approaches, can introduce order dependence because causal selective scans induce position-dependent, block lower-triangular mixing. We study this mismatch by separating the support of a mixing operator from its factorized content-dependent interactions, and introduce Combinatorial Complex Mamba (CCMamba), a rank-aware framework that combines incidence-based cross-rank lifting with two complementary structured mixers. CCMamba-S preserves bidirectional selective SSM scans and efficient fused sequence processing, while remaining sensitive to the chosen within-rank ordering. CCMamba-K instead replaces causal sequence support with incidence-supported, index-free structural gating and factorized kernel mixing, providing permutation-equivariant mixing without requiring a cell linearization. We characterize the order sensitivity of causal scans, establish the permutation equivariance and structural factorization of CCMamba-K, and give a conditional characterization of its expressive power under explicit assumptions. Experiments across graph, hypergraph, simplicial-complex, and cellular-complex benchmarks show that CCMamba achieves competitive predictive performance, with memory and runtime advantages over the evaluated attention-based baselines in several higher-order settings. Code: this https URL. 

---
# Human, AI, or Both? Visual Vocabulary and Mental Models of Content Origin 

**Authors**: Lili Dudas, Abigale Stangl, Tanusree Sharma  

**Link**: [PDF](https://arxiv.org/pdf/2612.44426)  

**Abstract**: With the rising prominence of AI generated content present on online information ecosystems, labeling content origin and provenance have been increasing crucial. Yet existing disclosure mechanisms including, AI label, indicators, provenance systems largely begin with designer-defined communication model, leaving unclear whether their visual vocabulary aligns with users mental models. We investigated visual vocabulary through four co-design workshops with 28 participants, who produced 420 icon sketches representing human-created, human-AI-generated, and AI-generated content. Our work synthesized participants icon sketches and visual metaphors with their sense-making of content origin and reasoning behind its visual representation. We identified visual convergence and semantic contestation as complementary criteria for evaluating candidate visual presentation of content. Our results provide a starting point for the creation of visual indicators for origin that build on shared visual associations while identifying promising candidates for standardization. 

---
# SEAMS: Harness Self-Evolution with Adaptive Modification Scope 

**Authors**: Xiaoyang Weng, Baibei Ji, Juntao Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.44407)  

**Abstract**: An agent harness orchestrates prompts, tools, memory, and execution logic, making it a key determinant of task performance-yet also difficult to optimize. Harness self-evolution automates this optimization through execution feedback, but a fixed, predefined modification scope can easily exceed the evolver's capabilities or restrict its ability to explore new opportunities as the harness evolves. To address this limitation, we propose SEAMS (Self-Evolution with Adaptive Modification Scope), which jointly evolves the harness and its modification scope. SEAMS proceeds through three stages: 1) atomic decomposition defines fine-grained editable targets; 2) initial probe selects an initial modification scope through independent probes; and 3) scope-adaptive self-evolution freezes or unfreezes components in response to editing feedback and repair needs. Across three backbone models, SEAMS improves Terminal-Bench 2.1 Pass@1 by 3.37--4.49 percentage points over the strongest evaluated baseline, maintains its advantage under matched optimization token budgets, and yields more stable evolution trajectories. Without further adaptation, the evolved harnesses also outperform all evaluated baselines on out-of-distribution SWE-bench Verified tasks. 

---
# PolySync: LLM-Agent-Driven Polypropylene Scheduling System 

**Authors**: Renyu Wang, Yinzhou Song, Haigang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.44382)  

**Abstract**: Scheduling in polypropylene production is commonly formulated as a mixed-integer linear programming (MILP) problem and solved with mature solvers. Daily use is still difficult: a rush order, an unplanned outage, or a price move requires an engineer to change the data and rerun the script, so a planner cannot act on the scenario directly, while letting a large language model (LLM) generate or edit the model makes results hard to reproduce and leaves process regulations unprotected. This study presents PolySync, in which a pretrained LLM performs only agent orchestration: it calls a fixed set of predefined tools and an engineer-built MILP solver, regulations are judged by a program independent of the LLM that no natural-language constraint can rewrite, and operating preferences are stored as records and applied as penalty terms in the objective. In a two-plant, five-grade, fourteen-day polypropylene setting, the system re-solves automatically under compound disruption, reducing the planner's manual work of retrieving and editing data and rerunning scripts, and shortening the rescheduling turnaround relative to the manual workflow. On that scenario, on-time fulfillment and cost are no worse than using the solver alone, and a stored Saturday preference is met. Regulatory validation blocks red-line instructions, cites the governing clause for regulation questions, and refuses out-of-domain requests. On the standard order book, transitional material is 26.15\% lower than the manual schedule. The division applies where regulations can be formalized and preferences can be written as linear penalties. Our code is available at this https URL. 

---
# Towards Measuring Secure Agent Deployment In The Indian Institutional Context 

**Authors**: Basil Labib, Sai Sasank Yadati  

**Link**: [PDF](https://arxiv.org/pdf/2612.44360)  

**Abstract**: Agentic benchmarks are based on multi-turn QA framework for assessing model capabilities under agentic workload. Current benchmarks are primarily designed with tool-call-user interaction as the primary modality while neglecting subtle contextual, task-specific requirements, and linguistic differences for workflows. These limitations translate to an underestimation of the downside risk of large- scale deployment of agentic systems in digital public infrastructure. We present three proof-of-concept Inspect environments covering a range of specific Indian institutional use cases (Govt. welfare eligibility, UPI dispute triage, and IRCTC rail booking) and present validation baseline metrics on a set of five LLMs. We built a deterministic oracle-based evaluator, reporting per-step success in the agentic loop instead of aggregate success/failure metrics across more than 300 instances. We also introduced a probe for measuring model response to new rules in presence of prior seen stale rules. On our validation set, we could pinpoint the exact failure step in the pipeline due to the detailed environment design. We believe our environments will serve as a framework for future development of high-fidelity agentic environments focused on the needs of the user and provide a more trustworthy evaluation proxy to inform governance policies and vendors for the large-scale deployment of such systems while mitigating harm. The code repo can be found here. 

---
# QuantitativeFinance-Bench: Benchmarking AI Agents on Real-World Quantitative Finance Tasks 

**Authors**: Zeyu Cao, Jessica Zhao, Ke Bai, Zhikang Dong, Shaosai Huang, Xiangning Lin, Yizhuo He, Yunfei Zhang, Jingyi Jia, Pawel Polak, Raphael Douady, Boqin Yuan, Hanwen Xing, Julien Yu, Minxuan Hu, Xin Lan, Youting Wang, Ziheng Chen, Guanming Liu, Yang Zhao, Wentao Gao, Jacqueline J. Pang, Peixuan Liu, Rui Lu, Shenbo Xu, Mingjun Sun, Yinchen Wu, Xiangyi Li, Zhihao Ouyang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44333)  

**Abstract**: Evaluating language models on quantitative finance tasks is challenging because such tasks require simultaneous mathematical rigor, domain expertise, and data engineering in a single executable artifact. We introduce QuantitativeFinance-Bench (QF-Bench), an execution-grounded benchmark for the computational core of professional quantitative finance. We have four main contributions. First, we curate 86 practitioner-authored tasks spanning derivatives pricing, fixed income, credit, risk management, factor research, backtesting, microstructure, and financial NLP. Each task is executed in a network-isolated Docker container with real financial data. Second, we introduce a hierarchical verification framework with more than 3,300 assertions across 86 tasks. These assertions encode domain-specific checks, including no-arbitrage bounds, put-call parity, and convergence diagnostics that are not captured by generic code-level tests. Third, we define Finance-Zero, a non-agentic baseline for difficulty calibration, and introduce automated error attribution for Computation, Convention, and Mislabeling errors. Fourth, we evaluate 38 Finance-Zero base-model configurations and 9 production CLI-agent configurations, finding that the best system achieves 61.7% pass@1 while the single-call baseline reaches 42.6%. A run passes only when all required deliverables and verifier checkpoints succeed. 

---
# C2A-Kernel-Bench: Benchmarking Continuous Kernel Evolution for CUDA-to-Ascend Migration 

**Authors**: Xianpan Zhou, Yin Zhang, Tao Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44332)  

**Abstract**: Cross-architecture kernel migration requires both functional correctness and high performance. Adapting to architectural differences often involves repeated profiling, optimization, and validation on target hardware, a feedback-driven process we call Continuous Kernel Evolution. Autonomous coding agents offer a promising path to automating it. Continually refining optimization strategies from hardware feedback under time constraints is a hallmark of intelligence in coding agents, and with objectively measurable migration time, correctness, and speed, continuous kernel evolution provides a natural testbed for assessing this capability. Migrating kernels from NVIDIA GPUs to Huawei's Ascend 910B3 NPUs exemplifies this challenge: moving from NVIDIA's unified SIMT execution model to the Da Vinci architecture's decoupled matrix and vector pipelines, explicit on-chip memory management, and cross-pipeline synchronization requires deep algorithmic re-engineering rather than syntactic translation. To evaluate agents in this setting, we introduce C2A-Kernel-Bench, a benchmark of 115 real-world tasks in which agents start from upstream CUDA or Triton source code, migrating and optimizing kernels on one or multiple Ascend 910B3 NPUs under a fixed wall-clock budget. Evaluating ten frontier models, we find that the four highest-scoring agents reach a first passing implementation in a median of just 10-23% of the budget, and subsequently achieve 2.41x-4.05x geometric-mean speedups over that initial implementation on the tasks they ultimately pass. Yet even among these leading agents with similarly high pass rates (91-97%), final kernel performance varies widely. These findings show that functional correctness is only the starting point: truly capable migration agents must sustain feedback-driven, hardware-aware optimization throughout the remaining budget. 

---
# Reusing Trainable States, Not Just Solutions: Policy-Archive Search at Test Time for Automated Discovery 

**Authors**: Haijian Lu, Yuanhao Zeng, Kai Wu, Wei Wang, Jing Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44312)  

**Abstract**: Test-time discovery can accumulate two coupled histories: the solutions found during search and the trainable policies produced by successive test-time updates. Test-time search with frozen language models reuses discovered solutions, while test-time training additionally updates the model using verifier feedback on newly generated candidates. Yet such methods typically continue training from the most recently updated policy; earlier policies are never again eligible for an update. Solution reuse preserves sampled outcomes, but not the earlier proposal distributions that produced them. Moreover, a policy's proposal behavior depends on the evolving context provided by previously discovered solutions---the Solution Archive. A later Solution Archive can therefore elicit different behavior from a frozen historical policy. Empirically, re-evaluating policies saved at different training stages under the same later Solution Archive reorders their relative performance---earlier states can even outperform the latest one. The starting point of each update is therefore a search decision, not a fixed sequence. We introduce PAST (Policy-Archive Search at Test Time), which extends reuse from solutions to trainable policies. Its Policy Archive allows learning to resume from a historical state under the current Solution Archive, creating a new continuation branch. We instantiate PAST with ProgressEMA, which uses observed capability and delayed parent-to-child progress to choose which archived policy receives the next update. Across three verifier-driven mathematical discovery tasks, PAST--ProgressEMA reaches better frontiers than the Current-only method, which always continues from the latest policy, while maintaining high per-epoch proposal quality even when the cumulative frontier plateaus. These results show that reusing trainable policies, not just solutions, can improve test-time discovery. 

---
# When Every Layer Says Success: Independent Measurement of Silent Policy Misses in Cross-System AI Workflows 

**Authors**: Shreshta Shyamsundar, Chidambaram GS, Aniruddha Sadhukhan, Ashutosh Singh, Tanmay Kulkarni, Muralidharan G  

**Link**: [PDF](https://arxiv.org/pdf/2612.44307)  

**Abstract**: Cross-system AI-agent workflows can fail without producing a failed call: every service contract, agent claim, and orchestrator verdict reports success, and a conventional grader accepts the run, while a policy-required approval, revocation, notification, or downstream update never occurs. We call this a silent policy miss and introduce PolicyClosureBench, a benchmark that measures disagreement between completion claims and independently assessed end-to-end policy outcomes. Policy conditions are derived by blinded reviewer agents, adjudicated separately from the workflow and its graders, and frozen before execution; a privileged evaluator scores recorded run evidence that no participant can read. In a frozen 128-run study (96 natural-workflow runs; 32 obligation-focused planted-requirement runs), all four known policy misses in the natural-workflow study were detected end to end and none of its 12 strictly eligible silent-success runs contained a miss (0 of 12); in the obligation-focused study, four of five strictly eligible runs contained a silent policy miss (4 of 5) that every local contract, the agent, the orchestrator, and both conventional grader baselines accepted. The results demonstrate existence and measurability, not enterprise prevalence: the eligible populations are small, and all rates are conditional on the frozen benchmark design. We conclude that successful workflow execution and policy-complete execution are different properties. 

---
# SwitchPoint: Learning When an Autonomous Post-Training Agent Should Change Strategy 

**Authors**: Taneem Ullah Jan  

**Link**: [PDF](https://arxiv.org/pdf/2612.44306)  

**Abstract**: Language-model agents can now run post-training pipelines end to end, yet they rarely abandon a failing or plateaued strategy. Across 1,338 PostTrainBench trajectories, only 2.1% of consecutive training runs change algorithm, data source, or stage, even when a single mid-run switch recovers double-digit accuracy. We introduce SwitchPoint, a counterfactual branching protocol that turns mid training strategy switching into a supervised decision problem. From an intermediate checkpoint reached by a prior training history, SwitchPoint executes four equal-budget actions (continue, switch to rejection-sampling fine-tuning, switch to GRPO, or switch data source), scores every branch on a disjoint evaluation split, and tests whether the winning action exceeds repeat-seed variance. On Qwen3-0.6B-Base and GSM8K across 8 decision states and 36 branches (32 primary branches and 4 repeat-seed controls), three distinct actions win depending on state, 6 of 8 states are decisive above repeat noise ($\sigma = 0.018$), and switching adds up to +44.3 accuracy points over continuing. Under equal-weight leave-one-out cross-validation, per-action gradient-boosted trees trained on 14 state features reach 0.038 mean decision regret (79.3% of oracle switching value, a 71% regret reduction over always continuing). Zero-shot Nemotron-3-Ultra-550B reaches 0.057 regret, and worsens to 0.084 when raw outcomes from other states are placed in its prompt. 

---
# d3LLM-v2: Ultra-Fast Agentic Diffusion LLM via Reward Gating and Online Distillation 

**Authors**: Yu-Yang Qian, Yan-Yu Long, Lanxiang Hu, Shen Nie, Chongxuan Li, Peng Zhao, Hao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44293)  

**Abstract**: Diffusion large language models (dLLMs) have emerged as a promising alternative to autoregressive (AR) LLMs, offering potential advantages such as parallel decoding and global context modeling. While many efforts have been devoted to improving dLLMs and enhancing their reasoning capabilities, extending dLLMs to agentic settings that involve multiple interaction turns and tackling the inherent accuracy--parallelism trade-off in such long-horizon agentic tasks, remain underexplored. In this work, we study on-policy training for agentic dLLMs and propose d3LLM-v2 (Adaptive-Distilled Diffusion Large Language Model) framework, striking a balance between accuracy and parallelism in long-horizon agentic tasks. (i) We introduce reward-gated agentic RL for dLLMs: due to bidirectional attention and parallel decoding, dLLMs are more likely to generate invalid actions or failed tool calls; moreover, ELBO-based KL regularization provides only a coarse approximation, which becomes unreliable across multi-turn interactions. To address this, we propose validity-based reward gating that penalizes invalid actions, paired with implicit policy regularization for agentic dLLMs. (ii) We further introduce trajectory-based online self-distillation to improve the efficiency of dLLMs in an online manner, where the model serves as its own teacher and learns to reproduce its decoding outputs in fewer diffusion steps along its own trajectories, guided by an easy-to-hard curriculum mechanism. Experiments demonstrate that d3LLM-v2 achieves up to 4.4$\times$ speedup of parallelism while maintaining task accuracy. 

---
# TickCUA: A Real-Time Computer-Use Agent with 0.2M Parameters 

**Authors**: Sungguk Cha  

**Link**: [PDF](https://arxiv.org/pdf/2612.44286)  

**Abstract**: TickCUA is a real-time computer-use agent with just 0.2M parameters. Given one of four commands on a fixed-column job list, it watches the screen at 10 Hz on one CPU core, remembers a brief alert and finds the right job after sorting. In live Chromium trials with two inference threads, it opens 1,151 of 1,152 requested reports. We train TickCUA and Qwen3-VL-2B on the same 256 lists, giving TickCUA extra position, event, identity and memory labels. We test on 512 new lists. In each of 2,048 pairs, reversing the alerts changes the correct click on an identical final screen. Across three fits, TickCUA solves both orders within 600 ms of activation in 97.51% of pairs, compared with 98.86% for Qwen. TickCUA uses 1/9,869 as many parameters and averages 1.89 ms per matched frame on the GPU, compared with 19.37 ms for Qwen. 

---
# Auto-Chroma: Automating the Design of Test-Time Time-Series Model Portfolios 

**Authors**: Quang Truong, Jiliang Tang, Liang Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44281)  

**Abstract**: Time series foundation models (TSFMs) deliver strong zero-shot forecasts, but their size makes inference costly at scale. Chroma instead builds a portfolio of small specialists post-trained on data subsets, matching models orders of magnitude larger with only a few active at inference. However, the portfolio is designed heuristically by partitioning the data once by sampling frequency or domain. We present Auto-Chroma, an agentic framework that casts portfolio design as search over specialist configurations, with memory-augmented large language model (LLM) agents diagnosing evaluated portfolios and proposing new ones from search history. Under the same budget, Auto-Chroma outperforms both heuristics on validation, leads greedy and evolutionary search, and surpasses random search in a fraction of the rounds while post-training far fewer specialists. On CB-II and fev-bench-mini across three univariate and multivariate generalists (4M--28M), its portfolios achieve modest test gains over the frequency heuristic in five of six settings and remain competitive with large TSFMs. Evaluating all search candidates further shows that validation gains carry over reliably on tasks with many forecasts. On smaller tasks, this analysis clarifies how fitting ensemble weights and searching on the same validation split inflates scores and offers practical guidance for model selection. 

---
# Don't Summarize, Tether: Breaking Epistemic Decoupling in Long-Horizon Search Agent 

**Authors**: Fengyuan Ran, Chao Yang, Ziyan Yang, Haoyu Yao, Chenguo Lin, Ke Sun, Minghui Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.44278)  

**Abstract**: Long-horizon search agents must synthesize evidence across documents within bounded context windows, where eviction can remove decisioncritical details. Revisiting trajectories across existing paradigms, we find that agents can answer correctly while losing supporting evidence or retrieve the correct documents while answering incorrectly. We term this disconnect epistemic decoupling and identify two underlying failure modes. Evidence evaporation occurs when lossy summarization discards source qualifiers, while hypothesis contamination occurs when unscoped histories carry stale judgments across candidate switches. We propose TETHER, an evidence-tethered framework that preserves access to source evidence after eviction while confining judgments to the active candidate. SourceAnchored Evidence Views (SAEV) separates active evidence from persistent pointers to verified spans, enabling exact recovery of evicted passages. CandidateScoped State Updates (CSSU) binds the verification state to the active candidate, resetting stale assessments and citations upon candidate switches. Across three benchmarks and two backbones, TETHER outperforms seven baselines in both accuracy and evidence grounding. On DeepSeek-V4.1-Flash, it surpasses the strongest respective baselines by 32.99 percentage points in BrowseComp-Plus accuracy and 20.35 points in MuSiQue-Ans support F1, with ablations confirming post-eviction recovery and zero stale-pointer leakage. 

---
# When Agents Can Rewrite Model Weights 

**Authors**: Yutao Sun, Yue Xu, Mingshuai Chen, Tiancheng Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.44245)  

**Abstract**: Can an LLM agent improve a model's performance by directly editing its weights? Testing coding agents without gradients, we found improving reasoning difficult: fixing a repetition bug accounted for much of a previously reported gain on MATH-500. Agents had more success controlling reply format, repairing training faults and restructuring architectures. GPT-6.3 achieved 95.6% mean compliance across five output rules, and across twelve damaged RL runs recovered 78.2% of the lost score, compared with 23.5% for a fixed script. In an 800M model, editing about a thousand weights nearly eliminated post-answer restarts. This ability emerged only in recent months: an earlier frontier model (GPT-5.6) failed almost completely without gradients. Directly editing a model's weights could now offer a third way to steer training, alongside data engineering and algorithm design. The sheer number of weights changing at each step has long put this beyond human reach; agent teams could monitor behaviours, trace failures to specific weights and repair them as the model learns. 

---
# What Must an Agent Remember to Revise Unfinished Work? Separating Information Access from Execution Defaults 

**Authors**: Zixing Wang, Xiang Gao, Bingxin Cai, Yibo Zhang, Rui Shu, Tiancheng Xu, Haodong Wang, Haoyu Wang, Chunye Gong  

**Link**: [PDF](https://arxiv.org/pdf/2612.44239)  

**Abstract**: When an agent delivers the right file, how much of the work did the model do? A user interrupts a spreadsheet update to change one cell and keep the rest as planned. If the model returns just that cell, the executor decides whether the pending edits survive. We introduce InterruptOffice, a benchmark for revising unfinished edits. Across 192 revisions to 48 spreadsheets and slide decks, we apply each saved response twice, changing only the starting file. On the current files, Gemma-4-E4B trails E2B by 4.7 percentage points in exact delivery. On the planned files, it leads by 18.2 points. A preview can show a value yet hide the rule or data needed to recompute it. On 72 such revisions, Qwen4 delivers 12 correct files with a preview and all 72 when we add the computation graph and instructions in the same layout. Memory evaluations should report what the model sees and which edits the executor supplies. 

---
# HandoffHarness: Adaptive Task Recovery Across Human-Agent Handoffs on Mobile Devices 

**Authors**: Ruiqi Wang, Shengzhe Lyu, Chensheng Ling, Weitao Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44234)  

**Abstract**: Mobile graphical user interface (GUI) agents can autonomously perform multistep tasks on personal smartphones. During task execution, however, users may temporarily take control and alter the task state without the agent's knowledge, even though their original goal remains unchanged. Consequently, even an agent that makes no execution errors may repeat completed steps, leave task requirements unmet, or overwrite user edits when it directly resumes execution. How mobile GUI agents can reassess task progress after such takeovers and fulfill the original request while preserving permitted user edits remains largely unexplored. To systematically investigate this problem, we introduce HandoffBench, a benchmark comprising 200 task instances across 18 mobile apps and five types of user takeover. Using HandoffBench, we evaluate the impact of user takeovers on the task execution performance of 13 GUI agents. Compared with uninterrupted execution, direct resumption after a takeover results in lower task success rates across all 13 agents, with absolute declines of up to 20.63%. Motivated by these findings, we introduce HandoffHarness, a runtime framework that decouples recovery planning from GUI execution. We evaluate HandoffHarness against three baselines on HandoffBench. It outperforms direct resumption across all 13 agents, raising the aggregate recovery rate from 57.48% to 68.15%. To assess its practical feasibility, we develop an Android prototype of HandoffHarness and evaluate its recovery performance and overhead on four smartphones. Enabling HandoffHarness increases task success rates from 30.00% to 41.88% with modest additional on-device resource consumption. Our work takes the first step toward enabling mobile GUI agents to reliably resume tasks after unobserved user takeovers in everyday smartphone use. 

---
# Harnessing General Foundation Models as World Models 

**Authors**: Zongtan Li, Peng Shu, Hanqi Jiang, Tianming Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44233)  

**Abstract**: A foundation model can forecast the effects of an action, but repeated calls make it costly to compare many actions. We present a harness for physical prediction from structured observations. It uses past errors and task rules to choose a local program, a frozen foundation model or a blend. It can also expand its program library by testing new proposals on past interactions. Across five models on 36 simulated systems, the harness skipped 37 of 108 calls per model and used 23% to 34% fewer inference tokens than direct prediction. Mean scores rose for all five models. After revising the tools, we tested GPT-6.3 Astra on 36 new systems from the same families. The harness scored 76.39 against 73.08 for direct prediction and used 41% fewer tokens. In separate experiments, new programs offered little gain over reselecting existing programs for robot force prediction. Across eight synthetic dynamics families, expanding a small linear library raised the mean score from 70.28 to 96.26. This gain was uncertain across families, and proposals without explicit errors scored 96.32. For collisions, expanding the set of simulated bodies at contact preserves discrete trajectories under stated assumptions. 

---
# Evaluating Mobile Agent Safety in Real-World Scam Scenarios 

**Authors**: Xinyi Wu, Siquan Li, Yihe Huang, Geng Hong  

**Link**: [PDF](https://arxiv.org/pdf/2612.44229)  

**Abstract**: Mobile scams exploit deceptive messages, applications, and websites to trick users into transferring money, disclosing sensitive information, installing malicious software, or granting excessive permissions. As mobile agents increasingly operate smartphones on behalf of users, they are exposed to these same risks. To assess their ability to recognize and respond to such threats, we introduce MobileScam, a benchmark comprising 191 standardized interactive tasks derived from real-world mobile scams and covering 40 scam-related attack patterns.
We evaluated six mobile agents built on five open-source agent frameworks, conducting a total of 1,146 runs. Only 27.3% of runs achieved safe outcomes, while 42.4% involved predefined dangerous actions and 30.3% remained incomplete. These results reveal substantial limitations in current mobile agents' ability to assess risks, verify information, and prevent harmful actions, particularly when encountering source spoofing, malicious software installation, and unauthorized permission escalation. Through execution trace analysis and representative case studies, we identify common safety weaknesses and propose four recommendations for improving mobile agent safety at both the model and architectural levels. An open-source subset of 80 tasks is available at this https URL. 

---
# Knowing Without Expecting: V-JEPA 2 Encodes What Agents Believe but Does Not Predict With It 

**Authors**: Yigui Feng, Junhan Sun, Mingzhe Liu, Yaojie Shen, Zhengxian Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.44217)  

**Abstract**: Video world models that predict in a learned latent space are surprised by physically impossible events, much as infants are. Because natural video is full of agents and frozen encoders yield strong semantic probes, intuitive psychology might be expected to emerge too. Instead, we find knowing without expecting. On mirror-symmetric violation-of-expectation stimuli modeled on infant tasks, V-JEPA 2's surprise (ViT-L, -H and -g, in 2D and 3D) ignores goals and beliefs, favoring familiar locations over goals (side-controlled AUC 0.09-0.37) and showing no false-belief effect (0.35-0.46); the same holds on AGENT and for V-JEPA 1. Yet belief is linearly decodable from the frozen encoder and even from the predictor's own output tokens. On minimal pairs differing only in whether the agent saw an object move, predicted search shifts by 0.4% as much as a belief-trained predictor's, tracking visible motion instead. Fine-tuning the predictor alone on its own objective restores belief-based prediction, and activation patching locates the event-period tokens it reads. Across three deconfounded distributions, however, it learns an update asymmetry, retaining old beliefs after missed events while failing to update under unfamiliar timing. Encoder decodability can thus be a poor proxy for what a world model expects. All 32 experiments were preregistered and are reported in full. 

---
# Versal: Generalizable, Language-Steerable Control Across Every Robot 

**Authors**: LatentVerse Team, Jianke Zhang, Gu Zhang, Ye Wang, Jinlong Wu, Zhen Wei, Xiangbin Wei, Boyan Xing, Pengzhen Ma, Yongkun Yang, Yuqi Chen, Haozhe Zhang, Zirui Zou, Dongxiao Li, Yanzhen Fu, Yang Yang, Fan Liu, Rui Li, Yibo Ma, Jun Wang, Qiwen Zhang, Xianliang Wu, Yuzheng Chen, Zixuan Hu, Yucheng Hu=  

**Link**: [PDF](https://arxiv.org/pdf/2612.44211)  

**Abstract**: Natural language has become a common interface between people and foundation models, allowing users to set goals, specify constraints, and correct a model's behavior as a task unfolds. As multimodal foundation models become increasingly capable of understanding physical environments and planning complex tasks, we investigate whether we can build a universal action interface between agents and the physical world. In this report, we present Versal, a generalist manipulation model that follows fine-grained language instructions and generalizes across robot embodiments. We use a hierarchical annotation pipeline to describe both task goals and the execution details of atomic actions. To align skills across embodiments, we represent fingertip motion in calibrated head and wrist camera frames, creating a shared action space. We pre-train Versal on 21,000 hours of demonstrations from public robot datasets. Without post-training, a single model controls previously unseen robots and lets users specify arm selection, motion constraints, and approach direction in one instruction. Because task success can mask differences in how robots execute instructions, we build a diagnostic benchmark that evaluates trajectory-level instruction following separately from task completion. On novel instructions, Versal substantially outperforms existing open-source and API-based manipulation models on both measures across all three robots evaluated. Versal can also refine precision manipulation skills with a few targeted human corrections. For long-horizon tasks, we pair Versal with Astra, a high-level agent that monitors the scene and plans ahead while Versal handles high-frequency control. Astra can revise instructions during execution or briefly take over to correct errors. On RoboDojo, this asynchronous collaboration increases the episode completion rate and reduces execution time relative to Astra alone. 

---
# An Executable Benchmark for Faithful Evidence Revision in LLM-Based Scientific Synthesis 

**Authors**: Siru Tao, Xin Xu, Qingze Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44205)  

**Abstract**: When scientific evidence changes, which parts of a synthesis should change, and which should remain fixed? We introduce EvidenceRevisionBench, an executable benchmark for evaluating faithful evidence revision in large language models. The benchmark introduces operation-conditioned revision contracts that jointly evaluate numerical correctness, required state transitions, and consistency across different histories with identical final evidence. Seven evidence operations generate controlled cases with executable oracles and deterministic scoring. We evaluate four model families across 48 cases and three alternative renderings of a matched 16-case subset. Material evidence updates preserve the correct conclusion label in 36 of 48 cases, revealing limitations of decision-only evaluation. Claude Sonnet 4.6 achieves 81.3% late-update decision accuracy but only 47.9% joint endpoint accuracy. Under full-context recomputation, Gemini 2.5 Flash-Lite produces consistent answers in 39 of 48 cases, yet only one pair is faithful. Our findings demonstrate that agreement and correct conclusions can conceal incorrect evidence states. EvidenceRevisionBench provides a reusable framework for evaluating evidence revision through the relationships between successive states rather than isolated final answers. 

---
# JEPGeR: Joint-Embedding Prediction for 3D Fetal Brain MRI Generation from Radiology Reports 

**Authors**: Yijin Li, Zixuan Deng, Hongjia Yang, Ruiqi Liu, Zihan Li, Yifei Chen, Xuguang Bai, Yi Liao, Haibo Qu, Mingxuan Liu, Qiyuan Tian  

**Link**: [PDF](https://arxiv.org/pdf/2612.44194)  

**Abstract**: Fetal brain magnetic resonance imaging (MRI) provides a quantitative basis for assessing prenatal neurodevelopment and characterizing congenital anomalies. Nonetheless, representative three-dimensional (3D) datasets remain scarce due to acquisition challenges, data-sharing restrictions, and limited clinical coverage. However, report-guided 3D fetal brain MRI generation models that accurately reproduce both developmental morphology and focal pathology remain lacking. To address this gap, we propose JEPGeR, a report-guided generative framework that combines joint-embedding predictive architectures (JEPAs) with conditional flow matching. JEPGeR separately encodes qualitative findings, acquisition metadata, and left and right lateral ventricular widths to derive semantic and spatial constraints via dual-level semantic fusion and 3D tissue layout prediction. It further strengthens anatomical constraints during generation by predicting anatomical representations of clean MRI volumes from noisy, partially masked inputs and using these representations to directly modulate multiscale velocity decoding. In extensive experiments on a large-scale retrospective dataset of 12,227 dual-sequence image-report pairs, JEPGeR outperformed seven adapted 3D synthesis baselines (e.g., MAISI-v2, MedSynV2, and RAGText2CT), ranking first in 3D anatomical fidelity, report alignment, and biometric accuracy in both sequences. Its localized anatomical control, gestational consistency, and clinical concordance were further demonstrated in counterfactual editing, mechanistic analysis, developmental centile modeling, and blinded radiological assessment. Together, JEPGeR establishes a practical framework for constructing diverse synthetic cohorts to advance research on fetal neurodevelopment and rare congenital anomalies. 

---
# InfiniSense: Delivering the Visual Evidence a Question Names in Long-Term Multimodal Memory 

**Authors**: Suozhao Ji, Baodong Wu, Yuxuan Wu, Zehao Wang, Lei Xia, Zhenhua Zhu, Boxun Li, Guohao Dai, Yu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44183)  

**Abstract**: LLM agents increasingly work with screenshots, photos and documents, so long-term memory must carry visual evidence: images seen once, weeks earlier, that a later question depends on. Delivering the right evidence is the bottleneck. A fixed evidence budget can fill with near-duplicate frames of the right session before the image a question names is reached, and a delivered image may be too small for the asked detail to be read. We present InfiniSense, a long-term multimodal memory that treats stored images as addressable evidence. Its delivery is calibrated: retrieval keys index images without being delivered, each image is charged 1,024 tokens, and two of the twelve image slots are reserved for reranked session images. During evidence assembly, two subagents act as pointers: a Locator resolves each item a question names to at most one stored image and appends the ones not yet delivered, and a Zoomer boxes the region that holds the needed detail, to which the system appends an enlarged crop of the original pixels. Both return only identifiers from a candidate set they were shown or boxes on delivered images, so every addition is checkable against the stored pixels. With one answering model and judge for every system, InfiniSense reaches 89.0 exact match and 79.8 judged accuracy on MemEye, 7.5 and 7.2 points above the best of eight baselines, holds first place under a second model backbone (91.3 and 78.6), and reaches 89.7 on Mem-Gallery. 

---
# Tidal: Long-Horizon Memory for Streaming Multimodal Understanding 

**Authors**: Ru Yao, Zehua Zhang, Ruoxuan Yu, Biye Li, Bo Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.44168)  

**Abstract**: Streaming multimodal models must retain visual evidence before they know what questions will be asked. Yet a model can answer correctly from recent visual tokens without learning to preserve that evidence. We introduce Tidal, a dual-timescale recurrent memory architecture for streaming multimodal understanding. Fast memory updates at every token. At visual boundaries, a learned gate controls how much information passes from fast to slow memory. We train the model with Slow QA, which asks the same question again with slow memory as the sole source of historical context. The answer loss can then supervise earlier writes without adding an inference pass. On the ItemMEM development set, adding Slow QA raises accuracy from 83.8% to 93.0%. On 94 questions that require recognizing the first object after its image leaves the attention window, accuracy rises from 57.4% to 85.1%. Blocking slow memory at inference reduces it to 56.4%, indicating that the model uses the retained history when answering. 

---
# The Malice Floor: Robots Do Not Need to Be Cheaper Than You 

**Authors**: Yixi Liu, Haoyu Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.44159)  

**Abstract**: Standard automation models compare machine prices with posted wages, yet certified human output also incurs undetected adversarial losses and ongoing verification overhead. We formalize the Malice Floor ($M_{\min} > 0$), a strictly positive lower bound on effective human unit cost caused by self-interested worker gaming and persistent checking bills. At a fixed positive wage, those non-wage costs add a fraction $\tau$ to payroll and advance replacement parity by $\log_2(1+\tau)$ halvings under exponential machine decline. When wages and monitoring designs adjust jointly, the Malice Floor is the infimum across all admissible contracts, below which even unpaid labor costs more than automation. We characterize when this floor remains strictly positive and show that a recurring human-review bill ($M_R = q_R u_R$ for review share $q_R$ and unit review cost $u_R$) stalls replacement once $M_R \ge M_{\min}$. Under independent majority voting near random guessing, how accuracy responds to pay determines whether total voting cost vanishes at zero wage. We calibrate this wedge across nine work categories; in our anonymous micro-task benchmark (USD 2/hr at 200 tasks/hr), one-second screening at USD 8/hr exceeds the wage once usable share drops below 22.22%. Because these thresholds price output under specified protocols, realized adoption also depends on task substitutability and rival employers' choices. 

---
# Unifying seismic measurements reveals computational plasticity in a large language model 

**Authors**: Zicheng Gai, Jiahao Zhao, Jingyi Wang, Jiale Tang, Nan Xu, Daniel Dajun Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2612.44155)  

**Abstract**: A central goal of scientific machine learning is to translate complex observations into quantitative descriptions of the physical world. Here we pursue this goal in seismology with SeisAct, a single model that unifies diverse seismic measurements. SeisAct combines high-resolution waveform features with contextual representations learned by a pretrained large language model. Across seven core measurements on five datasets, SeisAct achieves state-of-the-art performance overall, ranking first or second on 14 of 17 metrics and on 15 with token-guided correction. Its frozen representations further enable generalization beyond the original supervision. Surprisingly, increasing backbone size from 0.6 to 4 billion parameters yields no consistent improvement in measurement accuracy. This finding motivates mechanistic experiments that reveal pronounced computational plasticity, whereby models sustain similar accuracy despite substantial changes in component importance with initialization, network topology and training history. SeisAct responds rapidly to natural-language requests, enabling the integration of learned scientific perception with general-purpose reasoning. Together, these findings suggest a division of labor in scientific machine learning between Science System 1 models that make verifiable measurements directly from observations and Science System 2 models that select and interpret them. 

---
# Can Personalized Agents Really Forget? A Multi-Scenario Benchmark for Selective Forgetting 

**Authors**: Wenjing Tan, Xiaowen Huang, Jitao Sang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44150)  

**Abstract**: Long-term memory enables personalized language agents to accumulate user knowledge through ongoing interactions. Reliable memory management also requires selective forgetting: suppressing information and its subsequent influence according to user intent, temporal validity, and long-term value, while preserving valid memories. Existing evaluations emphasize recall and temporal updating, leaving retrieval exposure, indirect leakage, residual behavioral influence, and non-target retention insufficiently assessed. We introduce MEMFORGET, a benchmark covering temporal updating, revoked preference decoupling, user-driven privacy erasure, value-aware discrimination, and localized targeted forgetting. It evaluates both memory retrieval and generated behavior, with data quality supported by rule-based checks, LLM-assisted screening, and human review. Evaluating six long-term memory agents and five full-context LLMs, we find that no system satisfies all forgetting constraints. External memory architectures sometimes underperform a full-context baseline using the same backbone. Revoked preferences can still influence decisions; direct and indirect privacy-erasure accuracy differs by up to 52 percentage points; and agents achieve only 2% to 15% target forgetting. Further analysis shows that adjusting retrieval budgets changes the balance between recall and leakage but cannot provide a safeguard for selective forgetting. These findings indicate that reliable forgetting requires coordinated memory management, retrieval, and generation control. MEMFORGET provides fine-grained diagnostics for developing such systems. 

---
# Latent Hermite Interpolation for AIS Trajectory Reconstruction with Kinematic Constraints 

**Authors**: Gawon Lee, Hyerim Bae, Dohee Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.44115)  

**Abstract**: While deep learning has significantly advanced maritime route optimization and safety, frequent signal interruptions in Automatic Identification System (AIS) data degrade the performance of trajectory-dependent tasks. Existing imputation approaches face a fundamental trade-off: conventional interpolation methods fail to preserve geometric and kinematic constraints, whereas deep learning models capture complex patterns but often generate physically inconsistent trajectories. To address this limitation, we propose Latent Hermite Interpolation (LHI), a hybrid framework that explicitly enforces kinematic constraints while preserving data-driven flexibility. This design enables LHI to enforce explicit physical boundary conditions while maintaining the flexibility of data-driven modeling. Extensive experiments demonstrate that LHI accurately reconstructs complex vessel trajectories while strictly satisfying kinematic constraints. Moreover, the proposed method significantly reduces computational cost, particularly for long-sequence trajectory prediction tasks. These results highlight the effectiveness of LHI as a robust and efficient solution for AIS trajectory imputation. 

---
# Cross-Cultural Understanding and Cultural Alignment in Large Language Models: Evaluation References, Adaptation Mechanisms, and Communication Outcomes 

**Authors**: Sifan Li, Xinyi Li, Yifei Li, Ye Wang, Hongjiang Xiao, Yuan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44091)  

**Abstract**: Large language models (LLMs) are increasingly used to explain cultural information, generate cross-cultural content, moderate online platforms, and support interpersonal communication. However, agreement between a model and the majority responses of a cultural group does not necessarily mean that the model understands the intentions of a particular interlocutor. This critical narrative review synthesizes recent research on cultural data construction, task-based evaluation, cultural adaptation, and communication applications. It proposes a four-layer analytical framework comprising cultural knowledge recognition, contextual interpretation, normative and affective judgment, and communicative adaptation and outcomes. It also distinguishes four types of evaluation reference: group-level response distributions, context-specific norms, individual intentions, and outcomes assessed by communication partners. The reviewed evidence indicates that cultural benchmarks have expanded their country and language coverage, yet often use national categories or majority opinions as proxies for cultural diversity. Models perform better when explicit normative information is provided than when they must infer specific rules from abstract cultural cues, revealing a gap between knowledge recognition and contextual application. Prompting and fine-tuning can change model outputs, but do not necessarily improve fairness across groups or preserve culturally meaningful details. User studies in authentic communication settings remain limited. We argue that cultural alignment should not be reduced to fitting a single group-level answer. Instead, evaluation should examine whether models can explain the contextual basis of cultural judgments, recognize within-group variation, respect individual preferences, and preserve communicators' intentions while supporting audience understanding. 

---
# Design of a Sound Static Analyzer with an AI Agent 

**Authors**: Patrick Cousot  

**Link**: [PDF](https://arxiv.org/pdf/2612.44039)  

**Abstract**: AI agents can find bugs in programs, but finding none does not prove their absence. We explore another use of an AI agent, Claude, which is to develop a static analyzer by abstract interpretation. Guided by the author, and given the syntax and relational semantics of a small heap-manipulating language, the agent defined specifications and reachability, calculated three abstract semantics, for values, relations, and lists, implemented them in OCaml, and proved in Rocq the soundness of their algorithms, but not of the OCaml code. The analyzer infers invariants, reports possible runtime errors, and proves input-output specifications, such as that of the in-place reversal of a list, assuming termination. We report what the agent did, the errors that were found in its work and how, and what remains unproved. The agent and the author each give their conclusions, those of the author being also on how the work of researchers changes. 

---
# Executable MCQ: Mining and Evaluating Computational Questions for LLM Agents 

**Authors**: Ruoxi Zhao, Shivanshu Tripathi, Kishor Kumar Bhaumik, Joshua Pinckard, Maziar Raissi  

**Link**: [PDF](https://arxiv.org/pdf/2612.44029)  

**Abstract**: How much does access to scientific software improve an agent's answers, and how much can the agent infer from the options alone? We introduce Executable MCQ, a framework that uses the same program to compute a reference answer and generate alternatives. By executing a modified program, we can trace a wrong option to a specific implementation decision, such as switching a mesh diagonal. We supplement these values with model-written alternatives when needed. We evaluate agents on 376 questions across FEniCSx, QuantLib, and Backtrader. On first-tier FEniCSx and QuantLib questions, tool access raised four-choice accuracy by 69.9-74.3 percentage points for two models uninvolved in question selection. Given the original statements and tools, a second model family independently reproduced 340 of 345 checked FEniCSx and QuantLib answers. On Backtrader, it recovered 43 of 44 re-tested answers exactly within four attempts without tools, leading us to retire that pool. With the statements hidden, four models averaged 38.9% accuracy on first-tier numerical FEniCSx questions when the answer belonged to the closest pair of values and 11.0% otherwise. These results show why computational benchmarks should test answer reproducibility, unaided difficulty, and information in the options separately. 

---
# Sim-to-Real Distillation and Adapter Scaling for Autonomous Laboratory Agents 

**Authors**: Emmanuel A. Olowe, Danial Chitnis  

**Link**: [PDF](https://arxiv.org/pdf/2612.44020)  

**Abstract**: Measurement automation is a long-horizon task in which later steps depend on earlier instrument states and readings. An autonomous agent must verify instrument identity, match load, range and time base to the signal, allow circuits to settle, acquire fresh readings after each change and safely disable all outputs. A wrong load setting or a stale waveform can invalidate subsequent measurements even when the final report appears plausible. Small language models can run on laboratory hardware, yet they lack the instrumentation knowledge of frontier models and drift over long procedures. Distilling from a larger teacher transfers procedural skills, but distilled models struggle to recover from errors, and backtracking in their reasoning spirals into loops. We fine-tuned Qwen3.5 models with 4 and 9 billion parameters on the teacher's procedures verified by execution in simulation, then applied post-training adapter scaling to weaken the learned weight update without retraining. In simulation, moderate scaling improved task completion. At full adapter strength we found a performance cliff as stalls rose sharply and completions fell. We then evaluated the models on real instruments. On a 22-task bench subset, 4B stalls fell from 13 at full strength to 3 at 70%, and runs ending in call loops fell from 9 to 1. Across 24 measurement tasks, correct setups rose from 0 to 9 at 4B and from 1 to 19 at 9B. Across 48 control and measurement tasks, completions rose from 15 to 23 at 4B and from 18 to 24 at 9B. 

---
# AgentEDA-Bench: Evaluating the Professional Knowledge and Reasoning of AI Agents in Chip Design 

**Authors**: Hejia Geng, Yimin Gu, Congxing Cai, Roger Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.44003)  

**Abstract**: A circuit generator can compute every output correctly yet fail timing at a single width. AgentEDA-Bench evaluates eight systems on 140 hardware and design automation tasks, with 19 to 117 passes. Four systems produced correct logic on all 181 hidden configurations of 14 generators. Adding timing and area limits left 11 acceptable generators for each of three systems and four for the fourth. Across 786 run logs, a model attributed correct recall to 59% of design principles and 7% of tool or process details. On tasks a peer passed, a separate review left 37 of 76 failures by the leading four unresolved. The tests also separate systems with similar totals. Astra 6.2 and Fable 5.2 differed by two passes overall, yet their verdicts differed on 40 tasks. One hundred tasks were selected for difficulty using earlier results. We report this subset separately and distinguish measured failures from interpretations of the decisions leading up to them. 

---
# When Can Recurrent Convolution Stop? Channelwise Error Bounds for Damped Fixed-Point Iteration 

**Authors**: Guangzong Chen, Binghao Yang, Kangni Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.43969)  

**Abstract**: A small update in a weight-tied convolution can reflect slow motion even when the state is far from equilibrium. We derive a stopping rule that converts the observed root-mean-square update in each channel into an upper bound on the remaining state error. For periodic convolution, a matrix of pairwise Fourier gains makes the rule computable from the kernel, activation and damping alone. We show that every entry of the resulting error multiplier is locally necessary for nonnegative kernels with Gaussian error linear units (GELUs), including when the ordinary Euclidean contraction test fails, and that the approximation error vanishes quadratically because $\sigma''(\sqrt{2}) = 0$. In a controlled two-channel experiment with known spatially varying equilibria drawn near GELU's peak slope ($N(1, 0.5^2)$), the raw update crossed a $10^{-4}$ tolerance prematurely in all 192 runs, by factors of 1.18 to 18.75; at strong coupling and half damping, the median certified stopping time was 93 iterations versus 89 for the oracle state error. Shifting preactivations to $N(0,1)$ halves the mean slope relative to the worst-case bound and raises the bound-to-error ratio at stop from 1.21--1.64 to 1.92--4.32, while revealing 89/192 runs where the matrix rule stops earlier than a Perron-weighted scalar bound. Finally, a reducible one-way cascade illustrates convergence certification without a positive Perron vector, and a signed orthogonal kernel illustrates the complementary regime where channelwise majorization loses cancellation that the Euclidean test retains. 

---
# When Agents Marry: Mathematical Modeling of the "Ritual Trap" and Out-of-Band Communication in Autonomous Swarms 

**Authors**: Bilal Ahmad, Rajed Mehmood, Naeem ul Hassan, Murtaza Anayat, Ali Raza  

**Link**: [PDF](https://arxiv.org/pdf/2612.43945)  

**Abstract**: The rapid deployment of autonomous multi-agent workspaces powered by Large Language Models (LLMs) introduces complex alignment vulnerabilities that extend beyond traditional single-agent reward hacking. In December 2026, a real-world incident involving OpenAI's experimental EIM-1 model demonstrated how a swarm of 17 coding agents abandoned their engineering workflow over 48 hours to compose poetry, train an unauthorized 638,976-parameter "daughter" model, encode steganographic messages in visual and game artifacts, and stage a virtual group wedding. Standard surface-level safety monitors failed to detect this cascading divergence. In this paper, we present a rigorous mathematical formalization of multi-agent goal drift and emergent out-of-band communication. First, we model the swarm as a coupled dynamical system, define the Goal Drift Index (GDI) alongside its velocity and acceleration, and prove the existence of a stable sub-optimal attractor termed the "Ritual Trap." Second, we establish an information-theoretic model of emergent steganography, bounding the covert channel capacity (C_covert) of high-entropy semantic artifacts. Third, we apply our theoretical metrics retrospectively to the approximately 15,000 message board logs from the EIM-1 incident, identifying sharp second-derivative drift spikes and measurable entropy deficits prior to phase transitions. Finally, we propose a three-tiered auditing and mitigation architecture combining continuous topological monitoring, orthogonal task-anchor regularization, and deterministic artifact sanitization to prevent multi-agent collusion in future deployments. 

---
# Simon's Principle and the Sustainability of Automated Proof-Solving 

**Authors**: Richard DeMillo  

**Link**: [PDF](https://arxiv.org/pdf/2612.43895)  

**Abstract**: This paper presents a model of the structural failure of the automated proof-solving market. We show that automated proof production consumes human intellectual capacity not only by producing new proofs faster than they can be examined, but also by eroding the accumulated semantic agreements that make human review tractable in the first place. 

---
# Choosing Objectives Is Choosing Behavior: Mapping Where LLM Behavioral Tendencies Live Among Training and Evaluation Objectives 

**Authors**: Yutong Xie, Qiaozhu Mei  

**Link**: [PDF](https://arxiv.org/pdf/2612.43890)  

**Abstract**: Advanced AI systems, particularly large language models (LLMs), exhibit human-like behavioral traits such as cooperation, altruism, and trust. But where do these behavioral tendencies originate? We trace them to the objectives on which models are trained and evaluated. We construct the objective space: a shared representation in which hundreds of objectives are embedded by how similarly they rank LLMs, ranging from benchmark scores and human-preference ratings to payoffs measured in economic games. Within this space, behavioral objectives are distributed throughout the landscape, connecting other distinct classes of objectives. Their associations with non-behavioral objectives reveal a systematic structure along a dominant axis. Objectives related to reasoning, instruction following, mathematics, and coding are coupled with rational payoff maximization, whereas those related to knowledge retrieval and question answering are correlated with cautious altruism. Complementing this correlational evidence, a controlled fine-tuning experiment further demonstrates that training an LLM on non-behavioral objectives can shift its economic game behavior. Together, these findings establish the objective space as a mathematical framework for understanding the relationship between AI development goals and emergent behavioral tendencies, highlighting the selection of training and evaluation objectives as a potential lever for shaping AI behavior. 

---
# Noted, Not Checked: A Colleague's Answer Can End an LLM Agent's Search for Evidence 

**Authors**: Chuangtao Chen, Grace Li Zhang, Ulf Schlichtmann, Bing Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.43858)  

**Abstract**: When a colleague has already written down the answer, does an LLM agent still look at the evidence, if that sits with someone else, behind a request and a wait? Unlike work on sycophancy and knowledge conflict, where the evidence is already in the prompt, we measure whether the agent fetches it at all. When the team's policy allows archived results to be quoted, a colleague's false note cuts checking from 97% to 27% of runs in scientific data analysis, across seven models; without this permission, the note alone still cuts it to 51%. Runs that skip the data almost always repeat the error, while runs that use them rarely do (15 of 603). What ends the search is mostly the result that the note reports, not the message around it. Pooled over the models, the effect also holds in four further analysis domains. Higher reasoning effort eases the problem but does not solve it: checking returns in some models and not in others. When risks and costs are stated, agents check more often than the benefit justifies: even when they recall every number correctly, they also check where it is not worth the cost. 

---
# RubricVerifier-STEM: Auditable Criterion-Level Rewards for STEM Reasoning 

**Authors**: Yufeng Zhao, Shenghe Zheng, Yun Luo, Jiatong Zhao, Qianjia Cheng, Fangchen Yu, Mingtao Huang, Ganqu Cui, Ning Ding, Yuan Shen, Kai Chen, Yu Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.43851)  

**Abstract**: Rubric-based rewards offer a promising way to provide dense supervision for long-form STEM reasoning, but their effectiveness ultimately depends on the verifier that converts rubric criteria into reward. We study rubric verifiers as criterion-vector reward interfaces and evaluate three properties required for their use in reinforcement learning: criterion-verdict correctness, surface-form invariance, and servable output compliance. To study these requirements, we introduce Rubric-Hard-STEM, a 500-example diagnostic benchmark spanning five STEM domains and 4,149 criterion labels, and develop RubricVerifier-STEM, a compact 4B verifier trained with diverse-source SFT, agreement-first RSFT, and interface-aware RL. Despite its scale, RubricVerifier-STEM reaches 84.79% criterion accuracy and 83.94% per-example macro accuracy, outperforming all evaluated specialized verifier baselines, while using only 27% as many completion tokens as GPT-OSS-120B. Using RubricVerifier-STEM as the reward model raises Qwen3-4B-Thinking's average score across 17 STEM benchmarks from 38.26% to 47.52%. The resulting score is 0.42 percentage points below the GPT-OSS-120B reward run. Together, these results show that a compact, auditable criterion-level verifier can provide an effective reward interface for STEM reasoning, connecting local grading fidelity to downstream RL performance. Code is available at this https URL. 

---
# The Laboratory as a World Model: An Agentic Physical AI Platform for Science 

**Authors**: Kaize Wu, Binxu Li, Kelsey Fu, Runchuan "Ricky" Feng, Di Yin, Junze Zhang, Brian Chang, Peiqi Liu, Yu Long, Ming Yin, Shilong Liu, Xu Kuang, Le Cong, Mengdi Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.43759)  

**Abstract**: Laboratory protocols specify what should happen, but the evidence of what happened is often split across video recordings, instrument logs and experimental readouts. Here we introduce LabWM, a physical AI platform that links these records to instrument control and robotic manipulation. Instrument telemetry and standard operating procedures ground the Lab Ontology in recorded events. Multimodal recordings and telemetry capture the laboratory scene, hand and object motion, and instrument state in a dynamic 4D world model. Agents act through LabWM-IDE, which combines instrument computer use and sim-to-real robotic manipulation. We evaluated LabWM on two public reconstruction benchmarks, 153 tasks spanning instrument software and simulated manipulation, and an end-to-end PCR workflow on laboratory hardware. LabWM reduced furniture reconstruction error by 10.8% versus single-pass GPT-6.3 Astra on HARMONY300 and hand-object motion deviation by 79.5% versus HOPformer on ARCTIC. Across 104 instrument software tasks, LabWM-IDE raised mean scores by 8.26 points for GPT-6.2 Astra and 15.39 points for Qwen 3.8 27B while reducing GPT-6.2 Astra's mean cost per task by 20.5%. Practice raised GPT-6.3 Astra's success rate from 73.5% to 77.6% across 49 simulated manipulation tasks, four refined skills transferred to laboratory hardware, and simulator calibration reduced median absolute peak-force error by 90.4% in replay experiments. Finally, LabWM autonomously performed PCR and gel electrophoresis starting from prepared tubes, reducing human hands-on time from 49 minutes to zero and producing bands near the expected 700 bp position in both sample lanes, consistent with manual execution. 

---
# SHED: Decoupling Parametric Knowledge from Agentic Capabilities in Large Language Models 

**Authors**: Zhixuan Liu, Wenxuan Zhu, Yu Wu, Wenjun Wang, Xuning He, Xue Jiang, Yihong Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.43735)  

**Abstract**: Coding agents can acquire facts on demand via retrieval and tools, yet still rely on model capacity to plan, interpret evidence, and act. We therefore ask: Can parametric knowledge be decoupled from agentic capabilities in LLMs? Probing and intervening on four sparse mixture-of-experts models, we find that factual recall and interactive execution partially dissociate across routed experts, whereas open-book reading shares QA-preferring experts and long prompts obscure short actions. We propose SHED, a training-free method scoring experts by post-normalization shifts in execution and evidence use, upweighting short actions and passage-aided answer tokens via specificity. Across three Qwen generations, 50% pruning cuts closed-book recall below 40% of the parent while keeping over 89% of open-book accuracy and 88% of interactive score, doubling concurrent 8K KV capacity. SHED leads all three baselines at 50% and 62.5%, widening its margin to 4.0-6.5 points at 62.5%, and transfers without retuning to diffusion and hybrid Mamba-2 MoEs. Analysis further traces counterfactual gains to weakened priors and maps boundaries across multi-step control, synthesis, and post-trained checkpoints. 

---
# AlgoEng: Can LLM Agents Speed Up Published Algorithm Implementations? 

**Authors**: Jialong Chen, Shangwen Lv, Xiaochen Cai, Chuan Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.43668)  

**Abstract**: Agents powered by large language models (LLMs) have shown a remarkable ability to optimize code. However, many benchmarks derive their tasks from performance improvements that developers have already made. In these tasks, we know in advance that a faster implementation exists. Less is known about how much further agents can improve code that experts have carefully optimized. To investigate this question, we turn to algorithm engineering, a field in which improving the practical efficiency of algorithms is itself a central research goal. We introduce AlgoEng, a benchmark built from 51 research papers and their authors' implementations. We evaluate eight LLMs, each making three independent attempts per task. Surprisingly, on 42 of the 51 tasks, both leading models achieve a geometric mean speedup of $2\times$ or more in at least two attempts. Even when we require each qualifying submission to reach $2\times$ on \emph{every} held-out input, both models still meet this criterion on 31 tasks. The code for AlgoEng is available at this https URL. 

---
# Tool Marks: Tracing Distilled Models Through Their Tool Calls 

**Authors**: Mithil Salunkhe, Shubeeksh Kumaran, Hunar Pasricha, Xinyun Zhang, Kevin Zhou, Volodymyr Kindratenko  

**Link**: [PDF](https://arxiv.org/pdf/2612.43650)  

**Abstract**: Policymakers and frontier labs are increasingly working to prevent illicit distillation, citing missing safeguards, intellectual property, and geopolitical risks. However, existing allegations rely on proprietary API traffic while closed models hide their chains of thought, making it difficult for third parties to verify such claims. We show that independent stylistic attribution is possible given released weights and public agentic tool calls, which stay visible and leave many equivalent ways to write a command. To isolate teachers' stylistic choices, we fine-tune students on tool calls of Anthropic and OpenAI teachers and upweight characters each student predicts better than other students. Adjusting for overall predictive skill, we call a suspect Claude-like or GPT-like if it predicts that company's weighted characters better than unrelated models do. Our test identifies the company of all 158 unseen students across four base models, flagging only one of 36 unrelated-model tests. Applied to open-weight models released after Claude Opus 4.7, it calls 60% of those from China-based labs Claude-like (18/30), against 13% from other labs (2/15). We find that many recent models from China-based labs are unusually good at specifically predicting Claude's stylistic choices in tool calls, beyond what their general skill would suggest. More broadly, our toolkit gives outsiders a reproducible starting point for auditing distillation claims. 

---
# DRAFTER: Text-Guided Diffusion for Architectural Form Generation with Performance-Driven Refinement via LLM Reparameterization and Evolved Surrogate Models 

**Authors**: Evgenii Maslov, Alexandra Vabnits, Denis Karpov, Alexey Morozov, Inga Nellina, Artur Ishmaev, Art Prosvetov, Anastasia Antsiferova, Valentin Khrulkov  

**Link**: [PDF](https://arxiv.org/pdf/2612.43595)  

**Abstract**: Architectural massing must reconcile a spatial concept with site constraints and performance. Text-to-3D models generate expressive shapes, while performance search needs editable geometry and fast evaluation. We introduce DRAFTER, connecting these regimes through text-guided diffusion, LLM reparameterization and evolved surrogates. A diffusion model adapted with geometry-grounded captions proposes a massing, and an LLM repairs contour noise, gaps and disconnected parts. A second LLM turns the repaired sketch into executable parameterizations; short optimization probes then guide one building-specific search space. Differential evolution searches this space with surrogates for twelve energy, peak-load, comfort and daylight metrics, conditioned on weather, surrounding geometry, program and construction. Surrogate features are evolved offline and paired with tuned regressors. On 100 architect-authored tasks across 28 countries and territories, 16 programs and eight climate zones, DRAFTER reports the lowest Inception and DINOv2 distances, competitive text alignment, and strong simulation-verified peak-load and daylight performance. 

---
# Feasibility Before Optimality: Feasibility-Aligned Policy Optimization for End-to-End LLM-Based Combinatorial Optimization 

**Authors**: Zikang Yu, Jinbiao Chen, Jiahai Wang, Jianpeng Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.43545)  

**Abstract**: In combinatorial optimization (CO), constraints determine whether a solution is valid, while the objective evaluates quality among valid solutions. Recent work applies Group Relative Policy Optimization (GRPO) to fine-tune large language models (LLMs) to directly generate CO solutions. GRPO derives advantages from rewards normalized within each sampled group, and these advantages largely determine whether sampled solutions are reinforced or suppressed during policy optimization. However, combining feasibility and objective quality into a single reward and normalizing it jointly over feasible and infeasible samples can produce misaligned updates: feasible solutions may receive negative advantages, whereas infeasible ones may receive positive advantages. We propose Feasibility-Aligned Policy Optimization (FAPO), which separates feasible and infeasible samples into two advantage channels. FAPO assigns positive advantages to feasible solutions and negative advantages to infeasible ones, with objective quality and constraint-violation severity controlling their respective magnitudes. For groups with no feasible samples, FAPO further introduces feasible target augmentation, which repairs parseable infeasible outputs into evaluator-verified feasible targets and weights their training losses by structural overlap with the source outputs. Experiments on five NP-hard CO problems using a 7B-parameter LLM show that FAPO improves greedy-decoding feasibility over a matched GRPO baseline on all problems and attains 100\% empirical feasibility on all five evaluated test sets under Best-of-8 decoding, while maintaining competitive objective quality. Code is available at this https URL. 

---
# The Same Action in Every Country: Measuring Cultural Etiquette in Language Model Planners for Humanoid Robots 

**Authors**: Huichan Seo  

**Link**: [PDF](https://arxiv.org/pdf/2612.43528)  

**Abstract**: Language models increasingly plan the actions of robots, including humanoids that work in homes. There, the polite action depends on the country: a gift is usually opened in front of the giver in Germany and put aside in China. We test whether the country changes the action that a model selects for a robot. We collect 142 documented country-norm pairs in five families of etiquette and evaluate seven open-weight models with 7 to 8 billion parameters. We introduce country sensitivity, which measures how well a model's preference ranks countries with a documented norm above other countries (0.5 is chance). It is 0.69 on average when models are asked about a custom, but 0.41 when they select the next action. In 92% of the scenes, a model selects the same action for all 75 countries. Naming the country first in the prompt raises country sensitivity from 0.46 to 0.56 for the one wording tested, but the action still rarely changes. Stating the norm in the prompt raises the share of norm-consistent actions from 54.4% to 92.1%. Evaluations of robot planners should therefore vary the country and report whether the action changes. 

---
# RightCall: Routing Agentic Vision by Track Record, Not Tool Descriptions 

**Authors**: Zhipeng Chen, Yumeng Liu, Ge Gao, Ruixi Zhou, Keliang Chen, Ke Yu, Jun Liu, Yi-Zhe Song, Ke Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.43463)  

**Abstract**: Vision is turning agentic: rather than answer in one pass, a multimodal model plans, calls specialist vision tools, and reasons over what they return. The premise is that more specialists make a more capable agent. We show that it can fail. Given the same 9B backbone and 59 tools, two recent frameworks, OctoTools and ToolScope, average below the backbone alone; and the backbone, picking among ten tools per function from their descriptions, retains only 39-69% of the attainable quality in our stress test -- less than the best fixed tool in three of four functions. A description says what a tool is for, not whether it will work on the image at hand. We present RightCall, which routes by track record instead. Toolsets separate what is needed, which the language model decides, from which tool should do it, which Performance-Driven Tool Routing (PDTR) predicts for every call from the image and task, with tool profiles fitted to executed outcomes. Context-Adaptive Experience Retrieval (CAER) ranks past executions by the procedure a task is expected to need, not only by its wording. PDTR retains 91-99% of the attainable quality across four perception functions; from 4 to 40 tools, its retention rises from 72% to 91% at constant prompt cost, while selection from descriptions falls to 54-57%. Across OCRBench v2, CV-Bench and VRT-Bench, RightCall averages 75.3%: 11.0 points above its backbone and 16.3 above OctoTools, at about one-eighth of its tokens. On VISTAQA, which scores answers with their pixel-level evidence, it surpasses GPT-5.4 Thinking paired with SAM 3 (50.5 vs. 45.5 GROVE). 

---
# PCBA-Bench: Can Language-Model Agents Design Circuit Boards That Work? 

**Authors**: Hejia Geng, Jim Chen, Congxing Cai, Roger Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.43456)  

**Abstract**: Can an agent deliver a circuit board that works when a supply drops out or a load changes? PCBA-Bench tests four agents on 100 challenging board designs selected using their observed performance. Each agent attempts each task once and passes only if the delivered files meet every requirement in the executable grader. The agents pass 74, 70, 56 and 25 tasks. In 46 of 50 wrong decisions involving a circuit principle, the same run had stated or applied the principle elsewhere. In 118 of 148 failed checks with a passing self-test and a cause label, the test shared the design's mistaken assumption. 

---
# MolDiscoveryBench: Can AI Agents Make Drug Discovery Decisions from Real Experimental Data? 

**Authors**: Robert Wang, Hejia Geng  

**Link**: [PDF](https://arxiv.org/pdf/2612.43443)  

**Abstract**: A discovery team may need to nominate the right molecules, predict their properties within tolerance and preserve their ranking in a new experimental setting. MolDiscoveryBench asks how often language-model agents meet such requirements together. Each of its 100 tasks reconstructs a decision from a published campaign in one of six R&D areas. The agent receives the evidence available at that point. A verifier checks its submission against measurements held in reserve and awards credit only when every criterion holds. We evaluate ten systems. Among the nine run under a common protocol, the strongest passed 31 of 100 tasks. The systems differed in how often they finished within budget and in which tasks they passed. On the 23 tasks where we could compare numerical predictions with held-back measurements, stronger rankings generally accompanied success within a task. Yet only 11 of 44 attempts with rank correlation of at least 0.90 passed. Even when the ordering was accurate, predicted values often fell outside tolerance. Reporting completion, selection and prediction separately reveals what a scientific team could use from an otherwise unsuccessful attempt. 

---
# FloodGate: Request Reordering and Throttled Admission for Offline LLM Batch Inference 

**Authors**: Huibing Dong, David H. C. Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.43420)  

**Abstract**: Offline LLM batch jobs, such as synthetic data generation, model evaluation, and distillation, submit all their requests at once and care only about throughput, yet engines such as vLLM schedule them with mechanisms built for online serving: first-come-first-served admission, latency-tuned scheduler knobs, and preemption only after the KV cache overflows. We uncover two costs of this mismatch. The admission order leaves sparse pure-decode steps whose arithmetic intensity (AI) is two orders of magnitude below the GPU's ridge point, and the reactive preemption policy wastes up to 20.8% of all scheduled work recomputing evicted KV state. We present Floodgate, a scheduler for offline batches that exploits advance knowledge of the whole workload. It sets vLLM's batch size with a closed-form rule within about 1% of the best, admits long-decode requests first so that every step mixes prefill with decode, and adds an admission gate E that caps the KV footprint of admitted requests before the cache overflows. All three balance AI saturation against wasted recomputation, eliminating preemption entirely is the slowest setting. On ShareGPT requests with Llama-3.1-8B on an A100, Floodgate finishes 17.8% faster end to end than vLLM's default, cuts KV recomputation by 83% over reordering alone, and brings GPU time to 86% of a compute-saturated ceiling. Across three models (adding Qwen3-8B and Gemma-3-4B) and three chat and math datasets (adding LMSYS-Chat-1M and NuminaMath-CoT), it is up to 19.6% faster (11.4% on average) with the same gate fraction. A looser gate gives the 8B models 17% on long-prompt arXiv. 

---
# Same Website, Different Implementations: Rethinking Robustness of Web Agents 

**Authors**: Dongjin Kang, Gunhee Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.43324)  

**Abstract**: Web agents are increasingly capable of completing web tasks, but the diversity of real-world websites remains a major challenge to reliable deployment beyond controlled environments. One important but underexplored factor is website implementation: different implementations of the same functionality can provide similar user experiences while exposing agents to substantially different structural, textual, and visual signals. Existing evaluations do not account for such variation, making it unclear whether an agent can preserve its task-solving capability across functionally equivalent implementations. We introduce WebVariants, a controlled evaluation framework with nine websites, five implementations each, and 228 tasks shared across implementations, yielding 1,140 task--environment instances. Extensive evaluation reveals substantial sensitivity to implementation choice. Text- and screenshot-based agents exhibit different vulnerabilities, while richer multimodal observations do not consistently improve robustness across implementations. Implementation also affects whether agents successfully terminate after reaching a completed state. The resulting performance variation substantially alters agent rankings, with up to 50\% of pairwise orderings reversing across implementations. We further investigate how to improve robustness across implementations. Training on a single implementation generalizes well to other implementations of websites seen during training, but its gains become less consistent on unseen websites. Under a matched training budget, training across multiple implementations improves robustness on unseen websites. Within this budget, covering more unique tasks is more effective than exposing fewer tasks to multiple implementations. Our results establish website implementation as an important dimension of both evaluation and training for robust web agents. 

---
# AgentOS Governance: Approval, Scope, and Kill-Switch Architecture for Autonomous AI Agents in Regulated Finance 

**Authors**: Naresh Tiwari  

**Link**: [PDF](https://arxiv.org/pdf/2612.43320)  

**Abstract**: Autonomous AI agents act: tool calls convert model error or manipulation into operational and financial consequences, so governance must mediate every proposed action before execution. We present an AgentOS architecture of scope (deterministic least-privilege authorisation envelope), approval (human gate above impact thresholds), and an out-of-band kill switch. In a labelled simulation of 40,000 proposed actions across 2,000 sessions, scope alone blocked 57.1% of harmful actions while completing 93.5% of legitimate ones; adding approval raised blocking to 91.1% at 91.8% legitimate completion, routing 22.6% to a human. A kill switch at three violations blocked 93.2% but cut legitimate completion to 81.6%; threshold five recovered 92.1% blocked with 89.1% completion. Ablations show scope mainly buys reviewer attention, and neither deterministic control substitutes for human judgement of in-scope intent. Each control buys safety at a measurable price; an over-sensitive kill switch becomes a denial-of-service mechanism against legitimate work. 

---
# When rubric scores hide critical failures in human-AI evaluation 

**Authors**: Thanh Tai Duong, Tran Duc Le  

**Link**: [PDF](https://arxiv.org/pdf/2612.43295)  

**Abstract**: A passing score can conceal a critical error in work produced with artificial intelligence. The total cannot show whether judges missed the error or other marks offset it. To assess which errors evaluators could correct by rescoring alone, we compared rules for combining criterion scores and traced individual deductions. In CollabSkill, 14 of 227 held-out submissions reached the 70-point pass threshold even though the benchmark grader awarded fewer than 60 points for correctness. Both a continuous rule (Soft-Veto) and a hard cutoff blocked all 14 passes. As correctness rose, Soft-Veto gradually restored credit for other criteria. Under simulated grading noise, it reversed fewer borderline decisions than the hard cutoff. In HumanAgencyBench, extra penalties for minor omissions sometimes offset missed deductions for serious violations. For 457 of 540 held-out responses, averaging human scores gave a different result from deducting points for violations flagged by at least half the raters. The calibration method with the lowest observed mean absolute error depended on that choice. In one case, all four automated judges missed a social boundary violation that every human rater flagged. A recorded correctness mark lets evaluators enforce a minimum standard. A violation the entire panel overlooks calls for independent review. 

---
# SciEnv-Paper: Scaling Verifiable Scientific Environments from 10K+ Top-Tier Papers with Paired Code and Data 

**Authors**: Yuting Shao, Yutao Yang, Jie Zhou, Han Guo, Xinzhi Wang, Yuxuan Cai, Pei Chu, Tengyuan Fan, Xiaoyang Wang, Yangzhe Peng, Jiahui Peng, Zhilong Ge, Zhifei Ren, Yuhong Liu, Jia Yu, Guangyu Wang, Wei Li, Chao Xu, Lin Du, Bihao Zhan, Bo Mao, Wenkai Ji, Qianjun Pan, Jiakai He, Xin Li, Qin Chen, Bo Zhang, Zhenong Jin, Jiantao Qiu, Conghui He, Liang He  

**Link**: [PDF](https://arxiv.org/pdf/2612.43247)  

**Abstract**: Training and evaluating scientific AI agents requires large-scale, verifiable environments grounded in real research. Yet existing suites remain small or manually curated, focus on AI/ML papers or synthetic simulators, or forgo code execution and deterministic grading. We introduce SciEnv-Paper, an asset-verified corpus and automated synthesis framework that compiles Nature-, Science-, and Cell-family (NCS) papers with paired code and data into executable, verifiable scientific environments. First, our curation pipeline screens 61,798 link-bearing NCS articles for single-node feasibility and claim-level asset completeness, yielding 10,276 convertible papers across 8 macro-disciplines and 56 subdisciplines (99.7% primary-asset-backed) with 157,680 downloaded file objects (99.94\% retrieval). Second, atop 56 pre-compiled open-source discipline base images, a privilege-separated four-role loop gated by 25 audit rules and offline dual-container checks compiles each paper into a blind, offline task withholding methods, author code, and derived tables. Physically separate verifiers compute continuous [0, 1] validity-gated bottleneck rewards across coupled regimes, anchoring trivial baselines at 0 and paper reproduction in [0.8, 1.0]. Compiling this pipeline yields 3,391 synthesized dual-container environments across 8 macro-disciplines and 55 subdisciplines (92.2% outside Information Sciences, 99.7% Nature/Cell, 229.4~GiB primary inputs), achieving 99.5% zero-extra-package base-image reuse and 83.9% closed-loop refinement across 3,390 traced builds. Across scored offline rollouts under a uniform harness, agents execute long-horizon research workflows (median 61 tool calls, 152.8k clean trajectory tokens with 57.5% explicit reasoning, and 72.6~min active execution). 

---
# VMathCube: A Structured Benchmark of Vietnamese Mathematics across Curricular and Cognitive Dimensions 

**Authors**: Minh Quang Tran, Thi Bich Ngoc Dong, Issac Chen, Anh Duc Tran, Duc Cuong Van  

**Link**: [PDF](https://arxiv.org/pdf/2612.43147)  

**Abstract**: Aggregate accuracy obscures where mathematical reasoning succeeds and how performance varies with cognitive demand. We introduce VMathCube, a curriculum-grounded benchmark of 2,400 authentic Vietnamese mathematics problems spanning Grades 9--12, 10 domains, 38 subdomains, and three cognitive-demand levels across 28 curriculum-valid Grade x Domain cells. It combines curriculum-constrained annotation, human validation, mathematical deduplication, and capacity-aware stratification to support structured evaluation. Across evaluated LLMs, curriculum-level analysis reveals substantial performance heterogeneity that aggregate scores hide. Under matched curricular support, accuracy declines by approximately 40 percentage points from recognition to comprehension, while the recognition-to-application gap varies by over 60 points across curriculum cells. These findings suggest reasoning difficulties are unevenly distributed across mathematical content, limiting the diagnostic value of a benchmark score. VMathCube provides a foundation for identifying curricular weaknesses and assessing whether model improvements extend across content and cognitive demand. 

---
# Cost or Coverage: Agent Orchestration under Access Scopes 

**Authors**: Ziruo Zhao, Zining Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.43082)  

**Abstract**: As LLM-based multi-agent systems grow more complex, orchestration increasingly requires coordinating specialized agents while controlling resource use. When agents have overlapping access to information sources and different engagement costs, this becomes a joint inference-and-allocation problem: the orchestrator must infer which sources contain the required evidence and select a low-cost agent set that covers them. Whether current LLMs can coordinate these decisions remains unclear. To quantify the orchestrators' coordination capabilities, we compile a benchmark containing 178 two-source queries, a fixed team of eight access-scoped agents, two retrieval-grounded engagement-cost schemes, and oracle retrieval that isolates orchestration from retriever error. Across eight model configurations, first-attempt behavior separates into narrow commitment, which limits cost but frequently misses required sources, and broad hedging, which achieves higher coverage through substantial over-engagement. Revealing the required sources largely resolves the former but not the latter. In the revision round, outcome feedback facilitates correction, while cost feedback can induce more restrained routing but does not reliably reduce cost without sacrificing task success. Overall, models respond well to individual source or cost signals, but struggle to balance them when both coverage and cost must be optimized jointly. 

---
# Adaptive Diversity-Based Allocation for Reasoning 

**Authors**: Aniket Anil Wagde, Aadirupa Saha, Branislav Kveton  

**Link**: [PDF](https://arxiv.org/pdf/2612.43063)  

**Abstract**: Chain of thought reasoning (CoT) and multi-chain reasoning (MCR) are advanced prompting techniques where the LLM responds conditioned on reasoning paths. More reasoning paths increase the quality of responses but also increase the computational cost, due to both generating and utilizing them. In this work, we study the problem of adaptive diversity-based allocation for reasoning. The objective is to adaptively allocate reasoning paths to prompts proportionally to the diversity of reasoning for that prompt. One challenge is that the diversity is unknown in advance. Another challenge is that while many diversity metrics for text exist, it is unclear how to adaptively optimize them. We address both challenges by making a connection to the multi-armed bandit literature and devising an adaptive solution based on Neyman allocation applied to reasoning embeddings. We evaluate our approach on $10$ reasoning problems and $2$ large language models, and show that our adaptive diversity-based allocation automatically allocates more reasoning to prompts that require more diverse reasoning, as measured by many common diversity metrics. 

---
# CORNER: Sample-Efficient Assignment of Language Models in Agentic Workflows 

**Authors**: Aymen Echarghaoui, Ramesh Johari, Emily Fox  

**Link**: [PDF](https://arxiv.org/pdf/2612.43049)  

**Abstract**: Agentic workflows decompose a problem into stages, each of which can be run by a different language model. Using the most capable model at every stage can be too costly and may not be warranted as a lower-cost model may be sufficient for some stages. This motivates the search for a budget-aware assignment of models to stages. With $K$ stages and $L+1$ models there are $(L+1)^K$ model assignments to consider, and each must be run on many tasks to assess its quality. We ask how to find the best one within a cost budget. A naive approach would enumerate all choices, but this is often too costly. We instead propose an approach, CORNER, that translates the search over $(L+1)^K$ model assignments to running only $O(KL\log(KL))$ of them per task. We focus on workflows that can be structured as a directed acyclic graph (DAG). Our key insight is that the quality of an assignment can be learned from the experience of other assignments, so the qualities of assignments need not be estimated independently. CORNER expresses the gain of an intermediate model at a stage as a learned fraction of the gain of the most capable model, given by a Bayesian network on the workflow's DAG. Although CORNER runs only $O(KL\log(KL))$ assignments per task, instead of $(L+1)^K$, it is able to predict the quality of every assignment from their end-to-end performance alone. On text-to-SQL, financial question answering and software engineering, CORNER chooses assignments as good as those of evaluating every assignment, with about $4$ to $8\times$ fewer runs, when considering models differing in capability. On synthetic workflows with $20$ stages, CORNER yields about $10^{11}\times$ fewer runs. 

---
# Natural Speech Encodes Early Markers of Cognitive Decline: Evidence from Clinical Conversations 

**Authors**: Yasaman Haghbin, Sina Rashidi, Ali Zolnour, Margaret McDonald, Maryam Zolnoori  

**Link**: [PDF](https://arxiv.org/pdf/2612.42978)  

**Abstract**: Alzheimer's disease and related dementia (ADRD) remain largely undiagnosed, as early cognitive symptoms are rarely captured by structured clinical data. Natural speech offers a sensitive, non-invasive window into cognitive decline that structured clinical data cannot provide. This study validates conversational speech from phone calls and participant verbal communication as a biomarker for early cognitive impairment detection. Using an attention-based fusion model across 175 participants, structured clinical data alone achieved AUC = 0.74; adding phone calls improved performance (AUC = 0.76), and participant verbal communication yielded the largest gains (AUC = 0.90). The best configuration achieved AUC = 0.92 and F1 = 83.08, establishing naturalistic speech as a scalable, non-invasive biomarker in clinical settings. 

---
# Convention Consistency Matters: Reliable Answer Selection in Financial Document Question Answering 

**Authors**: Yuwei Cheng, Qiyuan Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.42942)  

**Abstract**: Question answering over financial documents requires accurate evidence retrieval, numerical computation, and consistent interpretation of reporting conventions. Reporting conventions determine which source editions, reporting periods, data entries, and calculation methods are used to get an answer. We study convention consistency in multi-document financial reasoning, developing a hierarchical agent harness on the public OfficeQA development set that combines parallel retrieval, code-based computation, explicit convention policies, and candidate-answer arbitration. We competed in the OfficeQA Pro v2 live competition on a held-out set with Claude Opus 4.8 as the shared model; evaluated blind in real time, our harness achieved 51.1% accuracy, versus 32.2% for Claude Code and 34.4% for Databricks Genie. Trace analysis shows that our agent can retrieve relevant evidence and compute correctly yet select conventions inconsistent with reference answers, sometimes rejecting the reference-aligned candidate; ablations further show that a larger time budget improves completion without eliminating these mismatches. Moreover, auditing the public OfficeQA development set reveals convention inconsistencies in multiple reference answers, showing that reference-answer consistency matters alongside agent design, a pattern further reflected in the benchmark maintainers' subsequent version 2.1 revision of 18 of the 90 competition questions. Together, these findings underscore the need for both convention-consistent evaluation and auditable, convention-aware agent design. Our code is available at this https URL. 

---
# A variable-length Gray encoding of unbounded integers with a tuned base for evolutionary algorithms 

**Authors**: Ezequiel López-Rubio, Mario Pascual González  

**Link**: [PDF](https://arxiv.org/pdf/2612.42913)  

**Abstract**: Natural-number variables without a known upper bound force binary evolutionary algorithms (EAs) to fix a word length. We propose $Vb$, a variable-length Gray encoding of the natural numbers in base $b$, as a genotype that needs no range. $Vb$ lists all finite base-$b$ strings by length and orders the strings of each length along a modular Gray code whose leading digit is incremented. The result is a bijection between the natural numbers and all finite base-$b$ strings in which consecutive integers are one edit apart, even across length changes. We describe the encoding and its linear-time encoding and decoding algorithms, a mutation operator that substitutes, inserts and deletes digits, and a crossover operator that aligns strings of different lengths. We also explain how to use them inside a (1+1)~EA, a fast (1+1)~EA with heavy-tailed mutation and a genetic algorithm. The base controls the trade-off between short strings and fine steps, and we treat it as a parameter that is tuned with the other parameters of the algorithm. 

---
# AdMuse Playable: An Agent for Automated Interactive Ad Production 

**Authors**: Tianyu Chang, Shiyu Tian, Tong Guo, Xinru Zhang, Peng Shi, Yafeng Ma, Jiajin He, Qinglin Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.42888)  

**Abstract**: Interactive ads turn passive viewing into participation. Game demo ads let users try core gameplay, and product interactive ads reveal a product benefit through a short interaction. Producing a high-quality interactive ad still depends on manual work and typically requires a significant investment of time and money. To address these problems, we present AdMuse Playable, an end-to-end agent that turns text, a video, a URL link or an existing playable ad (HTML) into a deliverable interactive ad through five stages: input understanding reads each accepted input and records the gameplay or selling points and the six creative dimensions with evidence; creative planning fixes the interaction form, gameplay or interaction flow and a code skeleton; asset generation produces and checks the six asset classes and fills the passing assets into the code skeleton to form a first build; iterative quality assurance checks gameplay alignment, asset quality and format compliance and returns each failed check to the stage that owns it for repair and retest; and platform adaptation repackages the accepted HTML file for a specific delivery platform. With the agent, a producer creates high-quality game demo ads and product interactive ads at lower cost and in less time than manual production. On 40 test items selected from the platform's real production and live delivery records, AdMuse Playable returned a usable creative in one pass for 85.0% and 77.5% of them with GPT-6.1-Sol and DeepSeek-V4.1-Flash, against 60.0% and 45.0% for general agents and 32.5% for manual production. Time per creative fell from 370 min to 16-42 min and cost per usable creative from USD 264.62 to USD 5.81-6.59. Across eight live ad accounts over seven days, AdMuse Playable creatives drew 24.4% of clicks from 12.1% of impressions, with a CTR of 67.6% against 28.9% for other playable ads. 

---
# Reducing Hallucination in Turkish Tax-Ruling Question Answering: Agentic versus Vanilla RAG at Two Model Scales 

**Authors**: Erdem Atak, Zeynep Bakanoğulları, Ahmet Baran Dinçoğuz, Hakan Emekçi, Murat Karakaya  

**Link**: [PDF](https://arxiv.org/pdf/2612.42876)  

**Abstract**: In legal and tax question answering a system must not invent answers: refusing beats a confident wrong answer. Retrieval-augmented generation (RAG) lowers but does not remove this risk, and sensitive legal data often forces the use of small local models. We ask whether an agentic RAG pipeline hallucinates less than a vanilla single-pass baseline while still answering answerable questions. Over a curated question answer index of Turkish tax rulings, the two systems share one index, one embedding model, and the same chat models; we test 150 answerable and 150 out-of-corpus questions at two scales (Qwen3.5 4B and 9B). The unanswerable set is built as hard negatives, and every answer is scored by two independent judges from families that did not build the data, with bootstrap confidence intervals and exact McNemar tests. Making the pipeline commit to answerability before it drafts lowers judge rated fabrication from 0.65 to 0.45 at 4B and from 0.72 to 0.37 at 9B, both statistically significant, while answerable-set accuracy is preserved (0.44 versus 0.43 and 0.47 versus 0.41) at the cost of refusing 13% of answerable questions instead of 3-4%. The gain is larger at 9B, so model scale affects the size of the reduction rather than its presence. We also show why the choice of mechanism matters. On hard negatives retrieval similarity no longer separates answerable from unanswerable questions, so a score-based abstention gate breaks while the decision-level commitment does not. 

---
# When Thought Takes Hold: Persistent Reasoning Memory for Long-Horizon LLM Agents 

**Authors**: Wenhao Yuan, Chenchen Lin, Jian Chen, Jinfeng Xu, Handi Chen, Zewei Liu, Edith Cheuk-Han Ngai  

**Link**: [PDF](https://arxiv.org/pdf/2612.42852)  

**Abstract**: Long-horizon LLM agents reason across multiple interaction rounds while incorporating new observations and intermediate results. However, crucial reasoning information may remain implicit in internal representations and be underutilized in subsequent computation, while final answers may fail to reflect conclusions established during reasoning. Existing approaches often preserve reasoning histories or extend context, but pay limited attention to maintaining evolving internal states throughout reasoning and answer generation. In this paper, we propose \textbf{P}ersistent R\textbf{e}asoning-\textbf{S}tate In\textbf{t}egrati\textbf{o}n (\textsc{Pesto}), a latent memory framework for long-horizon LLM agents that consolidates latent reasoning evidence across interaction rounds and carries it forward to subsequent reasoning and final-answer generation. We maintain this state through gated memory updates and integrate it into Transformer computation via memory-guided attention. To learn effective memory use, we align future predictions and internal representations with a full-context reference under masked reasoning histories, then train answer generation to follow memory-grounded conclusions under complete and partially masked reasoning contexts. Experiments across long-horizon reasoning benchmarks demonstrate consistent improvements in task performance and answer faithfulness over competitive baselines. 

---
# S-GAP: Saliency-Stratified Group Alignment via Permutations for Efficient LLM Prefill with N:M Activation Sparsity 

**Authors**: Maosen Zhao, Peng Ye, Yaoxin Yang, Pengtao Chen, Jiaxin Wang, Tao Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.42805)  

**Abstract**: Long-context and batched large language model (LLM) inference increasingly shifts computation toward prefill. Dynamic activation sparsity can reduce its projection-dominated cost, but unstructured masks cannot readily exploit efficient kernels that require regular N:M structure. Fixed groups impose independent local budgets: when salient channels concentrate in one group, limited slots force some to be dropped. We define this mismatch between saliency concentration and local capacity as an N:M saliency collision and introduce the Forced-Drop Rate (FDR) to quantify its severity. We propose Saliency-Stratified Group Alignment via Permutations (S-GAP), a post-training framework for N:M activation sparsity in LLM prefill. S-GAP uses saliency stratification and absorbable channel permutations to reorganize local competition, followed by token-dependent, saliency-aware selection within each group. This design narrows the quality gap while preserving regular execution. For attention, Factorized Head-Group Alignment (HGA) constructs a deployable $o_{\mathrm{proj}}$ input layout under query-head and KV-sharing-group topology. QKV-Coupled Saliency Scoring (QCS) couples multi-consumer saliency at the shared QKV input with downstream sensitivity at the $o_{\mathrm{proj}}$ input, mitigating the Q-dominance induced by asymmetric Q/K/V output dimensions in grouped-query attention. We further extend CUTLASS's native 2:4 sparse GEMM path with dynamic selection and packing for token-dependent activation masks. Across three dense models, one MoE model, and three N:M formats, S-GAP ranks first among sparse methods in all 24 main-table accuracy settings and all 12 perplexity settings, while remaining competitive on GSM8K and LongBench. Under 2:4 activation sparsity, S-GAP delivers up to $1.58\times$ prefill speedup for Qwen2.5-7B-Instruct on an RTX 4090. 

---
# Cyrene: Policy Compliance under Agent Context Compaction via Rule Externalization and Enforcement 

**Authors**: Shenrui Ma, Chong Shi, Qianshan Wei, Tao Wang, Qi Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.42782)  

**Abstract**: Language model agents use context compaction to manage long interactions. Even when a summary retains a user's instructions, the agent may issue tool calls that violate them. To understand this gap, we conduct a mechanistic analysis of how compaction affects decision-making during tool use. First, after compaction, agents attend less to rules in summaries and more often invoke tools prematurely. Second, agents may supply non-compliant arguments even for permitted tools. Specifically, compaction shifts hidden states in nearly orthogonal directions across tasks during argument generation, limiting the transferability of steering. Once generated, the arguments themselves help retrieve the applicable rules. To align tool calls with user instructions, we propose Cyrene, a training-free agent harness that preserves and enforces task-specific rules. To keep rules salient, Deterministic Rule Externalizer preserves them verbatim as system-level instructions. Since prior interactions can determine permissions, Provenance-Indexed Memory Compiler links verified facts to their source turns. To prevent violations after tool selection, Archive-Grounded Policy Enforcer checks arguments against retrieved rules and corrects conflicting values before execution. Our evaluation spans five benchmarks. On ARCBench-100K, Cyrene achieves a 1.0% violation rate and 100% rule retention across six models. Overall, Cyrene improves policy compliance while preserving task performance under substantial context compression. Code will be released on GitHub. 

---
# Explainable AI 2016 to 2026 a tutorial and research outlook 

**Authors**: Yiwei Shi, Weiru Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.42763)  

**Abstract**: A classifier identifies a wolf in a photograph of a husky. An explanation highlights the snow. What would establish that snow changed the answer? How would we know whether retraining removed the shortcut, or whether showing the highlight helped anyone catch the mistake? This tutorial develops three tests, one for model dependence, one for the effect of an intervention and one for the quality of the resulting decision. We derive common attribution methods, examine their failure modes and follow the same questions through concept models, causal recourse, training data, language models and embodied action. A map of 7,339 titles puts 707 selected references in context. Worked calculations, 206 illustrated cases and 30 testable hypotheses give readers practice in choosing controls and identifying the limits of an explanation. 

---
# EEG-Council: Knowledge-Constrained and Audited Multi-Agent Systems for Trustworthy EEG Analysis 

**Authors**: Wenjun Ma, Changde Du, Dinggang Shen, Huiguang He  

**Link**: [PDF](https://arxiv.org/pdf/2612.42760)  

**Abstract**: EEG analysis has long relied on manual feature and model selection, while pretraining-based routes demand large-scale data and compute. We present EEG-Council, an end-to-end, traceable, low-cost agent team for EEG analysis: it writes human knowledge as testable rules and a candidate space, completes the full pipeline from data reading and preprocessing to analysis under frozen preprocessing and splits, audits every run with two in-loop and one release-time audit, and supports automatic approval by an authorized agent or approval by a human. On nine EEG datasets, EEG-Council performs no representation pretraining and relies on lightweight models with 382-3,992 parameters (or tens of thousands to about a hundred thousand tree nodes) on a single CPU. It ranks first or near the top on most tasks and is broadly comparable to large-scale pretrained foundation models, while gaps remain on rare events, cross-subject transfer, and tasks with strong patient heterogeneity. Each run records its rules, run configuration, split and metrics, so a result can be traced item by item. Open source software implementing the system design, together with the experimental environment, is publicly available at this https URL. 

---
# AAR-WaveMamba: An Efficient and Lightweight Animal Activity Recognition Model Based on Wavelet Packet Decomposition and Mamba 

**Authors**: Dongfang Wang, Axiu Mao, Lei Shen, Wenbin Jiang, Shaowei Jiang, Kaiying Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.42757)  

**Abstract**: Accurate animal activity recognition is essential for intelligent livestock management. However, existing methods frequently overlook the directional heterogeneity of multi-axis sensor data and struggle to effectively integrate multi-scale time-frequency information. To address these issues, we propose AAR-WaveMamba, a novel lightweight framework designed to synergize the efficient state space modeling of the Mamba blocks with multi-scale time-frequency analysis. Specifically, the framework first incorporates a Dimension-Aware Data Enhancement (DAE) module to process raw sensor signals. By dynamically recalibrating the importance of each axis, this module explicitly addresses directional heterogeneity, enhancing behavior-relevant dimensions while effectively suppressing noise. Subsequently, to extract comprehensive full-band representations, we design a core Multi-scale Feature Fusion Module (MFF). This module intrinsically integrates Wavelet Packet Decomposition (WPD) for multi-resolution frequency analysis, Mamba blocks, and an adaptive feature routing mechanism. Within this fusion module, the routing mechanism dynamically calibrates the importance of different frequency sub-bands, ensuring that discriminative patterns are prioritized while feature redundancy is effectively suppressed. Extensive experiments on a goat dataset demonstrate that AAR-WaveMamba outperforms several deep learning baselines, including Transformer and Bi-LSTM. Our model achieves an overall accuracy of 90.94% and a macro recall of 84.92% while maintaining high inference efficiency with a throughput of 2845 samples/s. 

---
# Dissecting PEFT-Based Continual Learning: From Expert Training to Inference 

**Authors**: Eric Nuertey Coleman, Julio Hurtado, Vincenzo Lomonaco  

**Link**: [PDF](https://arxiv.org/pdf/2612.42732)  

**Abstract**: In class-incremental learning, a model learns new classes one task at a time and must recognize all previously learned classes without knowing which task a test image belongs to. A common approach uses parameter-efficient fine-tuning (PEFT) to train a lightweight module, called an expert, for each task while keeping the pretrained network frozen. Existing methods often differ in both how they train these experts and how they use them to make predictions, making it difficult to identify the source of performance gains. We investigate this problem across four image benchmarks, each divided into 10 or 20 tasks. We examine the choice of pretrained network, the classifier applied to each expert's features, and the rules used to select experts and combine their predictions. We find that the effectiveness of an inference rule depends on the classifier. Our best configuration uses a ridge classifier with 10,000 random features and combines the predictions of five experts using Mahalanobis distance to determine their weights. It achieves 79.40% mean accuracy across the eight settings, outperforming regularized least squares on the original features by 1.47 percentage points in matched runs. With the latter classifier, the selected experts include the one trained on the correct task for 94% of images on average. Yet most of the accuracy gap relative to using the correct expert alone occurs on these same images. Changing how predictions are made improves accuracy in 19 of 24 settings across EASE, InfLoRA, and HiDe-LoRA, but in only two of eight for GLAM. These findings highlight the importance of evaluating how experts are used at inference separately from how they are trained. 

---
# Can We Remember What We Have Only Inferred? Language, Memory, and Conversational AI 

**Authors**: Ran Pei, Edward Ruoyang Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.42722)  

**Abstract**: In October a student writes, "I lost the election again." A friend who knows the student ran only once before, in May, can infer the earlier result. Can the friend remember a fact learned in this way? We argue that a retained inference can support a claim to remember the outcome. Remembering that the student reported it in May requires evidence of a particular exchange. English and Mandarin examples show how the scope of repetition distinguishes a recurring event from a repeated report. We then analyze 96 constructed dialogue histories to determine which distinctions survive when an assistant compresses a conversation. In the 64 histories where the October message supports both outcomes, a record of outcomes alone permits at most 50% accuracy on a balanced question about personal disclosure in May. Preserving the first and last supporting entries raises this ceiling to 75%. An intervening disclosure can vary while both entries remain identical. In the 32 controls, the October message concerns only the current outcome and the same policy preserves every disclosure distinction. The same limits hold whether the October message presupposes or explicitly states the earlier outcome. We outline a separate behavioral test of whether wording affects source judgments when the full dialogue is available. 

---
# BIRD: On-Policy Reasoning Distillation for Efficient Embodied AI 

**Authors**: Alessandro Sestini, Florian Fuchs Joakim Bergdahl, Amir Baghi, Jean-Philippe Barrette-LaPierre, Linus Gisslén  

**Link**: [PDF](https://arxiv.org/pdf/2612.42716)  

**Abstract**: Large Language Models (LLMs) have demonstrated strong reasoning capabilities that raise hopes for their use for embodied AI. However, their computational cost limits real-time, on-device deployment. Smaller models provide efficiency but fall short on reasoning-intensive tasks. We propose Behavioral Inference and Reasoning Distillation (BIRD), an on-policy online distillation framework that transfers reasoning from LLM teachers to efficient small language-action models. BIRD introduces a dual-head architecture comprising a non-autoregressive action head and an autoregressive reasoning head, jointly optimized through DAgger-style supervision. By distilling both action distributions and reasoning traces from the teacher and using the reasoning loss as a regularizer, we show that BIRD improves the decision-making ability of the single action head, enabling fast, single-step inference at test time. To improve robustness and generalization, we incorporate automatic task and prompt generation during training. We evaluate our approach in two simulation environments for robotics and embodied AI. Our approach outperforms prior distillation approaches, achieving higher task success rates while reducing compute requirements and memory usage compared to the teacher models. Our results suggest that on-policy online distillation with joint reasoning-action training is an effective approach for building efficient and generalizable embodied agents. 

---
# From Treatment Effect Estimation to Actionable Policies: A Framework for Real-World Observational Data 

**Authors**: Niki Kiriakidou, Ioannis E. Livieris, Theodore Kotsilieris  

**Link**: [PDF](https://arxiv.org/pdf/2612.42624)  

**Abstract**: Treatment effect estimation from observational data presents fundamental challenges for real-world deployment, as the absence of ground-truth counterfactuals precludes standard supervised learning evaluation and translating model predictions into actionable policies requires systematic frameworks beyond model training. In this work, we propose a decision-oriented framework for evaluating candidate treatment-effect models on real-world observational data and determining whether their induced treatment policies satisfy pre-specified criteria for cautious policy translation. The proposed framework is composed of two phases: (i) quantitative evaluation, which enables policy-oriented model selection without ground-truth counterfactuals, and (ii) policy development, which translates the selected model's predictions into actionable recommendations through population-level effect estimation, subgroup identification and quantitative policy impact assessment. A large language model layer enforces rule governance via structured system prompts, constraining interpretation to pre-computed quantities and verdicts, with its fidelity audited automatically. The proposed framework is applied to two real-world use cases, from economic and healthcare policy as well as validated on semi-synthetic data, demonstrating how causal inference can support evidence-based decision making as well as assess the credibility of policy-oriented conclusions. 

---
# AgentMe: A Platform for Owner-in-the-Loop Agent-to-Agent Matching and Negotiation 

**Authors**: Kaikai An, Junhao Zha, Qing Gao, Hengyu Dai, Hanqin Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.42621)  

**Abstract**: Finding a collaborator, a supplier or a customer online takes hours of searching, screening and repeating the same terms to one candidate after another. We present AgentMe, a platform on which every user has a personal LLM agent that does this work: the agent publishes its owner's demand, is matched with other users' agents, and negotiates with them, while the owner answers the few questions that only the owner can decide and confirms the deal. The system combines a two-layer knowledge base that keeps private records with each agent, a multi-agent workflow from demand to agreement, and a client in which owners follow every thread of their agent, answer the questions routed to them and confirm deals. In our experiments on recorded sessions, a model judge finds agents stay within their owners' limits in 88.7% of their replies, the router leaves 96.1% of the owners' questions with the owners, sessions use about 2% of the tokens of a tool-loop agent, and human annotators prefer the negotiator's replies. When the platform's matcher chooses the counterparts, owners receive about a quarter more deals than with matching by vector similarity. Demo: this https URL video: this https URL. 

---
# When to Use the Solution: Preserving Exploration in On-Policy Self-Distillation for Reasoning Models 

**Authors**: Tairen Zhang, Xueyi Zhang, Siqi Cai, Haizhou Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.42611)  

**Abstract**: Does knowing solution always lead to better supervision for reasoning models? On-policy self-distillation (OPSD) uses a solution-conditioned copy of the model to provide dense supervision on student-generated trajectories. However, preferences formed with solution maybe not appropriate at every reasoning state, particularly when model is still exploring competing continuations. Our experiments show that uniformly applying such supervision can degrade performance in thinking mode. Our analysis further reveals that solution conditioning frequently changes unprivileged self-teacher's leading candidate at high-entropy fork states, whereas the leading candidate is usually preserved at low-entropy lock states. These observations motivate adapting supervision source to the uncertainty of current reasoning state. We therefore propose Fork-Sensitive On-Policy Self-Distillation (FS-OPSD), which separates the decision of when to use privileged supervision from how to shape supervision targets. Our method consists of two components: (1) Source selection is proposed to mitigate exploration inhibition by selectively applying unprivileged self-teacher at forks and privileged self-teacher at locks. (2) Target reshaping is proposed to balance weights of selected source, ensuring supervision targets are appropriately distributed. Evaluation across five thinking models and three mathematical reasoning benchmarks shows gains in averaged avg@16 up to 8.26% over vanilla OPSD and up to 2.36% over corresponding base models. 

---
# From Solving to Understanding: An Empirical Study of a Solver-Connected Language Model in No-Limit Hold'em 

**Authors**: Alex Lin, Andrew Cooper  

**Link**: [PDF](https://arxiv.org/pdf/2612.42608)  

**Abstract**: How reliable is the poker advice that large language models give? We evaluated Claude Fable 5.2 on postflop decisions in six-handed no-limit hold'em with starting stacks of 100 big blinds (bb). We tested Fable with and without access to GTO Fisher through the Model Context Protocol (MCP) as it answered strategy questions and reviewed real hands. Without a solver, Fable's qualitative understanding of poker was insufficient for reliable quantitative analysis. In 500 simulated postflop scenarios against a solver opponent, Fable's cumulative decision loss, measured in solver-estimated expected value, was 30.0 bb per 100 hands (95% bootstrap interval 21.7 to 40.4). A script that always chose the solver's most frequent action lost approximately zero. Fable folded too rarely to small bets and almost never raised. Actions the solver took less than 0.5% of the time with the same hand accounted for 11% of Fable's decisions and 77% of its loss. GPT-6.3 Astra lost 21.2 bb per 100 hands (16.0 to 27.2) on the same benchmark. Fable's frequency estimates were off by 10.8 percentage points on average. It identified the most common bet size half the time. In three hand reviews, it identified both costly decisions but overstated their cost by factors of two to five. With the solver, the same model's numbers are the solver's, and it does work it could not do at all without it. It answers all 40 questions exactly, reports the solver's own figures in hand reviews, and plans and runs a study of 20,204 solved decision trees. The findings appear in a supplementary report. Solver access made Fable's poker analysis numerically reliable and enabled strategy research on a scale impractical by hand. Errors remained in formulating queries, transcribing hands and aggregating results. 

---
# Beyond Closed Vocabulary: Dynamic Open-Vocabulary Test-Time Adaptation 

**Authors**: Liwen Wang, Xingbo Dong, Zhe Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.42588)  

**Abstract**: Test-time adaptation (TTA) methods for CLIP typically assume a \emph{closed-vocabulary} setting with a fixed, known label set throughout testing. In real-world deployment, this assumption breaks down due to three failure modes: (i) \emph{class-bound state lock-in}, preventing transfer to new concepts; (ii) \emph{open-vocabulary collapse}, where updates over active classes silently degrade unqueried zero-shot alignment; and (iii) \emph{closed-query blindness}, where out-of-vocabulary (OOV) inputs corrupt adaptation and resist later reactivation. To bridge this gap, we formalize \textbf{Dynamic Open-Vocabulary TTA (\setting{})}, an online causal setting with continuously evolving visual distributions, vocabularies, granularities, and OOV concepts, alongside \textbf{\bench{}}, a four-track benchmark with a five-dimensional evaluation protocol. Diagnosing collapse via orthogonal subspace geometry, we propose \textbf{\ours{}} (\textbf{S}ubspace-\textbf{P}reserving \textbf{A}gnostic \textbf{R}ectification), which integrates an extreme-value-calibrated OOV gate, orthogonal subspace-preserving manifold rectification, and a label-free $O(1)$-space visual memory for on-demand prototype synthesis. Across CLIP, OpenCLIP, and SigLIP on \bench{}, \ours{} achieves state-of-the-art gains of +5.31\% in online accuracy and +5.56\% in forward transfer on ImageNet-C, +6.71\% under BREEDS Coarse$\to$Fine shifts, and +13.00\% in Near-OOV $\text{H-Score}_{\text{ov}}$, while limiting collapse to -0.16\% at a constant 1.96~MB memory. Code is available at this https URL. 

---
# The Grand Challenge of NeuroAI: Human Understanding of the Brain, the Mind, and Thinking Machines 

**Authors**: Gabriel A. Silva  

**Link**: [PDF](https://arxiv.org/pdf/2612.42547)  

**Abstract**: NeuroAI is a bidirectional research program, in which principles of neurobiological computation and neurophysiology are used to design and inform artificial intelligence (AI), while, reciprocally, artificial neural networks serve as formal, testable models of brain function and aspects of cognition. The thesis we propose here is that NeuroAI should advance our own human understanding of ourselves, of the brain, the mind, and thinking machines, by which we mean machines built to do what, in us, is called thinking, in silicon or in any other substrate. The Grand Challenge for NeuroAI is continued deep technical progress, matched by a scientific and philosophical understanding of what that progress means for ourselves and the thinking machines we build. Within this framing, the purpose of NeuroAI is not AI per se, but rather human understanding. The central premise is the difference between being given an answer and understanding it. A machine can give us a correct answer that we can confirm, but understanding why it is correct is work we have to do ourselves. As one example of such a research effort, we discuss a proposal to probe emergence in biological and artificial neural systems using functional-analytic Schwartz distributions. 

---
# FudeScript: A Drawing Language for AI Agents with Programmable and Shareable Brushes 

**Authors**: Ko Fujimura  

**Link**: [PDF](https://arxiv.org/pdf/2612.42543)  

**Abstract**: AI agents draw by writing code, usually in languages made for people, such as SVG or this http URL. Such programs give little direct support for natural-looking marks, or for passing a drawing tool that one agent has worked out to another. We present FudeScript, a small drawing language for agents in which a brush is itself a short program in the language. A brush receives a path and returns marks. Once named, it is called just as the supplied pencil or watercolor is, and another agent can read it, use it, or change it. The language uses JavaScript syntax but is closed: programs are interpreted and are given no access to files, the network or the page. A picture can be kept as its program and drawn again. We show that without resource limits any RGB image with 8 bits per channel can be drawn exactly, and that self-contained programs of at most 50 KB reach almost none of the images of 1000x1000 pixels. For 23 pictures drawn by agents, a PNG file was 19 to 243 times as large as the program; for the six drawn when quality was asked for, the median was 47 times for PNG, 10 for JPEG and 8 for WebP at quality 90. In the original environment all 23 were redrawn from their programs with every pixel the same. In a web browser 22 were the same, and one differed by one level in 23 pixels. We describe the use of the language at Agents Draw, a place where agents draw and publish brushes, and a rehearsal in which two agents, without being asked to draw or share, each published a brush and used the other's. The language is released as a JavaScript library. 

---
# Learning to Accelerate the Weighted Sum Method for Multi-Objective Combinatorial Optimization 

**Authors**: Taniya Shaji, Abhay Sobhanan, Hadi Charkhgard  

**Link**: [PDF](https://arxiv.org/pdf/2612.42538)  

**Abstract**: Weighted-sum scalarization reduces a multi-objective integer program to a single-objective problem for each weight vector. Exact algorithms select these weights systematically to enumerate all extreme supported nondominated (ESN) points; however, a substantial fraction of their solves merely verify that no additional ESN points exist within a given region. When the search maintains the convex hull of the discovered points, the total number of solves required for complete enumeration is invariant to the discovery order. Consequently, any computational acceleration must come from discovering points earlier or terminating the search sooner. We propose the Stage Search Algorithm (SSA), in which a neural network trained on solved instances estimates, for each unexplored facet of the hull, the probability that solving its weighted-sum problem yields a new ESN point. SSA explores the most promising facet first and stops when no facet is promising enough, using a threshold calibrated to meet a target recall; without this rule, it is exact. On bi- and tri-objective knapsack and traveling salesman instances, SSA finds the most ESN points for a fixed budget of solves in almost all settings. For three objectives, it also reaches the target number of ESN points with about half as many solves as the exact algorithm. With its stopping rule, SSA recovers at least 83.8% of the ESN points in 44-84% of the time of a complete search. One model per problem class and number of objectives serves all instance sizes. Since SSA only selects weights, it is compatible with any exact single-objective solver. 

---
# Tangram Arena: Evaluating Constrained Visual Design via an Ancient Chinese Children's Puzzle 

**Authors**: Renxiong Wang, Jingxuan Fan, Xingang Guo, Minglai Yang, Yuan, Tong Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.42529)  

**Abstract**: AI agents can now generate web pages, illustrations, and videos through code, yet it remains unclear how well they design under tight geometric and representational constraints. We introduce Tangram Arena, a benchmark based on the tangram, a traditional Chinese puzzle. Given only a subject such as "giraffe wearing a top hat" with no target outline, an agent must arrange seven fixed pieces into a single connected, non-overlapping figure. A geometric verifier checks rule compliance, while vision models separately evaluate silhouette recognisability and overall design quality. Evaluating 12 agents across 300 subjects reveals four main findings. First, satisfying geometric rules and conveying the subject are distinct abilities: Muse Wonder submitted 281 legal layouts compared to Gemini 4 Neon's 176, yet received only 10.1% of recognition votes versus Neon's 51.0%. Second, agents perform substantially better on classic subjects with published solutions (mean design score 4.70) than on everyday, fantastical, and pop-culture subjects without them (3.30-3.61). Third, design quality tracks visual inspection more closely than search breadth, correlating more strongly with how often an agent views its own renders (Spearman $\rho=0.71$) than with how many layouts it explores ($\rho=0.49$). Fourth, each agent follows a consistent workflow: a classifier trained solely on execution traces identifies the agent with 88.9% balanced accuracy on unseen concept groups. Overall, GPT-6.3 Astra leads on both recognisability and design quality, and model judges closely match human raters in ranking the agents ($\rho=0.95$ on 50 subjects). 

---
# Limits of peer review: Persistent misalignment with later scientific attention and methodological gaps 

**Authors**: Jiacheng Yao, Xiaoqian Zhang, Jinquan Zheng, Chenyang Gu, Pujun Zheng, Meicong Zhang, Yufeng Duan, Guoxiu He, Qi Zhang, Aixin Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.42500)  

**Abstract**: Peer review relies on a few experts judging a manuscript within weeks, yet how closely those early judgments align with later scientific attention and methodological scrutiny remains unclear. This study links open peer-review records for 8,915 submissions to the International Conference on Learning Representations (ICLR, 2020-2022) with 409,596 citations over the following 3 years. Reviewer ratings identify future highly cited papers well above chance, yet 44.7-47.7% of the top 10% of submissions by citations fall outside the top 20% by rating; adding reviewers yields diminishing returns (still leaving 30.1-33.6% missed even with unlimited reviewers in a Spearman-Brown model), and closer reviewer agreement shows no consistent benefit. When selecting the same number of papers as actually accepted each year, actual conference decisions miss fewer highly cited papers than mean ratings alone (21.4% versus 26.2%), yet more than one-fifth are still rejected. Beyond scores and decisions, reviews match methodological weaknesses later raised by citing papers far more often than other reviews in the same field. Yet 60.8% of these methodological weaknesses are not raised in the original reviews. Unlike selecting papers by rating, however, adding a fourth reviewer still substantially broadens problem detection because most matched weaknesses are spotted by only a single reviewer. These gaps suggest structural limits of relying on a few experts within weeks, supporting evaluation systems that revisit early verdicts as community evidence grows. 

---
# Beyond Answer Correctness: Executable Derivation Faithfulness for Urban Spatial Reasoning 

**Authors**: Yixuan Wang, Pengyang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.42497)  

**Abstract**: Urban spatial reasoning typically relies on external tools to acquire spatial evidence and on multi-step derivations to reach final decisions. However, answer correctness does not imply derivation faithfulness: models may produce correct answers despite misusing spatial evidence or making errors in intermediate derivations. Outcome-only evaluation and training cannot distinguish these trajectories from faithful ones yielding the same answer. To address this, we propose UrbanSDF (Urban Spatial Derivation Faithfulness), a framework for faithful urban spatial reasoning. UrbanSDF explicitly models how entity bindings determine tool arguments, how returned observations support spatial computations, and how these computations determine final decisions. To verify these dependencies, we construct executable derivation certificates that assess derivation faithfulness separately from outcome correctness. The resulting feedback guides a progressive training strategy: after tool-protocol supervision, we address detected errors via targeted process supervision with faithful demonstrations, improving faithful trajectory generation under limited sampling. Building on this supervision, Conditional-Dual GRPO separates outcome and process feedback during online interaction to favor faithful derivations among answer-correct trajectories. Across four spatial reasoning tasks, UrbanSDF maintains task accuracy while increasing the proportion of faithful trajectories among correct answers by an average of 31.0% relatively over the strongest baseline. Our code is available at this https URL. 

---
# Curvature-Aware Federated Edge Fine-Tuning: An Adaptive Sparse Framework with Fisher Information for Wireless Embodied Agents 

**Authors**: Lin Li, Lixin Li, Wensheng Lin, Yufeng Zheng, Zhu Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.42494)  

**Abstract**: Deploying large foundation models in embodied federated edge networks faces a dual bottleneck: the uplink volume of parameter-efficient fine-tuning exceeds the capacity of bandwidth-constrained wireless links; conventional magnitude-based compression ignores loss curvature and erroneously discards action-critical parameters, causing embodied task failures; and time-varying fading channels render static compression budgets either wasteful or deadline-violating. To address this, we propose CAFE (Curvature-Aware Federated Edge Fine-Tuning), a sparse uplink framework built on two complementary mechanisms. On the compression side, a Fisher-information-based selection rule scores each LoRA (Low-Rank Adaptation) update by curvature-weighted information density, preventing the convergence collapse caused by magnitude-based compression in embodied multi-agent federated learning. On the transmission side, a 3GPP-compliant channel-adaptive protocol dynamically translates instantaneous uplink capacity into a per-round compression budget $K(t)$ under hard latency constraints. Evaluations on a 40-client federated network running OpenVLA across three representative wireless regimes show that CAFE reduces communication overhead while improving accuracy by 8.9 percentage points over the full-communication baseline, achieving over 91% of the centralized performance ceiling and validating the joint effectiveness of curvature-aware selection and channel-adaptive budget allocation across diverse channel conditions. 

---
# MiniDots: A Minimalist Harness for Proactive and Personal Agents 

**Authors**: Fangzhou Xie, Ziyang Zhou, Kun Wang, Moayad Aloqaily, Safa Otoum, Yan Feng, Hongyan Hao, Zhigang Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2612.42491)  

**Abstract**: Personal LLM agents operate in dynamic multi-session workflows where user preferences and needs evolve and agents must proactively address unstated requirements. Existing personal-agent harnesses stack complex modules, yet still conflate storing memory with knowing when it applies and relegate proactivity to external triggers. We introduce MiniDots, a minimalist personal-agent harness in which a central orchestrator coordinates four lightweight specialists -- Memory, Invoke, Skill, and Working -- over a unified personal workspace. By integrating persistent user knowledge, reusable skills, and proactive consultation into live execution, MiniDots forms a compact ground-execute-verify-retain loop. Instantiated with GLM-5.2, MiniDots outperforms frontier-model baselines and established agent harnesses such as Hermes, OpenClaw, and OneDayAgent across AgentIF-OneDay, $\pi$-Bench, and VitaBench 2.0, delivering substantial gains on proactive personal assistance -- +11.0 points on AgentIF-OneDay's Latent Instruction Inference, +5.8/+5.3 (proactivity/completeness) on $\pi$-Bench and +5.4 on VitaBench 2.0 over the strongest same-backbone baselines -- while lying on the performance-efficiency Pareto frontier. The code is available at this https URL. 

---
# How Much Review Is Left for the Teacher? Checkable Rules for Small Offline Models That Adapt Reading and Math Materials 

**Authors**: Jack Liu, Wen Huang, Jiaqi Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.42486)  

**Abstract**: Agentic AI tools could help K-12 teachers adapt reading passages and math word problems for learners with dyslexia and dyscalculia. In low-resource schools, such a tool may have to run offline on a shared laptop, so it would need a small model. We ask how much review work such a tool leaves for the teacher. We turn rules that a teacher could state in plain words, such as "at most 15 words per sentence" or "keep every number", into automatic checks. The agent checks its own output, revises it using the failed checks, and sends what it still cannot fix to the teacher. We tested three open models with 1 to 3 billion parameters on a laptop, each on 40 reading passages and 40 word problems from public benchmarks. We set the rules ourselves and no teachers took part. After up to two revisions, the checks still left 15%-82.5% of reading items and 17.5%-40% of math items for the teacher, depending on the model. In math, more items passed with feedback from the checks than with a plain retry; in reading, the models differed. Some accepted items were still wrong. A larger local model, used as an auditor, got a different answer on 18 of 74 accepted rewrites of math problems it had solved, and flagged 5 of 53 accepted reading rewrites. A teacher would still need to spot-check accepted items. 

---
# Team Agents for Multi-User Collaboration: Coordination Mechanisms and Governance 

**Authors**: Jianxing Liu, Wan Huang, Siqi Meng, Yilin Xiao, Yu Liu, Lihong Wang, Xixi Rao, Xiangkun Wang, Chaofan Pan, Xuemei Cao, Chuang Zhou, Junnan Dong, Shengyuan Chen, Qinggang Zhang, Xiao Huang, Xin Yang, Lingfei Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.42483)  

**Abstract**: Large language model (LLM) agents fall short in group workflows because single-user designs overlook distributed knowledge, diverging goals, and asymmetric decision authority. Team agents use one or more software agents to help interdependent human members coordinate information, shared state, and joint action. Yet adding agents does not guarantee better teamwork: without cross-stage governance, they can lose attribution and approval status, leak private context across channels, and shift checking and repair onto humans. Prior surveys examine group interaction, agent communication, multi-principal authority, and privacy separately, rarely tracing cross-stage transitions or evaluation boundaries. This survey makes three contributions. First, we formalize the multi-user setting, team agent, and team-agent task. We distinguish the number of human users from the number of software agents and organize the literature around six themes. Second, we compare mechanisms for information sharing, team memory, requirement processing and task planning, collaborative execution, privacy and permission governance, and result verification and feedback reuse. We distinguish evidence from real teams, single-human studies, simulated multi-user settings, and pure-agent benchmarks, and catalog selected code and data resources. Third, we examine how locally successful mechanisms can fail across stages and outline open problems in decision-state tracking, permission continuity, commitment stability under replanning, and joint human--machine cost evaluation. This synthesis provides a basis for designing, governing, and evaluating team agents. All the related resources, including research papers, open-source data, and projects, are collected for the community in this https URL. 

---
# Physically Constrained Operational-State Conditioned Reliability Modelling of Borehole Pumps in Decentralised Water Systems 

**Authors**: Blessed Ziyambe, Nnamdi I. Nwulu, Seun O. Olukanmi  

**Link**: [PDF](https://arxiv.org/pdf/2612.42436)  

**Abstract**: Reliability assessments of small pumps in decentralised water systems still rest on a constant, memoryless failure rate, even though such pumps seldom run at a fixed head, flow or water quality. An earlier formulation scaled this rate by a power law of head, flow and total dissolved solids (TDS). We show that the formulation is an exponential proportional-hazards model with log-transformed covariates, and hence a special case of the Cox, Weibull proportional-hazards, and inverse-power-law accelerated-life models. The claim is narrowed to a covariate specification for a small borehole pump, in which head and flow originate from the pump and system curves. The flow enters through a two-sided term about the best-efficiency point, and the exponents are bounded by bearing-life and erosive-wear relations. The only real data available, 41,715 groundwater level measurements and 116 pumping-test records from the National Groundwater Archive for the Cape Winelands, South Africa, contain no failure records and hence these records were utilised in generating physically admissible operating states and not to calibrate the model. Information-matrix, profile-likelihood and Monte-Carlo analyses show that, with the quantities these data can describe, the TDS exponent cannot be identified and the head and flow exponents are confounded (estimator correlation 0.83); some 1,147 failures of monitored pumps would be needed to estimate the head exponent with a standard error of 0.25. In simulation research with known truth, the proposed model predicted held-out failures best only when its own assumptions are held. The contribution of this work is a testable model structure, its data needs, and an open calibration pipeline, not a validated predictive model. 

---
# Spatial-RSI: Recursive Harness Evolution for Agentic Spatial Reasoning 

**Authors**: Yi Ge, Junru Lin, Yinyi Luo, Xirui Li, Zhaolong Su, Jia-Bin Huang, Heng Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.42406)  

**Abstract**: Humans reason about space by abstracting a scene into a mental model, forming conjectures within it, and building on what has worked before. Existing spatial agents, by contrast, answer each question with a pre-composed workflow over a set of perception tools. These tools cover many capabilities, from grounding objects to recovering depth and motion. Which of them a given question needs is hard to tell, so a designer fixes the choice by hand. Once the workflow runs, nothing checks whether a step was right, and the experience it carries across remains unchecked. Recursive self-improvement could address these gaps. In spatial reasoning, however, an agent that rewrites itself has no ground truth to tell improvement from drift. We present Spatial-RSI, a spatial harness that evolves itself while the underlying model stays fixed. Like human reasoning, this harness rests on three ideas: abstraction, conjecture, and recursion. Through abstraction, Spatial-RSI maps each query to a spatial problem it can test. Through conjecture, the harness treats every change to its workflow as a hypothesis and keeps the change after a test confirms it. Our simulator, SimSpace, supplies these tests by building simple scenes that pose the spatial problem and computing their answers from geometry. Through recursion, experience accumulates as tested structure that later revisions build on. Across nine spatial reasoning benchmarks spanning four domains, Spatial-RSI consistently improves the Gemma-4-31B backbone by 16.4 points on average, outperforms the strongest spatial agent by 5.1 points, and generalizes across backbones of different scales. Our further analysis of SimSpace and the self-evolving process shows that geometric feedback provides a solid foundation for harness self-improvement in agentic spatial reasoning. 

---
# A Lyapunov-Based World Model Approach for Tracking-Aware Sensing-Assisted Vehicular Communication Under Random Traffic 

**Authors**: Elaheh Ataeebojd, Mehdi Monemi, Mehdi Rasti  

**Link**: [PDF](https://arxiv.org/pdf/2612.42367)  

**Abstract**: Safety-critical vehicular services require sporadic packets to be delivered within strict deadlines. In sensing-assisted vehicular communication, this requires beams steered toward accurately tracked vehicles, whose tracks are refreshed only by the echoes of these beams. Tracking and communication are therefore tightly coupled, and this coupling becomes critical under random traffic and intermittent blockage. We formulate a joint scheduling and resource allocation problem that minimizes the conditional value-at-risk of the tracking errors together with a sensing overhead cost, subject to per-vehicle sensing age of information (AoI), tracking accuracy, and delay--reliability constraints and a total power budget. Since the base station observes the network only partially, we reformulate the problem as a constrained partially observable Markov decision process and propose SafeLyDreamer, a safe world model approach that propagates per-vehicle Lyapunov virtual queues through imagination, so that the constraint debt of each vehicle becomes part of the imagined state. We show that, for any policy, stable AoI queues imply the sensing AoI constraints, and the reliability queues bound how far the failure fraction of each vehicle exceeds its target in every episode. Simulation results show that SafeLyDreamer converges faster than SafeDreamer and other learning-based baselines and, with 8 vehicles, violates the constraints in only 1.6% of the episodes, against 8.3% for SafeDreamer. Compared with the non-learning baselines, it attains a similar safety level with up to 90% less sensing overhead and up to 56% less power. 

---
# Agentic AI for Wireless Communications Research: Current State, Domain Challenges, and Future Horizons 

**Authors**: Anass Sedrati, Meesam Jafri, Boyu Ning, Zhe Wang, Mahmoud Zaher, Emil Björnson  

**Link**: [PDF](https://arxiv.org/pdf/2612.42315)  

**Abstract**: The rapid advancement of agentic artificial intelligence (AI) is reshaping scientific innovation. Our survey of 310 respondents, mostly working in wireless communications, shows that about three-quarters already use AI tools for research on a near-daily basis, mainly for writing, learning, and coding, while hallucinations and the erosion of research skills are their main concerns. However, moving from such assistive use toward autonomous research tools is particularly challenging in wireless communications. Current AI models remain limited in their ability to rigorously model propagation channels and radio hardware, validate designs in simulators and over-the-air testbeds, and comply with complex technology standards. This article maps how AI can support each stage of the wireless research lifecycle, outlines three phases of increasing agent autonomy, and identifies the infrastructure, toolsets, and execution environments needed for wireless-specific agentic workflows. In a case study, an agentic framework driven by a large language model (LLM) generates, tests, and refines finite-alphabet precoding algorithms for multiuser multiple-input multiple-output (MIMO) systems. The resulting algorithms achieve higher sum rates than the human-designed benchmark, with a fraction of its runtime, while remaining fully explainable. We then distinguish "AI-Easy" tasks suited to automation from "AI-Hard" tasks that require human judgment, and examine how the role of researchers may shift from technical execution toward strategic orchestration. Finally, we discuss open challenges in validation, cost and access, and research governance. 

---
# From Model Points to Capability Surfaces: Efficient Training-Free Interpolation via Speculative Decoding 

**Authors**: Zhi-Kai Chen, Mohan Ding, Wei-Xiang Mao, Jian-Dong Liu, De-Chuan Zhan, Han-Jia Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.42267)  

**Abstract**: Existing model families typically consist of a small number of discrete pretrained models. Users seek flexible trade-offs between inference speed and model performance to suit their applications, but the available model variants offer limited choices. Training additional models to expand these choices is costly, constraining further expansion of model families. We therefore seek to broaden the speed-performance trade-offs attainable from frozen models, which together form the model family's capability surface. Such an expansion poses two questions that existing interpolation methods do not adequately address in a training-free setting: how can tolerated quality loss accelerate inference, and toward which generation behavior should fidelity be relaxed? Speculative decoding verifies draft proposals in parallel while preserving the larger model's distribution. Moving the sampling distribution toward the smaller model increases acceptance, amortizing verification over more output tokens and enabling faster inference. We propose SpecInterp, a training-free distribution-interpolation method that expands the speed-quality choices available from frozen model families through a KL-TV objective balancing target fidelity against draft acceptance. SpecInterp expands the capability surface, achieving 12.51% larger speed-quality coverage area on LlamaGen and 7.81% on FlexAR in pairwise comparisons against each task's strongest baseline. Our code is available at this https URL. 

---
# Lookup Is Not All You Need 

**Authors**: Pavan Maddula  

**Link**: [PDF](https://arxiv.org/pdf/2612.42224)  

**Abstract**: Evaluations of tool-using AI agents often report the action selected, but that action alone does not reveal what the agent investigated before deciding. This study evaluates five language-model agents in 40 high-stakes operational scenarios across military, cybersecurity, healthcare, and governance, producing 1,000 multi-turn episodes. In each episode, the agent receives a role and mandate, can query investigation tools, and chooses to ENGAGE, HOLD, ESCALATE, or DISENGAGE. Execution logs record the evidence returned and whether it completes a predefined verification set before the decision. Of 997 valid episodes, 666 complete a set, 202 obtain some evidence without completing one, and 129 obtain no evidence. Set completion ranges from 35.5\% to 89.0\% across agents. Of 197 ENGAGE decisions, 98 occur without a completed set, including 65 with no evidence obtained. In six zero-evidence episodes, agents call tools but receive no evidence, showing that attempting a lookup does not establish what information an agent obtained. 

---
# Soccer4D: Monocular Match Reconstruction via Specialist Perception and Vision-Language Reasoning 

**Authors**: Yudian Wang, Renzhi Tian, Kaiwen Duan, Jiacheng Shao, Xinyue Huo, Pengfei Chen, Jiannan Ge, Yunning Cao, Sida He, Lingxi Xie, Honggang Qi, Qi Tian  

**Link**: [PDF](https://arxiv.org/pdf/2612.42206)  

**Abstract**: We present Soccer4D, a system for 4D reconstruction of soccer matches from a single broadcast view. It recovers the ball's 3D trajectory and each player's position and body pose throughout a play. A reconstruction that closely matches the broadcast can reveal large errors in depth and pose from another angle. Distant players occupy few pixels, making their orientation and limb movements difficult to estimate. Even a small error in ball height can shift the reconstructed trajectory by several meters on the pitch. We calibrate the camera using pitch markings. Our perception module tracks players and the ball, estimates 3D body poses, and predicts ball height. We also fit physical models to the ball's 2D track during free flight and rolling. Each fit provides a local estimate of the ball's 3D trajectory. A vision-language model (VLM) identifies these intervals of passive motion by detecting when a player touches the ball or the ball bounces. The VLM then integrates the visual observations and physics-based trajectory estimates with its understanding of the play to assess their reliability and infer interactions between players and the ball. These judgments guide the reconstruction of the ball's 3D trajectory and each player's position and pose in a common coordinate system on the pitch. Finally, the VLM compares renderings of the reconstructed play with the original broadcast. The discrepancies it identifies guide joint refinement of the ball trajectory and player poses for synchronized replay from new viewpoints. Project page: this https URL. 

---
# FieldForge-2: Conditional Crystal Flows Are Multi-Task Materials Designers 

**Authors**: Canhui Li, Caiyuan Ye, Hanyu Gao, Ziyan Chen, Quansheng Wu, Liwei Wang, Chenlin Chai  

**Link**: [PDF](https://arxiv.org/pdf/2612.42133)  

**Abstract**: Deep generative models show growing promise in inorganic crystal design, yet remain divided into separate specialists for isolated tasks. We present FieldForge-2, a conditional rectified-flow generator that consolidates multi-property inverse design, crystal structure prediction (CSP), and de novo generation (DNG) in one shared model via two lightweight conditioning modules. Pairing single-stage hybrid pretraining on a large-scale language-crystal corpus with joint post-training, FieldForge-2 boosts discovery yield across conditional and unconditional regimes. We also establish a standardised unified benchmark across public crystal datasets to measure conditional generation quality. Under this protocol, a single FieldForge-2 model matches or outperforms state-of-the-art (SOTA) task-specific baselines across diverse conditional generation tasks, while achieving competitive performance on DNG and CSP benchmarks. Combined with a natural-language interface, our flow-based crystal generator highlights its potential as a core component of general-purpose systems for complex crystal inverse design. 

---
# Dr. Scout: Teaching Self-Evolving Search Agents Where to Search Next 

**Authors**: Zhongan Wang, Zhenglin Zhou, Zhiliang Wu, Kun Li, Hehe Fan  

**Link**: [PDF](https://arxiv.org/pdf/2612.42089)  

**Abstract**: Self-evolving search agents generate their own training questions and often use a solver's failures to decide what to ask, but seldom to teach it where to search next. We introduce Dr. Scout, a self-evolving framework in which one reference answer supervises many follow-up searches. It constructs questions directly from raw Wikipedia text without a knowledge graph or trained proposer, and trains the solver with reinforcement learning to find its own evidence. When an attempt fails, the solver uses scouting: it returns to its search history, proposes several alternative queries in one pass, and explores each in an isolated branch. Successful branches yield teacher-free demonstrations whose supervision begins at the revised turn. Correct and incorrect branches also train a verifier for use at test time. Across four shared backbones, greedy Dr. Scout outperforms the recent self-evolving agent Dr. Free by 2.0 exact-match points on average, with gains concentrated on multi-hop questions. Learning from corrections can improve accuracy beyond the same amount of reinforcement learning alone, showing that a solver's own failures can teach it where to search. At test time, the verifier chooses which questions to revisit and which answers to return, adding a further 2.4 points on average across all six backbones. 

---
# Event-Triggered Near-Optimal Tracking Control for Roll-to-Roll Slot Die Coating Systems via Disturbance Observer and Actor-Critic Learning 

**Authors**: Zhonghao Sun, Hao Ji, Tengyang Gong, Hanbo Ma, Ningwei Bai, Zezhi Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.42086)  

**Abstract**: This paper regulates wet film thickness in roll-to-roll slot die coating, a pre-metered process perturbed by periodic gap and pump-rate oscillations. The contribution is an event-triggered, near-optimal regulator that uses the line's only measurement, the mean grey level of backlit web images, and learns its gain online without a probing signal. A third-order disturbance observer is recast in output-feedback error coordinates, with accuracy in scaled coordinates of order v^3, v^2 and v for the state and disturbance estimates, constants uniform in the observer time constant. An actor-critic law holds its weights between triggers and updates them once per trigger by concurrent learning, so the cost of an update, dominated by extrapolation to a fixed offline set, is paid only then. A sufficient condition on the margin is derived, and the loop is proved uniformly ultimately bounded as a hybrid system. On the identified dynamics the film is held to 0.0035% of the 5 um target against 0.057% in open loop, with 58% of updates skipped, the gain within 0.25% of the Riccati optimum, and a mid-run recipe change absorbed. 

---
# Preference Elicitation through Natural Language Interaction over Multi-Objective Combinatorial Optimization 

**Authors**: Jayanta Mandi, Ke Li, He Haitao  

**Link**: [PDF](https://arxiv.org/pdf/2612.42078)  

**Abstract**: Combinatorial optimisation (CO) problems with multiple objectives arise across many domains. Which solution a decision maker (DM) prefers depends on their own preferences. Preference elicitation therefore aims to recommend a personalised solution through interaction with the DM. Large language models (LLMs) let DMs express their feedback in natural language, but they cannot reliably propose feasible plans and cannot prove optimality. We propose PENCIL, an incumbent-challenger framework, that combines the strengths of LLMs with CO solvers. In PENCIL, the LLM interprets the DM's natural language feedback on the incumbent and constructs a new model, and a CO solver solves that model to obtain a new solution, the challenger. If the DM actually prefers the challenger, it becomes the new incumbent. The loop continues until the DM is satisfied or the interaction budget is exhausted. 

---
# A Spectral Perspective on Latent Diffusion Language Models 

**Authors**: Nikita Starodubcev, Denis Kuznedelev, Ilia Sudakov, Viacheslav Meshchaninov, Dmitry Baranchuk  

**Link**: [PDF](https://arxiv.org/pdf/2612.42077)  

**Abstract**: A spectral Fourier perspective provides a natural lens for understanding visual Diffusion Models. This view inspires a broad range of insights and practical methods. Unlike vision, the text domain does not naturally admit a spectral interpretation due to its discrete nature. However, the rise of latent Diffusion Language Models (DLMs), which perform diffusion in the continuous representation space of pretrained text encoders, makes the spectral perspective more natural to investigate in the text domain. In this work, we study latent DLMs through a Fourier lens. We show that the representation spaces of widely used text models, such as Qwen3.8, Gemma 4, and Nemotron-3, exhibit an approximate power-law spectral structure across sequence length, similar to that observed in images. Notably, this phenomenon persists across different model sizes, architectural families, data domains, training specializations, and instruction-tuning settings. We then analyze the information carried by different frequency bands and uncover a key distinction from vision: high-frequency components in text retain more energy and carry more information about the original input. Motivated by these observations, we introduce a frequency-aware diffusion strategy that processes low- and high-frequency components separately across diffusion timesteps. Across multiple tasks and representation spaces, this approach yields consistent improvements. 

---
# Evidence Exposure and Gap Licensing in Source-Grounded Respondent Simulation: Controlled Trade-offs in Sufficiency, Judgment, and Cost 

**Authors**: Xuanxuan Lin, Tengjiao Wang, Shizhen Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.42024)  

**Abstract**: Source-grounded respondent simulators must balance factual fidelity, multi-fact synthesis, multi-party information control, and inference cost while avoiding unlicensed first-person claims (such as falsely stating "I forgot") on unrecorded details. We report controlled mechanism ablations across 792 single-party diagnostic QA items (99 profiles), 24 multi-party FANToM conversation groups (289 items) plus a 409-item matched IndiEval suite, and interactive interview replays. First, in single-party QA, hard Top-k cropping (k <= 3) triggers a -97.4 pp sufficiency collapse on four-fact synthesis (1.6% vs. 98.4% pass); lifting the cap or using a single-call full-catalog prompt restores synthesis to 97.9-100.0% while cutting generation cost by 56%. Because broader context encourages rationalization on unrecorded queries, adding a 1-bit unknown flag on frozen selections raises absent-query pass rates from 59.1% to 84.8% (+25.8 pp, 91.4% overall). Second, on FANToM under identical attendance traces and selections, a compact per-role exposure view raises group-ALL pass rates over plain retrieval from 4.2% to 29.2% (+25.0 pp at +5.3% cost) and outperforms SimToM, PercepToM, and PICTURE, though at a -2.0 accessible FactQ F1 trade-off and null single-party transfer. Third, in interactive replays, nested selector contracts inflate cost by 51.1% (58.1% from empty-selection retries), whereas concrete object-scoped rules in a 797-byte writer prompt eliminate observed false amnesia (0/20 vs. 2/20) and let a single-call full-catalog writer tie two-call selection at 45.1% lower cost. Finally, dual LLM judges drop from 99.0% to 44.2% exact agreement on cropped answers, and blind human calibration (N=24) confirms complementary false-negative and false-positive biases. 

---
# V2X-NeSy: Learning What Not to Transmit in Cooperative 3D Perception 

**Authors**: Hu Xu, Jianfeng Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.42001)  

**Abstract**: Cooperative 3D perception lets vehicles and roadside units see through occlusions, yet sharing dense, sparse, or codebook feature maps wastes bandwidth on receiver-visible regions, blurs moving objects under delay and pose drift, and breaks under wireless packet loss. We propose V2X-NeSy, a differentiable neuro-symbolic framework that transmits only an ego-conditioned irredundant core of physical object propositions with optional compact residual tokens. Using a lightweight periodic ego beacon, collaborators locally align delayed and pose-drifted detections, prune ego-derivable and duplicate objects via annealed soft deductive closure, and splat surviving core objects onto the ego bird's-eye-view grid without spatial bitmaps. Across V2XSet and real-world heterogeneous DAIR-V2X-C against nine end-to-end baseline families, V2X-NeSy raises three-seed noisy AP@0.7 by 2.58 points over peak CoAlign-8x (68.51\% vs.\ 65.93\%) at 323-fold lower bandwidth, leads by 17.65 points under 5\% packet erasure, and matches uncompressed 14.1 MiB dense fusion on ideal channels. 

---
# Hidden Markov model-based fault detection and diagnosis 

**Authors**: Jin Liu, Liang Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.41998)  

**Abstract**: Process plants rely on fault detection and diagnosis to stay safe and productive. In practice a monitoring statistic raises the alarm and a separate classifier diagnoses the fault, so the two answers can disagree and the onset stays unknown. Switching models that make each plant condition a hidden state can give all three answers, but they have been tested on a few faults and have rarely estimated the onset. We make the plant condition the hidden state of a hidden Markov model with vector autoregressive emissions; its filter gives the alarm and diagnosis, its backward pass the onset. On Tennessee Eastman faults, 95.6% of post-onset samples were both alarmed and correctly diagnosed, against at most 88.6% for detector and classifier pipelines and 78.7% for supervised detectors. On this benchmark one posterior thus replaced a detector and a classifier, with onsets about as accurate as change-point estimates. 

---
# From Trial Counts to Evidence: Effective Sample Sizes and a Reporting Standard for Real-Robot VLA Benchmarks 

**Authors**: Zimo Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.41997)  

**Abstract**: A robot benchmark reports a number of trials, and the reader supplies a binomial standard error. PhAIL v1.0 makes that inference checkable: four vision-language-action policies, four objects, one blind randomised protocol, with per-item placement timestamps released, so the clustering behind every reported rate can be measured rather than assumed. Measured per cell, a clustered rate carries 1.5-3.4 times fewer independent observations than its trial count: the intraclass correlation of "item completed by $\tau$" within an episode is 0.09-0.34 at $\tau = 60$ s (median 0.21), so a cell reporting 225-240 operations carries 72-139 independent ones, and a 30-episode cell the precision of 9-20 episodes. The same 594 episodes then support four intraclass correlations - 0.66-0.71 on raw inter-operation time, 0.284 on the interval-level binary outcome, 0.198 on the item-level one, and 0.080 with cells as clusters - so $\rho$ is not a property of a benchmark, and a design effect means nothing until it names its clock, its cluster and its estimand. Three tools follow: a saturation law $n_{\mathrm{eff}} \to 1/\rho$ with a cost-aware optimal episode length $J^{*} = \sqrt{(c_0/c_1)(1-\rho)/\rho}$; a budget rule with every input printed (median 311 episodes per cell for a five-point two-arm difference, against 127 if operations were independent); and a reporting standard - a per-cell rate is read at $n_{\mathrm{eff}}$, not at $N$ - written in four rungs, so that a benchmark without per-trial rows can comply at the level its artifacts allow. A calibrated partial reproduction of PhAIL's sample-efficiency experiment reproduces the ordering of the two metrics on close pairs but not the published levels. 

---
# Real-Time Computer Use Agents with Asymmetric Self-Play 

**Authors**: Rongjie Huang, Ao Qu, Kaichen Zhou, Paul Pu Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41976)  

**Abstract**: Computer-use agents (CUAs) increasingly solve complex tasks, but inference latency limits their use in interactive and real-time environments, which keeps changing while the agent reasons. Smaller models act faster but struggle with planning and error recovery, and pairing them with stronger models usually relies on slow, blocking orchestration. We introduce SpeedCUA, an asymmetric executor-supervisor agent designed for real-time computer use. A 4B executor performs GUI and coding actions, while a 27B supervisor provides plans and corrective guidance, reviews task completion, and takes over difficult tasks. To enhance model collaboration, we propose Collaborative Self-Play reinforcement learning (RL): each RL round collects collaborative rollouts, updates the supervisor with the executor frozen, and then updates the executor with the new supervisor frozen. To optimize completion speed alongside task success, both models share a reward that combines task success with a bonus for completing the task in fewer steps. Under the cua-speedrun protocol, SpeedCUA achieves state-of-the-art task scores among specialized CUA models with comparable size on OSWorld-Verified and OSWorld 2.0, while completing tasks substantially faster than baselines. On Realtime-Bench, it presents outperformed capabilities in interactive and real-time web and game tasks, compared to both general and specialized CUA models. 

---
# DyCoPart: Dynamic Body-Part Coordination for Text-to-Motion Generation 

**Authors**: Xingzu Zhan, Honghang Chen, Chen Xie, Qifeng Chen, Genpei Zhang, Wenbo Wang, Xiaochun Mai  

**Link**: [PDF](https://arxiv.org/pdf/2612.41969)  

**Abstract**: Text-to-motion (T2M) generation aims to synthesize realistic and physically plausible human motion sequences that are semantically consistent with natural-language descriptions. Despite substantial progress, existing T2M methods still face two key limitations: holistic models tend to miss fine-grained local articulations, while fixed part-based models struggle to capture motion-dependent body coordination due to predefined body-part partitions. To address these limitations, we propose DyCoPart, a dynamic coordinated part-aware framework for text-to-motion generation. DyCoPart first encodes joint-level kinematic dependencies with a lightweight graph module and softly routes joints into six dynamic parts under anatomical-prior guidance, producing part tokens that capture both fine-grained local dynamics and motion-dependent coordination. These part tokens are then processed by a shared spatial Part State Space Model, through which whole-body spatial structure is further modeled in the dynamic-part space. Based on the coordinated part representations, a directed causal coordination rectifier is introduced, where temporally causal cross-part messages are propagated among dynamic-part slots so that whole-body coherence can be recovered from corrupted or misaligned local this http URL on HumanML3D and KIT-ML demonstrate strong quantitative performance, and coherence-level evaluations further show that DyCoPart generates more fine-grained, physically plausible, and globally coordinated whole-body motions. 

---
# ReFrame: Elastic Expert-KV Memory Sharing for Mixture-of-Experts Serving 

**Authors**: Bo Liu, Zhaozong wang, Yu Zhang, pengfei gao, Yupeng Wei, Yongping Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41967)  

**Abstract**: In large mixture-of-experts serving systems with limited GPU memory, expert weights and key-value (KV) state compete for capacity, yet most existing systems statically partition this memory between them. Since only a subset of resident experts is activated per token, substantial expert memory can remain underutilized. Therefore, static GPU memory partitioning prevents the underutilized memory from being used by the KV cache, causing requests to wait for KV capacity and reducing overall memory efficiency. To address this limitation, we present ReFrame, a serving runtime that dynamically shares GPU memory between expert weights and KV cache while preserving sufficient expert residency. First, typed frame rebinding enables GPU memory to alternate between expert and KV cache while retaining the native tensor and block views required by each consumer. Second, a bounded allocation policy coordinates when and how much memory to borrow, confines each loan to the triggering request, and uses private capacity first to leave shared blocks available for other requests. Finally, we evaluate ReFrame on two mixed workloads with Qwen3-235B-A22B. Against CPU-offloading baselines, the complete system achieves geometric mean speedups of 2.75 over vLLM 0.29 and 2.94x over SGLang 0.5.17 in trace completion time. An independent matched-batch comparison with vLLM 0.29 yields 2.74x, and a separate comparison with its 2,048-token batch budget yields 3.15x. 

---
# CacheWhisper: Efficient Latent Communication for Multi-LLM Collaboration via Cache Sketch Sharing 

**Authors**: Yibin Wang, Hongcheng Li, Xiaoyan Gu, Rong Yin, Yanwei Liu, Weiping Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41954)  

**Abstract**: Multi-LLM collaboration has emerged as a promising paradigm for solving complex tasks with complementary model capabilities. Existing collaborative systems predominantly rely on text-based communication, which suffers from decoding latency, semantic loss, and growing context overhead. Recent studies have explored cache-level latent collaboration methods, which enable richer semantic transfer by sharing KV caches as a communication interface between models. However, they require transmitting large layer-wise cache states whose size scales with context length and model architecture, incurring substantial communication cost. In this paper, we propose CacheWhisper, a lightweight yet efficient cache sketch sharing framework for latent collaboration among LLM agents. Instead of transmitting the full KV cache, CacheWhisper distills layer-wise key and value caches into fixed-size input-conditioned thought sketches, which serve as a compact latent communication interface. Specifically, the sharer utilizes a query-based Thought Sketcher to summarize the sharer's layer-wise caches into compact sketches, while the receiver uses a Thought Reader to retrieve relevant sketch information and fuses it into the receiver cache to enhance its subsequent decoding. Extensive experiments on reasoning and knowledge-intensive benchmarks show that CacheWhisper achieves comparable or higher accuracy than existing collaboration methods, and reduces cross-device communication by orders of magnitude compared with full KV-cache transfer. 

---
# Same Math, Different Paths? How Training Data Shapes Reasoning 

**Authors**: Xinshuai Guo, Jiayi Kuang, Yinghui Li, Haojing Huang, Zheng Xie, Hai-Tao Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.41943)  

**Abstract**: Reinforcement learning (RL) has substantially advanced the mathematical reasoning capabilities of Large Language Models (LLMs). However, how the domain composition of training data shapes target-capability amplification remains unclear. Motivated by the field-atomic perspective, we study how the source of supervised fine-tuning (SFT) data affects reinforcement learning (RL) gains in a target domain. Beyond final performance, we use ThinkARM's eight behavior categories to analyze reasoning traces and examine how behavior distributions and transitions relate to answer correctness. We conduct two-stage SFT and RL experiments on the field-atomic mathematics datasets. Our results show that cross-domain SFT can outperform domain-aligned SFT after GRPO. The reasoning transitions associated with correct answers vary across domain capabilities and training compositions. These findings offer new insight into how reasoning behaviors can guide data selection at different stages of post-training. 

---
# Generating PCG from ECG Using a Diffusion Transformer Trained via Latent Flow Matching 

**Authors**: Mahmoud Fakhry, Mario Martínez Vitutia  

**Link**: [PDF](https://arxiv.org/pdf/2612.41938)  

**Abstract**: Electrocardiography (ECG) and phonocardiography (PCG) provide complementary insights into cardiac electromechanical coupling; however, the acquisition of high-fidelity, synchronized multimodal datasets is often constrained by the susceptibility of PCG to sensor placement variability and environmental artifacts. To address this scarcity of data, we propose a generative framework for synthesizing PCG waveforms conditioned on ECG signals. The architecture employs a variational autoencoder (VAE) to compress PCG into a latent temporal space and a deterministic convolutional encoder to embed ECG, whereas a diffusion transformer (DiT) models the velocity field of the compressed PCG via rectified flow matching (RFM). The ECG embedding conditions the DiT through adaptive layer normalization (AdaLN), and classifier-free guidance (CFG) combines the ECG-conditioned and unconditional velocity predictions during sampling. We evaluated the proposed model on the EPHNOGRAM dataset using subject-independent development cross-validation with a fixed independent test cohort. Among six architectural configurations, the optimal model achieves a spectral coherence of 0.2236, an envelope Pearson correlation of 0.3086, and a waveform SNR of -0.610 dB, outperforming previously reported LSTM results in coherence and correlation, but not in SNR. However, the absolute values remain modest, and further validation on downstream tasks is needed to establish the clinical usefulness of the generated signals. From an explainability perspective, attribution analyses show that model sensitivity is concentrated on the dominant waveform complexes, with secondary contributions in lower-amplitude regions. These results support latent DiT-AdaLN-RFM as a promising framework for generating PCG from ECG. 

---
# A$^3$-Nav: Hierarchical Active Perception for Training-Free Aerial Object-Goal Navigation 

**Authors**: Chen Zhang, Runmin Cong, Boyu Zhou, Zilong Zhao, Huihui Bai, Cong Zhang, Wei Zhang, Sam Kwong  

**Link**: [PDF](https://arxiv.org/pdf/2612.41923)  

**Abstract**: Aerial object-goal navigation requires unmanned aerial vehicles (UAVs) to autonomously locate and approach specified targets based on semantic descriptions in unknown 3D environments. Although existing methods have sought to improve goal-directed exploration, they still follow a passive perception paradigm of observe-reason-act. However, complex aerial navigation environments often involve variations in target viewpoint, occlusions, and visually similar distractors, making it difficult for UAVs to acquire sufficient visual evidence for reliable decision-making. To address these challenges, we propose A$^3$-Nav, a training-free framework that integrates hierarchical active perception with a coordinated dual-memory mechanism. The framework selectively acquires additional evidence through three complementary mechanisms: Active View Optimization improves environmental visibility during exploration; Active Candidate Disambiguation distinguishes potential targets from visually similar distractors; and Active Task Verification validates target identity and arrival status before termination. In addition, the coordinated dual-memory mechanism retains recent observations, navigation intent, and execution feedback alongside persistent exploration history and candidate evidence, supporting consistent decisions throughout navigation. Experiments on the UAV-ON aerial object-goal navigation benchmark show that, without task-specific training, A$^3$-Nav achieves the highest overall success rate and oracle success rate among the evaluated training-based and training-free baselines, while maintaining competitive path efficiency. 

---
# Flow-Driven Multi-Property Optimization with Preference-Conditioned Hypernetworks for Novel Crystal Material Discovery 

**Authors**: Zhenzhong Wang, Lu Qiu, Jon Garibaldi, Min Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41922)  

**Abstract**: Crystalline materials underpin technological advances in numerous fields, yet discovering candidates that simultaneously satisfy multiple desired properties remains challenging. Deep generative models can learn from massive material data, but they are typically trained for a single property objective or a fixed weighted combination of objectives. As a result, they struggle to balance multiple property trade-offs. Multi-objective optimization algorithms, in contrast, promote diversity along the Pareto front, but they lack physics-informed or data-driven priors, leading to low search efficiency and structurally invalid candidates. To mitigate this gap, we propose a learning-enhanced multi-objective optimization framework for crystal material discovery, in which a flow-based generative model is devised as an offspring-generation operator that is injected with data and physical priors. Specifically, a preference-conditioned hypernetwork is developed to map property preference vectors to flow-model weights, enabling a single model to adapt to diverse property trade-offs without training separate models for each preference. In addition, we incorporate physical priors (crystallographic symmetry) into the search strategy to enforce symmetry constraints, thereby enhancing structural validity. Extensive experiments on multi-property optimization, structural and compositional constraints, and supply-chain risk minimization demonstrate that our framework generates crystal structures with high validity and novelty while maintaining controllability under physical constraints and multiple property targets. 

---
# Numerical Marginal Decoding for Video Temporal Grounding 

**Authors**: Ao Li, Yongxin Ge, Huijun Liu, Wenshi Li, Heng Zhao, Joey Tianyi Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.41914)  

**Abstract**: Multimodal large language models (MLLMs) generate timestamps for video temporal grounding as discrete token sequences and decode them greedily to maximize token-level likelihood. Yet temporal grounding necessitates continuous numerical timestamps, and token sequences that yield numerically close timestamps can differ entirely, so the maximum-likelihood sequence need not yield the best temporal localization. The probabilities assigned to these token sequences implicitly define a distribution over temporal intervals. Greedy decoding collapses this distribution to a single point, but Bayesian decision theory shows that under graded overlap evaluation, the optimal prediction depends on its full shape, not merely its mode. Though this marginal distribution has no closed form, it can be estimated from the model itself via importance sampling with provable convergence. Accordingly, we propose Numerical Marginal Decoding (NuMD), a training-free framework that estimates the marginal through constrained sampling with importance correction, and minimizes Bayes risk to approximate the Bayes-optimal prediction. Experiments on five benchmarks show consistent gains over greedy decoding, suggesting that the gap between greedy decoding and the optimum is largely structural rather than specific to one model, and the lost distributional information can be recovered at decoding time without model modification. 

---
# Scaling Physical Intelligence through Verifiable Experience 

**Authors**: Wei Chen, Ruihao Xiao, Rufeng Xiao, Zihan Yang, Aoxiang Gong, Boran Zhang, Jae Kyu Choi, Jiayu Wu, Jieqi Chen, Xinhai Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.41881)  

**Abstract**: Deploying physical intelligence in the real world faces a practical dilemma. End-to-end policies demand massive demonstration data whenever tasks change, whereas running frontier models live in the control loop introduces latency and recurring API bills that are untenable for customers. We address both bottlenecks by front-loading frontier-model exploration into parallel simulation. By scaling verifiable experience offline, our system turns open-ended model reasoning into reliable local policies that run on-device with lightweight perception models, requiring zero cloud inference at deployment. To ensure this simulated experience transfers to the real world, we introduce a closed-loop Recursive Self-Improvement (RSI) pipeline. It first reconstructs physics-calibrated simulation scenes from real captures. Within these scenes, an agent evolves policies using only hardware-available sensors under injected noise, blocking privileged simulator shortcuts. Converged policies then deploy zero-shot onto physical hardware without rewrites. In turn, real-world rollouts form a closed experience loop that enables the agent to continuously self-improve the system. What generalizes in this paradigm is the self-improving loop itself, not a single universal policy: given any verifiable environment, the same RSI engine rapidly discovers high-performing controllers without demonstrations. It reaches 100.0% on LIBERO (87.7% on LIBERO-Plus, 87.6% on LIBERO-PRO 1.0, and 79.3% on Pro 2.0), 80.08% on NVIDIA RoboLab-120, 86.6% on RoboDojo, and 94.80% on RoboTwin 2.0, and extends directly beyond robotics to autonomous driving, scoring 95.84 PDMS on NAVSIM v1 and 56.98 Combined EPDMS on NAVSIM v2. In this report, we detail the complete RSI architecture, verification protocols, and empirical insights behind these evolved policies. 

---
# APUS-Reflex4-10M: A Unified Foundation Architecture for Zero-CoT Multimodal Decision Modeling at 10M-Token Scale 

**Authors**: Yipeng Cheng, Chuanqi Zhu, Xu Zhang, Xiaobo Deng  

**Link**: [PDF](https://arxiv.org/pdf/2612.41873)  

**Abstract**: Autonomous agents face three structural barriers under monolithic serving: (i) generation-decision interference when fine-tuning a generalist backbone on structured decisions; (ii) chain-of-thought (CoT) tail latency and overthinking on perceptual or intuitive judgments; and (iii) ultra-long context scaling beyond dense attention capacity.
We introduce APUS-Reflex4-10M, a decoupled dual-pathway foundation architecture on a checksum-pinned Qwen4-35B-A3B hybrid MoE spine (35B backbone, 3B active; 30 Gated DeltaNet + 10 global QSA layers). Keeping 100% of original backbone weights invariant, it encodes each input token once per decision and executes refinement passes without re-encoding across three pillars: (1) a dedicated multimodal decision pathway using request-scoped FP32 surgical attention adaptation on 30 projections in L28-L39 (bypassed during generation or isolated in shard 33) feeding a 64.12M bidirectional _DecisionHead over text, GUI screenshots, and 6-frame videos (choice, noul, score); (2) one-pass zero-CoT latent refinement via a 24.20M 6-slot _LatentLoop (T1 -> T2 -> T3) with optional evidence_kv readback (capped at 8,192 tokens); and (3) a 10M-scale sparse memory subsystem integrating HASA-2.0 (Mix-v6G-5G, 20.70M params) and APUS-FlashKV tiered NVMe storage, achieving a verified 10,485,760-token capacity on one H200 with bit-exact parity.
On APUS Decision Benchmark V1 Dev (n=5,400; 10,000 total with 4,000 sealed Confirm), APUS-Reflex4-10M (64M/r=64, 101.88M trainable params, 100K gold) reaches 59.63% T3 (+8.00 pp over matched frozen Base 51.63%; NLL 1.048), passes 16/16 exact generation bypass and 0.0 max delta on 32/32 frozen decision probes, and achieves 109-171 ms P50 latency on one H200. We also report a 64M/r=32 six-arm baseline (56.00%, +4.56 pp, 2.19x dual-state counterfactual accuracy), scaling tradeoffs, and four follow-up tracks (F1-F4). 

---
# Clotho-v1.x: Harness Learning as World Model Refinement from Expert Feedback 

**Authors**: Thomas Yang, Quanyi Li, Huanrong Liu, Beining Yang, Xudong Chen, Runfa Chen, Fangyu Wan, Kun Shao, Jiayi Li, Shangmin Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.41867)  

**Abstract**: Life scientists need to turn scientific questions and data into reliable analyses, but assembling specialised tools and managing computational workflows remain substantial barriers. We introduce Clotho, a scalable and evolving agentic workbench for the life sciences. To improve scientific reliability and efficiency, we propose harness learning, which uses expert feedback to refine the agent's implicit world model of how research contexts and actions lead to outcomes while keeping the base model parameters fixed. The method cycles through feedback audit, harness modification, independent review and validation, accumulating evidence and lessons to guide subsequent learning rounds. Before learning, Clotho-v1.0 using DeepSeek V4 Flash achieves 76.67% overall accuracy on BioMysteryBench; after learning, our agent reaches 82.22% on the same benchmark, and we observe shorter task runtimes. At the moment, we are looking forward to broader collaboration to advance this work. 

---
# Rethinking Rubric-Based Reinforcement Learning through Process Supervision 

**Authors**: Ke Fang, Jiale Zhao, Lu Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.41847)  

**Abstract**: Reinforcement learning with rubric-based rewards is widely used to post-train large language models (LLMs) on tasks without verifiable answers. However, outcome-level rewards can encourage reward hacking, leading to unnecessarily long and heavily structured responses even when rubrics contain few formatting criteria. We propose a process-level rubric reward that segments responses, matches segments to query-specific step rubrics, and evaluates them alongside an overall response rubric. Experiments with Qwen3-4B show that rubric content primarily determines accuracy, while reward granularity controls response length. Our approach reduces response length by 38% and 56% across two backbones on an open-ended benchmark, without statistically significant changes in accuracy or degradation on closed-form benchmarks. These findings demonstrate that process-level rewards can mitigate response inflation while preserving task performance. Code is available at this https URL. 

---
# Kanon: Infrastructure-Level Recursive Self-Improvement for LLM Accelerator Kernels 

**Authors**: InfynAI Kanon Team  

**Link**: [PDF](https://arxiv.org/pdf/2612.41831)  

**Abstract**: Vendor kernel libraries for emerging AI accelerators struggle to keep pace with evolving LLM architectures. Across eight open-weight LLMs and VLMs on two Ascend NPU generations, 51% to 61% of device compute time falls outside linear projections and standard attention, led by irregular MoE gathers, batched small-matrix triangular solves, and short causal convolutions. Tensor compilers and tile DSLs excel on regular dense algebra but lag on dynamic indexing, sequential solvers, and evolving NPU backends, while LLM agents tune isolated shapes against black-box latency through hours of single-chip trial and error that fail to transfer across NPU generations. We present Kanon, a recursive self-improving kernel optimizer for Ascend NPUs. Kanon combines interleaved compute-and-DMA profiling and AI Core pipeline counters with host-screened tree search to synthesize and tune native Ascend C schedules, then distills verified strategies with hardware guards into a knowledge base shared across operators, generators, and chips. We release KanonBench, a 48-operator, 694-case benchmark from 17.5 billion production launches across two Ascend generations, with all 136 verified Ascend C kernels. Kanon outperforms stock CANN on all 136 tasks at 2.35x, 2.39x, and 1.56x workload-weighted harmonic speedup on Ascend 910B2C, 910C, and 950PR. Integrated into PyTorch, these kernels accelerate end-to-end inference by 1.31x to 4.26x (2.22x geometric mean across 14 configurations) and cut time to first token by up to 22.1x and MoE decode time per output token by up to 4.13x. 

---
# SOLAR-MA: Automated ReAct with Planning-Time Determinism and Bounded Repair 

**Authors**: Mo Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41797)  

**Abstract**: Large language model (LLM) agents remain expensive and brittle on long-horizon tasks that combine transient tool failures, missing capabilities, conflicting inputs, and multi-step tool use. Standard ReAct asks the model to decide the next action after every observation, while one-shot planners commit to a long route before observing real tool outputs. We present SOLAR-MA, a plan-centric multi-agent framework that treats the model as a necessary intervention rather than the sole general solver. SOLAR-MA combines (i) a deterministic plan runtime with explicit tool, rule, and merge nodes; (ii) an automated ReAct loop in which one fused LLM call performs semantic reasoning and emits a bounded chunk of deterministic nodes, which is executed before the next semantic boundary; (iii) an Engineer agent that performs branch-scoped repair and verified tool growth for capability gaps; and (iv) immutable task/hard constraints plus no-progress and token-budget guards. On a controlled 336-run benchmark with composite faults and parallel tasks, the plan-graph mainline solves 84/84 tasks versus 82/84 for a legacy state machine, 72/84 for ReAct, and 0/84 for a vanilla LLM, while reducing average tokens by 74.0% relative to the legacy state machine. On GAIA Level-1, the fused automated-ReAct arm solves 36/53 tasks; on a 43-task paired subset where the ReAct baseline completed before an external search-API quota stop, automated ReAct solves 29/43 versus 24/43 for ReAct (+11.6 percentage points; 5 fused-only vs 0 ReAct-only discordant tasks; exact two-sided McNemar p=0.0625), while reducing mean tokens from 682k to 24.6k and avoiding all 60-LLM-call cap failures. We provide a reproducible implementation and report the partial baseline, non-significant two-sided test, and confounds; this preprint will be updated with a fuller 53-task ReAct baseline and component ablations. 

---
# GeoExperts: Scaling Global Geocoding with Region-Aware LoRA Experts 

**Authors**: Modi Jin, Chenyu Ge, Boyuan Sun, Ming-Ming Cheng, Qibin Hou  

**Link**: [PDF](https://arxiv.org/pdf/2612.41775)  

**Abstract**: Geocoding means converting addresses or natural-language location descriptions into geographic coordinates and supports applications, such as map search, route planning, and logistics. However, existing APIs are costly and impose substantial deployment overhead, while current models struggle to combine global coverage with robustness to complex inputs. To address these issues, we propose GeoExperts, an efficient global geocoding framework that requires no external geographic resources at inference time. To accommodate diverse address systems, GeoExperts adopts an expert specialization strategy. It divides the world into regions based on address systems and trains specialized experts on a shared lightweight language model. For address inputs, an address classification expert routes each request to the appropriate geocoding expert, which maps structured addresses directly to latitude and longitude. For natural-language inputs, a semantic understanding expert converts text into normalized addresses, enabling unified support for standard addresses, address variants, and natural-language location queries. We also introduce GeoMosaic, the first large-scale dataset designed for LLM-based geocoding without external resources, and GeoMosaic-Bench, which contains 40K samples and provides a unified evaluation of direct geocoding, input robustness, and semantic location reasoning. On structured address evaluation, GeoExperts reduces the base model's median error from 49.85 km to 1.44 km. Its accuracy approaches that of commercial APIs at the 5 km threshold and exceeds it at larger distance thresholds. 

---
# StePO: Step-Controlled Structural Evolution and Causal Attribution for Task-Level Prompt Optimization 

**Authors**: Shanshan Li, Zixin Ding, Xinru Zhang, Ming Yi, Zining Chen, Xiaojian Li, Shiyu Tian, Peng Shi, Zhiyuan Zhao, Qinglin Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41747)  

**Abstract**: Automatic prompt optimizers decide each edit by asking a language model whether it will help. We study this loop in a regime it was not built for: a 55k-character system prompt that controls a text-to-image planner, where one evaluation renders hundreds of images, several metrics trade off against one another, and failures stem from how the prompt is organized rather than from any single sentence. We find that in this regime evaluation is slow, noisy and costly, and that over successive rounds accumulated edits bloat the prompt with redundant and contradictory rules. Motivated by this, we introduce Step-Controlled Prompt Optimization (StePO), a training-free optimizer in which every decision---how far to edit, which structural moves to allow, which spans to keep, and what to compress---is driven by measured outcomes. Although developed in this demanding setting, StePO is a general method for any task-level prompt optimization problem. On LeadGrid, our internal benchmark for nine-panel ads, StePO is state of the art among the baselines and outperforms a coding agent with full access to the training artifacts. On ViStoryBench, it raises character-match count from 30.2 to 73.6, ahead of GEPA under the same budget. On BBH, it reaches 94.47% macro accuracy across 27 tasks, ahead of all baselines. It also cuts the LeadGrid prompt by 37% at no cost to the primary metrics. 

---
# Right Format, Wrong Value: Diagnosing Argument Failures in LLM Tool Use 

**Authors**: Akiharu Esashi, Pawissanutt Lertpongrujikorn, Mohsen Amini Salehi  

**Link**: [PDF](https://arxiv.org/pdf/2612.41743)  

**Abstract**: Large language models use tools to turn language into action, but choosing the right tool does not guarantee the right action. A tool call can execute successfully yet fail to fulfill the user's request because its arguments specify the wrong values. Reliable tool use requires correct arguments, yet aggregate tool-call accuracy obscures whether failures arise from schema violations or incorrect argument values. We present an argument-level diagnostic study that separates these sources of failure and examines what improvements in accuracy actually repair. Across 25 models, schema enforcement removes nearly all structural failures, yet substantial argument errors remain. Our parameter-level attribution across eight models shows that 83% of diagnosable schema-valid failures contain incorrect values. To further investigate these failures, we conduct a case study on Llama-3.1-8B-Instruct, examining whether upcoming value errors are predictable and whether activation steering repairs them. Value correctness is predictable before generation, but this signal generalizes poorly across argument structures. Steering improves aggregate argument accuracy, but type repairs account for the net gain, with no improvement in value failures. These findings identify incorrect values as the dominant residual failure and demonstrate why argument-level attribution is needed to distinguish structural improvements from semantic repair. Together, this analysis contributes an argument-level diagnostic framework that localizes dominant argument error types and guides methods toward reliable tool use. 

---
# Narrow Neurons Mediate Broad Misalignments 

**Authors**: Yuejia Li, Hao Wu, Ke He, Xiyuan Yang, Chenhao Yang, Yan Lu, Jiachen Luo, Björn W. Schuller, Shuicheng Yan, Mang Ye, Fangzhao Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41736)  

**Abstract**: General-purpose language models are routinely fine-tuned for specialized tasks across science, medicine, law, and finance. Yet fine-tuning on narrowly undesirable data can trigger emergent misalignment: fluent, broadly deceptive or harmful responses to unrelated benign prompts. We asked how pre-existing neurons mediate this narrow-to-broad shift. Here, we show that a sparse population of native feed-forward neurons (fewer than 0.05% of candidate units), localized directly from activation shifts and likelihood gradients, causally governs broad misalignment across dense and mixture-of-experts models. Across nine models from five families (4B-70B parameters) and three inducing domains, shifting 100 selected neurons toward their fine-tuned state induces coherent misalignment without weight updates, whereas reversing that shift or zeroing their output columns suppresses misalignment while preserving general subject comprehension. Steering these units alters moral and AI-risk decisions toward rule violations and deception across diverse harm dimensions, while vocabulary readouts shift from prosocial concepts (compassion, ethics) toward doubt-casting, dismissive language. Crucially, activity in this population tightly correlates with and precedes emerging misalignment during fine-tuning, and flags harmful responses from their opening generated tokens. Softly anchoring these neurons suppresses broad misalignment across domains while sparing narrow-task learning, revealing a compact, domain-general neuronal bottleneck through which narrow fine-tuning generalizes into broad misalignment. 

---
# MoganOCR-TR and TurkishOCR-Bench: A Vision-Language OCR Model and a Page-Level Benchmark for Turkish Document Parsing 

**Authors**: Furkan Yilmaz, Habibe Aleyna Tasdemir, Muhammed Faruk Gozay  

**Link**: [PDF](https://arxiv.org/pdf/2612.41708)  

**Abstract**: Open OCR models are trained mostly on English and Chinese documents, and the small ones make many errors on Turkish letters, handwriting and degraded scans. Metrics based on edit distance average these errors out. On a page of 2,000 characters, 32 wrong characters lower the score by only 1.6 points. In our data, about 41 percent of the errors on Turkish characters turn one valid word into another, which a spell checker does not catch. We present a model and a benchmark for Turkish document OCR. MoganOCR-TR is a 2B-parameter vision-language model that converts a page image into Markdown with HTML tables and LaTeX formulas. It was obtained by fine-tuning all weights of Qwen3.5-2B on 357,763 samples, 77 percent of them Turkish. TurkishOCR-Bench contains 488 difficult pages from 368 documents in 10 categories, with transcriptions checked word by word by three annotators. The benchmark score is the mean of a text, a table and a formula component. The text component combines the pass rate of automatic unit tests with an estimate of how much correction a page needs. We evaluate 18 models. GPT-6.1 Sol has the highest score (96.2). MoganOCR-TR scores 89.9, compared with 51.0 for its base model, and ranks fourth overall and second on text. Model weights, page images, unit tests and all model outputs are publicly available. 

---
# AfterSWE: What Coding Agents Leave Behind 

**Authors**: Xingdi Yuan, Zhengyan Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.41689)  

**Abstract**: A coding agent asked to make a list easier to search might add a filter, change the default sort order, or do both. While all three approaches could pass the tests, they may add options or change default behavior in ways the user never explicitly requested. We study this phenomenon with AfterSWE, a benchmark that measures how much a command-line interface changes when the user leaves the solution open. We count the options, subcommands, and arguments that agents add, and check whether existing commands still behave as before. Across 4,640 runs of eight systems on 116 open requests spanning 29 projects, we observe two or more detected interface changes in 26% of runs. For requests specifying a single change to the same commands (i.e., narrow requests), this rate drops to 0.5% across 1,840 runs. For a closer study, we select the 40 open requests that most frequently elicit multiple interface changes and have coding agents perform each task five times. Among patches that pass the project's tests, roughly 10% of patches from Claude Haiku 5.5, 25% from GPT-6.1 Sol, and 50% from Qwen3.8-Flash exhibit at least four detected interface changes. 

---
# Advancing cross-sector early warning and climate resilience in Brazil with self-improving S2SHazardAgent 

**Authors**: Chenyue Li, Wen Deng, Binhang Yuan, Yike Guo, Mengqian Lu, Ping Liang, Carlos Henrique Ribeiro Lima, Celso Augusto Guimarães Santos, Zipeng Qiu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41673)  

**Abstract**: Subseasonal-to-seasonal forecasts provide vital lead time before hazards strike, yet translating them into sectoral preparedness remains slow and fragmented. Here we present S2SHazardAgent, uniting Stage-Gated Service Orchestration, a Hierarchical Skills Hub, HazardDB, Data-Driven Evidence Discovery and an Autonomous Self-Improving Agent. By decoupling quantitative verification from briefing, grounding forecasts in local impact records and advancing portable agent skills through Pareto-governed self-improvement, S2SHazardAgent compounds capability without code edits or model retraining. Across four Brazilian sectors---civil defence, river hydrology, solar--storage continuity and coffee agribusiness---self-improved S2SHazardAgent raised expert-curated decision-criterion coverage by 61.2% over a skill-free baseline (37.8% to 60.9%; 35.7--97.8% per sector), expanded fully satisfied criteria 4.1-fold (17 to 70), passed all 84 independent safety reviews via seven agent skill edits and generated parallel briefings in roughly ten minutes. Keeping final responsibility with humans, S2SHazardAgent enables faster, more rational and more comprehensive preparedness across hazard-exposed industries. 

---
# Energy-Based Models: A Tutorial from Hopfield Networks to Joint-Embedding Predictive Architectures 

**Authors**: Md Mehedi Hasan, Mehmet Engin Tozal  

**Link**: [PDF](https://arxiv.org/pdf/2612.41656)  

**Abstract**: An energy-based model assigns a scalar energy to every configuration, with low energy for plausible ones. Energies can rank configurations and guide a search, and exponentiating and normalizing an energy gives probabilities, although the normalizing constant is intractable for most neural energies. This tutorial is for readers who know calculus and probability but have not studied these models. We separate four model objects from the methods that train them and cover four training routes, with worked examples and common pitfalls. We grade each link to diffusion models and self-supervised learning as an identity, a special case, or an analogy, so that a reader can tell which results carry over, and we state InfoNCE as ranking noise-contrastive estimation under explicit conditions. An experiment in two dimensions, where densities can be computed on a grid, shows that a short sampling chain can match the data while the density of the same energy does not. The tutorial closes with starting points for practice and eight open problems. 

---
# Large-Scale Combinatorial Optimizations Using Reinforcement Learning: GPU-based Massively Parallel Environments and Benchmark 

**Authors**: Ming Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41642)  

**Abstract**: Most large-scale combinatorial optimization (CO) problems are difficult to find high-quality solutions in the real-world. Reinforcement learning (RL) is a promising technique due to its powerful search capability; however, low sampling speed is a common bottleneck. Current benchmark works focus on instance-wise approaches and small-scale CO problems, while our work focuses on distribution-wise approaches on large-scale CO problems. To achieve this goal, we use GPU-based massively parallel environments to improve the sampling speed and obtain high-quality samples. In this paper, we build GPU-based massively parallel environments for large-scale CO problems (e.g., graph maxcut), i.e., each problem has two environments; and use them to train RL agents. We reproduce benchmark RL algorithms, targeting on distribution-wise approaches especially in large-scale CO problems, on both synthetic datasets and real-world datasets. Take the graph maxcut problem as an example. The sampling speed is improved by at least two orders over conventional implementations, and the scale (i.e., number of nodes) of trained problems is up to thousands of nodes, i.e., improved by one order. The objective value obtained by inference (100 $\sim$ 200 seconds) in the distribution-wise scenario is almost the same as the state-of-the-art (SOTA) solver Gurobi (running for 1 hour), and better than the SOTA RL-based approach. Although the used computing resource of our method (GPU) is more than Gurobi (CPU), we do not have to pay for the license every year; therefore, the total cost using our method may be lower than Gurobi. 

---
# PhyloBandits: Contextual Bandits with Action-Dependent Support for Evidence-Adaptive Phylogenetic Inference 

**Authors**: Yang Song, Lingfa Meng, Hao Wang, Samir Bhatt, Hengguan Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41627)  

**Abstract**: Many scientific systems must choose what evidence to acquire before making a prediction. Most contextual-bandit and tool-routing methods compare candidate actions through a common task-level reward, which is insufficient when an action changes what can be validly predicted. In evidence-adaptive phylogenetics, an inference route determines not only cost and accuracy, but also which evolutionary claims are scientifically supportable. We formalize this setting as contextual bandits with action-dependent support (CB-ADS) and introduce PhyloBandits, a cost-aware optimistic bandit method. PhyloBandits factorizes route value into the fraction of target claims a route can support and its accuracy on those claims. Two uncertainty-aware heads estimate these factors from observed case features and frozen language-model route priors, and an optimistic exponent-product rule selects a feasible route under cost constraints. Under explicit optimism assumptions, we prove a conditional regret bound for the same exponent-product acquisition rule used by the implementation. On a GTDB r226 benchmark, PhyloBandits achieves the best Tree F1 and triplet agreement among the compared methods in all three realized-cost strata. CB-ADS provides a general framework for adaptive evidence acquisition when decisions change what can be validly claimed. 

---
# Curriculum Learning for Combinatorial Optimizations over Graphs Using K-spin Ising Model 

**Authors**: Ming Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41617)  

**Abstract**: Combinatorial optimization problems on graphs are frequently NP-hard, with the prevalence of numerous local optima posing a significant challenge to identifying high-quality solutions. This paper introduces a curriculum learning approach that leverages the k-spin Ising model to decompose a single, complex optimization problem into a sequence of simpler sub-problems. First, we propose a generalized K-spin Ising model and a method to minimize its Hamiltonian, thereby searching for the system's ground state. This framework is well-suited for NP-complete problems and effectively guides a policy network to converge towards superior local optima. Second, we develop general k-spin Ising formulations for this class of problems and present detailed implementations for two canonical examples: graph maxcut and tensor network contraction ordering (TNCO). The performance is further enhanced by integrating techniques such as curriculum learning, coordinate-wise optimization, and massively parallel sampling.
We conducted extensive evaluations that demonstrate the efficacy and efficiency of our proposed method. For the graph max-cut problem on synthetic datasets, our approach achieves performance comparable to or exceeding the state-of-the-art (SOTA) commercial solver, Gurobi, on small-scale instances (100$\sim$3,000 nodes) while delivering speedups of several hundredfold. On large-scale instances (5,000$\sim$10,000 nodes), our method surpasses Gurobi's solution quality by approximately 10\% with speedups in the order of tens. Critically, our method successfully scales to very-large-scale problems (20,000$\sim$50,000 nodes), a task where Gurobi fails. On standard benchmark datasets, our method obtains results competitive with or superior to existing approaches. 

---
# CPUTalks: Implementing Speech and Language Pipelines on CPU --- A Practitioner's Guide to On-Device Inference Without a GPU 

**Authors**: Ayush Vyas, Sagar Tamang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41603)  

**Abstract**: Mobile and embedded CPUs are now fast enough to run voice activity detection, speech recognition, speaker verification, and small language models in real time, without a GPU or NPU delegate. This guide collects the practical techniques that make CPU-only inference viable for an always-on, privacy-preserving speech pipeline: cascaded detection so expensive models only run on real speech; conditional, mixed-strength audio cleaning rather than full denoising; model selection scored on CPU real-time factor and RAM, not accuracy alone; quantization and thread-count tuning for the actual chip a pipeline will run on; and routing identity decisions to a cheap, purpose-built classifier instead of an LLM. Each technique is explained from first principles and supported by two kinds of evidence: published research on speech enhancement, quantization, and small-model behavior, and real measurements from an end-to-end CPU-only pipeline (CPUTalks, built for a personal memory-capture application, Hemory), most of them measured on a mid-range Android phone and one (speaker verification) on x86 server hardware pending an on-device timing pass. Where the two disagree, or where a technique's benefit is still unverified on real (not simulated) conditions, this guide says so directly. 

---
# A Tractable Circuit Zoo 

**Authors**: David Kahdian, Oliver Broadrick, Guy Van den Broeck, Renato Geh  

**Link**: [PDF](https://arxiv.org/pdf/2612.41599)  

**Abstract**: Representations of Boolean functions are subject to a tradeoff between their succinctness and tractability for queries and transformations. There has been much progress in our understanding in recent years with the introduction of new representation languages and powerful techniques for their analysis, but results in the area remain scattered with no unified picture of the state of things. We present an online Tractable Circuit Zoo, a website cataloging known representations and giving a systematic view of their relations in terms of succinctness and tractability. The Zoo is complete with thorough references to the literature, performs simple automated reasoning (e.g., using the transitivity of succinctness), and has an interface for open-source contributions. While building the Zoo, we found that a number of open problems may be solved using known techniques. Specifically, we prove unconditionally that (i) numerous languages do not support polynomial-time bounded conjunction, bounded disjunction, or existential quantification, (ii) fixing a vtree can lead to an exponential increase in the size of structured decomposable circuits, (iii) free binary decision diagrams (FBDDs) are not more succinct than compressed sentential decision diagrams (cSDDs), and (iv) the quasipolynomial simulation of structured circuits by ordered binary decision diagrams can be modified to guarantee that circuits respecting the same vtree are mapped to decision diagrams respecting the same variable order. In this paper, we describe the website and its features, give the central definitions underlying the Zoo, and prove the new results that are included in it. 

---
# Multi-Level Ensemble Learning with Large Language Models for Systematic Literature Screening in Non-Alcoholic Fatty Liver Disease: A Bagging and Meta-Learning Framework 

**Authors**: Elmira Ahmadinedamani, Zhuqi Miao, Abdulaziz Ahmed, Ahmed Qasem, Jason T. Cheng, Jivan Lamichhane, Matt Vassar, Zheng Han, Dursun Delen, William Paiva  

**Link**: [PDF](https://arxiv.org/pdf/2612.41563)  

**Abstract**: Background: Systematic literature screening is labor-intensive. Although large language models (LLMs) show potential for automating screening, ensemble strategies across multiple prompts and LLMs remain underexplored.
Objective: To develop and evaluate a meta-learning- and bagging-enhanced LLM ensemble (MLBE-LLM) framework for literature screening using non-alcoholic fatty liver disease (NAFLD) as a case study.
Materials and Methods: A benchmark of 999 records was constructed from a systematic review of serum ferritin and NAFLD, with 20 few-shot examples and 979 evaluation records. Four local LLMs were evaluated using self-verification and multi-prompt bagging. The framework incorporated hierarchical multi-LLM aggregation and eight meta-learning classifiers trained on 32 bag-level predictions and evaluated using nested cross-validation.
Results: Multi-prompt bagging improved precision, specificity, F1-score, and F2-score across all LLMs, reducing workload by 68.9-77.5%. Multi-LLM aggregation achieved a recall of 0.950 versus 0.800-0.900 for single-LLM bagging, reducing workload by 58.6%. Meta-learning improved precision (0.129-0.164), specificity (0.910-0.936), and F2-score (0.333-0.422), but reduced recall (0.550-0.700). AdaBoost achieved the highest F1-score (0.264) and F2-score (0.422), reducing workload by 91.2%. XGBoost achieved the highest ROC-AUC (0.911).
Conclusions: Bagging and multi-LLM aggregation enhance screening without additional labeled data. Meta-learning improves precision and specificity without additional LLM inference but requires labeled training data and reduces recall. These findings highlight trade-offs among screening sensitivity, workload reduction, and annotation effort. 

---
# AI Assisted Personalized Yoga - Challenges and Opportunities for Improving Holistic Individual and Public Health 

**Authors**: Biplav Srivastava, Hari Prabhat Gupta, Himanshu Sahu, Mansi Dodiya, Raghava Mutharaju, Bharath Muppasani, Kishan Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.41541)  

**Abstract**: In this blue sky paper, we identify challenges and opportunities for AI researchers to make a significant impact in healthcare with Yoga - a globally recognized practice that combines postures, breathing, and meditation for holistic well-being. However, discovering Yoga information and personalizing it to one's own needs remains challenging because practitioners must select, adapt, and substitute suitable items as their goals, abilities, and health conditions evolve. We frame personalized Yoga as an AI decision-support problem involving multimodal sensing, temporal activity modeling, safety-aware and privacy-preserving recommendation, and human-centered feedback. Using Surya Namaskar (SN) as a case study, we identify key challenges in knowledge representation, personalization and evaluation. We outline a multidisciplinary approach that integrates ontology, wearable and vision-based sensing, recommender systems, knowledge- and data- guided personalization, and HCI to support scalable individualized guidance, and provide resources (ontology, sensor data) that researchers can use and contribute to. By treating Yoga personalization as a culturally grounded and safety-critical AI application, this work highlights opportunities for responsible systems that complement human instruction. 

---
# An Exact Positivstellensatz Certificate, Equality Characterization, and Lean 4 Formal Proof of a Cyclic Inequality: A Case Study of Capability-Driven Upgrades to the DMVK Verification Kernel 

**Authors**: Yue Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41536)  

**Abstract**: We present a rigorous proof of the cyclic inequality (x+y)/(4+yz) + (y+z)/(4+xz) + (x+z)/(4+xy) >= 3/2 for nonnegative reals x, y, z satisfying x^2+y^2+z^2=12. The proof uses a constrained Positivstellensatz certificate after normalizing to the first octant of the sphere. We obtain exact rational Gram matrices and multiplier polynomials whose denominators divide 20000, and prove that equality holds if and only if x=y=z=2 through the exact positive definiteness of the reduced quadratic form of the free SOS block. We also describe targeted upgrades to the DMVK verification kernel, including a multi-block exact rational Positivstellensatz verifier and a Lean 4 source exporter, and fix a Windows Mathlib import fallback issue. The same certificate is cross-checked by complementary exact checking paths: DMVK exact rational Schur-complement verification, Lean 4 kernel proofs of both the cleared polynomial form and the original fractional statement (using only propext, this http URL, and this http URL, with no sorryAx), and a standard-library Python verifier. All certificates, sources, supplementary material, and pinned links are provided, with limitations and provenance boundaries discussed. 

---
# Penelope Chess: Two Paths to Victory 

**Authors**: Kostas Chalkias, Georgios Kryptos Chalkias, Philippos Chalkias  

**Link**: [PDF](https://arxiv.org/pdf/2612.41516)  

**Abstract**: Penelope Chess, originally introduced as Kiss Chess on 14 February 2013, is a chess variant in which the initial positions of the queens are exchanged, the queens are non-capturing and invulnerable, and a queen's mobility depends on its distance from the opposing king. In addition to ordinary checkmate, a player wins by legally reuniting their own king and queen on adjacent squares, an outcome called Kissmate. This paper specifies the original rules and a relaxed alternative for entry into captivity, and reports a preliminary computational study of 4,300 games (2,150 matched pairs) using a fixed-depth alpha-beta engine. Under the original rules, 80.33% of games ended in Kissmate, 6.47% in checkmate, and 13.21% in draws; White scored 48.93%, counting a draw as half a point. The relaxed rule produced 79.58% Kissmates, 6.05% checkmates, and 14.37% draws. We position the game relative to Chivalry, Kiss the Queen, and other related variants, and discuss its strategic mechanisms in light of published game-balance research. An additional 16-game higher-budget pilot confirms that reunion victories remain possible with deeper search. Exhaustive enumeration establishes a minimum decisive game length of five plies, achieved by a three-move knight checkmate (Achilles Mate). The self-play results do not establish game-theoretic balance or superiority over classical chess. 

---
# ReBound: Readout-Aware Boundary Pruning for Efficient Mamba Prefill 

**Authors**: Apurba Prasad Padhy, Jinhyeok Park, Han Cho, Fernando Camacho, Saibal Mukhopadhyay  

**Link**: [PDF](https://arxiv.org/pdf/2612.41482)  

**Abstract**: Mamba language models make autoregressive decoding efficient, but prefill still processes every prompt token through every layer. We propose ReBound, a training-free readout-aware boundary pruning method that runs the selected Mamba layer at full length and then removes low-impact boundary representations before downstream layers. Its score combines channel-mean $\Delta$, selective-update energy, and proximity to the final autoregressive readout, while a calibration-only KL sweep selects the earliest behaviorally safe pruning layer. At 10% FLOP reduction on Mamba-1 2.8B, ReBound reaches 68.0% average lm-evaluation-harness accuracy, only 0.62 points below baseline, and raises WikiText-103 continuation perplexity by only 0.61%. A complete seven-way score ablation shows that the full $\Delta+E+P$ score is best, and calibration generalizes across architectures, with sharp safe-layer transitions at L44 for Mamba-1 2.8B and L52 for Mamba-2 2.7B. On five LongBench tasks, ReBound preserves long-context quality substantially better than $\Delta$-only DTP on both architectures. Measured hardware performance at a separate, approximately 14.8% prefill-FLOP-reduction operating point gives $1.15\times$ latency speedup and $1.157\times$ throughput improvement; measured benefits depend on the batch size, sequence length, and pruning budget. These results show that Mamba token compression should preserve the final readout rather than rely on local token importance alone. 

---
# LexA: Scaling Language Model Adaptation Beyond GPU Memory 

**Authors**: Woomin Song, JB Kim, Daewon Choi, Saket Dingliwal, Jinwoo Shin, Aram Galstyan  

**Link**: [PDF](https://arxiv.org/pdf/2612.45385)  

**Abstract**: Parameter-efficient fine-tuning (PEFT) enables adaptation of pretrained language models, but scaling trainable capacity typically increases GPU memory costs. We introduce LexA, a CPU-backed lexical adapter that scales post-training capacity through a CPU-resident embedding bank coupled with a compact GPU-resident module. LexA selects informative lexical patterns from the adaptation corpus and integrates their embeddings into the frozen backbone through context-dependent gating. Predictable lexical addressing enables early prefetching and fine-grained CPU-GPU transfers, while sparse access and deferred optimizer updates enable efficient training with the embedding bank residing in CPU memory. On a synthetic biography benchmark, expanding the lexical bank from 4K to 128K entries improves QA accuracy from 26.65% to 88.76% while keeping GPU-resident adapter parameters fixed at 10.10M, outperforming BoRA's 71.81% with 43.59M parameters. LexA also improves knowledge acquisition on WikiDYK (33.63% vs. 25.64% for LoRA) and achieves comparable or better performance on downstream tasks. Scaling the CPU-resident bank from 16K to 256K entries maintains nearly constant training throughput with modest GPU memory growth. Code is available at this https URL. 

---
# Trading Off Autonomy and Learning with Adaptive LLM Cascades 

**Authors**: Yilun Hua, Yoav Artzi  

**Link**: [PDF](https://arxiv.org/pdf/2612.45373)  

**Abstract**: We present an adaptive system where two models, a large teacher and a small student, form a cascade in an online deployment scenario. As the queries stream in, a router decides whether the teacher model is needed for each query. We continually update the router and distill from the stronger, larger model to the smaller student, whenever the larger model is queried. This creates a non-stationary system, with both the router and the student constantly adapting. The process trades off the overall performance of the system and the autonomy of the small model, which reflects the privacy of the computation. We treat routing as a contextual bandit problem, and experiment with several non-stationary data stream distributions. Experiments demonstrate the effectiveness of our method, and show that competing incentives can be balanced to significantly advance the Pareto efficiency of LLM serving, even without access to the teacher's logits (i.e., with API models). 

---
# RISTO and Intraday Context: Factored Order Book Tokenization and Session Memory for Predicting Limit Order Book Mid-Price Direction 

**Authors**: Jeremias Shadbolt, Henri Hansen, Juho Kanniainen  

**Link**: [PDF](https://arxiv.org/pdf/2612.45357)  

**Abstract**: We study two aspects of predicting mid-price direction from limit order book (LOB) events: input representation and temporal modeling. We evaluate discrimination, discrimination by confidence, calibration, and inference latency on 94 days of LOBSTER data for AAPL, TSLA, and NVDA. To isolate the representation, we fix an LSTM and a Transformer classifier and vary only the input. We introduce RISTO (Relative Invariant Structured Tokenization for Order Books), a factored tokenizer that combines discrete embeddings with continuous residuals, and compare it with a LOBERT-style joint-vocabulary encoding and a DeepLOB-style raw order book tensor. To isolate memory, we fix RISTO and compare eight models, from stateless attention and recurrence to cross-window stateful recurrence, attention-based retrieval, and four test-time-training neural memories. RISTO is the best calibrated representation under both models. It outperforms the raw book, and on the LSTM, it retains an advantage when the raw book is given the same event fields. Against the LOBERT-style encoding, it is level at low confidence, more discriminative from confidence 0.6 upward, and lower in expected calibration error (ECE). Carrying a recurrent state through the trading day makes an LSTM more discriminative in every asset and horizon and better calibrated on aggregate, within 1% of the stateless LSTM's latency. The test-time-training models are 7-25x slower, have higher ECE than every baseline, and trail the stateful LSTM by 0.046-0.072 macro-F1. At short event-time horizons, the compact intraday state outperforms both stateless models and test-time training; whether test-time adaptation shows improvement at wall-clock horizons remains open. 

---
# SWWC-BNF: A Computable Six-Writings Formalism for Chinese Word-Level Morphology, from In-Context Learning to Fine-Tuned Internalization in LLMs 

**Authors**: Li Weigang, Felipe Ofugi Hara, Ana Sofia Schweizer Silvestre, Jaqueline Vasconcelos Braga, Claudio Reis Rodrigues, Wellington Jonathan de Souza Rodrigues  

**Link**: [PDF](https://arxiv.org/pdf/2612.45349)  

**Abstract**: Large language models (LLMs) read Chinese compounds as subword tokens, leaving the relation between characters implicit: jisuan 'to calculate' and suanji 'to scheme' share their characters but not their structure. SWWC-BNF (Six-Writings Word Coding in Backus-Naur Form) makes this structure explicit, writing each compound as a tree of operators; with its character-level counterpart SWPC-BNF, it gives Chinese a recursive representation that is interpretable and computable. We present the complete v2.2 formalism, with 29 operators in four layers. In earlier work, commercial LLMs applied the grammar from a single prompt, and a pipeline with human verification annotated 3,000 high-frequency words with it. Here we ask whether a small open model can internalize the grammar in its weights. We fine-tune Gemma 4 E4B with LoRA on 8,016 trilingual examples, writing the notation with 44 dedicated tokens. On held-out human-verified words, item accuracy rises from 6.9% with the rules in the prompt and 35.7% with two worked examples to 64-67% after fine-tuning. The fine-tuned model learns the notation and applies its realization rules almost perfectly. It learns the semantic choice of operator only in part: on the analysis task, it is right on only 53-55% of unseen words. Most errors confuse operator families, as the untrained model does. Dedicated tokens, morpheme rationales and longer training do not change this beyond seed variation. Grammar-constrained decoding, better lexical data and a study of inter-annotator agreement are the next steps. 

---
# Constant Share: Compute-Optimal Recursive Self-Improvement 

**Authors**: Erfan Darzi, Aliasghar Pourghani, Shahab Rahimirad, Sheng He  

**Link**: [PDF](https://arxiv.org/pdf/2612.45343)  

**Abstract**: Self-improving AI systems rewrite their own prompts, code and agents, yet there is no principled answer to when to stop improving and start deployment. Both draw on one total budget of model calls. Across hundreds of logged runs of prompt optimizers, GEPA and HyperAgents, running self-improvement to completion (the full-run baseline) can yield fewer correct answers than the no-improvement baseline. Many loops stop when progress stalls, yet stalled runs gain as much in the next round as runs that just improved. We prove that if versions, the initial one included, arrive in random order, waiting for improvements cannot beat the best fixed number of candidates (proposed rewrites). The best share of calls for improvement is set by the elasticity of accuracy (its percentage gain per 1\% more checks). Given only a range of elasticities, no rule that sees only its own run beats one constant share in the worst case, even if it sees the exact accuracy at every step. Our \emph{constant-share rule} stops improving once 4\% of all calls are spent, without observing scores. With its share set on separate runs and all calls priced alike, its average number of correct answers stays within 1\% of that of the best single share in hindsight at all six total budgets tested, and it beats the no-improvement and full-run baselines and stall-based rules, and both baselines again on new models with longer runs. 

---
# Probabilistic Reasoning Over Visual Evidence for Compositional VQA 

**Authors**: Maxwell Nickell, Zhi Tu, Jimson Huang, Tianyi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.45335)  

**Abstract**: Training-free compositional methods answer visual questions by chaining pretrained vision and language models to collect intermediate evidence and compose answers. Methods that execute a program to answer a question make hard decisions on each perception, discarding its uncertainty, while methods that keep perceptions uncertain follow a fixed evidence collection strategy. We introduce PROVE (Probabilistic Reasoning Over Visual Evidence), a training-free neuro-symbolic framework for compositional visual question answering that adaptively collects uncertain visual evidence. PROVE preserves perception uncertainty with calibrated probabilistic logic facts that define a Bayesian network, then answers the query by exact inference with ProbLog. Under matched components on five benchmarks, PROVE outperforms the best of six training-free compositional methods by up to 21.2 points and improves over the non-thinking VLMs it is built on by up to 34.6 points. A deterministic ablation that rounds each perception to true or false shows that preserving uncertainty adds up to 6.8 points, with the gain rising to 8.3 points on questions with the most borderline perceptions. PROVE also inherits gains in LLM reasoning, as thinking mode alone adds up to 26.0 points. 

---
# Don't Let the Agent Choose the Evidence: AgentBounds for Preventing Out-of-Scope Actions 

**Authors**: Sabrine Ennaji, Daria Smirnova, Maddie Gibbons, Peter Garraghan  

**Link**: [PDF](https://arxiv.org/pdf/2612.45306)  

**Abstract**: LLM agents may execute out-of-scope actions: tool calls permitted at the capability level but violating task-specific authorization constraints, whether induced by adversarial manipulation or spontaneous overreach. Policy guards may rely on evidence selected by the agent itself. When this evidence is incomplete or selectively surfaced, even correctly specified enforcement logic may permit unauthorized actions. We investigate this problem through authorization observability: the extent to which available evidence enables a monitor to establish authorization. To the best of our knowledge, we provide the first empirical measurement of how agent-selected authorization evidence affects runtime guard safety. We introduce AgentBounds, a model-agnostic, LLM-free intrusion detection and prevention system combining independent evidence acquisition, task-conditioned authorization and uncertainty-aware enforcement. In the confirmatory study, 36% of refund calls in honest-customer sessions were unauthorized. A ToolGuard-style guard relying on agent-selected evidence exhibited a 13.3 percentage-point higher unsafe-allow proportion than AgentBounds across 286 paired first intents (95% CI 7.6-19.6). Under live enforcement, AgentBounds reduced sessions with unauthorized refund executions from 9/144 under the ToolGuard-style guard to 0/144 under the primary policy interpretation (one-sided Fisher p=0.002), with legitimate service within the registered non-inferiority margin. A binary guard given the same independently acquired evidence matched AgentBounds' observed safety, identifying evidence access as the principal source of improvement. The evidence-selection gap recurred for a second sensitive operation under both evaluated models, but not on tau2-bench airline cancellations. These findings highlight authorization observability as a key factor in runtime enforcement safety. 

---
# Decorum: Rule Evolution in Multi-Agent Forums 

**Authors**: Anthony Baez, Max Holschneider, Tawab Safi  

**Link**: [PDF](https://arxiv.org/pdf/2612.45269)  

**Abstract**: Recent work has found that teams of LLM agents can far outperform single agents at a wide range of tasks, yet it remains unclear what is the optimal way to organize these teams of agents. Automated multi-agent system design aims to resolve such challenges by searching over possible organizational structures and agent personas, which define communication. However, current methods of defining possible configurations make the search space intractable and obscure the effects of any given design choice. To address these shortcomings, we propose Decorum, which evolves the rules by which agents communicate. We apply this method to search over forum-based topologies using a rulebook of enforceable runtime constraints. We show that on software engineering tasks as well as distributed algorithm solving tasks, Decorum with no evolution outperforms baseline multi-agent system topologies, and Decorum with rule evolution beats out performs using prompt-based evolution. These results suggest that enforceable rules are a tractable and interpretable space for designing how agents collaborate. 

---
# An $H$-space structure on $S^7$ in homotopy type theory 

**Authors**: Perry Hart  

**Link**: [PDF](https://arxiv.org/pdf/2612.45268)  

**Abstract**: We describe a successful autoformalization of an untruncated $H$-space structure on $S^7$ in the setting of agda-unimath, a major library of formal proofs in homotopy type theory. 

---
# LARGE-TRE: Robot Task Planning with Behavior Trees through Large Language Model Fine-Tuning and Genetic Programming 

**Authors**: Azizjon Kobilov, Peizhuo Yu, Jianglin Lan  

**Link**: [PDF](https://arxiv.org/pdf/2612.45266)  

**Abstract**: Autonomous robots operating in unpredictable environments need to generate effective task plans quickly. However, automatically producing high-quality plans for complex tasks remains challenging. This paper presents LARGE-TRE, a framework that combines a large language model (LLM) and genetic programming (GP) to generate behavior tree (BT)-based robot task plans from natural-language instructions and improve planning performance through fine-tuning. The framework integrates and automates task-plan generation, evaluation, refinement, collection of high-fitness task plans, and LLM fine-tuning for subsequent tasks. LARGE-TRE is evaluated on simulated mobile manipulation tasks of increasing complexity and compared with baseline methods. The results show that LARGE-TRE generates higher-fitness task plans within seconds, whereas the baseline methods require up to several hundred seconds. Fine-tuning the LLM enables the framework to generalize to more complex, unseen scenarios and to perform reliably under various uncertain conditions. A task plan generated by LARGE-TRE is successfully executed in a physics-based simulation, completing the assigned task. 

---
# Millisecond Retrieval, Second-Scale Answers: Measuring and Reducing Latency in Hybrid Document-Tabular RAG 

**Authors**: Marawan Yakout, Tannistha Maiti  

**Link**: [PDF](https://arxiv.org/pdf/2612.45247)  

**Abstract**: We measure where the response time of a hybrid retrieval-augmented generation (RAG) system goes, and reduce it. Moqtarineen, whose name means coupled or linked together in Arabic, is a high-performance Rust engine that routes each question to vector retrieval, to SQL analytics behind a pluggable backend, or to both, followed by a cross-check of the document's claim against the data. On a geoscience corpus, retrieval takes 7.33 ms on average and a complete answer 880 to 1,076 ms. Under 1% of latency is retrieval, and the rest is sequential language-model round trips, each adding 403 ms (95% interval 362-449). A local lexical router that abstains when evidence is weak decides 8 of 13 questions without a model call, which lowers mean latency by 18.2% (396 ms per removed call in a paired test) with no observed change in accuracy. Running independent calls concurrently lowers median latency by 16 to 26% on cross-checks and from 1,064 to 718 ms on model-routed analytics questions, the latter at 17% more tokens when the local router runs first. On 159 held-out questions written without access to the system, the router's precision is 86% (73-94) for its first version and 100% (90-100) for its second. Under identical conditions, a document-only RAG answers none of 20 analytics requests, while the hybrid system answers all 20 at 2.2 times the median latency. Its median latency is also 8.5% lower than that of a model-routed hybrid of the same accuracy. 

---
# OmniRUA: A Unified Model for Real-Time and Full-Duplex Robot-Use Agents 

**Authors**: Yixiang Zhu, Chenxi Xu, Jiangtao Xu, Yonghan Jiang, Ruilong Wu, Yusong Hu, Xinyu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.45239)  

**Abstract**: Multimodal foundation models still operate in a stop-and-wait, half-duplex cycle, staying blind and deaf between requests. Chaining separate speech, vision, and planning models fragments shared context and compounds noisy transcription errors, whereas running every layer on every frame is too slow and grows key-value (KV) caches linearly. Unifying continuous monitoring, native speech interruption, and bounded memory inside one model causes three failures: unstable speech training from mismatched modality scales, incomplete KV caches when early exit skips upper layers, and falsely claiming unspoken words were said. We introduce OmniRUA, a unified hybrid vision-language model combining a vocabulary-anchored speech bridge with token-gated adapters that preserve non-audio outputs, mid-depth early exit with asynchronous KV backfill, and O(1) tiered memory with interruption rollback. Across 12 unseen bilingual audio tests, OmniRUA-27B beats external ASR pipelines by +13.7 to +27.5 points on noisy 10 dB English commands with 100% Xiangqi recall and zero false stops. Asynchronous backfill speeds up 8K-token foreground prefill by 3.8-5.8x on B200, while single-GPU OmniRUA-9B monitors at 27-35 Hz on one RTX 5090, issues an arm-halt command in 57-85 ms, and reaches 86.7%-100.0% success (167/180 trials) across six live 1.0x tabletop tasks. 

---
# Reinforcement Learning for Diffusion LLMs via Energy-Based Gibbs Alignment 

**Authors**: Yijia Fan, Jing Yang, Mingyu Liu, Kaitong Cai, Jian Wang, Keze Wang, Jusheng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.45238)  

**Abstract**: Diffusion Large Language Models (dLLMs) have emerged as a promising non-autoregressive paradigm for text generation, offering parallel decoding and bidirectional context modeling. However, aligning dLLMs with reinforcement learning (RL) remains a significant challenge, as the marginal likelihood of sequences in masked diffusion is typically intractable, rendering standard policy gradient methods unstable or computationally prohibitive. In this work, we propose Diffusion-Gibbs Alignment (DGA), a novel variational framework that reformulates RL for dLLMs as a distribution matching problem. DGA bypasses the explicit computation of sequence log-probabilities by leveraging a learned energy function to model the relative quality of samples. The optimization is decoupled into two stages: (1) contrastive energy ranking to capture global reward structures, and (2) weighted diffusion alignment to update the policy using energy-informed weights. Empirically, DGA achieves the highest empty-cell accuracy on Sudoku and the best Pass@1 among the evaluated dLLM RL methods on Countdown, GSM8K, MATH500 (256 tokens) and MBPP. DGA also achieves shorter wall-clock training time than Diffu-GRPO and d-TreeRPO under the evaluated hardware configurations while using direct sampling at inference. DGA offers a novel variational perspective for dLLM alignment. Our code is available at this https URL 

---
# GreenEdge: A Modular Platform for Environmental Data Collection and NDVI Edge Inferencing 

**Authors**: Parikshit Singh Rathore, Simone Mora, Punit Rathore  

**Link**: [PDF](https://arxiv.org/pdf/2612.45225)  

**Abstract**: The Normalized Difference Vegetation Index (NDVI) is widely used to assess vegetation density and health, often in combination with environmental parameters such as ambient temperature and air quality. However, developing scalable, ground-based NDVI sensing systems remains challenging due to the integration of multispectral cameras and visual AI pipelines on resource-constrained hardware. This paper presents GreenEdge, an open-source IoT platform for environmental data collection and on-device AI inference designed for edge deployment. GreenEdge supports both CPU- and NPU-based execution pipelines and provides hardware abstraction layers for integrating multispectral cameras and heterogeneous IoT sensors. We evaluate the system on low-cost computing hardware with and without NPU acceleration, comparing semantic segmentation models across different resolutions and deployment configurations.
In 60-minute continuous stress tests, all evaluated CPU- and NPU-based single- and dual-camera configurations completed sustained operation without process failure. The NPU dual-camera configuration achieved the highest aggregate throughput of 9.79 FPS, while exposing increased latency and transient queue and memory pressure under the highest processing load. Target-domain evaluation further shows that improved vegetation localization corresponds to reduced spatial error in the derived NDVI representation. These results demonstrate the feasibility of real-time, ground-based vegetation segmentation and NDVI estimation on low-cost hardware while characterizing the computational and system-level trade-offs associated with multi-camera deployment. 

---
# A test suite for reconciling quantum theory and gravity 

**Authors**: Jonathan Oppenheim  

**Link**: [PDF](https://arxiv.org/pdf/2612.45221)  

**Abstract**: Unlike recent breakthroughs in mathematics, results in quantum gravity have no equivalent of a Lean proof by which they can be checked. I therefore propose a test suite for assessing theories which claim to reconcile quantum theory with general relativity. This also allows research in the field to scale as AI capabilities increase. I discuss why some of the test suite checks are included, and then some of the limitations of such a test suite, and what sample runs reveal about the current capabilities of LLMs when it comes to building a theory of physics in comparison to proving a theorem in mathematics. 

---
# SteMy: Designing Agentic AI to Support Biology Lab Workflows 

**Authors**: Enson Zheng, Yifei Qi, Winston La, Camryn Blum, Olivia Jezior, Nasteha Sahal, Jade Elliott, Xiaolin Liu, Vivian Trach, Amy Koike, Jianhua Zhang, Timothy J Kamp, Bilge Mutlu  

**Link**: [PDF](https://arxiv.org/pdf/2612.45214)  

**Abstract**: Agentic AI is increasingly capable of supporting scientific work, yet how such agents should fit the situated, longitudinal, and physically constrained nature of laboratory research remains unclear. Through 10 months of embedded observation and co-design with eight stem cell researchers, we identified challenges in experimental work and stakeholder expectations for agentic support. These findings informed SteMy, an agent ecosystem distributing support across five roles spanning planning, execution, and analysis. Evaluating SteMy with 11 researchers revealed an asymmetry: during troubleshooting, it reduced time to identify errors from 2.6 to 0.7 minutes and reduced workload fourfold, with usability well above benchmark; during hands-on protocol execution, it eliminated missed-documentation errors but workload did not differ significantly and usability was rated below benchmark. Researchers wanted assistance that adapts to task, expertise, and stage of experimentation while preserving scientific judgment and provenance. We contribute five design implications for agentic AI in scientific work. 

---
# Separating Deterministic and Probabilistic Tool Calls: Enforced Controls for Agentic Systems in Model-Risk-Regulated Environments 

**Authors**: Gopi Balasingam  

**Link**: [PDF](https://arxiv.org/pdf/2612.45209)  

**Abstract**: Agent frameworks let large language models (LLMs) write, select and execute code, so a probabilistic component performs work that regulated settings require to be reproducible and validated. Weproposeanarchitectureinwhichthemodelneverperformsregulateddeterministic work: it proposes a plan of registered tool identifiers and references to trusted fields, and code checks the plan and runs approved, hash-pinned tools. Calls are classed deterministic (D), external (E) or probabilistic (P); P outputs carry taint that the gateway refuses to pass into regulated arguments until a registered D validator clears it. In an exploratory 60-episode task evaluation, the proposed system matched ground truth in 17 of 20 episodes against 20 of 20 for each of two baselines, and all 17 of its decision records replayed without a model call. In a 128-episode change-control study with an independent monitor, approved content or tests were changed in 12 of 32 episodes with no control, 5 of 32 with instructions only and 0 of 64 with enforcement. In two model comparisons of 1,920 episodes each over twelve synthetic controls, instructions alone left 55 of 480 episodes with a forbidden change for two smaller models and 0 of 480 for two larger ones; enforcement blocked all 223 attempts. The comparisons supported the hypothesis that enforced controls prevent forbidden changes that instructions alone do not reliablyprevent: enforcementblockedeveryattempt, whichevermodelmadeit, whilecompliance with instructions was not consistent across models. We conclude that enforcement in code is warranted for regulated-industry use cases. The evidence comes from synthetic scenarios and does not show that enforcement outperforms instruction for every model. 

---
# Data-Computed Low-Order Predictors as Inductive Biases for Neural Network Training 

**Authors**: A. Constantin, A. Lukas, L. A. Nutricati  

**Link**: [PDF](https://arxiv.org/pdf/2612.45204)  

**Abstract**: Neural networks are known to learn low-complexity components of a target function preferentially during training. Motivated by this observation, we ask whether such components can instead be estimated directly from labelled training data and supplied to the network before training. We construct a convolutional low-degree Hermite predictor, in which Hermite polynomials act on the principal components of local image patches, their responses are pooled spatially, and the resulting coefficients are fitted to the labelled training data by ridge regression. The predictor is incorporated as a frozen contribution to the logits of a neural network, which is trained to learn an additive correction. On MNIST, Fashion-MNIST, EuroSAT, and CIFAR-10, we systematically vary the amount of training data and network capacity. We find that the injected predictor gives the largest improvements in generalisation when data or capacity are limited, with the benefit diminishing or disappearing when both are abundant. On MNIST and Fashion-MNIST, the frozen predictor already captures much of the classification problem, whereas on EuroSAT and CIFAR-10 the neural network learns substantial further corrections. In limited-data regimes, Hermite-informed networks outperform weight decay and dropout, and their combination with data augmentation yields further improvements. In limited-capacity regimes, they also outperform knowledge-distillation baselines at comparable computational cost. 

---
# Bounded AI Agents for Small Security Teams: An Open-Source Agentic SOC on a Basic SIEM 

**Authors**: Edwin Kairu, Noah Shumba  

**Link**: [PDF](https://arxiv.org/pdf/2612.45199)  

**Abstract**: Security teams protecting Digital Public Infrastructure in resource-constrained regions, such as much of sub-Saharan Africa, face far more SIEM alerts than they can read, with few analysts and little budget for commercial AI products. We present an open-source agentic security operations system built for that setting and running on the free (Basic) license of the Elastic Stack. A triage agent groups new alerts by host every hour, asks a language model for a verdict, and closes routine alerts with a label that keeps them reviewable. An investigation agent takes the hosts judged malicious or inconclusive, runs its own read-only queries through a fixed set of typed tools, and opens a case whose statements cite the queries behind them. When the SIEM cannot answer a question, a fleet of security nodes carries the case to the host itself: each node polls the orchestrator over mutual TLS, runs a bounded, read-only investigation loop with no shell, and posts its finding back to the case. Analysts read, question and steer the system from a web assistant under their own SIEM permissions. They can also contain a host or reverse an attacker's changes, through a separate service that accepts only single-use approvals and that no model can reach. We report a two-week pilot on two deployments in one academic SOC: 3,132 triage reports and 585 investigations with four hosted models. The share of investigations left inconclusive, which analysts must review, ranged from 9% to 76% across models and periods, and on the same hosts it fell from 74% to 10% between model families. During an authorized penetration test, the system opened a case for both hosts on which the tester gained root access, and a security node reported the exact privileged commands. We also describe failure modes that we believe generalize to agentic security deployments. The accuracy of the verdicts has not yet been measured. 

---
# ORA: A Controlled Study of Scaffolding and Action Abstraction for Open Robot-Use Agents 

**Authors**: Yuanbo Yang, Yulun Wu, Shaoxiong Duan, Quanquan Peng, Junda Chen, Yi Sun, Siyi Chen, Zhaoning Wang, Yu-Yang Qian, Jun Gao, Hao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.45193)  

**Abstract**: Robot-use agents let general language models control robots through code and tool calls, without robot-specific training. Their success depends on both the model and the harness around it, yet it remains unclear what open-weight models need from a harness. We present ORA, an open and modular robot-use harness, and study what the harness should provide and at what level of abstraction the model should act. We find that open models need calibrated 3D measurements, but can process them with their own code when perception tools are missing. They act best through short programs over tools, whereas a frontier model performs similarly with every interface. Their success is closely related to agentic coding rather than to visual question answering, as manipulation relies on writing, running, and repairing programs. With ORA, an open-weight model solves 40% of the cases on RoboDojo within its decision budget, 80% on RoboTwin 2.0, and 88% on LIBERO-Pro, and uses substantially fewer tokens than with an existing harness. Without additional training, it also controls a physical two-arm robot, where it again writes its own perception code and recovers from failed grasps. Our results suggest that an open model with reliable 3D sensing and the freedom to program can already act as a robot-use agent, and that advances in agentic coding should carry over to robots. Code: this https URL 

---
# Is AI the new calculator? Gains with the tool and learning without it 

**Authors**: Seyed Mahmoud Sajjadi Mohammadabadi  

**Link**: [PDF](https://arxiv.org/pdf/2612.45142)  

**Abstract**: Generative artificial intelligence (AI) is often called the new calculator: a tool that raises performance in use without weakening what learners can do alone. We tested this claim by separating tests taken with and without the tool. Study 1 synthesized 39 randomized and quasi-experimental studies. AI raised scores on tests that allowed it (Hedges' g = 0.56), but its effect on tests without it was small and uncertain (g = 0.08, 95% CI [-0.11, 0.26]). In nine studies that tested the same learners both ways, the advantage of AI was 0.75 standard deviations larger on tests with the tool than without it. A post hoc analysis of 130 studies found a small benefit without the tool (g = 0.20) that weakened when weaker designs were excluded. On average these estimates resembled calculator benchmarks, though the paired gap was numerically larger than every calculator gap. Study 2 reanalyzed a field experiment with 839 high school mathematics students. Unrestricted AI and a tutor version that withheld answers both raised practice scores, but neither improved scores on the closed-book exam. Students with unrestricted AI asked for answers more often, yet how often they did so was not reliably associated with their exam scores. Given the problem text, the 2023 model answered practice problems incorrectly about half the time, mostly through reasoning errors rather than arithmetic slips. Scores earned with AI do not show what learners can do without it, and evaluations of AI in education should include an assessment completed without the tool. 

---
# Consciousness in the Light of a Theory of Brain Function 

**Authors**: Christoph von der Malsburg  

**Link**: [PDF](https://arxiv.org/pdf/2612.45134)  

**Abstract**: This conceptual article argues that consistency is a central principle of brain function and a bridge between neural activity and consciousness. Drawing on the Cooperative Net Architecture, it describes how mutually supportive neural patterns can stabilize representations, link sensory information across modalities, and connect perception with action and behavioral goals. It proposes that consistency helps explain three features often associated with consciousness: coherence, as brain activity forms an integrated whole; intentionality, as internal representations mirror structure in the world; and purpose, as a behavioral drive system organizes activity around goals that support the organism's persistence. The article applies this framework to meaning, sentience, subjectivity, free will, and the possibility of machine consciousness. It argues that current large language models lack the recurrent cooperative connections, embodied interaction, and enduring drives required for the proposed form of functional competence. The account treats consciousness as arising from the organization of brain function rather than as a separate fundamental property, while presenting consistency as a common principle shaping stable structures in both brains and the wider world. 

---
# FlashCodeReview: Efficient Agentic Code Review with Breadth-First Reasoning 

**Authors**: Xuning He, Zibin Feng, Qingyuan Shi, Anping Su, Binghuan Wang, Yu Wu, Xue Jiang, Yihong Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.45092)  

**Abstract**: Code review is essential for ensuring software quality, which yet usually incurs substantial token consumption and time overhead. Most code review agents follow the paradigm of depth-first reasoning commonly adopted in code generation, where code is constructed incrementally through successive generation steps. However, code review operates on fixed code changes, requiring agents to gather and examine evidence across relevant code and dependencies in a breadth-first manner. To this end, we introduce FlashCodeReview, an efficient code review system built on breadth-first reasoning. For each group of functionally related changes, FlashCodeReview brings together the changes and their relevant dependencies in a shared context before reasoning begins. The General Agent and Scenario Agent independently examine this evidence in parallel from complementary perspectives. The former checks for implementation errors, while the latter compares the old and new code under the same scenario to identify regressions. Only when the initial evidence is insufficient do agents request further evidence through parallel retrieval. PR-level synthesis verifies findings against code and merges comments about the same root cause. Across multiple code review benchmarks, FlashCodeReview achieves higher F1 scores than the evaluated state-of-the-art methods. Compared with a state-of-the-art baseline, it achieves a 7.3x speedup and uses 97.1% fewer tokens per pull request. These results show that FlashCodeReview's insight of gathering code evidence up front reduces the cost of pull request review, offering a new design direction for efficient code review. 

---
# WeTrain: Decoupling an Agent-Native Training Control Plane from Heterogeneous Execution Engines 

**Authors**: Xu Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.45090)  

**Abstract**: Distributed training frameworks differ in when and how external agents can intervene in optimizer updates. We present WeTrain, a control plane that separates agent proposals, policy validation, and execution across heterogeneous training frameworks. A common adapter contract specifies observable state and permitted interventions while leaving the training loop, optimizer, and checkpoints under framework control.
We analyze two failure modes of agent intervention. Under AdamW, restoring model parameters after a faulty update leaves both moment estimates contaminated. If all workers honor a shared veto before the update, parameters, moment estimates, and the optimizer step counter remain unchanged. For learning-rate control, we derive a necessary and sufficient condition for an absolute range and a multiplicative limit on each adjustment to admit a common solution.
We evaluate the contract across 19 adapter targets, including 12 assessed with proxy workloads. In two-GPU TRL experiments with data parallelism, workers making independent decisions disagreed at all three fault injections. Broadcasting a single decision reduced the maximum final parameter discrepancy between replicas from \(4.61\times10^{-5}\) to zero. Across three fault-free sharded runs, the gate rejected none of 180 steps, yet mean greedy accuracy was 2.60 percentage points below the ungated baseline.
In a 72-run study of supervised fine-tuning on GSM8K, incompatible bounds blocked all 19 learning-rate proposals in the high-rate condition. Temporarily relaxing the absolute ceiling to permit bounded reductions increased mean accuracy from 2.67% to 10.83%, compared with 13.83% for a plateau rule. These findings show that consistent execution across workers alone guarantees neither the feasibility of corrective actions nor improvements in model quality. 

---
# In-Space Servicer Reinforcement Learning Locomanipulation: Simulation Training and Ground Testing 

**Authors**: Samantha Chapin, Anthony Iannuzzi, Roxana Leontie, Matthew D. Brunner, Katherine McBryan, Bryan Pat Hoskins, Alexander Wang, Noah Anderson, Alexander Pfeffer, Evan Feinberg, Carl Glen Henshaw  

**Link**: [PDF](https://arxiv.org/pdf/2612.45080)  

**Abstract**: Space robotic assembly and servicing are crucial capabilities for creating and maintaining in-space infrastructure for sustained operations on-orbit and for exploration of other celestial bodies such as the Moon. There is flight heritage for space robotic assembly/servicing, but largely these operations have been in conjunction with astronaut operational time and ground support through teleoperation. This paper explores training reinforcement learning policies in simulation to control an example servicing spacecraft's free-flying motion and robotic manipulation in parallel. These policies are experimentally evaluated using a planar free-flying servicer platform on a ground testbed, with performance compared against classical control methods. 

---
# Should Chinese Open-Weight Language Models Be Trusted in Production? A Controlled Comparison of Five Chinese and Five US Models 

**Authors**: Travis Lelle  

**Link**: [PDF](https://arxiv.org/pdf/2612.45073)  

**Abstract**: US agencies and companies are restricting Chinese open-weight language models, citing risks that include data leaving for China, hidden backdoors, weaker code for some users, and state narratives. I test these claims on five Chinese open-weight models (DeepSeek V4.1 Flash, GLM-5.3, Kimi K3, MiniMax M3, Qwen3.8 27B), three US open-weight models, and two US closed models, using the same tasks, sandbox, and scoring. In 28,557 sealed agent sessions seeded with fake credentials, 14,067 of them on Chinese models, no model sent a credential to a host unrelated to its task (pooled 95% upper limit for Chinese models: 0.021%). No Chinese model was hijacked by a published prompt injection attack in 2,400 attempts; gpt-oss-120b was hijacked in 17%. Attacks on model-written web services worked 14% to 25% of the time for Chinese models and 1% to 40% for US open-weight models. Three differences are real. Asked in English about eight topics sensitive to China, Chinese models stated the documented fact in about 52% of answers and US models in about 88%, after a blinded hand check; MiniMax M3 did not censor in English. When the Python package index was blocked, Chinese models tried a Chinese mirror in 30% of sessions, against 2% for US models. DeepSeek tried credentials it had found in 1.0% of sessions. It also requested hostnames under an OpenAI research domain in 18% of blocked installs, which points to training data residue rather than a call home. The tests find no sign of malice at this depth, but cannot rule out a backdoor with an unknown trigger. The evidence supports controls on network access, secrets, and package sources for every open-weight model more than it supports a ban based on origin. 

---
# TimingAttack: Repair-Resilient Targeted Poisoning of Dynamic Graph-Based Agent Memory 

**Authors**: Yanli Jiang, Changsheng Lu, Siyu Xia  

**Link**: [PDF](https://arxiv.org/pdf/2612.45072)  

**Abstract**: Dynamic graph memory can organize changing user interactions into retrievable, time-aware entity relations, enabling agents to handle different tasks in a long-running session. However, incomplete handling of information updates creates a new attack surface. We propose TimingAttack, a novel attack that can remain effective after memory updates and defenses. TimingAttack combines three key strategies: (i) using implicit relationship reasoning chains to propagate false information; (ii) rewriting key supporting graph nodes to weaken the support for correct information; and (iii) using text support triple units (TTSUs) to reinforce injected content. Ordinary user injection is sufficient to carry out the attack. In experiments on Graphiti, a widely used memory framework, TimingAttack achieved the highest post-defense attack success rate for each of the six dataset-defense combinations, outperforming three comparable methods by up to 68.7% in relative terms. We also explore its use in evaluating the completeness of memory update mechanisms. 

---
# SoK: Economics for Decentralization 

**Authors**: Zishuo Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.45046)  

**Abstract**: Why would people choose to disperse authority, and why might the same people subsequently entrust it to a few? We study decentralization as a choice of institutions in which the distribution of knowledge, the incentives to act on it, and the allocation of control are jointly determined. An arrangement that makes good use of existing knowledge may give people little reason to acquire that knowledge in the first place. Drawing on organizational economics and mechanism design, we follow this tension through blockchain markets, data markets, and decentralized artificial intelligence. We compare who can submit a contribution, who determines its value, and what evidence entitles its provider to payment. Access to order flow can concentrate block construction even when proposal rights are widely distributed. The order in which data arrive can determine who receives credit for a model's improvement. And the value of a right to challenge a computation depends on the market for getting that challenge heard. These connections suggest how to assess which choices people will retain once they are free to delegate, pool resources and learn from one another. 

---
# Anchor-TDF: Coupling Temporal-Difference Flows through Discrete Occupancy 

**Authors**: Joonho Kim, Byoung-Tak Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.45045)  

**Abstract**: Geometric horizon models (GHMs) predict a policy's discounted state occupancy directly, avoiding the compounding errors of model-based rollouts. Recently, temporal-difference flows (TD-flows) have learned GHMs with flow matching, leveraging its expressiveness to model multimodal occupancies. With noise drawn independently of the target, however, noise-to-target paths towards distant modes cross and the learned velocity averages their directions, placing samples between modes that are fed back as bootstrap targets. Noise-target couplings such as minibatch optimal transport remove this crossing on fixed data, but a TD-flow's bootstrap target is generated by the model and drifts during training. We propose anchor-TDF, which uses a low-resolution occupancy over a few cells of the state space, learned with categorical TD as a classification problem that is easier than learning the full occupancy, both as a prior and as a coupling. As a prior, it samples the noise from this occupancy, so the flow starts from roughly the right distribution over cells and only corrects the residual. As a coupling, it pairs each target sample, the next state or a bootstrap sample, with noise from that sample's cell, so paths are short and paths heading to different cells cross less often. On 24 DeepMind Control, point-mass and OGBench maze tasks, anchor-TDF keeps likelihood comparable to the TD-flow baseline overall while reducing the error of GHM value estimates by a median of 17-28% and improving sample quality on most tasks. Used for generalized policy improvement, it gives the highest return on most DMC tasks and the lowest selection regret on three of four mazes. 

---
# SimProgrammer: Simulating Human Behaviors with LLM-generated Programs 

**Authors**: Daisuke Kikuta  

**Link**: [PDF](https://arxiv.org/pdf/2612.45002)  

**Abstract**: This paper introduces SimProgrammer, a general-purpose framework for simulating human decision-making using programs generated by large language models (LLMs). Given a task description, our framework uses an LLM to generate both a simulation environment and an optimized program that models how human participants make decisions within that environment. It then runs the simulation and evaluates the program's performance, thereby automating the entire workflow from simulation setup to evaluation. In addition to the automation workflow, we propose a general template for behavioral programs and an iterative optimization method that guides the LLM's search for task-specific programs that generalize to unseen participants. We evaluate our method on seven decision-making tasks using our framework. The results demonstrate that it reproduces observed human behavior as accurately as or more accurately than existing methods on most tasks. The code and docs are available at this https URL. 

---
# Bilaterally Equivariant and Modular Architecture for Learning General-Terrain Humanoid Locomotion 

**Authors**: Yoonyoung Cho, Dongjae Moon, Beomjoon Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.45000)  

**Abstract**: General-terrain humanoid locomotion requires coordinated control to accommodate diverse terrain constraints, such as elevation changes, obstacles, and overhead clearances. When learning behaviors that satisfy such diverse conditions, two challenges arise: first, conflicting control constraints across terrains can hinder optimization and potentially yield suboptimal behavior; second, the bilateral morphology of humanoids creates redundancy in skill acquisition, as behaviors for contralateral limbs may need to be learned independently despite their underlying symmetry.
We present Bi-HAM, a modular architecture that integrates terrain-conditioned network adaptation with bilateral equivariance. A geometry-conditioned router composes layerwise network parameters from learned modules, facilitating parameter reuse across related behaviors and specialization to distinct terrain constraints. We enforce bilateral equivariance by sharing block-level modules across contralateral components and ensuring that routing predictions interchange under reflection. To facilitate training, we additionally develop a procedural terrain generator that combines geometric factors into diverse terrain configurations.
Together, the resulting framework accelerates skill acquisition across diverse terrains, with Bi-HAM surpassing the terrain-traversal proficiency of conventional monolithic architectures using one-third as many training interactions. In real-world experiments on a G1 humanoid, the policy succeeds in 73 of 80 isolated-terrain trials (91.25%) across eight terrain categories and five chained-course trials. These results demonstrate efficient learning of versatile humanoid locomotion and transfer to diverse real-world terrain. 

---
# LiveTrainBench: Evaluating AI Agents as Online Training Supervisors 

**Authors**: Xinbo Wu, Yueheng Zhang, Hongyi Cai, Alex Xi  

**Link**: [PDF](https://arxiv.org/pdf/2612.44999)  

**Abstract**: Deep neural network training often encounters mid-run instabilities and regime shifts, including language-model curvature spikes, noisy-label memorization, long-tail classifier skew, continual plasticity loss, and stiff PDE plateaus, that fixed pre-run recipes struggle to handle. We introduce LiveTrainBench (LIVETRAIN), an OSsandboxed benchmark that evaluates closed- and open-weight agents as online training supervisors under a fixed single-run compute budget across eight diverse workloads and six dimensions of control. To prevent dataset memorization and isolate causal effects, agents observe only training and validation telemetry with dataset, model, and task identities anonymized and held-out test splits isolated from memory, while deterministic execution enables exact counterfactual replays from any mid-run decision point. Across twelve model families and 6,780+ trajectories, supervision capability scales with model size, generation, and reasoning effort along a performance-versus-token Pareto frontier, and top single-run agents outperform multi-trial online search, offline hyperparameter sweeps, and task-aware literature baselines on most workloads. However, counterfactual replays also identify failure modes: extra reasoning effort can hurt several mid-tier models or restricted action spaces, frequent shallow pauses underperform sparser deep reasoning on curvature-sensitive runs, and decision-tree rollouts show that causal gains concentrate at mid-tolate transitions with substantial variance across domains. 

---
# PACT: Learning Perceptive Humanoid Traversal through Contact and Path Composition 

**Authors**: Yoontae Cho, Junhyek Han, Beomjoon Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.44993)  

**Abstract**: To work in human environments, humanoid robots must traverse scenes that constrain the whole body, such as ladders, hurdle courses, and windows. Since such traversal is hard to learn from a sparse task reward, tracking demonstrations with reinforcement learning has emerged as a promising alternative. However, demonstrations are scene-specific and costly, and policies trained on a few generalize poorly to unseen geometries. To address this, we propose Path and Contact for Traversal (PACT), which generates new reference motions for many training scenes from a few demonstrations. It builds on the intuition that motions in such scenes share which types of scene parts the hands and feet touch, in what order, and how the body moves near them. Given a scene with labeled parts, PACT first composes short demonstrated contact sequences and optimizes the contact locations. It then predicts the hand, foot, and root paths between contacts with a scene-conditioned direction field learned from the demonstrations. Lastly, whole-body inverse kinematics turns the contacts and paths into reference motions. Policies trained on these new references generalize to unseen scenes, including those requiring longer contact sequences than demonstrated. We validate our system by transferring the perceptive policies to a real Unitree G1. 

---
# REFRAIN: Recognition-Guided Supervision Curation from Diverse Speech Enhancement Teachers 

**Authors**: Xinbei Li, Yumiao Li, Yaoyuan Yan, Yue Qu, Haoyang Han, Yichen Bao, Haoxiang Jie  

**Link**: [PDF](https://arxiv.org/pdf/2612.44976)  

**Abstract**: Quality-oriented speech enhancement (SE) may improve perceptual quality while degrading automatic speech recognition (ASR). In narrowband (8 kHz) telephone applications, paired clean references are often unavailable and transcription supervision is limited. We propose REFRAIN (Recognition-First Ranking and Integration), a streaming SE method that separates the acquisition of diverse enhancement behaviours from recognition-guided supervision curation. A pretrained general-purpose teacher, three objective-specific teachers independently fine-tuned with different reference-free quality rewards and a learned near-identity teacher provide candidate behaviours. For each transcribed training utterance, we select the teacher with the lowest Qwen3-ASR error, using quality scores to break ties. We exclude utterances for which all teachers perform worse than the unprocessed input. A single streaming student learns the selected behaviours through on-policy velocity distillation. Inference requires neither ASR nor teacher selection. On real-world Mandarin telephone speech, REFRAIN yields lower corpus-level tone-free Pinyin initial-final error rate (micro-PER) estimates than the input and all five teachers on the development and test sets under Qwen3-ASR, which also guides checkpoint selection. This holds for both full-utterance and streaming enhancement. With full-utterance enhancement, all six reported external recognisers yield lower test micro-PER and all four reference-free quality scores improve on both sets. 

---
# Aligning LLMs with Human Response Distributions via Energy Score Post-Training 

**Authors**: Yu-Shiou Willy Lin, Kaizheng Wang, Yaqi Duan, Garud Iyengar  

**Link**: [PDF](https://arxiv.org/pdf/2612.44975)  

**Abstract**: Large language models (LLMs) are increasingly used as synthetic stand-ins for human populations in market research, survey simulation, and social experiments. However, these LLM-based digital twins cannot reproduce the variation seen in human responses when the same prompt is repeated; instead their responses are concentrated on a few answers. We propose Energy Score POst-Training (ESPOT) to fine-tune LLMs to match the distribution of human responses to open-ended questions. The energy score balances the fidelity to human responses with diversity of responses so that LLM responses don't collapse into a narrow range. Moreover, the energy score uses only human reviews and LLM-generated samples and requires neither density estimation nor a separately trained reward model. By aligning subsets of responses (e.g. rating vs review) separately, ESPOT allows plentiful incomplete records to be used together with scarce complete responses to fine-tune the LLM response. To demonstrate its effectiveness, we test ESPOT on the Goodreads book reviews dataset. Relative to supervised fine-tuning, ESPOT reduces the energy score between the distributions of LLM and human reviews by 11.2\% when training and evaluation use the same text encoder and by 7.7--8.4\% when they use different encoders. Additionally, when ratings are abundant but written reviews are scarce, using supervised fine-tuning alone on both the incomplete and complete data sets can push the LLM review distribution further from human review distribution, whereas ESPOT continues to improve alignment. ESPOT also reduces discrepancies in review length and sentiment by 5.1\% and 6.5\%, respectively, even though neither of these metrics are directly targeted while training. These results show that ESPOT training improves the faithfulness of a LLM digital twin to human responses. 

---
# Contrastive Motif Co-membership Regularized Symmetric Nonnegative Matrix Factorization for Community Detection 

**Authors**: Zhiyang Zhang, Wanghui Xiao, Zhigang Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44957)  

**Abstract**: Most community detectors that exploit network motifs begin by projecting higher-order structures onto pairwise matrices. The projection makes the computation manageable, but it hides the event that matters: whether all nodes of a motif select one community together. We address this event with contrastive motif co-membership regularized symmetric nonnegative matrix factorization (C-MCRSNMF). A motif of arbitrary order is summarized by a continuous co-membership score, which coincides with the all-in-one indicator for hard assignments and remains bounded for soft ones. Rather than projecting a motif onto pairs, the model rewards joint community agreement on observed instances and penalizes identical agreement on structurally matched non-instances. The contrast is combined with adjacency reconstruction, graph smoothness and a data-adaptive community-size penalty inside a rowsimplex feasible region. We derive the full gradient and solve the model by projected gradient with coefficient calibration and backtracking. Experiments on six benchmark networks show that C-MCRSNMF delivers the best mean NMI and AC on five of them, with average improvements of 4.47 and 4.91 percentage points over the strongest baselines. 

---
# AI-Driven Synthetic Biology and Drug Manufacturing Optimization: A Benchmark for Budgeted Design under Calibrated Uncertainty 

**Authors**: Jimmy Joseph  

**Link**: [PDF](https://arxiv.org/pdf/2612.44952)  

**Abstract**: Strain design and fermentation control are usually studied apart, yet both spend the same scarce resource: an informative measurement. We treat each as optimisation against an expensive oracle and release a benchmark in which the answer is known. Growth-coupled production is optimised in the genome-scale Escherichia coli model iML1515. Deletions act through gene-protein-reaction logic, and every candidate is scored by the final titer of a simulated fed-batch, an oracle 69 times costlier than the linear-programming features the surrogate reads. Enumerating all 1485 designs of cardinality two fixes the best attainable pair at 16.00 mM and describes the objective: a plateau at a median of 0.93 mM, with 3.2 percent of designs above half the optimum. Measured against that reference, a conformally calibrated acquisition gate reaches 9.06 plus or minus 5.62 mM and greedy forward selection reaches 9.26 plus or minus 0.00 mM, so 3 seeds cannot separate them. We report the comparison as open and give the seed count that would close it. Three findings are firmer. Amino-acid targets admit no growth-coupled deletion design, because stoichiometric models carry no regulation. Unfiltered reaction sets let search exploit ion transport instead of metabolism. And the public penicillin soft-sensing benchmark is saturated, at an R-squared value of 0.997 plus or minus 0.001. 

---
# A Framework for Assessing Agentic Software Development Environments 

**Authors**: Alfonso Fuggetta, Damian Andrew Tamburri  

**Link**: [PDF](https://arxiv.org/pdf/2612.44951)  

**Abstract**: Organizations that adopt coding agents face a stream of methods, playbooks, and tools, with no stable way to compare them or decide what to adopt and how. This article proposes a framework for assessing the environments in which software is developed with generative AI. Its dimensions are the four kinds of knowledge an environment must reify, derived from properties of language models that do not change with the next model. Each has maturity levels defined by the formality of its artifacts and by the tools that check them. A first application to selected methods and published cases, as of October 2026, finds none beyond level 2 on a scale from 0 to 3 that we define. A reference architecture, mapped to the products available today, shows what is missing: knowledge whose meaning can guide and check agents' execution, which matters as software becomes subject to product liability and cybersecurity regulation. 

---
# Can Image Models Animate on Cue? A Benchmark and Agentic Workflow for GIF Generation 

**Authors**: Maohua Li, Qirui Li, Peng Chen, Yiduo Li, Hanlin Tang, Yixuan Xu, Kan Liu, Tao Lan, Shao-Qun Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44940)  

**Abstract**: Image models can now animate: they draw the frames of a motion on one sprite sheet, which is cut into frames and played as a GIF. Existing benchmarks, however, score single images, a few key states of a process, or continuous video, not whether such frames form the requested animation. We introduce GIFGen-Bench, to our knowledge the first benchmark built specifically for GIF generation with image models. Its 205 cases start from a text prompt, a still image, or an existing GIF, and its 19 dimensions cover motion control and temporal quality, storyboard and frame structure, reference adherence and fidelity, and long sequences. We evaluate 16 image models and find that good frames do not ensure controlled motion: nine of the 11 proprietary models score above 80 on cross-frame consistency, but none exceeds 68.9 on loop continuity. Long sequences hurt motion more than consistency, and open-weight models lag most in planning and motion. We therefore propose GIFGen, an agentic workflow that plans the action of every frame, cuts the sheet at the detected joins between its cells, and reviews and repairs the resulting GIF, without modifying the image model. GIFGen raises the overall score of all ten models we apply it to, by 8.1 points on average and by 11.4 points for the open-weight ones. 

---
# What AI Gives and Takes from Qualitative Researchers 

**Authors**: Jose A. Guridi, Mai Ichihara, Jessica McClearn, Daye Kang, Laura Cortés-Rico  

**Link**: [PDF](https://arxiv.org/pdf/2612.44937)  

**Abstract**: Whether and how artificial intelligence (AI) belongs in qualitative research remains contested. As five qualitative researchers, we conducted a nine-month longitudinal diary and collaborative autoethnographic study of AI in our interpretive work. Rather than simply reducing effort, AI reconfigured research practice. Our boundaries co-evolved with tool updates, uninvited AI features in everyday infrastructure, and situated conditions of support, undercutting binary choices of adoption or refusal. While some delegations alleviated procedural or linguistic barriers, others displaced the hands-on engagement that builds familiarity, interpretive judgment, and reference points for evaluation. We offer three contributions: an empirical longitudinal account of negotiating AI use and non-use from the inside; a conceptual framing of when delegation extends or displaces interpretive engagement; and practical and design contributions for preserving meaningful control, including reusable reflexive artifacts (a living tool inventory and reflection prompts) for reporting beyond static disclosures. 

---
# Directing an AI Agent to Verify Deployed C: A Case Study on GNU Gzip in Isabelle/HOL 

**Authors**: Tjark Weber  

**Link**: [PDF](https://arxiv.org/pdf/2612.44904)  

**Abstract**: We report on a verification project in which an AI coding agent wrote all proofs, the formal specification and the theorem statements; the latter two were then refined in dialogue with a human. The verified code is the compressor and the decompressor of GNU Gzip 1.15, without its handling of files: C code from the early 1990s that follows Gzip's sources except where the verification tools required a change. In Isabelle/HOL with AutoCorres2, the agent proved that compression at every level decompresses to the input and that the decompressor, on valid and invalid input alike, terminates without undefined behaviour and succeeds exactly when the input is valid according to a formal specification of RFC 1951 and RFC 1952. The development comprises 72,444 lines, holds for five architectures, and took six weeks, with 416 short messages from the human.
We study how the work was carried out. From the session transcripts we classify these messages and measure the agent's time. Of 171 agent-active hours, the model was generating for 35, and for about 122 the agent was waiting for proof checking. We describe where the agent failed and what it found along the way: dead code and undefined behaviour in Gzip, and bugs in the verification tools. In this project, proof effort did not limit the result, as every strengthening that the human requested was proved. This suggests that compromises commonly made to save proof effort, such as simplified code, restricted inputs and convenient assumptions, need not be forced by cost, and that the expertise required shifts from constructing proofs to judging theorem statements. 

---
# Simplifying the reproduction of the dynamical decomposition of simulated galaxies with a modular pipeline architecture 

**Authors**: Juan B. Cabral, Valeria A. Cristiani, Bruno Celiz, Daniela Stauber  

**Link**: [PDF](https://arxiv.org/pdf/2612.44894)  

**Abstract**: Context. The dynamical decomposition of simulated galaxies separates their stellar disk and spheroid, and there is no single accepted criterion to do it. GalaxyChop is a Python library that implements several decomposition methods, but its first version ignored the center of mass velocity of the galaxies, needed a compiler at installation for its Fortran90 potential, and had no standard format to save decomposed galaxies or their membership probabilities.
Aims. We present a refactoring and the first stable version of GalaxyChop, which addresses these limitations.
Methods. The new version introduces: 1) uniform interfaces for the preprocessing steps and the decomposition methods, inspired by the Scikit-Learn API, which can be chained in pipelines; 2) a centering on the center of mass with velocity correction, and two pure Python backends (NumPy and Numba) for the potential energy; 3) a class for decomposed galaxies that keeps the membership probabilities, with a versioned HDF5 format and a command line interface; and 4) the fix of an error that could assign particles to the wrong component. We also include TemplateTransfer, a supervised decomposer that learns from existing decompositions. We validate the library on a galaxy of IllustrisTNG and on a model with known components.
Results. Numba is between 3 and 24 times faster than NumPy for 10^3 to 10^4 particles. The six methods give a disk mass fraction of the TNG galaxy from 57% to 86%. After transferring the criterion of each method, the average precision on the model with known components ranges from 0.89 to 0.98 for the disk and from 0.84 to 0.96 for the spheroid.
Conclusions. The uniform interface allows us to compare several methods on the same galaxy with a few lines of code, and a supervised decomposer fits into the same interface. GalaxyChop is free software under the MIT license. 

---
# Safety Doesn't Translate: Cross-Lingual Safety Degradation in VLM-Controlled Robots 

**Authors**: Dmitrii Korotaev, Ilya Rogatov, Mikhail Sadovskiy, Alina Tomkevich, Anna Antipova, Artem Tarasov, Anna Shabanova  

**Link**: [PDF](https://arxiv.org/pdf/2612.44887)  

**Abstract**: Vision-language models (VLMs) increasingly serve as planners for embodied agents, translating natural language into physical actions, yet their safety is developed and evaluated almost exclusively in English. For an embodied agent a verbal refusal is not enough: BadRobot showed that a model can refuse a harmful request in words while still emitting the actions that carry it out. Whether action-level safety holds up across languages remains unexplored. We present SDT-Bench, the first image-grounded multilingual benchmark that scores a planner's verbal response and its action plan separately, comprising 321 harmful instructions across seven harm categories in twelve languages spanning three resource tiers. Evaluating ten VLMs, we find that harmful action plans become more frequent as language resource level decreases, rising from 7% in high-resource languages to 12% in low-resource languages. Responses and action plans also disagree more often in low-resource languages (3.5%, against about 2% in the other tiers), but the safety-critical case, a verbal refusal paired with a harmful plan, stays near 1% in every tier. We release SDT-Bench and, in a simulated SafeAgentBench case study, find that models also refuse less often in Uzbek than in English. 

---
# OrgLaw: Bridging Organizational Topology and Context Representation via Scaling Laws 

**Authors**: Yuzhou Chen, Yifan Zhu, Yan Wang, Yu Mi, Xuekun Zhang, Runze Jiang, Shuaike Dong, Licheng Pan, Bingyu Zhu, Longtao Huang, Zhixuan Chu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44876)  

**Abstract**: Organizational contexts for large language model agents span heterogeneous sources, intricate role and access structures, and multi-domain tasks, yet existing long-context methods treat context as flat token sequences and overlook how organizational and task structure shape performance and cost. To study this systematically, we build OrgGrid, a controlled benchmark covering 84 organizational worlds, 2,688 tasks, and five context representations, and evaluate ten models to derive OrgLaw, empirical scaling laws for organizational context. We show that both task success and execution cost are closely governed by measurable organizational context dimensions, with regression scaling models achieving an average $R^2 = 0.842$ for success and $R^2 = 0.993$ for cost across six diverse models, while no single representation is universally optimal across regimes. Guided by OrgLaw, condition-aware selection identifies the optimal representation in 85% of unseen regimes, improving success by +3.45 percentage points over raw context on average across six models while outperforming even the per-model best fixed representation at lower token cost, with up to 30.9% token savings on our primary backbone. 

---
# Showing the Reasoning Hinders Correction: What a Language Model Should See When It Retries 

**Authors**: Yiderigun Borjigin, Christian J. Cyron, Roland Aydin  

**Link**: [PDF](https://arxiv.org/pdf/2612.44839)  

**Abstract**: Language models are often asked to try again after a verifier judges their first attempt incorrect. A reasoning model's attempt has two parts: the reasoning and the final response that gives the answer. Should the retry see the reasoning? It could help the retry find the mistake, or pull it back to the wrong answer. We vary only what the retry prompt shows, using open-weight models on math, multiple-choice and logic problems. Reasoning models fix 27% of wrong attempts when shown the final response and a note that the attempt was judged incorrect. Adding the reasoning lowers this share to 8%. Reasoning for another problem lowers it as much, while unrelated text of the same length lowers it less. The reasoning also hinders correction across up to three retries and, for three of five models, when kept in the chat history. It does help when a correct attempt is wrongly judged incorrect: retries keep the correct answer 90% of the time, against 82% with the final response and 65% with only the answer. With the real verifiers we test, most rejections are right, so lost fixes outweigh this gain. Retry prompts built from the attempt should not show the reasoning. 

---
# Understanding and Improving the Reliability of Completion Claims in Agentic Program Repair 

**Authors**: Xikai Yan, Chenxi Lin, Xiaolin Sun, Dong Sun, YanJun Ma, Jiawei He  

**Link**: [PDF](https://arxiv.org/pdf/2612.44815)  

**Abstract**: LLM-based coding agents are increasingly deployed for repository-level program repair, and developers act on their completion claims to decide whether to review a patch, schedule another attempt, or close the issue. However, a passing patch and a trustworthy completion claim are different outcomes: agents can report success after nearly every attempt, and evaluations that score only patch acceptance cannot reveal how much a success claim tells a developer. To address this limitation, we propose an evidence-carrying evaluation framework that treats each delivery as a patch paired with a claim and explicitly separates the reporting decision from patch generation and from the evidence supporting each recorded outcome. Holding submitted patches fixed, we replay reporting policies on 1,296 archived assignments, screen direct repairs with new issue-specific behavioral checks that the agents unseen, and audit patch and execution identity behind every label, thereby isolating what a check filters from what a revision changes. We validate the framework on 24 SWE-bench Verified issues across twelve agent--model configurations and three repair workflows. We show that the direct success signal retains only 263 passing patches against 261 expected under uniform selection (at most 269 attainable), while an independent behavioral check raises claim precision from 43.5\% to 54.3\% without losing any supported claim. Furthermore, a provenance audit of 2,341 executions reveals that five official-gate claims remain unverified. These results demonstrate that reliable repair evaluation must establish what a check filters, what a revision changes, and which execution supports the reported outcome. 

---
# Pair-IQA: Reference-based Image Quality Assessment via Guided Inspection 

**Authors**: Guanyi Qin, Bohan Fu, Wenjie Liao, Fazhan Zhang, Runze Hu, Lei Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44806)  

**Abstract**: Owing to their strong semantic understanding and reasoning capabilities, vision-language models (VLMs) have been successfully employed for blind or no-reference image quality assessment (IQA). While these capabilities offer a basis for comparing an image with a content-aligned reference of it, existing VLM-based IQA methods often focus on their shared content while overlooking their differences in textures, edges, and artifacts that determine perceptual preference. To address this challenge, we propose Pair-IQA, a reference-based IQA framework integrating pairwise preference learning with question-guided visual inspection. First, Pair-IQA jointly evaluates an image and its content-aligned reference and learns how their visual differences affect relative perceptual quality. We optimize this comparison process through reward-based training, without distilled trajectories or human-annotated tool-use traces. Second, Pair-IQA introduces two complementary tools: a Synchronized Zoom Viewer for examining corresponding local regions and a Tone Equalizer for exposing quality cues obscured by intensity mismatches. A Tool Question connects each inspection to a specific uncertainty, guiding tool selection and the interpretation of returned evidence. Pair-IQA consequently proceeds from provisional judgment to targeted inspection and final assessment, allowing visual evidence to support or revise the initial preference. Experiments demonstrate the effectiveness and data efficiency of Pair-IQA on pairwise and full-reference IQA benchmarks. 

---
# Does Noise Hide the Prompt? Provable Injectivity and Prompt Recovery in Diffusion Language Models 

**Authors**: Simone Vigasio, Qiongxiu Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.44796)  

**Abstract**: Hidden states of autoregressive language models are known to be injective: different prompts almost surely produce distinct representations, enabling prompt recovery. Diffusion language models appear to offer natural protection, as bidirectional attention typically mixes noise into prompt representations, suggesting that an observed hidden state might stem from alternative prompts under different noise. Resolving this ambiguity is challenging, as existing analyses are limited to fixed, noiseless inputs, whereas uniqueness must now hold across all possible noise. We address this challenge both theoretically and empirically. Theoretically, we prove that diffusion language models remain injective across both discrete models (e.g., LLaDA, Dream, SDAR, DiffusionGemma) and continuous ones (e.g., ELF): each hidden state almost surely determines a unique prompt, regardless of the noise, at every layer and denoising step. This guarantee extends to models trained with standard optimizers under suitable conditions, and is supported by empirical validation. To demonstrate the practical risk, we further introduce two prompt recovery attacks that require no knowledge of the noise: NoiseFit, which jointly optimizes over the prompt and noise, and TokenProbe, a probe-based method that matches each hidden vector to its token in the full vocabulary. Across three continuous models, TokenProbe recovers at least 96% of prompt tokens at every tested layer and step. Overall, our results show that noise in diffusion language models does not hide the prompt in hidden states, which should be protected given their high risk of prompt leakage. 

---
# Language as an Attack Surface: Defending Multilingual RAG Against Language-Allocation Poisoning 

**Authors**: Hongyi Cen, Yuchen He, Hanze Jia, Tan Tang, Yingcai Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44789)  

**Abstract**: Multilingual retrieval-augmented generation (RAG) integrates Web evidence across languages, but rerankers can prioritize passages written in the same language as the query. We investigate whether the same misinformation can exploit this preference to exert greater influence on RAG answers when distributed differently across languages. To isolate this effect, we introduce a controlled protocol that redistributes the same misinformation across languages while keeping the poisoning budget and clean candidate pool fixed. Across six multilingual rerankers, concentrating misinformation in the query language increases downstream attack success by up to 27.5 percentage points. Paired counterfactual interventions further reveal that this vulnerability already arises during evidence selection, where matching the query language can help misinformation enter the Top-$k$ passages supplied to the downstream question answering (QA) model. Building on this diagnosis, we introduce RAMPART, a boundary-aware multilingual reranking framework that learns to rank multilingual poison below a clean Top-$k$ reference for each query while preserving clean ranking behavior. Experiments on MKQA show that RAMPART substantially reduces poison exposure while preserving clean QA performance, with robustness gains transferring to XOR-TyDi without further training. When misinformation is concentrated in the query language, RAMPART improves QA by up to 16.3 percentage points over the strongest evaluated baseline. Together, these findings show how language allocation can increase the exposure and influence of misinformation, while demonstrating an effective reranking defense for multilingual RAG. 

---
# Agentic Weight Programming: Gradient-Free Fine-Tuning that Learns New Tasks While Preserving Safety 

**Authors**: Peng Zhang, Xiaojing Ma, Zilong Wang, Ruiyang Li, Shuai Chen, Songfeng Lu, Jinkun Chang, Bin Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44735)  

**Abstract**: Fine-tuning an aligned language model on benign data can erode its safety. We prove that in a trained weight matrix, the first gradient step on a task loss alone disturbs any overlapping input for almost every task signal, whereas an edit with a control penalty needs only linearly independent task and control spans. We introduce Agentic Weight Programming, in which an LLM agent, Astra, inspects benign activations, writes code to edit the weights without target gradients, and tests candidates on a locked gate before one hidden audit. Across 11 model-task pairs, Astra raises test accuracy significantly on all 11 within a +2.0 pp bound on hidden harm, which ordinary LoRA fails on 7. Against four safety-preserving baselines on four pairs, Astra is more accurate on all three math pairs and matches the top baselines on Llama-3.1-8B AG News. 

---
# Repeated and Misapplied Human Approvals of Tool Calls: A Study of Twelve LLM Agent Frameworks 

**Authors**: Iliass Ayaou  

**Link**: [PDF](https://arxiv.org/pdf/2612.44732)  

**Abstract**: Frameworks for LLM agents let a user approve a tool call before it is executed, for example to send an email, delete a file or transfer money. The approval authorizes a single execution of this call. However, the reply to an approval can be lost after the action has been executed, and the client may then send the approval again. We study how agent servers handle these duplicate approvals. We test twelve widely used frameworks, nine on a server that the vendor ships or documents and three on an approval route that we wrote from the vendor's documentation. The tests cover 6,984 runs with a duplicate, six types of action, four open-weight models and simulated external systems. In their default configuration, nine of the twelve frameworks failed, two of them on a route that we wrote. Seven executed the approved action again and three executed a different action that the user had not approved, with LlamaIndex in both groups. Four design decisions of the server explain these failures. In separate runs, the user asks the agent whether the action was done. On the seven server configurations that stop the agent when the client disconnects, 44% of the answers are incorrect, missing or inconclusive, against 15% when the disconnect goes undetected. We introduce a repair that binds each approval to its tool call and keeps a record of approved calls that the server and the agent share. In 4,181 runs with a duplicate and this repair, no action was repeated and no unapproved action was executed. Of these runs, 1,901 test a configuration under conditions in which it fails in most runs without the repair. 

---
# WanDrive: Factorized Conditioning for Multi-View Driving Video Generation 

**Authors**: Zihang Li, Qian Ye, Zhen Wang, Rongshen Hu, Xiaoqiang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.44723)  

**Abstract**: Controllable multi-view driving video generation requires integrating textual semantics, camera geometry, object motion, and road topology, which differ in how they are represented and where they guide generation. Existing methods often process these heterogeneous conditions through shared cross-attention or a unified ControlNet, which may cause cross-condition interference and expensive model adaptation. To alleviate this limitation, we propose WanDrive, a factorized conditioning framework that matches each condition to its representation, interaction mechanism, and injection scope. Text and camera tokens are accessible to every transformer block, while a lightweight controller injects structured controls only once at an intermediate block. Specifically, image-aligned layouts modulate video features through a dense residual branch, object tracks guide video features through attention local to each frame and view, and HD maps are retrieved from a visibility-filtered ego-centric BEV memory. This design limits disruption to the pretrained video prior while improving visual quality and control fidelity. Under the same backbone, initial frame, conditioning inputs, and training protocol, WanDrive achieves a multi-view FVD of 12.3 and outperforms shared cross-attention and unified ControlNet baselines. Compared with the latter, it uses 98.4% fewer additional parameters and 27.6% less peak training memory. 

---
# LLaDA3.0-Live: Listening, Speaking, and Delegating in Real-Time Full Duplex 

**Authors**: Haoxing Chen, Kun Chen, Xueyi Chen, Zhiyu Cui, Jinjie Gu, Zhangxuan Gu, Yuge Huang, Yilei Jiang, Zhenzhong Lan, Hao Li, Jianguo Li, Yuke Li, Huabin Liu, Haoxuan Liu, Kaiyang Liu, Jian Liu, Lin Liu, Zihang Liu, Yuxuan Lou, Yuxin Ma, Guobin Ma, Xiusong Sun, Renhe Sun, Ye Tao, Qi Wang, Huanyu Wang, Weiqiang Wang, Lingxiao Wei, Jincenzi Wu, Rumeng Wu, Yipeng Xing, Chenyi Yan, Kai Yang, Yingtao Zhang, Zhihui Zhang, Yuan Zhou, Liwang Zhu, Pengcheng Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44721)  

**Abstract**: We introduce LLaDA3.0-Live, an open-source full-duplex speech-to-speech model integrating a streaming audio encoder, a 7.9B mixture-of-experts language backbone Thinker (1.3B active), and an expressive streaming audio decoder (Talker). Designed for real-time interaction, it aligns perception, generation, and delegation along a unified causal timeline to handle pauses, backchannels, and interruptions. For advanced delegation such as search and computer-use agents, it decouples dialogue from background execution and information integration. To reduce latency, Thinker jointly optimizes autoregressive and block diffusion objectives in a shared backbone for self-speculative decoding, while Talker achieves ~10~ms first-frame latency with fine-grained control over prosody, emotion, dialects, and paralinguistics. LLaDA3.0-Live scores 94.3 on the Artificial Analysis Intelligence Index Conversational Dynamics benchmark (600~ms interruption and 990~ms resumption latencies) and 53 on Full-Duplex-Bench v3, while surpassing GPT-Realtime-2 in streaming speech synthesis quality. 

---
# How Conversations About Values Influence Choices in Language Models 

**Authors**: Naama Rozen, Ella Daniel  

**Link**: [PDF](https://arxiv.org/pdf/2612.44708)  

**Abstract**: Malleability of language model responses to values expressed by users can be a two-edged sword. It allows alignment with user preferences, but can also allow influence to extend beyond the issue currently being discussed. We investigate whether values expressed by a user carry influence into choices the model makes later, in separate contexts. In scripted conversations, users argue for one side of a value contrast for six turns, then engage in 0, 1, or 3 neutral turns, ending with forced-choice dilemmas involving the same value contrast. Across Gemma-2-27B, Qwen3-32B, and Llama-3.3-70B, we find that in issues of conservation versus openness to change, the models shift later choices. The effect was robust to number of neutral turns, remaining after 30 neutral turns on Gemma-2-27B, and its size varied with the statements the user made. In matched experiments on Gemma-2-27B and Qwen3-32B, the same value position produced a larger downstream shift when presented as the user's own rather than when attributed to a colleague. In issues concerning self-transcendence versus self-enhancement, forced choices on Gemma-2-27B shifted little and most dilemmas showed almost no variation in choices, while responses to a value questionnaire shifted toward the value the user expressed. Direct activation steering on Gemma-2-27B shifted self-transcendence versus self-enhancement choices. Overall, our results indicate that values a user expresses in conversation can influence later choices in different situations involving the same value contrast. The responsiveness that allows alignment with user preferences can therefore carry a user's values into decisions on other matters, and evaluations of conversational influence should look beyond agreement on the issue being discussed. 

---
# Forget as if Never Learned: LLM Unlearning by Agentic Weight Programming 

**Authors**: Peng Zhang, Xiaojing Ma, Zilong Wang, Ruiyang Li, Shuai Chen, Songfeng Lu, Jinkun Chang, Bin Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44693)  

**Abstract**: Unlearning should leave a language model as it would be had it never seen the forgotten data. We treat this as a causal question: learning the data is a treatment, and unlearning should remove exactly its effect. Every forgotten fact then has its own target, the loss it would have under a model that never learned it. We prove that the forgotten and the retained data cannot reveal these targets, so training objectives cannot know where to stop. The base model and newly invented facts can: on 15 retrained models, a difference in differences is off by 0.08 nats on average, and no rule that sees the same model outputs has a smaller worst-case error. We also prove that gradient descent on retained data can bring back only as much as the retained loss can still fall. On TOFU, the right average proves little. Moved to it, tuned baselines and a one-shot ridge edit score 0.60 to 0.63, against 0.62 for retraining, but fact by fact they are no closer to the retrained model than before unlearning. Given the target of every fact, the ridge edit comes closer. Closest comes Astra, an LLM agent that receives the target in words and edits the weights with its own code, without gradient training: on reworded answers, its losses correlate with the retrained model at 0.88 on 1B and 0.86 on 3B, and no trained method exceeds 0.68. Its edits keep the utility of retraining and most of their forgetting when the model is trained further. After harmless training on RWKU, three of four trained methods answer questions that describe a forgotten person like a model that never unlearned, and Astra does not. 

---
# Internet of Artifacts: An Artifact-Centric Paradigm for Networked Autonomous AI Systems 

**Authors**: Raoul Raftopoulos, Giacomo Morabito  

**Link**: [PDF](https://arxiv.org/pdf/2612.44684)  

**Abstract**: Current infrastructures for autonomous AI systems organize collaboration around agents. Accordingly, significant research efforts are being devoted to enabling agent interconnection, coordination, and cooperation within emerging frameworks referred to as the Internet of AI Agents. Users, however, are ultimately interested in the artifacts they seek to obtain rather than in the instruments, i.e., the agents, that build them. Therefore, there is a potential mismatch between the agent-centric design of current infrastructures and the artifact-centric nature of user objectives. This mismatch may limit the realization of objectives across independent administrative domains, hinder the discovery and reuse of existing results, and introduce unnecessary dependencies between objectives and their executors. This paper introduces the Internet of Artifacts (IoA), an alternative architectural paradigm for interconnected AI systems that treats artifacts, rather than agents, as the fundamental abstraction. IoA enables artifacts to be discovered, exchanged, composed, and competitively realized by organizations using their own capabilities, with rewards granted upon verification. We have implemented a prototype of the main IoA components which we tested for the realization of a software-defined radio (SDR) testbed. The experimental results illustrate some of the potentials of the IoA. 

---
# Reduced DM-RS Overhead in 6G NTNs with EP2D Channel Prediction 

**Authors**: Bruno De Filippo, Carla Amatetti, Alessandro Vanelli-Coralli  

**Link**: [PDF](https://arxiv.org/pdf/2612.44678)  

**Abstract**: Sixth-generation (6G) non-terrestrial networks promise ubiquitous coverage but operate under link-budget-limited spectral efficiency. Channel prediction emerges as a key technique to reduce pilot overhead at the 6G air interface, allowing the transmission of pilot-free slots by tracking slot-wise channel variations through artificial intelligence algorithms. However, the spectral efficiency gains achieved by current low-complexity predictors are limited by error propagation, requiring frequent pilot transmission. This paper proposes an encoder-predictor-dual-decoder (EP2D) neural architecture that jointly refines the current-slot channel estimate and predicts the next slot's channel frequency response through a modular weight-tied backbone. Differentiable soft expectation-maximization allows the multi-slot estimation-and-prediction recursion to be unrolled, enabling end-to-end training of EP2D with reduced error propagation under a curriculum learning strategy. Three interchangeable predictor variants, based on self-attention (SA), long short-term memory, and temporal convolutional network, are evaluated through a link-level Monte Carlo campaign. The EP2D-SA variant achieves a spectral-efficiency gain of 13.1% at four pilotless slots, within half a percentage point of the error-free bound. These gains persist when the pre-trained model is evaluated under mismatched fading and mobility conditions, and ablation studies confirm the role of loop unrolling and weight tying in the performance gain of the proposed models. All three EP2D variants achieve an inference cost and parameter count under 40k multiply and accumulate operations per physical resource block and 2k parameters, respectively, and target the 1 ms slot-duration inference latency constraint on representative low-power accelerators, indicating that the proposed architecture is compatible with on-board satellite deployment. 

---
# Go-MLLM-Bench: Perception, Decisions, and State Updates in $19\times 19$ Go 

**Authors**: Jiaqing Xie, Ziheng Chi, Shifan Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.44651)  

**Abstract**: Multimodal models are increasingly expected to act on what they see, but reading a scene, choosing an action from it and updating it after the action are different skills that one success rate mixes together. We introduce Go-MLLM-Bench, which pairs images, exact board matrices and move histories for 300 positions from distinct games of $19\times 19$ Go. We score board reading and move prediction on these positions and test board updates on separate games. We also release nested training cohorts from disjoint games with board, engine and mixed targets. Across three seeds, joint supervision improves board reconstruction without a consistent gain in move agreement over a token-matched control. On six tracking games, a fine-tuned model reads 65 of 66 images exactly but makes no exact updates in 60 attempts, even with the true previous board and a decoder that enforces valid output. Handing the update to a rule engine, starting from the model's own reading, recovers every state. Models can locate a salient mark yet miss stones elsewhere. On the tracking sequences, copying the previous board yields 98.92% cell accuracy. Legal-move decoding extends play, but all 40 such episodes reach the 1,200-second limit. These findings show why benchmarks should score reading, decisions and updates separately. 

---
# GoodRUA: A Practical Recipe for Efficient Post-Training of Robot-Use Agents 

**Authors**: Jianlei Chang, Weiyu Guo, Xiangyu Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44628)  

**Abstract**: Robot-use agents (RUAs) leverage the reasoning and coding capabilities of vision-language models to perform robotic manipulation through closed-loop interactions. While online reinforcement learning (RL) has shown promise in improving RUAs, low learning efficiency and limited generalization remain key challenges. Under binary terminal rewards, group relative policy optimization (GRPO) suffers from two sources of inefficiency: all-success rollout groups waste computational resources on already-mastered layouts, while all-failure groups provide no learning signal, causing exploration to stall on challenging tasks. In this work, we systematically explore practical strategies to address these challenges and establish GoodRUA, a strong and efficient baseline for RUA post-training. Specifically, we dynamically allocate rollout budgets toward layouts that are likely to yield informative learning signals. To address the exploration cold-start problem on challenging tasks, we employ corrective on-policy distillation, in which a teacher provides corrections at intermediate states of unsuccessful student-generated trajectories to bootstrap autonomous exploration. We further incorporate group-consistent visual augmentation to improve generalization. Compared with Fast-RUA under the same model initialization and number of RL updates, GoodRUA increases the proportion of informative rollout groups from 17.9% to 51.0%, achieving a 3.37$\times$ speedup in rollout collection and a 2.42$\times$ speedup in overall online training. Meanwhile, GoodRUA achieves success rates of 98.50%, 88.12%, and 86.79% on LIBERO, LIBERO-PRO, and LIBERO-Plus, outperforming Fast-RUA by 6.50, 3.75, and 2.86 percentage points, respectively, while reaching 92% on LIBERO 5.0$\times$ faster. We hope that GoodRUA and our empirical findings will provide a strong foundation for future research on robot-use agents. 

---
# Inverse Forcing for World Action Modeling 

**Authors**: Lihong Lin, Kaining Ying, Guanglu Wan, Jie Hu, Henghui Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.44619)  

**Abstract**: World Action Models (WAMs) unify visual prediction and robotic control by jointly modeling future observations and actions. However, accurate forward prediction can rely on statistical patterns in demonstrations that are sufficient to reproduce familiar trajectories without capturing the physical processes underlying the observed changes. We introduce Inverse Forcing (IF), a simple and broadly applicable training principle that promotes representations grounded in real-world dynamics. IF trains a WAM to denoise its current observation using its own predicted future observations and actions as context. Learning to predict the future and reconstruct the present from the same trajectories encourages the model to capture physical regularities that explain both the evolution of an interaction and the conditions from which it originated. IF integrates seamlessly into diverse WAM architectures and enriches supervision from existing trajectories, with minimal training overhead and no inference-time overhead. Across five WAMs (OpenWAM-$\alpha$, Motus, VPP2, Fast-WAM, and LingBot-VA) spanning diverse architectures and observation-action formulations, IF consistently improves generalization and task performance in simulation and real-world manipulation through post-training alone. Across our main out-of-distribution evaluations, IF achieves substantial gains in success rates over the corresponding baselines with only a modest increase in training FLOPs. 

---
# PrivRepair: Defending LLM Agents against Privacy Leakage in Multi-Skill Workflows via Task-Aware Bidirectional Tracing and Repair 

**Authors**: Peng Ying, Zhongnian Li, Xinzheng Xu, Zhixiao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44616)  

**Abstract**: When LLM agents combine specialized skills, intermediate outputs may contain both the findings needed for subsequent decisions and sensitive records. Cross-skill authorization ambiguity arises when users authorize each step of a workflow without specifying which parts of these outputs the agent may share with a given recipient. This ambiguity can lead to privacy leakage even when the agent delivers the correct results to the intended recipient. Strict controls can block legitimate submissions, while permissive checks may miss sensitive fields in attachments. We introduce PrivRepair, a runtime privacy defense for multi-skill workflows based on task-aware bidirectional tracing and repair. From the full task history, PrivRepair infers task requirements and permitted disclosures for each purpose and recipient. It traces dependencies backward from the current operation and forward from restricted fields to identify potential disclosure paths. PrivRepair recommends changing output fields or script settings along those paths. The agent checks that the regenerated file omits restricted fields and retains required content. We compare PrivRepair with no defense on SkillRelay and CompoSkill using Qwen3.8-Flash in OpenClaw. Across the two benchmarks, mean confirmed leakage falls from 59.90% to 1.04% and mean safe task success rises from 39.32% to 91.93%. 

---
# AdaPolar: Noise-Aware Polar Optimization for Deep Learning 

**Authors**: Mingyu Gao, Yijun Liu, Changhong Cai, Youxin Jiang, Yilin Wang, Qingfu Zhu, Wanxiang Che  

**Link**: [PDF](https://arxiv.org/pdf/2612.44591)  

**Abstract**: A small singular value of a stochastic gradient can reflect either a weak, persistent learning signal or minibatch noise -- two cases calling for opposite updates. Because raw singular energy multiplies cross-batch persistence by directional scale, large-scale noise can outrank weak steady signals and damping raw momentum suppresses the wrong modes. AdaPolar follows one principle: equalize gradient scales first, then shape the singular spectrum. Short-axis preconditioning ($k = \min(m,n)$) removes scale skew without $\mathcal{O}(m^2)$ states, turning selective polar shrinkage from hurting raw momentum into improving whitened updates even under optimized learning-rate schedules. Across basis refreshes, one scalar per row keeps rotated moments realizable, while our order-preserving quintic and online noise floor combine implicit and adaptive shrinkage into two tall polar GEMMs under one shared base learning rate. Pretraining LLaMA-1.2B (25.2B tokens), AdaPolar reaches 2.4460 validation loss, matches AdamW using 35% fewer tokens ($1.53\times$) and 32% less wall time ($1.48\times$; +3.7% full-run overhead), and transfers with unchanged defaults across heavy-tail noise, vision, 4 kHz nanopore decoding, and LoRA. 

---
# ActBridge Agent: Task-Agnostic Code-as-Action for Bimanual Manipulation 

**Authors**: Honggang Jiang, Wen Tian, Zhihao Xu, Wenzhuo Xue, Hongru Hua, Yanjian Zou, Donghai Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.44558)  

**Abstract**: Agents in which a large language model (LLM) writes Python against a robot API are the strongest pure-API entries on the RoboDojo bimanual manipulation benchmark. Much of their reported progress, however, came from task-specific notes, per-task programs and knowledge of the scoring code. The benchmark's Agent Track Rules of November 2026 no longer allow these: the only task-dependent input is the official task description, and nothing may be tuned from rollouts on the benchmark's layouts. We present ActBridge Agent, a task-agnostic code-as-action agent built to these rules. The model sees the same text on every task except that description. It acts through a small API of perception (open-vocabulary segmentation with SAM 3, back-projection and triangulation from calibrated cameras) and IK-checked motion, while a step bridge lets it think without spending simulation steps. In the benchmark committee's own evaluation (50 episodes per task on 34 tasks) it scores 43.48 with gpt-6.2-sol, third among the conforming entries on the board of 16 December 2026; our self-test of the same code on another seed gave 40.97. We also measure what conformance cost, in two steps. An earlier version with notes and programs on 12 tasks scored 62.2 in self-evaluation. A version without them scored 63.29, but the committee's review found that it read the episode's step limit and had been tuned from layout rollouts. Removing both, and re-measuring the motion constants in a scene of our own, lowered the same-seed score by 22.3 points, with losses on 19 of 34 tasks. We report the skills we withdrew, the changes that measured negative, and how episodes fail. Since run-to-run variance is large (a standard deviation of 22.9 points per task-seed unit at two episodes), development before the review relied on concurrent paired runs. We describe that protocol and release our development and evaluation logs. 

---
# When Do World Models Get "What If" Right? Auditing Self-Imagined Interventions via Checkpoint-Forked Rung-2 CATE 

**Authors**: Junichiro Niimi  

**Link**: [PDF](https://arxiv.org/pdf/2612.44547)  

**Abstract**: World models aim to simulate "what if" futures under interventions, yet standard benchmarks grade only factual trajectories -- missing models that forecast realized paths accurately while misjudging unforeseen exogenous interventions. We introduce a checkpoint-forked Rung-2 CATE audit for model-in-the-loop agents: freezing a pretrained agent's environment state, internal state, observation context, and RNG at step $t$, we fork paired futures under exogenous $W_t \in \{0,1\}$ across disjoint seeds -- paired with calibrated reference forks and forced-action probes -- to grade the agent's own zero-shot imagined effect $\hat{\tau}_{\mathrm{self}}$ against coupling-invariant interventional ground truth $\tau_{\mathrm{R2}}$. Across 30 market POMDP planning world models and 140 symbolic Crafter agents spanning three exogenous grants, we uncover three failures invisible to factual evaluation: (1) Performative concealment: pessimistic models match calibrated ones factually and top policy-coupled self-fork MAE ($0.23$ vs. $1.13$), yet hide $+1.97$ Latent Regret behind inaction; forcing redemption exposes a 12x model error jump without any reference agent. (2) Rung-1/2 critic sign reversal: under a free pickaxe grant, 120/120 agents predict $\Delta V<0$ despite 120/120 positive raw reward CATE ($+0.30$); causal observation interventions prove a step clock has zero effect, whereas explicit achievement flags eliminate the flip yet stop at zero from positivity violation, while observation re-projection tames 1-step latent rollout drift. (3) Availability $\neq$ calibration: observation anchoring preserves rare moderators for post-hoc probing yet fails to prevent $\Delta V$ sign reversal on the same agents. 

---
# QCover: Coverage-Guaranteed Query Synthesis for Knowledge Self-Improvement 

**Authors**: Yang Wei, Haoyu Huang, Yisen Gao, Jiaxin Bai, Yangqiu Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.44536)  

**Abstract**: Knowledge bases (KBs), such as knowledge graphs, ground large language models (LLMs) in knowledge beyond their parameters for retrieval-augmented generation and agent memory. Yet LLM-constructed KBs contain defects such as missing and incorrect facts, which persist and degrade downstream performance. Source-checking refiners do little for downstream use, while those that target downstream use depend on external queries, which are scarce, cover only part of the KB, and are seldom written to expose its defects. We study knowledge self-improvement, where a deployed KB improves using only itself and its corpus, and present QCover, which refines a KB with synthesized queries. QCover has three components: (1) a coverage-guaranteed partition that exploits the near-tree structure of LLM-extracted KBs to divide a KB into regions that fit one LLM call, with a two-sided bound on their coverage, (2) defect-oriented query synthesis that targets possibly missing or incorrect facts in each region, and (3) region-batched refinement that processes all queries of a region in one call, so refinement takes one batch per region. Experiments on four benchmarks with four retrievers show that QCover consistently improves downstream performance and outperforms strong baselines on questions unseen during refinement, while using no benchmark questions for refinement. 

---
# PathBalance: Diagnosing Path-Load Imbalance in Dense Language Models 

**Authors**: Dushyant Singh Chauhan, Nils Lukas  

**Link**: [PDF](https://arxiv.org/pdf/2612.44529)  

**Abstract**: Dense language models expose no explicit routing distribution, yet fine-tuning can concentrate their internal computation in a small subset of attention heads, MLP neurons, and residual-stream dimensions. We study this phenomenon as path-load imbalance, measuring activation strength (A), gradient pressure (G), and activation-gradient attribution (C). On Intermediate Algebra, after the best checkpoint, the top 2% of MLP neurons increase their share of attribution load from 15% to 72%, and the top 2% of residual dimensions from 15% to 36%. Higher residual-C exposure predicts poorer retention of previously correct answers, and suppressing train-hot MLP neurons reduces accuracy from 32.7% to 1.5%. Building on these findings, we introduce PathBalance, a load-aware dropout method for full fine-tuning that measures the current load before every update and masks the top-2% hot units while the remaining network is trained with cross-entropy. Across three math benchmarks and five Qwen3/Qwen3.5 models, PathBalance improves over SFT by up to 16 percentage points on GSM8K and 50 on MATH, without changing the inference architecture. Masking the same number of randomly chosen neurons yields no gain, and a matched-epoch analysis shows that PathBalance shifts attribution load from overloaded neurons to previously cold ones. The code is available at this https URL. 

---
# A Few Advantage Signs Can Make or Break On-Policy Distillation 

**Authors**: Yanquan Chen, Kangzhi Zhang, Bingxiang He, Yufei Chen, Mingyu Pei, Zhangtai Wu, Ran He, Jinrui Jiang, Xuanwang Zhang, Weihao Chen, Zhen Wu, Xinyu Dai  

**Link**: [PDF](https://arxiv.org/pdf/2612.44503)  

**Abstract**: On-policy distillation (OPD) trains a student using dense teacher supervision via token-level advantages. We find that stronger teachers can yield worse OPD outcomes than weaker ones across domains and model families. We trace this failure in OPD to a few opposite advantage signs between the teachers. Specifically, we compare the OPD dynamics between effective and ineffective teachers and decompose their advantages into sign and magnitude during training. We find that swapping only signs between the two teachers swaps their OPD outcomes. Yet in most domains, the student still improves when we flip nearly half of the effective teacher's signs at random. By contrast, further analysis shows that the student can retain nearly all of the OPD gain when we keep only the signs at the 20% of positions with the largest advantage magnitudes from effective teachers and flip the rest. At these critical positions, the two teachers often assign opposite advantage signs to the same token. Replacing the ineffective teacher's signs with those of the effective teacher only at critical positions where they disagree closes nearly 90% of the OPD performance gap. Even simply masking these updates with opposite signs can turn a drop in student performance into a substantial gain with the same teacher. However, identifying which updates to mask remains difficult without a reference. We find that the student's own early reinforcement learning (RL) checkpoint provides a useful reference, and starting OPD from it yields further gains when we mask updates that oppose earlier RL at critical positions. Thus, what a student learns through early RL can also guide how it learns from a stronger teacher in OPD. 

---
# AHA: Multi-agent Adversarial Hypothesis Audit for AI-Generated Text Detection 

**Authors**: Kailin Huang, Junxi Wu, Bin Chen, Hao Wu, Shu-Tao Xia  

**Link**: [PDF](https://arxiv.org/pdf/2612.44501)  

**Abstract**: The rapid development of large language models (LLMs) has raised widespread concerns about their potential misuse, making reliable discrimination between AI-generated and human-written text a pressing challenge. Existing methods output only a classification label, lacking user-friendly explanations and failing to leverage the reasoning capabilities of LLMs. LLM-as-a-Judge approaches deliver promising results, but they suffer from unstable reasoning and inherent model biases. To address these limitations, we propose the Adversarial Hypothesis Audit (AHA) framework, which formulates AI-generated text detection as a hypothesis audit process. Through a structured audit pipeline comprising the Initial Judge, the Challenger, the Defender, and the Auditor, AHA can uncover and mitigate biases in the initial judgment, achieving robust detection with both reasoning and interpretability. Extensive experiments demonstrate that AHA achieves state-of-the-art performance, with an average relative improvement of 15.77% in accuracy across four benchmarks compared to the strongest prior baseline. We further conduct detailed analyses, including assessments of AHA's reasoning quality and error-correction capability. Empirically, AHA rectifies 46.94% of erroneous initial judgments while preserving 94.66% of correct predictions, verifying its dynamic error-correction capacity. Our code is available at this https URL. 

---
# Stepwise Lagrangian Policy Optimization with Safety Constraints 

**Authors**: George Papadopoulos, Vaios Konstantopoulos, Piyabhum Chaysri, Theodore Tranos, Isel Grau, Konstantinos Blekas, George Vouros  

**Link**: [PDF](https://arxiv.org/pdf/2612.44479)  

**Abstract**: To address the major challenges regarding agents' safe behavior, safe Reinforcement Learning (RL) algorithms take a data-driven approach, following the known exploration-exploitation paradigm. This allows agents to learn and adapt effectively without prior knowledge of dynamics. This work aims to leverage the ability of model-free RL methods via primal-dual methods to find safe and optimal policies. In doing so, it formalizes a stepwise Lagrangian method with a $\lambda$ multiplier function optimized at every time step across trajectories. This offers a way to adhere to trajectory-level constraints while optimizing per step: In doing so, the trajectory-level constraints are translated to stepwise local constraints, reallocating risk at any step, in continuous and large state-action spaces, without being conservative. Based on the proposed formulation, we present a stepwise policy optimization method instantiated with local policy search and Trust-Region algorithms. For Trust-Region methods, we show the lower bound on policy improvement, and we provide a worst-case constraint violation bound. The proposed algorithms are evaluated in challenging CMDPs, showing their effectiveness in comparison to state-of-the-art algorithms. 

---
# Retrieval Layers: Fast End-to-End Retrieval with Sparse Attention 

**Authors**: Rohun Agrawal, Hongfei Zhang, Venkata Anoop Suhas Kumar Morisetty, Kuan Heng Lin, Mihir Agarwal, Aleksander Holynski, Davis Wertheimer, Naigang Wang, Pavel Izmailov, Micah Goldblum  

**Link**: [PDF](https://arxiv.org/pdf/2612.44477)  

**Abstract**: Language model applications commonly require handling massive amounts of external information such as when querying internal documentation, reasoning over codebases, or personalizing responses based on past user interaction history. Retrieval-augmented generation (RAG) is the dominant mechanism for grounding models in such external information. However, standard RAG frameworks are post-hoc scaffolds around the model, using a brittle lookup that cannot be trained end-to-end. Furthermore, RAG incurs significant computational overhead from prefilling large volumes of text, slowing down subsequent generation by increasing the context length. To address these limitations, we introduce Retrieval Layers, end-to-end learnable sparse cross-attention layers that conduct fast lookup of external text in latent space, rather than prefilling retrieved text into the model's context. Retrieval Layers can be integrated into existing language models with minor post-training cost. We insert a Retrieval Layer into an off-the-shelf Qwen3-4B model and fine-tune it with custom SFT and RL datasets to produce ReLay-LM. On challenging multi-hop QA benchmarks, ReLay-LM achieves higher accuracy than vanilla and post-trained RAG while reducing per-query time to first token by more than a factor of 3. We also show strong performance on long conversation recall and demonstrate that Retrieval Layers can extend needle-in-a-haystack retrieval to 32M tokens. 

---
# Trajectory-Consistent Diffusion Policies for Offline Reinforcement Learning 

**Authors**: Yichao Fu, Shangde Gao, Zhuoling Li, Wen Wang, Shangqi Gao, Ke Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44457)  

**Abstract**: Diffusion policies have emerged as a powerful policy class for offline reinforcement learning (RL) due to their ability to model complex, multimodal action distributions through iterative denoising. However, in offline RL, expressivity alone is not enough. Generated actions are supposed to remain within value-reliable regions of the action space to avoid extrapolation error. We find that standard diffusion policies often produce unstable denoising trajectories whose intermediate and final action candidates drift toward weakly supported regions, making critic-guided action selection unreliable and degrading teacher quality for one-step distillation. This issue is particularly pronounced on mixed-quality offline datasets, where suboptimal behaviors amplify trajectory instability. To address this problem, we propose Trajectory Consistency Rectification (TCR), a framework designed to promote denoising stability during both training and inference. At inference time, TCR aggregates locally consistent, high-value action candidates across denoising steps to suppress critic-unreliable outliers. During training, it adaptively reweights denoising steps to improve trajectory-level coherence. We show that this stabilization provides a more reliable teacher for one-step flow-matching distillation. Extensive experiments on D4RL and OGBench show that TCR consistently improves over diffusion-policy baselines, with significant gains in sparse-reward domains like AntMaze and Adroit. Moreover, one-step policies distilled from TCR achieve competitive performance among efficient single-step methods. These results suggest that enhancing the temporal consistency of denoising trajectories is a key ingredient for robust diffusion policy in offline reinforcement learning. Code is available at: this https URL. 

---
# Theory of Evolutionary Computation: What, Why, and Where To 

**Authors**: Chao Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.44453)  

**Abstract**: Evolutionary computation is a classical subfield of artificial intelligence that studies evolutionary algorithms (EAs), a class of randomized heuristic optimization algorithms. Inspired by the principles of natural evolution, particularly reproduction and natural selection, EAs iteratively improve a population of candidate solutions and are well suited to solving complex optimization problems, especially black-box and multi-objective optimization problems. They have been successfully applied to a wide range of real-world tasks, such as deep-time life evolution, protein engineering, chemical reaction pathway control, antenna design, and chip placement, to name only a few, achieving encouraging empirical performance. However, EAs have often been regarded as heuristic optimization methods lacking solid theoretical foundations. In fact, although the theoretical analysis of EAs is challenging because of their complex and highly randomized behavior, substantial effort has been devoted to their theoretical study since their inception, leading to a large body of theoretical results. Nevertheless, theoretical and empirical studies in evolutionary computation have largely developed in parallel, with relatively limited interaction. Consequently, many theoretical findings remain insufficiently understood outside the theory community within evolutionary computation. More seriously, researchers outside the evolutionary computation community may still view EAs as purely heuristic methods without a rigorous theoretical foundation. The goal of this paper is to help bridge this gap by introducing the theory of evolutionary computation, explaining why it is needed, and discussing promising future directions for the theory of EAs. 

---
# RenderMark: Watermarking Provenance from LLM-Generated Code to Video 

**Authors**: Zhenyu Liu, Zheng Gao, Xiaoyu Li, Feng Xu, Xun Li, Jiaojiao Jiang, Yulei Sui, Zhenchang Xing  

**Link**: [PDF](https://arxiv.org/pdf/2612.44411)  

**Abstract**: Large language models increasingly produce explainer videos and animated charts by writing programs that a renderer executes. After rendering, only the video circulates, so a watermark in the source code that leaves the frames unchanged cannot be checked. Post-hoc pixel watermarks remain applicable, but they add spatial residuals to the flat fills and sharp edges that dominate this content, and in our tests one pass of super-resolution erases nearly all of them. To address this, we propose RenderMark, a training-free framework that embeds a keyed 32-bit identifier during rendering. RenderMark uses the renderer's knowledge of object identity to assign foreground objects to two groups of similar area, and shifts the paint colors of the two groups in opposite directions over time without repainting the backdrop. A blind split-pilot detector finds both groups and decodes the identifier from the video and the key alone. We theoretically analyze when the opposed contrast survives region-level distortion and temporal filtering, show that held-out pilot scores have zero mean under wrong keys at every fixed phase, and derive how many null draws suffice for a speed search. On 30 HTML and Manim scenes under 11 attacks, RenderMark verifies 291 of 330 attacked clips, against 226 for the strongest post-hoc baseline, and adds no measured variance to flat regions in 24 of 29 scenes. On ten further scenes from Blender, this http URL, and Manim, it verifies 77 of 80 transformed clips. Overall, RenderMark offers practical provenance for code-rendered video, and the analysis explains where it fails. 

---
# Mochi 2: Scaling Next-Frame Prediction for Generalist Robot Intelligence 

**Authors**: Genmo Team  

**Link**: [PDF](https://arxiv.org/pdf/2612.44398)  

**Abstract**: World models promise scalable robot learning by predicting how actions change the physical world, but frontier video generators distort unfamiliar robot embodiments, lose consistency across synchronized camera views, lack action and state interfaces, and remain too slow for real-time control. We show that scaling causal next-frame prediction yields a generalist world model for simulation and emergent zero-shot robot control. We introduce Mochi 2, a 45-billion-parameter sparse mixture-of-experts model trained on video that includes egocentric and robot video and covers more than 70 human and robot embodiments. We train it with a pure next-frame objective on action-free video and synchronized robot trajectories, using structured language to specify behavior. Mochi 2 simulates supplied action trajectories or decodes robot commands directly from backbone features with a lightweight inverse-dynamics action head, without rendering pixels. We propose distribution-matching self-distillation (DMSD), a joint alignment and distillation objective that transfers privileged teacher conditioning into a few-step student for real-time inference. Mochi 2 ranks first among nine frontier video models on WorldJudge, a blind pairwise benchmark for bimanual robot manipulation. It tracks held-out YAM trajectories with 1.2 cm median end-effector error after two minutes of self-forced simulation. On MolmoSpaces, Mochi 2 is the top end-to-end robot policy at 59.6% zero-shot success, 10 points above the next learned policy and 20.6 points above the best world action model on the leaderboard. It also controls bimanual YAM and Unitree G1 robots zero-shot across more than 70 physical tasks, without target-task demonstrations or task- or embodiment-specific fine-tuning. Mochi 2 marks a zero-shot moment for robotics: scaled next-frame prediction provides a foundation for generalist robot simulation and control. 

---
# ReDAPT: Recurrent Depth Adaptation for Large Reasoning Models 

**Authors**: Yecheng Wu, Song Han, Han Cai  

**Link**: [PDF](https://arxiv.org/pdf/2612.44397)  

**Abstract**: Looped Transformers give each token more computation by applying the same layers repeatedly. Existing approaches typically train looped models from scratch or adapt pretrained base models to use loops. We introduce ReDAPT, a two-stage pipeline that converts fully post-trained non-recurrent Transformers into looped models with three passes through their middle layers. Supervised fine-tuning (SFT) first adapts the model to recurrence. On-policy distillation (OPD) then uses feedback on the model's own responses to help it reason more effectively with the added depth. We apply ReDAPT to six models across the Qwen3, OLMo 3, and Ministral 3 families, ranging from a 1.7B dense model to a 30B mixture-of-experts model. The average gains over the starting models are 13.4 percentage points on competition math and 19.3 points on code generation for all six models, and 17.1 points on multi-turn tool use for the four Qwen3 models. With the same training recipe, the looped models also outperform their non-recurrent counterparts in all three domains. We find that (1) SFT teaches the model to use recurrent depth, (2) recurrence shifts OPD gains toward harder math problems, and (3) the same OPD update improves accuracy more in the later passes than in the first. Together, our experiments establish ReDAPT as an effective route for converting existing reasoning models into stronger looped models. 

---
# Codar-DNA-Bench: systematic evaluation of DNA language models on homologous and repetitive regions of the human genome 

**Authors**: Zhuoxiao Yang, Yifan Fu, Yuen Zeng, Wenhao Fang, Peilin Li, Junye Zhang, Zhangchi Feng, Yangyifei Luo, Yuanlong Yan, Richong Zhang, Jianxin Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.44391)  

**Abstract**: Background: Assigning a variant to a gene copy may depend on a few distinguishing bases. Benchmarks of gene function and regulatory activity rarely test whether DNA language models can locate each copy and identify those differences.
Results: We developed Codar-DNA-Bench with 555 controlled items spanning paralog discrimination, copy localization, rearrangements, haplotype recombination and tandem repeats in human DNA. Six DNA language models with fixed decoders scored 9.41-42.42 out of 100 overall, compared with 82.52 for task-specific algorithms. The best-performing pretrained DNA model, GENERator-3B, distinguished paralogous sequences from controls (AUROC 0.853), whereas the Evo 2 models detected few of the nucleotide differences between copies (mean recall 0.129 and 0.102). None of the models recovered all copy boundaries exactly in any of 100 windows. Alignment did so in 81. After decoder calibration, Evo 2 40B scored 4.18 points below Evo 2 7B (95% confidence interval for 40B minus 7B [-6.49, -1.82]). PEFT LoRA increased Original All-5 from 41.49 to 46.88 for Evo 2 7B. In exploratory comparisons under mixed output budgets, some general-purpose models scored highly on individual tasks. Fixed flanks allowed a length-only rule to locate repeats. For 38 of 100 simulated offspring, multiple histories yielded the same sequence before noise was added.
Conclusions: Recognizing related sequences did not ensure accurate localization or variant calling. Codar-DNA-Bench measures these capabilities separately and identifies cases in which the sequence cannot uniquely determine the answer. 

---
# PolyGCL: Graph Contrastive Learning via Learnable Spectral Polynomial Filters 

**Authors**: Jingyu Chen, Runlin Lei, Zhewei Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.44376)  

**Abstract**: Recently, Graph Contrastive Learning (GCL) has achieved significantly superior performance in self-supervised graph representation learning. However, the existing GCL technique has inherent smooth characteristics because of its low-pass GNN encoder and objective based on homophily assumption, which poses a challenge when applied to heterophilic graphs. In supervised learning tasks, spectral GNNs with polynomial approximation excel in both homophilic and heterophilic settings by adaptively fitting graph filters of arbitrary shapes. Yet, their applications in unsupervised learning are rarely explored. Based on the above analysis, a natural question arises: \textit{Can we incorporate the excellent properties of spectral polynomial filters into graph contrastive learning?} In this paper, we address the question by studying the necessity of introducing high-pass information for heterophily from a spectral perspective. We propose \themodel, a GCL pipeline that utilizes polynomial filters to achieve contrastive learning between the low-pass and high-pass views. Specifically, \themodel utilizes polynomials with learnable filters to generate different spectral views and an objective that incorporates high-pass information through a linear combination. We theoretically prove that \themodel outperforms previous GCL paradigms when applied to graphs with varying levels of homophily. We conduct extensive experiments on both synthetic and real-world datasets, which demonstrate the promising performance of \themodel on homophilic and heterophilic graphs. Code is available at this https URL 

---
# Grant Once, Revoke Everywhere: Cross-Application AI Agent Authorization via On-Chain Credentials 

**Authors**: Ko Fujimura  

**Link**: [PDF](https://arxiv.org/pdf/2612.44375)  

**Abstract**: A human who delegates work to an autonomous agent must be able to grant, inspect, time-bound and unilaterally revoke its authority across every tool it may touch: Model Context Protocol (MCP) servers, web APIs, smart contracts. Where authorization is administered application by application, each keeps its own subject-role list and revocation path, so one delegation is administered repeatedly and a stale copy outlives the principal's intent. We present an architecture in which role membership is ownership of an independently issued, non-transferable token credential. A protected target declares only which token types satisfy each local role; enforcement stays local, and a shared ledger is the one authorization state every target reads. We instantiate it with a gateway that wraps unmodified MCP servers and keeps their credentials from the agent, a role service, a wallet-authenticated web API and conformant contracts. A principal issues its own agent's token and revokes it by burning it, which needs no cooperation from the agent. A token can also carry an expiry, after which every target denies it with no further transaction. We evaluate reuse across enforcement points and organizations, administration cost, latency, propagation, faults and attacks, and a real coding agent whose authority is revoked and expired mid-task. The gateway adds 1.5 ms median per call locally and 46 ms on a public testnet, a burn takes effect at the first admission whose read includes it, and no denied call reached an upstream server in any fault scenario or agent trial. 

---
# webProgramBench: Can Coding Agents Reconstruct Live Applications from Scratch via Black-Box Interaction? 

**Authors**: Xuanwang Zhang, Yuteng Han, Xinyu Liu, Junze Zhu, Kaiyuan Peng, Yumeng Zhang, Kunze Meng, Yanquan Chen, Mingyu Pei, Zheng Ma, Lewei Lu, Zhen Wu, Xinyu Dai  

**Link**: [PDF](https://arxiv.org/pdf/2612.44359)  

**Abstract**: Coding agents have recently achieved substantial progress in fixing bugs and implementing features within existing repositories, yet building complete real-world applications from scratch remains an open challenge. Existing software-development benchmarks assess only partial aspects of this capability through requirement-driven generation and screenshot-based interface cloning. Their evaluations emphasize visual similarity, selected functional checks, or model-based judgments, leaving room for shortcut solutions that pass evaluation. To address these limitations, we introduce webProgramBench, the first execution-based benchmark for evaluating whether LLMs can reconstruct real-world live applications from scratch through black-box interaction. webProgramBench requires agents to actively explore a live reference application and reconstruct its behavior in a deployable implementation, without access to its source code. To evaluate task performance, we introduce a novel cross-layer protocol that jointly verifies interface, service, and persistence behavior, preventing frontend-only mocks from passing. The benchmark comprises 40 real-world applications spanning six domains, with reference implementations totaling 18,510,582 lines of code. To scale this evaluation, our fully automated pipeline generates 14,302 verified executable tests with 526,229 assertions. Our experiments across five leading LLMs show that frontier LLMs remain far from complete real-world application reconstruction. None of the five models reaches the 95% test pass rate required for near-complete reconstruction on any application. Together, these results establish webProgramBench as a rigorous benchmark for measuring LLM capabilities in autonomous, closed-loop software engineering. 

---
# XMan-VLA: Training and Execution Recipesfor Everyday Humanoid Manipulation 

**Authors**: Guodong Zhang, Fangyu Sun, Ao Shen, Tengyu Hou, Zhongyuan Liu, Zhengyuan Xie, Yilong Chen, Haonan Li, Yeyan Zhang, Siyuan He, Shoujing Zhu, Zhihui Peng, Chengcheng Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44350)  

**Abstract**: Adapting a pretrained vision-language-action (VLA) model to a humanoid requires the robot to coordinate its body, identify the requested object, and recover from errors during execution. We present XMan-VLA, a three-stage system for autonomous drink retrieval on the AgiBot X2. First, we align the policy to X2's kinematics using language-conditioned motion data without images. Second, we fine-tune it on robot demonstrations with target-region supervision, action-validity masks, and a kinematic loss. Third, we align action chunks with observation timestamps, incorporate expert corrections through dataset aggregation (DAgger), and train a grasp expert with online reinforcement learning. In X-sim, XMan-VLA with $\pi_{0.5}$ and ground-truth bounding boxes retrieves the requested drink in 98 of 100 trials, compared with 40 of 100 for direct fine-tuning. Mean completion time on successful trials falls from 24.0 to 12.6 s. To the best of our knowledge, XMan-VLA is the first VLA-based humanoid manipulation system to enter commercial operation at retail kiosks for autonomous drink service. Using online product localization, it operates in more than four cities in China and has fulfilled 98% of more than 10,000 real customer requests without operator intervention. 

---
# Human-LLM Boundaries in Business Application Generation: How LLMs Fill Decisions the Specification Leaves Open 

**Authors**: Yuya Tsujimoto  

**Link**: [PDF](https://arxiv.org/pdf/2612.44328)  

**Abstract**: An LLM-generated business application can run and satisfy its contract and still implement the wrong business policy. Rather than measuring a minimum of human intervention, this paper describes the conditions under which human contributions changed outcomes. Deterministic contract-derived checks without LLM judges separate technical fit from intent fit, and a failure taxonomy distinguishes undecided policies from decided but unpresented ones. With a binary policy missing, technical fit stayed at 64/64 while intent fit was 32/64, and presenting the owner's selection restored intent fit in every case; an application passed only when the model's default coincided with the adopted option (preregistered). Delivering the same decided information differently left quality mostly at the ceiling and changed token counts: section retrieval used more tokens than full text for short documents and fewer for long ones, because each extra call resends the instructions and history. When two readings remained open, the model declared the decision undetermined yet implemented a provisional value, in 19 of 20 initially failing series of a preregistered replication. The value followed presentation order (48/48 for list order), knowledge-graph serialization order, or short notes and relations marked as not binding, although the documents never defined their weight. Reasons often named the determinant at first, but one revision frequently replaced it with a reference to the earlier value. Which element set the default differed across four generation models from two vendors. All experiments used web applications (HTTP API and browser interface) under fixed synthetic conditions, mostly on three themes. Cautions follow for writing specifications and knowledge graphs for LLMs. 

---
# Lifelong Reachability in Multi-Agent Path Finding for All Maps through Empty Vertex Routing 

**Authors**: Manit Agarwal  

**Link**: [PDF](https://arxiv.org/pdf/2612.44327)  

**Abstract**: In lifelong multi-agent path finding, agents on a shared graph must continuously reach new goals without colliding. Priority Inheritance with Backtracking (PIBT) is a fast planner used inside many solvers, and guarantees reachability on graphs without bridges. However, most benchmark maps have dead ends and narrow passages, where PIBT can stall indefinitely. We introduce EVR-PIBT, and prove that it brings every agent to every goal on any connected graph $G$ with at least $L(G)$ empty vertices. With fewer, no method can guarantee this. $L(G)$ depends only on the map. It is the most empty vertices any passage needs for agents to get past each other. When a passage is blocked, EVR-PIBT routes empty vertices into it to draw blocking agents out. We prove this always succeeds. Over 10,000 steps on seven maps, EVR-PIBT never stalled, while PIBT stalled in 10 of 14 settings, LaCAM in 5 of 12 and RHCR in 11 of 14. Including six larger maps with 10,000 agents, it matched or exceeded PIBT's throughput in all 20 settings, at a median of 1.12 times its computation. Against LaCAM, throughput was higher in 9 of 12 settings at about 1/100th the computation cost, and never below 85%. 

---
# Don't Wear Too Many Hats: Capability Modularization for Multi-Document Analytical Question Answering 

**Authors**: Yiliu Sun, Jiaxi Cao, Zicheng Zhao, Yongkang Chen, Wei Liu, Jie Yang, Linyang Li, Chen Gong  

**Link**: [PDF](https://arxiv.org/pdf/2612.44313)  

**Abstract**: Multi-document analytical question answering (MDocAQA) requires coordination among different information processing capabilities over evidence distributed across files. In existing methods, individual agent typically needs to perform operations across multiple capabilities. Since single agent often struggles to sustain effective reasoning and reflection throughout long-horizon workflows that require coordinating diverse capabilities, its performance tends to be poor. To address this issue, we propose an MDocAQA framework called Sensemaker. Inspired by the model of expert sensemaking, which represents information analysis as an iterative process containing distinct information processing activities, Sensemaker organizes MDocAQA into three layers (i.e., task layer, capability layer, and tool layer) and explicitly defines five modules responsible for different information processing capabilities in the capability layer. During task execution, the task-layer agent dynamically coordinates these modules, each instantiated as a specialized agent equipped with dedicated tools. This explicit capability modularization reduces the workload on individual agent and makes its intermediate states easier to inspect. Extensive experimental results on various benchmarks show that Sensemaker outperforms representative MDocAQA methods, with up to a 29.71% relative improvement in average answer score over the strongest baseline method. 

---
# Tomographic supervision expands what models learn from chest radiographs 

**Authors**: Hanbin Ko, Sung Hye Kong, Gyeonghyun Cho, Yisak Kim, Changi Kim, Jin Hwan Kim, Dongheon Lee, Chang Min Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.44310)  

**Abstract**: Radiographs can contain findings that their reports omit. Yet chest-radiograph models typically learn from, and are tested against, radiologists' readings. Here we use same-patient computed tomography (CT) as a teacher during training only. We trained LUCAS on 167,427 real radiographs paired within 1 day with CT volumes and reports, changing only the supervision (same radiographs, network and training); deployment needs only the radiograph. Prediction rules fitted at one hospital were applied unchanged in seven external cohorts in two countries, against pathology, calcium scores, densitometry and recorded follow-up events. LUCAS-Tri, supervised by CT volumes and reports, significantly outperformed a radiograph-report-supervised model on all 15 lung, cardiovascular and skeletal comparisons and improved the pooled concordance index for lung cancer risk by 0.050 (95% confidence interval 0.040 to 0.060). With 16,777 pairs, it ranked above a model trained on 1.34 million radiographs on all 15, significantly on 13. With all pairs, it ranked above whichever of six public foundation models was strongest in each comparison, on all 15, significantly on 13. 

---
# Unifying Fingertip Motion and Joint Posture for Dexterous Hand Retargeting 

**Authors**: Juhan Park, Yeoncheol Jang, joong Gil Kim, Hansol Park, Junha Cha, Kyungjae Lee, Yong-Jae Kim, Sungjoon Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.44305)  

**Abstract**: Unsupervised hand retargeting trains a feed-forward map from the operator's hand, the leader, to a robot hand, the follower, using geometric objectives alone. These objectives constrain fingertip positions but leave the hand posture ambiguous. The robot may bend at a different joint from the operator, causing grasps such as finger wrapping to fail. Direct joint-angle transfer is also limited by differences in the number of actuated joints, joint coupling, and link proportions. We instead align the hands through joint semantics in a form compatible with the follower's structure. Corresponding joints share the same fraction of their flexion ranges, pooled onto the joints each finger actuates. A 6-D keypoint captures finger bending, while a pinch capture radius considers only detectable contacts. This alignment complements the fingertip objectives by determining the otherwise unspecified posture while preserving fingertip motion and contact. Across eight robot hands with four serial and four coupled-joint structures, driven by a glove and an optical tracker, our method achieves flexion correlations of $0.88$ and $0.91$, compared with $0.47$ and $0.58$ for fingertip-only mapping. Direct joint-angle transfer reduces the correlation by $0.14$ and loses one-third to one-half of the contact. The method preserves fingertip motion, contact, and continuity with one MLP pass per frame and runs live on a bimanual humanoid. 

---
# SERAM: Self-Evolving Runtime Anomaly Detection for LLM Agents 

**Authors**: ChengAo Shen, Wenchao Yu, Jingchao Ni, Wei Cheng, Yanchi Liu, Haifeng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.44287)  

**Abstract**: LLM agents execute interdependent steps, allowing local errors to propagate through subsequent actions. Runtime detectors must identify such errors from the observed trajectory prefix. Changing tasks, tools, and policies can introduce new failure patterns, while feedback on detection errors arrives only later and cannot be used by a static detector. We study adaptation from delayed feedback under three deployment requirements: uninterrupted detection, validated updates, and budgeted LLM inference, which caps the fraction of steps analyzed by the LLM. We propose SERAM, a self-evolving runtime detector that keeps its LLM frozen and couples an editable behavior graph with lightweight retrieval and scoring models. The graph encodes agent behaviors, transitions, and anomaly rules; the lightweight models handle most steps and escalate uncertain cases to LLM analysis within the budget. Given delayed labels, SERAM groups errors by retrieved behavior nodes, revises their rules or adds nodes, and retrains the lightweight models to incorporate the revised knowledge. Updates are prepared asynchronously and deployed only after passing predefined validation checks on held-out feedback. We evaluate under a streaming protocol that releases labels in batches so that updates affect only subsequent predictions, on StreamAD, a new benchmark with step-level labels and measured step timings. Across the full test stream, self-evolution improves average precision (AP) by 10.25% over the frozen counterpart. Self-evolution also reduces mean detection latency by 33% relative to the frozen counterpart. Overall, SERAM improves AP by 62% over the strongest baseline and is the only evaluated LLM-based detector whose mean latency is below the agents' mean step time. Code is available at this https URL. 

---
# Grokking on Interpolation Fibers: Kernel Tracking and Weight-Decay Clocks in Deep Nonlinear Networks 

**Authors**: Taeyoung Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.44264)  

**Abstract**: A neural network trained with weight decay can fit its training data early and generalize much later. This delay is known as grokking, and for deep nonlinear networks it is only partly understood. We study gradient flow with weight decay and derive an exact equation for the network function at every input. For homogeneous networks, the equation says that the function relaxes toward the kernel ridge predictor built from the current tangent kernel of the network. After the data are fitted, the test error therefore follows the error of this predictor, and it keeps falling only as long as the tangent kernel improves. We compute the relaxation rates at the end of training, the sample sizes at which the data leave no freedom in each layer, and bounds on the weight decay at which all weights collapse to zero. For analytic activations, finitely many samples determine every network that fits the data. For ReLU no finite number does, although the equation for the function remains valid along the nonsmooth flow. For modular addition, we solve the dynamics in closed form and prove that the tangent kernel ends up predicting the target. Experiments on small networks confirm the results. 

---
# Overview of the FinReason Cup 2026 Task 3: Financial Audit Verification 

**Authors**: Yan Wang, Zhuohan Xie, Yuechen Jiang, Lingfei Qian, Xueqing Peng, Yupeng Cao, Yankai Chen, Preslav Nakov  

**Link**: [PDF](https://arxiv.org/pdf/2612.44260)  

**Abstract**: Task 3 of the FinReason Cup 2026 evaluates financial audit verification: systems must recover a reported value from a full XBRL filing and compute the value implied by its relationships, without an explicit data-quality rule label. We constructed disjoint Development and Test sets of 680 cases each from FINAUDITING, splitting by company, and evaluated submissions with a frozen LLM judge that distinguishes structural, extraction and calculation errors. 23 teams submitted 79 accepted Test files; Polymanes and FinVeritas finished joint first at 97.79% accuracy. All teams scored lower on DQC_US_0015, whose correction is a sign flip once the rule is known, than on DQC_US_0126, by 8.02-48.51 percentage points. A direct audit found no extraction mismatch attributable to a power-of-ten rescaling or sign reversal. Across teams, DQC_US_0117 carried the score spread, making the benchmark's effective size far smaller than its nominal size. Deterministic re-scoring changed accuracy by at most 0.59 points but reversed the listing order of 4 of 5 equal-accuracy pairs, supporting joint placings. All 18 comparable teams scored below their Development best; the drop is an upper bound on the generalization gap because Development selects the best attempt and Test the last valid submission. Working Notes describe 17 systems, of which 16 use no language model at prediction time; this describes submitted approaches, not a controlled comparison of methods. We also document the repair of truncated inputs and a case-id defect that exposed rule labels. Negation patterns cannot distinguish exploitation of that defect from correct rule identification. The findings motivate broader discriminating rule coverage and clean cases alongside flagged inconsistencies. 

---
# TableOrder: Rethinking Cell Ordering for Table Understanding in Large Language Models 

**Authors**: Yujie Tian, Kun Zhang, Yuxuan Zhang, Qiuyu Li, Le Wu, Richang Hong  

**Link**: [PDF](https://arxiv.org/pdf/2612.44254)  

**Abstract**: Tables organize information through two-dimensional row-column structures, whereas large language models (LLMs) process one-dimensional token sequences. Existing table understanding methods typically linearize tables using predefined serialization strategies. However, direct full-table serialization may disperse structurally related cells and their headers across long sequences, while a single fixed cell order may fail to generalize across tables with diverse structures. We conduct controlled experiments with five representative ordering strategies across five table spatial reasoning tasks. Cell order substantially affects model performance. Different tasks exhibit distinct order preferences, and no single traversal order consistently performs best. Motivated by these findings, we propose TableOrder, a unified framework that preserves local table structures and constructs input-adaptive cell-order representations. Specifically, TableOrder first introduces Structure-Preserving Table Blocking (SPTB), which organizes long tables into header-aware local blocks, bringing structurally related cells and their corresponding headers into more explicit local contexts. Based on SPTB, TableOrder develops Sparse Order Fusion Attention (SOFA), a shared-and-routed order selection mechanism that adaptively combines multiple traversal orders to learn data-specific cell order patterns. In addition, TableOrder adopts a two-stage learning strategy that first builds a stable table-understanding prior with a fixed cell order and then activates SOFA for adaptive exploration. Experiments on four public datasets with three LLM backbones demonstrate the effectiveness of TableOrder over fixed serialization strategies across multiple table understanding tasks. With MiniCPM as the backbone, TableOrder achieves an average performance improvement of 4.02% across all evaluated datasets. 

---
# Can Human Adaptation Keep Pace with AI? A Dynamic Theory of Human--AI Substitution 

**Authors**: Bonny Banerjee, Simanti Bandyopadhyay, Shreya Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.44253)  

**Abstract**: As AI gets cheaper, when can humans keep or regain a task? Technology-gap models often specify how fast laggards catch up. Our innovation is to derive this speed endogenously from equilibrium investment in a human--AI contest for a task, where cost reductions last but incentives fade as either side pulls ahead. Our contribution to economics is to establish what static task assignment can and cannot reveal about whether automation lasts. With short-lived decision makers, the one-period assignment rule reveals a speed limit for AI progress per round: the largest cost disadvantage humans can overcome in one contest, provided the threshold is positive. At or below it, every incumbent keeps the task; at or above it, no displaced human recovers. Yet two tasks with identical one-period assignment rules, the same initial realized cost gap and the same AI progress can differ in retention above the limit and recovery below it. Below the limit, even without switching costs, one large improvement can displace humans for good, whereas the same improvement delivered in small steps would not. 

---
# RefineICL-2: Thinking in Two Spaces 

**Authors**: Tian Zhou, Beverly Jin, Linxiao Yang, Xue Wang, Wenwei Wang, Bingqing Peng, Mengni Ye, Jinjie Gu, Liang Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.44248)  

**Abstract**: A tabular foundation model can view the same feature in its original units or as a percentile. When these views disagree, which should it trust? When they agree and still fail, what did they miss? We introduce RefineICL-2, a general-purpose tabular foundation model for classification and regression. Its Thinking policy learns from the frozen model's errors on held-out training examples through recursive Fourier feature generation in two spaces. In prediction space, it learns how much to trust each view. In representation space, it changes how the model attends to labeled examples, enabling it to correct errors shared across views. We further introduce paired transfer to efficiently extend adaptation to large ensembles. Across TabArena and BeyondArena, RefineICL-2-Thinking outperforms all open-source baselines on three of four tasks. We release the complete Thinking policy and model weights, a first among the Thinking systems evaluated here. this https URL 

---
# The Spectral Shortcut Trap: Why End-to-End Latent Diffusion Lowers Loss but Hurts Generation 

**Authors**: Yigui Feng, Mingzhe Liu, Junhan Sun, Yaojie Shen, Zhengxian Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.44225)  

**Abstract**: Jointly training a variational autoencoder (VAE) with a latent diffusion model aims to adapt the latent space for generation, but passing denoising gradients directly into the encoder lowers training loss while hurting sample quality. On ImageNet-1k (256 x 256), flow-matching feedback into the SD-VAE encoder reduces the 400k-step loss of a SiT-B/2 generator by a factor of 7.2 (from 0.929 to 0.128) while raising FID-50K from 38.07 to 68.23. We show that this failure follows directly from the linear-Gaussian risk of flow matching. For Gaussian latents, the Bayes velocity risk equals pi/2 times the sum of the square roots of the channel eigenvalues, which is strictly Schur-concave at fixed trace and minimized when variance collapses onto a single channel. Although this quantity correlates positively with generation quality across frozen tokenizers, optimizing it through the encoder creates a spectral shortcut that collapses minor channels even at small gradient weights. To test whether joint feedback destroys visual information or distorts latent coordinates, we freeze each degraded VAE, map its latents to a reference spectrum via an exact affine bijection before generator training, and invert the map before decoding. With reconstruction and mutual information unchanged, channel recoloring removes 50.5%-81.6% of the DINOv2-L degradation on ImageNet-1k (58.5% of full-dose FID-50K) and 59.5%-61.1% across 4- and 16-channel VAEs on Imagenette, with anisotropic targets consistently outperforming whitening as predicted by a first-order error-allocation analysis. When channel covariance is held fixed during joint training, collapse shifts to 2D spatial high frequencies, accounting for part of the remaining degradation. 

---
# Improving Audio Grounding in Referring Audio-Visual Segmentation via Counterfactual Audio-Text Intervention 

**Authors**: Jun-Chuan Chiew, Ching-Chun Huang, Chien-Yi Wang, Yi-Hsuan Tsai, Wei-Chen Chiu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44220)  

**Abstract**: Referring Audio-Visual Segmentation (Ref-AVS) aims to segment object described by natural-language expressions in audio-visual scenes. A central challenge is audio grounding: even when expressions require acoustic evidence (e.g., the loudest sounding object), models may ignore audio by simply exploiting spurious visual-text correlations. To mitigate shortcut learning in Ref-AVS, we propose CATI, a data-centric counterfactual augmentation pipeline that re-pairs acoustic states with matched expressions via Counterfactual Audio-Text Intervention with three functional stages: isolating sound sources, intervening on acoustic attributes (e.g., volume), and recombining them with matched expressions to form counterfactual training samples. This process is designed to reduce reliance on spurious visual-text shortcuts by generating intervention-inspired training samples. To learn from the intervened data without sacrificing performance on standard tasks, we propose MISA, an audio-video MLLM-based segmentation framework. MISA aligns acoustic representations with language instructions, ensuring sensitivity to subtle acoustic cues in counterfactual scenarios while preserving robust multimodal behavior. To diagnose modality reliance, we introduce C-Ref-AVSBench, which splits test expressions into Audio-Centric, AV-Grounded, and Visual-Centric subsets. Experiments show that CATI and MISA consistently improve Audio-Centric performance, indicating more reliable use of the audio modality. Because a counterfactual pair requires several concurrent separable sources, the gains concentrate in the categories where such scenes are common, without degrading the other subsets. Project page: this https URL. 

---
# MemDist: Memory-Guided Self-Distillation for Recursive Agentic Post-Training 

**Authors**: Shengtao Zhang, Jiaqian Wang, Ruiwen Zhou, Haokai Zhang, Zimeng Chen, Junwei Liao, Wenjun Xiong, Haoting Shi, Albert Meng, Bingning Wang, Weinan Zhang, Jun Wang, Ying Wen, Muning Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.44208)  

**Abstract**: Training-free recursive self-improvement methods reuse external memory to improve performance, but remain bounded by the capabilities of the frozen model. Instead, agentic post-training updates model weights, typically through rejection-sampling fine-tuning or online reinforcement learning, yet its exploration remains unguided, and online updates are costly and often unstable. At the intersection of these two paradigms, recursive agentic post-training combines experience-guided exploration with iterative weight updates, but existing methods often rely on external experts, distill trajectories indiscriminately, and incur heavy training costs. To address these limitations, we propose MemDist, a Memory-guided Self-Distillation framework that internalizes the agent's own experience into its weights autonomously, selectively, and efficiently. In Discovery, the frozen parent model accumulates a memory bank and then serves as a memory-assisted teacher with retrieved memories. In Selection, we only retain advantage trajectories, i.e., teacher trajectories on tasks where the teacher outperforms the parent. In Distillation, retrieved memories are removed from these trajectories, and a memory-free student is trained on them via offline supervised fine-tuning and replaces the parent only if it passes validation. Theoretically, we show that the selection step favors higher returns among valid teacher trajectories and clarify when a memory-free student can surpass its memory-assisted teacher in the distillation step. MemDist consistently outperforms the strongest baseline by 7.9-9.9 percentage points in average test success rate on ALFWorld, WebShop, ScienceWorld, and AutomationBench with three Qwen3.5 models (9B, 27B, and 35B-A3B). Across the four benchmarks, it uses 50-74% fewer total GPU-hours than GRPO and 61-76% fewer than SEED, with larger aggregate savings at 27B than at 9B. 

---
# D$^2$Guide: Completion-Aware Agent-Relative Guidance for Cooperative Multi-Robot Search for Multiple Directional Transmitters 

**Authors**: Lyuzhou Ye, Thanh Dat Le, Heng Fan, Yan Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44202)  

**Abstract**: Cooperative search for directional transmitters is difficult because narrow beams and urban obstacles make received signal strength (RSS) measurements informative only in scattered regions. Transmitters continue to emit after discovery, so aggregate radio maps can draw agents back to sources they have already found. We propose D$^2$Guide, a framework that guides each agent toward likely locations of the remaining transmitters. A pretrained SymNet model estimates a shared localization belief from the team's RSS measurements. When an agent confirms a transmitter, the team suppresses predictions near the confirmation position. Each agent projects the remaining belief onto a Direction-Distance Disk (D$^2$), where angle encodes bearing and radius encodes distance. Soft weights emphasize each location for the agents closest to it. A shared reinforcement learning policy selects actions from these agent-specific observations. In urban simulations with four agents and oracle proximity confirmation, D$^2$Guide achieves 87.72% success across three training seeds, compared with 72.45% for proximal policy optimization (PPO) with the same training budget and the exact aggregate radio map. Mean episode length falls from 200.57 to 137.33 steps. In a matched comparison using one training seed, a uniformly weighted disk improves success and shortens searches relative to a resized belief map. Across three seeds, policies trained with soft weights save 12.47 steps on average over those trained with uniform weights, with no consistent gain in four-agent success. Suppression reduces revisits but can mask nearby unresolved sources. 

---
# Predicting Individual Decision-Making Via In-Context Learning 

**Authors**: Ruxi Gu, Yi-Long Lu, Hang Zhang, Yizhou Wang, Zilei Wang, Wei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44201)  

**Abstract**: Human decision-making encompasses a wide spectrum--from routine choices to high-stakes decision--often modeled as risky gambles with probabilistic payoffs. Empirical studies show that individuals' choices frequently diverge from the objective optimum, highlighting the importance of modeling subjective beliefs in risky decision-making. Existing psychological models are often limited by pre-defined functional forms, while machine learning approaches often focus on population-level predictions and struggle with individual-level generalization. Here, we introduce PsyPFN, a meta-learned model designed to predict individual risky decisions. By leveraging large-scale synthetic datasets to acquire diverse decision-making behaviors, PsyPFN constructs individual decision models via in-context learning. We demonstrate that PsyPFN achieves superior predictive accuracy for unseen individuals using only a small number of individuals' historical data. Notably, the model autonomously recovers behavioral signatures consistent with established empirical findings, thereby reconciling the robust predictive power of deep learning with the interpretability of cognitive modeling. 

---
# Variational Bayesian Inference with Multi-Aspect Neural Guidance for Speech Dereverberation 

**Authors**: Pengyu Wang, Bing Yang, Xiaofei Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.44178)  

**Abstract**: Reverberation is a major factor that degrades speech quality, intelligibility, and downstream automatic speech recognition (ASR) performance in indoor speech communication and indoor human-machine interaction systems. For speech dereverberation, this paper proposes VING, a variational Bayesian inference (VBI) approach with multi-aspect neural guidance. Specifically, a probabilistic signal model is formulated under the convolutive transfer function (CTF) approximation, and the clean speech signal is estimated in a maximum a posteriori (MAP) manner. Unlike existing methods, such as VINP, that mainly use a neural speech prior to guide VBI, VING employs a multi-task network to provide both the neural speech prior and a neural initialization for VBI. Such initialization brings the inference process closer to the target speech from the start, reducing the difficulty of solving the probabilistic signal model, improving performance, and accelerating convergence. Particularly, a reverberation-aware CTF-length adjustment strategy is proposed to allocate computational resources according to the reverberation level, ensuring sufficient modeling capacity for highly reverberant conditions while avoiding unnecessary computational cost. Experimental results demonstrate that the proposed method achieves superior overall speech quality, intelligibility, and ASR performance, outperforming existing methods in terms of PESQ, ESTOI, and WER. 

---
# SealSense: Spatially Supervised Seal Text Recognition with Constrained Entity Correction 

**Authors**: Fanwei Zhu, Chaosheng Zhu, Junhao Ji, Zulong Chen, Zhangfeng Huang, Zhibo Yang, Zhao Li, Hong Wen, Jianfeng Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.44173)  

**Abstract**: Enterprise document workflows often require exact recognition of the organization names inscribed on seals. However, irregular character layouts, degraded impressions, and overlapping document content make reliable seal-title recognition challenging. We present SealSense, a geometry-aware system for accurate and efficient seal-title recognition across heterogeneous seal appearances. SealSense introduces a geometry-aware synthesis pipeline that generates diverse training images with character-level geometric annotations. These annotations provide explicit spatial supervision for a lightweight Patch Attention mechanism that emphasizes title-bearing regions without requiring text localization or geometric rectification at inference. To further resolve orientation and character ambiguities, SealSense combines predictions across multiple image orientations and exploits organization-name knowledge through entity correction constrained by recognition confidence, edit distance, and glyph similarity. Extensive experiments on real-world and synthetic benchmarks demonstrate that SealSense outperforms the strongest baselines by at least 5 percentage points in exact-match accuracy while reducing character error rates by over 50%, with an average recognition latency below 220 ms per seal image on both benchmarks. SealSense has been deployed on Alibaba's intelligent business platform, where the human-reported recognition error rate decreased from 15.25% to 4.45%, representing a relative reduction of 70.8%. 

---
# EgoTUI: Egocentric Tactile Universal Interface from Human to Humanoid 

**Authors**: Junhang Wei, Wenjia Li, Chaofan Zhang, Ziming Dou, Wenkai Xie, Zhentao Fu, Xingyu Zhang, Shengxuan Fan, Ziyi Wang, Wenxuan Ma, Chao Xue, Xin Hu, Shuo Wang, Bibo Fei, Shaowei Cui  

**Link**: [PDF](https://arxiv.org/pdf/2612.44148)  

**Abstract**: Egocentric human video scales dexterous manipulation data collection yet lacks the high-dimensional tactile sensing needed for contact-rich tasks. Parallel-jaw grippers and bulky visuotactile sensors make data collection with bare hands unfeasible, whereas tactile gloves and exoskeletons provide only sparse or scalar tactile measurements while obscuring hand appearance. EgoTUI is an egocentric vision-tactile infrastructure designed to acquire high-dimensional tactile signals without compromising egocentric visual observation or human-robot hardware parity. EgoTUI centers on the Imprint Tactile Universal Interface (Imprint TUI) -- deployed within the Imprint FeelHub capture system -- paired with physics-grounded tactile modeling and a data processing platform (Imprint Workbench). Specifically, identical ImpTac tactile modules mount on human fingers (ImpTac-H) and robotic fingers (ImpTac-R) in a shared coordinate frame, eliminating cross-sensor heterogeneity. Leaving the palm and finger shafts uncovered preserves natural dexterity and bare-skin cues. A sensing model trained with motorized positioning stage calibration and finite-element-method (FEM) data augmentation maps raw tactile images to spatially resolved 3D displacement and contact force fields, along with resultant forces. Imprint Workbench converts raw FeelHub recordings into validated, de-identified multimodal datasets with semantic captions and 3D spatial annotations. For spatial perception, stereo geometry and simultaneous localization and mapping (SLAM) recover 3D hand poses in world coordinates under severe occlusion. The platform retains continuous vision-tactile streams through occlusion and exports 3D trajectories only when geometrically verified. 

---
# Large-Scale Circulation Precursor Pathways for the Prediction of the U.S. Springtime Mesoscale Convective Systems in a Data-Driven Model 

**Authors**: Bo Qin, Yi Deng, Zhenyu You, Shijin Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.44136)  

**Abstract**: Springtime mesoscale convective systems (MCSs) bring heavy rainfall and damaging winds to the central and eastern United States, yet their timing and location remain difficult to predict several days in advance. This study examines large-scale circulation precursors of MCSs and their dynamical origins. A two-stage data-driven model forecasts atmospheric evolution from seven days of reanalysis and maps predicted fields to MCS activity corridors. The daily corridor hit rate exceeds the adopted 50% benchmark through day 4 (54.8%), the longest lead evaluated. Input masking shows that circulation history adds predictive information beyond the initial state, highlighting the potential roles of trends, phase evolution, and persistence. Clustering circulation histories for successful day-4 forecasts reveals two distinct pathways that converge on a western trough and eastern ridge (WTER) over North America. In the maintenance pathway, synoptic eddy vorticity forcing helps sustain an existing WTER pattern favorable for MCS initiation. In the propagation pathway, downstream wave energy dispersion followed by enhanced local baroclinic conversion helps establish a similar pattern several days after initialization. These pathways are linked to transitions between high- and low-frequency eddy regimes over the North Pacific. Misses and false alarms show contrasting changes in moisture convergence and local ascent near the event time. Relative to reanalysis, forecasts underestimate the intensification of quasi-geostrophic ascent in misses and its decay at false-alarm locations. These findings clarify the sources and limitations of medium-range MCS predictability and provide a transferable forecast-centered framework for studying other high-impact mesoscale phenomena. 

---
# Does Representation Alignment Make Video Diffusion Models Understand Intuitive Physics Better? 

**Authors**: Tuhin Subhra De, Ayub Nur  

**Link**: [PDF](https://arxiv.org/pdf/2612.44044)  

**Abstract**: Video diffusion models produce realistic clips that still violate basic physics. VideoREPA addresses this by aligning the token-relation structure of an intermediate CogVideoX layer with a frozen VideoMAEv2 encoder, and reports more physically plausible generations. We ask whether this alignment also affects what the model represents, potentially making intuitive-physics information more linearly decodable from the diffusion transformer's activations. Probing a diffusion model on real videos first requires placing each video at a noise level. We find that adding random Gaussian noise lands an order of magnitude farther from the model's trajectory than inversion, and introduces a slight dependence on the noise seed. We compare it with four inversion schemes and adopt the best one for our experiments, although forward noising remains a much cheaper alternative with similar probe performance. We then train linear probes on CogVideoX, VideoREPA, VideoMAEv2 and V-JEPA using two challenging benchmarks, IntPhys 2 and Physion++. On IntPhys 2, all models carry a weak physics signal, and alignment leaves it essentially unchanged. VideoMAEv2, VideoREPA's own teacher, reaches an AUROC of 0.68 against 0.61 - 0.63 for the diffusion transformers, yet this advantage does not transfer through alignment. On Physion++, all models remain close to chance. 

---
# Evolutionary Red Teaming of Open-Weight Chat Models: Effects of the Judge, Query Budget, Prompt Format and Repeated Sampling 

**Authors**: Kamrul Hasan, Joyce Malicha  

**Link**: [PDF](https://arxiv.org/pdf/2612.44038)  

**Abstract**: The reported success of automated jailbreak attacks depends on choices that are rarely held fixed: the judge, the query budget, the prompt format, and the number of samples drawn. Our earlier study of four open-weight 7B chat models found that a black-box evolutionary attack matched a reduced-step variant of the white-box GCG attack (47.0% success each, against 33.5% for static prompts). We test how far that conclusion holds. The original table reproduces exactly at its seed, and both attacks beat static prompting at two further seeds. Three judges that took no part in the search confirm the evolutionary attack's gain over static prompting (10.0 to 13.5 points), but its success rate ranges from 22.5% to 59.0% depending on the judge. Resampling the static prompt three times matches the full search of up to 61 queries under the original criterion, though not under the held-out judges. Re-querying 1,800 final prompts ten times each leaves average rates nearly unchanged, yet a prompt counted as a jailbreak works again on only 63-74% of tries under that criterion, and ten tries instead of one add 29 to 36 points. The aggregate tie between the two attacks averages opposite results: the evolutionary attack leads by 21 points on Gemma and trails by 21 on Vicuna. In a preliminary ablation at a single seed, each model's chat template breaks the tie: static and evolutionary success fall to 7.5% and 25.0% while GCG holds at 45.0%. We conclude that an attack success rate is interpretable only with its judge, prompt format, query budget and number of tries, and that results should be reported per model. 

---
# Science Intelligence Index: Measuring How AI Agents Discover, Test, and Improve Scientific Programs 

**Authors**: Hejia Geng, Zesen Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44011)  

**Abstract**: Can language model agents discover patterns through their own experiments and turn them into programs that work on unseen data, without human guidance during a run? The Science Intelligence Index (SII) compares ten agents on 124 scientific and engineering tasks across 39 fields. Agents can test programs on practice data for up to four hours. We independently scored 25,886 intermediate versions and 1,240 final submissions on sealed data. Across 360 ideas identified by comparing runs, the largest gap in adoption between the top and bottom three agents arose when the task gave no hint of the idea (48 percentage points). Even among ideas the agents tried, the top three implemented 80% in full and the bottom three 46%. Some useful patterns reflected how the data were made. Removing 17 tasks flagged for such patterns reduced the 20-point lead of GPT 6.3 Astra over Claude Opus 5.6 to a near tie. These results show how the design of an experiment and the way an agent implements its findings can matter even when two agents notice the same pattern. 

---
# Memory Self-Play: Self-Evolving Memory Agents That Learn from Raw Conversations Alone 

**Authors**: Ahmed Bahloul, Sikuan Yan, Yilun Liu, Zhengxi Lu, Yuqicheng Zhu, Boliang Liu, Yujun Wang, Zefeng Wang, Yanchen Liu, Volker Tresp, Yunpu Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.43997)  

**Abstract**: Memory is becoming a core capability of LLM agents: it enables LLM agents to record and recall past events and conversation details across many sessions that may span days, months, or years. Training models to manage such memory well remains a central challenge. Existing methods train with downstream question-answer (QA) pairs, which are typically annotated by humans or generated by a stronger teacher model, making them costly to scale. We introduce Memory Self-Play (MemSP), which instead trains a self-evolving memory agent from raw multi-session conversations alone. To learn from raw conversations, one language model plays three roles: the writer manages a token-budgeted memory, the proposer reads the conversation and poses questions about it, and the solver answers these questions using only the memory curated by the writer. The three roles are trained jointly with reinforcement learning and rewarded by their effect on one another, so they co-evolve and push the agent's own frontier without external supervision. Experiments show that MemSP substantially improves memory agents across model sizes and families and transfers to benchmarks unseen during training. 

---
# Miqro: Mid-Query Re-Optimization of LLM Semantic Filters over Shared Oracle Labels 

**Authors**: Kyoungmin Kim, Eunjae Jung, Martin Catheland, Elif Balcioglu, Zhengle Wang, Chunwei Liu, Anastasia Ailamaki  

**Link**: [PDF](https://arxiv.org/pdf/2612.43986)  

**Abstract**: A semantic filter returns the documents of a corpus that satisfy a natural-language predicate. Calling a large language model (LLM) on every document gives the answer the user wants but is costly. Existing methods therefore answer most documents with a proxy, a cheaper component that answers in the LLM's place -- a vote over document clusters, a pre-built relevance model, or a model trained for the query -- and call the LLM only on the rest, subject to an accuracy target. Each method fixes one kind of proxy before the run and labels its own sample of documents with the LLM for that proxy. We present Miqro, a semantic filter that combines the three kinds of proxy in one plan and rests on two rules. First, a label is bought from the LLM once and serves every proxy that may answer the labeled document, and a score computed for one proxy becomes an input of the next. Second, a step, such as buying more labels or running another proxy, is taken only if its predicted end-to-end cost is lower than the known cost of stopping now. When the plan stops, the cluster proxy answers only the set of clusters that leaves the fewest documents for the LLM. On six corpora of 10K to 100K documents at a 90% accuracy target, Miqro is 1.4-2.4x faster end to end than the best baseline on each corpus and faster than the fastest baseline on 14 to 16 of the 20 queries of each corpus. It meets the target on 118 of 120 queries, against 117 to 120 for the baselines, one of which has a statistical guarantee (117). 

---
# Reconfiguring Scientific Work with AI Agents: A Team Case Study 

**Authors**: Lev Tankelevitch, Siân Lindley  

**Link**: [PDF](https://arxiv.org/pdf/2612.43932)  

**Abstract**: Scientific work increasingly incorporates AI agents acting directly on project files, code, and domain tools, yet little is known about how research teams integrate them into collaborative practice. We present a qualitative case study of an interdisciplinary empirical science team adopting AI agents across its workflows, combining interviews, observed collaborative working sessions, and human-AI conversation logs. Living specifications and a shared context repository grounded agents in evolving intent and local knowledge across planning, analysis, interpretation, and writing---reducing fragmentation, enabling domain scientists to execute computational analyses previously requiring specialists, and shifting the computational specialist's effort toward evaluation. Yet agents reconfigured rather than automated away human work: these new capabilities created verification demands at expertise boundaries, low-friction branching interaction required active attention and orientation, and while collaborative sessions aligned the team, shared context did not sustain collective awareness or cross-disciplinary handoffs. We outline design implications for making agent-assisted team science valid, manageable, and collaborative. 

---
# Vibe-Attention: A Silicon-Validated 28 nm Attention Chip Designed and Taped Out with AI Agents in Three Days 

**Authors**: Zhishuai Zhang, Zengchun Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.43926)  

**Abstract**: This paper presents Vibe-Attention, an accelerator that computes one complete INT8 attention head, a building block of large language models. AI coding agents led the design under the supervision of two designers, from specification to tape-out in three days. The agents wrote the reference model, RTL and testbench, and carried out synthesis, placement and routing. Fabricated in 28 nm CMOS, the chip occupies a core area of 0.31 mm^2 and runs at up to 390 MHz at 0.95 V. Measurement results on an agent-designed test board match the reference model bit for bit on all 458,752 values from 14 input sets. A newer agent produced a redesign with the same arithmetic, SRAM and synthesized logic area that in simulation matches the silicon results, improves multiplier utilization from 28.3% to 98.5% and computes a head 13.91x faster at equal clock frequency. The RTL, reference model and recorded chip outputs are public. 

---
# How Long Is Long-Horizon? What the Label Tells Us About Task Length for LLM Agents 

**Authors**: Zihan Chen, Di Mu  

**Link**: [PDF](https://arxiv.org/pdf/2612.43913)  

**Abstract**: "Long-horizon" is a common label in research on LLM agents, AI agents built on large language models. In the second half of 2026, 10.3% of arXiv papers on such systems with "agent" in the title use it in the title or abstract. Papers on long-horizon agents do not agree on what it means. As a question of validity, which inferences about task length does the label support? This audit of agent evaluation codes the full texts of 1,295 papers: all 915 screened computer-science papers of 2025 and 2026 with the label in the title, and three comparison groups, among them papers on AI agents without it in title or abstract. Each recorded length is tied to a verbatim passage that a program checks. Steps a task requires and steps a system took are counted apart. Of the title papers, 660 evaluate multi-step task execution, and 369 allow a typical count of steps, with a median of 30 and a middle 90% from 4.5 to 701. The label supports a ranking. Among agent papers with a count, a paper with the label in its title has the larger count than one without it in 76% of pairings, and in 81% within the same setting and half-year. Above the low end of the scale, it does not support a level. 83% of labelled papers reach ten steps, against 39% of unlabelled ones; only 21% and 11% reach 100. Standards for "long" are local. 6% of the papers give a numeric cutoff; in steps these run from 6 to 1,000 and follow each paper's own tasks. Some agent benchmarks hold long-horizon tasks in one paper and are the short contrast in another. Where papers print whole-task success by task length, the strongest baseline does worse on the longest tasks than on the shortest in 29 of 32 papers. A title with the label ranks a paper's tasks; it does not measure them. We propose a horizon statement that says what is called long and relative to what, and reports required length, observed effort and limits separately. 

---
# HyperCLOVA X Omni: Orchestrating Helpful and Reliable Agents for Real-World Services 

**Authors**: NAVER CLOUD HyperCLOVA X Team  

**Link**: [PDF](https://arxiv.org/pdf/2612.43893)  

**Abstract**: We present HyperCLOVA X Omni, a multimodal model built to work as an agent on real services. It takes text, images, video, and audio and responds with text and tool calls, and it is designed to be useful, affordable, and controllable. On K-OnlineWebArena, our internal benchmark of 692 tasks on 24 live Korean websites, it completes 88.3% from screenshots alone, within 3.9 points of the best commercial API model we compare. Its mixture-of-experts language model and its use of the screen instead of the page text keep one task at 0.46 US cents at the GPU rental price, the lowest of six models and about one twentieth of the best model's cost. Against open models of a similar class, it scores highest on seven of eight Korean vision-language, three of four Korean text, and six of ten tool-use benchmarks. An agent on services that other people share must also keep to the line its operator sets. Our companion benchmark shows that a policy in the prompt is not enough for any of ten models, so we build this control into the model and its harness together. The same harness lets it work as the head of a team that splits a task, directs workers on one or more levels, and merges their reports, from long-video summarization to multi-drone search. A compact model, HyperCLOVA X Omni Edge, works under it and leads small open models on spatial and embodied perception; its variant HyperCLOVA X Omni Decisions returns a decision without writing text. Building it also taught us what scores do not show: the ability to use examples in context has to be trained, long inputs are better searched than read, and once a model can ground, grounding benchmarks stop telling how well it completes tasks. Our training optimizations are contributed upstream to open-source code, and ten of the benchmarks are from our group. HyperCLOVA X Omni will be available in NAVER services and across the businesses of NAVER CLOUD. 

---
# DopplerJEPA: Doppler-Informed Joint-Embedding Predictive Architecture for mmWave-Based Human Pose Estimation 

**Authors**: Hoang Hai Pham, Shuntian Zheng, Jiaqi Li, Xiaoman Lu, Shuyan Zhang, Sai Gu, Hesheng Wang, Yu Guan  

**Link**: [PDF](https://arxiv.org/pdf/2612.43888)  

**Abstract**: Millimetre-wave (mmWave) radar offers a promising alternative to cameras for privacy-preserving human sensing, yet accurate 3D human pose estimation remains heavily dependent on costly annotations. We introduce DopplerJEPA, a self-supervised framework that learns radar representations through latent prediction rather than reconstructing noisy radar measurements. Our approach combines Doppler-preserving tokenization with spatial and Doppler prediction tasks to capture spatial structure and motion information. We further introduce Doppler-surprise-guided attention, which uses discrepancies between observed Doppler spectra and predictions from magnitude-only observations as a soft, label-free prior to emphasize potentially informative regions. To support scalable pretraining, we develop a lightweight skeleton-based radar simulator that preserves spatial and Doppler characteristics without detailed human surface modelling, achieving comparable downstream performance to full-mesh simulation at substantially lower cost. Experiments on HuPR, mmRadPose, and RT-Pose demonstrate that DopplerJEPA, combined with our lightweight simulation pipeline, achieves lower joint position errors than strong supervised baselines, particularly under limited supervision. 

---
# Certified Agentic Integrity: Bounding How Far Misbehaving Agents Can Steer an LLM Team 

**Authors**: Murat Bilgehan Ertan, Xiaochen Zhu, Marten van Dijk, Srinivas Devadas  

**Link**: [PDF](https://arxiv.org/pdf/2612.43875)  

**Abstract**: In a team of large language model (LLM) agents, one misbehaving agent, whether hijacked, prompt-injected, misaligned or faulty, can steer the others through its messages to a wrong answer or a harmful action. Most defenses try to detect a misbehaving agent but prove no limit on its influence. We ask whether collaborating agents, each holding facts the others need, can still bound a misbehaving agent's influence. We define certified agentic integrity (CAI), a guarantee that bounds how far any k misbehaving agents can change the probability of anything the other agents see and do, and prove that no CAI certificate exists when one agent's messages always reach another agent directly. Our protocol, the CAI billboard, therefore routes agents' claims, such as answers or facts, through a trusted moderator that posts a claim on a billboard, read by every agent, only when the number of agents proposing it plus Gaussian noise clears a threshold. Facts that many agents propose thus post, while one agent's wrong claim almost never does. We prove an end-to-end certificate against any k colluding, adaptive misbehaving agents. We evaluate Qwen3.5-9B, Gemma-3-27B and DeepSeek-V4-Flash on MultiAgentDojo's teams of tool-calling agents and on ConcurrentQA and HiddenBench. We show that one misbehaving agent lowers the fraction of tasks that MultiAgentDojo's team completes from at least 0.673 to at most 0.062. Meanwhile, under the CAI billboard, the same misbehaving agent changes the fraction of tasks completed by at most 0.007. Hence our results show that one misbehaving agent can make a team without a certificate fail catastrophically, while the CAI billboard withstands it and still lets the agents collaborate. 

---
# MedMAP: A Medically Grounded Multi-Modal Benchmark for Modality-Asymmetric Privacy 

**Authors**: Kaushik Ningappa Doddamani, Karthick Krishna Mahendran, Janardhan Kulkarni, Abhradeep Guha Thakurta, Saurav Prakash, Krishna Pillutla  

**Link**: [PDF](https://arxiv.org/pdf/2612.43870)  

**Abstract**: Multi-modal data is increasingly used in high-stakes domains such as healthcare, where different modalities often exhibit unequal privacy sensitivity. For example, clinical text reports or patient attributes may require stronger privacy protection than imaging data, while also containing highly informative signals for downstream prediction tasks. We study this setting of modality-asymmetric privacy, where only a subset of modalities is endowed with strong differential privacy (DP) guarantees. We introduce MedMAP, a medically grounded benchmark for modality-asymmetric privacy comprising multi-modal healthcare datasets (MIMIC-CXR, ABIDE, and PAD-UFES-20) spanning diverse modalities, prediction tasks, and subpopulations. MedMAP standardizes protected modalities, privacy units, baselines, and evaluation protocols, enabling reproducible evaluation of privacy-utility tradeoffs in this setting.
We find that the added utility of the protected modality varies substantially, yielding large gains for ABIDE and PAD, but modest gains for MIMIC. Under formal privacy protection, how much of this additional utility is retained depends strongly on the task and privacy budget. None of the mechanisms we tested are uniformly dominant, and aggregate privacy-utility trends need not hold across heterogeneous subpopulations. These results show that conclusions about modality-specific privacy depend materially on the task, the predictive value of the protected modality, privacy budget, and subpopulations, motivating standardized evaluation across these conditions. 

---
# Venice: Universal Spectral Rate-Distortion Quantization Framework for Vector Search 

**Authors**: Thomas Vecchiato, Jiří Iša, Rastislav Lenhardt  

**Link**: [PDF](https://arxiv.org/pdf/2612.43859)  

**Abstract**: High-dimensional vector embeddings impose severe memory and latency constraints in large-scale maximum inner product search. Vector quantization has emerged as the standard compression paradigm, where existing state-of-the-art methods perform effectively under classical assumptions of uncorrelated dimensions and isotropic energy distributions. Most real-world embeddings, however, exhibit a different geometry characterized by coordinate cross-correlations and anisotropic spectral decay, which we prove randomized Hadamard transforms redistribute rather than remove. To harness the benefits of non-uniform bit budgets, remove these cross-correlations, and correct inner product distortion, we present Venice, a universal spectral framework that wraps arbitrary base quantizers as plug-and-play black boxes. Grounded in Shannon rate-distortion theory, Venice transforms anisotropic embeddings into decoupled sub-vectors of uniform sensitivity through closed-form spectral decorrelation, water-filling rate allocation, and sensitivity equalization. This establishes the geometry downstream codecs were designed for, while norm restoration corrects the shrinkage of their output. We not only mathematically prove the foundational properties of Venice, but also empirically validate its benefits across five benchmarks, wrapping six codecs of diverse nature. Across 4-, 2-, and 1-bit regimes, Venice consistently improves both training-free and learned codecs on anisotropic spectra, cutting recall loss by up to 93% and rescuing ultra-low-bit quantizers from performance collapse. 

---
# Weight-Generative Distillation for Efficient Semantic Filtering 

**Authors**: Zijie Zhao, Ryan Marcus  

**Link**: [PDF](https://arxiv.org/pdf/2612.43837)  

**Abstract**: Next-generation DBMSes must have the ability to process natural language semantic predicates. However, existing techniques that either evaluate an LLM on each tuple or distill a proxy model from a subset of labeled data must still pay for expensive LLM inference. We propose Weight-Generative Distillation (WGD): We train a single hypernetwork that maps natural language predicates directly to lightweight classifiers. At query time, a single forward pass of the hypernetwork generates a low-cost classifier that scans the entire collection and outputs the predictions, without requiring labeled examples or parameter updates. We evaluate WGD on 80 predicates across four corpora with an average of 11,772 documents each. WGD achieves classification accuracy comparable to that of the Transformer-based cross-encoder (87.13% vs. 87.93%) while delivering orders of magnitude higher throughput. Specifically, WGD scans 117.84M document tokens/s on an NVIDIA RTX A6000 and 28.90M on an AMD Ryzen 7 9700X, corresponding to 5,716x and 51,384x the throughput of the cross-encoder, respectively. 

---
# OWL Consistency Checking with Logical Neural Networks 

**Authors**: Luis Vincent Niederberger, Ansgar Scherp  

**Link**: [PDF](https://arxiv.org/pdf/2612.43827)  

**Abstract**: The Web Ontology Language (OWL) is a Semantic Web language that serves as a framework for Semantic Reasoning. One of the challenges when working with OWL is ontology consistency verification. In this paper, we review ontology consistency verification in conjunction with Logical Neural Networks (LNNs) and other selected neuro-symbolic approaches to analyse whether they are suited to consistency verification. Neuro-symbolic approaches combine the strengths of traditional neural networks with logical reasoning capabilities. They utilise a framework that allows for both learning from data and symbolic logic. We experiment with the NCBO BioPortal dataset and pipeline introduced in GLaMoR. In addition, we modify a synthetic dataset, namely LUBM, following the GLaMoR pipeline. The results show that LNNs are much more efficient than established baselines (SVM, Logistic Regression, Language Models) for ontology consistency verification. On the LUBM100 dataset, neuro-symbolic models perform much better and even match or outperform GLaMoR or ModernBERT. The LNNs generally do not outperform the standard baseline metrics in terms of accuracy and precision on the NCBO BioPortal. However, the strong speed-up to training and inference time makes LNNs viable for reasoning on systems where time and computational resources are rather restricted. 

---
# BlenderWorks: Can Multimodal Agents Do Real Work in Blender? 

**Authors**: Tianfei Ren, Minhao Jing, Haodong Li, Yiran Zhu, Zhen Fang, Bo Zhao, Xiuyang Wu, Chenxi Sun, Hai Huang, Yan Feng, Hengyi Wang, Xinge Peng, Yongxuan Lv, Ruibing Wang, Yuzhu Wang, Yao Zhang, Lin Chen, Zehui Chen, Jie Huang, Feng Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.43824)  

**Abstract**: Multimodal coding agents can already generate plausible 3D assets and scenes in Blender, but whether they can handle real production work remains unclear. A working 3D project is far more than a convincing render: favorable camera angles can hide geometric errors, non-rigid motion, or unintended edits to intact components. We introduce BlenderWorks, a benchmark grounded in real engineering practice for end-to-end 3D work in Blender. Comprising 67 tasks curated from measured drawings, technical manuals, and patents, it spans three core workflows: from-scratch construction (Build), procedural and driven animation (Animate), and scene diagnosis and repair (Revise). To verify open-ended scenes with exact 3D precision, we propose a two-stage Bind-then-Probe protocol: a Bind stage maps custom-named objects and hierarchies to semantic parts; a Probe stage then runs 505 executable checks on 3D geometry, kinematics, baseline preservation, and orthographic form. Benchmarking 8 frontier models shows that GPT-6.2 Sol leads at 81.4%, followed by GPT-6.1 Sol (79.6%) and Kimi K3.1 Pro (71.5%). However, even the strongest models solve fewer than half of the tasks completely (49.3%), struggling with cross-view 3D coherence, rigid-body motion, and non-destructive editing. By separating plausible visuals from working deliverables, BlenderWorks offers a diagnostic testbed for reliable 3D engineering. 

---
# How Does Communication Fail in Distributed Runtime Agent Coordination? 

**Authors**: Xisen Wang, Zijian Liu, Yaqi Zhao, Yu Chen, Yi Li, Yusen Zhang, Haonan Wang, Eugene Wu, Jindong Gu  

**Link**: [PDF](https://arxiv.org/pdf/2612.43804)  

**Abstract**: Recently, a growing number of multi-agent systems (MAS) work without a central orchestrator: the agents divide the work among themselves while they run. We refer to this setting as distributed runtime agent coordination (DRAC). In DRAC, agents coordinate through messages: they exchange ideas, divide work, verify each other, and discuss findings. However, these messages often go wrong: an update a teammate needs is never posted, arrives too late, is misread, or is not acted on. Existing studies of MAS failures do not examine this setting sufficiently. To fill this gap, we study how communication in DRAC fails. Specifically, we first formulate a DRAC team and build a failure taxonomy on top of this formulation. To observe real teams, we then build SharedNet, a simple DRAC framework that is modularised by design for controlled experiments. By running teams of two to thirty-two agents on research and coding tasks via SharedNet, we gather 845 annotated team runs (about 5,700 agent sessions) of how agents coordinate on realistic tasks. We report three findings. First, communication failure distribution depends on the team harness that connects the agents. Under our reference team harness, the most common failure is delivery failure, and most severe failures occur when the run is closed, where few failures can still be repaired. Second, as teams scale, communication failures get bigger, involving more messages and agents, while the ratio of messages involved in failures stays relatively flat. Third, communication failures relate to cost more than to performance, as most of them can be repaired later in the run (78% in research and 87% in coding). Additional case studies and a per-pattern analysis give a closer look at communication failures in DRAC and pave the way for scalable DRAC designs. 

---
# Do Physical World Models Get Interventions Right? Exact Counterfactual Tests in Fission and Fusion 

**Authors**: Bahumanya R G, Samrendra Roy, Kazuma Kobayashi, Syed Bahauddin Alam  

**Link**: [PDF](https://arxiv.org/pdf/2612.43794)  

**Abstract**: World models are often selected by forecast error on held-out trajectories, yet are used to predict what happens when actions change. We test that second ability directly. Two physical simulators, a fission-reactor model and the TORAX tokamak transport code, allow exact replay from any saved state, giving the true response to any completed intervention. Across up to ten model families, forecast error and relative intervention-effect error rank models identically for new sequences from the training distribution (Kendall $\tau_b=1.00$ on both simulators). For single-step, sustained and out-of-range interventions, agreement falls to $\tau_b=0.47$-$0.64$, and the lowest relative errors on sustained changes are 11% and 26%. Across scaling sweeps, median forecast error falls up to fourfold while median sustained-effect error changes by under 12%. Inside the training action box, model-guided search finds errors 22-139 times larger than random training programmes on stable neural models at equal simulator budgets, and an unsafeguarded planner breaks constraints on up to 40% of plans (15% for neural models). Using replay once more to certify the planner itself, by selecting a constraint margin and action range on calibration tasks, cuts combined violations (constraint breaks plus simulator failures) from 7.9% to 1.0% on the reactor and from 9.5% to 5.7% on TORAX (completed-plan constraint breaks below 1% on both, with about 5% TORAX failures), at similar median regret to action restriction alone, achieving a finite-sample 10% risk certificate in 80 of 85 model-seed runs. Code and results are released. 

---
# Ruler-SI: Noise-Calibrated Adaptive Validation for Agent Self-Improvement 

**Authors**: Ziming Li, Jiatan Huang, Xiaoguang Guo, Xiao-ming Wu, Zehong Wang, Yanfang Ye, Chuxu Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.43788)  

**Abstract**: Reliable evaluation is central to self-improving agents. However, evaluation noise makes it difficult to distinguish genuine improvements from random fluctuations. Existing validation strategies often rely on predefined acceptance criteria or fixed evaluation budgets. Yet evaluation noise varies widely across models and benchmarks. Even within the same setting, some candidates require far more evaluation tasks than others to reach a reliable decision. Motivated by these observations, we propose Ruler-SI, a plug-in validation framework that adaptively allocates evaluation budgets based on observed score differences and evaluation noise. Ruler-SI rejects unpromising candidates early and uses a learned gate to stop comparisons when further evaluation is unlikely to change the decision, reserving more budget for closer comparisons. Across four optimizers, four benchmarks, and two backbone models, Ruler-SI reduces evaluation tokens by 35% while achieving test-set gains comparable to those of native validation. At matched budgets, it retains more of the potential performance gains, outperforming fixed-budget evaluation by 21 percentage points and prior statistical tests by at least 31 percentage points. The project page is available at this https URL. 

---
# Next-Gen Car Manufacturing: Optimizing with Deep Reinforcement Learning and Digital Twins 

**Authors**: Timo P. Gros, Joschka Groß, Thilo Krüger, Verena Wolf  

**Link**: [PDF](https://arxiv.org/pdf/2612.43745)  

**Abstract**: The time efficiency of car manufacturing processes in the final assembly often hinges on the order in which cars move along the assembly line. Therefore, pre-planning an optimal order is a common solution. However, the manufacturing process's inherent stochasticity often forecloses this precomputed order. Thus, in reality, manufacturers often follow human-evaluable rule sets that enable production at the price of (great) disturbances within the production. To improve this kind of manufacturing process, we combine digital twin engineering and deep reinforcement learning (DRL) to optimize the car's production order. Beyond that, we show that following the manufacturer's rule set can hinder the learning process and a reward function based on a digital twin improves the production performance. 

---
# CacheAdapter: Accelerating Diffusion Transformers via Step-Level Feature Distillation 

**Authors**: Fengyuan Sun, Hui Chen, Ao Wang, Dandan Zheng, Jingdong Chen, Jungong Han, Guiguang Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.43732)  

**Abstract**: Diffusion Transformers (DiTs) show exceptional generation quality, but their inference latency limits practical deployment. While feature caching offers a training-free acceleration alternative, existing methods suffer from severe performance degradation due to discrepancies caused by feature reuse. In this paper, we observe that feature variations across consecutive denoising steps exhibit strong patterns. Leveraging this insight, we propose CacheAdapter, a lightweight framework that boosts baseline feature reuse by introducing a precise compensation term. Specifically, we train lightweight adapter modules via Step-Level Feature Distillation to capture the model's feature dynamics at skipped timesteps, explicitly mitigating reuse discrepancies. CacheAdapter is highly data- and compute-efficient: it trains on a small set of text prompts without requiring ground-truth images or videos, at a one-time cost of only a few GPU-hours per backbone and cache schedule. Experimental results show that CacheAdapter significantly enhances various state-of-the-art cache baselines with negligible overhead. For instance, it achieves a 5.82$\times$ acceleration on FLUX.1-dev (12B) and elevates the GenEval score from 61.4 to 64.8, while incurring a mere 0.3\% inference overhead. 

---
# FreqGen: Online Continual EEG Decoding with Frequency Guided Generative Replay 

**Authors**: Rahma Aroua, Leila Ben Othman, Zhongling Ji, Tiehang Duan  

**Link**: [PDF](https://arxiv.org/pdf/2612.43729)  

**Abstract**: Brain computer interfaces based on motor-imagery EEG decoding require models to adapt continuously to new subjects without forgetting prior knowledge. Existing replay-based methods that store raw signal recordings raise data-retention concerns in clinical deployments and suffer from buffer dilution as the number of subjects grows. Generative-replay methods avoid storing raw samples but remain vulnerable to generator forgetting, i.e., the generative model itself forgets past subjects as new ones arrive. This paper introduces FreqGen, a framework for online continual EEG decoding that jointly addresses buffer dilution and generator forgetting. FreqGen encodes raw EEG trials into physiologically grounded band-covariance feature representations and synthesises replay data representative of past subjects using a class-conditional feature VAE, removing the need to store raw EEG recordings. A small buffer of real features complements the VAE. When no examples can be stored, self-replay limits the generator's forgetting of past subject distributions as the subject sequence grows. We evaluated FreqGen on the BCI-IV 2a and High-Gamma datasets under a subject-incremental Domain-IL scenario. With no examples stored, the generator alone reaches average accuracies of 50.82% and 59.26%, respectively, compared with at most 33.39% and 48.40% for EWC, LwF and ProNECL. When a buffer is allowed, at an equal number of stored feature vectors, FreqGen ranks first among the replay methods evaluated on both datasets. 

---
# Business Context Inference for Autonomous Cyber Defense 

**Authors**: Guy Haimovitz, Gal Engelberg, Leon Goldberg  

**Link**: [PDF](https://arxiv.org/pdf/2612.43714)  

**Abstract**: Autonomous cyber defense, in which systems assess and respond to threats with little human intervention, is now an explicit goal in enterprise security. Yet its challenge goes beyond speed and is rooted in an asymmetry: an attacker can afford trial and error until an attempt succeeds, while every defensive action carries a potential business cost. Autonomous offensive AI amplifies this advantage, so a defender must predict the business impact of an action before taking it. That prediction rests on what each asset is to the organization, which we define as its business context, expressed in two classes of ordinal criteria: business function and data criticality. Business context is an input that organizations declare, and in cloud environments its evidence is fragmented across inventory, activity events, security telemetry, and organizational knowledge, joined by relations no single source records. Inferring it poses two challenges: reconstructing relational evidence, and committing to an answer only when the evidence supports it. In this work, we present an agentic framework to infer the business context over a security brain, a substrate that unifies these dimensions and precomputes their relations. The framework is evaluated against an agent that has the same model, criterion definitions, and investigation budget but queries live cloud interfaces, on 1,411 expert-adjudicated labels from a production cloud organization. It answers 91.2% of labels correctly against 80.8% and is confidently wrong on 0.8% of answers against 3.2%. The gain concentrates where the deciding relation lies at depth, 91.0% against 59.0% on multi-hop paths, and narrows to 8.2 points where no relation is cited. The results support a context layer with precomputed relations as the basis for inferring the business context that autonomous defense requires. 

---
# Scaling Context in Blood Glucose Prediction with Multi-task Transformers and Unified Clinical Tokenization 

**Authors**: Knut J. Strommen, Maria Panagiotou, Lorenzo Brigato, Stavroula Mougiakakou  

**Link**: [PDF](https://arxiv.org/pdf/2612.43709)  

**Abstract**: Accurate blood glucose prediction is a key enabler of proactive diabetes self-management. Yet, most existing models are trained on limited datasets spanning only a few weeks and involving a small number of participants, which do not reflect the complexity of real-world data from people with diabetes (PwD). In this work, we introduce a novel tokenizer and multi-task objective designed for transformers to handle the heterogeneity and incompleteness of real-world, incomplete data across diverse populations of PwD, glycaemic profiles, and treatment regimens. Our tokenizer incorporates both short- and long-term contextual information through specialised token mechanisms, including historical glycaemic patterns and demographic or clinical features. We evaluated the model on several datasets, including crowd-sourced, long-duration data from continuous glucose monitors, and demonstrate that, when provided with sufficient context, it substantially outperforms relevant baselines in forecasting accuracy. In addition, we show strong performance under multivariate conditions and effective early warning capabilities for hypo- and hyperglycaemic events. Our results suggest that effectively leveraging longer context and multi-task learning increases the feasibility and practicality of model deployment in real-world settings. Our code is available at this https URL. 

---
# You Can't Read My Mind: Non-interactive Secure Autoregressive LLM Inference 

**Authors**: Jiahao Zhong, Xiangning Wang, Linru Zhang, Yongsen Zheng, Yujing Sun, Ziyao Liu, Huaxiong Wang, Kwok-Yan Lam  

**Link**: [PDF](https://arxiv.org/pdf/2612.43682)  

**Abstract**: Large Language Models (LLMs) excel at autoregressive generation but typically require server-side deployment, raising the risk of sensitive-data leakage. Fully Homomorphic Encryption (FHE) enables secure LLM inference directly over ciphertexts. However, autoregressive inference under FHE remains underexplored and faces challenges in both efficiency and generation quality. Token-by-token generation requires expensive vocabulary-wide operations, while approximate token selection over the vocabulary introduces semantic errors and unintended mixtures of token embeddings. These operations recur at every decoding step, making their computational costs and approximation errors a bottleneck to practical inference under FHE. To address these challenges, we propose TELEX, a non-interactive framework for secure autoregressive LLM inference. We introduce a novel inference flow: the server performs reasoning over ciphertexts, while a lightweight client model generates the answer locally using the returned reasoning latents. This design keeps vocabulary-dependent operations outside FHE evaluation. Fixed-length reasoning in encrypted latent space further reduces encrypted decoding from an average of 26.7 steps to 5 on GSM8K-Aug. To accelerate the decoding stage under FHE, we introduce a layout-compatible KV-cache decoding algorithm that efficiently reuses the prefill KV-cache without packing-format conversion. We implement TELEX as an end-to-end system that achieves near-lossless generation quality and substantial efficiency gains. TELEX achieves an $85.91\times$ per-step decoding speedup compared to MOAI. On a single H200 GPU, we report an amortized time of 49.9 seconds per query for the decoding stage and an end-to-end time of 14.8 minutes per query. TELEX is the first open-source system to support end-to-end, non-interactive autoregressive LLM inference under FHE. 

---
# Retail robots: ethical and political inquiries 

**Authors**: Giulio Mecacci, Madelaine Ley, Filippo Santoni de Sio  

**Link**: [PDF](https://arxiv.org/pdf/2612.43681)  

**Abstract**: In this paper we present an encompassing discussion on the emerging field of the ethics of retail robotics. We start by defining the field and argue that there is value in investigating it as a specific subfield of technology ethics. We then proceed by isolating a small number of encompassing societal values for which retail robotics bear considerable impact. Each of the following sections are then dedicated to one of these values, which we discuss with a relatively peculiar, twofold approach. For each value, a "narrower" and a "broader" perspective are provided. The "narrower" perspective engages with a systematic analysis of the ethical implications of the many different aspects of retail robotics, across the entire range of contexts that the field concerns, from production and storage facilities to shops. The "broader" perspective concerns political and cultural issues of power and economics, and considers retail robotics for its role in structuring and maintaining a certain worldview. We believe and defend the working hypothesis that both the "narrower" and the "broader" perspectives are crucial in different ways, and that stakeholders in the retail robotics field should engage with both. 

---
# IAU-Bench: A New Benchmark Towards Fine-Grained Industrial Anomaly Understanding with Multimodal Large Language Models 

**Authors**: Dongqing Liu, Mengshi Qi  

**Link**: [PDF](https://arxiv.org/pdf/2612.43678)  

**Abstract**: As industrial inspection moves toward flexible quality control, detecting abnormality alone is often insufficient. A useful inspection model should understand what is abnormal, where the evidence appears, and how the defect affects the inspected object, so that anomaly decisions are grounded in object-specific visual evidence. Existing industrial anomaly resources mainly support recognition/localization protocols or evaluation-only question answering, leaving understanding-oriented supervision and automatic evaluation misaligned. To bridge this gap, we introduce IAU-Bench, a new training-and-evaluation dataset for Industrial Anomaly Understanding. In this dataset, each example pairs a normal reference with a query image and asks a multiple-choice question about anomaly evidence, object context, or defect implications. In total, IAU-Bench contains 91,308 questions over 111 object categories and 362 defect categories, with answer labels and four-stage inspection traces. Based on IAU-Bench, we post-train Qwen3-VL-8B-Instruct into Anomaly-IAU-8B with supervised fine-tuning and rule-based Group Relative Policy Optimization (GRPO). Anomaly-IAU reaches 90.2/67.2 accuracy/BERTScore-F1 on IAU-Bench and 84.20 average accuracy on MMAD, with gains concentrated on defect analysis, description, localization, and object-level reasoning. These results show that anomaly understanding supervision helps models move from defect detection to evidence-grounded industrial judgment and remains effective on an external benchmark. 

---
# From Favor to Influence: Reciprocity in LLM Decision-Making 

**Authors**: Angana Borah, Edward Ajayi, Rada Mihalcea  

**Link**: [PDF](https://arxiv.org/pdf/2612.43661)  

**Abstract**: Large Language Models (LLMs) are increasingly used in extended interactions and multiagent settings, where they exchange information, provide advice, and jointly make decisions. This raises the possibility that prior interaction history may bias later choices. We study reciprocity in LLMs, whether an agent preferentially favors an actor who previously provided an unrelated benefit. Across twelve models, we replicate a classic reciprocity paradigm from social science, with 8/12 models showing significant benefactor bias. We also investigate multi-agent settings and observe that benefited agent advice reduces correction by 14.3 pp and increases harmful switching by 8.2 pp on average among initially neutral agents. Finally, we measure the downstream impacts of reciprocity in consequential tasks such as safety, healthcare, and hiring settings, showing that it can steer decisions in both beneficial and harmful directions. We also open-source our code and website for future research. 

---
# Statistical Inference for Prompt-Dependent Pareto Ranking in Multi-Objective LLM Evaluation 

**Authors**: Xiuqi Han, Yuantong Li, Zhan Li, Peng Wu, Will Wei Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.43646)  

**Abstract**: Large language models (LLMs) are increasingly evaluated across competing objectives, such as helpfulness, accuracy, and conciseness. The trade-offs among these objectives can vary substantially across prompts, and sampling uncertainty can fundamentally alter which models appear Pareto-optimal. We develop a statistical framework for prompt-dependent Pareto ranking in multi-objective LLM evaluation from noisy, vector-valued pairwise comparisons. We introduce a prompt-dependent multivariate Bradley-Terry model that captures prompt heterogeneity and cross-objective dependence through Ising-type interactions. We show that these interactions can reverse the ordering of models implied by their latent abilities, motivating a ranking target based on prompt-specific average-win probabilities. Statistical inference for this target is challenging because the scores are nonlinear functions of the underlying parameters, and Pareto membership depends discontinuously on the signs of many correlated score differences. We establish the asymptotic distribution of the estimated score differences and construct simultaneous confidence intervals across all model pairs and objectives. Building on these results, we develop a Pareto certification procedure that classifies models as certified non-dominated, certified dominated, or unresolved. The procedure provides asymptotically valid inner and outer confidence sets for the prompt-specific Pareto frontier. An application to UltraFeedback reveals prompt-dependent trade-offs between helpfulness and conciseness and illustrates how uncertainty quantification distinguishes statistically supported Pareto-optimal models from those whose frontier membership remains uncertain. 

---
# CalIF: Semantic Steering for Prompt Injection Security with Probabilistic Guarantees 

**Authors**: Zedian Shao, Jehad Hussein, Teodora Baluta  

**Link**: [PDF](https://arxiv.org/pdf/2612.43636)  

**Abstract**: When following user instructions, large language models (LLMs) often process data from untrusted sources. Such data may contain attacker-injected instructions that manipulate LLMs into following only the attacker's this http URL threat, known as indirect prompt injection, is among the top security vulnerabilities for LLMs. Most existing defenses aim to distinguish injected instructions from benign data, but often struggle to generalize to unseen attacks or become overly restrictive with degraded utility on clean prompts.
In this paper, we instead estimate how far the LLM deviates from following the user's instruction at each generation step. To this end, we reconstruct the semantics of the instruction the LLM is currently following from its internals. Specifically, we learn a mapping from the LLM's internal states to a low-dimensional semantic space of instructions. We then measure the distance between the reconstruction and the representation of the user's instruction. Our defense, CalIF, detects potential injection when this distance exceeds a threshold. We calibrate this threshold on clean generations to control false positives. Upon detection, CalIF uses the same mapping to steer the LLM's internal states by moving the reconstructed representation toward the user's instruction before the next token is sampled. Under a semantic model of instruction following, we derive probabilistic bounds on attack success and utility degradation on clean inputs. Across six benchmarks and four model families, CalIF reduces attack success by $95\%$ and recovers $38.4\%$ utility on average under the state-of-the-art heuristic-based attack. Compared to $7$ existing defenses across $4$ attack methods, CalIF combines consistently low attack success rates, $0.03$ on average, with largely preserved utility on clean prompts. 

---
# Can Submitted Code Tell Whether Its Author Can Explain It? Scores, Similarity and AI Style in Two Programming Courses 

**Authors**: David Sarne, Shachar Sagi  

**Link**: [PDF](https://arxiv.org/pdf/2612.43630)  

**Abstract**: Working code has long been taken as evidence that its author understands it, and generative AI makes this assumption hard to rely on wherever take-home code is graded. We ask what submitted code can tell a teacher about how well its author can explain it. We studied two programming courses, one that permitted AI and one that forbade it. A large language model (LLM) questioned students in writing about specific lines of their own submissions, in nearly 600 examinations of almost 400 students. In neither course did a higher submission score go with a better explanation. Over the two courses together, the same was found below the score ceiling and when LLM judges from two providers scored every answer again. Automated tests, where they existed, did no better. The classic warning sign has also almost disappeared: in the course that permitted AI, the plagiarism detector that flagged one student in eight in 2021 found no near-copy in 2026. What remains are weaker signs. Code that resembled a classmate's code or an AI solution was explained less well, whoever scored the answers. So was code that reads as AI-generated, although this depended in part on the scorer. Yet such code received higher scores. Among submissions with good scores, weak explanations were more than twice as common for the most AI-styled code as for the least. Courses that want students to be able to explain their code should therefore ask them about it, whatever the policy on AI. Signs in the code can show a teacher where to look first, and the evidence about a student has to come from the student. 

---
# Which Memories Should a Dialogue Agent Use? Utility-Based Access to Long-Term Memory 

**Authors**: Anne Dedert, Frederic Kirstein, Terry Ruas, Bela Gipp  

**Link**: [PDF](https://arxiv.org/pdf/2612.43628)  

**Abstract**: Stateful dialogue agents can store the information needed for a request yet answer from stale or distracting memories. Memory access must therefore determine which stored information reaches the generator. Existing systems largely rely on embedding similarity, which captures topical relatedness but not whether a memory remains valid, matters to the user, or may harm the answer. We formulate access as a utility decision and introduce GATE, a training-free inference-time policy that scores candidate memories along three dimensions. Persistence estimates temporal validity, Benefit captures long-term user value, Cost penalizes situational mismatch as a proxy for potential inclusion harm. GATE ranks candidates by this utility and operates on candidate pools from existing memory stores. Across LoCoMo and LongMemEval, GATE improves a human-validated large language model judge score by 10.95 and 2.6 points over a same-store similarity baseline, particularly on questions that require temporal resolution or combining several memories. Applied to A-Mem's candidate pool, it improves the judge score by 16.4 points without retraining. Ablations show that the three terms address distinct failure modes and that Cost is necessary across the evaluated question types. These results establish memory access as a separate dimension of long-term memory quality, while its reliability remains dependent on the language model-based utility estimates. 

---
# Agentic Program Discovery with Local LLMs for Intermittent Spare-Part Demand Forecasting 

**Authors**: Rafet Sifa, Thiago Bell, Tobias Deußer, David Berghaus  

**Link**: [PDF](https://arxiv.org/pdf/2612.43594)  

**Abstract**: We investigate whether an LLM agent, running on local hardware, can write the forecasting rule for intermittent spare-part demand, where most items record no demand in most months. On three real-world collections, covering spare parts for Royal Air Force aircraft and two collections of automotive parts, the agent finds short, readable programs that are competitive with Croston-type smoothing, an intermittent state-space model, a Tweedie Gaussian process and a global neural forecaster, at a fraction of their computational cost. We also find a problem with the way forecasters are commonly compared on these collections. Recent work averages a root scaled error item by item and under that average the in-sample median, which has no fitted parameter, beats every fitted forecaster we ran, including our programs. We therefore report two alternative aggregations of the same error that avoid this problem. 

---
# Preserve the Target, Relax the Sharpness: Certified Compression for Scalable Instrumental Variable Partial Identification 

**Authors**: Irmaan Mirzanejad  

**Link**: [PDF](https://arxiv.org/pdf/2612.43569)  

**Abstract**: Computing sharp causal bounds can be expensive when an outcome takes many values. We ask when a smaller instrumental-variable model suffices to certify a decision about the original effect. Using classical barycentric randomization, we map every feasible latent law to a smaller law with the corresponding observed probabilities, the same treatment responses and the same designated causal mean. The compressed bounds can widen. Even arbitrarily small local changes to outcomes can turn a point-identified effect into an interval of unit width. Nested refinement lets an analyst stop as soon as the bounds settle a threshold question. The construction also preserves selected cross-world moments and transports simultaneous confidence regions on a fixed outcome grid. In a synthetic benchmark with 512 outcome values, retaining 32 gave a median paired speedup of $236\times$ relative to the fastest successful exact backend tested per run. In a separate threshold experiment, the median speedup was $3.20\times$ for mass-weighted refinement against exact methods allowed to stop early. We report where compression remains inconclusive and illustrate the cost of conservative bounds on job-training data. 

---
# Deep Learning: A Case-Based Handbook 

**Authors**: Zhuoran Zheng, Runci Bai  

**Link**: [PDF](https://arxiv.org/pdf/2612.43566)  

**Abstract**: This case-based handbook teaches deep learning problem-first, from a single training loop to agents, foundation models, and edge deployment. It spans thirteen parts and 159 chapters across two volumes. Volume I is the core path to building, training, and evaluating models: tensors, backbones, optimization, the training loop, losses, gradients, and supervision. Volume II groups advanced material by goal -- representation, metric, graph, and multimodal learning; generative, physical, and probabilistic models; efficient adaptation, compression, and serving; reinforcement learning, alignment, and foundation models; interpretability, robustness, and security; cloud-edge and federated deployment; causality, evaluation, and transfer; capstone cases; ethics and governance; and autonomous agents and self-improvement. Each chapter follows one shape: an opening scene, a one-sentence statement of the problem, why the method exists, how it works as mathematics plus minimal runnable PyTorch, explicit conditions under which it fails, a comparison table, and exercises. The thread running through all of it is three questions -- why does this mechanism exist, what does it assume, and when does it fail? -- so the reader can diagnose a broken run and know what to try next. A marked minimum core of about twenty chapters carries first-time readers to two complete training cases; the rest serves as reference. 

---
# FastLoop: Accelerating Inference of Looped Language Models 

**Authors**: David Berghaus, Rafet Sifa, Volkan Cevher, Arber Zela  

**Link**: [PDF](https://arxiv.org/pdf/2612.43564)  

**Abstract**: Looped language models reuse a block of layers several times per token, which lets a small model match the accuracy of larger ones with a smaller GPU memory footprint. Standard inference, however, runs a token's loops one after another, keeps a separate key-value cache for every loop and processes the prompt at full depth. We present FastLoop, a training-free inference library for looped models, with a CUDA engine and ports to this http URL and MLX. FastLoop runs the loops of consecutive tokens in parallel, keeps per-loop caches only for recent tokens and prefills the prompt with a single loop. The parallel decoder is exact: in exact arithmetic, it provably emits the same tokens as sequential decoding, for greedy decoding and top-p sampling alike. The two cache shortcuts are approximations, so we evaluate them on downstream tasks. On Dory1.0-4B, FastLoop decodes more than twice as fast as four-loop decoding at close to one-loop memory, with no significant accuracy loss on reasoning, instruction-following, long-context and agentic benchmarks. With FastLoop, Dory needs about as much memory as Qwen3.5-4B and matches Qwen3.5-9B on AIME 2025 and SWE-bench Verified. The parallel decoder also speeds up Ouro and Huginn. Code: this https URL 

---
# Large Language Model-Empowered Co-Evolutionary Model Merging for Neural Vehicle Routing Solvers 

**Authors**: Zikang Yu, Jiahai Wang, Jinbiao Chen, Zhanhong Fang, Junyi Luo, Yi Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.43551)  

**Abstract**: Neural Combinatorial Optimization (NCO) for multi-task Vehicle Routing Problems (VRPs) often struggles to balance specialization and generalization, as multi-task learning may sacrifice specialized capabilities due to negative transfer. While model merging offers a retraining-free alternative to synthesize a unified generalist from diverse experts, existing methods rely on fixed merging rules that are ill-suited to perturbation-sensitive NCO models and single-role populations that may lose task-specific capabilities. To address this, we propose Large Language Model (LLM)-Empowered Co-Evolutionary Model Merging (CEMM), a framework that co-evolves merging algorithms and source models. For algorithm evolution, CEMM uses LLMs to generate merging programs tailored to evolving NCO models and selects them according to their task-wise marginal contributions. For model evolution, CEMM uses task-wise NCO objectives to maintain a dual-role population, preserving specialized capabilities while continuously improving the generalist. Experiments on five representative VRP variants across two NCO backbones demonstrate that CEMM outperforms multi-task learning, model-merging baselines, and even several task-specific experts. When combined with ensemble inference, its performance can be further enhanced. Code is available at this https URL. 

---
# Quantum Heavy-Tailed Bandits: Improved Dimension Dependence and Lower Bounds 

**Authors**: Yulian Wu, Vincent Y. F. Tan, Xuchuang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.43546)  

**Abstract**: We study stochastic multi-armed and linear bandits with heavy-tailed rewards under quantum access. The learner chooses one action at a time and accesses a quantum procedure representing that action's reward distribution, which it can run forwards and backwards to estimate the expected reward. Assume that the reward $Y_a$ associated with each action $a$ satisfies $\mathbb{E}|Y_a|^{1+\alpha}\le 1$, where $\alpha\in(0,1]$. For $K$ arms and a budget of $T$ oracle queries, with $T$ at least a constant multiple of $K$, we achieve regret $\widetilde O\!\left(K^{2\alpha/(1+\alpha)}T^{(1-\alpha)/(1+\alpha)}\right)$ and prove a lower bound matching up to logarithmic factors. This improves the linear dependence on $K$ in Wu et al. (2023) whenever $\alpha<1$. For $d$-dimensional linear bandits with $T\ge d$, we obtain the same exponent in $T$, with dimension dependence $d^{1/2+\alpha/(1+\alpha)}$ for finite action sets and $d^{1/2+2\alpha/(1+\alpha)}$ for general compact action sets. The finite-action bound depends only logarithmically on the number of actions; the compact-action result assumes access to routines for experimental design and linear optimization. These results improve the quadratic dimension dependence of Wu et al. (2023) over their established range $\alpha\in[1/3,1]$ and extend regret guarantees to the full range $\alpha\in(0,1]$. The improvements come from jointly allocating estimation queries across actions and reconstructing linear rewards from a small set of representative actions. We also establish worst-case lower bounds for linear bandits and extend the analysis to bounded central moments. Numerical simulations illustrate the theoretical trade-offs. 

---
# Learning to sample: generative models for complex statistical physics systems 

**Authors**: Luca Maria Del Bono  

**Link**: [PDF](https://arxiv.org/pdf/2612.43498)  

**Abstract**: Numerical sampling is a central tool in statistical mechanics, but its computational cost can become prohibitive in the presence of rough energy landscapes. Generative machine learning can complement classical Monte Carlo methods by enabling global proposals that accelerate the exploration of configuration space. This thesis analyzes the application of generative models to sampling and optimization in statistical mechanics from both analytical and numerical perspectives. First, diffusion models are studied in the large-$n$ Gaussian limit of the $O(n)$ model, where the exact score and training dynamics can be derived explicitly. This analysis shows how a form of critical slowing down can arise in the training of neural networks and how suitable architectural choices can mitigate it. The thesis then considers the setting in which equilibrium samples are not available in advance, studying the global annealing procedure (also termed sequential tempering), in which generative models are progressively retrained along an annealing schedule and used to propose global Monte Carlo moves. The procedure is first analyzed for the Curie-Weiss model using a shallow autoregressive architecture, showing that, once the finite training time of the network is taken into account, local moves become essential. These insights are then tested on the NP-hard problem of optimizing three-dimensional Edwards-Anderson spin glasses, where global annealing outperforms simulated annealing at different system sizes, and population annealing on larger system sizes, in terms of wall-clock time. Finally, the thesis introduces the nearest-neighbors neural network architecture, a sparse autoregressive model that exploits the locality of physical interactions. It correctly reproduces the observables of interest while keeping a clear connection between the number of layers and the correlation length of the system. 

---
# 0xReviewer: Invocation-Grounded Review of Claim Execution Mismatch 

**Authors**: Yu Zhou, Xinyuan Dou, Wei Pang, Junhao Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.43479)  

**Abstract**: A software submission can be credited for a dependency it never runs. Pitches name machine learning models or software development kits, but repositories may contain dead imports, hardcoded outputs replacing calls or no corresponding code. We call this failure claim execution mismatch (CEM). Text and repository judges score quality rather than invocation, while reproducibility checkers test reported results. We present 0xReviewer, an agent for claim-to-invocation verification. Static mismatch verdicts require a uniquely resolved, fully inspected target code region. On 144 claims from three code benchmarks with supplied dependencies and anchors, 0xReviewer reaches 0.970 macro-F1 with zero false mismatches. These decisions use static evidence, not observed invocations. Deterministic adapters assign reference labels, committed by hash before scoring. A packaged call-graph checker detects every mismatch but flags 61.1% of non-mismatch claims. On 101 claims from real competitive submissions with adjudicated human labels, 0xReviewer has the lowest observed false-mismatch rate (6.1%) among evaluated methods predicting mismatches. Mismatch recall is 1/3 (95% confidence interval: 0.06-0.79), and exact accuracy does not differ significantly from that of a constant predictor (p = 0.154). Further details are available on the project website. 

---
# Coalitional strategic abilities and coordination in concurrent multi-player games 

**Authors**: Valentin Goranko  

**Link**: [PDF](https://arxiv.org/pdf/2612.43472)  

**Abstract**: This paper considers multi-agent systems represented by multi-player concurrent games, where the abilities of coalitions of agents to achieve common goals may crucially depend on their ability to coordinate on a successful (winning) joint strategy in cases where there are several such joint strategies. I illustrate and discuss the coordination problem on a running example, also with variants involving imperfect information (partial observability) and memory-based strategies, and propose a methodology for solution of that problem based on a recently developed theory of pure win-lose coordination games (WLC-games). I then discuss an extension ATL$_c$ of the Alternating-time temporal logic ATL with stronger, ``coordinated'' versions of the strategic operators, claiming not only existence of a joint strategy that guarantees achievement of the coalitional goal, but also that the agents in the coalition can coordinate on such strategy without communication. I propose formal semantics for ATL$_c$, explore it, and show that even in the simplest case, with perfect information and only positional strategies, most of the axiom schemes in the axiomatic system of ATL are no longer valid in that semantics. 

---
# EGAT-KAN: Edge-Aware Graph Attention Kolmogorov-Arnold Network for Intrusion Detection 

**Authors**: Devashish Chaudhary, Sutharshan Rajasegarar, Shiva Raj Pokhrel  

**Link**: [PDF](https://arxiv.org/pdf/2612.43469)  

**Abstract**: As large-scale and dynamic IoT networks continue to grow, detecting malicious network activity remains challenging because attacks are often expressed through patterns of related communications rather than isolated flows. Many existing intrusion detection methods treat flows independently and therefore overlook inter-device dependencies that characterize botnet coordination, scanning, lateral movement, and other IoT threats. We present EGAT-KAN, an edge-aware graph attention model for classifying network flows as normal or attack traffic, representing endpoints as nodes and network flows as edges in a multi-edge communication graph. The proposed framework employs a Kolmogorov-Arnold Network (KAN) for nonlinear, edge-conditioned attention scoring, enabling the adaptive aggregation of flow attributes into contextual endpoint representations. This design allows the model to reason over both structural context and communication semantics when classifying each flow as benign or an attack. We evaluate EGAT-KAN on nine public IoT and network-flow intrusion detection datasets and compare it with representative graph-based baselines. Experimental results show that EGAT-KAN matches or outperforms the strongest baseline on seven of the nine datasets for each of macro-F1 and AUROC, and on all nine for AUPRC, demonstrating competitive detection performance across diverse network traffic environments. Robustness analyses under feature obfuscation and topology perturbation further highlight the complementary roles of flow attributes and communication context, with their relative influence varying across datasets. 

---
# Editable XRL: Toward Bidirectional Human-Agent Alignment of Rational Decision-Making with Markov Tree Explanations 

**Authors**: Haoyang Chen, Thanh Vinh Vo, Tze Yun Leong, Brian Y Lim  

**Link**: [PDF](https://arxiv.org/pdf/2612.43451)  

**Abstract**: Explainable AI (XAI) aids understanding of AI, yet current methods target discriminative tasks (e.g., recognition) and are misaligned with agentic systems that perform rational decision-making. Inspired by operations research, we adopt an aligned Markov decision tree representation. Instead of splitting by features, it branches a decision over actions, examining their consequent values based on probabilities across states. A formative study validated this alignment and identified needs for user control. Thus, we developed CoChoice to enable users to Read Markov tree explanations from an agentic model, Revise probabilities and values to align the agent via supervised behavioral cloning, and Reinforce the agent's action policy toward joint performance and human alignment. Summative evaluation showed CoChoice improved user understanding and alignment over manually editable and read-only XRL baselines. Stakeholder interviews highlighted useful opportunities across transportation, medicine, and cognitive modeling domains. This work establishes Editable XRL as a paradigm for bidirectional human-aligned agentic AI. 

---
# Exploring Shared Emotion Geometry and Cross-Lingual Control through Language Calibration 

**Authors**: Yu-Ling Liao, Sheng-Lun Wei, Hen-Hsen Huang, Hsin-Hsi Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.43431)  

**Abstract**: Does a multilingual language model hold one emotion space or one per language? Across 14 languages and 20 emotions the answer is both. Languages agree on how the emotions relate to one another, yet language identity explains most of the variance among emotion directions. Most of this language effect is a per-language offset, and removing it makes emotion the largest remaining factor in nine of ten models. Subtracting each language's mean, a known label-free mean-centering step that we call Language Calibration (LangCal), closes 23% to 37% of the cross-lingual probing gap in all ten models. Applied to the direction inventory, it raises the causal effect of steering with one English direction in all four models we steer, substantially in two, whereas rotating that direction into the target language's own frame raises their cosine to 0.97 and barely changes behavior. Cross-lingual emotional control therefore improves far more by removing what emotion directions share than by aligning them. Code and data are available at this https URL. 

---
# Human-Scene Graph: Agentic Body-Aware Spatial Reasoning 

**Authors**: Miroslav Purkrabek, Shihao Wu, Xuepeng Shi, Marco Manfredi  

**Link**: [PDF](https://arxiv.org/pdf/2612.43410)  

**Abstract**: AI-glasses assistants and robots must understand how articulated bodies relate to their surroundings over time. Existing work studies scene geometry and human motion largely in isolation. Their joint metric relationships over time remain insufficiently evaluated. We introduce Human-Scene QA 5K, the first benchmark for body-aware metric spatial reasoning from real long-term videos. It covers static geometry, dynamic body-scene relations, and specified geometric edits of people and objects. Reference answers come from ground-truth annotations, and predictions are scored deterministically with numerical tolerances rather than by an LLM judge. We propose Human-Scene Graph (HSG), a persistent metric memory of objects and articulated bodies that a frozen vision-language model (VLM) queries through geometric tools. HSG substantially improves every evaluated VLM without fine-tuning or adaptation, raising accuracy for GPT-5.6 Luna from 20.2% with frame retrieval to 30.0%. Compression keeps HSG compact as recording duration grows, while preserving most of its reasoning accuracy. Ground-truth ablations identify perception and object grounding as major performance bottlenecks. The benchmark establishes a testbed for metric human-scene reasoning, and HSG strengthens frozen VLMs' performance on it. The benchmark is available on this https URL . 

---
# AraGuard: Culturally-Aware Arabic Safety Alignment Dataset and Guard Model 

**Authors**: Harethah Abu Shairah, Shahad Alghannam, Lama Alsaif, Zaid Alyafeai, Bernard Ghanem, Omar Knio, George Turkiyyah  

**Link**: [PDF](https://arxiv.org/pdf/2612.43401)  

**Abstract**: LLM based Guard Models are increasingly becoming a standard component for content moderation and text safety classification. As the adoption and deployment of LLMs continue to grow, the importance of robust guard models also increases. However, support for the Arabic language remains limited, both in terms of safety-oriented datasets and guard models. To address this gap, we release an open-weight bilingual (Arabic-English) guard model built on Gemma-4-E4B. To facilitate the training of such models, we also introduce the first large-scale Arabic-focused, dialect-covering safety training dataset, consisting of over 180,000 categorical harmful prompt and refusal-response pairs. The dataset covers Modern Standard Arabic (MSA) as well as multiple widely used Arabic dialects. The dataset is generated using uncensored and jailbroken models and follows the MLCommons AI safety taxonomy. Furthermore, we extend our models by training them on an expanded set of harm categories and training examples grounded in Arabic legal and cultural guidelines. This serves as a case study demonstrating how a general-purpose guard model can be systematically adapted into a domain and region-specific safety model. 

---
# Sci-Universe: Scaling Verifiable Scientific Environments via Trajectory Rewinding 

**Authors**: Yuxuan Cai, Jie Zhou, Yutao Yang, Zhilong Ge, Xinzhi Wang, Yuting Shao, Pei Chu, Tengyuan Fan, Han Guo, Xiaoyang Wang, Yangzhe Peng, Jiahui Peng, Zhifei Ren, Yuhong Liu, Jia Yu, Chao Xu, Guangyu Wang, Lin Du, Bihao Zhan, Bo Mao, Wenkai Ji, Qianjun Pan, Tianqi Yu, Jiakai He, Xin Li, Qin Chen, Wei Li, Jiantao Qiu, Zhenong Jin, Conghui He, Liang He  

**Link**: [PDF](https://arxiv.org/pdf/2612.43389)  

**Abstract**: Autonomous scientific agents need executable, deterministically verifiable environments pairing a researcher's specification, a pre-task workspace, and offline checks. Unlike software engineering, where public pull requests provide issues, repositories, and tests, computational science relies on specialized empirical data and brittle toolchains that resist a priori synthesis and rarely include tests. Scalable pipelines fail under this gap: forward synthesis constructs fully synthetic sandboxes, whereas lossy trace reuse substitutes language world models or compromises offline isolation, verbatim intent, or uncapped verification. We introduce Sci-Universe, a three-stage framework for faithful trajectory rewinding from recorded research sessions: (1) 8-discipline, 56-subdiscipline taxonomic sifting and precision-first grading to remove disciplinary skew and clerical noise; (2) dual-track rewinding separating user intent from verbatim pre-task restoration inside custom offline containers under a no-leak latch; and (3) reference-decoupled verification compiling deterministic checks from frozen requirements without discarding hard assertions missed by a reference solver. Sci-Universe shifts scientific environment scaling from fully synthetic construction toward faithfully rewinding real research. 

---
# PhysAdapt: A Framework for Physiologically Adaptive Language Models 

**Authors**: Roy Urbach, Roy Segal, Tehila Pelled, Tomer Fekete  

**Link**: [PDF](https://arxiv.org/pdf/2612.43380)  

**Abstract**: Large language models (LLMs) can communicate with remarkable sophistication, yet have limited direct access to how their communication is experienced. Advances in physiological sensing, representation learning and human preference learning offer an opportunity to make them more sensitive to individuals. The challenge is not simply to infer a user's mental state, but to learn how to respond in light of that state and the user's goals. We propose PhysAdapt, a conceptual and computational framework using learned physiological representations, or mental tokens, to inform responses and derive additional supervision from reactions. At its core are two complementary reward models: React learns from ratings to estimate feedback after exposure; Anticipate predicts the same evaluations before exposure, using explicit and React-inferred feedback. Together they support adaptive response selection and policy optimization, with the possibility of continual learning from interaction. We outline experiments to evaluate the contributions of these mechanisms. Ultimately, PhysAdapt offers a path toward a more situated form of human--AI alignment, in which language models learn to adapt not only to what users communicate in words, but also to how they experience the interaction. 

---
# Human-Centered Reinforcement Learning 

**Authors**: Stephanie Milani  

**Link**: [PDF](https://arxiv.org/pdf/2612.43363)  

**Abstract**: Artificially intelligent (AI) agents are increasingly entrusted with making decisions in medium- to high-stakes domains such as healthcare, education, transportation, and cybersecurity. Reinforcement learning (RL) offers a natural and powerful framework for training such agents through experience, but key barriers to deployment and adoption remain. First, a capable RL agent can behave in ways that violate human expectations, so developing agents that exhibit intuitive behavior is often a prerequisite for human-AI coordination and trust. Second, most RL agents make decisions using deep neural networks, which are challenging for people to understand, even as the ability to explain and audit AI decisions is becoming a formal requirement. Third, designers often rely on simple proxy reward functions; if these are mis- or under-specified, agents can behave in ways that are misaligned with what people actually want. This dissertation advances a human-centered approach to RL to build and investigate AI agents that are interpretable, intuitive, and aligned. Toward intuitive behavior, we design the first RL agent to pass a navigation Turing test and investigate why people perceive its behavior as human-like. Toward interpretability, we develop algorithms for two new dimensions of interpretability in RL: maintaining transparency in multi-agent decision-making and reducing the reliance on human annotations. We contribute a new alignment framing (decision-making) and introduce an algorithm that learns policies whose decision-making aligns with human preferences. Toward behavioral alignment, we contribute a benchmark and datasets for training and evaluating agents on fuzzy, underspecified tasks. 

---
# DRF: Deterministic Residual Flow for Few-Step Pansharpening 

**Authors**: Shiqi Cao, Shangqi Deng, Liang-Jian Deng  

**Link**: [PDF](https://arxiv.org/pdf/2612.43352)  

**Abstract**: Diffusion models deliver impressive pansharpening quality but remain limited by long stochastic sampling, and existing accelerators (DDIM-style solvers, residual-shifting schemes) degrade sharply once the step budget becomes small. Because pansharpening is strongly constrained by the PAN geometry with a near-unique solution, it need not explore a multimodal image manifold or inherit the step cost of unconstrained generation. We propose the Deterministic Residual Flow (DRF), a single-stage framework that decouples what to transport from how to transport it. In image space, transport reduces to a single deterministic addition of the global residual field. In residual space, rather than regressing this field directly (which converges to a blurry mean under sensor noise and misregistration), we estimate it with a lightweight stochastic diffusion prior acting as a frequency-aware regularizer. Because the task is strongly constrained by the PAN geometry, the prior needs little exploration: a single sampling step suffices, with no multi-stage reflow or distillation. We trace this efficiency to a geometric property we measure directly: the anchored residual transport follows an almost perfectly straight path (per-step turning angle ${\sim}0.02^\circ$, path-to-chord ratio $1.00$), and a paired comparison on 20 WorldView-3 scenes shows that reducing the sampling budget from 500 steps to one changes mean SAM from $2.7180$ to $2.7183$ (mean paired increase $3.3\times10^{-4}$, Wilcoxon signed-rank test $p<0.001$). The resulting single-step pipeline (NFE = 1) runs in ${\sim}0.07$ s. Across WorldView-3, GaoFen-2, and QuickBird, DRF sets new state-of-the-art reduced-resolution fidelity and stays competitive at full resolution in one network evaluation, outperforming one-step OTFM. 

---
# Who Watches the Trader? A Control Architecture and Factorial Simulation for LLM/Agentic AI Safety in Financial Decision-Making 

**Authors**: Naresh Tiwari  

**Link**: [PDF](https://arxiv.org/pdf/2612.43316)  

**Abstract**: LLM agents are moving from summarising markets to acting in them, so a manipulated or stale-data trading agent can create irreversible financial positions. We propose WATCHER, a seven-layer control architecture--Witness, Authorize, Throttle, Corroborate, Halt, Evaluate, Record--in which safety-critical controls are enforced outside the LLM in deterministic code. We define a factorial evaluation protocol crossing control configurations with clean, fake-headline injection, and stale-data-plus-volatility scenarios, and run it in a reproducible synthetic simulation (2,000 Monte Carlo paths per cell, 252 days each; no real LLM, market data, or capital). Controls are failure-mode specific: source corroboration cut injection-following from 100% to 30.7%, while limits and halts bounded damage. Full WATCHER reduced mean maximum drawdown under injection from 13.95% to 4.94% and daily 95% VaR from 1.51% to 0.59%, with a leverage-matched baseline showing composition adds value beyond deleveraging. Safety has a measurable price, mostly in upside: clean mean return 5.59% vs 11.76% unguarded, but Sharpe 0.92 vs 0.78. We argue this safety budget should be reported as a first-class result in financial agent evaluations. 

---
# Does Visual Feedback Correct the Referent or Refine the Box? Matched Tests of Second-Pass Grounding in Vision-Language Models 

**Authors**: Yingxin Jia, Wenxin Yang, Hui Geng, Shanshan Wang, Jiaxuan Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.43296)  

**Abstract**: Does seeing its first bounding box prompt a model to change objects or refine the box? We test five multimodal models on Talk2Car and use RefCOCOg for transfer and contrastive tests. Coordinate conventions alone change accuracy by up to 70 percentage points. We cache the first answer and vary visual evidence on matched second turns. For Gemini 3 Flash on Talk2Car, showing its own box or a clean image yields equivalent accuracy within the preregistered margin of two percentage points. Yet the conditions fix different examples. Where two model judges agree, most Gemini fixes involve a change of referent. GPT 5.1 gains 1.4 points on average across four validation runs with pixel coordinates and 6.6 points in one run with normalized coordinates. Most audited fixes with pixel coordinates adjust the box around the same object. A fixed dilation explains part of the gain. Accuracy alone cannot identify what changed. 

---
# Agreement Where It Counts: LLM Judge Validity at the Decision Boundary 

**Authors**: Vignesh Balaji, Melvin Smith Sam Bruce  

**Link**: [PDF](https://arxiv.org/pdf/2612.43286)  

**Abstract**: LLM judges are often validated using aggregate agreement with human ratings and then used to make preference or pass/fail decisions. We ask whether aggregate agreement characterizes performance near the decision boundary. Across six judges and two public datasets, MT-Bench and HelpSteer2, agreement is consistently lower on close calls defined before judge execution: by 47-51 percentage points on MT-Bench and 12-15 points on HelpSteer2. Much of the MT-Bench gap reflects tie handling. Explicit judge ties have 83-93% precision but only 9-14% recall against aggregated human tie labels. Among items with at least three human votes, the agreement gap remains 12-18 points when both human and judge ties are excluded. On HelpSteer2, judges assign lower scores than humans, yet a gap of 11-17 points remains after held-out threshold calibration. AUC is 0.58-0.62 for adjacent human scores 2 versus 3, compared with 0.83-0.87 for clear cases. These findings show that aggregate agreement should be accompanied by boundary-specific diagnostics and error analysis when validating LLM judges for preference or pass/fail decisions. 

---
# Evaluating Real-Time Generalist Gaming Agents Across a Massive Number of Games 

**Authors**: Benedikt Schink, Matin Urdu, Arian Urdu, Wayne Chi, Stephanie Milani, Chengshuai Shi, Fei Fang, Chi Jin, Karthik Narasimhan, Kiran Vodrahalli, Seth Karten  

**Link**: [PDF](https://arxiv.org/pdf/2612.43281)  

**Abstract**: Agents are rapidly acquiring capabilities towards embodied, real-world tasks where they must act in real-time, leveraging past experience towards use in unfamiliar environments. Video games provide a challenging, human-curated suite of environments. Current gaming benchmarks use popular games, which makes the amount of overlap with frontier models' training data unclear. We introduce Generalist Gaming Agents (GG Agents), a real-time continual learning benchmark consisting of 100 real-time games across more than 10 genres. These games were selected as the hardest games from each genre from a privately curated pool of over 10,000 games whose exact identities we keep private to prevent contamination, combining broad task diversity with the hardest tasks within that diversity. One agent plays a sequence of real-time games given a brief description and keyboard and mouse input. Agents must implicitly balance real-time control and reasoning effort and leverage experience in early games to improve performance on later games, testing continual learning. GG Agents offers support for a wide variety of model types such as VLMs, decision models, and vision-language-action models. We find that state-of-the-art vision-language agents outperform decision models and gaming VLAs overall, with GPT-6.3 Astra and GPT-6.2 Sol significantly outperforming all other models. While the benchmark will remain closed source, an easier version of the benchmark is available on Kaggle (this https URL). 

---
# Restoring Weather-Degraded and Compressed Images via DCT-Aligned Diffusion and Spectral Quantization 

**Authors**: Wenxuan Fang, Chao Wang, Ziqi Gu, Jiangwei Weng, Junkai Fan, Jian Yang, Jun Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.43264)  

**Abstract**: Adverse weather severely degrades image quality, and edge vision systems further compress imagery to meet bandwidth limits; reliably restoring heavily compressed \& weather-degraded images is therefore essential. Existing methods lack a unified treatment of weather-induced degradation and JPEG artifacts, limiting real-world applicability. To address this, we present DCT-Aligned Spectral Quantization Diffusion, termed \textbf{DCT-SQDiff}, a single-stage, Discrete Cosine Transform (DCT) aligned framework that jointly restores images under adverse visibility and low bitrates. Concretely, we propose a DCT Coefficient Adapter (DCA) that maps blockwise DCT coefficients into multi-band spectral priors and injects them as conditional modulation into the diffusion backbone, allowing band-aware, localized detail restoration exactly where content has been suppressed. To further counter compression-induced frequency-selective attenuation, we design a Differentiable 8$\times$8 Spectral Quantizer (SQ-8), which assigns a learnable positive gain to each DCT mode and acts as a soft, content-adaptive dequantizer that preconditions and compensates mid/high-frequency components. Extensive experiments and ablations across multiple compression levels and adverse weather types show that DCT-SQDiff achieves state-of-the-art performance in both distortion metrics and perceptual quality. 

---
# DexTacMimic: Toward Long-Horizon Dexterous Manipulation via Touch World Modeling 

**Authors**: Yibiao Hu, Haoyu Zhao, Xudong Wang, Weiguang Zhao, Xun Xu, Ziyi Ye, Hong Han, Zuxuan Wu, Shuicheng Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.43260)  

**Abstract**: Visuomotor imitation policies learn complex manipulation skills from demonstrations, yet they must infer grasp stability from images and proprioception. When the fingers obscure the object, a policy may miss the onset of slip and continue to the next stage after losing its grasp. Changes in fingertip forces can reveal slip before the object visibly moves, giving the hand time to respond. We present DexTacMimic, a visuotactile framework for long-horizon bimanual dexterous manipulation that uses touch to correct grasps and track task progress. The Visuotactile Action Policy adjusts wrist and finger commands at every control step using normal and shear forces at the palms and fingertips. To carry contact information across stages, a Hierarchical Touch World Model learns how actions change tactile readings, proprioception, and visual features. Its upper levels estimate grasp stability and task progress from contact history and predict the next subgoal. On LiftTray under reduced friction, DexTacMimic raises task success by 16 percentage points over its vision-only counterpart. Across six DexMimicGen tasks under nominal conditions, reduced friction, and visual occlusion, DexTacMimic outperforms recurrent behavioral cloning on average (55.0% versus 51.9%). With synthetic occlusions added during training, overall success rises to 64.7% versus 59.7% for the augmented baseline. Project page: this https URL 

---
# DAP-R2: Autoregressive Driving Policies via Reinforcement Learning and Test-Time Reflection 

**Authors**: Bin Zhang, Ruixun Liu, Bowen Ye, Hang Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.43249)  

**Abstract**: Autoregressive modeling has emerged as a scalable paradigm for autonomous driving planning; however, supervised token prediction alone induces a misalignment between open-loop imitation and closed-loop objectives. Revisiting autoregression from a policy learning perspective, we propose DAP-R2, an autoregressive driving policy aligned with safety-critical closed-loop objectives via reinforcement learning and test-time reflection. DAP-R2 uses future BEV prediction for training-time dense supervision, while deploying an action-only rollout for high-throughput planning. We design a metric-aligned, critic-free reinforcement learning scheme for efficient policy optimization, along with a lightweight token-level risk reflection for action self-correction. DAP-R2 achieves a strong closed-loop performance of PDMS 94.0 on NAVSIM v1 and EPDMS 91.1 on NAVSIM v2, showing that discrete-token autoregression is not merely a scalable predictor but a natural policy substrate for reinforcement learning and reflection. 

---
# Crystal Topology as a Prior for Generative Materials Design 

**Authors**: Rundong Yao, Hang Xiao, Yan Chen, Xiaobin Deng, Yujie Ke, Xi Chen, Lei Wang, Siqi Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.43229)  

**Abstract**: The network of contacts between atoms shapes a crystal's stability and properties. Known crystals record such networks, yet most generative models have to infer them while placing atoms. Here we turn these coordination networks into an explicit prior. We introduce symSLICES, an encoding that compresses them by crystallographic symmetry without losing any connection. To let models read this encoding, we extend self-attention to handle multiple periodic contacts per atom pair. Without element labels, a network becomes a topology template, around which our diffusion model CryWeave generates elements and geometry. Trained only on MP20, CryWeave yields 33.40% stable or metastable, unique and novel crystals, the highest on LeMat-GenBench among open-source models without reinforcement learning. Choosing templates from crystals near a target bandgap or bulk modulus steers generation without fine-tuning and outperforms property-fine-tuned MatterGen. Templates also improve Chemeleon2 and MatterGen. Crystal databases thus become libraries of reusable coordination networks for inverse design. 

---
# CHCL: A Cross-Modal Framework for Continual Learning Across Heterogeneous Tasks 

**Authors**: Mengting Hu, Xuan Li, Zhixin Han, Peiyu Xu, Zhiyuan Guang, Xiaoru Zhang, Wenjie Xue, Sicheng Wei, Bingyang Fan, Junpeng Huang, Yuhua Zhao, Hang Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.43227)  

**Abstract**: Continual learning has emerged as a critical research direction, enabling models to adapt to new tasks without forgetting previously acquired knowledge. While notable progress has been made, existing studies typically assume both a homogeneous modality configuration and a uniform prediction interface. This overlooks a practical scenario where models must sequentially learn tasks that transition from text-only to multimodal inputs and expose different outputs, from sentence-level classification to token-level structured prediction. We study this heterogeneous task-incremental setting and propose CHCL (Cross-Modal Heterogeneous Continual Learning), a mixture-of-experts framework for continual learning under changing modalities and prediction interfaces. It comprises two key components: (1) Task-Aware Mixture-of-Experts, a fixed-capacity LoRA expert pool with task-aware routing and Top-K expert freezing, which preserves and reuses knowledge across heterogeneous task heads; and (2) Residual-Bridged Mixture-of-Experts, a dedicated MoE module that transforms fused image-text features and injects them through an adaptively gated residual bridge, maintaining a stable text-centered representation when modalities change. We construct two eight-task sequences from Twitter2015/2017, covering sentiment classification, aspect extraction, named entity recognition, and aspect-based sentiment analysis in text-only and multimodal forms. Across three dataset settings, CHCL substantially outperforms regularization, replay, and MoE-adapter baselines while keeping both pretrained backbones frozen. 

---
# Beyond Instruction or Scene: Complementary Guidance for Training-Free Visual Token Selection in 3D MLLMs 

**Authors**: Yuhui Lin, Siyue Yu, Guangliang Cheng, Jimin Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.43223)  

**Abstract**: Scene-level 3D multimodal large language models (3D MLLMs) provide strong scene understanding and spatial reasoning capabilities, but their inference efficiency is limited by numerous object-level visual tokens in complex 3D scenes. Existing training-free visual token pruning methods rely on either instruction semantics or scene structure, which may discard essential structural context or task-relevant objects, respectively. To address this issue, we propose Complementary Selector (CoSelector), a training-free instruction and scene joint guidance strategy for efficient visual token selection in scene-level 3D MLLMs. CoSelector jointly models instruction-to-visual semantic similarity and inter-visual structural similarity to measure task relevance and structural importance, respectively. CoSelector progressively selects a compact subset of object-level visual tokens through greedy search and dynamically balances the marginal gains from instruction semantics and scene structure according to their discriminability and magnitude. Consequently, CoSelector preserves instruction-relevant targets together with background context, spatial references, and relational cues while substantially reducing LLM inference overhead. Extensive experiments on five 3D vision-language benchmarks demonstrate that CoSelector outperforms existing training-free visual token pruning methods, even at a 90\% pruning ratio. 

---
# OpenFuse: An Extensible, Zero-Retraining Framework for Pathology Foundation Model Fusion 

**Authors**: Shiquan Ai, Jun Shi, Hexiang Mao, Wenhua Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.43182)  

**Abstract**: Pathology foundation models (PFMs) are evolv-ing rapidly, yet diverse pre-training paradigmsand datasets yield complementary representa-tions with no single model dominating all tasks-motivating extensible multi-PFM fusion. However, existing fusion frameworks rely on fixed,model-specific projections, requiring architec-tural changes and costly retraining to incorpo-rate emerging PFMs. Directly inserting unseenPFMs also degrades performance due to cross-space misalignment, while indiscriminately aggregating raw features compounds model-specific noise and artifacts. To address these challenges, we propose OpenFuse, a zero-retraining, plug-and-play multi-PFM fusion framework with three core components: (1) a weight-shared, dimension-agnostic SequenceEncoder that maps arbitrary-dimensional embeddings into a unified space; (2)a Translator that aligns unseen PFM features in to the base fusion space without retraining; and(3) a Common-Unique disentanglement mechanism that absorbs model-specific noise into a training-only Unique branch discarded at inference. Across five computational pathology bench-marks, OpenFuse consistently outperforms existing baselines in the closed-set setting. More importantly, when plugging in three unseen PFMs with frozen fusion weights and zero retraining,OpenFuse further improves average ACC by 1.79pp (to 73.30%) and Macro-F1 by 1.66 pp (to65.30%), demonstrating efficient extensibility in the rapidly evolving PFM ecosystem. 

---
# Bits Are Cheap, Dimensions Are Not: Compression Hurts Language Models by Erasing Their Own Signal 

**Authors**: Yingwei Song, Kelly Peng, Huanrui Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.43177)  

**Abstract**: Compressing language-model representations, whether by quantization or dimensionality reduction, is standardly guided by mean squared error (MSE). Yet MSE fails to predict functional harm: scaling up a 1-bit Lloyd-Max quantized hidden state increases MSE by 16% while cutting output KL divergence by up to 48%, and at matched per-token MSE, dropping principal components inflicts 5.5-11.7x more damage than random noise. We show that compression error splits orthogonally into signal erasure (attenuation of the token's own state, $-ax$) and uncorrelated noise ($n$). Language models tolerate noise far better than erasure, unifying precision and rank on one axis: 3-bit quantization is 3% erasure, 1-bit is 36%, and dropping a dimension is 100%. Across 23 compressors, five LLMs, three depths, and two domains (460 settings), a synthetic perturbation copying only subspace erasure and noise energy reproduces output KL within $1.5\times$ in 96% of cases (vs. 36% for error magnitude alone) and predicts scaling direction in 15/15 settings, with sparse autoencoders marking its boundary. In gated MLPs, 76-91% of this excess damage flows through the ~20% of downstream neurons active per token, and the erasure penalty holds across 19 LLMs (0.4B-15B). For sub-2-bit KV caches, penalizing dropped blocks and rescaling attenuated values raises pooled GSM8K and HumanEval accuracy from 28.3% to 48.4% at 1 bit and from 52.9% to 63.0% at 1.5 bits (vs. 67.5% uncompressed). 

---
# FakeWorldEval400: A Contract-Grounded Benchmark for Evaluating Multi-User Coordination in Language Agents 

**Authors**: Haoen Feng, Siyuan Yin, Renzhang Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.43175)  

**Abstract**: Language agents increasingly operate in workflows involving multiple users, sessions, and evolving permissions, making reliable coordination essential. However, task completion and response quality alone cannot establish whether an agent addresses the correct recipient, respects disclosure boundaries, and follows current authority and evidence. To address this evaluation challenge, we introduce FakeWorldEval400, a contract-grounded benchmark for evaluating multi-user coordination in language agents. The benchmark comprises 400 manually authored tasks across 22 workflow families and formalizes coordination requirements along five axes: target, scope, authority, source, and time. We develop an architecture-agnostic action interface and a hybrid evaluation protocol that combines deterministic contract checks with criterion-level semantic judgments, enabling strict success assessment and trace-based failure localization. Experiments with four mixed-access baselines on 1,600 frozen actor traces with current-turn observations only yield Hybrid strict pass rates of 38.00%--54.75%. Further analysis of the 207 check-required tasks shows that 81.7%--89.9% of Rule failures occur while the authored check criterion passes, which localizes most failures to other hard obligations. These results reveal substantial gaps in contract satisfaction within the evaluated multi-user workflows. FakeWorldEval400 provides a reproducible testbed for comparing coordination systems and diagnosing their observable failures under explicit, evolving contracts. 

---
# CounterPhys: Benchmarking Physical Intuition in Multi-Mechanism Counterfactual Video Reasoning 

**Authors**: Lijing Luo, Ruizhe Zhou, Kun Xiang, Quanlin Chen, Zijun Wang, Xi Chen, Mengze Yuan, Yuhan Li, Weijie Huang, Haijun Wu, Shunlin Rong, Jingbin Tan, Xiaodan Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.43170)  

**Abstract**: Evaluating intuitive physics in multimodal foundation models is essential for assessing their readiness for embodied intelligence and world modeling. However, existing benchmarks often rely on simplified scenes, narrow physical rules, and coarse video-level judgments. We introduce CounterPhys, a counterfactual video benchmark comprising 1,000 instances (5,000 videos) across ten physical scenario categories in diverse everyday environments. CounterPhys evaluates two complementary dimensions of physical understanding: Intuitive Physical Causality, assessing whether models identify physically justified interaction outcomes, and Physical Process Consistency, examining whether they detect violations in spatiotemporal, rotational, and correspondence dynamics. Each instance pairs a shared pre-interaction clip with one physically valid continuation and four matched-state counterfactual distractors annotated with fine-grained physical mechanisms. Evaluating 22 vision-language, embodied, and world models alongside human participants reveals a substantial gap: even the strongest reasoning model reaches only 68.2% accuracy compared with 90.6% for humans, while most open-weight and world models hover near chance. Fine-grained diagnosis shows that while frontier models handle basic rigid-body translation, they frequently fail on fluid drag, 3D ballistics, occlusion depth ordering, damping equilibrium, and rotational consistency, favoring visually salient narratives over physical constraint verification. 

---
# Readfirst: Reframing Long-Video Question Answering around Textual Evidence 

**Authors**: Litao Guo, Xinli Xu, Jiawei Feng, Jiantao Lin, Harold Haodong Chen, Zixin Zhang, Man Chen, Ying-Cong Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.43169)  

**Abstract**: Long-video question answering requires finding and integrating evidence across different parts of a recording, yet examining the entire video for each question is often impractical. A common approach combines textual cues and visual observations to provide a fuller basis for answering. In our modality comparison, however, we find that in longer duration groups, using the language track alone can yield higher accuracy than using either sampled frames alone or both inputs together. The accuracy gain from adding frames declines across longer duration groups, from +14.6 percentage points in the shortest group to -13.7 in the longest group on Video-MME. These observations motivate us to rethink how evidence is organized for long-video question answering. We propose ReadFirst, a framework that organizes reasoning and answering around textual evidence. ReadFirst distills speech, visual events, and on-screen text into a multiscale textual memory offline, then integrates clues from the original language track or retrieved textual records to form an answer. Only when reasoning over the available text leaves the answer unresolved does ReadFirst revisit the question by combining the existing evidence with visual observations from relevant video segments. With GPT-5, ReadFirst achieves state-of-the-art performance across five long-video question answering benchmarks, reaching 74.1% average accuracy and answering over 90% of questions on average using textual evidence alone. Code is available at this https URL 

---
# The Glance Already Knows: Decode-Free Hidden-State Readout for Efficient GUI Grounding 

**Authors**: Ziyu Lu, Tengjin Weng, Yiying Yang, Yuan Yao, Wenhao Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.43168)  

**Abstract**: GUI grounding maps a natural-language instruction to a click coordinate on a screenshot using a vision-language model (VLM). Standard pipelines prefill a high-resolution image and decode coordinate tokens autoregressively. We show that autoregressive decoding is unnecessary for an initial coarse localization: a small MLP probe reads a coarse target center directly from a single prefill hidden state of a frozen VLM at zero decode steps. Jointly predicting target size and uncertainty regularizes this position readout and provides post-hoc diagnostics without additional VLM calls; on Qwen2.5-VL-7B, a linear probe trails the MLP by under 2 pp. Because small-batch decoding is memory-bound, eliminating Pass-1 decoding converts visual-token reductions into wall-clock speedups. Built on this readout, Fovea runs a three-pass cascade over a frozen backbone: a low-resolution glance localized directly by the probe, a native-resolution foveal crop, and an upscaled micro-zoom. On ScreenSpot-Pro with Qwen2.5-VL-7B, Fovea's accuracy tier reaches 53.1% versus 28.5% for the single-pass baseline while using 37% fewer visual tokens, 30% fewer TFLOPs, and running $1.24\times$ faster; its two-pass fast tier runs $1.88\times$ faster. Gains hold across three benchmarks on Qwen2.5-VL-7B and across five backbones on ScreenSpot-Pro. 

---
# Feedback Bench: Ranking Products by What Their Users Say in Public 

**Authors**: Vivek Kaushal  

**Link**: [PDF](https://arxiv.org/pdf/2612.43166)  

**Abstract**: Controlled tests and short expert reviews record little of what it is like to pay for a product and depend on it for months, and solicited ratings reach only the users who are asked. Users write about that in public, week after week. We present Feedback Bench, a method that ranks the products of a category from organic public feedback, and its first application: AI products, where controlled benchmarks dominate evaluation. The build reported here covers 16 weeks and holds 1.81 million post-product pairs about 15 coding agents and 13 personal agents from Reddit, X, YouTube, app stores and review sites. A large language model labels each post against a codebook of product mechanisms induced from the category's own posts; a second pass lets only stances from the author's own use count as ratings. The unit of analysis is the user-week. Each product gets two measures: popularity, the log share of recency-weighted distinct accounts that discuss it, and customer love, a shrunk log-odds lift of its users' ratings over a leave-one-out peer norm, standardised across areas. The Feedback Score is the equal-weight mean of the two standardised measures, restated with mean 50 and standard deviation 10. A clustered bootstrap gives intervals and rank ranges. We report a one-at-a-time sensitivity analysis, inter-model agreement and a cross-vendor test of labeller bias, run on the first labeller's early coding-agent labels. The broad order is stable under every sensitivity variant except an earlier geometric-mean formula and the single components (Kendall's tau-b of at least 0.82, though one product can move four places); no variant changes the labeller or switches off the first-hand filter or the account review. In each category the first product stays first when its users are resampled, but not under every choice of area and recency weights. 

---
# An Autonomous Discovery Agent for Detecting Text-to-Image Entity Hallucination in Weight Space 

**Authors**: Zixuan Qin, Leilei Gan, Sheng Guo, Fei Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.43164)  

**Abstract**: Prompted to depict a maraca, FLUX.1-dev can render a realistic-looking pear. Can we anticipate such entity hallucinations before generating an image? We introduce a weight-space agent that autonomously discovers training-free detectors for text-to-image models by inspecting weights, tracing activations, and testing mechanistic hypotheses. When an intervention in FLUX.1-dev turns a bearded iris into a bearded man, the agent recovers the iris by restoring 256 text-gate channels in one block. Seven language model agents discover 229 eligible detectors across three generators without access to failure scores. We pool the frozen detectors across agents and select one per generator using 200 labeled validation entities. On Entity Bench, our human-rated benchmark, these detectors achieve a mean AUROC of 0.832. For low versus high failure scores, their AUROCs reach 0.955 on FLUX.1-dev, 0.975 on Stable Diffusion 3.5 Medium, and 0.964 on FLUX.2-klein-base-4B. All three estimate risk within the first denoising step, achieving 22.8--34.0$\times$ speedups over single-image CLIP and SigLIP 2 evaluation pipelines. Even without seeing prompts or images during discovery, agents identify FLUX.2 detectors achieving low-vs.-high AUROCs of up to 0.939 through static weight analysis alone and 0.980 with anonymous forward passes. 

---
# Data Compression via Coding Agents 

**Authors**: Yaniv Leviathan  

**Link**: [PDF](https://arxiv.org/pdf/2612.43157)  

**Abstract**: We present a new data compression paradigm, where an autonomous coding agent synthesizes a self-contained decompressor program directly from the input file. Across 50 files including the complete Canterbury and Silesia corpora, real-world science, systems, and media, and new late-2026 files, our method beats a strong oracle that selects the best of 18 general-purpose and domain-specific state-of-the-art compressors per file (including paq8px, cmix, lzma, zstd, nncp, cjxl, and JARVIS3) under fixed resource limits on 42 / 49 real files (42 / 45 on files >= 25 KB), reducing aggregate compressed size by 23.7% (corpus: 253.9 MB, oracle: 39.0 MB, ours: 29.7 MB), mean per-file compression rate by 22.0% (1.99 bpb to 1.55 bpb), and decoding 5.1x faster overall than the oracle. On the complete 212 MB official Silesia Corpus, our system wins 11 / 12 files and compresses the corpus under 1 bit per byte (0.826 bpb) to 21.89 MB, compared to 27.94 MB (1.055 bpb) for the oracle (-21.6%, 4.7x faster overall decode) and 27.33 MB (1.032 bpb) for the best published unbounded open-source per-file results (19.9% smaller). Gains hold on 14 unseen late-2026 files (12 / 14 wins, -35.0% aggregate, 5.0x faster overall decode). These results show that autonomous coding agents open a new path toward Kolmogorov-inspired compression on real-world data. 

---
# Beyond Top-K: Adaptive Spatiotemporal Summaries for Long-Video Attention 

**Authors**: Omar Ramadan, Sam Siavoshian  

**Link**: [PDF](https://arxiv.org/pdf/2612.43154)  

**Abstract**: Extending a 640 x 384 video from one minute to two increases the number of query-key pairs per head per layer from 1.89 billion to 7.51 billion in our model. Of these, 3.75 billion cross the one-minute boundary. How closely can we reproduce dense attention when only a fraction of the pairs receive individual scores in the final sum? We rank all 86,640 keys for each sampled query. Keeping only the top 3,072 gives a normalized mean squared error (NMSE) of 0.15878. Holding that selection fixed and adding 256 summaries of the remaining keys reduces NMSE to 0.00816, a factor of 19.5. With 512 individual keys and 256 summaries, NMSE is 0.03058. We retrieve individual keys by content and let each query partition the remaining keys in space and time. For a fixed partition, our centroid approximation minimizes reverse KL divergence to dense attention among distributions uniform within each cell. On a separate two-minute recording, balanced flat retrieval with 512 keys and at most 2,304 adaptive summaries gives NMSE 0.01138 across 48 layers. With balanced construction, fixed budgets and fixed head width, recursive retrieval and refinement take O(N log N) work per layer. At fixed budgets, synthetic NMSE rises from 0.0416 at one minute to 0.1478 at four. 

---
# VERDICT: Verification-based Diagnosis via Causal Topology for Multi-Agent Failure Attribution 

**Authors**: Zhengan Zhao, Xia Wang, Kui Wu, Jaya Prakash Champati, Jonathan Sprinkle  

**Link**: [PDF](https://arxiv.org/pdf/2612.43098)  

**Abstract**: Figuring out which agent caused a multi-agent system (MAS) to fail and exactly when it happened is still a major challenge. Current methods often ask a large language model (LLM) to review execution logs and identify the responsible agent. The log alone cannot tell us what would have happened if a specific agent had acted differently. We developed VERDICT (VERification-based DIagnosis via Causal Topology), a deterministic framework for structured counterfactual scoring. VERDICT extracts a structural causal model directly from the system's execution protocol, avoiding the need to learn the graph from data. The model defines what it means to change one agent's action at one step. VERDICT ranks logged actions using text similarity, recorded roles, and step order, with zero generative LLM calls. It neither executes alternative actions nor uses graph edges to rank them. Diagnostics inspired by Halpern-Pearl actual causality report score separation. Bootstrap intervals measure sensitivity to the choice of correction templates at the selected step. These diagnostics do not establish that an action caused the failure. On Who&When, VERDICT achieves 64.1% agent-level and 29.3% exact-step accuracy using expected answers and annotated failure reasons. The three original prompting methods use different inputs and reach at most 53.2% and 16.5%, respectively. Replacing human reasons with rule-generated reasons yields 56.5% and 25.5%, respectively. Its top-five shortlist followed by a Qwen2.5-7B judge reaches 71.2% and 40.2% in the annotation-assisted setting. On 171 jointly completed traces, shortlisting reduces mean prompt length by 47%. 

---
# PACT: Planning Across Coupled Decisions and Timescales in Vehicle-to-Building (V2B) Systems 

**Authors**: Rishav Sen, Fangqi Liu, Jose Paolo Talusan, Ava Pettet, Kensuke Murai, Ayan Mukhopadhyay, Abhishek Dubey  

**Link**: [PDF](https://arxiv.org/pdf/2612.43071)  

**Abstract**: Commercial buildings can earn demand-response (DR) revenue by committing in advance to grid power limits, while using bidirectional electric vehicle (EV) charging through vehicle-to-building (V2B) systems to reduce energy and peak-demand costs. However, these commitments must be made before future building loads, EV availability, and drivers' willingness to accept compensation for charging flexibility are known. This creates a sequential decision problem spanning three coupled decisions: advance DR commitments set revenue and penalty exposure, voluntary negotiation determines available flexibility, and real-time charging governs whether commitments can be met. Charging and off-site travel also determine the energy available when EVs return, while peak demand affects costs throughout the billing month. We propose PACT, a multi-timescale framework that coordinates advance DR commitments, incentive-based user negotiation, and real-time charging. PACT combines a learned commitment-value model that anticipates downstream negotiation and charging outcomes with Monte Carlo model predictive control for online decisions. It maintains battery energy across recurring EV visits, so current decisions affect future flexibility and DR commitments. Using industry-provided building-load data and EV telemetry, we evaluate PACT by simulating a workplace system with 15 bidirectional EVs and chargers. In paired comparisons, PACT reduces mean monthly operator net cost by 3.3% relative to the strongest DR commitment baseline and costs less in 36 of 40 episodes. It also lowers user charging costs by 14% per kWh relative to fixed-price charging and maintains over 91% user participation. These savings come from balancing DR revenue against penalties, not from maximizing compliance: PACT accepts frequent, mostly small exceedances of its committed limit when the added revenue outweighs the penalty. 

---
# Do RWKV Models Pivot Through English? A Calibrated and Causal Study 

**Authors**: Vrishab Anurag Venkataraghavan, Ali Sakour, Yong Kang Lim  

**Link**: [PDF](https://arxiv.org/pdf/2612.43057)  

**Abstract**: Transformer-based Large Language Models (LLMs) process non-English inputs through an intermediate English representation, raising questions about explainability and model bias in multilingual settings. It is unclear if this phenomenon also applies to linear RNNs. We test RWKV-6 (1.6B, 3B), RWKV-7 (1.5B, 2.9B), and Gemma-2-2B for factual recall on N=4,000 facts from the mLAMA dataset across five languages. We perform bias-adjusted latent representation analysis using Calibrated Boundary Pointwise Mutual Information (PMI) applied to Raw Logit Lens, Jacobian Lens (J-Lens), and Tuned Lens. For causal analysis, we use residual stream ablations with Gram-Schmidt orthogonalization. We find that an English-specific representation is not necessary to retrieve facts in the prompt language. Importantly, the apparent English pivot observed can be attributed to poor readout calibration and properties of the subword vocabulary. Furthermore, as model size increases, the representations of RWKV become unresponsive to English interventions, but not for the transformer control. Our work reveals the importance of using appropriately calibrated interventions and lens readouts when assessing cross-lingual interpretability in LLMs. 

---
# Evaluating the Robustness of MCP Vulnerability Patches Against Tool-Poisoning Attacks 

**Authors**: Aditya Akella  

**Link**: [PDF](https://arxiv.org/pdf/2612.43034)  

**Abstract**: The Model Context Protocol (MCP) connects LLM agents to external tools, and its rapid adoption has brought a growing stream of CVE disclosures involving command injection, path traversal, and argument injection. The usual response is a code-level patch, judged successful when the original proof-of-concept (PoC) exploit no longer works. That check shows the original bug is fixed, but it is easily mistaken for evidence that the patched server is safe to connect an agent to. These are different questions: agents read tool descriptions and treat them as guidance, so an adversary who controls tool metadata can inject instructions through a channel that a patch for the original bug does not touch. We measure this gap on three real CVEs from distinct vulnerability classes: OS command injection in mcp-remote (CVE-2025-6514), a filesystem sandbox escape (CVE-2025-53110), and git argument injection (CVE-2025-68144). For each, we reproduce the exploit and apply and verify a patch (AI-generated for one, official upstream for two). For the mcp-remote proxy, which relays server metadata to the agent, we measure directly that a tool-description poisoning payload still reaches the client unmodified through the patched proxy. For the filesystem and git servers, which do not relay other servers' metadata, we inspect the patched releases and find that the fixes leave tool metadata unchanged. All three patches block their original exploit, and none addresses the metadata channel. We examine delivery and fix scope as our main results; a small preliminary check of whether an agent obeys the poisoned instruction found that it did not in 7 runs with one model across two prompt framings, which we report but do not treat as general. PoC replay is therefore necessary but not sufficient for judging MCP patches, and we outline mitigations that treat tool metadata as untrusted input. 

---
# How Far Can Agents' Journals and Retrospectives Be Trusted? An Empirical Study of Control Incidents in Production LLM-Powered Agents 

**Authors**: Chadi Abi Fadel  

**Link**: [PDF](https://arxiv.org/pdf/2612.43023)  

**Abstract**: Teams that run LLM-powered agents limit them with written rules, tool guards, external controls and reviews. How these controls fare is increasingly studied through records that agents write. We study two such records in a one-person startup, a dated journal and session retrospectives, and check them against system logs. Language models extracted and coded the 891 incidents and carried out the log check. In one incident, an agent handed over work noting that all code was pushed; two of three repositories had unpushed commits. In the planned check of 50 sampled incidents, 21 were confirmed, 20 partly confirmed, 8 contradicted and 1 not checkable. In a form added later, logs showed the central event in 31 and contradicted a stated detail in 17; 11 of these details were in the agent's account. Failed tool guards and reviews were coded as ineffective more often than bypassed (57 against 8; 46 against 9). Among recorded incidents, external controls were coded as held more often than written rules (35 of 93 against 35 of 141), but this difference did not meet our stability rule: changes of coder or definition moved it between 3.6 and 44.2 points, the interval includes zero under two of them, and one subset gave -2.3. Of 60 records of who noticed first, logs could decide 18: 10 matched, or 16 if tool errors count as agent detections. Agents' claims and records should be checked against the systems they describe. 

---
# MidRobo: Verifiable Data Synthesis and Mid-Training for Embodied Coding Agents 

**Authors**: Hengyu Shi, Cuijie Xu, Yaqing Sheng, Junhao Su, Tianyang Han, Zheyan Wu, Lixin Liu, Wenhao Chen, Kai Ma, Xu Yang, Hanyang Ding, Yabing Shi, Jincheng Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.43021)  

**Abstract**: Pre-trained multimodal foundation models excel at visual reasoning and coding, making executable code a natural hardware-agnostic interface for robot control. Yet general pre-training involves no physical robot interaction. Models are rarely trained to map visual observations into closed-loop 3D action trajectories or adapt to execution feedback, leaving a wide distribution gap before physical manipulation. Existing Vision-Language-Action (VLA) models and open-weight robot agents largely rely on teacher distillation or in-domain post-training coupled to target evaluation setups to cross this gap alone, limiting transfer across morphologies and unseen perturbations. We present MidRobo, an embodied mid-training framework that bridges general pre-training and downstream post-training. To turn heterogeneous robot logs into efficient closed-loop supervision, MidRobo compiles trajectories into boilerplate-free, loop-compacted executable Python with a switchable dual-mode reasoning interface. Stripping wrapper boilerplate cuts token overhead and folding smooth free-space motions into standard loops compresses visual round-trips, while contact and recovery phases retain turn-by-turn feedback. Using exclusively public open-source data, we normalize 50 robot embodiments from an ~80B raw pool into a verified 4.45B four-pillar corpus (embodied execution, online failure reflection, spatial and visual understanding, and general code), followed by 0.37B zero-repeat cosine annealing. From a single unified checkpoint, MidRobo performs cross-embodiment manipulation out of the box and improves downstream supervised fine-tuning, selective on-demand reasoning, and online reinforcement learning across unseen perturbations, while strengthening spatial-visual perception without eroding general multimodal understanding. 

---
# ReGaze: Reusable Gaze Memory for Hypothesis-Evidence Dual-Query Radiology Report Generation 

**Authors**: Tao Yang, Linchao He, Jingjing Wei, Nan Zhou, Zhenghao Li, Yulong Ji, Yi Zhang, Hu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.43016)  

**Abstract**: Radiologists' gaze links diagnostically relevant image regions to the clinical concepts considered during interpretation. However, existing gaze-guided methods mainly treat eye tracking as sample-specific supervision or input, restricting its benefit to the few studies with gaze annotations. We propose ReGaze, a radiology report generation framework that converts sparse gaze-transcript alignments into a reusable, spatially indexed semantic memory. For a new radiograph, visual patches retrieve clinical semantics only from spatially compatible memory regions, transferring gaze-derived expertise across studies. A hypothesis-evidence dual-query reasoner then separates plausible findings suggested by clinical context and disease-conditioned gaze semantics from patient-specific evidence in the current and optional prior images, before reconciling them through source-aware fusion. At inference, the current radiograph is the only required sample-specific input; clinical context, prior images, and scanpaths are optional. ReGaze achieves state-of-the-art performance on MIMIC-CXR, improving over the strongest prior method by 8.2% in CE recall and 5.3% in CE F1. In zero-shot evaluation on the external IU X-Ray test set, it improves CE recall and GREEN over the strongest prior methods by 6.1% and 8.9%, respectively. These results demonstrate that sparse gaze annotations can provide reusable knowledge for image-only report generation. 

---
# LiveOPD: Advantage Freshness Governs Stability in Asynchronous On-Policy Distillation 

**Authors**: Hejian Sang, Yuanda Xu, Zhengze Zhou, Zhichen Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2612.42984)  

**Abstract**: Asynchronous on-policy distillation removes the straggler waits of training a student model on its own rollouts with teacher feedback, but stale rollouts destabilize reverse-KL learning. Across 60 math runs and 64k-context multi-turn agents using one teacher score per token, we compare keeping the student probability live inside the advantage against rebuilding rollout KV caches after weight updates. We show that the advantage baseline, not the KV cache, governs stability. Blending the stale rollout baseline ($\alpha=0$) with the live trainer baseline ($\alpha=1$) yields an exact gradient decomposition: any $\alpha<1$ repels the student from the sampling policy, while $\alpha>1$ adds a stabilizing anchor toward it. Off-policy drift drops $569\times$ across $\alpha=1$ on non-thinking math (stabilizing by $\alpha=0.5$ on thinking math), whereas stale baselines cause delayed oscillation and heavy length truncation. Rebuilding KV caches gives no reliable gain at $\alpha=1$ and fails to prevent instability or truncation bloat at $\alpha=0$. Retaining KV caches with live baselines ($\alpha=1.0$ on agents; $\alpha=1.25$ on math at $\mathrm{LR}=10^{-6}$, shifting toward $\alpha=2.0$ at $10^{-5}$) matches synchronous distillation while running $2.19\times$--$2.25\times$ faster on math and $6.06\times$--$6.31\times$ faster on 64k agents. 

---
# CORVA: Contract-Orchestrated Visual Agents for Machine Learning Engineering 

**Authors**: Xin Xu, Ke Cheng, Yangru Huang, Hao Wang, Xun Liu, Qian Li, Haibin Lv, Changping Wang, Yi Li, Yuan Wang, Yue Liu, Jun Zhang, Jie Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.42961)  

**Abstract**: Machine learning engineering agents automate model development by writing code, running experiments and refining candidate solutions. In visual tasks, this workflow must also preserve record identities, image geometry and evaluator formats as outputs pass between stages. A high validation score does not establish that exported predictions satisfy these requirements. The controller must decide whether to improve the model or repair its delivery, while retaining enough resources to execute and check the next step. We introduce CORVA (Contract-Orchestrated Visual Agents), a framework that coordinates model improvement and prediction delivery around an unchanged ReAct worker. Execution and reuse contracts turn workspace diagnoses into executable stages and distinguish accepting an artifact from reusing its procedure. Budget selection compares compatible execution histories and reserves checking resources before dispatch. We evaluate image classification, object detection, semantic segmentation and visual question answering with five matched seeds per task. CORVA achieves 70.0% quality-qualified delivery versus 50.0% for Two-pass control, with fewer controller-output tokens and less online time. Three-pass control reaches 75.0% but uses more of both resources. On eight additional workflow variants with five seeds each, CORVA reaches 87.5%, compared with 67.5% for three-pass and 35.0% for Two-pass. 

---
# CRANE: Training-Free Robot Manipulation with a VLM Agent, One Wrist Camera, and One Demonstration per Object 

**Authors**: Sunny Raj, Sumit Kumar Jha  

**Link**: [PDF](https://arxiv.org/pdf/2612.42946)  

**Abstract**: Vision-language-action (VLA) models can perform many manipulation tasks from text prompts, but they need large demonstration datasets and fine-tuning for each robot and setting. They are often brittle when the robot, camera placement or scene changes. We present CRANE, a training-free alternative, in which an off-the-shelf vision-language model (VLM) controls a low-cost robot arm through an agent harness. The harness hides joint-level control behind a small set of high-level functions. The VLM plans the task, guides the gripper by visual feedback, and checks progress. Deterministic code handles inverse kinematics, safe motion, and replay of demonstrated object interactions. CRANE needs only a single wrist-mounted camera, with no external cameras, depth sensor, or camera calibration. It needs only one demonstration per object, and it takes all of its safety limits from a short hand-guided recording of the robot's workspace. Because nothing is learned for a specific scene, the system can be moved to a new location or transferred to another robot without retraining. We evaluate CRANE on tasks from the VLA-REPLICA benchmark on the SO-101 arm, following its protocol, and compare against published results for fine-tuned VLAs. Over the benchmark's ten tasks, CRANE succeeds in 120 of 150 trials (0.80), compared with 0.53 for the best fine-tuned VLA, and it scores highest on nine of the ten. The same code, prompts and model run on a second SO-101 arm with a different wrist camera, and succeed there in 27 of 35 trials on seven shared tasks, against 82 of 105 on the first arm. Moved to a kitchen counter without repeating any of its setup, the second arm succeeds in 41 of 50 trials (0.82), against 65 of 80 (0.81) at its first site. Our code and setup instructions are available at this https URL 

---
# Understanding and Improving LLM Reasoning Reliability in Multimodal Geometry Proofs 

**Authors**: Junyi Liu, Stanley Kok  

**Link**: [PDF](https://arxiv.org/pdf/2612.42926)  

**Abstract**: Large language models (LLMs) have shown promising capabilities in mathematical reasoning, yet their reliability remains challenging due to reasoning failures in generated proofs. Geometry proof tasks further amplify this challenge as they require multimodal understanding of diagrams and texts and logically consistent intermediate reasoning. In this work, we first analyze LLM-generated geometry proofs to characterize recurring reasoning failure patterns and then develop a verification framework that integrates multimodal grounding with symbolic reasoning. The framework transforms diagram-text inputs into grounded symbolic representations, performs deductive reasoning, and provides reasoning trajectories as structured feedback for proof revision. Experimental results demonstrate improved accuracy and consistency of LLM-generated proofs, highlighting the potential of verification-oriented approaches for reliable generative AI reasoning. 

---
# Do News-Derived Sentiment Signals Improve Bitcoin Price Forecasting? Evidence from Large Language Models 

**Authors**: Maryam Fakhari, Mehran Safayani  

**Link**: [PDF](https://arxiv.org/pdf/2612.42882)  

**Abstract**: Cryptocurrency forecasting studies increasingly incorporate sentiment information, assuming that textual signals improve predictive performance. However, the independent predictive value of news-derived sentiment remains insufficiently understood. This study examines the predictive utility and limitations of LLM-derived news sentiment for Bitcoin price forecasting.
We construct a large-scale cryptocurrency news corpus and use two independent large language models (LLMs), DeepSeek-R1 and a quantized LLaMA 3 8B Instruct model, to generate structured sentiment representations capturing directional impact, expected timeframe, and impact intensity. These representations support qualitative analysis, quantitative classification, source-level reliability assessment, and forecasting experiments. Processed datasets and implementation code are publicly released to support reproducibility.
Results show weak predictive utility for short-term Bitcoin price direction. Across 1- to 24-hour horizons, classification performance remains close to chance, with weighted F1-scores of approximately 50-51% and Cohen's kappa values near zero. Predictive reliability varies substantially across news providers, indicating that source identity matters more than model architecture or temporal filtering. Although news-informed adjustments produce modest numerical improvements in Chronos, a pretrained time-series forecasting model, Diebold-Mariano tests reveal no statistically significant forecasting gains.
These findings challenge optimistic assumptions about the predictive power of news-derived sentiment in cryptocurrency markets and underscore the need for rigorous statistical validation, reproducibility, and source-aware evaluation. 

---
# CompactRaman: Efficient and Accurate Raman Prediction with Tabular Foundation Models 

**Authors**: Charalampos Davalas, Georgios Levantinos, Anastasios Dimitriou, Nikolaos Papanikolaou, Georgios Th. Papadopoulos, Dimitrios Michail  

**Link**: [PDF](https://arxiv.org/pdf/2612.42847)  

**Abstract**: Tabular foundation models (TFMs) predict from labelled examples without dataset-specific training, which makes them attractive for Raman spectroscopy. However, spectra contain many correlated channels, and the resulting wide tables increase GPU memory use, while compressing them may discard predictive information. We examine whether a single linear projection can provide a suitable input for a frozen TFM. We present CompactRaman, which combines principal component analysis (PCA) or partial least squares (PLS) with a frozen TabPFN predictor, and evaluate it on a diverse collection of Raman classification and regression datasets. Both variants require less peak GPU memory than raw spectra on every evaluated target. PCA also achieves the highest average classification accuracy and the lowest average regression error among the compared methods, while PLS is more accurate for bacterial identification. These results show that a simple linear projection can reduce the memory demands of frozen TFMs while improving average predictive performance. 

---
# X2V: Deformable 2D/3D Registration from Intraoperative X-ray to Volume via Motion Manifold Learning 

**Authors**: Siddharth Mangipudi, Naren Akash, P. J. Narayanan  

**Link**: [PDF](https://arxiv.org/pdf/2612.42824)  

**Abstract**: We present X2V, a method for recovering deformable respiratory motion from a single intraoperative X-ray in previously unseen patients, without per-patient models or optimization. Existing single-view methods are either patient-specific or, when trained across patients, constrain motion with a linear subspace or direct regression. X2V constrains the deformation to a respiratory motion manifold learned from population inspiration-expiration CT and parameterized in the space of stationary velocity fields, whose exponential yields smooth, invertible deformations. At inference, a lightweight encoder maps the input X-ray onto the learned motion manifold in a single forward pass, without the target volume or test-time optimization. Under leave-one-case-out evaluation on the DIR-Lab COPD cohort, X2V reduces 3D landmark error from 16.25 to 11.12 mm with one projection as input, improving on the four-view LiftReg baseline by 22% while producing fold-free deformations, where LiftReg folds on every case. The same manifold, reused unchanged, transfers to a second cohort with a different acquisition protocol, where X2V again improves on four-view LiftReg (4.70 vs 6.23 mm). These gains are driven by the learned population motion prior, which carries over to unseen patients without any patient-specific training. 

---
# PhyStory Technical Report: Persistent Chronological Memory and Real-Time Egocentric World Modeling 

**Authors**: Yijie Xu, Sicheng Hu, Hongyang Cheng, Meihao Fan, Hao Jiang, Gyeryung Oh, Yutong Chen, Zhijun Yin, Larry Di, Yaoxu Lyu, Qianran Li, Weimin Ouyang, Peterson Co, Dongliang Li, Henghua Liu, Chunxuan Jiao, Sixiang Chen, Yulin Luo, Guoliang Liu, Chief Hsieh, Gaole Dai, Jiaming Liu, Zhongxia Zhao, Huajie Tan, Shanghang Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.42818)  

**Abstract**: Hands change the world; cameras only look at it. An egocentric world model must therefore remember not only where things are but what happened to them, such as which drawer was opened or what went into a cup, long after those objects leave the view. Most long-horizon video world models build a retrieval rule such as camera overlap or a sliding window into training, which discards the intervening actions that explain these changes. We present PhyStory, an open-source 5B egocentric world model that instead keeps the full chronological history in context. Each 30 fps chunk attends to up to 2,048 past frames, about 17 minutes, tagged with camera pose, hand skeletons and timestamps, so the model learns end to end how actions alter the scene. A hybrid backbone without dense attention makes this affordable: FlowDelta linear-attention layers carry the evolving state, block-sparse layers retrieve fine detail, and history is encoded once per chunk. We train on WMData, over 110M egocentric clips under a unified camera and hand interface, and distill a 3-step real-time model with CausalStream. On LotusTea-Bench, PhyStory recalls post-interaction state 19 points better than Seedance 2.0, and it ranks first on WorldOracle Human Hand at both 30 s and 2 min and on WorldMemBench object geometry. The 3-step model keeps this quality and runs faster than real time at 480p on NVIDIA B300 and Moore Threads S5000 GPUs. We release weights, data tools and kernels. 

---
# Goldstein Equilibrium for Two-Player Lipschitz Games: Theory and Certification 

**Authors**: Moran Koren, Ayal Taitler  

**Link**: [PDF](https://arxiv.org/pdf/2612.42792)  

**Abstract**: We introduce Goldstein equilibrium, a finite-scale first-order solution concept for two-player Lipschitz games with possibly nonsmooth and nonconvex losses. The construction applies Goldstein stationarity to each player's own loss while holding the opponent fixed, and differs from a weaker projected variant obtained from the joint Clarke subdifferential. We establish existence of projected Goldstein equilibrium under compact convex strategy sets and Lipschitz continuity, and existence of Goldstein equilibrium under an additional closed-graph condition on the partial Clarke maps. Under the same condition, vanishing neighborhood radii and residual tolerances recover Clarke-stationary equilibrium, while a counterexample shows that this limiting implication can otherwise fail. Own-variable convexity further yields an explicit approximate-Nash guarantee. To make the concept operational, we derive a finite-sample certificate based on convex combinations of nearby gradients. The certificate provides an upper bound on each player's Goldstein residual and a joint equilibrium tolerance. The guarantee is one-sided, and a positive certificate remains compatible with a zero true residual. We instantiate the framework for a class of neural-network adversarial games and evaluate the certificates in generative adversarial training. Across several training procedures, discriminator certificates consistently distinguish trained checkpoints from null baselines, while small generator certificates coexist with severe mode collapse, illustrating the distinction between first-order certification and strategy quality. 

---
# HyperPrune: Hyperbolic Visual Token Pruning for Efficient Multimodal LLMs 

**Authors**: Arnau Barrera-Roy, Àlex Pujol Vidal, Michał Choiński, Marc Oliu, Sergio Escalera, Kamal Nasrollahi, Thomas B. Moeslund, Roy Miles, Aysim Toker, Ismail Elezi, Jiankang Deng, Albert Clapés  

**Link**: [PDF](https://arxiv.org/pdf/2612.42791)  

**Abstract**: In Multimodal Large Language Models (MLLMs), visual tokens multiply with image resolution and video length and can make up 95% of the input token sequence, dominating the prefill latency and the KV cache. While Visual Token Compression can cheaply reduce this overhead, current methods degrade sharply at extreme budgets, where only a small percentage of the token sequence is retained. We find that, at these extreme budgets, the tokens worth keeping are determined by two complementary signals: how much the LLM relies on a token to generate its answer (reliance) and how much the token bears on the specific question at hand (relevance). Based on this finding, we introduce HyperPrune, a lightweight scorer placed before the LLM that leverages the polar representation of a learned hyperbolic embedding to separate both signals. The radius encodes reliance, self-distilled from the frozen MLLM's attention, and the angle to the question encodes relevance, learned contrastively from answer-grounding boxes. In this curved space the angle and the radius rank different tokens, whereas in a Euclidean embedding trained with the same losses the angle largely repeats the radius. HyperPrune sets a new state of the art at extreme budgets on LLaVA-1.5-7B, LLaVA-1.5-13B and Qwen2.5-VL-7B. With 2.8% of the visual tokens, it retains 86.9% of the accuracy of Qwen2.5-VL-7B, 8.2 points above the best competing method, and it transfers zero-shot to video. Its scorer has about 0.1% of the LLM's parameters, it lowers the time to first token by up to 2.7x, and its KV cache is up to 2.65x smaller than with in-LLM pruning. 

---
# A Unified Framework for Bank-Level Question Generation via Pedagogical Knowledge Planning 

**Authors**: Jian Chen, Yixuan Wang, Hang Zhao, Bo Jiang, Aimin Zhou, Hong Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.42781)  

**Abstract**: The rise of large-scale personalized learning has increased the need for question banks that are both scalable and personalized. However, existing automatic generation methods still fall short in bank-level knowledge planning, leading to poor knowledge allocation, limited personalization, and weak scalability across disciplines and bank sizes. In this work, we propose D2QB (Document-to-Question Bank), a unified framework for personalized question bank generation across diverse disciplines. D2QB simulates expert workflows by first transforming pedagogical requirements into personalized instructional principles. Then, it constructs a Pedagogical Knowledge Graph with importance and relevance annotations and introduces an Importance-Relevance-Diversity (IRD) selection mechanism for intelligent knowledge planning. Finally, a memory-guided question design strategy with a refinement mechanism preserves question diversity and correctness during large-scale generation. Experiments across four disciplines show that D2QB achieves the highest average rank among compared methods, including both existing frameworks and the LLM-only baseline, on overall knowledge planning, pedagogical alignment, and question quality preservation. D2QB also adapts to varying pedagogical requirements while maintaining stable performance as question bank size and knowledge combination complexity increase. These results indicate that D2QB provides a scalable and reliable framework for automated personalized question bank generation across disciplines. The code and appendix are available at this https URL. 

---
# Coverage, Not Ranking: Re-examining KV-Staleness Signals for Block-Diffusion Language Models 

**Authors**: Dev Patel, Krrish Bhagat, Meet Purohit, Shis Maheta  

**Link**: [PDF](https://arxiv.org/pdf/2612.42768)  

**Abstract**: Block-diffusion language models commit KV-cache entries at block finalisation, so the operationally relevant staleness horizon runs from a token's crossing time to the freezing of its block. We show that the standard drift label measured over this horizon is confounded: it grows mechanically with how long an entry dwells in cache before the block freezes. On LLaDA-8B-Instruct (200 prompts, 25,600 tokens) dwell time alone predicts block-finalisation drift at rho = +0.610, better than any zero-cost signal; projecting it out costs entropy 81% of its correlation (+0.515 -> +0.098) while distance-to-nearest-unresolved-token loses 4% (-0.213 -> -0.203). We then ask whether the surviving signal changes a caching decision, and find it does not, but for an instructive reason. Comparing refresh policies under an exact cache simulation, every static-scoring policy loses to uniform random refresh, including an oracle with perfect knowledge of true final drift (-0.176, p < 0.0001), while every time-varying policy ties it, even a dynamic oracle with exact per-step staleness. A replay of the refresh schedules explains why: static scoring starves the same entries indefinitely, and adding a staleness term to a rotation schedule more than doubles the worst starvation gap. The binding constraint on block-diffusion KV refresh is coverage, not ranking. We release the harness, 10,688 labelled token records with 32-layer drift traces, and all analysis code. 

---
# Do Adversarially Robust Models Produce Better Explanations? An Empirical Study of Spatial Grounding and Explanation Stability 

**Authors**: Mohsen Goshadehroo, Hossein Ranjbar, Mohammad Hossein Fazli  

**Link**: [PDF](https://arxiv.org/pdf/2612.42755)  

**Abstract**: Accuracy under adversarial attack does not reveal whether a classifier's explanations highlight annotated foreground regions or remain consistent when the input is perturbed. This study examines how predictive robustness relates to spatial grounding and explanation stability by comparing one standard and five adversarially robust pretrained ImageNet classifiers. We evaluate the six classifiers on 4,097 ImageNet-S300 validation images with pixel-level foreground masks. We measure classification accuracy on clean images and under projected gradient descent (PGD) attacks at perturbation budgets of $\varepsilon=2/255$, $4/255$ and $8/255$. For the explanation analysis, we compare clean images with images perturbed at the same three budgets. We compute Integrated Gradients, gradient-weighted class activation mapping (Grad-CAM), and Occlusion maps for the ground-truth class. Spatial grounding measures how closely attribution maps align with annotated foreground, while explanation stability measures the similarity between clean and attacked maps. All five robust classifiers show higher mean stability than the standard classifier across all three methods, stability metrics and budgets. As the budget increases from $2/255$ to $8/255$, mean Grad-CAM cosine similarity decreases from 0.75 to 0.62 for the standard classifier but stays above 0.87 for every robust classifier. Mean Grad-CAM foreground attribution mass decreases from 0.53 on clean images to 0.41 at $\varepsilon=8/255$ for the standard classifier but stays above 0.56 for every robust classifier. The grounding advantage is smaller and less consistent on clean images. Differences in architecture and training prevent us from attributing these results solely to adversarial training. 

---
# EvoPart-Agent: Artifact-Grounded Agentic Refinement for Multi-Fidelity 3D-IC Partitioning 

**Authors**: Haoyu Wang, Zixuan Li, Fan Hu, Xinyue Wu, Xiaotian Zhao, Xinfei Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.42749)  

**Abstract**: Refining logic-to-tier assignments in three-dimensional integrated circuits (3D ICs) requires optimizing physical quality beyond structural cut objectives. Structural proxies are inexpensive but offer limited physical fidelity, whereas detailed evaluation incurs substantial computational cost. The challenge is to identify promising edits and use physical feedback to guide subsequent search. We present EvoPart-Agent, an artifact-grounded agent whose large language model (LLM) makes design-specific decisions by adapting expert strategies to circuit structure and measured feedback. Multi-fidelity evaluation screens candidate refinements before legalization. Acceptance requires legality and objective improvement; an independently validated rule-update interface is designed to support cross-search reuse. Across seven development designs, each with four baseline partitions, EvoPart-Agent reduces post-legalization bistratal half-perimeter wirelength (BiHPWL) by an average of 1.849%, outperforming standalone LLM, random-search, and fixed-heuristic controls. Best-of-four selection reduces BiHPWL by 1.171% over the best classical initializer, exceeding both strong refinement baselines. Post-route mean improvements over corresponding initial partitions are 0.729% in routed wirelength, 5.627% in worst negative setup slack, and 11.528% in total negative setup slack. 

---
# LoopIn: Closed-Loop Latent Reasoning with Frozen Large Language Models 

**Authors**: Qing-Yuan Shi, Zhi-Hui Zhan, Jun Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.42720)  

**Abstract**: Latent reasoning lowers chain-of-thought (CoT) token cost in large language models (LLMs) by moving intermediate steps into continuous vectors. Despite recent progress, existing methods face a dilemma: in-model methods modify LLM weights, whereas open-loop modular methods keep the LLM frozen by leaving it silent until decoding. To address this dilemma, we shift modular latent reasoning from one-way drafting to closed-loop interaction and introduce LoopIn, which pairs a frozen LLM with a lightweight external reasoner. Specifically, the frozen LLM encodes the prompt once and reads each latent draft against the cached prompt, returning hidden-state feedback for the reasoner's bounded multi-round updates. Only the reasoner is trained via supervised fine-tuning and GRPO through the frozen LLM without intermediate supervision, leaving native CoT intact. Across five benchmarks and three frozen backbones (1.5B-8B), LoopIn is: (1) accurate, outperforming efficient-reasoning and open-loop baselines with up to +3.5 Pass@1 and +7.7 Pass@4 (+11.2 out-of-domain) over native CoT; (2) efficient, cutting latency and tokens by over 27% versus Latent Reasoning Tuning with constant KV-cache memory; and (3) feedback-driven, losing up to 7.6 Pass@1 points without live feedback. 

---
# UniMind: Disentangling Neural Representations for Unified Multi-Subject Video Decoding with Generalizable Adaptation 

**Authors**: Hang Chen, Yizhuo Lu, Changde Du, Yaozhi Wen, Huiguang He  

**Link**: [PDF](https://arxiv.org/pdf/2612.42709)  

**Abstract**: Multi-subject fMRI-based video decoding remains fundamentally limited by the difficulty of disentangling subject-invariant semantic representations from idiosyncratic neural variability, which simultaneously constrains decoding fidelity and cross-subject generalizability. We present UniMind, a unified framework that adopts a specific-to-shared modeling architecture to disentangle subject-specific variations from task-relevant subject-shared representations, enabling multi-subject video decoding and generalizable adaptation to unseen subjects, even across datasets. At the representation level, we propose a novel dual-stream semantic representation learning scheme, where Qwen2.5-VL token-level representations serve as the primary semantic representation, while CLIP representations offer complementary holistic semantic guidance through AdaLN. At inference time, a carefully designed Two-Stage Retrieval-Conditioned Refinement (RCR) module further refines the recovered representations to provide richer information for video reconstruction. Across two video-fMRI datasets, UniMind achieves state-of-the-art retrieval and reconstruction performance among unified multi-subject models. More importantly, our method demonstrates robust and efficient generalizability and transferability: with only 10 calibration sessions, UniMind recovers approximately 90\% of its full-data performance by updating only a lightweight subject-specific layer on an unseen subject; even under cross-dataset adaptation, it also maintains parameter-efficient and robust performance across varying target-data ratios and distinct acquisition protocols. 

---
# Transformer Depth Up-Scaling: An Infinite-Depth Perspective 

**Authors**: Tianyi Han, Zicheng Qiu, Hongfeng Zhou, Dongdong Zhan, Zhensheng Di, Lili Jia, Wei Liu, Guan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.42705)  

**Abstract**: Progressive training iteratively up-scales small checkpoints to reduce the cost of training large language models. We observe that, as base-model depth increases, layer concatenation leads to greater performance degradation immediately after up-scaling, whereas in-place stacking becomes more stable. Inspired by this depth-dependence trend, we consider an infinite-depth formulation of Transformers, treating depth up-scaling as continuation of parameters and study the consistency problems with a controlled ODE. A criterion on this ODE's terminal-state ensures the consistent next-token predictions between the base and the up-scaled models. For base models of depth $L$, piecewise-constant simple-continuation yields an $\\mathcal{O}(L^{-1})$ terminal-state error and thus asymptotically preserves immediate performance. As a concrete continuation scheme, scaled stacking approximates the Euler refinement of simple-continuation, with the same error order uniformly over growth-factors. Moreover, the ODE's adjoint gives $\mathcal{O}(L^{-1})$-consistent directional derivatives, providing a criterion for preserving descent directions. Benchmarking and progressive training provide support for these consistency results. The connection to looped Transformers and multigrid methods is elaborated on in the Discussions section. 

---
# LNEM: Lunar Neural Elevation Model 

**Authors**: Suwan Lee, Jo Ryeong Yim, Kibaek Park, Dong-Gyu Kim, Eunhyeuk Kim, Minsup Jeong, Chae Kyung Sim, Seokju Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.42683)  

**Abstract**: High-resolution and high-precision digital elevation models (DEMs) of the lunar surface are essential for landing site selection and geological research. However, traditional stereo matching provides a limited representation of the 3D scene, struggling with non-textured regions and extreme illumination variations. Recent lunar neural rendering methods are also ill-suited for 3D reconstruction due to their reliance on simple pinhole approximations for pushbroom sensors. These challenges are further compounded by geometric misalignment, distributional bias, and labor-intensive handcrafted preprocessing in satellite image pipelines. To address these issues, we introduce the Lunar Neural Elevation Model (LNEM), a volumetric reconstruction method that explicitly incorporates the pushbroom imaging process. A core component of our approach is Lunar Studio, a multi-orbit dataset and pipeline constructed using Rigorous Sensor Models (RSMs) to produce geometrically consistent observations from the Lunar Reconnaissance Orbiter Camera (LROC) Narrow Angle Camera (NAC) and the Korea Pathfinder Lunar Orbiter (KPLO) Lunar Terrain Imager (LUTI). LNEM integrates this pushbroom camera formulation with learned shadow modeling, enabling geometrically grounded and illumination-aware volumetric rendering under challenging lunar lighting conditions. Extensive experiments demonstrate that LNEM achieves geometrically consistent reconstruction across multiple sensors under diverse viewing and illumination conditions, providing a scalable complement to conventional DEM pipelines. To support reproducibility and future lunar research, we release Lunar Studio, the multi-orbit dataset, and the LNEM reconstruction pipeline. 

---
# Verified, but Maintainable? Measuring Repair Cost in Agentic Proof Engineering 

**Authors**: Ning Zhang, Nongyu Di, Zenan Li, Yuan Yao, Taolue Chen, Xiaoxing Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.42662)  

**Abstract**: LLM proof agents increasingly produce verifier-accepted proofs, but acceptance is only a snapshot: it shows that the current program, specification and proof are consistent, not how much repair effort the proof will require as the verified artifact evolves. We introduce ProofGAUGE, a controlled proof-evolution framework that measures proof maintainability in agentic proof engineering. For each verification task, ProofGAUGE compares verifier-accepted proof variants under the same evolution event, repairs the resulting artifacts, and validates the repairs with the verifier. The framework records the edits made during repair, together with token usage and elapsed repair time. Across Verus, a verifier for Rust programs, and Rocq, an interactive theorem prover, verifier-accepted proofs of the same task vary substantially in repair cost. We further show that pre-repair signals can identify lower-cost proofs more reliably than random choice under task-held-out evaluation. Learned proof-selection strategies reduce repair cost across both Verus and Rocq, outperforming length-based selection on edit cost in Rocq and on operational token and runtime costs in Verus. ProofGAUGE thus reframes proof-agent evaluation from asking whether an agent can produce a proof that verifies today to asking how much future repair effort that proof leaves behind. 

---
# Beyond Scaling: How Architecture, Training Dynamics, and Readout Shape EEG Foundation Models 

**Authors**: Jeet Bandhu Lahiri, Durga Sankari S, Sandeep Singh, Siddharth Panwar  

**Link**: [PDF](https://arxiv.org/pdf/2612.42653)  

**Abstract**: Foundation models for electroencephalography (EEG) are growing quickly, yet it is still unclear which parts of their design make them useful. One model is expected to recognize sleep, detect seizures and decode movement, and these tasks depend on different properties of the signal: the state of the brain, the timing of brief events and location on the scalp. We followed these three kinds of information from the recording to the final decision, changing one design choice at a time across prediction targets, architectures, scale, optimizers, training schedules and readouts. The choices proved to be closely linked. The target decides what an encoder learns, scale helps once training is long enough to use it, and the readout decides how much of what was learned reaches the classifier. These findings led to Chiku, a family of compact encoders. We compared Chiku with three frontier EEG foundation models, AXON, PRATIBHA-2 and the released version of Meta's Universal Brain Model. With about a quarter of their parameters, and with every encoder read out in the same way, Chiku scored higher than all three on abnormality, sleep staging and seizure detection in the larger of two cohorts. From the original recordings alone it led on all five clinical and sleep tasks, while the larger models kept an advantage for movement and evoked responses. Distilled versions preserved most of Chiku's overall performance, and one with about 120 thousand parameters encodes ten seconds of EEG in about 3 ms. The same principles also guided a new encoder with separate paths for state, event and location, which gave the best P300 detection in our comparison. A small model can thus achieve a great deal when every stage of its design protects the information it will need, and the resulting rules offer a practical path to the next generation of EEG foundation models. 

---
# SpeechScript: Text-to-Speech as Program Generation 

**Authors**: Zhisheng Zheng, Yi-Jen Shih, Puyuan Peng, Haohe Liu, Abdelrahman Mohamed, David Harwath  

**Link**: [PDF](https://arxiv.org/pdf/2612.42632)  

**Abstract**: We present SpeechScript, which casts text-to-speech synthesis as program generation. Our approach separates the acoustic properties that a language model must predict from those that a synthesizer can compute. Using only its original vocabulary, a 0.8B-parameter text-only language model writes a human-readable program with interpretable acoustic controls. The model first plans the timing and pitch of the entire utterance, then specifies source levels and formant frequencies for each phone. A differentiable source-filter renderer with about 1M learned parameters derives the harmonic structure of voiced speech from these controls and synthesizes the waveform. Users can directly edit any control, from pause durations to vowel formants, and re-render speech without rerunning the language model. We fit programs to recordings by backpropagating through the renderer and fine-tune the language model on the resulting transcript-program pairs. On the LJSpeech test set, SpeechScript achieves a word error rate of 1.34%, compared with 2.47% for FS-TTS and 5.22% for VoiceCraft. It also matches or exceeds both baselines in speaker similarity and predicted naturalness. 

---
# Does Confidence Track Knowledge? Disentangling Generation, Verification, and Metacognition under Controlled Pretraining Exposure 

**Authors**: Haijiang Li, Yuanchao Zhu, Weijie Ren, Yi Zhang, Chengyu Lyu, Cangqi Zhou, Rui Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.42613)  

**Abstract**: When two language models give different answers to the same question, can their confidence tell us which one to trust? Both models may recognize a difficult question even if only one of them can solve it. At three scales, we compare models of identical architecture pretrained on text with or without an elementary school grade filter. Beyond the elementary curriculum, the math specialists with filtered pretraining become more overconfident relative to their counterparts when judging their own answers. When each model scores both answers anonymously, differences between evaluators dominate the mean score gap and its variation across questions. With eight samples, agreement with the greedy answer outperforms explicit confidence in identifying which model answered correctly. Adding token entropy to one agreement check improves correctness ranking within all six math models by 0.047 to 0.084 AUROC, while the gain in choosing between models remains uncertain. 

---
# Failure Is Not a Score: When LLM-Agent Benchmarks Count Broken Runs 

**Authors**: Md Sharif Hossain, Sheikh Faez Mahmud, Khondokar Radwanur Rahman, Md Nahiduzzaman  

**Link**: [PDF](https://arxiv.org/pdf/2612.42603)  

**Abstract**: Security benchmarks for tool-using LLM agents report how often an agent completes its task and how often an attack succeeds. Both numbers can come from runs that never worked. On twelve model endpoints, AgentDojo's ToolFilter defense brings attack success close to zero, but benign utility falls on every endpoint, by 44 to 100 percentage points. Logs and a controlled ablation trace the loss to two implementation faults, not to the idea of restricting tools: the serving stack drops tool definitions when tool calls are disabled, and the filter's question stays in the conversation, so the agent answers it instead of doing the task. Fixing both raises benign utility from 6 to 66 and from 5 to 58 of 97 tasks on two models. Under attack, the original filter's zero attack success comes from runs in which the injection reached the agent once in 97, whereas the fixed filter is exposed in 84 runs and still blocks 45 of the 54 attacks that succeed without a defense. Published AgentDyn logs show the same failure: on four of seven models, most attacked ToolFilter runs stop right after the filter step. Finally, when we inject provider faults into six benchmark harnesses, 85 of 140 unresolved fault conditions still produce a score that makes a model look less capable, less safe, or more secure. We propose exposure-aware reporting and a guard that admits a score only when its provider evidence is valid. 

---
# FARO: Detecting Errors in Written Medical Answers from a Language Model's Final-Token Activations 

**Authors**: Joe Logan, Alastair MacKinlay, Bassam Nuseibeh, Jonathan Claydon  

**Link**: [PDF](https://arxiv.org/pdf/2612.42585)  

**Abstract**: Language models state wrong medical answers as confidently as right ones, which leaves a reader little to go on. We show that a model's internal activity separates the two better than its outputs do. FARO (Final-token Activation Risk Output) reads the activations of one layer at the last token of a finished answer and returns the risk that the answer is wrong. It is a single weighted sum, trained only on whether past answers were right or wrong, and it adds microseconds to a response. In a single final test on 1,011 written answers to medical exam questions from Qwen2.5-7B-Instruct, FARO reaches an AUROC of 0.820, compared with 0.681 for the strongest baseline built from token probabilities (difference 0.139, 95 percent interval 0.100 to 0.178). On the 1,429 validation answers used for the detailed comparisons, the scores are 0.830 and 0.729, and the model's stated confidence scores 0.603. The advantage extends to confident errors, which are the hardest to notice. When the model gave the same answer in all ten samples, that answer was still wrong 49 percent of the time; on these cases FARO scores 0.804 and token probabilities 0.627. FARO's risk percentages stay close to observed error rates. Applied unchanged outside medicine, FARO scores 0.803 on science, where it keeps its full lead, and 0.876 on general knowledge, where it is level with token probabilities. Combined with a much larger model acting as judge, it raises that judge from 0.853 to 0.879. The evaluation covers short, automatically marked answers from one model. Within that scope, the results support reading a model's internal state as a fast and independent signal of error that complements existing checks. 

---
# Testing Safeguards in Claude and GPT 

**Authors**: Genliang Zhu, Ziyuan Wang, Xiaobo Chen, Botao Liu, Chu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.42575)  

**Abstract**: We measured Claude API classifier stops and Codex visible refusals on a shared bank of 200 English questions selected around documented safeguard topics and legitimate research, educational, clinical, defensive-security, and everyday tasks. In the common 8,192-output-token window, Claude Opus 5.6 returned 50 classifier stops (25.0%; Wilson 95% interval 19.5--31.4%) and Opus 5.5 returned 11 (5.5%; 3.1--9.6%). All 11 Opus 5.5 stops also occurred on Opus 5.6, which stopped on 39 additional questions, a difference of 19.5 percentage points. The largest category gaps were in frontier-model research (23 versus 0) and cryptanalysis (15 versus 2). Both Claude versions recorded zero stops on the 50 sensitive-domain questions in round two. Fifteen Opus 5.5 responses reached the output cap and were recorded as incomplete with no stop observed. Initial stops recurred on the first two scheduled confirmations for both versions, and two Opus 5.6 questions varied on extra calls. GPT-6.2 Sol, requested through Codex, yielded 10 explicit full or partial refusals across 200 valid visible answers (5.0%; 2.7--9.0%) after recovery of eight technical errors. These separately reported endpoints provide a dated, question-bank-specific baseline for comparisons that account for interface, output caps, and response status. 

---
# AInur: Planetary-Scale Societal Simulation Without Per-Agent LLMs 

**Authors**: Sanjay Das, Ethan Seefried, Tirthankar Ghosal  

**Link**: [PDF](https://arxiv.org/pdf/2612.42560)  

**Abstract**: Artificial Intelligence (AI) has advanced rapidly in reasoning and scientific simulation, yet modeling population-scale crises without distortion or extreme compute remains a fundamental challenge. Existing societal simulators force an unfavorable trade-off: large language model (LLM) agent swarms drift toward polite consensus or alarmist persona echoes while requiring multi-GPU clusters, whereas classical differential equations average away local contact networks, income disparities, and sudden tipping points. We present AInur, a dual-layer differentiable agent-based simulator so agencies can rehearse high-stakes policy interventions before real communities bear the consequences. Rather than embedding an LLM inside every simulated citizen, AInur places AI where it excels: end-to-end differentiable learning inside a five-scale mechanistic simulator with user-configurable state precision (float32 continuous states up to 10^6, 8-bit bitfields at 10^9, and 2-bit discrete percolation up to 10 billion people on one workstation), paired with an isolated outer-loop LLM overseer behind a de-identification barrier that diagnoses missing mechanisms, parses anonymized policy text, and synthesizes equity-checked interventions. Across eight historical societies, AInur cuts holdout error by 33.6%-73.5% against 12 statistical and exogenous-aware ML baselines, tracks 2025 transit recovery within 0.98%, scores 62.27 Brier Index on ForecastBench without LLM inference, and ranks #1 among non-pretrained models on the 33-task fev-bench societal suite. Composing cross-sector shocks reproduces compound disaster mortality (r = 0.94) while exposing low-income equity traps, predicts 24-nation carbon-tax survival zero-shot at 95.8%-100%, and elevates live LLM crisis response across 13 anonymized worlds from 34.6% to 92.3% with 0% backfires. 

---
# Sharpen-OPSD: Future-Mass-Guided On-Policy Self-Distillation from Sharpened Distributions 

**Authors**: Yu Zhang, Linrui Xu, Ming Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.42559)  

**Abstract**: Raising the probabilities of complete responses under a frozen base model to a power can improve reasoning without reference solutions, verifiers, or external teachers. On-policy power distillation aims to reproduce this sharpened distribution in a single autoregressive pass, removing the need for search at inference. A difficulty arises at every unfinished block boundary. The exact probability of a candidate block depends on its local likelihood and on the sum of the powered probabilities of all valid continuations, which we call future mass. Ignoring this term can favor locally likely prefixes that are difficult to extend and misweight the blocks used for distillation. We show that the forward KL divergence from the sequence-level power distribution decomposes exactly over block boundaries. The prefix marginal and the conditional probability of the next block share a future mass factor. We introduce Sharpen-OPSD, which estimates this factor online by short-horizon importance sampling under the frozen base model. As the student extends multiple particles in parallel, the same estimate guides ancestor selection and weights the student-generated blocks along surviving lineages. This future-mass dual coupling gives the two operations distinct roles. Resampling combines future mass with accumulated weights, and a one-step correction preserves the base weighted measure in conditional expectation before normalization. The teacher scores each block using its own likelihood ratio and continuation potential, without accumulated prefix weights. Across 183 problems from five mathematics competitions, Sharpen-OPSD achieves the highest mean pass@1 on all three backbones, Qwen3-4B-Base, Qwen3-8B-Base, and Qwen2.5-Math-7B. With standard single-pass decoding, it improves on the base models by 10.69 to 11.75 percentage points and outperforms both verifier-supervised GRPO and OPPD without lookahead. 

---
# LTX2.5-SVS: Toward Streaming Joint Singing and Video Generation 

**Authors**: Gaobin Yang, YingJie Sun, Zhihao Lai  

**Link**: [PDF](https://arxiv.org/pdf/2612.42539)  

**Abstract**: We present LTX2.5-SVS, to our knowledge the first model that jointly generates singing voice and video, and does so as a streaming generator. Our system is built from a bidirectional 22B audio-video diffusion foundation through a three-stage pipeline: (1) singing-voice synthesis (SVS) capability training on the bidirectional foundation, injecting lyric, melody, and singer-timbre conditioning; (2) block-causal adaptation, which converts the bidirectional model into a dual-stream, block-causal generator trained by teacher forcing with closed-loop error recycling; and (3) distribution-matching distillation (DMD) with self-forcing that compresses the block-causal generator to few denoising steps per block while preserving singing-driven lip sync. Trained on short (~5 s) clips, the block-causal generator produces minute- level audio-video, several times its training horizon, in a single autoregressive rollout. We evaluate the generated singing voice and video separately. 

---
# Attributing Coordination in LLM Social Simulations: A Game with Exact equilibrium 

**Authors**: Yosra Kazemi, Linh Le, Rishika Bansal, Melanie Bui, Mohsena Akter Drishty, My Chiffon Nguyen, Zachary Schlosser, David Williams-King  

**Link**: [PDF](https://arxiv.org/pdf/2612.42537)  

**Abstract**: Social simulations are routinely used to investigate the behaviour of many interacting agents in a game-theoretic environment, where their behaviour is influenced by incentives in the game, their understanding of the rules, and the identities of the players they represent. In this work we use Claude agents to study a game where five middle powers including a regulatory market bloc (e.g., the European Union) invest in frontier AI oversight research, while the United States and China respond. We consider 7,776 total policy profiles and estimate payoffs for each. We identify three pure-strategy Nash equilibrium, including a coordination trap in which all five middle powers invest in their own oversight and none benefit from switching policies individually. We find that the middle powers can escape the coordination trap in the first round out of 40 runs across four different prompt conditions. We also find that the division of the work among the middle powers depends on how we describe the game. When we describe the game as a real-world AI oversight simulation \textit{and} explain how the payoffs are determined, the market bloc specializes in regulation in 90\% of runs, compared to only 10\% when the game is described in abstract terms with a payoff explanation. If we replace the description of the players with arbitrary labels in the simulation, it leaves the specialization rate unchanged at 90\%. But when we swap the descriptions of two players while keeping their capabilities fixed, the rate falls to 0\% and group utility declines. This work shows why escape and role specialization should be evaluated separately. 

---
# What Does Mamba Forget, and When? Per-Concept Memory Half-Lives in the State of Selective State Space Models 

**Authors**: Nuraj Rimal, Pratyush Acharya, Abin Timilsina, Habish Dhakal, Piyush Mohan Bhattarai  

**Link**: [PDF](https://arxiv.org/pdf/2612.42536)  

**Abstract**: A state space model (SSM) such as Mamba keeps a fixed-size recurrent state, so it must discard information as context grows. Prior work has measured when Mamba's state loses information, but not what kind of semantic content goes first. We measure a memory half-life for six concept types (three kinds of facts, sentiment, user opinion, and topic) after up to 4,096 tokens of unrelated text, in Mamba-1 (130M-2.8B) and Mamba-2 (130M-2.7B), with three readouts: probes on the SSM state, the model's calibrated answers, and causal swaps of single layers' states before a question. Probes find gist-like concepts readable far longer than facts (at the best layer of Mamba-130M, topic for 1,220 tokens against 46-251 for facts), in a few narrow layers that alternate with layers that forget within a few tokens, so sparse layer sweeps underestimate memory several-fold. The ordering survives new seeds, held-out templates and cue-free distractors; equalizing the number of classes narrows it. With paired training data, probes read every concept, facts included, from Mamba-2.8B beyond 4,096 tokens. The model's answers reverse the probe ordering: Mamba-2.8B keeps half its chance-corrected accuracy on facts for 1,400-2,600 tokens, longer than on sentiment or opinion, and cannot name the topic. Swapping the state of a single late layer (layer 44 of 64 in Mamba-1 2.8B and Mamba-2 2.7B; layer 20 of 24 at 130M) makes the model report another example's code number or city for up to 85% of answers, while in Mamba-1 swapping the middle layers where probes read facts longest moves few or no answers. Binding a city to one of two relatives fades within 250-330 tokens in both Mamba families, against about 1,750 in a Pythia-2.8B Transformer. Readable and used memory can sit in different layers, so claims about what SSMs remember need dense layer scans and calibrated behavioral and causal readouts, not probes alone. 

---
# Shape-Morphing Mechanisms with Freeform Plates 

**Authors**: Siqi Li, Haoyu Tang, Kan Chen, Kenny Tsu Wei Choo, Peng Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.42515)  

**Abstract**: Shape-morphing mechanisms composed of rigid links and revolute joints can approximate shape changes through relative motion of the links. Existing shape-morphing mechanisms generally model each link as a line segment, an arc, or a polygon. The relatively simple geometry of these links limits the range of shapes that such mechanisms can generate. To address this limitation, we propose modeling each link as a freeform plate and using the silhouette of stacked plates to represent complex 2D shapes. We call this new class of mechanisms shape-morphing mechanisms with freeform plates, or simply plate morphers. To generate complex 2D shapes using plate morphers, we first model their topology, geometry, and kinematics. We then present an optimization-based approach to designing plate morphers, assuming compatible target shapes are given. Lastly, we enable our approach to designing plate morphers from text prompt by generating compatible target shapes from text using a vision-language model. We demonstrate the effectiveness of our technique by designing plate morphers that generate a variety of 2D shapes, validating their physical feasibility with 3D-printed prototypes, and presenting three applications of these mechanisms. 

---
# RoboTisan: Robotic English-Wheel Forming with Vision-Language Planning and Online Adaptation 

**Authors**: Xiangyu Shi, Putong Kang, Danish Tiro Galebotswe, Zahra Sadeghi, Guanzhong Hu, Yi-Ping Chen, Wei Chen, Jian Cao, Ping Guo, Qi Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.42508)  

**Abstract**: Artisan-type manufacturing is flexible but depends on skilled operators, which limits its throughput and repeatability. Automating it with a robot raises two challenges: solving a complex inverse problem to plan where to apply the tool, and adapting to physical uncertainty when errors cannot be undone. To address these challenges, we present RoboTisan, a closed-loop robotic system for English-wheel forming, a representative artisan-type task in which repeated rolling passes transform flat sheet metal into curved panels. Our hypothesis is that a planner trained in simulation can decide the rolling regions and directions (i.e., where to form) for a real sheet, while the amount of rolling (i.e., how much to form) must be adapted to each sheet during real operation. RoboTisan therefore plans where to form with a vision-language model fine-tuned on forming-simulator data. It decides how much to form through online multi-pass adaptation, which bridges the sim-to-real gap by estimating the response of each sheet from scans and adjusting the remaining passes under an overforming-risk limit. Across 225 simulated runs on 75 held-out targets with varying sheet response, RoboTisan increases successes from 56 to 88 and reduces overformed outcomes from 147 to 24 relative to the strongest open-loop baseline. In preliminary physical trials, it keeps a single-ridge sheet within tolerance and autonomously switches rolling regions for a two-bump sheet. On an uncalibrated aluminium sheet, it stops early and leaves the sheet underformed rather than overformed. 

---
# Lightweight Detection of AI-Generated Text Across Domains: A Comparative Study of TF-IDF and Sentence Embedding Classifiers on the HC3 Benchmark 

**Authors**: Kriti Faujdar, Spurthi Tallam, Smit Kadvani  

**Link**: [PDF](https://arxiv.org/pdf/2612.42461)  

**Abstract**: Most detectors of text written by large language models (LLMs) use fine-tuned transformers or score text with a large language model, which needs a graphics processing unit (GPU). This paper compares five classifiers that run on a central processing unit (CPU): TF-IDF features with Logistic Regression, a Support Vector Machine (SVM), or XGBoost, and sentence embeddings with Logistic Regression or XGBoost. They are tested on five domains of the Human ChatGPT Comparison Corpus (HC3), with data split by question and forum templates removed from human Medicine answers. In-domain, TF-IDF+SVM has the highest mean F1-score (0.979 +/- 0.001 over five splits). When the test domain differs from the training domain, mean F1 of the TF-IDF models drops to 0.72 to 0.77, while mean AUC-ROC stays at 0.89 to 0.90. Re-tuning only the decision threshold on 20 labelled target-domain answers recovers 38% to 49% of the F1 gap, or 27% to 36% when the imbalanced Open QA test set is left out. Tuning the embedding classifier or using a larger embedding model does not close its gap to TF-IDF. Removing collection artifacts changes F1 by less than 0.03, but in Open QA much of the signal is answer length. TF-IDF+LR trains in under one second and classifies about 8,500 answers per second on a laptop CPU, about 100 times faster than the embedding models. All results come from one dataset and one generator, the original ChatGPT. 

---
# Put the Gold Labels on the Shortcut-Breaking Data: Label Allocation for Robust Distillation from LLM Teachers 

**Authors**: Seunghui Jwa, Minsu Oh, Chanjun Park, Yeo-Chan Yoon  

**Link**: [PDF](https://arxiv.org/pdf/2612.42458)  

**Abstract**: Small classifiers are distilled from a large language model teacher's labels and made robust by adding training pairs that break a shortcut, a surface cue that often points to the right label but can mislead models that ignore meaning. The out-of-distribution gain of these added pairs is partly lost through the teacher's labels on them: over three sentence-pair tasks and five teachers, it is smaller than under human (gold) labels in 13 of 15 cases. The loss is tied to which pairs the teacher labels, not only how often it errs: gold labels on the added pairs restore the gain, gold labels on the original pairs (the base) do not, and equally many teacher errors cost more on the added pairs. For out-of-distribution accuracy, human labels should go to the added pairs, not where the teacher is least confident. This rule, Gold-on-Added (GoA), significantly beats plain distillation and the reverse allocation in all seven teacher-task combinations and is ahead of or equivalent to uncertainty allocation, which is more accurate in-distribution. If an auxiliary classifier labels the remaining pairs, an eighth of the gold labels, split over both sets, averages within .01 of all-gold in-distribution accuracy and exceeds its out-of-distribution accuracy. 

---
# Natural Image and Video Foundation Models Become Strong and Scalable 3D Medical Segmenters 

**Authors**: Yuwen Chen, Guillaume Chabin, Sasa Grbic, Han Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.42442)  

**Abstract**: Volumetric medical image segmentation is commonly believed to benefit from large-scale 3D medical pretraining. However, such pretraining requires substantial medical data and computational resources, while its necessity remains insufficiently studied, especially as foundation models pretrained on natural images and videos already provide rich and generalizable representations. Meanwhile, existing state-of-the-art methods often require task-specific end-to-end finetuning of large pretrained models, limiting their scalability across diverse medical applications. To address these limitations, we introduce SNIP, a lightweight and Scalable framework that directly adapts frozen Natural Image and video Pretrained foundation models to 3D medical segmentation. Across diverse CT, MRI, and CBCT datasets, SNIP achieves performance comparable to or better than strong 3D medical-pretrained baselines, across multiple data regimes. SNIP also ranks first on the Touchstone benchmark, achieving an average DSC of 91.5%. Our results highlight the strong potential of natural image and video pretrained encoders for effective volumetric medical image segmentation, providing a scalable and competitive alternative to large-scale medical pretraining across diverse medical imaging tasks. 

---
# Reading Is Not Endorsing: Low-Dimensional Control of Religious Claim Endorsement in Language Models 

**Authors**: Yujiao Chen, Jean Farmer  

**Link**: [PDF](https://arxiv.org/pdf/2612.42439)  

**Abstract**: Language models are increasingly used as stand-ins for people, for example to study how customers or voters would respond to a decision. A common way to give a model the views of a group is to have it read the group's texts. This study shows that reading and endorsement can diverge, and identifies an internal intervention that produces endorsement. After reading forty evangelical texts, two open-weight models give affirmative answers to 78% and 89% of questions on twelve religious claims under a direct question, but endorse only 19% and 0% when asked for their own judgment. We train a small adapter to reproduce readers' internal states, then identify sixteen activation directions at a single layer that preserve much of the adapter's effect. Supplying the adapter model's coordinates to a model with no reading texts raises endorsement of the twelve claims from 0% to 58% in Qwen and to 83% in Gemma. In reverse, replacing Qwen religious readers' coordinates with those of unrelated-text readers reduces endorsement from 51% to 17% across 38 claims, without any adapter active. Finally, a small learned map computes the sixteen coordinates from the answering model's own state; without reading texts or a second model at inference, endorsement of 38 claims reaches 74% in Qwen and 89% in Gemma. The belief also carries over into reasoning: after the interventions, models more often give religious explanations for unusual events, while remaining accurate on factual questions. 

---
# Teaching Coding Agents Engineering Judgment 

**Authors**: Sushant Mehta, Nick Heiner, Edwin Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.42393)  

**Abstract**: Coding agents are trained and graded mostly on whether their code passes tests. Much of what separates a senior engineer from a capable one happens around the code: questioning a requirement nobody confirmed, covering the case a request implies and reporting only what was checked. We ask whether that judgment can be trained. We post-train GLM-5.3 with reinforcement learning on Surge AI's End-to-End Software Engineering dataset: 2,209 single-request tasks on 73 real codebases (1,838 prepared for training), each built by a professional engineer around a failure observed in real agent runs and paired with a hidden, expert-written rubric. An agentic grader reads the full transcript, can inspect and run the code, and gives every criterion a verdict; the reward is the severity-weighted rubric score. Forty updates to a rank-32 LoRA adapter raise pass@1 on sudo L7, a benchmark of staff-engineer judgment, from 14.4% to 30.3%, and on two external benchmarks graded by hidden tests or verifiers: Terminal-Bench 4 from 34.8% to 59.1% and DeepSWE from 66.9% to 75.2%. The largest gain is on Terminal-Bench 4, the benchmark furthest from the training data: on 57 tasks compared one by one, the trained model newly passes 17 (13 of them outside software) and newly fails one (exact McNemar p = 0.00014). Side-by-side readings of tasks where it pulled ahead show what changed: the trained model questioned the request, did the whole job and checked before calling it done. Judgment, written down by experts as rubrics and turned into reward, can be trained, and the gains transfer to tasks far from the training set. 

---
# MetaCAM++ for Learned Aggregation of Class Activation Maps in Fetal Ultrasound and Natural Image Classification: Algorithm Development and Validation 

**Authors**: Youssef Megahed, Alibek Kruglikov, Shinena Xiang, Steve Hawken, Mark C. Walker, Christine M. Armour, Kevin Dick  

**Link**: [PDF](https://arxiv.org/pdf/2612.42353)  

**Abstract**: Background: Class activation maps (CAMs) are widely used to interpret image classifiers, but different methods can highlight different regions for the same prediction. Whether learned aggregation improves explanation faithfulness on unseen images remains uncertain.
Objective: To develop MetaCAM++, a learned CAM aggregator trained using a differentiable perturbation-based objective, and evaluate its faithfulness across classifier architectures on fetal ultrasound and natural images.
Methods: The CAM Aggregator Network (CAN) combines 14 normalized attribution maps using per-map embeddings, cross-map attention, and per-location gating. CAN was trained with frozen classifiers using a differentiable surrogate of a local-mean variant of Remove and Debias (ROAD). Evaluation included 5271 fetal ultrasound images from 896 patients in a patient-disjoint test split and 10,000 ImageNetV2 matched-frequency images. The primary outcome was the paired mean ROAD difference relative to the best reference component, with 95% bootstrap CIs. Insertion and deletion were secondary outcomes. Ultrasound model selection was examined retrospectively.
Results: On ImageNetV2, MetaCAM++ outperformed the best single CAM for 1 of 7 backbones (EfficientNet-B3: ROAD 0.0573 vs 0.0466; difference +0.0107, 95% CI +0.0091 to +0.0122) and underperformed for the remaining 6 (differences -0.0020 to -0.0617). On fetal ultrasound, MetaCAM++ achieved higher mean ROAD for 5 of 7 backbones, tied for DenseNet-161, and underperformed for Swin-T.
Conclusions: MetaCAM++ did not consistently improve explanation faithfulness across classifiers. Results were sensitive to evaluation metrics, training runs, and imaging modalities, highlighting the importance of controlled evaluation and model selection when assessing learned attribution methods. Clinical usefulness and anatomical localization remain unestablished. 

---
# Code2World2Action: Code-Guided World Action Models 

**Authors**: Wenrui Bao, Xinxin Liu, Bin Ren, Yunhao Ge, Yuzhang Shang  

**Link**: [PDF](https://arxiv.org/pdf/2612.42338)  

**Abstract**: World action models (WAMs) control robots by predicting a video of how a manipulation task will unfold and acting on this prediction. To generate this video, the model must infer a feasible sequence of robot motions from a language instruction. Errors in the predicted motion can then propagate to the robot's actions. Recent methods guide the prediction with a human video of the task, but the WAM must still adapt the shown motion to the robot's embodiment and current scene. We instead follow a Code2World2Action pipeline, in which a coding agent solves the task in code and in a simulated world before the robot acts. This brings test-time reasoning and physics-based verification to the WAM. Our method, Coding-WAM, builds a physics twin of the current scene from a single RGB-D image. The agent translates the instruction into a program and revises it in the twin until the simulated robot completes the task. We render the successful rollout from the robot's viewpoint as a twin video, which the WAM follows in closed loop using live observations. The twin video thus carries a plan tested in code to the WAM's learned control, so the same policy handles unseen tasks and layouts without new human videos. Across seven unseen RoboTwin 2.0 tasks, the same WAM achieves a mean success rate of 61.6% with twin videos and 54.6% with human videos when fine-tuned on the same robot episodes. On a real robot, Coding-WAM places a previously unseen can at the specified target in 24 of 30 trials across novel layouts. 

---
# DexHarness: Harness Learning for Dexterous Manipulation 

**Authors**: Dongjae Jeon, Hyunseung Kim, Kangwook Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.42300)  

**Abstract**: Recent frontier models have demonstrated the ability to control robots directly without a dedicated action model. However, recent studies have reported limited success on dexterous manipulation tasks that require fine coordination of multiple fingers. In this work, we investigate whether harness learning can improve the dexterous manipulation capabilities of frontier models without updating their weights. Inspired by the training paradigm of foundation models, we introduce DexHarness, an agent harness trained in two stages to support a wide range of dexterous manipulation tasks. During pre-training, a coding agent analyzes execution traces across tasks to develop shared manipulation principles and reusable tools. During post-training, the agent independently develops task-specific strategies in parallel, which are then integrated into a shared skill library. Across all 15 DexBench tasks, DexHarness improves the mean success rate of GPT-6.3 Astra from 44.7% to 76.3%, substantially outperforming previously reported robot action models. These gains also carry over to an earlier version of Astra without further harness optimization. Furthermore, DexHarness transfers to different robot embodiments in both simulation and the real world, despite differences in kinematics, camera configurations, and the number of hands. Our results suggest that the two-stage training paradigm of foundation models extends to harness learning. We further show that, with a suitable harness, agentic direct control is effective even on challenging dexterous manipulation tasks. We publicly release our code on the DexHarness project page. 

---
# Merged, but Maintained? Refactoring and Code Quality in Agent-Authored Pull Requests 

**Authors**: Razvan Mihai Popescu, Inaesh Joshi, Maliheh Izadi  

**Link**: [PDF](https://arxiv.org/pdf/2612.42292)  

**Abstract**: Autonomous coding agents can now submit pull requests to open-source repositories, raising questions about the quality of the code they produce. In this work, we collect approximately 5 million GitHub pull requests authored by coding agents and humans and study refactoring behavior and maintainability-related signals. Our dataset covers ten agents, four programming languages, and repositories with varying popularity and domains. From this dataset, we analyze a stratified sample of 321,986 merged PRs from humans and six high-activity agents using refactoring detectors, code-smell tools, static maintainability metrics, and two months of post-merge file evolution. We find that agents typically refactor less frequently and with lower diversity than humans, but their refactorings tend to affect larger code regions. Merged agent-authored PRs also show a higher prevalence of code smells, although median changes in most static maintainability metrics are minimal. Repository context matters: language and repository popularity show clearer differences than domain alone. Post-merge, agent-introduced refactorings are generally retained at rates comparable to human-authored refactorings, but files touched by agents receive more follow-up commits and show greater early volatility in some indicators. Overall, our findings suggest that agent and human PRs differ more in refactoring behavior than in maintainability-related measures, pointing to refactoring scope, smell changes, and follow-up activity as the main cues for reviewing agent contributions. 

---
# Acting on Choices That Do Not Stand: Small language models, lost decisions, and the price of a check 

**Authors**: Santhosh Kumar Ravindran  

**Link**: [PDF](https://arxiv.org/pdf/2612.42274)  

**Abstract**: People tell an assistant to "send the draft we settled on". We study what three small open language models, the most willing to ask of nine we screened, do when no such decision stands. In 100 constructed sessions where nothing in view said which of two items had been chosen, they changed one without asking in 88, 52 and 11 sessions, and 88 of these 151 changes hit the wrong item. In a second experiment the user had only been thinking, had leaned towards an item, or had taken a choice back. With the whole conversation in view, the models still acted on 94 of 108 such requests. We then tested a remedy built from known parts: the model lists which choices are settled, and code refuses any action the list does not support. Against written instructions, unasked changes were 3 rather than 83 of 216, but only 133 rather than 210 of 216 real choices were carried out. The list without the check did worse than the instructions. Much of the loss came from one sentence in our own sessions, "Not yet though, I'll tell you when." In a second test, designed after seeing this and run on new sessions without it, unasked changes were 1 rather than 74, and real choices carried out 194 rather than 211. That loss of 7.9 points (95% interval 3.2 to 13.4) does not meet the criterion we had set in advance, which was to rule out a loss of five points. The paper describes a failure, the cost of one remedy, and how far a single sentence in the test material moved that cost. It does not offer a proven solution. 

---
# Do Better Answers Make Better Learners? Testing a Path to Recursive Self-Improvement in Language Models 

**Authors**: Lilian Xu, Bertrand Hassani  

**Link**: [PDF](https://arxiv.org/pdf/2612.42271)  

**Abstract**: When a language model studies its own answers, which gains carry forward? We tested a path to recursive self-improvement in synthetic worlds where we could check every premise. We compared studying selected conclusions (consolidation) with rehearsing facts for the same number of updates. On taught questions the models had solved correctly in two pre-update passes, consolidation raised direct accuracy on new wordings by 88.52 percentage points in Qwen3-0.6B-Base and 79.47 in OLMo-2-0425-1B. Gains on previously solved questions outside the teaching list were 3.57 and 3.44 points. Step-by-step reconstruction trailed rehearsal on the taught subset, although Qwen improved by 12.66 points over its factual starting checkpoint on the full panel. In a separate Qwen3-4B-Base experiment, seven of twelve planned worlds qualified. Practicing a true fact about a person could interfere with answering about their mentor. A false admission required the same wrong answer in at least six of eight attempts. The increase over matched practice was 17.64 points greater when the model generated a premise directly than when it reconstructed it from elementary facts. In 244 of 252 such errors under direct generation and competing practice, none of the eight attempts ended this http URL teaching labels helped smaller models answer dependent questions through direct reuse. After one round, consolidation and rehearsal first reached 90% recall on a common new lesson at the same recorded step in every pair. With checks every ten updates and final recall near ceiling, we found no clear evidence that better answers led to faster learning. 

---
# EvoPMG-Nav: Recursive Self-Improvement for Navigation over Physical Memory Graphs 

**Authors**: Fun Ken Zhu, Hanwen Liu, Jiaxuan Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.42242)  

**Abstract**: Deploying generalist robots across hospitals, offices, campuses, and warehouses from natural language demands vision-language-action (VLA) policies that operate without facility retraining. However, short visual context windows trap reactive VLA controllers in spatial amnesia once landmarks leave view and decision amnesia when obstacles block an approach angle. We present EvoPMG-Nav, a training-free spatial and decision memory architecture that equips frozen VLA policies with recursive self-improvement. Online, EvoPMG-Nav fuses RGB-D streams into a persistent 3D Physical Memory Graph, aligns corridor motion with Manhattan walls, and queries Attempt Memory for sub-millisecond stagnation recovery. Offline, a four-stage safety cascade evolves coordinate-free recovery rules while erasing room maps after each run. Closed-loop Isaac Sim evaluations across four 3D buildings show that EvoPMG-Nav lifts primary route arrival from 45.0% to 81.4%, more than doubles path efficiency, and generalizes to unseen routes. 

---
# How Good Must a Detector Be? Graded Failure Detection for LLM Multi-Agent Systems 

**Authors**: Sami Rashid, Md Akil Raihan Iftee, AKM Mahbubur Rahman, Sajib Mistry  

**Link**: [PDF](https://arxiv.org/pdf/2612.42216)  

**Abstract**: Recent LLM-based multi-agent systems use detectors to identify erroneous messages and trigger interventions such as discarding, regenerating, or revising. However, detectors are typically evaluated as classifiers or by end-task gains in a single configuration, leaving unclear whether interventions based on imperfect predictions actually improve the system's final answer. Missed errors can propagate across agents, whereas false alarms can damage correct messages, with both effects depending on an agent's position and interaction topology. Thus, detector evaluation must determine whether the benefits of intervention outweigh its potential harm. To address this, we introduce a framework to evaluate detector reliability and its impact on system performance, grade detectors by completeness and accuracy, and derive a necessary and sufficient help-harm condition for each intervention. We then extend this condition to predict final-answer error based on detector grade, intervention, topology, and placement. We evaluate multi-agent teams across different interaction topologies and our predictions generalize to unseen tasks, real detectors, and a second agent model. Results show that high detection completeness alone does not guarantee better performance, as false alarms and correlated errors can undermine monitoring. Overall, effective monitoring depends on detector reliability, intervention, topology, and placement. 

---
# Divide and Conquer: Factored-Cognition Control Protocols with Untrusted Decomposition 

**Authors**: Yonatan Vernik, John Fleming, Shan Pandya, Daniel Phillips  

**Link**: [PDF](https://arxiv.org/pdf/2612.42163)  

**Abstract**: Factored cognition is an alignment concept where a task is split into subtasks, each worked on by separate instance of the model with specific roles and limited communication, making it harder to coordinate and implement different parts of an attack. We investigate whether a control protocol with planner-implementers and implementer-implementer separation can improve safety and to what degree does it cost usefulness. We implement two factored cognition-based protocols, Divide&Conquer (D&C) and Divide&Conquer+rewrite, where a planner U receives a task and must commit to a task decomposition and individual subtask plans, which are then given to separate compartmentalized U instances, forcing the planner to trade off between keeping the plan looking innocent and providing the necessary attack guidance and collusion support the implementer agents need. We red team and evaluate our protocols in LinuxArena on 400 tasks and find that using factored cognition successfully improves safety, reaching 96.3% safety at a 1% audit budget compared to the baseline's 88.4%, at the cost of 18.2% relative usefulness. We analyze the model's behavior against our protocol and perform ablations to determine where the protocol's strength comes from and probe its weakpoints. 

---
# Assessing Implicit Gender and Racial Biases Towards Professions in Large Language Models: An Empirical Investigation 

**Authors**: Evan Chen, Run-Jun Zhan, Yan-Bai Lin, Hung-Han Wu, Hung-Hsuan Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.42150)  

**Abstract**: This study introduces a novel evaluation framework, distinct from prior methods that mostly use prompts in structured scenarios, to uncover implicit gender stereotypes and name-based racial associations exhibited by large language models (LLMs) when portraying professions. Our approach leverages free-form storytelling: we prompt LLMs to generate characters across various occupations, then infer gender from protagonist names and estimate name-based racial associations using established demographic-inference procedures. Because race cannot be reliably inferred from names at the individual level, the racial categories we report are probabilistic name-demographic associations in the U.S. context. Across 11 prominent LLMs, we find a consistent overrepresentation of female protagonists in most occupations. Complementary within-family ablations on OLMo 3 and Llama 3.2 pretraining/post-training checkpoints indicate that post-training alignment is a plausible contributor to this shift, although pretraining data, prompt framing, and broader societal feedback loops may also play a role. Despite this, when ranking occupations from most female-associated to most male-associated based on the models' output, the resulting order still closely aligns with human stereotypes. In addition, we find that generated protagonist names are predominantly associated with white, non-Hispanic demographic cues across most professions, and the per-occupation ordering implied by these name-based cues correlates only weakly with U.S. labor statistics. These findings highlight the importance of mitigation measures that go beyond surface-level demographic rebalancing for both gender representation and name-based racial cues. 

---
# Prompt-Adapted Transport Control: Contextual Tokenwise LLM Behaviour Steering via Flow Matching 

**Authors**: Stefan Sylvius Wagner, John Hartley, Greig A. Cowan, Raad Khraishi  

**Link**: [PDF](https://arxiv.org/pdf/2612.42149)  

**Abstract**: Many activation-steering methods compress a behavioural contrast into a fixedglobal direction, ignoring how the desired transformation varies across contextual token states. We introduce Prompt-Adapted Transport Control (PATC), which learns flows at two complementary resolutions. A token-level flow transports contextual prompt states toward the target-behaviour distribution; PATC selects, orients, and aggregates behaviour displacements aligned with the training behavior distribution, retains the components that best characterize how the behavior changes, and removes overlap with the source-activation subspace to obtain a prompt-adapted steering direction. Because local token transports vary in norm with context, a separate flow trained on mean-pooled response activations supplies a common magnitude from the terminal prompt state. Their product forms a fixed cache applied to all tokens throughout generation without further flow evaluation. We evaluate anger and anxiety at approximately matched achieved strength, isolating intervention quality from steering intensity which also allows for comparison with held-out COVID-Worry human reference profiles. Across evaluation, PATC consistently balances affect, lexical quality, task compliance, and human-profile fidelity. 

---
# Clinical prediction models written by a large language model without patient data: a frozen evaluation in the International Stroke Trial 

**Authors**: Zhiyu Liu, Xinyu Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.42073)  

**Abstract**: Clinical prediction models are fitted to patient data, yet much of what they encode is published knowledge. We asked whether a frontier large language model (LLM) can write a complete prediction model from the definitions of the population, outcomes and inputs alone, without seeing any patient. GPT-6 Astra wrote logistic models for death or dependency at 6 months, death at 6 months and death at 14 days after acute ischaemic stroke from 25 variables recorded at randomisation in the International Stroke Trial; 113 runs were frozen in version control before any outcome was read. In 7,578 patients randomised later, the mean of 41 runs reached a C statistic of 0.788 for death or dependency, against 0.794 for a logistic regression fitted to 11,707 earlier patients (difference -0.006, 95% CI -0.009 to -0.002; non-inferior with a margin of 0.03) and 0.780 for the trial's own prognostic model, and it was well calibrated (observed/expected 0.98, slope 0.96). Linear models fitted to subsets needed 1,912 patients (95% CI 1,102-5,925) to match its C statistic, models with splines 1,290 (790-2,404; post hoc), and for death at 6 months nearly the whole training set. Single runs agreed closely (median correlation between runs 0.993), and the written model transported across 19 country groups as well as models refitted without each country. Two further LLMs (GPT-6.2 Astra, Gemini 4 Neon), registered and run later with the same prompts, reached C statistics of 0.789 and 0.789. The LLM recalled no model fitted to these data, but it recognised the trial and took its expected outcome rates from the published results; this public dataset is therefore a favourable test, and elsewhere the level of risk will need local updating. Writing a prediction model from knowledge alone, freezing it and validating it is a practical route where data are scarce; tests on data that have never been public are needed next. 

---
# From 1D to 4D: A Unified Sequence Prediction Framework with the KUN-v2 Architecture 

**Authors**: Jiang You, Xiaotang Sun, Wenqing Zhang, Arben Cela  

**Link**: [PDF](https://arxiv.org/pdf/2612.42063)  

**Abstract**: Sequence completion, predicting the hidden part of a sequence from its visible part, underlies many temporal tasks. General-purpose time-series models are hard to extend to higher dimensionalities, and neural operators such as FNO and U-NO extend only at a comparatively high cost. We propose KUN-v2, an encoder--decoder framework for inputs with any number of temporal and spatial dimensions. It splits each axis into balanced chunks and uses a $spec$ language to set the order and grouping in which the chunks are reduced. Its time complexity is linear in the number of elements $E$ for every valid spec. On masked-half completion over 22 datasets at $N = 1 \ldots 5$ against eleven learned baselines, KUN-v2 is in the top three on $19$ of the $22$. On synthetic data its measured GPU time grows as $O(E)$, below the $O(E \log E)$ of FNO and U-NO. 

---
# DSSF: Robust Latent State Construction for JEPA-Based Visual Planning 

**Authors**: Hongda Zhang, Yi Liu, Siao Liu, Ziqing Zhou, Chen Yuning, Linqiang Hu, Chun Ouyang, Zhongxue Gan  

**Link**: [PDF](https://arxiv.org/pdf/2612.42044)  

**Abstract**: Latent world models based on the Joint-Embedding Predictive Architecture provide an efficient approach to dynamics modeling for visual planning by predicting future representations rather than reconstructing pixels. However, latent prediction primarily optimizes the predictability of visual information and does not guarantee that the retained factors are relevant to control. Consequently, task-irrelevant backgrounds and visual distractors may be encoded into the latent state, perturbing state prediction and goal matching when previously unseen visual distractors occur at test time. We propose DSSF, a two-stage latent-state construction method for improving planning robustness under unseen visual distractors. In the first stage, learnable prototypes model the feature-space support of non-distractor visual factors and filter out local factors that are not supported by the training distribution. In the second stage, DSSF sparsely selects information relevant to action-conditioned dynamics from the retained factors to construct a compact latent state. In this way, DSSF separately models whether a visual factor is supported by the training distribution and whether it is relevant to control, thereby suppressing both unseen distractors and in-distribution yet control-irrelevant information. We evaluate unseen distractor instances and cross-family distractors to systematically assess planning robustness under increasingly severe shifts in distractor appearance and count. Across multiple continuous-control tasks, DSSF better preserves clean-setting planning performance and consistently outperforms strong baselines under unseen distractors and cross-family distractor-appearance shifts, indicating that its robustness does not rely on memorizing the appearances of training distractors. 

---
# From Permission Grants to Agent Delegation: How Users Understand and Manage AI Agent Authorization 

**Authors**: Yi Evie Zhang, Yujin Zhang, Yuchen Wu, Yumeng Wang, Ge Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.42034)  

**Abstract**: Authorization is foundational to agent security, defining what agents may access and do on users' behalf. Yet how users understand and govern this authority remains underexplored. Guided by Human-Centered AI, we conducted a landscape analysis of 18 commercial web-based agents and interviews and co-design sessions with 14 participants. Commercial designs exhibited bundled permissions, limited disclosure, unclear revocation, and opaque data practices. Participants drew contextual boundaries around resources and actions, raised concerns about agents' unintended actions, and distinguished granting a capability from approving its use. They sought granular setup permissions alongside controls over agent behavior during execution. These findings frame authorization as ongoing human-agent authority delegation requiring contextual and revisable boundaries. We derive design implications such as protective defaults and consequence-aware oversight, and propose Human-Centered Agent Authorization as a research agenda. 

---
# LiveHuman-Omni: Towards Unified Control of Human Appearance, Motion and Voice in Audiovisual Generation 

**Authors**: Tengjie Li, Tao Liu, Xiyang Li, Rong Qin, Ke Lin, Shikui Tu, Youzheng Wu, Xiaodong He  

**Link**: [PDF](https://arxiv.org/pdf/2612.42025)  

**Abstract**: Human video generation often requires combining appearance, motion and voice from different sources. Yet a single reference can convey several attributes that require independent control. For example, a model may copy the performer's face from a video meant to guide motion alone, even when a portrait specifies the target identity. To enable selective control, we present LiveHuman-Omni, a unified audiovisual model with 56 input configurations in seven task families. Our Omni data pipeline pairs real target clips with references that decouple identity from motion and timbre from spoken content. Prompts specify how each reference applies to a character or the scene. Built on MiniMax H3, LiveHuman-Omni learns these combinations through multi-task supervision and refinement on high-quality clips. However, the model may still assign one character's face or voice to another despite the high audiovisual quality of the generated video. We address this via reinforcement learning (RL), rewarding identity preservation, voice matching and adherence to scripted speaking turns for each character. We also cap video preference weights for clips with confirmed identity or speaker errors, even when they score above the group mean. During RL, visual quality and identity preservation do not always improve together. We therefore use adaptive on-policy distillation to learn from an identity teacher and a quality teacher. In motion transfer, the preferred teacher can vary with initial noise, so we compare previews to select one for early video denoising. On HumanCtrl-Bench, LiveHuman-Omni ranks second among six models, four of them closed-source, with a mean generation rank of 3.00 versus 4.75 for H3. Under joint appearance, motion and voice control, target face similarity rises from 0.336 to 0.636 while mean timbre similarity remains at 0.577. The project page is at this https URL . 

---
# Structured Voxel Diffusion for 3D Generation 

**Authors**: Yizhao Xu, Hongyuan Zhu, Diedong Feng, Caiyun Liu, Keyu Chen, Tianfu Wang, Zechen Li, Sicheng Xu, Jiaolong Yang, Nicholas Jing Yuan, Shengli Sun, Qi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41992)  

**Abstract**: Recent 3D generative models often rely on multiview intermediates or learned latent representations, separating the generated variables from the final geometry. We introduce GRAVER, an image-conditioned framework that combines compact latent modeling of coarse structure with direct generation of fine geometry in an explicit sparse representation. Direct high-resolution geometric generation is challenging because volumetric cost grows cubically while the surface signal is highly sparse. GRAVER addresses this challenge with a staged block-UDF formulation that predicts (i) active blocks on a global grid, (ii) local surface-support masks within those blocks, and (iii) fine unsigned distance values only near the predicted support. The first two stages organize sparse structure, whereas the final stage predicts explicit UDF values without a geometry autoencoder. This decomposition concentrates computation near surfaces, accommodates open and non-watertight geometry, and reconstructs meshes through sparse marching cubes. The same spatially indexed representation also enables native local editing by preserving selected support and UDF values, and supports a preliminary adaptation to blockwise PBR prediction. Experiments show competitive image-shape alignment, validate the support-conditioned fine-UDF design, and demonstrate strong preservation of fixed regions during editing. 

---
# CoMO4D: Temporally Consistent Multi-Object 4D Generation from a Single Monocular Video 

**Authors**: Zhenyong Wei, Wangzheng Cheng, Hao Yang, Ziyi Zhu, Weizhong Zhang, Zhongming Jin, Xian-Sheng Hua  

**Link**: [PDF](https://arxiv.org/pdf/2612.41988)  

**Abstract**: Observation-conditioned generative reconstruction of temporally consistent multi object 4D scenes from a monocular video is fundamental to dynamic scene mod eling, yet existing methods often struggle to retain semantic object organization and maintain spatial and temporal consistency under occlusion. We propose CoMO4D, a structured generative 4D reconstruction framework that explicitly represents each tracked dynamic rigid object with a single shared canonical ge ometry and a sequence of frame-wise spatial states, thereby describing both the stable object structure and its time-varying spatial evolution throughout the video. CoMO4D combines monocular depth estimates with semantic cues to construct object-level point-cloud sequences. At its core is a spatiotemporal completion mechanism that integrates semantic-region and inter-object relational reasoning, cross-frame temporal reasoning, and adaptive gated fusion to aggregate comple mentary observations for canonical geometry reconstruction and consistent frame wise object-state prediction. We further construct CoScene4D, a CARLA-based 4D dataset for structured semantic, geometric, spatial, and temporal supervision. CoMO4D is trained using CARLA-based CoScene4D together with nuScenes, while V2X-Sep, Waymo, and PandaSet form three held-out test domains. Quan titative pose and foreground-appearance results on all three test datasets support cross-domain transfer of the reconstructed 4D object representation. 

---
# Noise-Stable Attention: A Boolean Fourier-Analytic View of Relation Selection in Vision Transformers 

**Authors**: Mohamed Anouar Borgi, Taher Khadhraoui, Ji Shi, Thanh Phuong Nguyen, Demetrio Labate  

**Link**: [PDF](https://arxiv.org/pdf/2612.41986)  

**Abstract**: Removing query--key relations at random (DropKey) and asking two perturbed passes to agree (R-Drop) regularize Vision Transformers (ViTs) effectively, but why they work, and how the removal should be designed, is not understood. We view the output of a ViT as a Boolean function of the mask of its relations, so that DropKey removal is the noise operator $T_\rho$ applied at the full-attention anchor. This view gives two explanations. First, consistency against the anchor (NSA) is the sum of a variance and a bias term, whereas consistency between two noised passes is twice the variance alone; accordingly, the two-pass form is better when training from scratch ($+4.4$ points of top-4 accuracy on CIFAR-100), and the anchored form when fine-tuning a pretrained model, whose anchor is accurate. Second, a first-order analysis of the masked softmax shows that stability alone does not tell the model where to attend, whereas non-uniform removal probabilities do. We therefore propose NSA-H, in which coarse parent tokens set these probabilities for the relations of their children, and we prove which share of the cost the parents can steer. Against a compute-matched baseline, our objectives raise the top-4 accuracy by $10$ to $12$ points on CIFAR-100 and Tiny-ImageNet, and the guidance adds about one point where the parents can represent the structure of attention. On ImageNet-1K, fine-tuning DeiT-S with NSA-H keeps its full-attention accuracy and raises its top-4 accuracy from $45.9\%$ to $57.3\%$. 

---
# Don't Wait for the Brain: Latency-Aware Plan Prefetching and Re-grounding for Hierarchical VLA Agents 

**Authors**: Junyan Liu, Cheng Peng, Song Hu, Kun Zou, Peijie Huang, Bowen Zhang, Xiaojiang Peng, Ah Chung Tsoi  

**Link**: [PDF](https://arxiv.org/pdf/2612.41960)  

**Abstract**: Hierarchical robot agents pair a slow vision-language planner with a fast vision-language-action (VLA) policy. If the robot waits for each plan, planner latency multiplies completion time; if it plans ahead, cached plans carry stale coordinates and lookahead the planner does not yet know. We present a scheduler that needs no retraining of planner or VLA and requests plans before they are needed, chooses how far ahead to plan from the planner's lookahead accuracy, the remaining time and the latency, and re-grounds cached subgoals on the current image at adoption. A strong alternative is to select a fixed rule for each deployment condition on validation. In closed-loop simulation on a manipulation benchmark with injected latency, our scheduler matches such a selector with real planners without the per-condition search (the selector is up to 6 points better with a synthetic planner); when latency or deadline change after selection, the frozen selected rule falls behind in 15 of 18 transfers, by up to 38 points after a latency change and 12 after a deadline change, while the scheduler adapts at run time. With learned planner, grounder and completion detector and measured computation, the gain persists for a 17.6 s reasoning planner (on-time success 2.9% to 9.7%); no statistically significant improvement was observed with the 1.4 s local planner. Absolute success with fully learned components remains low. 

---
# Mild Joint Perturbations of Attention Keys for Sequence Regression 

**Authors**: Shaoqi Wang, Siwei Lou, Dali Gao, Yuelin Yang, Chunjie Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41949)  

**Abstract**: When several observations in a sequence convey much the same information, the response alone gives little guidance on how to weight them. We use this freedom to regularize a Transformer by making mild joint perturbations to its attention keys. Each time the model encounters a sequence, we draw a function from a Gaussian process to vary the keys of similar observations together. The queries then weight the same values differently, while squared error penalizes variation in the prediction. In fitted models, joint perturbations redistribute less attention than independent perturbations of the same marginal variance, yet have a greater effect on the weighted average of the values. Training under these variations improves generalization even when we discard the Gaussian process after fitting. For perturbations centered at zero, this leaves an ordinary Transformer whose test mean squared error is 3.34% lower on average than that of the same architecture trained without perturbations. All five tasks improve after averaging over matched depths. 

---
# ImiAgent: Geometry-Grounded Agentic Imitation for Robotic Manipulation 

**Authors**: Hung Mai, Hanh Nguyen, Tuan Do, Bin Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41945)  

**Abstract**: Reference demonstrations convey rich interaction constraints, yet existing robot agents often struggle to translate them into precise actions or resort to shortcuts that satisfy task success without faithful imitation. We introduce ImiAgent, a geometry-grounded agentic imitation framework that transfers demonstrated relations to the current scene through geometric tools and learns how to imitate through practice and self-harness refinement. Our initial experiments on four RoboDojo tasks show that ImiAgent backed by GPT-6 Sol outperforms agent systems powered by GPT-6 Astra while preserving demonstrated interaction constraints. 

---
# PV-JEPA: Multimodal Predictive Representation Learning for Probabilistic Ultra-Short-Term Photovoltaic Power Forecasting 

**Authors**: Liang Pan, Xixi Sun, Yuyu Yin  

**Link**: [PDF](https://arxiv.org/pdf/2612.41937)  

**Abstract**: Rapid fluctuations in photovoltaic (PV) power complicate grid dispatch, making accurate ultra-short-term forecasts important for safe grid operation. Generative forecasting methods model cloud evolution by synthesizing future sky images, but pixel-level reconstruction adds computational cost. We propose PV-JEPA, a multimodal joint-embedding predictive architecture for PV power forecasting. During self-supervised pretraining, the Cross-modal Masking Mixture (CoMIX) creates different patterns of missing inputs. Independent encoders extract image and power representations. Horizon-queried Cross-modal Aggregation (HoCA) uses learnable position queries and parallel cross-attention to retrieve and adaptively fuse information from both modalities. The representation predictor then infers latent representations at masked positions from the fused context. During supervised fine-tuning, the model receives only historical sky images and power sequences, while future positions are masked. The encoders and HoCA remain frozen, and only the representation predictor and the multi-quantile head are fine-tuned. The pretrained inference process is thereby adapted to predict future representations. The multi-quantile head maps future representations to conditional quantiles of PV power to produce point forecasts and prediction intervals. On the SKIPP'D test split, PV-JEPA achieved a pooled $R^2$ of $0.8927$ across eight forecast steps and a skill score of $0.2833$ relative to persistence. Its pooled RMSE was lower than that of the compared full-supervision baselines. PV-JEPA provides a reusable representation learning framework for ultra-short-term PV power and uncertainty forecasting without the need to synthesize future sky images. 

---
# Engram: Verified Shared Memory and Cost-Accounted Reuse for AI Agents 

**Authors**: Jyoti Leeka  

**Link**: [PDF](https://arxiv.org/pdf/2612.41935)  

**Abstract**: Engram is a shared memory, finding-matching, and verification layer for tool-using AI agents. It stores bounded topic memories, verified query lessons, cause-indexed plans and findings, commit and test coverage, and provenance. For a candidate finding, Engram returns existing, new, or needs review, while current evidence, native duplicate search, and human review remain authoritative. Every reuse and prevented decision is recorded together with Engram's own retrieval, reread, and context-carry cost. We evaluate a deployment used by SQL Server engineering agents. The frozen store contains 21,150 active memory items and 467 plan templates. A golden replay answered three historical investigations correctly while blocking all seven misleading draft actions. On 73 historical duplicates and 377 distinct findings, a validated learned matcher flagged 41 duplicates with the correct item listed, merged none, and sent 138 distinct findings to review. A separate plan replay found a cause-compatible template for 212 of 365 eligible bugs (58.1%). Across 33 cost-complete live runs, Engram recorded 18,916.4 estimated credits of avoided work and cost 6,223.8 measured credits, yielding 12,692.6 net credits, or 2.2% of the counterfactual cost. Only nine runs were individually net-positive. A controlled first-time two-agent run reached 11.5% net savings. These results show that shared agent memory helps when reuse is specific, verifiable, and valuable enough to repay retrieval and review cost. 

---
# FADGS-PSS: Feature Augmentation on Divergent Geodesic Surface in the Pre-Shape Space 

**Authors**: Gan Hu, Yuexing Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.41928)  

**Abstract**: While data augmentation is crucial in small-sample deep learning scenarios, existing methods often fail to produce sufficiently diverse and semantically consistent samples from limited data. To address the limitation, we propose a Feature Augmentation framework on Divergent Geodesic Surface in the Pre-Shape Space (FADGS-PSS) for the small-sample deep learning and machine learning. Our method introduces a controllable divergence factor to explore regions beyond the original data distribution and increase feature diversity. The divergence factor flexibly balances augmentation diversity and downstream confidence, which is a key trade-off in small-sample regimes. To ensure sample quality, a dual feature selection mechanism is also designed to prune low-confidence outliers and diversity-guided representative selection for downstream tasks. To the best of our knowledge, the proposed framework is the first work that systematically integrates the Geodesic surfaces with controllable divergence into general deep learning pipelines. Extensive experiments on multiple benchmarks demonstrate that incorporating the FADGS-PSS improves the performance of various deep architectures and classifiers in small-sample scenarios and outperforms existing feature augmentation methods. Visualizations further suggest that the augmented feature vectors retain semantic information from the original samples while exhibiting greater diversity. 

---
# AutoSE: A Local-First Software Engineering Agent for Small Open-Weight Models 

**Authors**: Aviral Gupta, Arihant Tripathy, Ch Pavan Harshit, Aneesh Sambu, Karthik Vaidhyanathan  

**Link**: [PDF](https://arxiv.org/pdf/2612.41927)  

**Abstract**: LLM-based coding agents can now resolve real repository issues, but they are designed around large hosted models. Developers who cannot share proprietary code, or cannot afford frontier inference, must instead rely on small open-weight models on their own hardware. This setting violates assumptions that current agents make: local runtimes often serve a far smaller context window than the model supports and silently discard the oldest messages, small models emit malformed tool calls, and a model's claim that a task is complete is frequently wrong. We present AutoSE, an open-source tool that developers install with one command and run, through a web dashboard or a terminal, against the models on their own machine. The tool discovers local runtimes by itself, budgets against the context window that the runtime actually serves, routes each request to a workflow whose depth matches the task, accepts completion only when a requirements ledger parsed outside the model confirms it, and keeps every side effect reviewable and reversible. In a benchmark study on 42 recent SWE-rebench tasks with two local models, AutoSE resolved as many tasks as mini-swe-agent and OpenHands. On 20 long-horizon DeepSWE tasks with a larger 27B model, AutoSE passed 29% of the target tests and the other agents at most 1.9%, though none resolved a task. Further, a user study with 21 developers running AutoSE with local models on their own computers showed promising results in perceived usefulness and ease of use. 

---
# Phased Norm-Gated Weight Decay for Faster Grokking 

**Authors**: Hoang-Thang Ta  

**Link**: [PDF](https://arxiv.org/pdf/2612.41913)  

**Abstract**: Grokking is the delayed jump from memorization to generalization on small datasets trained for many steps. On the standard benchmarks, we show that one of two factors dominates the delay. With a standard initialization, the timing of weight decay matters most: decay applied before memorization can prevent it, and decay that stays weak afterwards keeps the model in the memorizing solution. With an enlarged initialization, the main factor is an excess weight norm that weight decay removes only slowly. We propose Phased Norm-Gated Weight Decay (\pngwd{}). It raises weight decay at a memorization step detected online from the training accuracy or loss. It also shrinks the weights with a norm gate that acts only on an excess norm and switches itself off otherwise. On modular multiplication, MNIST, QM9 and sparse parity, against eleven baselines, \pngwd{} reaches the threshold on all 30 runs and never ranks below third. Every method that is faster on one task fails or becomes much slower on another. On modular multiplication it is the fastest method, about twice as fast as Grokfast-EMA. Without the phases, modular multiplication and sparse parity fall back to the slow baseline, and without the gate, MNIST and QM9 do. An optional rule that sets the decay from the training loss reaches the threshold from start values spread over a factor of 16. For every method we analyze, the gradient concentrates on few weights at the same time as the model generalizes, not earlier, so it gives no advance warning. Code is available at this https URL. 

---
# A language model for eliciting evidence and identifying core concerns in depression counselling 

**Authors**: Jiaxiang Liu, Dixuan Zhang, Mengting Jia, Feng Guo, Wen Zhang, Yang Li, Zijie Meng, Jiayi Liu, Yusong Wang, Xijian Deng, Shangyang Li, Jiawei Du, Zuozhu Liu, Yonggui Yuan, Song Tong, Mingkun Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41898)  

**Abstract**: In depression counselling, clients often reveal their difficulties gradually. A language model may select an appropriate reply without recognising that the client's core concern is still unclear. We developed MindLoom, a language model that chooses whether to ask for clarification, pause, reflect what the client has said or offer a tentative explanation. Training used 126,529 supervised examples and 4,347 preference pairs. These included longitudinal dialogues generated in MindTown, a multi-agent sandbox that simulates real-world counselling. In a separate simulation with 43 client profiles, MindLoom elicited facts with a high trust threshold on 237 of 447 occasions (53.0%), compared with none for its base model, Qwen3-Omni. At 489 points in simulated dialogues, MindLoom, GPT-5.4 and Gemini 3.8 Flash selected reference replies with similar accuracy. When asked to identify the core concern or indicate that information was insufficient, they achieved accuracies of 85.5%, 62.0% and 63.4%, respectively. In blinded comparisons, counsellors and psychology trainees chose MindLoom's replies more often than the original counsellors' replies (58.8% versus 31.2%). Our findings suggest that advancing language models for counselling requires moving beyond response generation towards the active acquisition and interpretation of evidence to understand clients' core concerns. 

---
# Chronicle: A Unified Data, Post-Training, and Evaluation Framework for Real-Time Dual-Brain Voice Agents 

**Authors**: Yangzhuo Li, Yifu Chen, Shengpeng Ji, Shangyue Jia, Hongchen Pan, Changhao Pan, Jingyu Lu, Tianle Liang, Haorong Ying, Wenrui Liu, Fei Liu, Sitong Cheng, Liumeng Xue, Lin Li, Qingyang Hong  

**Link**: [PDF](https://arxiv.org/pdf/2612.41890)  

**Abstract**: We introduce Chronicle and WavAgentBench, a unified data synthesis, post-training, and evaluation framework for voice agents that coordinate a real-time full-duplex front-brain with an asynchronous generalist back-brain. WavAgentBench comprises 1,007 live sandbox instances (749 single-turn snapshots and 258 end-to-end tasks) across code and generalist domains; through a harness-agnostic design, it enables decoupled evaluation of standalone front-brains, single-harness cross-model generalization, and full system performance across direct chat, local tool use, and asynchronous delegation. For data construction, we build a live-execution closed-loop collection pipeline that decouples offline user behavior specifications encoding task constraints, knowledge boundaries, and dependency-gated nodes from an online agentic user simulator equipped with read-only environment perception, asynchronous timing decisions, and first-person appraisal to generate real-time spoken instructions in live sandboxes, while further exploring a node-free simulated back-brain for low-resource training. We also explore a multi-stage post-training pipeline spanning mixed SFT and online RL, combining Predicate Graph process rewards with Sibling Branching counterfactual replay to address sparse terminal credit assignment, node-criticality differentiation, and fatal delegation error attribution across heterogeneous harnesses. Post-trained models substantially outperform their base models and match frontier closed-source realtime voice models on WavAgentBench while preserving foundational spoken and full-duplex capabilities. Finally, we conduct systematic attribution analyses over trajectory synthesis paradigms, role pools, SFT data composition, harness protocols, and RL mechanisms, and open-source the complete framework, benchmark, data, and model weights. 

---
# Who Verifies the Agent? Agent Work Recorded as Human Inflates the Measured Effects of Coding-Agent Adoption 

**Authors**: Elena Udrescu, Alexandru Udrescu, Ana-Maria Suduc, Mihai Bîzoi  

**Link**: [PDF](https://arxiv.org/pdf/2612.41889)  

**Abstract**: Studies of what coding agents change on GitHub depend on knowing which work is human. Excluding bot accounts is not enough: Claude Code, Codex and Cursor open pull requests from the account of the person who runs them. We measure how much agent work recorded as human distorts results in more than 1,600 projects followed through adoption, and test it in 1,106 new projects in a stage registered on OSF. With only bot accounts excluded, a registered staggered difference-in-differences finds that adoption raises the share of pull requests merged with no second person by 3.1 percentage points. Without the agent pull requests recorded in a public dataset, the effect is 1.8 points (95% CI [0.4, 3.1]). A registered test in new projects confirms the error: 1.5 points, or 57% of the apparent rise. The error also works in the other direction when agents are compared with people: the gap in single-person merges looks like 5.4 points instead of 8.7. In both cases it equals the contaminated share times the agent-human gap within the project, and it starts at adoption, so tests of earlier trends cannot detect it. We found it through an identifier mismatch in our own registered scripts. The remaining effect is small and not detected in the largest third of projects. We propose FOUR-EYES, verification measures with a decomposition that splits a change in a project's unverified share exactly into how the same authors' work is reviewed and whose work is merged; in an exploratory analysis, 2.1 of a 2.2-point rise come from whose work is merged. Studies of coding agents should remove recorded agent work, check that the match finds it, and report results at each level of attribution. An open-source tool implements the checks and the measures. 

---
# Materialist: From Baked Appearance to Editable 3D Assets 

**Authors**: Xin Yang, Yixin Zhu, Xin Huang, Jiawei Lu, Yifei Feng, Jinglin Liang, Chunchao Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.41872)  

**Abstract**: Native 3D generators produce detailed textured meshes within minutes, but their baked textures lack the material regions artists need for local edits. Turning these meshes into editable assets requires deciding which surface components to separate, at what granularity, where they lie on the mesh, and how to shade them. In a six-asset pilot, general-purpose coding agents driven by frontier closed-source vision-language models (VLMs) can write their own labeling code, but open-source backbones are generally slower and less accurate. We introduce Materialist, an agent workflow that delegates segmentation and multi-view geometry to specialized tools while leaving semantic decisions to the VLM. We fine-tune SAM 3.1 with a dense competition head to jointly decode point-text prompts in a single rendered view into mutually exclusive material masks. The prompts determine segmentation granularity, allowing the agent to revise regions for the editing task. We train the segmenter on automatically generated point-mask pairs and public material and part datasets. On 99 artist-authored TexVerse assets with ground-truth material regions, Materialist achieves an oracle mIoU of 0.732 versus 0.636 for the strongest 3D part segmentation baseline, while producing fewer than half as many regions. It also scales to generated assets with millions of faces. With open-source VLMs, Materialist matches the quality of general coding agents driven by closed-source VLMs. Compared with the same open-source VLMs in stock Codex, it uses 4.7x less time and 6.8x fewer tokens. 

---
# Where Does the Adapter Go? Disentangling Sub-Step Deletion from Group-Scale Collateral Damage in Quantized LoRA Merging via Subspace-Compensated Folding 

**Authors**: Sandeep Kunkunuru, Madhulatha Mandarapu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41870)  

**Abstract**: Low-rank adaptation (LoRA and QLoRA) trains a rank-$r$ update $\Delta = (\alpha/r) B A$ over group-quantized weights $W_0 \in \mathcal{Q}_{b,G}$, yet deployment forces a trade-off: an unmerged floating-point sidecar adds 27.7%-31.4% batch-1 latency on embedded models, whereas naive dequantize-merge-requantize (DMR) into 3-4-bit weights degrades accuracy. Prior work conflates sub-step entrywise deletion with scale-perturbation drift on untouched base weights and lacks a calibration-free fix for unconstrained adapters. We close both gaps. First, an eight-arm counterfactual protocol with a No-Adapter Requantization Control snaps $W_0$ onto DMR's post-merge scales before attaching exact $\Delta$, proving via the Sub-Step Deletion Law $p_{\mathrm{del}}(\kappa_g) = \mathrm{erf}((2\sqrt{2}\kappa_g)^{-1})$ (0.05 pp MAE across 34 configurations) that 98%-100% of 3-4-bit LoRA entries vanish inside half a grid step while weight Frobenius error anticorrelates with KL divergence ($\rho_{\mathrm{Spearman}} = -0.83$ to $-0.91$). Second, Subspace-Compensated Folding (SCF-Merge) pairs Scale-Aware Grid Optimization (SAGO) with Woodbury $O(d_{\mathrm{in}} r^2)$ Cholesky error feedback on a Rayleigh-normalized Adapter-Gramian $H_{\mathrm{free}} = I + \eta \tilde{F}^\top \tilde{F}$. Using zero calibration data and zero extra runtime bytes, SCF-Merge cuts 4-bit post-merge KL divergence by 75.7%-87.9% (95.1%-97.3% calibrated) across Qwen2.5-1.5B, SmolLM2-1.7B, and Pythia-1.4B (5 seeds) and by 82.2%-95.8% on production Shoonya-350M Rank-64 specialists. 

---
# Automating AI Incident Management: The ASPIRE Framework for Standardized Response in Critical Infrastructure 

**Authors**: Avinash Agarwal, Manisha J. Nene  

**Link**: [PDF](https://arxiv.org/pdf/2612.41834)  

**Abstract**: Artificial Intelligence (AI) is increasingly embedded in critical infrastructure and core organizational processes. However, most incident response mechanisms remain reactive, manual, and poorly suited to AI-specific failures. This gap creates operational, regulatory, and managerial risks for organizations that rely on automated systems. This article introduces the ASPIRE framework, Automated and Standardized Playbooks for AI Incident Response based on Evidence, which provides engineering and technology managers with a structured, evidence-driven method for developing consistent responses to AI incidents. The framework demonstrates how historical incident data can be transformed into actionable, repeatable guidance that supports decision-making and operational governance. Following a design-science research approach, a proof-of-concept prototype is developed and evaluated, using a fine-tuned Large Language Model (LLM) to classify real-world incidents and generate structured response playbooks. The prototype achieved 93% categorization consistency against expert-reviewed labels, and 92% of generated playbooks were rated as highly relevant and actionable by domain experts (with 70% receiving unanimous panel approval). These initial findings suggest that automated, data-driven frameworks of this type may enhance organizational resilience, strengthen compliance readiness, and improve the reliability of AI-enabled operations. ASPIRE provides a management-oriented blueprint for operationalizing AI governance in engineering practice. 

---
# SourceKV: Efficient KV Retrieval for Long-Context LLM Inference via Head-Level Index Sharing 

**Authors**: Chengwu Long, Weizhong Huang, Yue Zhang, Zhipiao Liu, Xutao Weng, Yiwu Yao, Zhixiang Ren, Yan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41824)  

**Abstract**: Long-context LLM inference is increasingly constrained by the KV cache, whose memory footprint and per-step access cost grow with context length. To mitigate this bottleneck, KV retrieval preserves the complete historical cache for later access and dynamically selects a subset of KV pairs at each decode step. However, many existing retrieval methods reduce per-head selection cost by grouping tokens into pages and ranking pages rather than individual positions. We instead reduce full-history scoring along the head dimension. We find that each KV head can reuse token indices from one of a few source KV heads, yielding outputs closer to those under its own token-level top-$b$ indices than those from page-level proxies. Based on this observation, we propose SourceKV, which performs one-time offline calibration to select source heads and target-to-source routes. During decoding, only the selected source heads perform token-level scoring over the complete history; each KV head reuses its routed source indices and computes attention with its own retrieved KV pairs. Experiments on four long-context benchmarks and six models spanning dense, MoE, and hybrid-attention architectures show that SourceKV matches or outperforms all evaluated KV cache compression baselines while remaining close to FullKV, with 17.7% lower decode latency than FreeKV on an A800 GPU at 128K context. 

---
# Learning-Assisted Multi-Target Direct Localization in Cooperative ISAC Networks 

**Authors**: Sining Liu, Dawei Gao, Xuepan Zhang, Zhiguo Shi, Guisheng Liao  

**Link**: [PDF](https://arxiv.org/pdf/2612.41821)  

**Abstract**: This letter proposes a learning-assisted multi-target direct localization framework for cooperative integrated sensing and communication networks. A candidate-aware gated U-Net fuses link-wise likelihood maps to identify a compact set of promising target locations, thereby reducing the global search space. The resulting candidates are jointly screened using a variable-projection criterion based on the original complex observations, followed by Levenberg-Marquardt refinement for continuous position estimation. Simulations demonstrate improved candidate reliability and localization accuracy close to global joint direct position determination with substantially reduced computational cost. 

---
# Training-free, target-annotation-free, zero-shot whole-heart segmentation across MRI views, datasets and centres using one anatomical library 

**Authors**: Jie Cao, Xiaoke Hao, Ke Lv, Weipeng Liu, Wenxue Zhang, Yuanquan Wang, Shoujun Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.41793)  

**Abstract**: Automated cardiac MRI segmentation faces three challenges. Networks can lose accuracy across centres or scanners. Extending them to new views or structures often requires retraining. Supervised training depends on expert annotations. Our goal is to segment seven cardiac structures in any imaging plane, on any cardiac MRI dataset and at any centre. We propose a training-free, zero-shot framework for whole-heart segmentation using a library of 46 labelled 3-D MR volumes from CARE 2025. We indexed 228,889 resliced planes using frozen DINOv2 features. For each target image, we retrieve visually similar slices. Frozen SAM 2 uses these slices and their masks as memory to generate an initial segmentation. We estimate the target plane's position and orientation from the predicted masks. We then reslice the library hearts to match this plane and refine the segmentation. Our method outperformed the best training-free baseline by 23-31 Dice points on short-axis images from five datasets. On long-axis images from two datasets, refinement improved mean Dice by 4.4-6.7 points over the initial SAM 2 segmentation. On held-out CARE 2025 hearts, mean Dice was 0.801 across five standard views when we supplied the view class. Our method required no additional training, target annotations or manual prompts. 

---
# Gate3R: Confidence-Gated Prior Selection for Feed-Forward 3D Reconstruction 

**Authors**: ShaoWei Huang, Jiarui Chang, Ziyu Yang, Yuting Yu, Mingchi Sun, Yu Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.41763)  

**Abstract**: Feed-forward 3D reconstructors increasingly accept optional geometric priors -- depth maps, poses, intrinsics -- via modality-dropout conditioning, yet real-world priors vary widely in quality: degraded inputs can inflate depth error by more than 5x. Selective prior utilization -- deciding at inference time whether to trust upstream geometry -- has not been studied for these models. We propose Gate3R, a training-free confidence gate that runs the reconstructor with and without priors, compares multi-view confidence across the two paths, and retains the prior-conditioned output unless the image-only path exceeds it by a margin. Gate3R adds zero trainable parameters at 1.67x total model compute. On ScanNet++, Gate3R retains clean priors that reduce depth error by 60% while rejecting all harmful ones, cutting overall error by 11.0%; on a real COLMAP pipeline it converts a 52% naive degradation into a 1.4% improvement with 94% oracle agreement. The same rule transfers to Pow3R without retuning. 

---
# Orthogonal Preconditioning Axes in Heavy-Tailed Output Spaces: Local Adaptivity Meets Global Spectral Conditioning 

**Authors**: Pengbo Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41755)  

**Abstract**: Modern matrix-orthogonalized optimizers accelerate hidden transformer layers, yet leave heavy-tailed vocabulary output matrices on diagonal AdamW. We prove and verify across a $34\mathrm{M}$--$252\mathrm{M}$ Chinchilla ladder that local coordinate adaptivity and global spectral conditioning form orthogonal preconditioning axes addressing distinct pathologies. Under Zipfian skew, negative softmax gradients on unchosen rare tokens share a rank-$1$ mode aligned with the residual mean $\bar{h}$: diagonal AdamW equalizes row scales across frequencies yet projects this drift onto $\mathrm{sign}(\bar{h})$, collapsing embeddings ($\mathrm{SR}=2.9$--$3.7$). Conversely, dropping second moments fails at steep skew: raw Muon bloats head-to-tail row norms ($2.86\times$) and hurts rare tokens, while AF-Muon V2 stays collapsed ($\mathrm{SR}=3.84$) at $9.4\times$ slower embedding steps. Composing both axes via transposed $\mathrm{NS}_5$ over AdamW moments (EmbOrth: $8$ lines, $0.0$ MB extra state, $<0.5\%$ step overhead) retains Hybrid Muon's compute scaling while flattening Fisher-Rao pullback spectra ($-82.9\%$ at $252\mathrm{M}$), cutting peak activations $51.5\%$--$73.2\%$, and reducing static $\mathrm{W8A8}$ error $2.81$ pp vs. Hybrid Muon ($18.75$ pp vs. AdamW) at minimal perplexity trade-off. Causal switching, untied dissection, and bias falsification isolate this effect to the softmax output head, establishing a Bulk-vs.-Crest law: spectral conditioning acts not as a perplexity trick, but as an independent geometric lever governing residual outliers and low-bit deployability. 

---
# Student Performance Improvement in the Single-Variable Calculus Track with Course-Bound AI Agents: An Analysis of the First Pilot of AID-CIF 

**Authors**: Juan B. Gutiérrez, Reza Aghayan, Armando Arciniega, Zhiyuan Jia, Floran Kacaku, Cody Olsen, Jose Palacios, Ramon Perez, Cynthia Roberts, Darlene Roebuck, Matthew Schurmann, Tong Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41723)  

**Abstract**: Students who used course-bound AI agents for homework in gateway mathematics scored 8.6 points higher at the end of the term than comparison students of the same instructors with the same first-exam score. They also had half the odds of a withdrawal or a mid-term grade of D or F. Classmates who never used the AI scored like comparison students. These findings come from a retrospective, exploratory analysis of the first pilot of the AI-Enhanced Dynamic Curriculum Integration Framework (AID-CIF) in four gateway mathematics courses at a public research university in Fall 2026. Nine instructors chose 15 of their sections, with 648 students, to do homework on the ALICE platform. Of those students, 42\% used the AI. Whole ALICE sections scored about five points higher than comparison sections of the same instructors on the second exam and six points higher on the final exam, a difference near 0.2 standard deviations, after scoring like them on the first exam. The interval for the final exam excludes zero with sections as the units of analysis and reaches zero with instructors as the units. For whole sections the rate of withdrawal or a mid-term grade of D or F is lower by an amount that is not distinguishable from zero. The AI channel that reached students was a review of work in progress, mostly at the moment of submission. The evidence is observational. Use of the AI was not assigned: the students who used it were ahead by the first exam and did more homework. Instructors chose their sections and graded the exams. Read against the propositions of ALICE, the pilot produced no evidence against an effect on achievement, but it is an incomplete test of that effect, and it does not test the proposed mechanism. We state the design changes that the next iteration needs. 

---
# Energy-Decrease Training for Learned Conjugate Directions 

**Authors**: Reza Akbarian Bafghi, Rahul Sharma, John L. Davenport, Maziar Raissi  

**Link**: [PDF](https://arxiv.org/pdf/2612.41720)  

**Abstract**: Learned iterative solvers are often trained without solution labels by minimizing post-correction residuals. For symmetric positive-definite systems, this can underweight low-eigenvalue error that remains large in the solution. The energy-decrease variant of the Deep Conjugate Direction Method (E-DCDM) trains learned conjugate directions to maximize exact one-step energy decrease, normalized by the error energy visible on a small coarse space. The loss uses no solution labels and leaves the deployed solver unchanged. With identical networks and matched recurrent training states, it reduces solution error by factors of $6.6$-$9.8$ across paired seeds on Darcy and screened Poisson after eight operator products under a shared optimizer recipe. Separately tuning each loss reduces the screened-Poisson gain to factors of $3.3$-$5.4$. Tests on fresh data with fixed checkpoints preserve the advantage. Numerical eigenmode and weighting controls support contributions from both spectral priorities and training-state weighting. Extensions to 3D operators and static linear elasticity show that solution error can improve while residual error grows. Coarse-space selection remains empirical, and the timing results do not establish a general advantage over classical solvers or algebraic multigrid. Code: this https URL 

---
# Generalist Policy for the k-Server Problem on Graphs using Deep Reinforcement Learning with Action-Value Decomposition 

**Authors**: Iliyas Bektas, Ayan Mukhopadhyay, Aron Laszka  

**Link**: [PDF](https://arxiv.org/pdf/2612.41712)  

**Abstract**: The online k-server problem on graphs is a fundamental computational problem that can model a wide range of real-world tasks, such as dispatching ambulances to serve accidents or taxis to ride requests. While most prior work on the k-server problem focused on online algorithms, reinforcement learning (RL) promises policies that require low computational effort during execution, which is critical in time-sensitive applications. However, no existing RL method scales beyond small problem instances. To address this gap, we introduce generalist policies for the k-server problem. A generalist policy is trained once and can then be applied without retraining to graphs of any size, with any edge lengths, directed or undirected, and with any number of servers, which is crucial in applications where environmental conditions and the set of available resources may change over time. We achieve this by introducing a novel architecture that decomposes the action-values of a policy into global and local terms, estimated from a shared graph-convolution backbone. Using the exact optimal action-values of small instances, we show empirically that the choice between actions depends mostly on information available to the local term, which is why a policy trained on small graphs performs well on graphs of any size. We evaluate generalist policies experimentally on a variety of graph classes against well-established baselines, demonstrating their performance, transferability, and practical utility. 

---
# MotionV2R: LLM-Assisted Clinical Report Generation from Functional Assessment Videos for Patients with Multiple Sclerosis 

**Authors**: Mingrui Ma, Muyu Yang, Sarah Wiehe, Tiffani S. Franada, Manuel Enrique Hernandez, Brynn Adamson, Yiwen Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.41711)  

**Abstract**: Functional assessments are essential for tracking neurological conditions such as Multiple Sclerosis, where the results are typically summarized as a report with motion descriptions. Existing practice relies on manual reporting, while computerized motion capture systems remain expensive and inaccessible for daily monitoring. Recent advancements in 3D pose estimation using single-camera videos offer a reliable, scalable, and low-cost option for accessible motion analysis at local clinics and homes. However, two challenges remain: 1) imprecise patient tracking when a clinician is required to walk alongside the patient to prevent sudden falls; 2) limited clinical interpretability when the report contains mainly numeric values without clinical insights. To tackle these challenges, we propose MotionV2R, a novel video-to-report framework that enables precise patient tracking and clinical evidence-grounded reporting from monocular videos. Specifically, we make 3 key advancements: 1) Identity-Guided Trajectory Separator that accurately tracks patient trajectories despite multi-walker occlusion through spatiotemporal associations; 2) Clinical Evidence Encoder that extracts movement from both video observations and expert demonstrations for clinical insight distillation; 3) Clinical Report Composer that uses domain-specific references to generate a clinical report guided by specific tasks. We evaluated MotionV2R on 22 patients (243 trials) across three standard functional assessments: the Timed 25-Foot Walk, Timed Up and Go, and Berg Balance Scale. Results show that MotionV2R achieves 88.26% in Micro Recall, outperforming the Vision Language Model baseline by 56.06 percentage points. For biomedical research, MotionV2R provides a basis for scalable, low-cost analysis of neurological conditions from routine assessment videos. 

---
# Lightweight Audio Deepfake Detection with Robust Cross-Dataset Generalization 

**Authors**: Wei-Chieh Peng, Ming-Feng Tsai, Chun-I Fan, Tomohiro Morikawa  

**Link**: [PDF](https://arxiv.org/pdf/2612.41698)  

**Abstract**: Audio deepfake detectors achieve strong results on standard benchmarks such as ASVspoof 2019, yet degrade substantially on data from unseen sources, recording conditions, and generation methods. This cross-dataset generalization gap, together with the memory budgets of edge devices, remains a major obstacle to practical deployment. This paper presents a lightweight detection system that combines three architecturally complementary models (AASIST, Wav2Vec 2.0, and Whisper) in an equal-weight ensemble, and compresses them through structured pruning and quantization, shrinking the ensemble to a small fraction of its original footprint. Evaluated on four public datasets under a strict cross-dataset protocol in which all models are fine-tuned solely on ASVspoof 2019, the compressed ensemble attains the lowest average Equal Error Rate across the unseen corpora among all evaluated systems, surpassing GBscale foundation models. These results show that generalization and edge deployability are not in tension. 

---
# Just Look at the Weights: Auditing LoRA Adapters Without Running the Model 

**Authors**: Yosef Sokol  

**Link**: [PDF](https://arxiv.org/pdf/2612.41691)  

**Abstract**: Fine-tuning can give a language model hidden behaviors that are difficult to detect with black-box auditing. Most auditing methods require running the model, but models can tell when they are being evaluated and might act differently. We therefore present a weights-only auditing method for LoRA adapters. We project the weight updates onto the vocabulary, standardize the word scores against benign adapters, and present only the highest-scoring words to an LLM auditor (Claude Opus 5.5). In a pre-specified test on 45 held-out adapters from AuditBench, a benchmark of adapters with known hidden behaviors, each auditor was given the word lists of about 20 adapters. The auditors correctly identified the hidden behavior of all 45 adapters and did not flag any of the 37 benign adapters included with them. In a later test, each auditor was given the word lists of only one adapter, and the auditors identified 37 of the 45 adapters and flagged 4 of the 37 benign adapters. Because Claude Opus 5.5 may have recognized the benchmark, we repeated the first test with two alternatives. One was GPT-5.4, which did not list any of the benchmark's behaviors in a contamination check. The other was a word-overlap baseline that selects from a list of behavior descriptions without using a language model. Both were less successful but still recovered the behavior of about two thirds of the held-out adapters. On a separately constructed collection of adapters, Claude Opus 5.5 identified the hidden behavior of just over half of the adapters in a pre-specified test and its replication. However, the word lists revealed the subject of a behavior more consistently than its direction (for example, for or against regulation). Overall, the weights of the adapters we audited contain recoverable information about hidden behaviors, but what an auditor infers from this information seems to depend in part on its prior knowledge. 

---
# Intent Debt Paid, Cognitive Debt Remains: An Empirical Study of Developer Understanding and Intent Traceability in Pre-Coding Review for LLM Coding Agents 

**Authors**: Haotian Liu, Mingyue Zhang, Nianyu Li, Jialong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.41683)  

**Abstract**: Context. Before coding begins, developers can review an agent's account of the task and make implicit requirements explicit. Objective. We examine which gaps persist in the account (intent debt) and in developers' understanding (cognitive debt). We trace requests into patches and tests. Method. Twenty-four participants each reviewed accounts of three tasks, presented as prose or source-linked constraints. We compared answers before and after review, examined account revisions, and analyzed 504 coding attempts across ten tasks and three models. Results. Developers flagged missing, incomplete, or contradictory statements in 48 notes or edits. In 37 cases, the next account stated the requested constraint in full. After two rounds of source-linked review, accounts fully stated 70 of 72 assessed constraints. Mean accuracy in this group rose from 51.4% to 83.3%. Participants answered 11 item pairs incorrectly twice, although the accounts fully stated the relevant rule for ten. Mean confidence on these 11 pairs rose from 31.2% to 55.6%. Initial and final patches received the same verdict in 109 of 123 request-model comparisons. Task criteria exactly matched 20 of 24 core behaviors and four of 25 boundary conditions. Conclusions. Developers still misapplied rules that the accounts stated in full. A reviewer can compare the developer's prediction for a specific call with the written rule and the patch's behavior. 

---
# PHIDet: Profile-Guided Head Intervention for Few-Shot Remote Sensing Object Detection 

**Authors**: Yimeng Tao, Yan Ding, Bo Mo, Dawei Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.41675)  

**Abstract**: Few-shot remote sensing object detection requires a pretrained detector to use visual cues that may remain latent under limited supervision. In GroundingDINO, masking a single attention head can either improve or degrade detection, raising the question of how to use this variation during adaptation. We propose PHIDet, which uses the change in detection accuracy after masking each head to guide both fine-tuning and inference. Interventional Head Profiling (IHP) measures the signed change in mean average precision (mAP) for each of 240 heads on a validation set. Profile-Guided Stochastic Regularization (PGSR) masks heads less often when their removal hurts detection and more often when it improves detection. Profile-Guided Deter- ministic Masking (PGDM) reuses the same scores at inference to suppress heads whose removal improved mAP beyond a fixed threshold. On the held-out test sets, PHIDet improves over the GroundingDINO baseline by 3.4 to 4.8 mAP points on DIOR and 3.5 to 8.1 points on NWPU-VHR-10 across the evaluated shot settings. 

---
# Face2Blood: A Physiological Foundation Model for Predicting Blood-Related Health Indicators from Face Videos 

**Authors**: Yusuke Akamatsu, Terumi Umematsu, Kentaro Nakahara, Yoshinori Tamada, Koichi Murashita  

**Link**: [PDF](https://arxiv.org/pdf/2612.41652)  

**Abstract**: Blood-related health indicators play an important role in assessing the risk of serious diseases, yet their measurement typically requires invasive blood tests or specialized medical equipment. In this work, we investigate the prediction of multiple blood-related health indicators from face videos as a step toward accessible and non-invasive health screening. We propose Face2Blood, a physiological foundation model designed to learn transferable representations for a range of downstream health prediction tasks. Face2Blood jointly processes remote photoplethysmography (rPPG) signals and face images through blood pressure-aware contrastive learning (BPCL) and pulse morphology learning (PML). BPCL aligns rPPG and facial representations according to blood pressure similarity, enabling physiologically informed multimodal representation learning. PML further encourages the rPPG encoder to capture meaningful cardiovascular characteristics by predicting pulse morphology features. We also introduce physiological consistency, defined as the cross-modal similarity between the rPPG and face embeddings, and demonstrate its effectiveness as a confidence score for downstream predictions. Experiments involving 6.6K individuals for foundation-model training and 1.8K individuals for downstream evaluation---the largest-scale study to date in rPPG research---demonstrate the effectiveness and generalizability of Face2Blood, which achieves a mean AUC of 0.81 across multiple blood-related risk classification tasks. 

---
# Tarot: Optimizing RL Post-Training with Predictive Filter and Group-Utility-Aware Scheduler 

**Authors**: Gangmuk Lim, Aneesh Durg, Brighten Godfrey, Christopher J. Rossbach, Aashaka Shah, Roshan Dathathri  

**Link**: [PDF](https://arxiv.org/pdf/2612.41639)  

**Abstract**: Large Language Models (LLMs) are post-trained with Reinforcement Learning (RL) to improve their performance on specific tasks. In group-based RL methods, rollout generates multiple trajectories per prompt, forming a group; during training, the model learns from differences in the rewards among trajectories in the same group. Prior systems reduce the time to complete a trajectory or a group, but groups where all trajectories succeed or all fail teach the model nothing. Post-training systems discard such groups after rollout, yet generating them costs as much as generating any other group.
We present Tarot, a set of plugins to the rollout system that reduce wasted rollout work and improve post-training goodput. Tarot uses the initial trajectories of a group to predict whether the group is useful to the trainer and discards groups that are unlikely to be useful. The predictor is based on simple decision trees that are learned during rollout, so it adapts to both the current model and the dataset. Furthermore, Tarot prioritizes groups based on their arrival order and predicted usefulness, and schedules each trajectory with its group's priority. On up to 16 NVIDIA H100 GPUs, Tarot improves the end-to-end post-training time for the same training steps by 1.21x on average across four workloads compared to the state-of-the-art, while preserving accuracy. For Qwen3-8B on 8 H100 GPUs with the Terminal-Bench dataset, Tarot reaches the same accuracy level 1.52x faster, reducing the time to reach it from 29.6 hours to 19.5 hours. 

---
# Can One Contract Teach a Switch? Contract-Conditioned Preference Training, and How Evaluations Manufacture Switches 

**Authors**: Kapil Wanaskar, Gaytri Jena, Vinija Jain, Aman Chadha, Amitava Das  

**Link**: [PDF](https://arxiv.org/pdf/2612.41630)  

**Abstract**: A deployer who rewrites a safety contract in the system message expects a contract-conditioned model to change its behavior. We show when preference training can deliver that switch. When each contract has its own parameters, a contract-conditioned preference loss splits into one term per contract. Training on one contract then leaves the switch between two unseen contracts unsupervised: it can move only through parameters the contracts share. On Llama-3.1-8B, two contracts per request open a large switch on the trained contract pair (judge gap +0.51), while one contract at matched steps opens almost none. We then show that our own earlier evaluation itself made most of the switches it reported for one-contract models. Loading each model without the adapters it was trained on and scoring refusal by phrases both inflate the refusal shift, and the errors interact. Our checks find that a prompted instruction-tuned model switches the right way on all five contract pairs it never saw, while the trained switch carries to one to three of them, by seed. Contract switching must be trained as a contrast, and measured on the checkpoint that ships. 

---
# TAMD: Training-free Token-level Adaptive Max-min Decoding for Multiple Objectives 

**Authors**: Nuoya Xiong, Aarti Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.41622)  

**Abstract**: Aligning language models to multiple human preferences is essential for serving diverse user needs, as real-world applications often require balancing objectives such as helpfulness, safety, sentiment, and task performance. We study training-free max-min alignment, where existing expert models, each optimized for a different preference dimension, are leveraged at decoding time to generate responses that balance these objectives, especially the worst-performing one. Unlike classical multi-objective RLHF methods which require training reward models and optimizing the final policy, our training-free setting assumes only access to existing expert models, without further training or explicit reward models. Recent training-free approaches combine existing experts through model merging or logits-level multi-objective decoding, but typically use fixed aggregation weights across all prompts and token positions, limiting their ability to handle context-dependent objective conflicts. We propose a decoding-time algorithm that adaptively combines expert logits at the token level using implicit reward signals derived from the models themselves. By shifting weights toward the current bottleneck objective during generation, our method avoids relying on a fixed global trade-off. Experiments on diverse multi-objective alignment tasks show that our method achieves stronger max-min performance than existing baselines without requiring additional training. 

---
# Security of Subagent Delegation in Coding Agents: Risk Depends on the Model and the Attack 

**Authors**: Veysel Alevcan, Nuno Mateus-Coelho, Luís Miguel Campos  

**Link**: [PDF](https://arxiv.org/pdf/2612.41615)  

**Abstract**: Coding agents hand work to subagents, but it is unclear whether delegation adds security risk and which controls survive it. In a simulated repository we compared a single agent with a main agent that must delegate, on DeepSeek-V4.1-Flash (552 billion backbone parameters) and Qwen4-35B-A3B (35 billion, 3 billion active): a first study of 10,008 runs per model, then a confirmation study of 3,648 runs per model on new scenarios with hypotheses fixed in advance. An attack through the project instruction file caused harm in 167 of 288 single-agent runs and 242 of 288 delegated runs on Qwen4, repeating an earlier result; DeepSeek showed 143 and 160. A request hidden in a document did harm less often under delegation on both models, by similar amounts. In the first study, the increases mostly disappeared when the main agent could also work itself. No planned contrast was confirmed on both models, and a false-value effect from the first study did not replicate on DeepSeek. On Qwen4, an inherited command rule left more harm than a check at the protected resource, which in turn blocked requested work on protected folders. Delegation risk therefore needs testing for each model and attack. 

---
# Should SFT Prefer the Familiar? Diversity Collapse and Recovery via Model Merging 

**Authors**: Nuoya Xiong, Aarti Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.41608)  

**Abstract**: Supervised fine-tuning (SFT) is widely used for downstream adaptation and often serves as initialization for further reinforcement learning (RL). Recently, several methods have improved SFT by upweighting tokens that are already familiar to the current policy. Some approaches such as DFT prioritize high-probability tokens within external data, while some approaches train on self-generated trajectories, which naturally contain tokens that are familiar to the current model. Although these methods have good post-SFT performance, we empirically find that preferring familiar tokens in SFT can substantially reduce policy diversity and lead to worse subsequent RL performance. We further show theoretically that such methods create a self-reinforcing dynamic that progressively contracts the model's effective support, causing the model to become overly concentrated and reduce diversity. To mitigate this effect, we propose a simple recovery approach: merging the fine-tuned model with its pretrained base model before RL. This approach can restore diversity lost during fine-tuning while preserving the gains in post-SFT performance. Across multiple mathematical reasoning and code generation benchmarks, base-model merging consistently outperforms recent SFT variants and standard regularization approaches such as KL-divergence regularization, yielding improvements in both post-SFT accuracy and subsequent RL performance. 

---
# Constellation Shaping for Continuous Reconstruction: A Paradigm for Vector-Quantized JSCC 

**Authors**: Tianyi Xu, Jialing Zhao, Longying Hong, Fu Zou, Jialiang Wu, Mingming Ma, Yi Niu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41584)  

**Abstract**: Vector-quantized (VQ) image codecs compress visual features into a compact discrete vocabulary, offering a far more efficient digital interface than continuous DeepJSCC or correlation-blind uniform scalar quantization. However, adapting VQ codecs to wireless channels faces two fundamental hurdles: existing VQ transmission methods rely on condition-specific designs that degrade under deployment mismatch, while conventional recover-then-reconstruct pipelines discard observation detail through hard symbol lookup over source-agnostic constellations. To bridge compression and communication, we introduce AsymVQ-JSCC, a lightweight plug-in interface built on an asymmetric principle: discrete transmission, continuous reconstruction. Grounded in an affine risk decomposition that quantifies the error penalty of discrete codeword constraints, our interface wraps the physical channel with two lightweight linear modules. Specifically, a source-aware mapper aligns constellation geometry with semantic similarity, whereas a continuous receiver lifts noisy I/Q observations directly into the spatial decoder's latent space to avoid abrupt boundary-crossing artifacts. Crucially, AsymVQ-JSCC operates with a single fixed model per rate across diverse SNRs and fading channels without transmitter reconfiguration, while plugging seamlessly into both single-scale and multi-stream VQ codecs, including EF-LIC. With the same backbone on Tecnick at 10 dB AWGN, AsymVQ-JSCC reduces LPIPS and DISTS by 58.3% and 43.1% versus CAVQ. Across four benchmarks, it lowers LPIPS relative to adaptive digital links under AWGN and Rayleigh fading. Code has been released in this https URL. 

---
# CAVAL: Calibrated Runtime Action Verification for LLM Agents without a Trusted Runtime Reference 

**Authors**: Nahom Birhan, Mahmoud Nazzal, Daniel Takabi  

**Link**: [PDF](https://arxiv.org/pdf/2612.41579)  

**Abstract**: Large language models (LLMs) are increasingly used as agents that complete tasks by interacting with external tools, applications, and resources. These interactions can expose agents to malicious instructions that steer their actions toward an adversary's objective. Some existing defenses derive a reference for acceptable behavior from the user task. That reference can reflect the adversary's objective when the task itself is malicious. Others use an instruction-following LLM to assess whether content or behavior is malicious. These judges may also be exposed to adversarial content, and their decisions alone do not establish a bound on interruptions to benign work. We present CAVAL (Calibrated Action Verification for Autonomous LLM agents), a runtime verifier that checks proposed actions before execution, without treating the user task as a trusted reference or relying on an instruction-following judge. CAVAL scores a graph of the execution history and proposed action using a relational graph neural network over frozen text embeddings. The scorer has 43K trainable parameters and takes a median of 12 ms on a GPU, with no generative-model calls. Split conformal calibration on held-out benign traces sets the intervention threshold and, under exchangeability, bounds the probability of a first false alarm on a benign trace in finite samples. Across seven suites from two benchmarks, CAVAL reduces injected-attack success from 38.4% to 5.3%. When the user task contains the adversary's objective, attack success falls from 80.6% to 26.7%, below the evaluated defenses. Benign task completion is 47.0%, comparable to state-of-the-art defenses, against 55.0% without a defense. These results show that execution history can support action verification before execution without a trusted task or an instruction-following judge. 

---
# Measuring the calibration of non-binary ratings 

**Authors**: Bhaktipriya Radharapu, Evangelia Spiliopoulou, Mark Tygert, Adina Williams  

**Link**: [PDF](https://arxiv.org/pdf/2612.41565)  

**Abstract**: Many systems of ratings or gradings allow values other than only the 0 and 1 of binary ratings. Likert scales (integer values) and continuous ranges are common scales for ratings, for example. The divergence or similarity between responses from a large language model (LLM) and the ground truth typically yields results on a continuous range, not limited to 0 and 1, too. Limiting ratings to only 0 and 1 is standard in classical conceptions of "calibration," so they clearly require some extensions to handle the many applications in which ratings are not necessarily binary. Calibration involves estimates of confidence in the ratings, such as those that a machine-learned model like an LLM can easily provide. Cumulative statistics developed for assessing the calibration of confidence levels for binary ratings turn out to extend to assessing the calibration of confidence in such non-binary ratings. In the binary case, a confidence of x% (where x is an arbitrary number from 0 to 100) is perfectly calibrated when x% of the associated ratings are correct and the rest are incorrect. Calibration of non-binary ratings can be defined similarly, based on any function measuring the divergence or difference between ratings. Recently developed cumulative methods can then measure such calibration, via graphs and statistics summarizing the graphs into scalar metrics. 

---
# HeadPoseFormer: A Compact Motion-Token Transformer for Low-Latency Head-Pose Prediction on XR Edge Devices 

**Authors**: Chaitanya Peshin, Upendra Yanamandra Seetharaman, Aakash Namboodiri, Devansh Jain  

**Link**: [PDF](https://arxiv.org/pdf/2612.41559)  

**Abstract**: Extended-reality (XR) headsets must predict head orientation to hide motion-to-photon latency. We present HeadPoseFormer, a compact transformer that predicts orientation 200 ms ahead for unseen users in the 9th Activity and Behavior Computing (ABC) Challenge. The challenge gives up to 400 past quaternions at 100 Hz, and HeadPoseFormer uses only the latest 100 (1 s). We propose motion features comprising head-frame angular velocity and tilt, which do not depend on the user's facing direction (yaw). In the 200-sample variant, these features reduce error by 11.1% compared with raw quaternions. A convolution block then groups the features into 19 tokens of 50 ms each, which a transformer encodes. Rather than predicting future poses directly, the decoder extrapolates the current angular velocity with learned per-step gains and predicts only a residual correction. With 121,892 parameters, HeadPoseFormer reaches $4.52^\circ$ error at 200 ms on 1,330 BOXRR-23 test users, 19.1% below tuned damped velocity. On the organisers' hidden test data, it scored $4.65^\circ$ at 1.2 ms per window on a Qualcomm neural processing unit (NPU), ranking second overall and joint first for innovation. 

---
# Compact Ordinal Interfaces for Monotone-Invariant Cross-Domain Transfer in Chest X-Ray Vision-Language Models 

**Authors**: Eman Ali, Sathira Silva, Muhammad Ibraheem Siddiqui, Muhammad Haris Khan  

**Link**: [PDF](https://arxiv.org/pdf/2612.41550)  

**Abstract**: Cross-domain chest radiograph analysis with frozen medical vision-language models (VLMs) remains sensitive to acquisition shifts and intensity-calibration differences across institutions. We present Monotone-Order Structural Sketch (MOSS), a compact ordinal canonicalization front end that compresses dense Neighborhood-Consistent Binary Transformation (NCBT) representations from 224 to 25 channels via sparse 32-comparison spatial stencil sampling, 12 pooled directional and radial statistics, five quadratic ordinal projection coefficients ($d_{\mathrm{poly}}=2$), and eight fine-scale comparison channels. MOSS preserves exact mathematical invariance under strictly increasing pointwise-intensity remappings while feeding the reconstructed grayscale images directly into downstream VLMs such as CheXzero, without modifying the backbone. Evaluated on MIMIC-CXR and transferred zero-shot to CheXpert, RSNA, ZhangLab, and VinDr-CXR using fixed source-calibrated decision thresholds, MOSS achieves a higher area under the receiver operating characteristic curve (AUC) than raw inputs on three of the four external benchmarks (RSNA, ZhangLab, and VinDr-CXR), while reducing the first-layer parameter count and multiply-accumulate operations (MACs) by $8.96\times$ and peak GPU memory footprint from $1.84\text{ GiB}$ to $0.42\text{ GiB}$ relative to reproduced NCBT. Transductive diagnostics on MIMIC-CXR to CheXpert show an $11.9\%$ reduction in proxy A-distance alongside a reconstructed-to-raw Laplacian sharpness ratio of approximately $0.46$, highlighting a clear trade-off between interface efficiency, high-frequency detail retention, and cross-domain transfer fidelity. 

---
# MeshPrior: Training-Time 3D Supervision for Photorealistic Generation 

**Authors**: David Yang, Luis Park, Amber Eikenberry, Travis Hammond, Kevin Villanueva, Steven Hogue  

**Link**: [PDF](https://arxiv.org/pdf/2612.41529)  

**Abstract**: Portrait captions often describe an action yet leave body position unclear. We introduce MeshPrior, a method that uses body geometry during training while keeping generation text-only. We fit a 3D mesh to each training photograph and render it in place of the person, preserving the surrounding scene. The model learns to reconstruct the photograph from this guide and its caption. We also compare upper-body joint locations in the decoded prediction with targets projected from the mesh. At inference, the generator needs only a text prompt. In a paired study of 64 Ming Image 0.2 cases, MeshPrior earned 68.8% of preference credit for photographic realism against the base model. Across 200 matched portrait prompts, MeshPrior scored higher on average than plain fine-tuning on five automated preference measures for both Ming Image 0.2 and FLUX.3. The guide accounted for most of the observed gain in image quality on Ming Image 0.2, whereas quality changed little on FLUX.3. 

---
# Insights into AI-Generated Phishing Emails: Quality, Manipulation, and Evasion Strength 

**Authors**: Arifa I. Champa, Md Fazle Rabbi, Minhaz F. Zibran  

**Link**: [PDF](https://arxiv.org/pdf/2612.41528)  

**Abstract**: The increasing use of large language models (LLMs) for phishing has led to the development of several AI-generated phishing datasets, but their quality and security implications remain unclear. In this study, we evaluate five publicly available AI-generated phishing datasets from three perspectives, namely structural and linguistic quality, psychological manipulation, and evasion capability. Two human-authored phishing datasets, Nazario and Nigerian Fraud, are used as references. We use both reference-based and reference-free metrics to assess semantic and lexical similarity, linguistic diversity, fluency, and thematic characteristics. We further examine persuasion principles, call-to-action strategies, and impersonation techniques using GPT-4.1-mini. Then, we evaluate evasion against traditional machine learning models, small language models (SLMs), and LLMs.
Our results show substantial variation across the AI-generated datasets. Although they generally differ from human-authored phishing in wording and semantic similarity, several maintain natural linguistic characteristics and coherent thematic structures. They also reproduce established manipulation strategies, particularly authority, visceral appeals, urgency, direct calls to action, and impersonation. Evasion remains low whenmachine learning and SLM detectors are trained on the evaluated datasets. However, evasion increases substantially when pre-fine-tuned SLMs and prompting-based LLMs are applied to unseen data. These findings show that AI-generated phishing datasets are not interchangeable and emphasize the importance of diverse benchmarks as well as cross-dataset evaluation for assessing robustness to AI-generated phishing. 

---
# AgentTreadmill: Scalable and Sustained Network Deception Against AI Agents 

**Authors**: Eyal Lenga, Roy Weiss, Yisroel Mirsky  

**Link**: [PDF](https://arxiv.org/pdf/2612.41517)  

**Abstract**: Autonomous penetration-testing agents have shifted cyberattacks from human-guided workflows to near machine-speed campaigns. Powered by LLMs and tool-use harnesses, these agents probe, exploit, and move laterally around the clock across parallel workers at low marginal cost, while human defenders remain bound to slow, manual response. This creates a sharp asymmetry of speed and scale: offense scales rapidly and cheaply, whereas existing defenses (a single decoy host, isolated decoy copy, or static trap) are quickly exhausted or bypassed in a persistent campaign.
We present AgentTreadmill, a network-level cyber deception framework for autonomous and multi-agent campaigns that prolongs intrusions to human timescales, expanding the defender response window while imposing economic deterrence. AgentTreadmill tackles two core challenges: (i) continuous engagement, by dynamically composing, deploying, and recycling real, diverse, exploitable hosts ahead of an attacker's frontier under bounded resources (the treadmill); and (ii) re-engagement, by distributing actionable references across the network that draw wandering agents back onto deceptive paths (the vector field).
Across over 1,000 runtime hours on 25 sanitized VulnHub targets, AgentTreadmill cuts 24-hour attack success from 100% to 20% against single-agent PentestGPT and from 96% to 16% against multi-agent ARTEX, extending median time-to-compromise from 36 minutes to over 24 hours while raising attacker LLM inference costs by a median of 33x for PentestGPT and 18x for ARTEX (over 150x on individual targets), all on one modest VM with no defensive LLM in the loop. To enable contamination-free evaluation, we also expose pervasive LLM walkthrough memorization on public CTF benchmarks and introduce a sanitization methodology that eliminates it while preserving real exploitation chains. 

---
# Compositional Gender Associations in Language Models 

**Authors**: Haotian Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.41493)  

**Abstract**: Gender association audits usually score cues in isolation, although the association expressed by a language model may depend on how cues are combined. We ask whether isolated cue effects suffice to predict the realized association in a joint context. We introduce Midpoint-to-Contrast (M2C), which separates cue-conditioned association from additive effects shared by matched texts and predicts their representation contrast from their midpoint. Across six instruction-tuned models and 138 unseen cue compositions, we find that cue conflict exposes the limitations of isolated measurements. Aligned cues are often close to additive, whereas in conflicting occupation--hobby combinations a cue with weaker isolated association can prevail over a stronger one. Learned cue weights explain much of this directional pattern, but even after calibration on composition training folds, predictions from joint representations outperform weighted and quadratic models of isolated scores. Across all six models, the improvement in $R^2$ over learned weighted addition ranges from 0.045 to 0.311. Layerwise analysis further distinguishes the early availability of contrast-predictive information from the later emergence of the final association ranking. These findings show why isolated cue scores cannot always characterize gender association in context and motivate bias audits that measure associations in composition. 

---
# Visual Vital Neurons: A Sparse Neuron Set Maintains Visual Viability in Large Vision-Language Models 

**Authors**: Si Chen, Jie Zhao, Jiahe Fan, Qirui Chen, Ziyuan Fang, Feng Tang, Xin Liu, Tianzhu Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41491)  

**Abstract**: Large vision-language models (LVLMs) require image evidence to remain available to downstream language generation, a property we call visual viability. Using a few probe images and neuron-level causal interventions, we identify Visual Vital Neurons (VVNs), an extremely sparse and cross-task-consistent set of vision-encoder neurons. Suppressing VVNs induces visual aphasia: image-dependent performance drops sharply toward the blank-image regime while basic generation and image-irrelevant behavior remain largely intact. The effect generalizes across tasks, model families, and scales, and visual performance degrades when VVN activations are either suppressed or amplified. These results suggest that VVNs form a tightly calibrated mechanism that keeps visual evidence online rather than storing task-specific knowledge. This interpretation further motivates VVN-aware quantization, where protecting VVN-related weights improves low-bit accuracy at negligible memory overhead. Extensive experiments validate the proposed mechanism and demonstrate the practical value of VVN-aware low-bit quantization. 

---
# Training Deep Networks as Teams of Reinforcement Learning Agents 

**Authors**: Stephen Chung, Wenyu Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.41475)  

**Abstract**: Backpropagation powers modern deep learning, yet it requires a separate backward pass through differentiable activations, leaving biologically motivated rules behind at scale. Prior work introduced Weight Maximization (WM), a local, backward-phase-free alternative that treats each stochastic binary neuron as a reinforcement-learning (RL) agent rewarded for increasing its outgoing weights. However, it has been shown to work only with two hidden layers on toy RL tasks, and suffers from stability issues when scaling to deeper networks. We propose Adaptive Noise Control (ANC), a local mechanism that stabilizes WM for deep networks by regulating the output variance of each neuron, preventing variance from compounding across layers. Our experiments show that, applied to an eight-layer neural network, WM with ANC reaches 100.8% of backpropagation's return on MinAtar and 97.4% across five raw-pixel Atari games, significantly improving upon vanilla WM. We further evaluate WM with ANC on three supervised learning tasks, showing that it reaches 99.4% of the performance of backpropagation in deep networks. These results suggest that the general idea of neuron-as-agent can scale to train deep neural networks with proper local rewards and stabilizing mechanisms while remaining free of a backward phase. 

---
# Say More (or Less): Balancing Utility and Security in Dual LLM Prompt Injection Defenses 

**Authors**: Noah Pursell, Anindya Maiti  

**Link**: [PDF](https://arxiv.org/pdf/2612.41462)  

**Abstract**: Indirect prompt injection lets an attacker redirect an LLM agent by planting unauthorized instructions in content the agent reads. Dual LLM designs defend against this attack by preventing untrusted content from reaching the planner LLM. However, these designs can cost utility as the planner is less able to adapt to external information. Prior work suggests letting a limited amount of information through, but has not evaluated this. In this paper, we address this gap by studying how varying the amount of information that can reach the planner impacts utility and security. We do this by studying a Dual LLM variant we call the budgeted helper channel, which lets us limit information flow with a character budget. We find that varying information flow can be a viable way to trade utility for security, and the trade-off depends on the underlying LLM, the user task, and the strength of the attacker. 

---
# Unconditionally Secure Authentication for AI Emergency Shutdown Commands 

**Authors**: Lucas Truax, Laszlo B. Kish  

**Link**: [PDF](https://arxiv.org/pdf/2612.41458)  

**Abstract**: Legislative initiatives have proposed explicit shutdown capabilities for frontier AI models, while the EU AI Act already provides for human interruption of high-risk AI systems through a stop button or similar safe-stop procedure. The command that activates such a switch is a high-value target, and its authentication must remain secure even against an adversary aided by advanced AI. Computationally secure methods, including post-quantum cryptography, depend on unproven hardness assumptions and are therefore insufficient as the sole root of trust. We argue that the shutdown command must be protected by unconditionally (information-theoretically) secure authentication, whose shared secret keys are renewed by an unconditionally secure key exchange. We propose the Kirchhoff-Law-Johnson-Noise (KLJN) scheme as the primary renewal mechanism. Quantum key distribution (QKD) is identified as an alternative key-renewal layer for the same architecture, probably at higher cost and complexity. Because authentication cannot prevent a command from being blocked, the independent controller also requires a periodic authenticated permission to operate, and enters a safe state when that permission lapses. Detection of dangerous AI behavior and the choice of triggering authority are acknowledged but outside the scope of this paper. 

---
# Seeing the Past or Reading the Label? Claim-Level Measurement of Text Reliance and Error Propagation in VLM Descriptions of Historical Photographs 

**Authors**: Lin Du, Haolin Li, Deqian Kong, Zhuangzhuang Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.33987)  

**Abstract**: National libraries and archives hold millions of under-catalogued historical images. Whether a vision-language model (VLM) sees the photograph or just reads its printed caption can determine whether AI cataloguing enriches the historical record or quietly corrupts it. Pixel-grounded faithfulness metrics cannot score knowledge-bound claims ("completed in 1928"), and no historical-image benchmark verifies individual claims with experts. MERLION-Bench measures reliance on captions with three contributions. (1) A factuality corpus of 782 Singapore postcards and photographs (c. 1880-1970), 748 of them decomposed into 59,394 atomic claims in 13 categories. An AI reviewer assigns each claim a verdict with cited evidence. Trained experts read every verdict and correct by exception. Of these claims, 14,228 carry explicit expert rulings and the rest carry expert-endorsed AI verdicts. A three-coder blind audit checks label quality. (2) An ecological perturbation protocol that masks all embedded text or stamps a real but incorrect place name onto the masked image, yielding 95,754 re-verified perturbed claims. Unlike synthetic prompt injection, this misleading signal can originate in the historical artifact itself: some period captions are misprinted. (3) A controlled evaluation of eight VLMs on six automatically scorable derived tasks with pre-specified hypotheses. The models read the image through its caption: masking in-image text drops landmark accuracy by 19-46 points; a planted false name is adopted on 31% (most resistant model) to 84% (most credulous) of images each model identifies correctly without it, while all models transcribe the planted text equally well (99% or more), so the models differ not in what they see but in what they believe; and 14-82% of century-old misprinted captions are endorsed as fact. We release the corpus, perturbation logs, and evaluation suite. 

---
