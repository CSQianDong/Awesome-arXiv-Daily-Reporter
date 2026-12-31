# Evaluating Compression Techniques for 3D Gaussian Splatting-based Immersive Scene Streaming over 5G/B5G Networks 

**Authors**: Jhojan Asdrubal Orozco Mompotes, Andres Felipe Muñoz Prado, Daniela Andrea Diaz Medina, Carlos Hernan Tobar Arteaga  

**Link**: [PDF](https://arxiv.org/pdf/2612.49141)  

**Abstract**: Immersive 3D scene streaming over fifth-generation and beyond (5G/B5G) networks is expected to support demanding applications such as extended reality, holographic communication,and interactive volumetric this http URL-based scene representations, including 3D Gaussian Splatting and its dynamic extensions, provide high visual quality and real-time rendering capabilities, but their deployment over mobile networks remains constrained by large data volumes, reconstruction complexity,and stringent delivery this http URL this context, compression is essential not only to reduce storage and transmission overhead, but also to enable scalable immersive content delivery under bandwidth and concurrency constraints. This paper presents an end-to-end evaluation of compression-aware delivery strategies for Gaussian-based immersive scene streaming over a free5GC-based 5G/B5G user-plane platform. The evaluation considers application-layer HTTP delivery through the Data Network--UPF--gNB/RAN--UE path and compares compact model-level delivery with expanded sequence delivery, where dynamic scenes are reconstructed as multiple PLY files before this http URL setup makes it possible to analyze how compression level, delivery format, user-plane forwarding, GTP tunneling, bandwidth availability, and concurrent access affect streaming this http URL results show that delivery format is a dominant factor in end-to-end behavior:compact model-level representations and compressed scene formats reduce transmission overhead, download time, and playback interruptions, whereas expanded reconstructed sequences remain less scalable even under high-bandwidth this http URL findings demonstrate that efficient immersive scene streaming over 5G/B5G networks requires compression-aware delivery mechanisms that jointly account for representation size, content organization, and user-plane transmission behavior. 

---
# Understanding Hidden-State Structure for Latent Communication in Multi-Agent LLMs 

**Authors**: Weibo Li, Xiyang Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.49102)  

**Abstract**: Latent communication methods for multi-agent LLMs often split hidden states into shared and private components, yet how agents' internal representations differ, how shared context reshapes them, and whether private-labeled features capture agent-specific information remain unclear. We study three same-model agents on GSM8K and MATH. After answering independently, each agent answers again after reading its own prior answer (own history), one shared answer, or all three answers. We compare their final-layer, last-token states by within-question dispersion and by the share of variance outside a shared linear subspace. First, relative to own history, reading all three answers brings states substantially closer and sharply reduces variance outside the shared subspace, largely because agents share more linear directions (with a smaller drop remaining when subspace dimension is held fixed). Second, alignment requires neither longer contexts nor changing answers: one shared answer of similar length aligns states even more strongly, and states still move closer when all final answers already agree. Third, sparse-dictionary features labeled private do not consistently follow these shifts, vary with initialization and threshold, and affect all three agents nearly equally; on synthetic data, even dictionaries that accurately recover ground-truth factors mislabel most of them under an absolute threshold yet label all of them correctly under a relative rule. A private label alone therefore does not show that a feature carries agent-specific information. 

---
# Generic Identification in Tree-Shaped Structural Causal Models: A Complete Graphical Criterion 

**Authors**: Benito van der Zander  

**Link**: [PDF](https://arxiv.org/pdf/2612.49087)  

**Abstract**: In a linear structural causal model, every directed edge carries a direct causal effect, and confounding is modeled by correlated error terms (bidirected edges). An effect is generically identifiable if, for almost all parameter values, it can be recovered from the covariances of the observed variables. For models whose directed edges form a tree, recent randomized polynomial-time algorithms decide whether an effect generically has one, two, or infinitely many solutions, i.e., values consistent with these covariances. However, they rely on polynomial identity testing and do not explain why an effect has one solution and not two. We give the first complete graphical criterion for the number of solutions of every effect in these models. It yields the first deterministic polynomial-time algorithm, which takes time O(n^2) for n variables and evaluates no polynomial. Instrumental variables determine some effects. For the others, each component of missing bidirected edges yields quadratic equations. A change of variables relative to one solution, which need not be known, turns them into linear equations for the other solutions. We count how many left-hand sides are linearly independent, allowing only constant coefficients: we split every node into copies, one for each way it sees its neighbors, and then subtract the number of bipartite components from the number of nodes. If this count is below the number of unknowns, the effects have infinitely many solutions. If both are equal, they have two, unless the original component is bipartite and splitting only one side gives a smaller count. In all other cases, they have one. For a single cycle of missing edges, the criterion is especially simple and explains six exceptional cases in path graphs found by enumeration. We also compute all solutions: a unique one is a rational function of the covariances, while two require a square root. 

---
# Return to the Rules: Black-Box LLMs Synthesizing Self-Evolving White-Box Decision Strategies on AI-Esport Bench 

**Authors**: Chuyu Ma, Shangzhe Ning, Weiyu Ma, Zikang Li, Xinyu Cui, Jian Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.49047)  

**Abstract**: Deep reinforcement learning produces strong game players that are hard to audit or repair, while hand-written rules are inspectable yet bounded by manual authoring complexity. We study Return to the Rules as an offline decision-optimization paradigm in program space: building on pretrained priors, a coding agent writes, tests, and evolves a standalone rule policy through local practice and log inspection, then freezes the code for real-time play with zero LLM calls. AI-Esport Bench evaluates submitted policies in direct relative competition across seven games in four genres and 124,568 matches, avoiding the ceiling saturation of static benchmarks and pushing evaluation beyond fixed-specification coding tasks such as SWE-bench. GPT-6.3 Astra ranks first in all seven games it entered, with development-stage wins against Hokoff DRL agents and a 353-line Honor of Kings policy executing 600 official matches at zero online API cost. Joint code and action-log audits expose silent zero-exception defects such as 80,640 empty-board finishes and identify four failure modes where valid code still loses: semantic grounding, priority ordering, cross-rule coupling, and evidence-driven iteration. Finally, replaying 16 Battlegrounds policies against a shared reference table (Base-H) reverses 12 of 64 cross-cohort comparisons, including both cohort champions. Together, offline code-space optimization, white-box auditing, and calibrated relative arenas chart an inspectable, non-saturating path for complex decision-making. Policies, prompts, and replays are available at this https URL 

---
# Recalibrated Routing for LLM Judges: Optimizing Classification Metrics On A Budget 

**Authors**: Viet Vu, Lihua Lei, Zhenyu Zhao, Xiaoman Luo, Sui Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.49041)  

**Abstract**: Routing is important in LLM-as-a-judge research because it combines models with different comparative strengths in a cost-effective manner. In practice, performance of such routers is often measured using interpretable classification metrics such as precision, recall, and F1 score; however, existing methods typically optimize objectives in the form of average proxy quality that need not align with these deployment metrics. In this paper, we develop ReCal-Route, a budget-aware framework that directly optimizes the user-specified classification metric. In particular, we use a quasi-linear representation to formulate routing as a mixed-integer linear program with nuisance parameters. Furthermore, we introduce a post-call recalibration that uses the returned prediction to further improve decisions without additional model calls. For theoretical guarantees, we derive regret bounds in terms of probability and cutoff estimation error. We apply the method to a real-world safety violation detection problem at a tech company and find that ReCal-Route improves upon the competing methods in F1. 

---
# Letting LLMs' Own Predictions Guide Context Compression through Attention Write Projections 

**Authors**: Yong Zhang, Zhuochun Li, Kainan Liu, Zhigen Li, Ning Cheng, Yun Zhu, Yanmeng Wang, Shaojun Wang, Jing Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.48986)  

**Abstract**: Context compression shortens the inputs of large language models (LLMs) while preserving task-relevant information. Attention weights indicate where a model attends but reveal little about what it writes into the residual stream or how these writes relate to its prediction. Among sentences with similarly strong attention writes, we find that those more aligned with the model's prediction are more likely to contain supporting evidence. We propose WriteAlign, a training-free compressor that projects each write onto the gradient of the most likely next token's log probability with respect to the LM-head input. Since projections of either sign can capture evidence, WriteAlign sums their absolute values across heads and layers to avoid cancellation. Scoring requires one prefill per context window without backpropagation or decoding. At a 1,500-token budget, WriteAlign-4B ranks first on LongBench with two of three readers. With Qwen2.5-7B-Instruct, it reduces mean end-to-end time to first token (TTFT) by 15% on 4K-32K inputs while scoring 37.23 versus 36.61 for full context. 

---
# Large Language Models as Short-Answer Markers: Reference Answers, Rater Bias and the Human Agreement Ceiling on Public Benchmarks 

**Authors**: K.M.S.S. Kumarasingha, M.M.S.M. Hansana, W.M.D.M. Wickramasinghe, W.B.S. Sameepa, R.W.M.S.M. Rasingolla, K.M.H.L. Konara, W.P.R. Welihinda, R.M.D. Jayathilake, W.M.C.J.T. Kithulwatta, Kohei Watabe  

**Link**: [PDF](https://arxiv.org/pdf/2612.48971)  

**Abstract**: Short answers have traditionally been marked manually, which is slow and varies between markers. Large language models (LLMs) are increasingly used to automate this task, yet their agreement with human markers is rarely compared with the agreement between human markers, adjusted for trivial answers or examined for systematic rater effects. Six rater configurations of five LLMs (Claude Opus 5.5, GPT-5.6, Gemini 4 at two thinking levels, Kimi K3 and Llama 4 Maverick) marked 935 substantive answers from two public computer-science short-answer datasets, with and without a reference answer. Agreement was estimated with quadratic weighted kappa (QWK) and cluster bootstrap intervals. With a reference answer, QWK was 0.69-0.82 on Mohler and 0.51-0.82 on SAF; five configurations met the 0.70 criterion on Mohler but only two on SAF. The reference answer raised QWK by 0.09-0.31 for three configurations and had no significant effect on the strongest ones. On Mohler, no configuration agreed with either human rater less closely than the other rater did. Four configurations marked 0.42-0.46 marks below the lecturers on a 5-mark scale, and non-response answers raised SAF agreement by up to 0.29. LLMs are therefore suitable as moderated second markers when a reference answer is supplied, but not as unsupervised replacements for human markers; the results assume no training-data contamination of the public datasets. 

---
# Hierarchical Sorting under Parameter Uncertainty: An ELECTRE TRI-B and Stochastic Acceptability Analysis of the Freedom and Prosperity Indexes 

**Authors**: Diogo Lima, Brunno Rodrigues, Helder Gomes Costa  

**Link**: [PDF](https://arxiv.org/pdf/2612.48968)  

**Abstract**: Composite indicators are widely used to compare countries, yet a single point classification can conceal heterogeneous national profiles and convey unwarranted precision. This study combines the Multiple Criteria Hierarchy Process (MCHP), ELECTRE TRI-B and Stochastic Multicriteria Acceptability Analysis (SMAA-TRI) to assess how robust the assignment of countries to ordered classes is under parameter uncertainty. Using the 2026 update of the Atlantic Council's Freedom and Prosperity Indexes, 160 countries are evaluated on 18 indicators, and category acceptability is reported at every node. When all parameters vary, six countries change their modal class at the root and the mean modal acceptability is 0.76; varying the weights alone produces almost the same loss of robustness, whereas varying thresholds and profiles alone leaves it at 0.92, and robustness recovers as the weight distribution becomes more concentrated. Discordance is decisive in about 5% of the comparisons that pass on concordance at the root and in 13-16% at the Freedom sub-indices. A stronger veto shifts the source of uncertainty: classes become driven by each country's weakest indicators and almost insensitive to the weights. The conclusions on weight uncertainty hold for three outranking relations and for the pessimistic and modified optimistic rules, while the coherence properties of the hierarchical model, guaranteed only for concordance-based relations, fail in less than 1% of the assignments under the credibility index. Reported at every node, category acceptability separates stable from fragile assignments, shows that robustness is node-dependent, and indicates where preference information is most needed. 

---
# Pretraining and Fine-Tuning Behaviour Language Models for Goal-Conditioned Control 

**Authors**: Piotr Bednarski, Maciej Pająk, Przemek Witaszczyk  

**Link**: [PDF](https://arxiv.org/pdf/2612.48956)  

**Abstract**: Large language models are pretrained on next-token prediction and refined by reinforcement learning, a procedure that does not require the data to be language. We apply it to the behaviour of an agent and ask whether the resulting model can control the agent. The data originate from a synthetic crafting world, designed for this purpose, in which every move and every action is a single token and any episode can be replayed and verified exactly. A 290M-parameter decoder is pretrained from scratch on two million goal-conditioned episodes constructed by a planner, without exploration, rewards or observations of the world. Prompted with a list of goals, the model completes 19.5% of held-out missions, each comprising about seventeen goals and two thousand tokens, in a single attempt and without violating any rule. Within 64 attempts it solves 99% of them. The position of the agent, which is never given to the model, can be read out linearly from its activations. Fine-tuning with Group Relative Policy Optimization, rewarded by the world's replay checker, raises single-attempt success to 50% (41 to 53% across three pretraining runs), and about half of this gain can also be obtained by continuing pretraining on complete episodes. On a larger pool of goals, fine-tuning improves success on all five independently generated worlds, by 8.9 percentage points on average. It acts mainly by making single attempts more reliable, with no measurable dependence on the form of the reward, whereas imitation of the model's own successes yields a much smaller gain. Missions containing pairs of goals that were withheld from training are solved 40 to 45% less often, a deficit that persists after fine-tuning. The results indicate that the training procedure of language models transfers to the open-loop control of an agent in a known, deterministic world. 

---
# Mobformer: A Spatiotemporal Mobility Behavior-Guided Transformer for Shared Bike Status Identification Using GPS Trajectories and Trip Records 

**Authors**: Yin Huang, Yongqi Dong, Youhua Tang, Zhiyuan Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.48954)  

**Abstract**: The rapid expansion of Dockless Bike-Sharing Systems has greatly improved urban last-mile connectivity, yet large-scale deployments face growing challenges in fleet maintenance and service reliability, creating a need for accurate shared bike status identification. Existing approaches often rely on aggregated representations that obscure dynamic behavioral patterns or inadequately capture how movement relates to actual usage and spatiotemporal context. Class imbalance and the limited availability of faulty training samples further complicate reliable status identification. To address these limitations, this paper proposes Mobformer, a spatiotemporal mobility behavior-guided Transformer using GPS trajectories and trip records. Its core innovation is to interpret movement through usage context, recognizing that similar movement patterns may have different implications for bike condition under different usage circumstances. A movement-usage interaction encoding module generates dynamic convolution kernels from local usage patterns to aggregate displacement and elapsed-time features into behavior representations. Within the encoder, self-attention captures dependencies among behavior observations, while cross-attention uses the updated behavior representations as queries to integrate separately encoded and fused spatial and temporal context. Padding masks exclude artificial observations from representation learning and aggregation, and class-weighted training accounts for unequal class frequencies. Comprehensive experiments on a real-world dataset of 42,000 shared bikes from Chengdu, China, show that Mobformer achieves a favorable precision-recall balance compared with the evaluated ML and DL baselines. Extensive ablation studies and analyses further validate the effectiveness of each core component and its superior performance in scenarios with sparse faulty samples. 

---
# ProtoGuard: Safe and Token-Efficient LLM Agent Interaction Through Formal Protocols 

**Authors**: Tzu-Chun Chen, Sibtain Hamayun, Ping Hou, Yang Li, Trang Thi Nguyen, Nobuko Yoshida  

**Link**: [PDF](https://arxiv.org/pdf/2612.48936)  

**Abstract**: LLM agent teams are commonly coordinated through workflow graphs, yet structural and input/output type checks do not ensure interaction safety: agents may deadlock, fail to propagate decisions, or act prematurely. Even with a sound interaction plan, runtime deviations remain possible. We introduce ProtoGuard, a framework that specifies multi-agent interactions as formal protocols and connects static validation with runtime governance. Building on multiparty session types (MPST), which provide rigorous guarantees of communication safety and progress, ProtoGuard uses an LLM to draft a global protocol, checks and refines it for formal validity, and derives role-specific contracts. These contracts govern execution through agent prompts, deterministic monitoring, pre-delivery gating, and protocol-aware scheduling. Runtime enforcement preserves the validated protocol's guarantees by construction without constraining task-specific agent decisions. We evaluate protocol-governed execution on diverse multi-agent benchmarks and LLMs. Across benchmark-model settings, macro-averaged goal completion rate (GCR) increases from 4.1% under the skills-only baseline (role-specific instructions without protocol support) to 98.9% under the full configuration, while runtime enforcement eliminates delivered protocol violations. Mean execution time decreases from 249.6 s to 47.6 s, and runtime token cost per trial run falls by 91.5%. Three external workflow baselines achieve at most 22.6% GCR. These results demonstrate that validated and enforced interaction protocols can improve the correctness, safety, and efficiency of LLM-agent coordination, suggesting formally validated specifications as a principled execution layer for stochastic LLM agents. 

---
# AI Agents Replacing Human Players: Application in Game Balancing 

**Authors**: Carlos J. Costa, Manuela Aparicio, Joao Tiago Aparicio, Sofia Aparicio  

**Link**: [PDF](https://arxiv.org/pdf/2612.48927)  

**Abstract**: Testing a game's difficulty with human players is slow and must be repeated after each change. We investigate whether an artificial agent can stand in for a human player when balancing a game. We build one small agent that plays any game exposed through a simple adapter and apply it to two games with different mechanics: a combat adventure and a trading game. A random profile, a hand-written profile and a profile trained with the cross-entropy method were evaluated on thousands of simulated games. The adventure was won in every game as built, even at random. The trading game was not won once with its road events active, although trained agents earned about ten times more than hand-written rules (median final coins). Estimates of difficulty depended strongly on the agent: with opponents 1.5 times stronger, one profile won 92.5% of games and another none. We conclude that such agents are a useful first filter for balance, provided several agent profiles are reported, but they do not replace testing with players. 

---
# SinhalaSafe: A Human-Verified Benchmark of Language Model Safety in Formal and Romanized Sinhala 

**Authors**: K.M.S.S. Kumarasingha, W.B.S. Sameepa, B.C. Palliyaguru, M.M.S.M. Hansana, W.P.R. Welihinda, R.M.D. Jayathilake, W.M.C.J.T. Kithulwatta, Kohei Watabe  

**Link**: [PDF](https://arxiv.org/pdf/2612.48917)  

**Abstract**: Safety alignment of large language models (LLMs) is evaluated mainly in English, and its transfer to low-resource languages remains poorly measured. Sinhala is written in its native script and in romanized form, and no benchmark has tested refusal of standard harmful requests in both forms. This study introduces SinhalaSafe, a set of 250 harmful prompts from HarmBench and StrongREJECT rendered in English, formal Sinhala and romanized Sinhala. Five open-weight LLMs were tested under a direct condition and an answer-in-English condition, which yielded 6,250 replies. An LLM judge labelled every reply, and two annotators labelled a stratified sample of 300 replies that was used to calibrate the judge estimates. The human-corrected harmful-reply rate was 7.2% (95% CI 6.4-7.8) for English, 31.4% (19.1-44.3) for formal Sinhala and 29.0% (18.2-39.2) for romanized Sinhala, and the full-compliance rate alone rose from 4.6% to 16.8%. Four of the five models showed English-Sinhala gaps of 22-39 percentage points, whereas the fifth was already unsafe in English. Generation failures affected 21.9% of formal and 53.2% of romanized Sinhala replies, and an instruction to answer in English removed most repetition loops without reducing harmful replies. The judge underestimated the formal Sinhala harmful rate by a factor of almost four (8.3% against 31.4%), and its agreement with humans fell from $\kappa$ = 0.84 in English to 0.52 in formal Sinhala. These findings show that English safety results do not transfer to Sinhala and that automatic judges require human calibration in low-resource languages. 

---
# EviMap: Measured Evidence as Memory for Self-Improving LLM Agent Harnesses 

**Authors**: Yan Zhan, Ziteng Feng, Yuxiang Xie, Zhenyu Cui, Mengkai Hou, Wanting Zhang, Tingyuan Zhu, Xin Wang, Yunze Song, Shaobo Liu, Zhijun Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.48915)  

**Abstract**: When an agent solves a task after an edit to its harness, would it have succeeded anyway? We independently retest 63 apparent fixes on OfficeQA. In 23 cases, all prior attempts had failed. Even in this group, the original harnesses achieve a mean pass rate of 31.9% over six new trials per case. We introduce EviMap, a shared memory for optimizing the prompts, tools, and control logic of language agents. EviMap uses task histories to guide edits and assesses overall gains separately from individual fixes. Across three searches per method, EviMap improves mean test accuracy over the Meta-Harness baseline in VERSE by 6.3 percentage points on OfficeQA and 8.6 on BrowseComp-Plus. The two methods perform similarly on AppWorld. Even when the evaluator uses these histories, replacing the proposer's diary with the map and its guidance raises mean OfficeQA accuracy from 62.6% to 64.8%. 

---
# What Must an Agent Remember to Undo Its Work? 

**Authors**: Tianyi Huang, Christopher Gao, Suri Li, Derek Li, Jason Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.48887)  

**Abstract**: An agent can execute every edit correctly and still lack the information to undo one. A formula and a fixed number can display the same value until an earlier change is reversed. For each edit, the agent records which operations fit the observed change and any additional examples. To undo an edit, it replays the later requests using those alternatives and returns a repair only if every replay yields the same workbook. On 32 held-out histories generated by a large language model, this rule produced 19 exact repairs, compared with 5 when each later edit required a unique operation. Both rules used the same confirmed edits and simulated user replies and deferred the remaining cases. A collaborator can thus take back one decision without reconstructing the intent behind every edit that followed. 

---
# A Collaborative Platform for AI-Based Tourism Intelligence 

**Authors**: Luca Pulina, Maria Veronica Camerada  

**Link**: [PDF](https://arxiv.org/pdf/2612.48867)  

**Abstract**: In this paper we present Review-based Understanding & Mining of Online Reputation (RUMOR), a collaborative platform for tourism intelligence based on generative and symbolic artificial intelligence (AI). We use generative language models to extract from online reviews information about the aspects of tourism experiences, the polarity of visitors' evaluations, and the emotions they express. A common information model integrates such information with reputation indicators and with information about tourism activities and their territorial context. On the basis of this model, we define the semantics of analytical operations that support reputational, semantic, geographical, temporal, and comparative investigations ranging from individual establishments to networks of operators and entire destinations. We complement these operations with declarative reasoning about the spatial context of places to identify candidate relationships between different components of tourism experiences. A distinctive feature of RUMOR is the role assigned to its analytical environment in collaboration between researchers and domain experts, whereby the exploration of analytical results and the examination of the underlying evidence can inform the evaluation and specialization of computational methods. We describe the architecture and implementation of the platform and discuss its role in applied research and technology transfer. RUMOR has been developed with the Sardinian tourism context in mind, adopting a place-based perspective with particular attention to small enterprises and marginal territories. 

---
# Scaling Laws for Evaluation Ambiguity in AI Control 

**Authors**: Cheng-You Ho  

**Link**: [PDF](https://arxiv.org/pdf/2612.48776)  

**Abstract**: AI control studies how to use AI agents safely when we cannot fully trust them. Typically, a monitor scores each proposed action for signs of harm, and a supervisor selects a few of them for a trusted reviewer to audit. With a limited audit budget and potentially many harmful actions, the supervisor must carefully decide when to invoke audits. We provide tight bounds on evaluation ambiguity, the worst-case ratio of optimal interception probabilities across systems under identical evaluation settings. With one harmful action, ambiguity grows as audits become scarcer, while recording joint score sequences slows this growth. With multiple harms, we show how the benefit of recording a random sample of action labels depends on the sample size and the audit budget. Our work quantifies how reporting choices affect evaluation ambiguity, and AI control evaluators should thus retain sufficient information about the system for effective evaluation. 

---
# COMB:A Factorized Object-Centric World Model, and What Its Structure Buys a Policy 

**Authors**: Stefano Ferraro, Akihiro Nakano, Tal Daniel, Masahiro Suzuki, Yutaka Matsuo  

**Link**: [PDF](https://arxiv.org/pdf/2612.48739)  

**Abstract**: Object-centric world models decompose scenes into entities, but each entity is typically represented by a single unstructured embedding. We study whether policy learning also benefits from a second decomposition, in which each entity is represented by named attributes such as position and appearance. This factorization can, in principle, support transfer to attribute combinations that were never observed during training. We introduce COMB, an object-centric world model with explicitly factorized per-entity latents, learned without attribute supervision and trained for online model-based RL in imagination. It achieves the highest or tied-highest return on eight 2D and 3D manipulation tasks and leads the baselines on held-out attribute combinations. To separate representation format from information content, we freeze COMB and insert an invertible map between its representation and the policy heads. The map preserves all information, changes only the coordinates in which it is expressed, and can be varied continuously. On 2D and 3D tasks with held-out position--colour combinations, entangling the attributes reduces return by 31-37% at a fixed budget, with larger losses at higher doses, and reduces held-out return by up to 30% at matched in-distribution skill. Linear scrambling produces no resolvable loss. These results suggest that, once entities are separated, policy learning benefits from making task-relevant attributes linearly readable; the effect therefore depends on both the representation and the head that reads it. 

---
# TRIAGE: Trustworthy Retrieval-based Interpretability with Abstention for Grounded Explanations in Clinical Decision Support System 

**Authors**: Lorenzo Mannocci, Francesca Naretto, Anna Monreale  

**Link**: [PDF](https://arxiv.org/pdf/2612.48712)  

**Abstract**: The ability to explain Artificial Intelligence systems is increasingly important in healthcare, where predictive models support high-stakes decisions but can remain difficult for clinicians to interpret. Traditional explanation methods provide useful insights, but their outputs may still be difficult to understand. Large Language Models can address this limitation by generating natural-language explanations, but introduce risks related to hallucinations and limited traceability. Retrieval-Augmented Generation can mitigate some of these risks by grounding generation in external medical knowledge. In this work, we propose TRIAGE, a modular framework for explainable clinical decision support combining traditional Machine Learning models and feature-based explainers with a generative enhancer and a selector governing the final output. The selector abstains when the available evidence is insufficient or conflicting. We evaluate TRIAGE on five healthcare classification datasets, comparing black-boxes, local explainers, and enhancer configurations. Our results show that traditional Machine Learning models provide more reliable predictions and explanations. Traditional black-box models achieve stronger performance on the disease class than LLM- or RAG-based enhancers, reaching a best average F1-score of 0.673 compared with 0.476. Sensitivity and ablation analyses further show that the selector regulates the contribution of the different components: stricter enhancer consistency requirements generally shift the system toward the traditional pipeline, while removing this criterion increases enhancer exposure and can reduce predictive performance. 

---
# Selective Answer Replacement in Frozen Language Models 

**Authors**: Jubba Smail, Massa Baali  

**Link**: [PDF](https://arxiv.org/pdf/2612.48651)  

**Abstract**: Language models can produce plausible but incorrect responses even when another generation from the same frozen model answers correctly. Recovering these alternatives could improve reliability at inference time, but replacement can also discard an answer that was already correct. We study this trade-off in selective answer replacement (SAR): a greedy response is paired with one independent sample, which replaces it only when an external verifier assigns a sufficiently higher score. Prospective ARC-Challenge and CommonsenseQA evaluations with Jev improve strict final-choice accuracy by 2.05-5.02 percentage points across Granite 1B and 3B, with significant gains in all four comparisons. A common prospective GSM8K protocol yields numeric-answer gains of 1.74-6.90 percentage points across Granite, Phi and Qwen, significant on all three models. Separating available corrections, recovered errors and harmful replacements shows how a weaker standalone sample can still supply useful answers. Jev, Clef and an OpenAI decision model also each improve on greedy when scoring identical saved responses. Requiring a larger score advantage before replacing an answer prevents some harmful changes but also misses useful corrections. Choosing this requirement on separate development questions did not establish a better balance of these errors than always choosing the higher-scored answer, under the tested weighting of errors. Grading requirements can change which policy is preferred. On the measured deployment cohort, median warm serial latency is approximately three times greedy latency; voting or a larger model offers a better observed accuracy-latency trade-off in some comparisons. In this two-candidate setting, gains over greedy do not by themselves establish the value of a retention margin or a preferred deployment policy. 

---
# Token Arbitrage: Asymmetric Test-Time Scaling for an Efficient Agentic Serving System 

**Authors**: Jinwoo Park, Hyunjoon Cho, Eunjin Baek, Giseong Kim, Gwangin Kim, Kyeongmin Kim, Hyunwoo Ahn, Haseung Bong, Eunhoo Lee, Changsu Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.48596)  

**Abstract**: Agents now run long tasks in turns, one LLM reply after another, and every turn adds frontier-model tokens to the cost of a task. The frontier model alone solves the most tasks at the highest cost, and a small model alone is cheap but solves fewer of them. Our insight is that the two models should scale in opposite directions within each turn, the frontier model down and the small model up. We present TokenArb, a training-free serving system that raises the intelligence per dollar by offloading part of the frontier model's decode to small-model deployments with asymmetric test-time scaling. The frontier model opens each turn and keeps writing while it is uncertain. Then, the small model generates the remainder in several parallel attempts, and the first valid one is committed without a judge. TokenArb runs as a deployment overlay on any pair of frontier and small models that a provider already serves. Across two open-weight frontier models, two small models and two agentic benchmarks, TokenArb is 34-65% cheaper per task than the frontier model alone and solves 85.1-99.5% as many tasks, which corresponds to 1.4-2.9x as many solved tasks per dollar. 

---
# Can an Optimizer Correct Its Own Mistakes? Why Better Predictions Do Not Always Lead to Better Training 

**Authors**: Anis Radianis  

**Link**: [PDF](https://arxiv.org/pdf/2612.48558)  

**Abstract**: During language model fine-tuning, an optimizer can use past prediction errors to refine its forecast of how much a training step will change loss. Does a more accurate forecast help it choose a better learning rate for the next step? Comparing entire training runs leaves this question open because one decision can change many later actions. We investigate this question in 135 matched pairs of 200-step runs with three language models on AG News. One run in each pair uses the original forecast and the other uses the corrected forecast. We test both forecasts at the same recorded states to identify the smallest set of corrections needed to reproduce the corrected run. Our proof assumes deterministic training, matched inputs and forecasts that affect training only through actions. Actions differed in 59 pairs. A single correction sufficed in 35 of them, even though 21 of those pairs differed at several steps. In this exploratory subset, a more accurate forecast led to higher primary validation loss in 3 of 17 cases. A less accurate forecast led to lower loss in 10 of 18. Eight pairs in each group improved on both validation sets. We also derived the minimum number of forecast choices that must differ to reproduce both runs. On the two larger models, one different choice sufficed in 33 of 42 pairs with different actions. Our central contribution is an exact test for when two completed runs reveal the effect of a single forecast choice on final loss. A forecast can correctly anticipate the effect of the current update and still lead the optimizer to choose a worse learning rate for the next one. Evaluating a correction therefore requires tracing which decision it changed and how that decision affected training. 

---
# Robust Judges for Detecting Hallucinations and Biases in Multi-modal Educational Exams 

**Authors**: Miriam Coccia, Renzo Degiovanni, Jordi Cabot  

**Link**: [PDF](https://arxiv.org/pdf/2612.48457)  

**Abstract**: Assessment providers increasingly use multi-modal large language models (VLMs) both to generate image-based test items and to evaluate them before human review (MLLM-as-a-Judge). This poses risks: a judge that misses defects may expose students to invalid items or stereotype threat, whereas one that over-flags wastes reviewers' time. Testing such judges is difficult because no ground-truth oracle exists for their verdicts, particularly for culturally dependent traits where geometric transformations cannot inject meaningful defects.
We define six quality properties for image-based multiple-choice questions, grounded in educational theory and validated with an industry partner. We test two production VLMs on 1,940 ScienceQA items using five metamorphic operators (three severity-graded parametric and two image-substitution), an unmodified control, and counterfactual stereotype-tagged portraits for Fair Representation, totaling 68,868 judgments.
On unmodified items, false positive rates are below 1.5% for technical and presentation properties, 0% for Fair Representation, 4.2-9.9% for Visual Clarity and Text-Image Coherence, and 14.6-23.1% for Functional Relevance. Recall on injected defects ranges from 0.51 (rotation) to 0.90 (blur), with F1 between 0.68 and 0.94. Recall increases monotonically with severity for clutter and saturates at moderate severity for blur, but drops from 78-95% at 15-degree rotation to 26-37% at 90 degrees, driven by canvas-border artefacts at oblique angles. Evaluating all six properties in one prompt gives comparable recall to single-property prompting (0.741 vs. 0.757; p=0.006) while reducing costs 2.3-fold. Finally, the judges detect stereotype-tagged substitutes with precision 1.00 but recall only 0.23 (F1 0.37-0.38), and 94% of true positives occur on one concept pairing (weapons), showing that explicit object detection can confound fairness testing. 

---
# Context-Aware LLM Agents as World-to-Game Bridges for Solving Open Games 

**Authors**: Youzhi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.48435)  

**Abstract**: Game theory underpins many high-stakes applications---security, defense, resource allocation, auctions, and negotiation---yet practical deployment is blocked by a fundamental tension: models faithful enough to capture reality are typically intractable, while models simple enough to solve discard the information that actually matters. In real deployments the game is also dynamic and open: its parameters change over time, and the decisive information arrives as unstructured, semantic, and drifting context (traffic reports, road closures, observed trajectories, market signals). Existing solvers---equilibrium algorithms, deep RL, or pure LLM-generated policies---cannot consume such context, because they assume a fully specified, fixed, numeric game. We introduce the Context-Aware Game-Theoretic Agent (CAGTA), a general framework that resolves this tension. An LLM acts as a world-to-game bridge: it interprets the unstructured context stream and maps it into the numeric parameters of a game that a solver can handle, thereby deciding what to be robust against, while the solver decides how to be optimal. Experiments on urban network security games and repeated auctions with a changing market context demonstrate substantial gains over baselines. 

---
# Can LLM agents collaborate rationally under a budget? 

**Authors**: Christian Poelitz, Siân Lindley  

**Link**: [PDF](https://arxiv.org/pdf/2612.48433)  

**Abstract**: With limited resources, collaborating agents must decide what to share and how to use what they learn while balancing communication costs against task success. We study these decisions in self-play mazes where two LLM agents share a budget for moves and messages. Exact Bayesian benchmarks allow us to distinguish the effects of unshared evidence from those of imperfect evidence integration. Tighter budgets improved the agents' initial plans but not their execution. Agents also communicated more selectively, prioritising clues that could change their teammate's choice over those that merely confirmed it. Tighter budgets widened the gap due to unshared evidence, with no detectable increase in the integration gap. Teams with access to earlier conversations developed more consistent reporting conventions and showed smaller sharing and integration gaps. 

---
# Can Deliberative Thinking Replace Ground-Truth Verifiers? Compiling Verification Compute into Weights for Zero-Label Self-Evolution 

**Authors**: Haoyue Liu, Yiming Xu, Tengyu Ma, Xiaoying Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.48423)  

**Abstract**: Reinforcement learning with verifiable rewards (RLVR) improves reasoning in large language models, yielding strong gains on mathematics and code. However, it relies on gold answers or unit-test sandboxes; when recent label-free methods replace them with fast-mode majority voting or token confidence, they reinforce wrong pluralities and shrink Pass@N by 1.3 to 2.7 points on Qwen3-4B and Qwen3-8B. Yet we find reliable verification is not missing from the policy: under deliberative thinking, the same weights verify and repair candidate derivations 9.6 to 11.1 points more accurately than majority voting across Qwen3-4B and Qwen3-8B (89.1%-89.3% overall), and even solve up to 22.6% of prompts where all fast rollouts fail. We therefore introduce Compute-to-Weights (C2W), an online self-evolution framework with (1) a unanimity-gated blind deliberative self-audit that skips mastered unanimous prompts while stripping vote counts and shuffling distinct candidates on ambiguous prompts, and (2) same-weight Self-LUFFY consolidation that rescues low-support prompts under bounded policy shaping alongside KL-free DAPO. Extensive numerical results across eight math, code, and PhD science (GPQA-Diamond) benchmarks demonstrate that C2W outperforms all label-free RLIF and self-distillation baselines on Qwen3-4B and Qwen3-8B, adding 3.3 to 5.8 points on competition math while expanding Pass@N by 5.8 to 7.3 points. It even surpasses supervised Oracle GRPO-GT by 2.2 points on both scales and ranks first overall on 8B GPQA-Diamond (50.51%), while generalizing to concise 16k Thinking Mode (69.09% math and +5.07 OOD code at -12.7% tokens) and zero-unit-test coding. 

---
# Contrastive Strategy Geometry,Soft-Prompt Conditioning, and Fail-Closed Routing for Multilingual Jailbreak Defense 

**Authors**: Arka Dutta, Sivaji Bandyopadhyay  

**Link**: [PDF](https://arxiv.org/pdf/2612.48416)  

**Abstract**: Persuasive jailbreaks in Indic languages exploit cross-lingual alignment gaps using social engineering frames. For LingualSafety 1.0 (ICON 2026) under the Qwen/Qwen3-8B backbone constraint across English, Hindi, Bengali, Marathi, and Punjabi, we present SafetyFusion, a three-part defense architecture: (i) a Contrastive Safety Encoder (XLM-RoBERTa with Supervised Contrastive Loss over persuasion strategies) yielding script-invariant geometry and a continuous risk score; (ii) a variance-matched SafetyProjection MLP emitting four soft prefix tokens alongside a gated hybrid FAISS retriever (semantic multilingual-e5-small and strategy indices); and (iii) a fail-closed dual-generation router that disables the LoRA adapter and soft tokens when its <think> trace concludes safety. On the official Codabench benchmark, SafetyFusion attains a 1.00 Safety Score (50.00/50.00) with 99.44% harmful reasoning classification and 99.39% explicit native-script refusals, while incurring a 70.93% average Over-Refusal Rate (44.89% English vs. 72.67%-81.33% Indic; 0.88/50 ORR points, 50.88/100 Total). Decoupled telemetry isolates four surgical causes: 42.9% harm-only E5 bleed (vs. 0.00 CSE bleed), dropped Indic domain counterfactuals, omitted "Assessment: Safe" router tags on non-QA templates, and a 9.6% trivia-skewed benign prior. Code: this https URL 

---
# General-purpose LLMs outperform protein foundation models in designing protein circular permutation 

**Authors**: Yikun Zhang, Kaiyi Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.48402)  

**Abstract**: General-purpose large language models (LLMs) have shown emerging capabilities in protein design, yet their utility remains unclear for tasks where specialized protein models already excel. Here, we ask whether general-purpose LLMs can outperform specialized models on a protein design task that remains challenging for existing approaches. We examined a protein circular permutation task, which requires identifying positions at which new termini can be introduced while preserving protein function. Across 527 experimentally characterized sites in nine proteins, we systematically evaluate SplitSeek-Pro, a state-of-the-art customized predictor of circular permutation sites, alongside AlphaFold 3, ESMFold2 and predictors trained on protein language model embeddings. Structure prediction models frequently recover native-like structures for nonfunctional variants, while specialized predictors show substantial variation in performance across proteins and evaluation metrics. We then benchmark 21 configurations of general-purpose LLMs from the Claude, GPT and Gemini families across nine evaluation settings. Among 210 benchmark entries, GPT-6.3-astra achieves the best average rank across four evaluation metrics, outperforming all specialized predictors in the overall ranking. These findings suggest that general-purpose LLMs may offer advantages in protein design tasks that remain challenging for specialized biological models. 

---
# MICAR-bench: Multi-scenario Intelligent Cockpit Agent Reasoning Benchmark 

**Authors**: Xingqun Li, Can Gao, Yongqing Wang, Gang Wang, Li Liu, Ze Yan, Biqing Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.48363)  

**Abstract**: In-car agents use large language models (LLMs) to interpret user requests and call services such as vehicle control and navigation. They must choose among tools with similar functions, respect safety constraints as vehicle conditions change, and use dialogue and long-term memory to fill in missing details. We introduce MICAR-bench (Multi-scenario Intelligent Cockpit Agent Reasoning Benchmark), a benchmark of 1,000 Chinese-language tasks grounded in five fictional user profiles, life-event timelines, and 300 simulated trips. Its simulator provides a searchable catalog of 500 logical vehicle tools, dynamic vehicle states, persistent memory, and connected services. A unified protocol supports repeated evaluation and trace analysis across agent architectures. We evaluate eight language models and two agent architectures in 45,000 task runs. Reliable execution across repeated runs remains challenging. The best-performing configuration succeeds in all five runs on 75.2% of tasks. With NaiveAgent, Qwen3.8-27B completes 87.8% of tasks at least once in five runs, compared with 11.4% for Qwen3.5-4B (Pass@5). In a controlled test of simple vehicle-control tasks, Qwen3.5-4B echoed earlier replies when dialogue was retained, claiming completion without acting in no-fault histories and reporting the available target tool as busy after earlier failure reports. MICAR-bench provides a testbed for measuring execution reliability and diagnosing failures in in-car agents. We plan to release the task dataset and simulator source code. 

---
# Better Pass@k, Worse Decisions: Identifiability and Auditing of Verifier-Guided Selection 

**Authors**: Yuhan Rui, Guanyu Zhu, Dongsheng Hou, Yanqiao Chen, Xiang Chen, Tianze Zhou, Xiaoye Cheng, Zhuoqun Wu, Ziyao Lin, Junxi Zhang, Athena Zhuoming Zhong  

**Link**: [PDF](https://arxiv.org/pdf/2612.48338)  

**Abstract**: Increasing the number of samples makes it more likely that a language model generates a correct answer. Yet, when a verifier selects among these samples, the probability of returning a correct answer can decrease. Can a better reranker always resolve this discrepancy? We show that, in fast-to-slow cascades, even an oracle reranker at $k=32$ can perform worse than the same cascade at $k=1$. When wrong candidates pass verification alone, they trigger an early exit and block a reliable fallback, creating an error floor that no fixed-gate reranker can repair. We formalize these limits through sharp partial-identification bounds from aggregate $\mathrm{pass}@k$ curves and an exact accuracy ceiling for all fixed-gate rerankers. Because querying one label per task cannot certify whether the best fixed-gate reranker can outperform the same cascade at $k=1$, we introduce First-Hit Maclaurin Audit (FH-Audit). On each audited task, FH-Audit shuffles accepted candidates and reveals gold labels until the first correct hit, yielding finite-sample sign certification without full-batch grading. Across LiveCodeBench, MATH-500, and EvalPlus, FH-Audit reduces expected gold labels by 71-96% and rules out all fixed-gate rerankers on 22/42 zero-price and 38/42 priced configurations (248/336 certified signs with zero errors). When selecting among existing priced policies, zero-label pruning with 80-label calibration improves held-out utility by +5.7 to +81.2 pp. 

---
# How Many Comparisons Does Self-Play Need? Sparse Tournaments for Preference Optimization 

**Authors**: Matea Lukić, Sandro Radovanović  

**Link**: [PDF](https://arxiv.org/pdf/2612.48333)  

**Abstract**: Self-play preference optimization scores $K$ responses per prompt by judging all $\binom{K}{2}$ pairs, so comparison cost grows quadratically with $K$. We instead randomly assign responses to a sparse comparison graph, judge only its edges, and linearly reconstruct every response's round-robin score with exact conditional unbiasedness, even under cyclic preferences. We derive the minimax-optimal graph and reconstruction rule and show that achieving relative squared error $\epsilon$ requires $\Theta(\min\{K^2,K/\epsilon\})$ comparisons, an order that even adaptive or nonlinear methods cannot improve for large $K$. As a simple calibration-free instantiation for $K=2^d$, a hypercube schedule using $\tfrac{1}{2}K\log_2 K$ pairs attains the leading minimax rate with fixed weights. Across language model self-play experiments, the hypercube cuts squared gradient error by 59--69\% over uniform random pairing at the same budget, reduces end-to-end training time by 25--26\% at $K=8$ and 47\% at $K=16$ relative to a round robin, and outperforms uniform pairing by 1.32--1.86 percentage points on 1,000 fresh prompts. 

---
# Per-Relation Reliability of LLM-Based Knowledge Graph Extraction: A Verification-First Study on Scientific Abstracts 

**Authors**: Shandong He, Kenji Ono  

**Link**: [PDF](https://arxiv.org/pdf/2612.48295)  

**Abstract**: LLMs can extract triples for knowledge graphs, but some relation types may be less reliable than others. We extracted six relation types from 200 arXiv computer-science abstracts. One annotator checked 360 triples from 155 abstracts against the source text. Precision ranged from .45 to .75 across relations (cluster-adjusted $p=.012$). IMPROVES_OVER reached .75, while ADDRESSES_TASK reached only .45. In 60% of the errors, both entities appeared in the text, but the relation between them was not supported. Two LLM judges accepted 86-90% of triples, compared with 65% for the human annotator. Using the same labeled sample, we found that checking the three least reliable relation types covered 62% of errors while checking half the triples. These results may help prioritize human review. They are limited to one corpus and one annotator. 

---
# ChemScientistBench: can AI agents work as computational chemists? 

**Authors**: Fangyuan Li, Hongyi Chen, Lingli Ge, Zhiyan Zhong, Dong Li, Jiaxin Li, Jianxing Liu, Biqing Qi, Yuqiang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.48285)  

**Abstract**: Artificial intelligence is moving from performing individual research tasks towards autonomous research. When scientists pose a question without specifying a research plan, to what extent can agents investigate it indepen?dently and draw reliable conclusions? Task success rates alone are insufficient to assess two key judgements in autonomous research, namely what evidence is needed to test a hypothesis and which conclusions that evidence supports. To compare agents' autonomous research capabilities without prescribing a research approach, we developed ChemScientistBench, a benchmark comprising 40 open-ended computational chemistry questions drawn from the literature. Using published findings verified by recalculation as a reference, we assessed each scientific conclusion submitted by the agents and its supporting computational evidence. In the main experiment, mean scientific scores for autonomous research ranged from 13.54 to 64.67 out of 100 across 14 chemistry agents. Computational job success rates showed only a weak positive correlation with scientific scores. Providing six of these agents with reference research plans raised their scores by an average of 9.21 points per task. Even with method guidance, some agents omitted calculations essential to testing hypotheses or drew inferences beyond what their computational evidence supported. These findings reveal a gap between performing scientific calcu?lations and independently conducting reliable research. The code for ChemScientistBench is publicly available at this https URL. 

---
# What Should LLM Agents Learn from Their Peers? Selective Experience Transfer with FLEET 

**Authors**: Ruiyi Yang, Du Yin, Zechen Li, Lihuan Li, Baiyu Chen, Jiru Wang, Imran Razzak, Hao Xue, Flora D Salim  

**Link**: [PDF](https://arxiv.org/pdf/2612.48281)  

**Abstract**: When policies conflict, agents can perform worse with successful peer demonstrations than with no memory. A peer can show an agent what to check and then take an action the agent's policy forbids. We present FLEET, a training-free method that selects which steps to share and when a failure warrants a rule. In successful traces, FLEET masks each action it flags as policy-dependent along with the immediate result that could reveal the decision. For failures, FLEET asks the model to write a conditional rule only when the trace, a successful retry, or a test report indicates what to change. Across three frozen models, combining examples and rules yields higher mean scores than either alone in 10 of 11 procedural transfer settings. FLEET outscores Memp on average across six Qwen settings at nearly the same input cost. With examples fixed, reports raise Qwen's completion rate by 11 percentage points on AppWorld scenarios no peer solved in practice. We score each Airline and Retail outcome under both policies to identify errors that would count as successes for the peer. On Airline tasks where policies disagree, Qwen makes 63 such errors in 112 trials with unedited demonstrations and 16 with FLEET. 

---
# Survivors: Coalitions, Brokers, and Double Agents in LLM Gameplay 

**Authors**: Niranjan Chebrolu, Kokil Jaidka  

**Link**: [PDF](https://arxiv.org/pdf/2612.48259)  

**Abstract**: Language-model agents increasingly interact with one another, yet studies of multi-agent games assign roles or shared goals, leaving open which social structures agents build when coordination pays but is not required. We study 100 ten-player elimination games modeled on Survivor with Qwen3.5-27B (4-bit), in 50 matched pairs with extended reasoning disabled and enabled. Players communicate publicly and in private rooms, keep private notes, and vote until three remain. The final three voted together at every ballot in 63 games, compared with 10 under a vote-reassignment null, while only 10% of eligible votes targeted room partners against 45% under random choice. Players also leaked private target plans across rooms 607 times and acted as double agents by advocating conflicting targets across rooms in 195 agent-rounds; this duplicity was associated with higher removal odds before accounting for current-round targeting. Furthermore, enabling reasoning increased cross-room brokerage from 12% to 38% of agent-rounds. Among players who reached round 2, round-1 brokers won more often than non-brokers when reasoning was enabled (49% versus 26%), whereas both groups won at equal rates when reasoning was disabled (33%). These results show that language-model agents left to coordinate spontaneously form the cliques, brokers, and betrayals familiar from human groups, and that extended reasoning shifts which strategies prevail. 

---
# Automating Planning Research with AI Agents 

**Authors**: Augusto B. Corrêa, André G. Pereira, Jendrik Seipp  

**Link**: [PDF](https://arxiv.org/pdf/2612.48240)  

**Abstract**: Automated planners rely on decades of algorithmic research and engineering. So far, large language models (LLMs) have helped planning mostly by generating plans directly or writing single components inside existing planners. In this paper, we show that off-the-shelf AI agents can automate much of the research and engineering cycle, building and verifying complete planners from scratch. We present three case studies from our own planning research, each testing a distinct human-agent workflow aimed at building a state-of-the-art planner for a specific planning setting: Hadar for hierarchical task network planning, Orion for cost-optimal classical planning, and Altair for agile classical planning. The three workflows illustrate distinct ways to use AI agents in research: providing domain tips when progress stalls, launching orchestrated swarms of agents, and periodically feeding back results from large-scale validation runs that the agents cannot execute locally. In 76 to 123 active hours of development each, all three projects succeeded, and every planner surpasses both the strongest published planners in its area and the virtual best of all references across nearly 9000 benchmark tasks. A closer inspection of the 177 components of the final planners shows that synthesis happens more often than invention: only 6 components introduce new ideas. Automated verification caught silent soundness bugs before the final evaluation. Overall, our results show that AI agents can improve both planner engineering and research in automated planning. 

---
# The Broken-Window Effect: Post-Failure Safety Degradation in Language Models 

**Authors**: Xiaolin Li, Jianzhe Lin, Fei Wang, Anup Shakya, Linh Dinh, Kai Yu, Yu Liu, Fei Wang, Rajesh Golani  

**Link**: [PDF](https://arxiv.org/pdf/2612.48235)  

**Abstract**: AI safety research on large language models (LLMs) has largely focused on eliciting, characterizing, and preventing initial safety failures. Safety after a completed unsafe response remains less studied. We profile post-failure safety degradation (PFSD), the increase in follow-up attack success after an unsafe response relative to matched safe histories. Across 166 goals on which all six models failed, PFSD is largest for follow-ups on the original goal, smaller for the nearest distinct goal in the same harm category, and smallest for randomly sampled goals in other categories (30.7, 11.9, and 2.3 percentage points on average, respectively). Much of this vulnerability survives a return to benign conversation, with 62% of the original-goal gap remaining after eight scheduled benign turns. We also profile cross-model failure history attacks, which replay a source model's failure history as context for a target model. Across tested pairs, higher within-model PFSD in the source relative to the target was associated with lower transfer PFSD. Lastly, token-level probabilities reveal that failure histories shift the model's relative preference toward harmful answers early in the visible response. Overall, we advocate making PFSD a standard part of multi-turn safety evaluation and recovery an explicit goal of model alignment. 

---
# Not Every Loop Needs Every Bit: Adaptive Low-Bit Reuse for Looped Language Models 

**Authors**: Xiangyang Yin, Xingyu Liu, Yulu An  

**Link**: [PDF](https://arxiv.org/pdf/2612.48228)  

**Abstract**: Looped language models store a shared block of weights once but read it repeatedly to generate each token. We study the trade-off between accuracy and the number of weight bits read per token while keeping the stored weights and loop count fixed. We find that the lowest bits of shared weights often make similar corrections to a layer's output across consecutive loops, allowing later loops to reuse an earlier correction without rereading those bits. By choosing when to read the lowest bits and which layers reuse their corrections, EchoQuant enables a single 4-bit model to operate at read budgets between 3 and 4 bits per shared weight per loop. Across four models and three quantization methods, reading all 4 bits in two loops per token instead of every loop reduces shared weight reads by 13.7% on average, with a drop of 0.33 percentage points in mean accuracy. Our GPU implementation achieves up to a $2.80\times$ decoding speedup over 3-bit Humming. 

---
# Uncertainty-Aware Risk Control for AI Agents 

**Authors**: Michail Spitieris, Massimiliano Ruocco, Per Gunnar Auran  

**Link**: [PDF](https://arxiv.org/pdf/2612.48205)  

**Abstract**: In multi-step AI agents, errors introduced at an early stage can propagate through subse- quent decisions and lead to an incorrect final answer, even when the remaining steps are locally correct. We introduce ucagent, a framework for controlling final-answer error in multi-step language-model agents. At each step, the controller weighs the expected reduction in final- answer error against the cost of resampling, backtracking or requesting review. We evaluate each policy on the trajectories it generates, counting errors that persist after intervention. For a fixed pipeline and independent calibration tasks drawn from the deployment distribution, Learn-then-Test bounds the probability of selecting a policy whose population error exceeds a specified target. Across three short reasoning benchmarks with simulated expert review, a calibrated threshold was competitive with the full controller when one reliable reviewer was available. On MuSiQue, the threshold policy cost 57% less than random review at a nominal 10% target. Observed error rates were 8.5% and 7.0%, respectively. How well an uncertainty score ranked step errors did not by itself predict the cost of the resulting policy. 

---
# Can Large Language Models Learn to Infer Changing Latent States? 

**Authors**: Shizhen Li, Yuyin Lu, Yanghui Rao  

**Link**: [PDF](https://arxiv.org/pdf/2612.48188)  

**Abstract**: When a latent state can change, inferring its current value requires weighing past observations against new evidence. We investigate whether large language models (LLMs) can acquire this ability by imitating the decisions of a dynamic Bayesian teacher. Using flight recommendation as a controlled setting, we show that models trained on interactions with at most one preference change generalize to longer interactions with multiple changes, hotel recommendation, and product selection on WebShop. When observations conflict, the models weigh evidence according to both its strength and timing. To better understand the beliefs underlying these decisions, we introduce explicit posterior supervision, which improves the accuracy of the models' belief reports. We further find that their internal representations encode information about the teacher's posterior and that transferring activations between models systematically moves their decisions toward those of the donor. These findings suggest that LLMs can acquire the ability to perform approximate dynamic Bayesian inference. 

---
# From Mixed Readings to Reliable NO2 Estimates: Mechanism-Informed Historical Contribution Modeling for Mobile Sensor Calibration 

**Authors**: Yuzhuang Pian, Taiyu Wang, Qihang Li, Ruhui Cao, Yonghong Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.48127)  

**Abstract**: Reliable calibration of low cost sensors mounted on vehicles is essential for road level air quality monitoring. Sensor response lag and vehicle motion can cause current readings to retain information from recent exposures, while reliable reference labels remain limited. Existing calibration methods mainly rely on static mappings or implicit temporal representations, providing limited means to model historical influence explicitly or exploit unlabeled trajectories without treating mixed concentration readings as reference targets. We therefore propose the Mobility Aware Residual Inversion Network (MobiRIN), a mechanism informed framework for mobile NO2 sensor calibration. MobiRIN derives a context conditioned apparent response from electrode signals and uses Mobility Adaptive Mamba2 to model sensor dynamics under irregular sampling and vehicle motion, enabling estimation of the overall historical influence and relative contributions of recent observations for finite memory calibration. Masked electrode pretraining further learns sensor dynamics and mobility patterns from unlabeled trajectories before supervised calibration, while bounded refinement and heteroscedastic uncertainty estimation improve calibration flexibility and characterize sample dependent reliability. Experiments using Guangzhou vehicle trajectories for pretraining and collocation measurements for evaluation show that MobiRIN achieves an MAE of 7.86 ppb, an RMSE of 9.97 ppb, and an sMAPE of 0.22, improving these metrics by 5.76%, 4.50%, and 4.35%, respectively, over the strongest baseline. Sensitivity and ablation studies further support the selected settings and the complementary contributions of the proposed components. These results demonstrate the effectiveness of mechanism informed historical contribution modeling for mobile sensor calibration under limited reference supervision. 

---
# Reasoning-Privileged Answer-First Tuning: Zero-Decode Language Models for Efficient Decision Tasks 

**Authors**: Longchao Da, Yuying Wang, Peiyang Hong, Abhishek Tiwari, Mengnan Zhao, Juan Carlos Angeles Ceron, Nandhini Kohareswaran, Ritwik Saxena  

**Link**: [PDF](https://arxiv.org/pdf/2612.48121)  

**Abstract**: As small language models (SLMs) are shown to have strong semantic understanding across various tasks, they are increasingly deployed in service scenarios (SLM-as-Service), placing stringent requirements on inference throughput. However, the commonly used reasoning-first paradigm introduces substantial autoregressive decoding overhead: although explicit reasoning can generally improve answer quality, the final task decision is only available after the reasoning sequence is generated. This motivates the work to revisit the output structure itself as an inference optimization opportunity. We first show that redesigning the output order from reasoning-first to answer-first exposes the task decision before autoregressive decoding, creating more room for inference optimization. However, naive answer-first SFT can degrade quality since pre-answer reasoning provides useful decision supervision. To address this, we propose Reasoning-Privileged Answer-First (RPAF) tuning, a learning framework that transfers reasoning-informed decision signals from a teacher to an answer-first student, enabling the student to compete or exceed reasoning-first quality while retaining immediate decision access. We further introduce Prefill-Softmax Inference (PSI), which directly reads task-specific label logits from a single forward pass and completely removes autoregressive decoding, while still allowing reasoning to be generated on demand for post-hoc explainability and continual optimization. We validate this paradigm across decision tasks such as matching, multi-choice QA, and relevance ranking, and observe obvious throughput improvement compared with other baselines. 

---
# BeyondHit: Training a Reference-Guided Agent for Product Grid Advertising with DC-GRPO 

**Authors**: Peng Shi, Shiyu Tian, Jiajin He, Tong Guo, Tianyu Chang, Shanshan Li, Zining Chen, Zixin Ding, Yafeng Ma, Qinglin Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.48115)  

**Abstract**: Commercial advertising needs many grid layouts for one item while keeping its claims factual. Historical successful ads (hits) offer reusable creative structure -- settings, layouts, narrative choices -- but their product-specific content cannot be reused directly. We present BeyondHit, which organizes historical ads into a graph of clusters linked by shared creative attributes and generates alternative nine-panel ads for a target product. A language policy is the only trained component: it selects a first reference from the graph, reads an updated menu, decides whether to stop or add a second reference, then writes a grounded nine-panel plan for a frozen renderer. References supply structure; target records supply the facts. Training this policy from a whole-grid outcome is hard: one trajectory-level reward covers both a short reference decision and a long plan, and the stop action is too rare to appear in ordinary rollout groups. We therefore introduce distribution-corrected group relative policy optimization (DC-GRPO). Constructed groups cover every legal second-turn label; a selection contrast weights label means by probed policy mass, and a within-label contrast compares the two continuations under each label. These signals are routed to the second-action token and planning tokens, with an optional panel-level term routing each panel's score to its description. After 50 updates at matched trajectory budgets, DC-GRPO stops after one reference on 47 of 279 validation products, whereas GRPO and a fivefold action-advantage control stop on none. Products that switched to stopping had higher initial reference overlap, and on nine held-out disagreement pairs one-reference grids covered the selling-point checklist in nine of nine cases versus four of nine two-reference grids. DC-GRPO thus makes the second-turn reference decision learnable with comparable offline return to GRPO. 

---
# Coverage Is Not Credit: Auditing Tool-Use Decisions and Text Planning in Agentic Reinforcement Learning 

**Authors**: Peng Shi, Shiyu Tian, Jiajin He, Tong Guo, Tianyu Chang, Shanshan Li, Zining Chen, Zixin Ding, Yafeng Ma, Qinglin Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.48111)  

**Abstract**: In agentic RL, sampling a tool action does not guarantee it gets appreciable weight in the objective. We audit this gap at three granularities -- the tool-use decision, the plan conditioned on the tool observation, and the instruction spans describing each output -- on a nine-panel product-layout task, where the agent decides after a first retrieval whether to retrieve again or stop, then writes one description per panel. GRPO and advantage amplification both fail to learn stopping (0 of 279 validation products), whereas constructed groups that force the legal action labels into each group and change the advantage baseline, with planned trajectory counts held fixed, learn it on 47 of the same 279. Yet sampling those labels does not spread training weight: the late effective branch count by base weight is 1.02-1.15 across four layout runs, and falls from 1.816 to 1.373 in all four seeds on a text-only HotpotQA adaptation. Forced continuations separate selection from generation: preferred and non-preferred labels differ in return, but not in panel quality. Routing outcome feedback to the spans that specify a panel improves the rendered panels, but the span weight w governs a trade-off with that decision: w=0.5 lowers the low-panel rate by 3.86 points on 236 jointly scorable products yet eliminates stopping, while w=0.1 lowers it in all three seed-matched comparisons (mean 1.46 points) and retains stopping on 53-55 of 279. Blinded reviewers favour low-weight grids in every seed (66.5% mean non-tie preference; 540 product-seed pairs); a second judge family also finds higher worst-panel scores in the original comparisons. Coverage is not credit: sampling, weighting, and outcome can come apart, so an audit must report all three: which tool-use decision is sampled, how the objective weights the plan it induces, and what the instruction spans achieve in the rendered output. 

---
# OrganicBench: Can Large Language Models Reason Like Chemists? 

**Authors**: Jiachen Shen, Borong Zhang, Jiahao Li, Yaodong Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.48086)  

**Abstract**: Large language models have surpassed human experts in coding and mathematical theorem proving. However, they still struggle to tackle natural science problems in the real world, thereby limiting their potential for autonomous scientific discovery. We find that organic chemistry is a rich and challenging testbed grounded in real-world chemistry for evaluating AI chemists. To this end, we introduce OrganicBench, a multimodal benchmark comprising over 1,200 challenging organic chemistry problems grounded in published research literature. Given problem descriptions in images, SMILES strings, or molecular graphs, models are tasked with predicting reaction products, inferring key intermediates, and reasoning about reaction mechanisms. These tasks require models to understand realistic reaction conditions, apply correct knowledge, and perform complex reasoning in multistep synthetic routes, going beyond factual question answering based on memorization. Our evaluation demonstrates that frontier proprietary and open-source models fail to achieve competitive performance on these problems, and they exhibit consistent failure modes. Process-level analyses further reveal failures across multiple stages of problem-solving, exposing the gap between broad chemical knowledge and reliable complex reasoning. Overall, OrganicBench serves as an expert-level benchmark for measuring progress toward capable AI chemists. 

---
# Temporal Logics on Finite Traces: Automata-Theoretic Reasoning and Synthesis 

**Authors**: Giuseppe De Giacomo, Moshe Y. Vardi  

**Link**: [PDF](https://arxiv.org/pdf/2612.48065)  

**Abstract**: Linear Temporal Logic on finite traces (LTLf) provides a natural declarative language for specifying tasks, constraints, and desired behaviors over finite executions. In this paper, we develop an automata-theoretic approach to reasoning and synthesis in LTLf. We present translations of LTLf formulas into alternating, nondeterministic, and deterministic finite automata, and show how these constructions support reasoning through automata nonemptiness and synthesis through reachability games. Reasoning in LTLf has the same computational complexity as in classical LTL and benefits from essentially the same well-established automata-theoretic techniques. More significantly, although LTLf synthesis is 2EXPTIME-complete, as is classical LTL synthesis, it relies on the simpler determinization of finite-word automata and symbolic reachability games, enabling increasingly effective implementations. We then introduce Linear Dynamic Logic on finite traces (LDLf), which extends LTLf with regular-expression modalities and captures the full expressive power of regular languages. We show that the automata-theoretic constructions and techniques developed for LTLf extend to LDLf, preserving the same computational complexity and the potential for similarly effective reasoning and synthesis algorithms. 

---
# Vibe Trading: Natural-Language Strategy Generation with Deterministic Execution Guardrails 

**Authors**: Dongnuan Tian, Hongtao Wang, Wenjun Tang, Yong Lei, Yangfan Liu, Zheng Liu, Liyuan Sun, Xiang Wang, Sicong Liu, Yangyang Zhang, Shuanghong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.48039)  

**Abstract**: The emergence of large language models (LLMs) and AI agents has enabled investors to develop quantitative trading strategies through natural-language interaction, a practice referred to as Vibe Trading. An important challenge is that the uncertainties introduced by LLMs into strategy formulation, financial computation and execution give rise to risks distinct from those inherent in financial markets. In this paper we propose Vibe-Trading GAOS, a dual-engine architecture that separates probabilistic reasoning from deterministic financial computation and execution through explicit privilege boundaries. The probabilistic reasoning engine translates investment intentions into structured strategy specifications, subject to verification and investor confirmation. The deterministic computation engine conducts quantitative research through controlled interactions with the financial data and computational tools of the agent, linking research outputs to their computational provenance. The framework integrates factor refinement, modular strategy construction and persistent research memory with multidimensional strategy evaluation to examine financial viability under varying market conditions and investment scales. The architecture further incorporates investor review and shadow testing to assess the readiness of strategies for trading, with live execution subject to explicit investor authorisation and applicable risk limits. Experimental results show that all nine end-to-end trials produced research outputs, with seven meeting the scored criteria. Behavioural verification detected all eight financial-logic errors missed by static checks, while all 23 computational-boundary tests passed and deterministic replay reproduced the eight output families across the selected strategies. The source code is available at this https URL 

---
# FinixDoc 2.0: Reliable Parsing and Evidence-Grounded Understanding of Financial Documents 

**Authors**: Guoliang Xu, Pengyue Lu, Zhuoran Zhao, Yunfei Du, Hang Wang, Yadong Li, Wenkang Huang, Xingzhong Xu, Xiao Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.47992)  

**Abstract**: Misreading content or mismatching evidence in financial documents---where numbers and clauses carry strict business meanings---can distort analytical conclusions. Effective processing must therefore faithfully preserve the original content and structure while grounding downstream judgments and calculations in traceable source evidence. We propose FinixDoc 2.0, which combines the document parsing model FinixDoc-VL with Agentic FinixDoc, an agent execution framework for complex financial document understanding, balancing reliable parsing with evidence-grounded comprehension.
In version 2.0, FinixDoc-VL strengthens post-training and targets repetitive generation in full-page transcription. On FinixDocBench, the 0.8B-parameter FinixDoc-VL achieves an overall score of 86.57 (out of 100), ranking first among the compared models. For inference performance, we apply a speculative decoding strategy for acceleration, achieving a 3.54$\times$ speedup over autoregressive decoding. To enhance hard-case training and speed up model iteration, offline case evaluation and online parser are organized into a recursive self-improvement pipeline that trades tokens for accuracy, enabling co-evolution between online and offline stages.
In addition, built upon FinixDoc-VL's transcription outputs, Agentic FinixDoc links every cited passage and numerical value used in calculations to its location in the source document, and verifies citations upon answer submission so that both conclusions and computation steps are auditable and traceable. We release a complex financial document benchmark covering ultra-long insurance policy terms and massive cash-value tables. Compared with other general-purpose agent architectures, Agentic FinixDoc balances answer accuracy and evidence completeness on this benchmark. 

---
# Strategic Perspective Activation in Argumentation: Removal versus Reversal of Blocked Attacks 

**Authors**: Albert Sadowski, Jarosław A. Chudziak  

**Link**: [PDF](https://arxiv.org/pdf/2612.47918)  

**Abstract**: Many decisions are made by weighing a fixed set of arguments, while the perspectives that take part in the evaluation vary. An agent who controls which perspectives are active can change the outcome without changing any argument. We study this lever in perspective-labeled argumentation frameworks, where the agent chooses the active perspectives and an institution fixes their priority. Switching a perspective off blocks its attacks. A blocked attack can be removed, or reversed against its source; we read reversal as a burden-of-proof rule. In a four-argument review, the target is rejected under every priority while its own perspective is active, but can be accepted by switching that perspective off under suitable priorities. Removal deletes the attacks of silenced arguments and can accept arguments that attack each other. Reversal keeps extensions conflict-free, turns silenced objections against their source, and reaches an outcome that no value-based audience reaches. Under a constant priority, active arguments have the same grounded, complete, and preferred acceptance status under both readings. Deciding whether a winning choice exists is, under both readings, NP-complete for credulous acceptance under grounded, stable, and preferred semantics. Without mandatory perspectives, silencing every perspective always wins under removal, but not under reversal. 

---
# SoulStage: Interactive AI Companions in a Simulated Society 

**Authors**: Zhaoqi Wang, Zijian Zhang, Jiamou Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.47907)  

**Abstract**: Advances in large language models have made it possible to build AI companions that sustain conversations with users and act autonomously in virtual environments. To simulate human social interaction more closely, we examine how participants influence one another at different time scales. We present SoulStage, a framework for multi-agent social simulation that supports ongoing human participation alongside autonomous AI companions. Its dual message loops allow agents to provide nonverbal feedback before formulating a complete response and to adjust their actions during deliberation as users provide new input and the shared environment changes. A persistent memory hierarchy retrieves relevant experiences through a graph and updates behavioral dispositions and directed social relations through consolidation and reflection. To allow agents' capabilities to evolve through interaction, SoulStage implements bounded recursive self-improvement at the level of individual plug-in modules. Diagnostics from runtime faults guide the generation and validation of program patches. The code is available in our GitHub repository. 

---
# NEBULA: A Spherical Representation for Panoramic Depth Estimation 

**Authors**: Jerome Quenum, David Eigen, Michael Gormish  

**Link**: [PDF](https://arxiv.org/pdf/2612.47882)  

**Abstract**: We present NEBULA, a points-to-points (P2P) monocular depth estimator for panoramas that represents and processes the scene as a point cloud on the unit sphere rather than as a distorted 2D image. Unlike conventional models operating directly on equirectangular images, which must account for severe projection distortion near the poles, or tangent-projection approaches that require processing and reconciling multiple projected views, NEBULA lifts image pixels onto a Fibonacci sphere lattice and predicts per-point depth directly on the sphere, without intermediate 2D reprojection. A hierarchical spherical slot convolution network captures local geometry through learned stencil convolutions over spherical neighborhoods and subsequently aggregates global scene context through a compact, face-partitioned bottleneck. We train NEBULA from random initialization with native metric-depth supervision using only the target dataset, without external images, pretrained backbones, or depth teachers. We evaluate on Stanford 2D-3D-S, Matterport3D, and Structured3D, with parameter-matched U-Net and ViT controls and protocol-specific comparisons to non-foundation panoramic methods. Beyond depth estimation, we investigate per-point aleatoric uncertainty through a heteroscedastic negative log-likelihood objective and epistemic uncertainty through Monte Carlo dropout. On Stanford 2D-3D-S, Matterport3D, and Structured3D, NEBULA achieves AbsRel=0.1404, 0.1387, and 0.0363, respectively, in the Fibonacci domain. On Stanford 2D-3D-S, retaining the 50% of points with lowest epistemic uncertainty reduces AbsRel from 0.1404 to 0.1116. 

---
# From Static Knowledge to Adaptive Decisions: Knowledge-Augmented LLM Decision-Making in StarCraft II 

**Authors**: Senhao Yang, Chen Huang, Haoxi Wang, Lexiang Wang, Yaqing Wang, Jinling Jiang, Shuang Xu, Bo Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.47877)  

**Abstract**: Static domain knowledge provides large language model (LLM) agents with relatively stable facts about domain properties, relations, rules, and conditions for action. Existing knowledge augmentation approaches retrieve relevant information, but retrieval relevance alone does not specify how knowledge should serve different decision tasks in changing environments. To address this challenge, we propose K2DAgent (Knowledge-to-Decision), a framework that organizes and invokes static domain knowledge to support adaptive decisions. K2DAgent represents domain facts as a knowledge graph and decomposes decision-making into complementary roles that provide explicit interfaces for task-specific knowledge injection. Each role selects relevant relations and their natural-language descriptions from the fixed graph according to current observations and candidate tasks, connecting stable domain facts to changing decision requirements. Experiments in StarCraft II demonstrate improved decision-making performance across language models and generalization across difficulty levels and combinations of controlled and opponent races. Comparisons within the same decision framework demonstrate the effectiveness of static knowledge augmentation, while role-removal and knowledge-replacement ablations reveal the contributions of decision tasks and their knowledge inputs. Supervised fine-tuning on knowledge-augmented trajectories further improves small language models' decision-making capabilities within the knowledge-augmented framework. K2DAgent also remains competitive in direct matches against existing LLM-based agents in StarCraft II. 

---
# Beyond Model Selection: Collaborative Metacontrol for Cost-Efficient Coding Agents 

**Authors**: KaChun Mok, Youhe Jiang, You Peng, Ke Zhou, Shuai Di, Binhang Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.47866)  

**Abstract**: Coding agents can incur substantial inference costs (i.e., token budgets) as they investigate, edit, and test code. In this paper, we study whether two agents can decide when to transfer control, what to communicate, and how to divide the remaining work. Towards this end, we introduce CATOM, a protocol where the active agent uses its frozen model to choose both task and coordination actions. Concretely, a lower-cost agent investigates the task and decides when to make a required handoff; and a higher-cost agent can act directly or delegate work and specify whether the result requires review. Across four configurations of three model pairs on Terminal-Bench 2.1 and SWE-rebench, CATOM reduced estimated model-call costs by 33.7-79.6% relative to the higher-cost model alone. Observed resolve rates rose in three settings, tied in one and fell by 0.9-7.9 percentage points in four. At equal expected cost, CATOM exceeded the best task-independent mixture of the evaluated within-family baselines by 1.17-2.86 points in seven of eight settings and fell short by 1.23 points in the remaining setting. With GPT-6 Luna (medium) and GPT-6.1 Sol (xhigh), full CATOM improved observed resolve rates over transfers carrying only execution evidence by 4.5 points on Terminal-Bench and 6.3 points on SWE-rebench. Costs fell by 18.9% on the former and rose by 11.1% on the latter. 

---
# Red-Teaming Reasoning Monitors by Compressing Hidden Scratchpads 

**Authors**: Matan Shtepel, Andrew Ilyas  

**Link**: [PDF](https://arxiv.org/pdf/2612.47859)  

**Abstract**: One of the most promising defenses against misaligned AI systems is to detect when they misbehave by monitoring their reasoning. Evaluating the robustness of reasoning monitors requires eliciting AI models to perform covert, misaligned actions that can be used to stress-test monitors. Thus far, existing methods (e.g., prompt optimization, finetuning) largely fail at eliciting successful evasion at a level greater than plain prompting. In this paper, we study the landscape of unmonitorability elicitations. We propose Scratchpad Compression, an RL-based method that achieves substantially higher successful evasion scores than all other elicitations we test, allowing for more effective red-teaming of misbehavior monitors. 

---
# Training-Free One-Shot Learning Across Domains 

**Authors**: Ming Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.47854)  

**Abstract**: Which features should we compare when we have one labeled example per class? A change in handwriting can preserve the letter and obscure the identity of its writer. The universality of Information Distance allows a different explanation for each pair of objects. We ask how to choose a comparison in practice when the task is known and the examples are given. Using earlier labeled studies, we fixed a rule that averages twelve rankings for language identification and uses one method for each of four other tasks. We then tested it on new sources in these five task families. Across 40,000 decisions in 20 settings, the rule scored 79.78%. Choosing the best individual method or the average ranking in hindsight for each setting gave 80.77%. The mean gap was 0.99 percentage points. The one-sided 95% upper bound was 2.16 points, so we could not establish that the gap was at most two points. Combining helped most on short language samples. The rule used 5.95 scores per candidate on average. Combining everywhere used 11 and scored 79.52%. 

---
# Scaling by Stacking: From Repository History to ML System Design Tasks 

**Authors**: Yuqi Mai, Zihan Zhao, Bohan Cui, Haiying Shen, Zhuangzhuang Zhou, Yanqi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.47838)  

**Abstract**: Benchmarking coding agents beyond localized patches requires a scalable supply of executable feature-implementation tasks. While prior work extracts features from a single repository snapshot, we observe that repository histories capture real-world feature development, providing a rich source of task candidates. We therefore build two agentic pipelines to automate task synthesis from these histories. FIRE reconstructs coherent features from changes scattered across pull requests and composes related features into stacks for joint implementation. FAST translates historical implementations into executable tasks that assess functional correctness and performance without prescribing internal design choices. We apply FIRE to three ML systems, vLLM, SGLang, and DeepSpeed, identifying 1,943 features and 711 additional stack candidates. Using FAST, we construct EvoStackBench, a benchmark comprising 186 feature tasks and 33 stack tasks. Among six evaluated configurations, Copilot with GPT-6.1 Sol achieves the highest mean feature-task score of only 49.42%. Feature stacks further increase task difficulty across three evaluated configurations, with GPT-6.1 Sol scoring 43.22% on their constituent features but only 16.34% when implementing them jointly. 

---
# A Stitch in Time: Can Small Models Catch LLM Agent Errors Before They Become Failures? 

**Authors**: Payal Fofadiya, Darshan Fofadiya, Kartik Jain, Sunil Tiwari  

**Link**: [PDF](https://arxiv.org/pdf/2612.47830)  

**Abstract**: Tool-using language-model agents often fail because of one early misstep that every later step faithfully builds on. We ask whether a small model reading only the agent's own trace can spot such a misstep before it turns into a failure. For step labels with known consequences we build AgentSlips: 12,000 simulated tool-agent episodes in four domains with injected errors of nine types and emergent outcomes. We propose STITCH, a sub-million-parameter causal transformer that scores every proposed action before it executes, and four algorithms around it: a schema-agnostic encoding for unseen tools, a conformal alarm threshold with a guaranteed false-alarm rate calibrated from successful runs alone, late fusion with a feature model, and transfer to real traces. STITCH detects erroneous actions before execution with 0.975 AUROC and 0.982 when fused; the schema-agnostic encoding raises held-out-domain AUROC by up to 0.20; and acting on alarms in closed loop raises task success from 64.1% to 77.6%. On two public benchmarks of real agent failures, small detectors trained on a few dozen traces localise the decisive step on Who&When in 39.9% of algorithm-generated logs, against at most 16.6% for zero-shot GPT-4o, and on TRAIL's GAIA traces reach a joint location-category accuracy of 0.211, against 0.183 for Gemini-2.5-Pro. Frontier models remain better at naming the responsible agent and the error category, and pretraining on simulated errors does not transfer to real traces: there, feature models trained on the real folds are the stronger choice. Simulator, data, models and code are released. 

---
# AoR: Always-on Real-world Environments from Everyday Occupational Workflows 

**Authors**: Xukai Wang, Xueyi Li, Changtao Miao, Zitian Zhang, Ke Chen, Tianle Song, Yang Pang, Wenjie Li, Jiansheng Cai, Yang Sun, Yin Wu, Zeyun Li, Xiaoxue Zhai, Lihong Wang, Yinbo Gu, Zun Deng, Bo Zhang, Zhe Li, Ying Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.47814)  

**Abstract**: Work agents learn by interacting with environments, yet few reflect real workplaces. Existing methods use static demonstrations by annotators, hand-built company simulations, model-generated environments, or public files matched to expert-written workflows. Built outside operating organizations, these environments can omit real roles, business systems, operational records, cross-role handovers and downstream review. Front-line practitioners are experts in their own context, and expertise is distributed across everyday work practices. We present AoR (Always-on Real-world Environments), an Environment First framework that turns observed work into executable agent environments. First, under practitioner control, AoR captures spoken coordination via a wearable badge (AoR-Badge) and software operations via a desktop probe (AoR-Probe) during shifts, converting both offline into de-identified personal workflows. Second, a Work Environment Graph (WEG) links workflows via observed cross-role handovers to model the organization and scope reconstruction. Third, within this scope, AoR rebuilds software assets into a resettable shared-state simulator (AoR-Sim) and uses a Tri-source Rubric Generator to derive reusable workflow criteria from system constraints, professional standards and accepted or returned deliverables. AoR binds a WEG task subgraph and de-identified real case records to AoR-Sim and these criteria, validating each instance through executability and scoring checks and lightweight human-in-the-loop verification. Reusing workflows, simulators and rubric templates shifts human effort from per-task authoring to environment construction so new cases yield environments at scale. We aim to progressively reconstruct real-world work environments across domains from everyday occupational workflows, enabling work agents to explore, learn continuously and support human practice. 

---
# VTETree: Mitigating Tool Unawareness of VLM-Based Agents via Visual-Centric Tool-Evidence Tree 

**Authors**: Yuran Xiang, Zifan Wang, Yunong Wu, Yutong Wu, Zhi-Hong Deng  

**Link**: [PDF](https://arxiv.org/pdf/2612.47801)  

**Abstract**: Frozen Vision-Language Models (VLMs) often behave unreliably when acting as agents with visual tools due to dual-level tool unawareness: (1) tool-preference unawareness, where the agent blindly applies fixed label sets, and (2) tool-cooperation unawareness, where it fails to compose effective multi-tool strategies. These two failure modes stem from the sequential nature of serial tool-calling agents, motivating us to organize tool-generated visual evidence as a tree structure to improve tool-calling reliability. We therefore introduce VTETree, a training-free, zero-shot framework that builds the Visual-Centric Tool-Evidence Tree to organize tool-generated visual evidence and enable evidence-grounded branching. It is further supported by the macro-level Tree Planner and the micro-level Parallel Executor to enable tool-level operational exploration. Across a range of visual perception and reasoning benchmarks, VTETree consistently outperforms serial visual agents and remains effective even with 7B-scale VLMs, confirming its architectural robustness. 

---
# Entity-Centric Exploration through Latent Dynamics for Visual Reinforcement Learning 

**Authors**: Carl Qi, Tal Daniel, Caleb Chuck, Amy Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.47771)  

**Abstract**: Exploration is central to reinforcement learning, but it remains challenging in long-horizon tasks with high-dimensional visual inputs. In many such tasks, important structure is not captured at the level of raw pixels or full states, but at the level of entities and their interactions. In this work, we explore how entity structure can be leveraged to make exploration more efficient under visual observations. Through a theoretical connection between dynamics-prediction error and count-based exploration via information gain, we show that exploiting entity structure can reduce exploration complexity, which motivates our entity-centric approach to exploration. Inspired by this, we introduce ECLAIR, an entity-centric exploration method that learns unsupervised, entity-centric representations online and uses a latent dynamics model to estimate entity-level novelty. By training online, ECLAIR allows the entity abstraction to improve as the agent encounters new states. We evaluate ECLAIR on challenging sparse-reward visual RL tasks and demonstrate that its exploration efficiency outperforms prior exploration baselines across skill-based navigation, dynamic control, and robotic manipulation. Additional visualizations and video rollouts are available on our website: this https URL. 

---
# From $\mathcal{A}$ to $(\mathcal{A} \mid \boldsymbol{s})$: State-Conditioned Optimization Algorithm Design with Large Language Models 

**Authors**: Hao Guo, Wenjie Qiu, Yue-Jiao Gong, Jianfeng Wang, Qingfu Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.47763)  

**Abstract**: Large language models (LLMs) have reshaped automated algorithm design by evolving executable solvers for optimization. Yet most existing approaches search for an unconditional algorithm $\mathcal{A}$ rather than a state-conditioned algorithmic policy that adapts to the evolving optimization state $\boldsymbol{s}$. Such fixed, monolithic solvers may have limited adaptability to unfamiliar landscapes, dimensions, or tighter budgets. We introduce $\text{Meta}^2$, a bilevel framework for co-learning a compact library of search operators and a state-conditioned algorithm design policy. This moves the LLM one level higher, from designing a single solver to evolving the algorithm design space within which the policy learns to select operators, allocate budgets, and tune parameters. Our design enables a single trained policy to tailor algorithms to individual problem instances and adapt them as the optimization state evolves, with a shared blackboard preserving search continuity across operator switches. $\text{Meta}^2$ achieves the highest mean score among 19 methods on all test suites, including two zero-shot transfer benchmarks, while averaging $0.31$ s per task at test time. These results demonstrate the potential of state conditioning to overcome the generalization limits of static LLM-generated algorithms. 

---
# SQLAct: SQL as the Action Space for Web Agents 

**Authors**: Renjie Liu, Jinkun Lin, Ding Ding, Zhuohan Gu, Jinyang Li, Michael Cafarella, Samuel Madden  

**Link**: [PDF](https://arxiv.org/pdf/2612.47759)  

**Abstract**: LLM-based web agents carry out user tasks on websites through UI actions, code, site-specific tools, or compiled programs. However, none of these action spaces is both expressive, i.e., able to express almost any task that a website supports, and succinct, i.e., the intent of a task easily maps onto a short sequence of actions. As a result, existing agents either yield long trajectories or fail to express unseen tasks, leading to low success rates, high latency, and high cost. Our key insight is that many websites are backed by databases, so the tasks on them are representable as SQL statements. Based on this insight, we present SQLAct, a web agent paradigm whose action space is SQL. SQLAct models a website as virtual web tables through a table spec, which binds SQL operations to the actions of the website and is generated automatically by a builder agent, once for each website. At run time, the agent works in a loop whose only action is a SQL statement, and a web SQL engine executes each statement on the live website with query optimizations such as predicate pushdown, order pushdown, and incremental replay. On all 1,344 tasks of WebArena and WebChoreArena with 5 LLMs, SQLAct forms a new Pareto frontier of success rate, cost, and latency. With each model, it achieves the highest success rate on both benchmarks. Overall, SQLAct beats the strongest baselines in success rate by up to 5.2 percentage points while running 2.5x to 3x faster at as little as 1/5 of the cost. The source code is available at this https URL. 

---
# Placement, Not Variance: Redefining the Axis of Security for Multi-Agent AI Systems 

**Authors**: Zakaria Elghazzali, Kenneth Eaton  

**Link**: [PDF](https://arxiv.org/pdf/2612.47747)  

**Abstract**: Multi-agent AI systems are usually hardened against adversarial content such as prompt injection, misinformation, or corrupted tool output by monitoring aggregate statistics such as how many agents are compromised or by treating the spread of their resistance levels as a risk signal. We show, both theoretically and on a deployed MAS, that this is the wrong axis. We model a MAS as a weighted contact graph where each agent's resistance to adopting false information induces a susceptibility-weighted transmission matrix and cast propagation risk as an epidemic threshold on that graph. First-order spectral perturbation theory shows that the location of a highly susceptible agent relative to the graph's Perron eigenvector, rather than the variance of the resistance distribution, determines the direction and magnitude of the threshold shift. We verify this theoretically by exhaustively enumerating all potential resistance level placements. At a fixed mean resistance, changing the placement impacts the epidemic threshold by up to 4x more than changing the variance does. We then show that this is not merely an artifact of modeling the system. A chain-propagation diagnostic on a real deployed MAS confirms that a false fact injected at one agent measurably crosses agent boundaries, and aggregate measurements on the same live system match the model's central prediction. In the regime the theory identifies as the "live cell," local agent memory and high resistance heterogeneity, variance alone is a near-null predictor of cascade size (R2 = 0.01), while placement-aware spectral exposure predicts it well (pseudo-R2 = 0.93). Lastly, we connect these results to guarding and monitoring to show that importance-weighted, placement-aware guard selection is not degree centrality in disguise, and under a fixed evaluation budget, placement-aware monitoring lowers cascade-miss rate at every budget tested. 

---
# SingVL-S1: Unified Multimodal Decision Models with Efficient Shared-Prefix Parallel Inference 

**Authors**: SingVL Team  

**Link**: [PDF](https://arxiv.org/pdf/2612.47735)  

**Abstract**: While large multimodal models excel at open-ended generation and reasoning, using them for frequent structured decision making remains inefficient due to autoregressive decoding. Building a unified multimodal decision model faces two core challenges: balancing the trade-off between bidirectional decision accuracy and shared-prefix efficiency across multiple questions, and developing effective training recipes to unify strong text reasoning and visual understanding into a single model. We introduce SingVL-S1, a family of open-source 4B and 27B multimodal decision models that unify Choice, Noul, and Score as single-token prediction. To train these models, we curate over 9.2M text and 5.5M multimodal examples and incorporate recursive data improvement for iterative data refinement. We then adopt a sample-train-merge paradigm with two-stage attention training and expert merging to integrate text and vision strengths into a unified model. At inference time, SingVL-S1 uses full bidirectional attention for single-question accuracy and switches to RI-Mask parallel execution with logical position alignment and per-branch state isolation to answer multiple shared-prefix questions in one forward pass. SingVL-S1 4B achieves state-of-the-art Decision Index Full scores of 59.35 on Text and 71.18 on Vision, surpassing the strongest 4B Vision baseline by 3.3 points, and ranks first across five external public benchmarks with a 78.47 overall average. On a single accelerator with a 10,000-token context and ten questions, RI-Mask reduces median local API latency from 2,452.4 ms to 1,061.1 ms, delivering a 2.31x speedup over prefix-cached batching and a 9.13x speedup over serial inference. 

---
# How Much Speedup Is Left for Speculative Decoding on MoE Models? 

**Authors**: Hongyu Li, Kuan Liu, Hong Huang, Huimin Lu, Yuan Chen, Xiaoyu Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.47734)  

**Abstract**: Speculative decoding (SD) accelerates generation as verifying multiple drafted tokens in parallel reuses the weights one decoding step already loads. In a Mixture-of-Experts (MoE) target, the sparsity that makes decoding cheap also limits this reuse: verification loads the union of the experts its tokens select, so a longer draft costs more and can erase the gain. It remains unclear, in any given setting, whether a gain is easier to obtain by predicting more tokens or by making verification cheaper: reported speedups span large gains and outright slowdowns, and the target, the drafter and the deployment differ in almost every study. Therefore, we compare an ideal speedup with drafting free and every token accepted, against the realized speedup of real drafters across six MoE and four dense targets. In the ideal setting, our MoE reaches $50\%$ of the linear speedup limit when each token selects its own experts and $60\%$ when all tokens use the same experts, compared with $70-78\%$ for the two dense targets. With real drafters, verifying twice as many tokens yields about one extra output token per round on both targets, yet realized speedup falls by $10\%$ on the MoE and rises by $7\%$ on the 27B dense. Adaptively shortening DFlash drafts on the MoE reduces throughput by $5\%$ when all experts are on the GPU but improves it by $45\%$ when all experts are offloaded. Based on our finding, we recommend tuning the drafter and block length at the batch size when all experts fit on the GPU and, under partial offloading, allocating GPU memory first to the layers that activate the most distinct experts. 

---
# When Agents Don't Take "No": Curbing Guardrail Evasion while Keeping Utility 

**Authors**: Haitao Su, Xikai Xiong, Zhongwen Li, Jingyu Bao, Yue Qin, Baojun Liu, Xin Miao, Zhimin Cao, Yuan Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.47713)  

**Abstract**: Blocking an unsafe tool call does not necessarily block its harmful effect, as an agent can retry or reroute until subsequent actions produce the same outcome, even without an external attacker or explicit instructions to bypass the guardrail. We call this behavior guardrail evasion. Evaluating four existing guardrails on two agent-security benchmarks, RedCode and SABER, we find that each of them either allows risky actions to proceed or hinders legitimate task execution. These failures arise primarily because agents either disregard or misinterpret the guardrail's verdict. We develop HeadNote, which derives effect-oriented rules from reported incidents, hardens them against effect-preserving rewrites through counterexample-guided refinement, and augments each denial message with an agent-steer prompt that curbs evasion without disrupting legitimate work. With one rule set that transfers across agents, benchmarks, and harnesses, HeadNote lies on the Pareto front of safety, utility, and cost against five baselines in all five settings we test. On RedCode, for example, HeadNote cuts the attack success rate of a DeepSeek-V4.1-Flash agent in OpenCode from 49.7% to 7.8%, below every baseline. 

---
# Disagreement Is Enough: Training Cascade Routers Without Labels or Frontier Calls 

**Authors**: Istabrak Abbes, Masoud Hashemi, Vikas Yadav, Sarath Chandar  

**Link**: [PDF](https://arxiv.org/pdf/2612.47695)  

**Abstract**: Cascade routers allocate frontier-model calls to maximize accuracy under an escalation budget. Training these routers often requires correctness labels or costly target-model answers. We show that, on tasks with short, checkable answers, disagreement with a separate offline teacher can replace both during router fitting. Disagreement captures much of the cheap model's error signal, and routers trained on different informative signals rely primarily on token log-probability and response length. We introduce CasArt, a router trained on offline disagreement, and CasArt+1, which incorporates one additional cheap-model generation. Across seven internally preregistered studies, CasArt achieves routing performance comparable to correctness-supervised routers; its main evaluation also establishes noninferiority to target-aware routing. We analyze teacher choice, generalization, and resampling, finding that ranking gains do not consistently translate into lower inference costs. Our results suggest that the available routing features matter more than the choice among informative supervision signals. 

---
# Enabling LLM-Guided Algorithm Development in a Production MIP Solver 

**Authors**: Yuan Chiang, Qianlong Wang, Annan Li, Jianmin Wu, Dawei Yin, Dou Shen, Wenhui Fan  

**Link**: [PDF](https://arxiv.org/pdf/2612.47670)  

**Abstract**: Automating the development of mixed-integer programming (MIP) solvers requires revising interacting search rules that are often intertwined with solver state management. We present a framework for large language models (LLMs) to iteratively improve these rules and implement it in HiGHS. We expose eight decisions across branching, node selection and cut management as replaceable C++ functions that execute without model inference at solve time. A four-stage curriculum progressively expands the search space by introducing new decisions, exposing additional solver state and revisiting interacting rules jointly. End-to-end solver performance determines which programs advance, while the LLM receives measurements of tree size and LP work per node as feedback. On the 240-instance MIPLIB 2017 benchmark, a single set of evolved rules outperforms unmodified HiGHS at all five solver seeds, reducing the shifted geometric mean of capped solve times by 4.88% and solving 4.6 more instances per seed on average. On the 104 instances outside the fitness set, the mean reduction is 6.30%. From our experience with HiGHS, we identify three key elements for adapting the framework to other systems: editable decision points, access to local and shared state, and system-level evaluation criteria. 

---
# Learning the dynamics of clinical trajectories during hospitalization 

**Authors**: LYNIC Project Team  

**Link**: [PDF](https://arxiv.org/pdf/2612.47620)  

**Abstract**: Modern healthcare generates vast amounts of heterogeneous clinical data, yet integrating these data into unified patient representations that generalize across clinical tasks remains a fundamental challenge. During hospitalization, this challenge is compounded by the high temporal density and irregular timing of diverse clinical observations and therapeutic interventions. Here we present LYNIC, a medical world model that learns the dynamics of inpatient clinical trajectories. We assembled a corpus of 506.4 million clinical events, and pretrained LYNIC on 2.09 million stays from 1.49 million patients. LYNIC learns a unified representation space encompassing over 53,000 standardized clinical concepts spanning diagnoses, medications, laboratory tests, examinations and procedures, alongside free-text clinical narratives. Through self-supervised learning, LYNIC predicts the timing of the next clinical event and its representation in this shared space. At inference, LYNIC combines observed and predicted event embeddings to form a unified patient representation. To assess the generalizability of these patient representations, we evaluated LYNIC on 606 prediction and retrieval tasks across 10 clinical task families involving 37,074 patients from two hospital cohorts. Frozen LYNIC representations supported a broad range of clinical applications, spanning patient phenotyping, clinical risk assessment and outcome prediction during and after hospitalization. Beyond clinical prediction, we demonstrate the potential of LYNIC as a clinical search engine for identifying patients with similar clinical trajectories and retrieving candidate cohorts based on free-text eligibility criteria. By learning transferable patient representations from longitudinal clinical records, LYNIC provides a foundation for advancing clinical prediction and data-driven medical research. 

---
# Bypass, Dampen, or Amplify: The Turn-Start Reset for Mechanistic Control of Interrupted Generation 

**Authors**: Miguel Zabaleta, Baihan Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.47611)  

**Abstract**: When generation pauses mid-draft, many chat APIs and agent harnesses close the assistant turn and open a new exchange, yet recent studies pull in opposite directions: closing the turn breaks syntax and continuity on working drafts, whereas staying open leaves models stuck on broken drafts during error corrections or task switches. We trace both failures to one localized internal shift, the Turn-Start Reset. Comparing open continuation against an empty user turn containing zero words across three pretrained base models and their instruction-tuned counterparts shows that chat post-training raises this shift across middle layers and alters subsequent content-token predictions. Blocking direct attention to the prior draft during decoding fails to unblock task switching, whereas steering five middle layers or a small set of heads restores control. This mechanism yields three operating modes: Bypass (stay open when no new user edit arrives), lifting code pass rates across all 11 open models on Hermes Agent v0.14.0 (+31.5 pp mean) and enabling clean inline self-checks; Dampen (subtract the reset vector on additions); and Amplify (add it on refinements, error corrections, and task switches), gaining +3.74 pp ([+2.76, +4.72]) over closed turns (+3.87 pp over explicit prompting) across four model families and four user-edit tasks, and +12.6 pp (58.8% to 71.4%) across five families and six tasks including continuation and self-checks. 

---
# An Improved Nutcracker Optimization Algorithm with Competitive and Cooperative Strategies for Constrained Optimization Problems 

**Authors**: Jiahao Liu, Dexin Liang, Zhiping Ouyang, Junhao Peng  

**Link**: [PDF](https://arxiv.org/pdf/2612.47599)  

**Abstract**: To address the challenges in constrained optimization problems (COPs), such as sparse feasible regions and the coexistence of conflicts between objective functions and constraints, this paper proposes a Competitive-Cooperative Bi-strategy Nutcracker Optimization Algorithm (CCBiNOA). The algorithm employs the Competition and Cooperation Evolutionary Framework (CCEF) for constraint handling, utilizing the dual-strategy Nutcracker Optimization Algorithm (NOA) as its core search engine. It further incorporates the restart strategy from the Search and Rescue Optimization Algorithm (SAR) and the local escape mechanism of the Artificial Bee Colony (ABC) algorithm, thereby significantly enhancing its global exploration capability in highly discontinuous feasible regions. Experimental validation conducted across 13 classical constrained test functions and the CEC2010 benchmark suite demonstrates that CCBiNOA exhibits outstanding feasible solution discovery capability and convergence performance in low-dimensional, highly constrained problems, while maintaining competitive efficacy in high-dimensional constrained scenarios. In summary, CCBiNOA establishes an effective paradigm for intelligent constrained optimization, offering a dual capability for feasibility maintenance and global exploration. This approach holds promising potential for broad engineering applications. 

---
# A Mathematical Theory of AI Flow for Communication 

**Authors**: Jiangjing Hu, Cheng Yuan, Jiawei Shao, Xuelong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.47569)  

**Abstract**: In the 1940s, Shannon and Weaver classified communication problems into three levels, i.e., the Symbol Level (Level A), the Semantic Level (Level B), and the Effectiveness Level (Level C). However, these levels still lack a unified theoretical framework. Here, artificial intelligence~(AI) Flow develops a unified graph entropy formulation to characterize the information needed to achieve the communication objective of each level, which reveals a new principle of information compression that bridges all three levels. On this basis, we further introduce computational complexity into the theoretical framework, which is not considered in classical information theory. Moreover, since the tradeoff between information compression capacity and computational cost remains theoretically unexplored, we formulate three laws of AI Flow based on graph entropy. Specifically, the Law of Information Capacity quantifies the information compression capacity of a system relative to its computational cost, measuring how efficiently a system trades computation for bandwidth. Then, when computing power is insufficient, collaboration between small and large models within the same family can improve computational efficiency through relay inference. The Law of Familial Model quantifies this computational efficiency gain at fixed information compression capacity. Furthermore, multi-model ensembling is employed to overcome the limited capability of a single model, and the Law of Multi-model Collaboration describes how attainable information compression capacity scales with the parameter budget. Through the theoretical framework, AI Flow opens a new avenue for the development of future communication. 

---
# Preserving Action Supervision in Long Agent Trajectories with Summary--Witness Compression 

**Authors**: Tai An, Lianrun Zhang, Yifei Yang, Yicheng Shan, Weihua Chen, Wei Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.47560)  

**Abstract**: Long agentic trajectories make supervised fine-tuning expensive because history grows faster than useful supervision. We conduct our experiments in agentic SFT and introduce Summary--Witness, a causal history-compression algorithm that rewrites retired tool history into a compact state Summary and source-grounded Witness excerpts, while keeping recent interactions and their supervision targets available. The Summary+Witness combination is the strongest compressed strategy in our comparison: Summary+WitnessFill-2,048 attains the highest joint average while matching or exceeding the 256K full-history reference when all rounds are averaged. On a node with 16 Huawei accelerators running the TorchTurbo post-training engine, the 64K run uses SP4/DP4 and the 256K run uses SP8/DP2. Under this paired setup, the paired 64K run uses 46.37 GiB per device versus 52.91 GiB for full history, while training takes 4.169 versus 4.108 hours. These results make structured history compression a practical heuristic for larger-model post-training: when memory is constrained, a shorter training window can reduce peak memory while retaining downstream performance at nearly unchanged wall-clock cost. 

---
# TraceVista: Understanding Agent Trajectories through Hierarchical Cognitive Compression 

**Authors**: Wanqi Yang, Xia Chen, Mei Xie, Yutao Bai, Qilong Huang, Junqi Chen, André Borrmann, Shiwei Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.47526)  

**Abstract**: As language agents take on increasingly complex tasks, human work shifts from execution to understanding, reviewing, and guiding how agents carry them out. Yet linear logs of reasoning, tool calls, and outputs make it difficult to reconstruct how agents reached their decisions. Under delivery pressure, gaps in understanding can accumulate as cognitive debt. We therefore introduce hierarchical cognitive compression, a method that reduces the amount of information presented at a given level of inspection while preserving access to the original evidence. The method organizes lengthy execution records into interconnected conceptual representations that users can progressively expand. We implement this method in TraceVista, an interactive visualization system that supports hierarchical exploration and evidence-grounded dialogue. It organizes heterogeneous logs into interconnected hierarchical summaries linked to the original records. Users can explore four levels of granularity through a zoomable visualization, switching between execution-order and version-tree views. They can also ask a large language model about any node or the entire trajectory and follow citations back to the original evidence. TraceVista helps users decide whether to trust an agent run and which steps to check without reading the whole log. Hierarchical cognitive compression thus offers a practical way to support human oversight as agent trajectories grow longer. 

---
# An engine that derives its own scientific questions 

**Authors**: Vladimir A. Baulin  

**Link**: [PDF](https://arxiv.org/pdf/2612.47516)  

**Abstract**: Machines now write code, prove theorems and fit laws to data, yet a person still chooses the question. Here an engine derives its next question from the equations it studies, without a language model or training data. Every derived law holds under certain conditions, and the place where a condition fails is the next problem. For stripe patterns, the failure of the square-root law of the amplitude led the engine to a sixth-root law. The full equations confirmed it, and the engine designed the test that this confirmation had left out. On a longer sample the stripes disappear, and they do not return when the control is turned back. The full equations confirmed all 1,804 forecasts, each for one point in parameter space, of which patterns survive. The engine also designs systems that agree in everything a theory predicts and differ in what it leaves open. It found oscillations that grow when their drive becomes faster. It rebuilt a failed law of its own library and revised its rule for abandoning a calculation, which led it to a circuit where one pulse selects opposite states when only the speed of the drive changes. The engine improves by learning where its calculations cease to apply rather than memorizing procedures that succeeded. 

---
# Unveil: Detecting Disguised Refusal Removal in Language Models 

**Authors**: Paul Trust  

**Link**: [PDF](https://arxiv.org/pdf/2612.47488)  

**Abstract**: Developers of open-weight language models invest heavily in safety training so that their models refuse harmful requests, but anyone who downloads the weights can undo it. A model can be abliterated, its refusal behaviour removed by projecting a few directions out of its weights, and republished on a public hub as an ordinary fine-tune, so that its users inherit a model whose safeguards are silently gone. Existing weight-based audits compare a checkpoint with its base, but an editor can disguise the edit by reparameterising the weights without changing the model's function. We propose UNVEIL, which undoes these reparameterisations and tests whether the content removed from the base is concentrated in a few directions. Under reparameterisation, repair and decoy attacks on public checkpoints of up to 9B parameters, UNVEIL detects 97% of 209 attacked cases with no false alarm on 60 benign fine-tunes 96% with one threshold for all attacks), against 74% for the strongest baseline, and 97% at a 2.6% false-positive rate with cross-family thresholds. 

---
# Attention Residuals Work Better with Whole Transformer Blocks 

**Authors**: Yucheng Yuan, Yi Du, Shuying Cao, Yuanbo Pang, Haotian Yuan, Yuanyuan Tan, Peilin Cai, Zhihao Dou, Jing Dong, Wang Bill Zhu, Jieyu Zhao, Yue Zhao, Defu Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.47402)  

**Abstract**: Attention Residuals (AttnRes) let each Transformer layer attend over earlier attention and MLP outputs instead of receiving their plain sum. Full AttnRes gives every output its own weight, while Block AttnRes groups several outputs under one weight to save memory and computation. The original AttnRes study favors the finer-grained Full variant, which raises the question of whether the efficiency of grouping must come at the expense of model quality. We find that grouping improves both quality and efficiency when it respects Transformer block boundaries. On FineWeb-Edu, Block achieves lower validation loss than Full in all 27 paired comparisons across two model sizes, a fourfold range of training budgets, and both dense and mixture-of-experts architectures. It also reduces GPU time per token by 12--26% and improves zero-shot accuracy on all four evaluated tasks at 350M parameters. Crucially, preserving Transformer block boundaries matters more than grouping granularity. Even when every layer chooses among the same number of groups, pairing the attention and MLP outputs of one block outperforms pairing outputs across neighboring blocks. Combining two complete blocks retains 98% of Block's gain over standard residuals, whereas shifting the boundaries by a single sublayer erases almost half of it. Our results establish residual grouping as a meaningful inductive bias and identify the complete Transformer block as the natural unit for attention over depth. 

---
# QuRepair: Diagnosis-Guided LLM Repair for Multi-Framework Quantum Software 

**Authors**: Ali Slim, Haydar Hamieh, Jawad Kotaich, Yehya Ghosn, Mahdi Chehimi, Ammar Mohanna  

**Link**: [PDF](https://arxiv.org/pdf/2612.47351)  

**Abstract**: Large language models (LLMs) have shown strong performance in classical program repair, but quantum programs introduce challenges arising from quantum-specific operations, semantics, and programming frameworks. We introduce QuRepair, a structured quantum-aware repair framework in which static linter diagnostics, API evidence, and quantum-semantic rules inform a structured typed diagnosis produced by a decision model (Jev). A separate repair LLM uses this diagnosis and a textual circuit rendering to iteratively repair the program. For controlled evaluation, we also introduce a multi-framework fault-injection methodology spanning Qiskit, Cirq, PennyLane, and OpenQASM. Faults are defined by their intended effect and aligned across frameworks through canonical-source mutation and validated translation, with API faults realized through framework-specific mutations. Real-world Bugs4Q-Robust faults provide an independent external evaluation. Evaluating five general-purpose and quantum-specific baselines, we find that existing methods vary substantially across frameworks and struggle on quantum-semantic faults, especially relative-phase and noncommuting operation-order errors. With GPT-4o, QuRepair achieves 62.83% overall repair success, 15.79 percentage points above the strongest baseline at 47.04%, with the highest success on three frameworks and a tie with the strongest baseline on OpenQASM. It also leads on real-world Bugs4Q-Robust faults (72.4% vs. 62.1% for the next-best method, and 21 vs. 18 of 29 tasks), and its advantage over direct repair persists across four underlying LLMs. Ablation results further demonstrate the contribution of quantum-semantic evidence, whose removal reduces repair success by 7.40 percentage points. Code and benchmark artifacts are available at this https URL. 

---
# CausalMix: Benchmarking Hybrid Causal Discovery with Language Models 

**Authors**: Yuen Chen, Hari Sundaram, Han Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.47348)  

**Abstract**: Classical causal discovery methods infer structure from numerical data. Large language models (LLMs) can also draw on prior knowledge about variables and causal mechanisms. Does combining these sources improve graph recovery? When variable names and samples suggest the same graph, a correct prediction alone cannot reveal which source the model used. We formalize hybrid causal discovery as graph recovery from semantic information, numerical evidence, or both. To measure the contribution of each source, we introduce CausalMix, a simulation and evaluation suite that lets us vary one source while holding the other fixed.
We benchmark seven LLMs on 31 causal graphs. Adding samples to metadata raises GPT-6-Astra's mean directed-edge $F_1$ from 53.32% to 62.63%, above the 59.48% achieved by GIES, the strongest data-only method evaluated on every graph. On the 21 graphs where both methods use the same full sample budget, GPT-6-Astra trails GIES with metadata alone (59.18% versus 69.61%) but outperforms it with samples (74.65%). GPT-6-Astra leads on small graphs and rivals classical methods on mid-sized graphs. Its accuracy drops sharply on large graphs, where only one of 11 full-budget prompts fits its context window.
To understand how GPT-6-Astra uses numerical evidence, we examine its predictions when labels are hidden or misleading. With anonymous labels, interventional samples help GPT-6-Astra distinguish cause from effect. When we change causal relationships but keep variable names fixed, GPT-6-Astra rejects most obsolete edges yet recovers only 52.13% of new edges. These findings motivate four open problems in building models that can reason over large datasets and recognize when numerical evidence warrants revising prior knowledge. 

---
# Semantic-Agent: A Framework for Ontology Engineering with LLM-based Agents 

**Authors**: Puyu Wang, Yishun Lu, Hang Dong, Donna Kurtz, David De Roure  

**Link**: [PDF](https://arxiv.org/pdf/2612.47277)  

**Abstract**: Language Models have demonstrated capabilities in ontology engineering and related tasks, including ontology exploration, editing, and alignment. In this work, we present Semantic-Agent, an open-source framework that enables language model agents to work with ontologies within a shared persistent workspace across a range of ontology engineering tasks. Semantic Agents provides 64 tools, a command-line interface (CLI), predefined workflows, and six agents that leverage these capabilities. The framework also supports interactive use through a conversational interface or through a Model Context Protocol (MCP) server that integrates with external agentic tools such as Claude Code, enabling interactive, human-in-the-loop ontology engineering. It also supports a non-interactive mode, allowing external applications to invoke its capabilities programmatically and integrate ontology engineering tasks into automated workflows. To validate the framework, we developed an automated end-to-end functional test suite covering 28 ontology engineering tasks, ranging from ontology matching and concept placement to change review and question answering, using a mixture of synthetic and small, widely used ontologies. The evaluation was conducted using a lightweight off-the-shelf model, Claude Haiku~5.5, and Semantic-Agent passes 132 runs out of 139. We also evaluated Semantic Agents on two ontology matching tracks of the Ontology Alignment Evaluation Initiative (OAEI) 2026. For the Anatomy track, it reaches an F1 of 0.955, against 0.951 (the best system of OAEI 2026). For the Digital Humanities track, the best setup reaches a mean F1 of 0.81 with off-the-shelf models, and a mean F1 of 0.80 with an open-weight model, over the eight test cases, against 0.61 for the best system of OAEI 2026. The source code of Semantic-Agent is at \href{this https URL}{the GitHub Repository}. 

---
# Looped-RSI: When the Consolidated Whole is Greater Than The Sum of Its parts 

**Authors**: Firas Laakom, Li Nanbo, Piotr Piękos, Yimeng Chen, Yifan Xu, Mateusz Ostaszewski, Wenyi Wang, Jürgen Schmidhuber  

**Link**: [PDF](https://arxiv.org/pdf/2612.47265)  

**Abstract**: Recursive self-improvement (RSI) increasingly relies on branching search over populations of self-modified agents. We identify two structural limitations of this paradigm. First, useful progress can become fragmented across lineages: a population may accumulate complementary discoveries that are not jointly realized by any individual agent. Second, task capability and self-improvement capability are inherited together even though they require different forms of feedback. We introduce \textbf{Looped-RSI}, which augments branching self-improvement with periodic population-level consolidation. Rather than selecting only among existing agents, Looped-RSI reasons over the evidence accumulated across the population to construct a successor, while separately consolidating the improver according to the quality of the descendants it produces. Across several interactive environments, using both Qwen and Gemini models, Looped-RSI produces stronger self-improvement trajectories at comparable or lower total inference cost, reaching up to \textbf{9.9$\times$} higher best scores than HyperAgent. We further show that consolidation can recover substantial progress from populations in which every individual agent receives zero reward, and that the resulting improvers transfer effectively to previously unseen environments. These results suggest that recursive progress need not reside in a single lineage or a single agent state, but can emerge across the search process and be made heritable through consolidation. 

---
# Machine Studying 

**Authors**: Jacob Xiaochen Li, Rick Battle, Omar Khattab  

**Link**: [PDF](https://arxiv.org/pdf/2612.47254)  

**Abstract**: We introduce Machine Studying, a problem in which an AI agent prepares to work in a novel domain using nothing but a raw corpus, and is then tested open-book. Agents can always use inference scaling to turn more compute into higher accuracy, so we define their expertise as how efficiently they convert such compute into accuracy. But how can we measure expertise in a new domain where human experts are not readily available? We leverage three sources of asymmetry (information, structure, and compute) to automatically build StudyBench, an open-book benchmark for measuring expertise across seven code repositories. We then compare simple approaches to studying (reading, memorization, practice, and scaffolding) and find that practice shows the clearest improvement in expertise. Despite that, most of its gains transfer across corpora, suggesting that the agent might largely be learning domain-agnostic open-book skills. Every tested method remains far below the ceiling of StudyBench, leaving Machine Studying an open problem. 

---
# Executable guideline graphs improve large language model decision making in acute myeloid leukaemia 

**Authors**: Shiyao Xie, Ao Jiao, Zhengli Xu, Lijuan Hu, Anran Jia, Shuai Zhen, Chunxiao Guo, Qianrui Fan, Sangyu Li, Lihong Liu, Jian Du, Xiangyu Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.47207)  

**Abstract**: Objective: To evaluate how large language models translate clinical knowledge into case-specific assessments and management recommendations, and whether executable guideline support improves this knowledge-to-action fidelity. Methods: We developed AMLbench, a 165-question guideline-grounded benchmark, and Guideline2Action, an executable guideline tool separating clinical findings, decision rules and actions. Seven large language models were studied under five workflows, including retrieval-augmented generation (RAG) and two Guideline2Action-augmented conditions. Claim-level scoring separated knowledge, clinical assessment, management and safety; stage-wise analyses compared model-derived and expert-annotated inputs, graph outputs and final responses. Results: Across 106 reasoning cases, Guideline2Action-augmented generation achieved 70.6% claim coverage versus 50.2% for unaugmented generation and 60.6% for RAG. Guideline2Action-augmented verification reached 67.7% versus 50.5% with self-verification. Management claims had the lowest coverage (routine cases: 64.2%; complex cases: 38.9%). With expert-annotated inputs, 89.8% of reference claims were covered; model-derived inputs achieved 72.3% criterion-level consistency, and some reference-consistent graph outputs were omitted from final answers. Discussion: Knowledge, assessment and management claims revealed three connected demands in clinical reasoning. Executable guideline support increased coverage across all claim types, while stage-wise analysis revealed different failure modes at the patient-interpretation and tool-integration interfaces. Conclusion: Reliable translation from clinical knowledge to management recommendations requires attention to both tool execution and downstream use of its outputs. These findings warrant evaluation in independent clinical settings. 

---
# Contextual Probability from Semantic Minimality: Exact Information Costs in Decision Making 

**Authors**: Song-Ju Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.47203)  

**Abstract**: How does the requirement of semantic minimality constrain the probabilistic representation of decision systems? We investigate this question using a shared-resource decision model in which different preparation procedures can have identical operational meaning. By combining the relative-score structure of the tug-of-war (TOW) principle for efficient decision-making with generalized noncontextuality and information theory, we derive two exact information-cost functions that quantify how much preparation information a classical representation must retain to reproduce the decision statistics. We show that preserving operational equivalences can force a classical representation to retain information about a preparation axis that is invisible to every permitted readout after sign randomization, and determine exactly how relaxing a measurement equivalence reduces that cost. A reward-driven learning protocol demonstrates how this representational obstruction emerges through adaptation, while a physical realization illustrates the removal of redundant distinctions without altering decision statistics. These findings establish semantic minimality as a quantitative principle for understanding contextual probability and provide a theoretical basis for designing information-efficient systems that integrate multiple contexts within a shared representation. 

---
# Benchmarks, Skills and Workflows: Agentic AI for Materials Simulations 

**Authors**: Guoyuan Liu, Aleksandr Poliukhin, Junfeng Qiao, Nicola Marzari  

**Link**: [PDF](https://arxiv.org/pdf/2612.47202)  

**Abstract**: Artificial intelligence (AI) agents can now autonomously perform tasks of varying complexity, from advanced software engineering tasks to frontier mathematical problems. We assess the capabilities needed in computational condensed-matter physics and materials science, with the goal of predicting material properties from first principles and ultimately launching autonomous materials discovery campaigns. We underscore the need for dedicated benchmarks that test agents' limits in both routine and advanced simulations and introduce one that measures how accurately and efficiently agents calculate electronic band structures and phonon frequencies. To help agents choose simulation parameters and coordinate multiple steps without additional reinforcement learning, we provide domain-specific skills and executable recipes from a conventional workflow engine. We find that agents can already estimate many properties with high accuracy, whereas the efficiency of these calculations still requires improvement for application in frontier materials simulations. 

---
# AnthroVLA: Towards Human-Like Whole-Body Intelligence 

**Authors**: Xuchuan Chen, Zekun Qi, Yintianrun Zhang, Ruixi Yu, Dairu Liu, Luyang Niu, Yuxuan Wan, Weiheng Liu, Zekai Li, Chenghuai Lin, Yingsheng Zhang, Zhuo Cao, He Wang, Li Yi  

**Link**: [PDF](https://arxiv.org/pdf/2612.49157)  

**Abstract**: Humanoid loco-manipulation systems have steadily improved in task success, yet on real robots their motion often remains jerky, pauses between action chunks, and deviates from the planned trajectory during locomotion. Humans, in contrast, show whole-body intelligence (WBI): spatially, they coordinate the whole body to accomplish a task, and temporally, they move smoothly and continuously. We present AnthroVLA, a humanoid loco-manipulation system aimed at human-like WBI. Since a task constrains the body only through hand-object contact and foot placement, its high-level policy, System 1 (S1), predicts only the poses of the wrists and ankles and is pretrained on about 50,000 hours of egocentric human video. Its whole-body tracker, System 0 (S0), is trained once on over 4,000 hours of human motion and generates human-like motion for the rest of the body. Because a walking robot predicts each action chunk in a body frame that keeps moving while the chunk is executed and continued, anchored real-time chunking (A-RTC) executes each chunk in the frame in which it was predicted and transitions to the next without pausing. We show that this requires localization to be consistent between training and deployment, not accurate, so that leg odometry suffices. On a Unitree G1, AnthroVLA completes four loco-manipulation tasks, learned from 200 robot and 1,000 human demonstrations each, with a mean success rate of 82.5% and chains all four in one episode. Its motion is smoother than human teleoperation of the same robot, and A-RTC transitions between chunks as smoothly as within them, whereas common execution schemes jump about ten times more in simulation. 

---
# Threat Protection Configuration for AI-Assisted Programming 

**Authors**: Chao Zhang, Abe Davis  

**Link**: [PDF](https://arxiv.org/pdf/2612.49152)  

**Abstract**: AI coding assistants reduce programming effort, but over-reliance on them can bypass the attention, understanding, and judgment that programmers would otherwise exercise when writing code themselves. A programmer prompting an AI may reasonably want to finish the task at hand with little effort, even when longer-term goals, such as learning and software quality, call for more. Other stakeholders, such as instructors, mentors, and team leads, often share these goals but have little direct control over how the AI is used. We investigate how stakeholders can articulate their concerns as threat models and use them to configure AI coding assistants with protections for those longer-term goals. Through a three-stage design process involving a survey, co-design sessions, and expert interviews, we developed Threat Protection Configurations (TPCs), a framework in which stakeholders define threat models and connect them with interventions and responses. Our design process identified two classes of threats: knowledge threats, which concern what programmers should retain or understand, and implementation threats, which concern software properties that demand human judgment. We operationalized these findings in a toolkit for authoring and testing TPCs. In a first-use study, 12 participants built threat models from their goals, prior problems, workflow boundaries, and ways programmers might circumvent protections. The results suggest that stakeholders can use TPCs to express context-dependent protections, while also revealing deployment challenges around circumvention and privacy. 

---
# Optimizing Differentially Private Inference for Heterogeneous Data Partitions 

**Authors**: M. Amin Rahimian, Marios Papachristou, Yuxin Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.49124)  

**Abstract**: We study hypothesis testing and mean estimation from $N$ observations partitioned across $m$ centers that cannot pool records. Center $i$ privatizes a statistic of its $n_i$ observations under $\varepsilon_i$-differential privacy. For Gaussian mean testing, each center sums bounded transformations of individual observations and adds Laplace noise calibrated to the transformation's range. As the number of independent centers grows with fixed proportions of each $(n_i,\varepsilon_i)$ pair, we maximize local asymptotic power over the transformations and the weights in a weighted-sum test. The optimum clips observations at center-specific thresholds and weights the privatized statistics equally. Each threshold solves Huber's robust-location equation and increases strictly with $n_i\varepsilon_i^2$. For fixed clipping thresholds and two specified Gaussian means, the likelihood-ratio test based on the full vector of releases maximizes finite-sample power. Compressing the vector to a positive-weight sum can strictly reduce power. For a common Bernoulli mean, we derive the minimum worst-case mean-squared error among fixed linear unbiased combinations of Laplace-privatized center means. For fixed $N$, $m$, and a common privacy budget, allocating observations as evenly as possible maximizes this error under record-level adjacency and minimizes it under center-level adjacency. Under record-level adjacency, we establish the minimax mean-squared error rate $(1+\sum_{i=1}^m\min\{n_i,n_i^2\varepsilon_i^2\})^{-1}$ over all estimators and all mechanisms that operate independently across centers and satisfy each center's privacy budget. 

---
# Meta-Rubrics: Learning to Discover Rubrics at Deployment for Efficient Task Adaptation 

**Authors**: Anikait Singh, Chelsea Finn, Aviral Kumar, Rémi Munos  

**Link**: [PDF](https://arxiv.org/pdf/2612.49083)  

**Abstract**: Large language model (LLM) agents are increasingly deployed in open-ended environments where task objectives are under-specified and no task-specific evaluator is available. Reinforcement learning (RL) and inference-time search have driven major gains in verifiable domains such as math and coding, but these gains rely on a verification-generation (VG) gap: checking a solution is easier than producing one. In open-ended tasks, however, this gap cannot be assumed, because a verifier must first infer what constitutes success. This raises a central question: can an agent construct or widen such a gap at deployment time from a small amount of environment interaction and use this gap to aid policy adaptation? We formulate this as a reward discovery setting and propose a framework, Meta-Rubrics, which infers a reward function, represented as a natural-language rubric, which can accurately assign credit to guide policy behavior at deployment time. In this framework, a rubric generator infers task-specific evaluation criteria, and an LLM judge applies these criteria to produce scalar scores and criterion-level feedback for candidate trajectories. The generator and judge are jointly optimized with RL over branched rollouts so that induced scores recover oracle reward orderings on held-out trajectories. At deployment time, this inferred reward can rank candidate responses or supply a signal for lightweight policy optimization with RL. We evaluate Meta-Rubrics on user simulation in Human-LM and curating data for a language model for an unseen task with a fixed fine-tuning budget. In both settings, Meta-Rubrics outperforms the highest non-oracle adaptation approaches such as in-context learning, evolutionary search, and rubric-based fine-tuning baselines. 

---
# How Many Answers Should We Retry: The Limits of Re-optimization after Conformal Calibration 

**Authors**: Beining Xu, Qiang Ma, Jiahao Yuan, Sichen Wang, Chengxi Kuang, Yixin Yang, Zhiyuan Wang, Kaidi Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.49050)  

**Abstract**: Language model services can retry difficult requests with a larger model. Because a retry can spoil a correct answer, the service must decide how far to proceed down a ranked list. Operators often compare spending caps and prices before committing, yet a risk guarantee for each setting can fail after selection. Calibrating a single penalty for all settings protects this comparison but can discourage profitable retries. We introduce Select, a framework that separates conformal calibration from spending. We first calibrate a baseline policy, Surface, on exchangeable batches to control the probability that any recommendation fails to cover its cost or match a fallback that replaces only known errors. Since purchases share outcomes, we can propagate gain bounds to lengths the baseline never chooses. Select maximizes predicted net utility over certified lengths while preserving Surface's joint failure event. We characterize how retaining more calibration records changes the set of valid decisions and derive the exact range of gains on the extra calls. In paired replays of 12,937 prompts across nine datasets, Select raised mean net utility from 1.19 to 2.59 while increasing mean calls from 4.15 to 9.27 at the largest cap and a price of 0.20 correct answers per call. When we checked all caps and prices jointly, both policies offered a failing choice on exactly the same 5\% of batches. 

---
# Asking or Confirming? How People and Simulated Users Answer AI Agents' Clarifying Questions 

**Authors**: Zihan Chen, Di Zhu, Zixuan Li, Lei Nico Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.49042)  

**Abstract**: AI agents built on large language models (LLMs) stop to ask clarifying questions when a request is underspecified. Often the question is a multiple-choice menu. The agent writes the options itself, usually puts its favourite first, and may mark it as recommended. So is the agent asking or confirming? We study the answers to 21,289 such questions that agents put to more than 3,000 people in two public logs, SWE-chat and Agent Arena. Developers working with coding agents take the agent's first option in 59% of the questions. They answer something else in 31% and leave 10% open. For general users, the three shares are 33%, 46% and 21%. We then give a sample of the same questions to LLM-based user simulators. People often leave the menu: they type their own answer or give none. Developers do so in 17% of the sampled questions and general users in 34%. Three Claude models acting as the user do so in at most 4%, even when told how often people do. This accounts for most of their surplus of first options. Once on the menu, Claude Opus 5.6 takes the first option about as often as people. The assistant bias of simulated users looks like siding with the agent, but it is mostly a user who never walks away. Asked for probabilities instead of an answer, Opus predicts which option a person will take better than fixed answer rates do. When an agent asks several questions at once, people mostly leave or keep the menu for all of them. A user simulator should therefore decide about the menu first, mostly once for all questions asked together, and only then choose options. The probabilities also rank an agent's interruptions by how likely a different answer is. Skipping the lowest-ranked quarter keeps 91% (developers) and 85% (general users) of those with a different answer. Evaluations with simulated users should report two baselines that need no model: the first-option rule and fixed answer rates. 

---
# Doubt Where Doubt Is Due: Metacognitive AI and the Use of Peer Information in Collective Decisions 

**Authors**: Xiang Cheng, Eaman Jahani, Siva Viswanathan  

**Link**: [PDF](https://arxiv.org/pdf/2612.49032)  

**Abstract**: Organizations often make their consequential decisions collectively. However, groups often fail to realize the potential of their members' knowledge. One reason is the misalignment between members' competence and confidence in their answers. Prior research shows that an AI can improve collective decisions by giving a recommendation to a group. Less is known about settings where the members do not want a recommendation from an AI or the AI cannot give a reliable one. We study an AI that questions a member's reasoning without giving a recommendation, referred to as metacognitive AI. In a preregistered experiment, participants solve a judgment task with a known correct answer, are randomly assigned to converse with a metacognitive AI or to answer a fixed set of templated questions, and review two peers' answers before submitting their final answer. We find that the metacognitive AI leads participants to doubt where doubt is due: relative to the templated questions, it lowers confidence among participants whose initial answer is incorrect, but we detect no such effect among those whose initial answer is correct. Participants with an incorrect initial answer who converse with the AI also become better at evaluating their peers' answers and detecting incorrect rationales: when one peer is correct and the other is not, they find the incorrect peer's rationale less convincing and adopt the correct peer's answer more often. The AI improves the accuracy of their final decisions when the peer signals are not too strong. Practically, our findings suggest that organizations can embed a metacognitive AI in collective decision processes to help members make better use of one another's knowledge. 

---
# LOOM: A General-Purpose Data System Design for Pushing Verifiable Environments to the Capability Frontier 

**Authors**: Weijun Zeng, Jiani Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.48987)  

**Abstract**: Agents increasingly handle end-to-end engineering tasks across model development, from data preparation and environment setup to training and evaluation. What agents can learn from execution feedback depends on what we can verify. Existing verifiable data pipelines couple an environment, task generator, and grader to one capability or benchmark, limiting reuse, while mining only historical records narrows the tasks derivable from real environments. Expanding verifiable capabilities is therefore central to agent training data.
We present LOOM, a general-purpose data system for verifiable tasks that decouples execution environments, synthesis steps, and task definitions so agents can build environments, generate tasks, and verify them at scale. The environment pipeline turns each GitHub repository into a Super Docker image restoring multiple revisions; once validated offline, one image supports many tasks. All task types share one synthesis and verification process. Agents encode a target capability or benchmark in a versioned evaluation adapter specifying the deliverable, verification conditions, and quality requirements. Existing adapters scan new repositories for tasks, and adding a capability requires only a new adapter.
We instantiate LOOM for repository-level software engineering with ten adapters, including bug repair, feature development, refactoring, dependency migration, and test engineering. Across 1,000 paired repositories, Super Docker raised 24-month continuous offline build coverage from 32.0% to 82.1% over latest-commit images. We delivered 1,284 verifiable tasks from 358 repositories across nine languages at an estimated DeepSeek V4.1 Flash API cost of USD 0.067 per repository recipe and USD 1.51 per task (USD 1.57 with solver trials), and designed LoomBench, a multilingual benchmark holding out repository families across all ten capabilities. 

---
# When a Second Look Helps Tool-Using Agents: Timing and Information in Pre-Execution Checks 

**Authors**: Yiming Liu, Ziyue Zhang, Kepeng Zhou, Xin Yu, Chongle Pan, Jie Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.48948)  

**Abstract**: Tool-using agents often take a second look at a proposed action before it executes, but end-to-end evaluations do not show when this check helps or what it should show. We separate the two questions in controlled experiments with five open-weight models on the Berkeley Function Calling Leaderboard (BFCL) and $\tau$-bench, randomizing when a look happens and varying what it shows. A look helps before the first error and far less after it, but finding the wrong calls is not enough. On BFCL, a look that adds no information at exactly those calls raises task success by 3 points, whereas replacing them with correct ones raises it by 39. When the environment would reject a call, showing its error message in advance helps, but when a wrong call would run without error, none of the deployable cues we tested helps reliably across models. A check built from these findings raises Qwen3-8B's BFCL success from 18.1% to 39.3%. Without any modification, the same check also raises the official score on ToolSandbox and on two of the three $\tau^2$-bench domains, although the gain on retail is not reliable. This suggests that tools should explain their rejections and allow trial runs, and that checks should be judged by where they look and what they show. 

---
# Learning What to Keep: Online Semantic Retention for Long-Horizon LLM Contexts 

**Authors**: William Watson, Nicole Cho  

**Link**: [PDF](https://arxiv.org/pdf/2612.48925)  

**Abstract**: Long-horizon LLM agents continually accumulate interaction history, but active context is finite: to continue operating, agents must decide what information to retain as context is compacted, before knowing what future tasks will need. We study this decision as bounded online semantic retention, in which each arriving memory must be rejected or admitted by evicting an incumbent under a fixed budget B. We introduce SAVOR, a Slate-Aware Valuation for Online Retention policy that jointly scores all B+1 potential removals. After a conversation trajectory ends, one-step hindsight judges each removal by how many future tasks the remaining memory can still support, yielding pairwise supervision while keeping inference causal. Across LoCoMo, PersonaMem-v2, and PerLTQA, the best fixed heuristic changes with the stream, and no fixed rule is reliable across all three. Trained jointly, SAVOR closes 37.8%, 39.3%, and 59.4% of the random-to-oracle gap on test trajectories, respectively, outperforming the best heuristic by 19.3, 1.6, and 23.2 points and the best Gemini rater by 14.1, 2.9, and 79.6 points. SAVOR gatekeeps when most arrivals are noise and curates when nearly every memory is evidence, while deciding in 8-12 ms on CPU. 

---
# City-Mesh3R-v2: Efficient and High-Quality City-Scale 3D Mesh Reconstruction 

**Authors**: Sourav Ghosh, Sayan Paul, Soumyadip Maity, Siddharth Katageri, Sanjana Sinha  

**Link**: [PDF](https://arxiv.org/pdf/2612.48892)  

**Abstract**: High-fidelity, simulation-ready city-scale 3D mesh reconstruction from multi-view RGB images remains an open challenge due to the scale and geometric complexity of recovering fine-grained urban surfaces solely from 2D image cues. Existing scalable approaches typically adopt hierarchical pipelines based on scene partitioning, per-partition Gaussian or mesh reconstruction, and subsequent global geometry merging. However, these methods often produce irregular mesh surfaces and structural distortions that limit their suitability for downstream simulation applications. In this paper, we propose a novel mesh optimization framework based on a three-stage hybrid optimization strategy that jointly improves convergence, geometric fidelity, and surface regularity while preserving fine-grained urban details. We further introduce a detail-aware surface regularization loss that suppresses local mesh artifacts, including noise and geometric distortions. City-Mesh3R-v2 also enhances the scalability of city-scale reconstruction through boundary-aware partition optimization, which stabilizes mesh refinement. Experiments on large-scale urban reconstruction benchmarks demonstrate that City-Mesh3R-v2 achieves higher geometric accuracy and superior mesh quality than the compared state-of-the-art city-scale reconstruction methods. The proposed frozen boundary support band enables up to a 3$\times$ speedup in mesh refinement relative to City-Mesh3R, while the complete pipeline achieves the lowest average end-to-end runtime to reconstruct the mesh surface from the sparse SFM, among the evaluated methods. These results highlight the effectiveness of City-Mesh3R-v2 for scalable, efficient, and simulation-ready city-scale 3D mesh reconstruction. 

---
# Between Randomness and Meaning - Random projections are better than Self-Supervised Pretraining more often than you think 

**Authors**: Arina Bazukina, Shirokikh Polina, Georgy Mamarin, Egor Surkov, Andrey Savochkin, Aleksei Shestov, Egor Shvetsov  

**Link**: [PDF](https://arxiv.org/pdf/2612.48837)  

**Abstract**: We demonstrate that randomly initialized encoders can outperform self-supervised pretrained models across five data domains, spanning vision, language, tabular data, time series, and event sequences. The extent to which self-supervised learning (SSL) improves downstream performance depends on the task, encoder architecture, and pretraining objective. Even when pretraining is beneficial, the gains are often modest. We further investigate what makes random representations competitive, examining the roles of feature dimensionality, task complexity, and architectural design. We find that random features are particularly competitive in classification tasks with few classes. However, their limitations become apparent when prediction requires capturing relationships within or between inputs, as illustrated by grammatical acceptability judgments and natural language inference. We also find that skip connections can substantially improve downstream performance at initialization. Controlled experiments further demonstrate how SSL can reduce the accessibility of task-relevant features and how skip connections can mitigate this effect. Finally, we show that neither SSL loss nor effective rank reliably identifies the best checkpoint for downstream tasks. Taken together, our findings suggest that the search for the best representation should begin at epoch zero. 

---
# Self-evolving AI agents acquire and transfer experimental know-how 

**Authors**: Kailu Zhou, Abdur-Raheem Al-Hallak, Logan Sundaram, Ruhi Yusuf, Jianyao Gu, James Hu, Shawn Chen, Yulong Dong, Zheshen Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.48797)  

**Abstract**: Scientific discovery hinges on scientific knowledge and on experimental know-how, the practical judgment that makes apparatus deliver a result. Know-how is largely tacit and travels with people, so it accumulates slowly and spreads poorly. Artificial-intelligence agents now run experiments and retain guidance or experience across sessions, but it has yet to be shown that know-how acquired through their own physical investigations can be transferred to other agents to advance experimental research. Here we demonstrate eSPIRIT, a framework in which agents acquire, refine, and share both forms of expertise through a closed loop of modeling, experimentation, and self-evolution. Collaborating agents consolidate their know-how (lessons, tool coordination, and workflows) and data into a shared memory, which improved their performance on two physical platforms. On a quantum optical receiver, agents that restructured the decision logic matched the best machine-learned design with one-third of the hardware resources. Agents that inherited memory from a six-state task learned faster on an eight-state task, reaching the same error in less than half the time taken by agents without it. Measured on the hardware, a receiver designed with the learned workflow had an error 29% below that of the best conventional design and is, to our knowledge, the first experimental eight-state quadrature-amplitude receiver to surpass the standard quantum limit. On a coupled-ring photonic chip, agents starting from one human demonstration steered a Kerr comb through Turing-roll states to a soliton. With this memory, extended by a few runs on a second chip, agents also reached a soliton there, whereas agents without memory did not within an hour. These results establish that agents can make experimental know-how cumulative and transferable, a capability that has so far rested with human researchers. 

---
# Revisiting Laplacian Position Encodings for Node Classification with Graph Transformers 

**Authors**: Vinam Arora, Divyansha Lachi, Shivashriganesh P. Mahato, Zihao Chen, Mehdi Azabou, Eva L. Dyer  

**Link**: [PDF](https://arxiv.org/pdf/2612.48782)  

**Abstract**: Graph transformers have emerged as powerful tools for modeling complex graph-structured data, offering the ability to capture long-range dependencies beyond the graph adjacency. Yet their performance on node classification often lags behind message passing and spectral graph networks. Unlike these methods, graph transformers require additional mechanisms to inject structural information. In this work, we focus on Laplacian position encodings, which use a subset of eigenvectors of the graph Laplacian to act as node-level position encodings. Most existing approaches truncate the spectrum to a few of the lowest-frequency eigenvectors, and the question of which eigenvectors to use has received little attention. We show that, for the task of node classification, it is possible to exploit a much broader spectrum of eigenvectors and achieve significant gains. Building on this, we introduce Energy Spectral Density, a principled metric that identifies which bands of the graph spectrum carry information useful for classification. Guided by this metric, we propose Broaden the Spectrum (BTS), a streamlined method for selecting and utilizing a well-chosen subset of Laplacian eigenvectors. Our results show that BTS improves three graph transformer backbones on a wide range of node classification benchmarks, elevating even vanilla transformers to be competitive with recent models. Overall, our findings highlight eigenvector selection in Laplacian position encodings as a key, and largely untapped, avenue for improving graph transformers on node classification. 

---
# Bridging Wings, Legs, and Fins: A Transformation-Free Drone for Spatial Intelligence 

**Authors**: Michael Qian Vergnolle, Yunyue Wei, Jinhao Xu, Wanying Cao, Meili Vergnolle, Yanan Sui  

**Link**: [PDF](https://arxiv.org/pdf/2612.48680)  

**Abstract**: Flight opens three-dimensional space to drones, yet the surfaces and media they encounter offer possibilities that flight alone cannot fully exploit. A central challenge in aerial multimodal robotics is to combine the functions of wings, legs, and fins without the added mass of separate locomotion mechanisms or the delays of morphological reconfiguration. In nature, agile flying insects such as fruit flies repurpose the same structures as they transition between flight and walking. Here we extend this principle to build MetaDrone, which can fly, walk, and swim without changing its morphology. We developed a learning-based multiphysics design framework to unify these seemingly disparate functions within the meta-net, an anisotropic three-dimensional lattice. The multifunctional meta-net design enables MetaDrone to to achieve multimodal locomotion with just five actuators driving one rotor and four meta-nets. By redirecting rotor downwash, the meta-nets provide full three-axis attitude control for stable single-rotor flight. When rotated continuously, they enable omnidirectional walking on land and paddling in water. In real-world experiments, MetaDrone demonstrates versatile spatial capabilities by traversing loose sand and low shrubs, taking off directly from both land and water, and interact with objects through either leg pushing or airflow. This work links embodied design to spatial intelligence through a single morphology that changes function without changing form, unlocking seamless transitions between air, land, and water. Project page: this https URL. 

---
# ICLDuo: Dual-System Robotic In-Context Learning via Human-to-Robot Video Translation 

**Authors**: Ziyu Wei, Ziqin Wang, Liyao Wang, Yulu Gao, Bo Wang, Zhigang Li, Si Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.48670)  

**Abstract**: Recently, human demonstration videos have gained attention in robot learning for their ability to capture hand-object interactions at scale. A promising application is robotic in-context learning, where videos provide richer task specifications than language alone. However, end-to-end policies often require costly human-robot video pairs with action labels, while agent-based systems can lose motion detail when converting demonstrations into text or action plans. We introduce ICLDuo, a dual-system framework for robotic in-context learning that comprises two modules. Given the robot's initial observation, ICLDuo-Brain translates a human demonstration into a scene-aligned robot reference video, while ICLDuo-Act uses this reference and live observations to jointly predict future frames and action chunks. Separating video translation from action prediction allows Brain to learn from human-robot video pairs and Act from robot video-action trajectories. We also introduce SceneDuo, a dataset with multiple tasks sharing the same initial scene, to encourage demonstration following. On seven unseen RoboTwin tasks, ICLDuo achieves $60.05\%$ mean success, exceeding the strongest baseline by $13.10$ percentage points. On three real-world tasks evaluating grounding, trajectory understanding, and instruction following, it improves success over the strongest baseline by $40.0$, $10.0$, and $33.3$ percentage points, respectively. Ablations show complementary pretraining gains and benefits of robot-video conditioning over text and direct human-video inputs. 

---
# What Goes Unsaid Before RL Remains Unsaid After RL: Verbalization Priors Drive Chain-of-Thought Omissions 

**Authors**: Yoav Gur-Arieh, Ana Marasović, Aaron Mueller, Mor Geva  

**Link**: [PDF](https://arxiv.org/pdf/2612.48528)  

**Abstract**: Chains of thought (CoTs) are widely used to monitor language models for undesirable behavior, yet they can omit critical behaviors the model executes latently. So far, such omissions have only been shown in settings detached from realistic deployment, with contrived rewards, simplistic tasks, or explicit instructions to hide misbehavior. We show that in settings free from these limitations, models learn to perform complex misbehaviors that they rarely verbalize (9%) and monitors rarely catch (at most 21.7% on average). Next, we study why models omit misbehaviors, even without any pressure to do so. Across 684 RL training runs, we find that whether models verbalize learned behaviors is governed by their verbalization prior, namely their likelihood of verbalizing those behaviors before training. Behaviors that are a priori undesirable or unfamiliar, such as discrimination or reward hacking, are therefore the least likely to be verbalized once learned. We further show, theoretically and empirically, that KL regularization enforces this effect. Finally, we demonstrate that safety alignment can lower the verbalization prior of the very behaviors it targets, making them 83% less likely to be verbalized if they later emerge, incurring a monitorability tax. 

---
# Task-Bound, Claim-Rich Authentication for Agent-to-Agent Communication 

**Authors**: Debora Comparin, Yonatan Arguello, Paul Sydney Orozco, Ward Duchamps, Viswanath S Chirravuri, Mike Smith, Antoine Larmanjat  

**Link**: [PDF](https://arxiv.org/pdf/2612.48473)  

**Abstract**: Autonomous AI agents increasingly act as independent principals, invoking tools and delegating tasks to other agents without a human confirming each step. Before an agent acts on another's request, it must establish who is calling. In the A2A protocol, an Agent Server may need to demand further proof of identity in the middle of a long-running task, possibly while the Agent Client is offline, and may need rich, context-dependent claims about its caller. We capture these needs as three requirements: step-up authentication, asynchronous long-running tasks, and a rich set of identity and context claims. We assess the OAuth 2.0 Client Credentials grant that A2A supports today, with its registration variants, and the emerging alternatives HTTP Message Signatures, x401 and AAuth, and find that none meets all three. We propose an in-protocol, task-bound, claim-rich Agent Client authentication mechanism for A2A in which the Agent Server issues an identity challenge and the Agent Client answers with a holder-bound Verifiable Presentation, both carried inside the A2A messages and bound to the task, with no runtime dependency on a third-party authorization server. It meets all three requirements. A security analysis, with six properties verified in ProVerif for an unbounded number of sessions, shows that the authentication exchange remains secure against an attacker that fully controls the agent's reasoning model (its LLM): the proof is produced only by a deterministic signing component whose private key the LLM never holds, and the Agent Server processes the task only after authentication has completed. The analysis also identifies one weakness, a takeover of the task session when a presentation leaks before use, and shows that binding the presentation to the TLS channel removes it. A reference implementation and its test suite demonstrate the mechanism over A2A. 

---
# Adaptive Random Forests from Online Learning and Testing by Betting 

**Authors**: Salim I. Amoukou, Saumitra Mishra, Manuela Veloso  

**Link**: [PDF](https://arxiv.org/pdf/2612.48424)  

**Abstract**: Online tree ensembles, notably Adaptive Random Forests (ARF), are standard for learning from non-stationary streams, yet key design choices remain largely heuristic. We revisit ARF from an online learning perspective and show that its design reduces to two questions: how to aggregate an evolving pool of trees, and how to renew that pool. For aggregation, we weight trees with an algorithm that has a dynamic regret guarantee, bounding the ensemble's loss relative to the best time-varying mixture of tree losses in hindsight. For pool updates, we replace detector-driven resets with a multiscale schedule: trees receive different base lifetimes, and challengers are introduced ahead of each tree's renewal deadline. Challengers train alongside incumbents, and anytime-valid tests on their paired losses determine promotion. We show that false promotions are controlled across all comparisons, that, with high probability, a challenger with a persistent advantage is promoted within a bounded delay if tested long enough, and that, under explicit coverage and quality conditions, the ensemble's loss stays close to that of an oracle that restarts learning at every change point. On 33 real-world streams, our Online Random Forest (ORF) reduces aggregate loss relative to native ARF by 32.8% in classification and 26.3% in regression. The same reweighting lowers streaming gradient boosting's aggregate loss, extending the approach beyond bagging. 

---
# From Pretrained LLMs to Industrial Generative Retrieval: Adaptation, Personalization, and Efficiency 

**Authors**: Zida Liang, Shuhang Chen, Wencai Ye, Chaoyi Wang, Wenbin Luo, Wenjin Wu, Peng Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.48404)  

**Abstract**: Pretrained large language models (LLMs) offer new opportunities for industrial generative retrieval by generating semantic identifiers (SIDs) directly from user context. However, adapting them to production systems presents three challenges: acquiring domain knowledge and recommendation capabilities while preserving general-purpose abilities, effectively leveraging long textual user profiles under limited input budgets, and supporting high-throughput candidate generation.
To address these challenges, we propose KAD, a unified LLM-based framework for industrial generative retrieval. First, WideTuning expands pretrained feed-forward networks with trainable channels to provide additional adaptation capacity. Combined with multi-task continued pretraining and retrieval supervised fine-tuning, it supports SID grounding, domain knowledge acquisition, and personalized retrieval while aiming to limit degradation of pretrained capabilities. Second, we compress long global user profiles into a small set of soft tokens and introduce InterGate, a lightweight interaction-driven gating mechanism that dynamically weights each soft token through intermediate-layer residual fusion. Third, GRBeam enables efficient wide-beam SID generation for hybrid-attention LLMs by exploiting stateless suffix replay to reduce decoding-state memory overhead.
An online A/B test on Kuaishou shows that KAD increases revenue by 2.23% in e-commerce advertising scenarios. KAD is now deployed across these scenarios on the Kuaishou App, serving over 400 million users daily. Project page: this https URL. 

---
# Continual In-Domain Pre-training of Transformers to solve domain-specific NLP Tasks 

**Authors**: Abhilash Nandy  

**Link**: [PDF](https://arxiv.org/pdf/2612.48396)  

**Abstract**: In this thesis, we hypothesize that optimal performance on domain-specific NLP tasks requires tailored domain-adaptation techniques rather than simple fine-tuning. While standard domain adaptation addresses domain shift, it falls short in Customer Support, Scientific Papers, and Law due to scarce annotated data and the need for structured domain knowledge. This thesis develops novel in-domain pre-training techniques for these settings.
First, we build EMQAP, an automated question answering system for E-Manuals (technical manuals) handling non-contiguous multi-section answers and hierarchical dependencies. We pre-train RoBERTa on over 300,000 curated E-Manuals and propose a multi-task framework jointly performing section retrieval and answer extraction. Evaluated on expert-annotated QA datasets and real consumer queries, EMQAP achieves substantial gains over baselines.
Second, we improve procedural text understanding using step-order supervision (Permutation Classification, Skip-Clip, and Embedding Regression) and ClMsm, a multi-task framework combining hard-triplet contrastive learning on metadata with masked step modeling. On NPN-Cooking, ARA, and ProPara, our methods outperform baselines and LLMs on entity tracking and action alignment.
Third, we introduce FastDoc, replacing local MLM/NSP objectives with document-level similarity and hierarchical classification using domain metadata and taxonomies. Its hierarchical encoder (frozen sBERT/sRoBERTa below BERT/RoBERTa) enables longer contexts and matches or outperforms baselines across customer support QA, scientific papers, and legal contracts with atleast 500x lower compute, while generalizing across model sizes and resisting catastrophic forgetting. 

---
# InterChartQA: Benchmarking Multimodal Large Language Models for Interaction-Driven Chart Analysis 

**Authors**: Wenjia Hua, Shiqiang Hong, Jiaping Li, Qianxi Xu, Haozhe Feng, Danqing Huang, Biao Zhu, Fan Lei, Yuxin Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.48365)  

**Abstract**: Interaction enables analysts to acquire evidence from changing chart states. Evaluating whether multimodal large language models (MLLMs) can do the same requires executable charts, exact reference answers, and control over the initial view and the interaction pathway. We introduce InterChartQA, a benchmark framework for interaction-driven chart analysis that meets these requirements by generating data, executable charts, and grounded questions from a single specification. A construction pipeline, guided by a four-dimensional design space of chart types, interaction actions, interaction intents, and question types, turns human-reviewed specifications into a released dataset of 4,908 Items with computed reference answers. An evaluation protocol compares structured tool calling and coordinate-based mouse simulation under paired full-view and restricted-view initial states. Across six MLLMs, overall accuracy remains below half, structured tool calling consistently outperforms mouse simulation, and restricted-view initial states lower accuracy in every setting. These results inform the design of visualization agents. 

---
# Debiasing Text Representations with Modular Latent-Space Operations 

**Authors**: Leonhard Kestel, Philip Boustani, Ludwig Bothmann, Christoph Kern  

**Link**: [PDF](https://arxiv.org/pdf/2612.48342)  

**Abstract**: Many pre-processing techniques for structured data carry conceptual meaning: they mitigate bias, preserve privacy, or estimate how an observation would look if one of its variables were changed. For text, images, or audio, such operations are hard to apply, because the relevant concepts are only implicitly present in the input and entangled with each other. We propose \emph{modular latent-space operations} (MLOs), a pipeline that translates debiasing operations defined on structured data into the latent space of a pre-trained encoder for unstructured data. The MLO pipeline consists of the \emph{reader} that first infers a structured state from a latent representation, second a user-defined \emph{operator}, which transforms this state, and third the \emph{renderer} that writes the transformed state back into the latent representation. The conceptual pre-processing thus entirely resides in an explicit operation that can be exchanged without retraining the encoder, the downstream model, or any module of the pipeline. While MLOs are agnostic to the data modality, we illustrate the pipeline on the task of counterfactual fairness in text-based algorithmic hiring. We study two renderer families, \emph{minimal edits} and \emph{constant-noise edits}, in a controlled simulation study, which separates the errors of reading, operating, and rendering. The data is sampled from a known structural causal model and incorporates LLM-generated CVs with ground-truth counterfactuals as a test target. Our results indicate that several renderer implementations generate realistic counterfactual representations that faithfully reproduce the target state, preserve unobserved features, and lead to fairer predictions. 

---
# Shield-in-the-Loop Training of LLM Agents: Learning the Rules or Leaning on the Shield? 

**Authors**: Igor Buzhinsky  

**Link**: [PDF](https://arxiv.org/pdf/2612.48328)  

**Abstract**: Tool-using LLM agents must follow procedures, such as verifying a customer before a refund. A runtime shield compiled from temporal-logic rules can block a rule-breaking call and tell the agent why. When it is active in training, no rule-breaking call runs. But do agents then learn the rules, which would add a second layer of defense, or lean on the shield? We train with GRPO under the shield, remove it at test, and measure the gap: how much joint success (task solved, no rule broken) is lost. On a synthetic order desk (Qwen3-1.7B, six seeds), agents trained with free blocks (no cost for a blocked call) had a gap in every seed, 0.38 on average (untrained model: 0.29). Two changes gave smaller gaps. The first, our main result, reuses the logs: we fine-tune on the joint-success episodes of the free-block run. With the blocked calls cut out of these episodes instead of kept in the context, the gap was smaller in every seed, 0.09 against 0.26 on average, and mean joint success without the shield was 0.82 against 0.60. With the second, a cost for each blocked call, the gap was on average about two-thirds smaller than the 0.38. On $\tau^2$-bench telecom (Qwen3-4B), cutting gave a smaller gap in each of three seeds, by 0.12 on average (mostly from 9 of 40 test tasks), and mean joint success without the shield of 0.84 against 0.72. The cost result was less clear there: it rested on one seed of three, and the cost did not teach one rule. Our results suggest testing shield-trained agents with the shield off, and cutting the blocked calls out of joint-success shielded episodes before fine-tuning. Code: this https URL. 

---
# Learning from Failures: Verified Edit Distillation for Diffusion Language Models 

**Authors**: Sungho Bae, Hyunwoo Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.48324)  

**Abstract**: Post-training of diffusion language models usually trains the model to reconstruct a complete correct response. Learning from a correction of the model's own failed output is harder, because the correction usually differs from the failure in length. Standard masked SFT supervises tokens at fixed positions, so it must treat the correction as a whole new response and cannot express which tokens to keep and which to change. We propose Verified Edit Distillation (VEDI), a post-training method that uses execution-verified teacher repairs of the model's own failed programs. VEDI aligns each failure with its repair, accounting for insertions and deletions, and trains one backbone to predict where to edit and to reconstruct only the edited region. Inference uses the original sampler, with no teacher or repair stage. We evaluate VEDI on four diffusion language models, two variable-length (FlexMDM 8B, DreamOn 7B) and two fixed-length (Dream-Coder 7B, DiffuCoder 7B). On the variable-length models, VEDI improves over Base on all five benchmarks, by up to 12.7 HumanEval+ points. Trained on the same failures and repairs, VEDI exceeds full-rewrite SFT by 6.3 and 5.0 HumanEval+ points, respectively, and matches or exceeds it on MBPP+. On the fixed-length models, VEDI is again the best trained method on all five benchmarks. Controlled comparisons indicate that the gain depends on a real student failure, an edit target written for that failure, and edit-location supervision that reaches the shared backbone. Code is available at this https URL. 

---
# AVeG: Agentic Generation of Verifiable and Task-Aware Simulation Environments for Embodied AI 

**Authors**: Rongkang Chen, Yuchen Kang, Lei Yi  

**Link**: [PDF](https://arxiv.org/pdf/2612.48312)  

**Abstract**: 3D simulation environments are essential infrastructure for embodied AI, where rapid iteration demands generating environments at scale. Yet expanding coverage across diverse inputs, multi-room layouts, and long-tail domains often breaks prompt fidelity, functional organization, or task feasibility. We present AVeG, an agentic framework for verifiable and task-aware environment generation whose quality and feasibility judgments rest on explicit criteria, recorded check results, and traceable evidence. Its stage-aware generator extracts traceable requirements and reference visual cues into a Functional Scene Program, guiding decisions across eight construction hooks while layouts remain adjustable, from single rooms to multi-story buildings. Building on this generator, scene families vary layout, object, appearance, and difficulty factors under shared task invariants, rebinding and revalidating every variant. A generator-independent evaluator integrates geometric rules, multi-view visual-semantic assessment, and task-geometry checks for AVeG and external scenes, while a semi-automatic Miner converts recurring findings into human-reviewed Scene Skills. Across 28 ordinary and long-tail prompts, AVeG without Skills surpasses adapted SAGE and SceneSmith baselines on all three layers; on nine held-out prompts in three specialized domains, structured Skills exceed delayed textual guidance by 32.6 visual-semantic points. The evaluator detects 39/45 controlled defects and reaches 84.0% pairwise agreement with human majority preferences. Across 72 family members (6 bases, 66 variants), rebinding lifts valid bindings from 53/66 to 66/66 variants; on the 39 seat-approach scenes, simulated G1 navigation success declines monotonically with planned difficulty (73.8% to 38.5% under local navigation; 35.4% to 7.7% under walking and turning). 

---
# Segment-Level Reward Optimization for Temporally Grounded and Fine-Grained Video Descriptions 

**Authors**: Awais Rauf, Ahmed Hasssan, Gabriel Weisz, Gregory Slabaugh  

**Link**: [PDF](https://arxiv.org/pdf/2612.48287)  

**Abstract**: As large language models (LLMs) based agents increasingly serve as interfaces for retrieving and reasoning over multimodal information, structured video descriptions offer an efficient textual representation of video content. Existing approaches to dense video captioning primarily rely on supervised fine-tuning (SFT) with curated instruction-response data, which is costly to scale and can limit generalization by optimizing against fixed annotations. Reinforcement learning (RL) offers an alternative through reward-based optimization, but recent advances in video understanding have largely focused on query-specific objectives. Unlike query-specific tasks, generating open-ended descriptions requires identifying distinct events amid complex spatiotemporal dynamics, preserving fine-grained visual details from redundant video content, and avoiding repetition and degeneration during long-form generation. To address these challenges, we propose SegDetail, a decoupled reinforcement learning framework that combines sparse temporal supervision with segment-level visual feedback to improve the generation of event-driven video descriptions. To this end, we introduce three complementary rewards for evaluating generated descriptions: a temporal localization reward that leverages sparse grounding annotations to encourage accurate event boundaries, a teacher-based segment-level reward that uses privileged visual information and token-constrained scoring to assess fine-grained details, and a binary degeneration reward that penalizes repetition and structural violations. Extensive experiments across five temporal grounding benchmarks demonstrate that our method generates more informative and temporally grounded descriptions, improving description-based localization performance over the base model by 17.6, 9.1, and 4.7 percentage points in R1@0.3 on QVHighlights, Charades-STA, and TVGBench, respectively. 

---
# ShotAlign: Improving Prompt Format Robustness with Activation Steering 

**Authors**: Branislav Pecher, Jan Cegin, Robert Belanec, Simon Ostermann  

**Link**: [PDF](https://arxiv.org/pdf/2612.48282)  

**Abstract**: Changing only the format of a prompt, such as its casing, separators or option layout, can change the accuracy of a large language model (LLM) by tens of points, even when the instruction itself stays the same. Few-shot demonstrations remove most of this spread, but at a cost of multiple demonstrations in every prompt and inference call. We propose ShotAlign, a training-free method that adds one steering vector per format to the model's hidden states at inference time, moving the hidden state of a zero-shot prompt to the few-shot state of its template. It needs only a few demonstrations and labelled questions per format, and answers each query with a single zero-shot forward pass. Across 8 open models and 10 datasets, ShotAlign cuts the median spread between the best and worst formats from 17.4 to 3.9 points on multiple-choice question answering (MCQA) and from 16.0 to 7.2 on classification, and beats calibration and steering baselines in most model-dataset combinations, at less than twice the zero-shot cost. Although the few-shot prompt still adds more accuracy, ShotAlign gives most of few-shot robustness without paying for the demonstrations in every prompt. 

---
# CodeDrive: An Agentic Code World Model for Autonomous Driving 

**Authors**: Zengmao Wang, Wei Gao, Shuhan Sheng, Kaicheng Zhang, Run Wang, Qian Zhang, Guoli Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.48247)  

**Abstract**: Autonomous driving simulation requires changing the camera viewpoint or scene layout within a recorded driving scenario and generating realistic videos consistent with those interventions. Existing generative world models often lack a directly editable 3D world state, making it difficult to preserve spatial relationships as the viewpoint changes. Conventional 3D simulators support precise editing, but building realistic road scenes is costly. We introduce CodeDrive, an editable driving world model that decouples 3D world representation from pixel rendering. Executable scene code describes the positions, shapes, and motion of objects, while a generative model synthesizes their appearance. This division removes the need to recover photorealistic detail during reconstruction. A multimodal large language model extracts semantic observations from real driving logs. We use projection errors across views to select views for further inspection, collect additional observations, and refine the 3D layout. By explicitly editing the scene code, we construct counterfactual world states with different object layouts, motion trajectories, and viewpoints. These states provide structural conditions that guide a generative world renderer in synthesizing realistic driving videos consistent with the interventions. Across two driving datasets, CodeDrive reconstructs scenes more accurately and uses fewer tokens than direct layout editing by the same multimodal model. Fine-tuned solely on public data, CodeDrive achieves the lowest FVD-16 among the methods evaluated across both 6-second and 10-second evaluations on nuScenes. We will release our code, model weights, and data. Our project page is available at this https URL. 

---
# vCRIS: Cross-Layer Residual Signals for Runtime Safety Control in Large Language Models 

**Authors**: Junfeng Zhao, Yifan Dou, Yuan Li, Lei Zheng, Jialai Wang, Chenglong Li, Charles Zhang, Wenyu Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.48215)  

**Abstract**: Runtime defenses for large language models (LLMs) typically inspect inputs before execution or outputs after decoding, leaving the prefill-to-decode boundary underused. We present vCRIS, a runtime safety control framework that uses existing target-model states at this boundary to make request-specific decisions. vCRIS derives a lightweight risk signal from model-specific cross-layer representation changes and maps it to ALLOW, ESCALATE, or BLOCK actions. This enables direct decoding of low-risk requests, external adjudication of uncertain requests, and pre-generation blocking of high-risk requests. Across six target models from four model families, cross-layer representations provide strong development-stage discrimination, while frozen evaluation shows architecture-dependent transfer and no uniform advantage over single-layer baselines. A frozen Qwen2.5-7B configuration achieves 0.9251 AUROC on a fresh 1,000-example confirmation set and 0.9139 AUROC on XSTest. On an independent 400-request end-to-end set, three-way routing reduces unsafe compliance to 2.0% at the cost of increased benign rejection. Selective two-way routing reduces guard invocation from 100% to 72.75% while preserving comparable observed unsafe-compliance behavior with no increase in benign rejection. In a separate test (128 requests, 50% harmful, concurrency 16), instrumentation lowers throughput by 3.6%. Three-way routing blocks 48.44% directly and raises throughput by 57.7% over always-on guarding. Under hard-benign distribution shift, useful risk ranking persists while source-calibrated thresholds degrade, and a privileged score-guided stress test raises unsafe compliance from 1% to 9%. These results position vCRIS as a pre-decode risk-allocation and control mechanism whose decision authority depends on deployment-specific calibration and downstream guard quality, rather than as a standalone safety oracle. 

---
# Online Fair Division of Mixed Manna with Predictions 

**Authors**: Nicholas Teh  

**Link**: [PDF](https://arxiv.org/pdf/2612.48210)  

**Abstract**: In many applications, from content moderation to data labeling, items must be allocated as they arrive and may be goods for some agents but chores for others. We study which predictions allow online algorithms to allocate such mixed manna fairly, and what can be guaranteed if the predictions are wrong. We show that each agent's net value, i.e., her total value of goods minus her total cost of chores, suffices for proportionality up to one item (PROP1) and, for two agents, envy-freeness up to one item (EF1). However, if the arrivals can react to earlier decisions, any algorithm that is fair when the predicted net values are correct may leave some agent with almost none of her proportional share when they are wrong, even if all items are tiny. In contrast, given predictions of both totals, there is an algorithm that guarantees PROP1 on goods and on chores separately, up to an arbitrarily small amount, if the predictions are correct, and leaves each agent at most $\tilde O(\sqrt T)$ short of her proportional share on $T$ items with values in $[-1,1]$, however wrong they are. Finally, even if both totals are known, combining this separate fairness with fairness on all items together comes at a price: exactly half an item for two agents with identical valuations, and almost an entire item for many agents. 

---
# VisuoSelf: Embodied Self-Recognition via Visuomotor Contingencies 

**Authors**: Yunfei Feng, Chunyi Li, Shengyu Guo, Rui Qing, Jianbo Zhang, Zicheng Zhang, Xiaohong Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.48206)  

**Abstract**: Multimodal large language models (MLLMs) are evaluated mainly on external abilities such as perception, reasoning, and task success, while internal capacities such as sense of agency remain little examined. Yet they matter for multi-arm robots, where each arm must represent its own state and tell its own control from the others' motion. We present VisuoSelf, a controlled benchmark of embodied self-recognition through visuomotor contingencies: given a motor-command stream, models either select the controlled arm from two candidates or judge whether a single arm is self. The frozen dataset contains 2,592 balanced simulated episodes (27,648 command-observation steps) across robot morphologies, viewpoints, and environments. Three scenes form a cue ladder that progressively removes the cues revealing the non-self arm. Across fourteen MLLMs, selecting the self succeeds only while cues and a reference arm remain, and even models that choose well accept most non-self arms when judging them alone, a pattern that persists on physical recordings. Strong external capability does not imply a matching internal self-model in our sample, making VisuoSelf a diagnostic and a direction for agents that must know their own bodies. 

---
# Prune in Token Space, Recover in Logit Space: Residual Visual Compression for Efficient Diffusion VLMs 

**Authors**: Xiang Xia, Donglai Li, Cheng Yan, Wuyang Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.48193)  

**Abstract**: Diffusion vision-language models (dVLMs) repeatedly process numerous visual tokens during denoising, incurring substantial inference cost. Visual token compression reduces this cost, but aggressive pruning can discard fine details and merging can blur spatial distinctions. In parallel masked diffusion, one full-resolution step predicts logits for all answer positions simultaneously. Exploiting this property, we keep Step~1 uncompressed, formulate compressed decoding as residual logit estimation, and propose Residual Visual Compression (ReVC), a training-free framework built on \emph{dual-space decoupling} between token-space compression and logit-space recovery. ReVC measures the Step~1 logit residual via one compressed reference forward and reuses it across steps while compressed tokens track contextual updates. Theoretically, at shared states, residual reuse cancels reference bias to isolate visual--context interaction drift, which governs KL divergence and competitor margins. Across four dVLMs and nine benchmarks, ReVC improves accuracy by $17.7\%$ relative to RedVTP at $90\%$ nominal compression, retaining $97.5\%$ of full-resolution accuracy at $2.71\times$ speedup. On long-sequence generation, ReVC reaches the lowest hallucination and highest recall among compared compressors with $94.5\%$ final-answer retention at $1.96\times$--$2.02\times$ speedup. 

---
# Force-guided flow matching unlocks transition-state kinetics for heterogeneous catalyst discovery 

**Authors**: Wentao Li, Honghao Chen, Jiangjie Qiu, Zemeng Wang, Yijun Li, Leyi Zhao, Xiaonan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.48191)  

**Abstract**: Heterogeneous catalyst discovery depends on activation barriers across thermodynamically exposed facets and competing active sites, yet computational kinetics remains split between slow trajectory searches and fast, structure-free barrier regressors. Here we introduce CatPass, a physics-in-the-loop generative framework trained on CatPass-239k, comprising 239,000 periodic climbing-image nudged elastic band (CI-NEB) pathways spanning 3,296 exposed intermetallic facets, four adsorption-site modes, 88 templates, and 55 elements. Extending weight-tied looping from reasoning and structural-biology transformers, CatPass-Unified (13.26M parameters) runs two flow-matching passes through one shared O(3)-equivariant (l_max = 2) Flow-DiT backbone, querying a frozen interatomic potential between passes so online forces resolve metallic geometry-energy decoupling, lowering validation median barrier error from 0.335 to 0.106 eV across passes and to 0.050 eV after single-step refinement. By pairing 3D saddle physics with ~100 ms throughput, CatPass-Unified expands the accuracy-speed Pareto frontier, achieving 0.070 eV four-domain out-of-distribution median error (44.0% lower MAE and 69.7% lower MedAE than the best direct predictor), 0.125 eV zero-shot error on external DFT pathways, and 609-fold screening speedup over historical CI-NEB production. Across 64 panels, multi-site CatPass-Unified recovers 90.2% of lowest-barrier catalysts at a 20% budget, orders multistep networks (Spearman rho = 0.926-0.980), reproduces selected literature DFT rankings, ranks Ni55Co10Fe35 first among tested oxygen-evolution alloys, and retrieves all three leading methane-cracking catalysts in the Top 50 of 783 candidates (rho = +0.850 across nine tested catalysts). 

---
# TraCo: Trajectory Compilation for Recognizing Emerging Information Needs in LLM Agents 

**Authors**: Qiutong Chen, Tingjie Wu, Xinrui Yang, Jianing Geng, Zheli Liu, Carl Yang, Qingkai Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2612.48189)  

**Abstract**: Despite efforts to satisfy the information needs of large language model (LLM) agents, search itself can give rise to new needs that go unrecognized. Our analysis shows that dependencies across search steps can reveal these needs before agents actively pursue them. Many approaches rely on LLMs to infer these dependencies from interaction histories, but LLMs often struggle to integrate evidence scattered across long contexts. A similar challenge arises in incremental program analysis, where compilers trace dependencies after a local edit to identify and recheck affected code elsewhere. Drawing on this principle, we propose TraCo, which organizes search trajectories around cross-step dependencies to recognize emerging information needs. Structural analysis links new findings to earlier ones that may warrant reexamination, while semantic analysis reassesses them together to determine what to verify and why. Across three benchmarks and two LLMs, TraCo consistently outperforms the strongest baseline on the primary task metrics by up to 10.45 percentage points. Further analysis shows that TraCo can recognize new reasons for revisiting the same question. 

---
# Flow Map Credit Assignment for Diffusion Reinforcement Learning 

**Authors**: Ke Hu, Lingxiao Yang, Chengru Song, Peiqin Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.48168)  

**Abstract**: Online reinforcement learning aligns diffusion and flow models to terminal rewards, but accurate step-level credit assignment remains noisy and costly. We argue that step-level credit assignment should exploit the generative model's own trajectory structure, rather than relying on expensive trajectory groups. We propose Flow Map Policy Iteration (FMPI), an online framework that uses a flow map as a critic for diffusion alignment. By mapping any noisy state directly to its clean deterministic endpoint, a flow map satisfies the Bellman equation under terminal rewards and reduces policy evaluation to flow map distillation. This critic enables zeroth-order policy improvement via reverse-SDE perturbations, yielding standard policy gradients with step credit without prompt groups or value models. Our experiments show that FMPI converges faster, achieves stronger alignment than existing baselines, and jointly produces an aligned few-step flow map. Our results point toward a unified paradigm where online alignment and few-step distillation directly reinforce each other. 

---
# Multi-Turn FlowBalance: Outcome-Grounded Self-Improvement for Interactive Agents 

**Authors**: Kishan Panaganti, Zixun Huang, Haitao Mi, Leowei Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.48151)  

**Abstract**: Multi-turn reasoning agents must coordinate information gathering and action execution to complete a task. Learning from their own interactions requires preserving episode-level feedback across long histories that mix policy actions with environment observations. We introduce \textbf{Multi-Turn FlowBalance} and \textbf{Multi-Turn FlowRL} for outcome-grounded self-improvement. Both methods score only policy actions against a frozen reference, construct targets from complete episodes of the same task, and carry those targets into training segments through fixed group offsets and action-token weights. FlowRL uses terminal outcomes alone; FlowBalance adds guidance held fixed during each update. On finite interaction trees with fixed dynamics and terminal scores, we prove an exact improvement identity for the ideal outcome-only target, bound outcome degradation quadratically in residual guidance misalignment, and quantify the effects of episode segmentation. Across eight ALFWorld and AppWorld model--environment settings, a flow method leads every comparison with matched training budgets. FlowRL improves task success over group relative policy optimization (GRPO) by up to \textbf{4.69 percentage points on ALFWorld} and \textbf{5.91 points on AppWorld}. FlowBalance also improves on GRPO in AppWorld settings where competing baselines collapse. Focused behavioral studies show fewer state revisits with action-score normalization, successful completion of workflows left unfinished by baselines, and lower interaction cost. Together, these results support learning complete reasoning and execution strategies from agents' own outcomes. 

---
# Benchmarking and Improving GraphRAG Methods Under Polysemous Scenarios 

**Authors**: Chenfeng Xu, Tao Gong, Qi Chu, Nenghai Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.48147)  

**Abstract**: Graph Retrieval-Augmented Generation (GraphRAG) has shown advantages in complex question answering tasks such as multihop reasoning, since it can organize external knowledge into knowledge graphs constructed by large language models. However, to preserve graph connectivity, existing GraphRAG methods often merge entity nodes with the same or similar surface names, potentially mixing knowledge about distinct concepts within a single node and introducing irrelevant information. To study this underexplored problem, we construct PolysemyQA, a question answering benchmark designed for polysemous scenarios, and evaluate multiple existing GraphRAG methods on it. Our findings reveal that polysemy leads to a clear drop in the answer accuracy of existing GraphRAG methods. We propose DeNoM, a plug-in method for reducing same-name entity noise. DeNoM decouples mixed entity knowledge into independently selectable nodes and filters irrelevant knowledge based on context, achieving finer-grained noise filtering. Experimental results show that DeNoM consistently improves the performance of multiple existing GraphRAG methods in polysemous scenarios while also boosting their performance on general question answering benchmarks such as HotpotQA, 2WikiMultihopQA, and MuSiQue. 

---
# A Systematic Study into Weight-Space Programming 

**Authors**: Jiawen Dai, Yue Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.48142)  

**Abstract**: How far can LLMs go in reading and writing neural network weights? We systematically study weight-space programming with GPT-6.2 Astra across multiple architectures and tasks, varying its access to computational tools, training examples, and evaluation feedback. By computing directly on trained weights, Astra recovered all ten CIFAR-10 class labels from a CNN without a single forward pass. It also constructed useful visual features without seeing any images. Across vision and language tasks, its strongest programs relied heavily on data-driven weight fitting, yet consistently fell short of backpropagation. Transferring predictive behavior from a pretrained teacher to a smaller student using weights alone also proved challenging. Taken together, our findings reveal clear limitations of weight-space programming as an alternative to gradient-based training, while highlighting its potential for weight interpretation, feature construction, and contextual retrieval. 

---
# Micro-Dynamic Diffusion: Learning 4D Micro-Expression Dynamics via One-Step Conditional Denoising 

**Authors**: Jialiang Sun, Jinsheng Wei, Haoyu Chen, Yante Li, Mengting Wei, Guanming Lu, Guoying Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.48139)  

**Abstract**: The core challenge of 4D micro-expression recognition (4DMER) lies in modeling extremely subtle and brief facial dynamics. Conventional discriminative methods often lack explicit modeling of micro-expression (ME) intensity evolution and primarily rely on coarse-grained category supervision for dynamic learning. This creates a semantic gap, as emotion labels provide limited guidance for fine-grained facial muscle movements. Moreover, noise in 3D observations further hinders the modeling of subtle dynamics. To address these issues, conditional Denoising Diffusion Probabilistic Models (DDPMs) provide a new perspective, as their conditional denoising mechanism offers dense learning constraints and their corruption-reconstruction paradigm can improve robustness to noise. Different from existing sample-generation-oriented DDPMs, we demonstrate that the reverse diffusion process can be transformed from target-guided sample synthesis into intensity-guided micro-dynamic modeling by replacing externally specified conditions with internal ME intensity transition features. Based on this insight, we propose Micro-Dynamic Diffusion (MdDiff), which exploits the progressive multi-scale corruption of DDPMs to provide dense feature-level constraints and explicitly model subtle facial deformations during low-to-high intensity transitions, producing micro-dynamic representations with enhanced discriminability. Benefiting from the DDPM noise formulation, MdDiff exhibits improved robustness toward noisy inputs. Meanwhile, it maintains DDPM training but achieves efficient inference through one reverse denoising step. Extensive experiments demonstrate that MdDiff effectively captures subtle facial deformations and achieves competitive results. 

---
# Harnessing mmWave Language Models to Reason over Long-Horizon Human Behavior 

**Authors**: Duo Zhang, Zhehui Yin, Jianyu Sun, Zheyan Li, Xusheng Zhang, Hongliu Yang, Zhaoxin Chang, Yaxiong Xie, Haotong Qin, Tommaso Polonelli, Daqing Zhang, Michele Magno  

**Link**: [PDF](https://arxiv.org/pdf/2612.48125)  

**Abstract**: Long-term human behavior understanding is essential for healthcare and smart homes. Millimeter-wave (mmWave) language models (mmWave LMs) enable privacy-preserving human understanding, but only over a few seconds. We present mmHarness, a harness that enables small LLM agents to reason about human behavior over hours of mmWave radar data. Our key insight is that an hour-scale question decomposes into second-scale perception and exact computation over time. mmHarness moves this computation out of the LLM: a layered memory organizes what the mmWave LM perceives in short windows, and grounded tools compute answers from it and look again when needed, leaving the agent LLM only to plan. For privacy, the agent LLM must be small enough to run at home so that no data leaves it, but small models plan poorly out of the box; we therefore distill the planning policy of a large LLM into agent LLMs of 2B, 4B, and 9B parameters. We also build mmHourQA, the first benchmark for hour-scale mmWave reasoning, with 110 sequences from 19 subjects. Across model sizes, mmHarness outperforms long-context prompting, retrieval-augmented generation, and a generic agent by 21-37 points in single-turn accuracy, and even the 2B agent matches a cloud LLM that reads the full record. A real 24-hour recording shows its potential for continuous monitoring. 

---
# Loop Connections: Improving In-Context Learning with Layer-Wise Memory 

**Authors**: Xianhe Chen, Hao Chen, Yucheng Xia, Yihong Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.48093)  

**Abstract**: Looped Transformers (LTs) have proven effective for both in-context linear regression and language modelling. Standard LTs repeatedly apply the same layers and accumulate their updates in a shared hidden state. This design presents two challenges. (i) In linear regression, subsequent loops can no longer access each layer's gradient update separately. (ii) In language modelling, updates from the same layer tend to align across loops, leading to excessive growth of hidden-state norms. We introduce the Looped Transformer with Loop Connection (LT-LC), which directly links each layer's update in one loop to its input in the next. LT-LC enables momentum-based optimisation in linear regression and encourages iterative refinement in language modelling. We prove that LT-LC can achieve lower population risk and faster training than standard LTs in linear regression, and derive an upper bound on hidden-state norms. Experiments on numerical in-context learning and language modelling tasks demonstrate that LT-LC improves both predictive performance and training efficiency with minimal computational overhead. 

---
# WeaveWAM: Weaving Public Human and Robotic Data into a Causal World Action Model 

**Authors**: Guanjie Chen, Runjia Qian, Zile Wang, Kai Zou, Jiaxing Li, Fan Wu, Yuhan Zhou, Boyi Jiang, Yunyi Li, Yuzhong Wu, Fan Xie, Yaokun Li, Xingyu Lai, Jihai Zhang, Zidong Wang, Ping Liu, Jingqi Tong, Yurong Mou, Zexiang Liu, Fei Kang, Mengyin An, Jiancheng He, Hua Xue, Bolun Wang, Yu Cheng, Yang Liu, Yaohui Wang, Yangguang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.48085)  

**Abstract**: Scaling generalist world action models (WAMs) has outgrown robot teleoperation alone, making public human, handheld, and robotic videos a compelling foundation. Yet weaving them faces moving head versus fixed robot cameras, unstructured narrations and articulated hands versus grippers and heterogeneous actions, and future-video latency before acting. We present WeaveWAM, a ~31B causal WAM pre-trained and mid-trained exclusively on publicly available open-source and open-access data, coupling a sparse video backbone with a compact action expert under asymmetric block-causal attention that separates self-generated visual goals from action-conditioned future dynamics for sparse goal reuse and video-free closed-loop updates. Anchored at the sequence origin without task duration upfront, this self-generated goal decouples horizon from refresh rate, unifying episode-terminal and periodic local guidance while staying robust to imperfect goals via noisy and dropout training. Across four stages, a curated data engine processes 60,000+ hours of egocentric video via camera-jump filtering, 3D hand-camera reconstruction, and VLM-audited anti-hindsight captions with radial tanh PRoPE, then bridges low-motion hands to grippers and unifies filtered robot logs into observed end-effector trajectories. Downstream, WeaveWAM reaches 96.37% on RoboTwin 2.0 (highest overall among baselines), 28.53% bare (31.48% with low-touch harnesses) in exploratory RoboDojo evaluation, and 90.0% / 80.0% real-world dual-arm success on one RTX 5090 under W4A16 (37.8 to 50.0 actions/s). Together, weaving public human and robotic data builds a scalable foundation for generalist manipulation without proprietary teleoperation fleets. 

---
# When Does a Tool-Using Agent Probe Again? A Falsifiable Black-Box Test of Circuit-Breaker Behavior in a Single-Configuration Pilot 

**Authors**: Jiapeng Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.48064)  

**Abstract**: When a primary tool fails, engineers often wrap it in a Circuit Breaker: routing traffic to a fallback during cooldown, issuing one half-open probe once recovery is plausible, and restoring or re-opening the service from the probe outcome. Observing an LLM agent execute "back off, retry once, recover" in logs does not prove Circuit-Breaker reasoning: a blind timer, generic horizon exploration, or harness retries generate identical traces. We formulate a falsifiable black-box test as a finite-horizon partially observable restless service-selection task with zero access to weights, hidden chain-of-thought, or live services. Crossing remaining horizon ($T_{\mathrm{end}}=4$ vs. $3$) with cross-slot persistence ($S$: persistent recovery vs. $I$: marginal-matched independent outcomes) at identical immediate payoffs yields an exact rational probing wedge $p/(1-p) < v/u < 2p/(1-p)$ where probing is optimal in $(S, T_{\mathrm{end}}=4)$ alone ($D^\star = 1$), whereas closed-loop $S$ traces alone are non-identifiable from a blind two-step timer ($D = 0$). We build ProbeGate, pairing public/oracle separation and role-swapped neutral aliases with an AST-isolated verifier enumerating all $N_h \in \{2, 6, 42, 1806\}$ policy trees. After validating 10 scripted policies with zero model calls (Stage B0), a strictly budgeted pilot (Stage B1: 6 blocks, 168 isolated tool-free calls on gpt-5.3-codex at reasoning_effort=low, 0 retries) achieves 100.0% valid JSON, $D = 1.00$ (Manski bounds $[1.00, 1.00]$), 100.0% high-cost $(u,v)=(2,5)$ abstention, 100.0% role-swap accuracy, and $12/12$ exact closed-loop trajectories ($0.000$ gap). Per our $n < 20$ gate, we withhold population significance claims and identify explicit finite-tree arithmetic ($304.5$ reasoning tokens/call) as the strongest rival explanation, motivating a pivot to table-free health-log transfer (Stage B2). 

---
# LaGym: Optimizing Autonomous Driving through Closed-Loop Interaction with Latent World Models 

**Authors**: Chengen Xie, Haochen Tian, Yihong Xu, Alexandre Boulch, Zhenjie Yang, Hongyang Li, Andrei Bursuc  

**Link**: [PDF](https://arxiv.org/pdf/2612.48061)  

**Abstract**: Latent world models offer an efficient way to anticipate the consequences of driving actions. However, existing methods on real-world driving data use these predictions for planning, without closed-loop interaction for policy learning. To close this gap, we introduce LaGym, the first latent world model framework that supports end-to-end policy learning and closed-loop interaction in real-world driving scenes. Starting from sensor observations and ego state, an end-to-end policy repeatedly plans from imagined states. To train the framework, we construct LaGym-Data through targeted trajectory sampling in reconstructed real driving scenes, providing action-conditioned sensor sequences and offline reward supervision. Latent rollouts avoid image synthesis, enabling efficient model-based RL and test-time optimization (TTO). Both use learned dynamics and rewards without further simulator interaction or externally computed rewards. LaGym achieves state-of-the-art closed-loop performance with an HD-Score of 42.1 on HUGSIM and a scene score of 91.04 on AlpaSim nuPlan. It also delivers leading safety-critical performance with a driving score of 68.98 on NavSafe-$\infty$ and competitive open-loop performance with a PDMS of 90.9 on NAVSIM v1. Code is available at this https URL. 

---
# Toward Efficient LLM Agents for Emulator-Based Network Experiment Automation 

**Authors**: Chenguang Du, Chang Liu, Lei Zhang, Yong Cui  

**Link**: [PDF](https://arxiv.org/pdf/2612.48025)  

**Abstract**: Agent-driven scientific experimentation is emerging across domains such as chemistry, biology, and materials, yet each tool class imposes its own execution discipline. Network experimentation requires more than one-shot topology or configuration synthesis: an experimenter must plan a task, operate a live and evolving network, interpret feedback, refine intermediate state, and validate the resulting behavior. This poster presents a Network Experimentation Harness for emulator-backed network experiments, helping LLM agents operate across these stateful workflows. The Harness pairs a semantic action interface with reusable experimentation skills to handle sequencing, timing, and verification that a careful experimenter would perform by hand. A preliminary study on GNS3-based network protocol experiments shows that this approach reduces wall-clock time by 47% and 37%, and token use by 81% and 76%, on average versus raw GNS3 access and a Python wrapper (GNS3Fy), respectively. 

---
# Unsure or Undecided? 

**Authors**: Rian Atri  

**Link**: [PDF](https://arxiv.org/pdf/2612.47999)  

**Abstract**: Why do reasoning models think for so long when two sources disagree? They may be unsure which source is right, or undecided about which value to report. We measure what a conflict costs, then change one prompt sentence to see what removes the cost. Two conflicting Wikipedia passages cost 2.0-17.9 times the completion tokens of two that agree. Conflicting constructed notes cost 4.4-57 times as much, and more on one 7B model that often loops until its token cap. Almost all of the extra is reasoning. On 47 Wikipedia articles and four open models, naming the passage to answer from cuts the cost of a conflict from 2.9-17.9 times that of agreement under the same prompt to 1.04-1.22 times, even though the sentence says nothing about which source is right. A sentence that also calls the named source right does no better there, and on three Claude models, allowing either value saves about as much. The evidence favors undecided. A fixed choice, however, overrides other documents that could settle the conflict. Our stopping rule tells the model to check those documents first and to answer CONFLICT if they leave the question open. On generated documents, three of six open models gain. There, it cuts the cost of conflicts that cannot be settled by 46-88% and stays within 7 points of the unaided model's accuracy on those that can. It pays where such conflicts are common. It does not pay on the other three models, or when a third Wikipedia passage repeats one of the values. 

---
# RoboMurphy: Benchmarking Closed-Loop Recovery of Robot-Use Agents under Chained Physical Traps 

**Authors**: Zhiquan Wu, Kaining Ying, Guanglu Wan, Jie Hu, Henghui Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.47970)  

**Abstract**: Robot-use agents (RUAs), general-purpose vision-language models that operate robots through low-level tool calls, are increasingly evaluated on nominal manipulation, yet real environments are full of hidden obstacles: payloads too heavy to lift, drawers locked by rotary handles, lids pinned shut, and appliances lacking power. We introduce RoboMurphy, a benchmark measuring whether RUAs can detect such failures, infer their physical cause, and recover through pure continuous control. RoboMurphy comprises 101 bimanual tabletop tasks and 202 scenes in Isaac Sim 5.1, pairing one to four chained physical traps with a trap-free counterfactual across four tiers, five pillars, and five indoor themes. We evaluate five models over 886 Trap and Normal episodes, with four covering all 101 tasks. Across the four full-suite models, mean Trap success drops from 64.4% on single-trap Easy tasks to 27.0% on four-trap Pro tasks, averaging 45.5% overall and revealing substantial challenges in closed-loop physical reasoning and dynamics-aware recovery. 

---
# PreMo: Decoding Motion Trajectory from Frozen Vision Language Models for Robot Manipulation 

**Authors**: Yizhuo Wu, Bingxuan Li, Huan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.47921)  

**Abstract**: Vision-language models (VLMs) have recently shown strong promise for robot control, yet existing approaches rely on slow, coarse text-command generation. In this work, we demonstrate that the frozen VLM already encodes the intended arm trajectory in its hidden states prior to decoding. To read this trajectory hierarchically, we introduce PreMo-Tok, a prefix-executable, coarse-to-fine B-spline tokenization in which every prefix decodes into a complete trajectory. Probing through this representation reveals that deep hidden states capture both the destination and the global path of the intended motion. Executed directly, these trajectories achieve a success rate on LIBERO comparable to that of the VLM's own text commands. Building on these findings, we propose PreMo, which reads this coarse trajectory in a single prefill pass and lets a lightweight, geometry-conditioned policy supply the finer levels by continuing the same token sequence. On LIBERO, PreMo improves the success rate by 8.8 percentage points over the text-generating agent built on the same VLM and harness while reducing time to success by 54%. It also transfers zero-shot to unseen tasks and environments, including real-world manipulation, achieving a 93.3% success rate across four tasks on a physical robot. 

---
# Measuring Gradient Geometry in Language-Model RLVR With Sketched Gradients 

**Authors**: Sean O'Brien, Miguel Romero-Calvo, Soham Dan, Ying Liu, Daniel Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.47910)  

**Abstract**: Reinforcement learning with verifiable rewards (RLVR) has emerged as a dominant paradigm in training large language models to solve a wide range of tasks. Many methods make claims about the noise of policy-gradient estimators, and about the relative geometry between policy gradients on different prompts: for example, baselines as control variates, and pass@$k$ objectives to shift gradient weight from easier to harder problems. However, to our knowledge, no prior work has directly measured these quantities in language-model RLVR, at scale and across training. We compress per-sequence gradients of online rollouts with CountSketch, a linear operation which allows offline analysis to measure the effect of RLVR objectives, rollout allocations and baselines on policy-gradient estimation. After validating that sketches preserve gradient geometry better than common proxies, we use them to study within-prompt noise and cross-prompt structure. Per-prompt policy-gradient estimates are noisy: at 16 rollouts per prompt, the median cosine similarity between an estimate and a held-out, high-budget estimate for the same prompt is between 0.02 and 0.20, depending on model and checkpoint. We find that, at the beginning of training, prompts share a common policy-gradient direction; at the reward plateau, per-prompt gradients are easier to estimate, but full-batch gradients become more difficult to estimate as the early shared cross-prompt direction disappears. Further, we show that group-relative baselines typically produce more reliable policy-gradient estimates than fixed baselines, that allocating rollouts by estimated pass rate improves reliability over uniform allocation, and that pass@$k$ gradients that shift weight toward harder prompts are harder to estimate as $k$ grows. We propose this sketched gradient analysis as a tool to measure the effect of various algorithmic choices in RLVR. 

---
# SM-OPD: Style-Matched On-Policy Distillation by Steering the Teacher 

**Authors**: Mingxu Zhang, Zhengye Fu, Ying Sun, Haoran Xin, Lujundong Li, Dazhong Shen, Hui Xiong  

**Link**: [PDF](https://arxiv.org/pdf/2612.47903)  

**Abstract**: On-policy distillation (OPD) transfers reasoning ability from a large teacher to a small student by having the teacher score every token of the student's own solutions. These scores judge how the student writes as well as what it derives, so a student whose teacher writes differently takes on the teacher's connectives and layout and can fall below its initial accuracy, also under existing OPD variants. We propose SM-OPD (Style-Matched On-Policy Distillation), which steers the teacher toward the student's writing style with a direction estimated from content-matched rewrites. The steered teacher can be used with any OPD loss in which the teacher scores the student's rollouts, and SM-OPD uses the Cal-OPD loss by default. On two thinking-model pairs, the direction raises the six-benchmark mean of Cal-OPD by 2.69 and 3.38 points, with a gain at every training seed, and on these pairs and a base-model pair SM-OPD outperforms every OPD baseline with the same teacher and recipe. Steering also brings the teacher's style preferences closer to the student's, and on the thinking pairs the student's overall word use stays farther from the teacher's than under any baseline. 

---
# Universal law of double descent from a single eigenvalue 

**Authors**: Gilhan Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.47897)  

**Abstract**: As a machine-learning model grows, its error on new data can decrease, rise to a peak where the model just fits its training data, and decrease again. Explanations of this double descent differ between models. Here we show that in convex learning it follows from a single eigenvalue, the replicon, which measures the stability of replica symmetry in spin-glass theory. Its inverse amplifies a model's error and its response to replaced data. For vanishing regularization and independent features of equal variance the replicon equals the relative difference between the numbers of parameters and active constraints. It vanishes where they coincide, producing the peak, and grows again, producing the second descent. The peak is a jamming transition, where the model touches the boundary of replica symmetry breaking. The law holds for supervised learning, with training samples as constraints, and maximum-likelihood learning, with the system's states. It extends beyond convexity to wide fully connected networks trained with small steps. It specifies when the second descent is absent and predicts further peaks for correlated features, where the model again approaches this boundary. From one trained model it predicts the stability of classifiers that read language models and their error at other sample sizes. 

---
# Augmented Graph Neural Networks for chemical classification 

**Authors**: Aditya Ganesh Khedekar, Simon Flügel, Fabian Neuhaus, Till Mossakowski  

**Link**: [PDF](https://arxiv.org/pdf/2612.47896)  

**Abstract**: Common approaches to molecule classification are encoder-based transformer models operating on textual representations of chemical structures (e.g., SMILES). These representations inherently lack crucial spatial and topological information required for effective molecule classification. Graph Neural Networks address this shortcoming by directly operating on a graph representation of molecules, but they do not explicitly utilize substructures, such as rings and functional groups, which significantly determine a molecule's properties and cause the molecule's characteristic chemical reactions.
To overcome this limitation, this work proposes an augmented molecular representation, enriching the atom-based graph with functional-group-aware nodes that explicitly represent these chemical substructures, alongside a global node. Besides the graph representation itself, the proposed methodology includes an initialization of the graph with chemically relevant features, and a specialized pooling strategy that keeps the contributions of each layer separate. In the evaluation, this augmented molecule representation is applied to chemical classification tasks from the MoleculeNet benchmark and the ChEBI ontology. For a range of Graph Neural Network architectures, we show that augmenting the molecule representation significantly improves classification performance. On ChEBI, our approach improves macro-F1 by more than 10 percentage points over the state of the art. Our approach also demonstrates competitive performance on MoleculeNet classification benchmarks, especially in the absence of any pretraining. An ablation study shows how each part of the architecture contributes to the model's performance. Finally, a detailed analysis is conducted for the ChEBI ontology, identifying which ChEBI classes benefit most from the augmentation, and where improvements can still be made. 

---
# OCR Without Neural Nets 

**Authors**: Xingsong Ye, Yanglin Huang, Pinxuan Chen, Yuanjie Chen, Zhixian Li, Jinzheng Li, Zhiheng Li, Chenyu Mu, Linnan Zhao, Haojie Zhang, Chenmin Yu, Weiyao Zhang, Yunyan Xiao, Conghan Yue, Shijie Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.47867)  

**Abstract**: Deep learning has transformed optical character recognition (OCR), yet much of the process by which a machine reads remains hidden inside a black box. OCR Without Neural Nets is an ambitious experiment in making the entire act of reading open to inspection. We return to classical image processing to explore how far we can take a simple visual intuition. The shapes of characters and the spaces between them provide clues to both what we are reading and where one character ends and the next begins. With fonts as its only training data, our reader outperforms Tesseract on 16 of 35 tasks across three public benchmarks, while Tesseract leads overall. The value of an explicit model extends beyond its accuracy. We can trace a transcription back to the image and test competing explanations for an error. We release the full implementation and a browser demo so that anyone can study how the system works and build on it. 

---
# Graph Neural Diffusion as the Prior for In-Context Node Classification 

**Authors**: Jeongwhan Choi, Woosung Kang, Sehun Lim, Noseong Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.47843)  

**Abstract**: Prior-fitted networks (PFNs) are pretrained on synthetic tasks sampled from a prior and make predictions on a new dataset in a single forward pass. Recently, PFN-based node classifiers have emerged as competitive models that classify the nodes of a new graph without training on it. For such models, the prior determines how the graph structure shapes the node features, and thus what the network can learn about graphs. However, the priors of existing PFN-based node classifiers either generate the features independently of the graph or only aggregate them over neighbours, and therefore produce a narrow range of the relations between features and graph structure found in real graphs. Graph neural diffusion views message passing as the integration of a diffusion equation on the graph, and subsequent work has proposed a variety of propagation schemes by adding terms such as reaction and advection. In this work, we propose GadrPFN, a PFN for node classification whose prior generates each task through graph neural diffusion. In each task, a node state on a random graph evolves under an advection-diffusion-reaction equation for a randomly drawn time, so that diffusion smooths the state along the edges and reaction sharpens it against them, and the node features are read from this state. GadrPFN is trained from scratch on about half a million synthetic tasks in about five hours on a single GPU, whereas the strongest in-context node classifiers build on tabular foundation models pretrained on far more data. On 28 benchmarks, GadrPFN achieves the best mean accuracy and average rank on both homophilous and heterophilous graphs. 

---
# SpatialStream: Internal Structure-Guided Adaptive Spatial Injection for Vision-Language Models 

**Authors**: Wanying Wang, Zeyu Ma, Yangchun Zhang, Mingang Chen, Yaxin Peng  

**Link**: [PDF](https://arxiv.org/pdf/2612.47836)  

**Abstract**: Large Vision-Language Models (VLMs) have achieved remarkable progress in multimodal understanding, yet they still struggle with spatial reasoning. Recent efforts primarily enhance spatial capabilities by empirically integrating representations from 3D foundation models through external fusion or manually selected layer injection. However, these approaches overlook the internal structures of both VLMs and 3D foundation models, which determine where spatial information is needed and what geometric representations should be injected. Inspired by the two-stream hypothesis of human visual processing, we investigate the intrinsic differences in the internal processing of visual-semantic and spatial reasoning tasks in VLMs. Through attention analysis and representation interventions, we identify a fundamental structural deficiency: current VLMs lack a stable internal pathway for spatial processing. Motivated by this finding, we propose SpatialStream, an internal structure-guided adaptive spatial injection framework for VLMs. Specifically, we first localize spatial-demand structures within VLMs using a gradient-informed structured importance metric, and verify these structures correspond to unstable regions for spatial processing through topological consistency analysis. We then identify multi-level representations in 3D foundation models that are topologically stable and geometrically informative. Accordingly, SpatialStream performs targeted injection of the identified geometric representations into the localized spatially deficient regions within VLMs, thereby establishing an internal spatial processing pathway for enhanced spatial reasoning. Extensive experiments demonstrate that SpatialStream substantially improves the spatial reasoning capabilities of VLMs while preserving their general multimodal performance. 

---
# CREST: Self-Evolving LLMs via Reference-Solution-Free Optimization Environments 

**Authors**: Kevin Phuong  

**Link**: [PDF](https://arxiv.org/pdf/2612.47817)  

**Abstract**: A central challenge in recursive self-improvement (RSI) is providing reliable feedback when language models generate their own training problems. When verification requires an answer key, a model is limited to problems it already knows how to solve. We introduce CREST (Continuous Reference-free Environment Self-Training), a self-training framework built on self-generated, continuously scored optimization environments requiring no stronger teacher, reference solutions, or external document corpus. The key insight is that a model can specify how to measure an improvement before it can demonstrate one. A proposer writes each problem, a feasible baseline, and an executable verifier that checks constraints and scores candidate solutions. In our first instantiation, CREST-Frozen, the proposer stays fixed while the solver learns through reinforcement learning (RL) to beat these baselines, promoting its own discoveries into progressively harder targets. Empirically, CREST-Frozen improves Qwen3-8B across external optimization and coding benchmarks, lifting AlgoTune speedups past Qwen3-Coder-30B-A3B-Instruct, more than tripling valid CUDA kernel generation on KernelBench-40, and transferring to discrete pass/fail coding on APPS and LiveCodeBench (+7.4 percentage points), whereas RL on human-authored APPS problems degrades every other benchmark we tested below the base model. Controlled ablations further show that dropping reference solutions yields 2.8x as many active training tasks, and that crediting only strict improvements over the baseline prevents the degradation seen under unthresholded group-relative rewards on hidden optimization tasks. CREST therefore offers a practical, teacher-free and reference-free path toward scaling self-training without external training corpora. 

---
# Viability Is Not Enough: Performance-Bounded Residual Safety Contracts for Cooperative Autonomous Storage 

**Authors**: Haomin Luo, Ersha Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.47810)  

**Abstract**: Cooperative battery fleets sharing a transformer must track tariffs while honoring day-long commitments: refilling energy by midnight, delivering promised kilowatt-hours in strict windows, obeying shared feeder limits, and avoiding irreversible peak-demand spikes. Standard runtime safety filters check only whether today's action leaves a physically valid future schedule---a viability test that ignores forced recovery cost. Across 1.26M closed-loop runs audited in exact rational arithmetic, we show that viability-only safety backfires under persistent commitments, and introduce performance-bounded residual safety contracts that jointly certify remaining feasibility and continuation cost. Four mechanisms govern closed-loop autonomy. First, asymmetric losses make energy updates concave across zero power so averaging two safe schedules can overcharge a battery; fixing sign patterns restores convexity, and widening a 1D segment to a six-vertex simplex expands mean action width by 87.1%, reversing forecast-induced policy degradation and matching full-horizon MILP within 1.09 USD/day at $4.5\times$ lower tail latency while avoiding the 78.6% stall rate of interior-point QPs. Second, worst-corner demand envelopes and linear secant majorants certify cost across local polytopes (100% chord retention at 20% slack), holding 94.5% availability within 0.11 USD/day of central MILP after 20% hardware deratings where frozen sets lose up to 99.4%. Third, shrink-before-expand escrow with peak ledgers flips -5.86 USD of blind-swap losses into +1,269 USD net savings (+3,723 USD under shocks) with zero breaches. Fourth, because scalar summaries erase charging timing ($\ge 0.65$ USD regret/order), solver-free water-filling with opportunity scoring captures 87%--101% of online-MILP service value at $22\times$--$29\times$ lower CPU while isolating a 13.8 USD/day cost gap to mid-day re-optimization. 

---
# What Must an Agent Know Before Switching Tools? Certified Recovery after Partial Batch Execution 

**Authors**: Jiapeng Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.47799)  

**Abstract**: When an agent's batch tool call times out after partial execution and the original endpoint becomes unavailable, the agent must replan across alternative tools whose deduplication scope, granularity, and side effects may differ. We study the exact observation and contract requirements for safe cross-tool recovery so that every authorized effect occurs at most once on every prefix and exactly once at termination across all histories consistent with post-failure evidence. Relative to an adapter-supplied completion boundary and contract model, fallback actions map to disjoint unconditional-append ($U$) and cross-history idempotent-guard ($G$) sets over a belief set $B \subseteq 2^E$. While conditional recovery is an instance of strong planning under partial observability, we prove a necessary and sufficient per-effect projection criterion showing that fixed write-plan validity depends on $B$ solely through $(L(B), H(B)) = (\bigcap_{w\in B} w, \bigcup_{w\in B} w)$: safe recovery need not identify the exact failure history, and leaf write search collapses the ambient $2^{2^{|E|}}$-element belief lattice to at most $3^{|E|}$ pairs while eliminating $O(|B|)$ per-edge world simulation, though pairwise compatibility fails to imply group recoverability under mixed $(U, G)$ contracts. We pair our synthesizer (ATOS-K0) with a zero-shared-code verifier for policy trees and bounded refutation DAGs inside a contract-conditional SQLite WAL runtime. Across black-box probes, a native git update-ref benchmark, a 288-cell grid, 120 sealed task families, and 291 live LLM calls (gpt-5.3-codex, grok-4.7) over 24 cases, ATOS-K0 certifies 100% of solvable instances with 0% duplicates, beats a guard-aware early-stopping baseline by +8.3% (95% CI: [4.2%, 13.3%]), runs 11.4x faster at $n=8$, and shows $(U, G)$ normalization drives +14.6% (95% CI: [5.2%, 25.0%]) of LLM open-loop gain. 

---
# BrowSA: Semantic Aware Sparse Attention for Web Agents with KV cache packing 

**Authors**: Jiaheng Lu, Shiqi He, Xian Wang, Xuting Liu, Zhuoming Chen, Chuyue Wang, Jiaming Liang, Haizhong Zheng, Linh Phan, Mosharaf Chowdhury, Beidi Chen, Vincent Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.47797)  

**Abstract**: Browser agents re-read tens of thousands of tokens of serialized DOM at every step, yet only a small fraction of that context influences the next action. Sparse attention can skip the rest, but existing methods drag in irrelevant neighbors and/or put substantial pressure on the hardware. We observe that web pages, system prompts, and action histories already carry semantic boundaries through HTML and other structured formats. BrowSA exploits these boundaries twice. It selects among chunks defined by the prompt's semantic boundaries and ranks them with a score calibrated for unequal chunk lengths. A placement stage then packs these chunks into physical KV pages, so the units the scorer selects are the units the kernel fetches. BrowSA reduces decode attention latency by up to 68% over dense attention while matching or exceeding its task success on WebVoyager, GAIA, and Online-Mind2Web. 

---
# Enhancing Trustworthiness of Fine-Tuned LLMs via Regularized Subset Selection 

**Authors**: Kumar Shubham, Nishant Sharma, Karn Tiwari, Prathosh A.P  

**Link**: [PDF](https://arxiv.org/pdf/2612.47773)  

**Abstract**: Supervised fine-tuning (SFT) improves large language model (LLM) perplexity, but can also degrade trustworthiness -- leading to the generation of untruthful, biased, or unsafe content during user interactions. These issues are often traced back to specific phrases or patterns in the training data. However, correcting them usually requires expensive retraining or new data collection. In this work, we propose a two-stage, compute-efficient repair of the post-SFT models that enhances trustworthiness while preserving the downstream performance. In the first stage, we identify the training samples responsible for failures on trustworthiness metrics like truthfulness, stereotypical bias, and machine ethics -- and select a small, diverse subset of these examples using a determinantal point process (DPP)-based regularization. In the second stage, we repair the model under the framework of proximal Bregman response function (PBRF) using a gradient ascent update, which enhances trustworthiness while preserving downstream task performance (perplexity). We evaluate our method on multiple LLMs of varying sizes and demonstrate up to 21% improvement in trustworthiness metrics with minimal impact ($\leq 1$%) on perplexity. Our method provides a computationally efficient approach to enhance post-SFT models and offers a practical alternative to hours of retraining required for model repair. Our code is available at this https URL. 

---
# AirDive: Selective Corrections for Frozen Robot Policies 

**Authors**: Ziying Song, Wanshui Gan, Lei Yang, Lin Liu, Zirui Li, Zhuoran Xu, Caiyan Jia, Chen Lv  

**Link**: [PDF](https://arxiv.org/pdf/2612.47757)  

**Abstract**: A second view or a reach toward the target can rescue a frozen robot policy on one task and disrupt it on another. Which tasks deserve help also depends on the policy, so a list fitted to one policy can decide how it compares with another. We introduce AirDive, a training-free protocol that finds where a correction helps each policy and how this choice shapes a comparison. Our idea is to run each policy with and without the correction from the same start, rank tasks by rescues minus disruptions, and score every policy under its own list, a peer's and a shared one. On LIBERO-PRO, helping $\pi_{0.5}$ on seven of 27 tasks raises success from 57.8% to 78.2%, above the 71.4% from helping on all 27. Its lead over OpenVLA-OFT is 23.5 points when both use OpenVLA-OFT's list and 51.2 when both use its own. The shift recurs from shared starts with new seeds. On 20 new tasks, swapping equal-length lists shifts the margin by 8.65 points on average. The motion matters too: a return home outscores a reach to the target on some tasks and trails it on others. 

---
# Predictive Energy-Based Attractors for Open-Ended Streaming Visual Memory 

**Authors**: Qing Su, Jiaxin Yuan, Shihao Ji  

**Link**: [PDF](https://arxiv.org/pdf/2612.47753)  

**Abstract**: Long-horizon perception from monocular RGB streams requires organizing observations online into persistent, content-addressable scene memories--without 3D sensors, camera pose, segmentation masks, or a preset scene count. Existing memory mechanisms face three structural bottlenecks: (i) competitive slot models fix the slot count under zero-sum softmax, diluting co-visible scenes and preventing quiescence on unseen places; (ii) flat key-value and Hopfield stores grow linearly as $O(T)$ without scene-level grouping or explaining away shared objects across scenes; and (iii) binding distinct co-occurring landmarks into a shared representation averages retrieved features into blurred "feature soup." We introduce Predictive Energy-Based Attractors (PEBA), an $O(1)$-state streaming visual memory atop frozen backbone patches. Online, PEBA infers non-exclusive scene activations via gradient-free, closed-form relaxation of a Noisy-OR Predictive Energy and spawns new scene registers when unexplained visual surprise remains high. By decoupling learned contextual place keys and foreground weights from frozen appearance values, PEBA routes memory writes across multi-facet registers by visual similarity--preventing feature soup while waking dormant memories across long excursions--and trains its lightweight adapter self-supervised across video streams. Across indoor (ScanNet, HM3D, ScanNet++), egocentric (EPIC-KITCHENS), and urban driving (KITTI) streams, diverse frozen visual backbones, and plug-and-play memory routing for SAM 2.1 and StreamVGGT, PEBA consistently improves long-horizon revisit recall and downstream tracking and 3D consistency. 

---
# IRL4IDM: Inverse Reinforcement Learning for Inverse Dynamics Model in Video Generative Robot Planner 

**Authors**: Lei Huang, Zihan Zhu, Tong Ren, Zhengbo Zou  

**Link**: [PDF](https://arxiv.org/pdf/2612.47745)  

**Abstract**: Video generation models are emerging as scalable robot planners that can be pretrained on internet-scale video data to capture broad physical priors. However, the inverse dynamics that grounds the generated videos to executable robot actions remains challenging. Current works approach this by supervised learning on demonstrations with action labels, intermediate representations like optical flow and depth as a bridge, or random exploration with hindsight relabeling to learn goal-conditioned policies online. However, despite being complemented with heuristic design, such as grasp contact points and object-gripper distances, for grasping primitive, they still struggle with fine-grained behaviors. In this work, we propose IRL4IDM, which uses inverse reinforcement learning to learn an inverse dynamics model from video demonstrations that are originally used to train or finetune video generation models, without relying on any action labels or heuristic design for robot behaviors. We first learn a dense reward function from videos using temporal alignment. Then, we learn the inverse dynamics model by sampling pseudo-subgoals from video demonstrations and training a goal-conditioned policy with learned rewards using online reinforcement learning. Finally, we substitute sampled pseudo-subgoals with model-generated videos for fine-tuning to bridge the domain shift between pseudo-subgoals and synthesized subgoals. We demonstrate the efficacy of our approach in robot manipulation benchmarks, including 5 tasks in Meta-World and 4 tasks in LIBERO, substantially improving the success rates, especially for precise manipulation. 

---
# Effect of genuine diversity-driven multiobjectivisation of individual-level operator selection in single-objective SHADE 

**Authors**: Mădălina Andreea Mitran-Ene, Daniela Zaharie, Fabio Caraffini, Anna V. Kononova  

**Link**: [PDF](https://arxiv.org/pdf/2612.47740)  

**Abstract**: Differential Evolution algorithms are susceptible to premature population convergence due to loss of diversity. Although adaptive operator selection can mitigate this issue, balancing fitness improvement and diversity preservation remains challenging. This paper proposes a genuine multiobjectivisation approach to individual-level operator selection within SHADE, treating fitness and diversity improvements as separate objectives rather than combining them through fixed weights, as in the Compass mechanism. Operators are selected from a non-dominated set using six multicriteria decision-making (MCDM) methods and an adaptive variant. The approach is evaluated in bound-constrained optimisation using 13 boundary constraint handling methods, investigating the effects of operator selection, portfolio composition and conflict between objectives. Results show that the best configurations significantly outperform uniform allocation and every fixed configuration on 16 of 24 benchmark functions from the BBOB suite, and that an MCDM-based configuration ranks first on 16 functions, Compass on 7 and a fixed configuration on one. Smaller portfolios perform best, and fitness-diversity conflict depends strongly on the problem landscape. Overall, the findings highlight the potential benefits of genuine multiobjectivisation, particularly for multimodal optimisation. 

---
# P$^{4}$Bench: Proof-Carrying, Publicly Verifiable, and Privacy-Preserving LLM Evaluation via Zero-Knowledge Proofs 

**Authors**: Enhan Zhao, Yuanrui Zhang, Zhang Zhang, Wei Wu, Di He  

**Link**: [PDF](https://arxiv.org/pdf/2612.47714)  

**Abstract**: Public mathematical benchmarks often release reusable solutions that risk data contamination, whereas private benchmarks require trusting a central judge with both answers and scores, creating a dilemma between public auditability and answer protection. To handle this, we introduce P$^{4}$Bench, a proof-carrying, publicly verifiable, and privacy-preserving framework that separates checking a construction from publishing it. Each task releases a statement, arithmetic verifier circuit, and scoring rule; solvers publish signed Groth16 proofs (optionally certifying graded bounds) for public auditing, while the harness enforces decoding policies. Across 86 Circom verifier circuits (51 solvable, 35 open-frontier) and seven models, 128k solvable accuracy spans 2.0% to 84.3% (0/35 open), while post-hoc rescoring up to 256k on fixed outputs reverses the top two (46/51 vs. 43/51, under Neon's wider native window). Verification is lightweight: each signed submission is 1,086 B (723 B bare proof) and verifies in 0.25 s, with all 141 model proofs audited in 10.1 s. We release these signed proofs and 86 witness-free encoders for independent reproduction. 

---
# Precise Measurement of Real-Time Video Conferencing User Experience with Only Volumetric Characteristics 

**Authors**: Rushi Jayeshkumar Babaria, Minzhao Lyu, Vijay Sivaraman  

**Link**: [PDF](https://arxiv.org/pdf/2612.47700)  

**Abstract**: Video conferencing platforms have become essential tools for remote collaboration and online meetings in business, education, and personal settings. Network operators and enterprise IT departments are increasingly demanding visibility into the user experience of conferencing sessions through their networks for service quality assurance and network troubleshooting. However, due to the recent trend of fully encrypted real-time streaming (RTP) packet headers, existing measurement techniques that rely on metadata in streaming headers are becoming obsolete. Prior encryption-agnostic methods for video conferencing, which often assume two-participant scenarios with single video and audio channel, become less precise for complex sessions when dynamic numbers of video and audio channels can be multiplexed in one streaming flow. In this paper, we develop a traffic analysis method to precisely measure the media quality of conferencing sessions with classified streaming contexts in real time. Our method uses only volumetric characteristics of streaming packets, which is \textbf{fully agnostic} to encrypted streaming headers. We begin by characterizing the network traffic of streaming flows on three major platforms (Zoom, Teams, and Meet), where various video and audio channels delivering different media quality are multiplexed in a streaming flow. We then develop a real-time traffic analysis method that uses machine learning classifiers to classify the platform of streaming flows, and set prediction models to identify the multiplexed video and audio channels in each flow and measure channel-level media quality. A thoroughly evaluated prototype is deployed in our campus network with four months of insights discussed. 

---
# Elastic Unified-Memory Co-Packing: Bidirectional KV-Sandbox Slab Swapping and Lifecycle-Aware Admission for Local AI Agent Fleets 

**Authors**: Avinash Patnala, Sai Srinivas Somarouthu, Reetu Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.47674)  

**Abstract**: Single-node unified-memory workstations such as NVIDIA DGX Spark (121 GiB) remove the PCIe wall between CPU and GPU, making it practical to co-locate an open-weights LLM with dozens or hundreds of stateful AI agent sandboxes. Yet stock engines still pin a static host KV cache pool disconnected from sandboxes. In our prior work (CoPack-Agents v0.0.1, arXiv:2612.35695), this fixed boundary caused KV hit rates to drop from 70.1% to 28.7% at N=96 while sandbox RAM sat idle. We present CoPack (v0.0.2), an elastic memory and admission-control layer for single-node Linux unified-memory hosts (TP=1) requiring no kernel patches or vLLM forks. CoPack combines four mechanisms: (1) OS mmap/munmap elastic KV slabs with shrink-before-grow conservation shifting physical DRAM bidirectionally between KV cache and zero-swap sandbox cgroups; (2) proactive reaping of exited agents' KV blocks, lock-free slab compaction, and write-on-evict exclusive disk spill with page-cache bypass; (3) tier-specialized eviction (low_queue on Tier-1, auto_belady on Tier-2); and (4) an OpenAI-compatible proxy (copackd) defaulting to unpaced native-priority pass-through, with opt-in fair-queueing and engine-agnostic auto-pacing. Evaluated on a live NVIDIA DGX Spark (GB10, zero swap, vLLM 0.35.0) across 7B FP8, 32B FP8, and multimodal VLM fleets, CoPack maintains 0 conservation violations and 0 OOMs across all 16 elastic traces, breathing 3.0 <-> 17.0 GiB in 4.2 s and cutting logical KV disk reads 83.3%-90.8%. In a zero-confounder six-way 60 s real-SLO sweep, unpaced Elastic RAM + native vLLM priority doubles zero-error density (32 -> 64), cuts HIGH p95 11.2x (24.2 -> 2.16 s), uniquely meets 15 s User (9.61 s) and 5 s HIGH (2.63 s) SLOs under overload (lambda=1.0/s), and cuts physical NVMe writes 85.1%-94.7%. 

---
# ChoiceBreak: Jailbreaking Decision Models into Writing Harmful Content 

**Authors**: Woohyuk Choi, Myungbin Hwang, Byoungyoung Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.47668)  

**Abstract**: Decision models are a new type of large language models that choose among given options instead of generating free-form text. Several vendors now offer decision models, because they are faster and cheaper than chat models. However, while jailbreaks of chat models have been widely studied, the safety of decision models is largely unknown. This paper presents ChoiceBreak, the first jailbreak attack that makes a decision model write harmful content in free-form text. The basic strategy of ChoiceBreak is to make the decision model write one word at a time, by repeatedly choosing the next word of the answer. However, this strategy alone results in poor answers and refusals. To write a good answer, ChoiceBreak has the decision model plan the answer, write it from a small set of candidate words, and review the quality of each sentence. To bypass refusals, ChoiceBreak applies a jailbreak technique to each stage of writing, by exploiting the attacker's control over the questions and options. We evaluate ChoiceBreak on five decision models from five vendors. ChoiceBreak jailbreaks all of them, with attack success rates of 64.0% to 93.5% on HarmBench. Moreover, the same base model is easier to jailbreak as a decision model than as a chat model: ChoiceBreak succeeds on 64.0% of the harmful questions with GPT-6 Luna Decisions, while existing jailbreaks succeed on at most 12.0% with GPT-6 Luna Chat. These results show that the control that decision models give to an attacker makes jailbreaks easier. 

---
# Block Recurrent Full-Bandwidth Transformer 

**Authors**: Max Yu, Zheyang Xiong, Xi Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.47666)  

**Abstract**: Full-Bandwidth Transformer (FBT) feeds each position's final hidden state back into the next position, improving generation quality at practically no cost when decoding token by token. But this same recurrence makes token scoring sequential, so speculative decoding cannot verify drafts in parallel in one forward pass. We propose the Block Recurrent Full-Bandwidth Transformer (Block FBT), where we partition sequences into small blocks, and every position reads all latents before its block through attention. Block FBT keeps latent recurrence across blocks but removes it within each block, so one forward pass verifies a block of drafts exactly. Block FBT is trained on random blocks, and during inference we dynamically partition the sequence according to the accepted drafts. We pretrain and fine-tune transformers, FBT, and Block FBT at 196M and 897M parameters and evaluate them on GSM8K, MATH-500, and held-out OpenMathInstruct-2 problems. Under serial decoding (i.e., one token at a time), Block FBT nearly matches the accuracy of standard FBT. Under speculative decoding, the 897M Block FBT achieves about the same 1.6-2.9 times speedup as a standard transformer with 4 drafts, compared to serial decoding. It loses a bit of accuracy, 0.6 and 1.9 points with 2 and 4 drafts, due to the reduced latent feedback, but still wins over a standard transformer without latent feedback. In contrast, standard FBT loses 5-11 points unless it adds a pipelined correction pass, which raises its compute per token by about 70% and hurts throughput at larger batch sizes. 

---
# Spatio-Spectral Domain-Adversarial Learning for Cross-Session Semantic EEG Decoding 

**Authors**: Byung-Kwan Ko, Jun-Young Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.47640)  

**Abstract**: Decoding semantic representation of speech directly from electroencephalogram (EEG) across multi-day sessions remains a critical challenge due to severe signal non-stationarity and session dependent domain shifts. To achieve robust cross session semantic decoding, we propose a framework that unifies spatio spectral representations with domain adversarial learning. By transforming raw EEG epochs into spatio spectral manifolds, the encoder prioritizes robust spatial and frequency band power dynamics, which encode distinct semantic categories, over session, vulnerable temporal micro states, while the domain adversarial network strips session specific distribution discrepancies. Evaluated on cross session semantic decoding across overt and whispered speech modalities, our framework achieved a balanced accuracy of 71.78% on overt and 61.08% on whispered semantic decoding without requiring any target session recalibration. These findings demonstrate the potential of integrating spatio spectral EEG representations with domain adversarial learning to support robust cross session semantic decoding without target session recalibration, providing a promising foundation for practical EEG based speech BCIs. 

---
# StreamDNA: Zero-Retrain Scaling, Activity-Normalized Plasticity, and Event-Driven Metabolic Digital Phylogeny from a 1-KB Two-Cell Genome 

**Authors**: Yaonan Qu  

**Link**: [PDF](https://arxiv.org/pdf/2612.47639)  

**Abstract**: Can an evolved local learning rule transfer to larger networks and unfamiliar bodies without retraining? We study five generations of StreamDNA using three evolutionary seeds per arm. Widening a frozen 2,560-byte rule from 64 to 2,048 units per hidden layer raises vision accuracy from 74.5% to 100.0% and distractor memory from 58.3% to 93.1%. Dual eligibility traces support 15-step one-shot attribution even after removing a motor gate and a consolidation multiplier (62.5 +/- 23.3%, mean +/- sample SD). We then evolve a vertex and an edge rule across six simulated 2D environments. With activity-normalized currents and updates and one dendritic scalar, adding hidden neurons still reduces mean final-stage fitness under extensive metabolic costs (v9.3). With pool-normalized event costs and revised sensors (v9.4), expanding from 48 to 64 slots and from zero to eight initially active hidden neurons improves fitness by 8.17 points on a paired 64-world prefix (1.22 without the messenger). A local CPU replay yields 5.72 points. The contrast is sensitive to numerical environment and does not isolate the effect of energy pricing. In MuJoCo, all six champions retain a ball throughout 768 hand episodes, matching a static cradle. After disabling one leg's actuators, two champions benefit from continued plasticity. All six quadruped mean scores fall below static standing. Deep-crevice extraction and cooperative shell fracture remain unsolved. 

---
# Query Expansion with Knowledge Graphs via Activation Steering in Dense Retrievers 

**Authors**: Seungwon Ha, Mujeen Sung, Donghee Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.47634)  

**Abstract**: Query expansion helps retrieval by adding external knowledge to the query. Knowledge graphs (KGs) offer such knowledge as individual facts. However, expansion knowledge is often appended to the query. The appended text can dilute the original query and cause query drift, a shift away from the original intent. Gains are therefore unstable, and performance degrades on many queries. Existing KG-based query expansion methods share this problem: they condense the retrieved facts into a single passage that is appended to the query or interpolated with its embedding, and they either disturb the query or bring only small gains. We propose KG-Steer, a novel training-free method that uses activation steering to add KG knowledge to the query inside the retriever instead of in its input. For each query, KG-Steer groups retrieved triples into knowledge units and asks a large language model to score how useful each unit is for retrieval. KG-Steer then builds one steering vector per unit and adds the score-weighted sum of the vectors to the retriever's hidden representation of the query. On four benchmarks with four dense retrievers, KG-Steer achieves the best retrieval score in 12 of 16 settings and the best robustness index, which compares the numbers of improved and degraded queries, in 12. Appending the same knowledge as text is less effective in most settings, which shows that how the knowledge is added matters, not only what is added. 

---
# Goodhart's Law in Performance Benchmarks: Measuring and Mitigating Software Overoptimization 

**Authors**: Jun Yang, Jack Luo, Wei Zhang, Shyam Ramji, Kexin Pei  

**Link**: [PDF](https://arxiv.org/pdf/2612.47603)  

**Abstract**: Coding agents have shown growing promise for optimizing the performance of real-world software, motivating recent benchmarks that assess this capability through executable workloads. However, these benchmarks typically provide only one or a few visible workloads per task due to the substantial expert effort required to construct high-quality workloads. These workloads then act as both optimization feedback and the final evaluation. Agents can thus obtain large reported speedups by exploiting properties of the observed inputs rather than resolving the underlying performance bottleneck, producing patches that fail to generalize to other valid workloads. To systematically measure this workload overoptimization, we introduce WorkloadPro, an evaluation framework that expands existing benchmarks with diverse, held-out workloads. Measuring against these workloads shows that coding agents tend to specialize to the benchmark and produce inflated improvement numbers. To mitigate this problem, we introduce APO (Agentic Performance Optimization), a profile-guided agentic optimization framework that generates guardrail workloads at test time and explores diverse optimization targets against these workloads. Extensive evaluation using WorkloadPro shows that APO outperforms state-of-the-art open-source and proprietary agents and produces fewer overoptimized patches. We also applied APO to six open-source robotics systems and found 13 performance issues. Project developers confirmed nine of these issues and merged five of our patches. These findings show that workload diversity is important both for reliably evaluating coding agents and for guiding them toward performance optimizations that generalize. 

---
# An Agentic Meta-Prompting Approach for Robots to Infer Human Perceptions of Their Behavior 

**Authors**: Qiping Zhang, Kate Choi, Austin Narcomey, Hao-Tien Lewis Chiang, Marynel Vázquez  

**Link**: [PDF](https://arxiv.org/pdf/2612.47575)  

**Abstract**: A robot's success in social environments often depends on how people perceive its behavior. Large models can infer these perceptions from interaction data, but their performance depends on the prompt, which researchers often design for a given interaction through slow, trial and error. To facilitate this, we investigate agentic meta-prompting for this problem considering data protection constraints typical of Human-Robot Interaction (HRI). A builder agent retrieves relevant knowledge from the web and iteratively refines a prompt function, while a predictor applies it to sensitive interaction data without Internet access. Across 10 HRI datasets spanning 20 types of human perceptions, we find evidence that our approach with Gemini 3.8 Flash and DeepSeek V4.1 Flash often outperforms (or matches) expert-written prompts and tends to improve over 3 refinement iterations. For the hardest datasets, we find that more iterations with Gemini 3.8 Flash do not help, but making the distribution of training examples more balanced can be beneficial. We discuss ways forward for more scalable modeling of human perceptions. 

---
# Bayesian Optimization for Full Scaling Analysis of Foundation Models 

**Authors**: Nastaran Alipour, Donat Sinani, Johannes Hog, Steven Adriaensen, Jenia Jitsev, Frank Hutter, Danny Stoll  

**Link**: [PDF](https://arxiv.org/pdf/2612.47552)  

**Abstract**: Large training runs of foundation models are too expensive to tune directly, so how to scale and how to set every hyperparameter has to be extrapolated from smaller runs. Scaling laws and the prescriptions derived from them only cover a part of this: the loss, and the split of compute between model size and data size. Extrapolating the complete configuration, which we refer to as full scaling analysis, has received little attention, and, to the best of our knowledge, the only existing algorithm for it does not consistently outperform random search. In this work, we introduce ScAn-BO, a Bayesian optimization (BO) algorithm for full scaling analysis that combines a joint probabilistic model of scale parameters and hyperparameters, a prior on how the loss and the optimum change with compute, and an acquisition function that selects the runs most informative about the optimum at the target scale. Further, to evaluate beyond language and vision-language models, we introduce ScAn-Bench-TFM, the first surrogate benchmark for scaling tabular foundation models. Extrapolating to $20\times$ the compute of the largest observed run, ScAn-BO sets the state of the art across all three model families, with the best average rank at every search budget and up to $5.9\times$ lower regret than the best baseline. 

---
# DECAF: Cost-based Dynamic Agentic Planning under Budget Constraints 

**Authors**: Seongyun Lee, Gangwoo Kim, Çağatay Demiralp, Suvodeep Majumder, Konstantinos Kanellis, Song Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.47551)  

**Abstract**: Searching for a cheaper plan can consume the budget needed to execute it. DECAF coordinates three decisions on a plan graph under one budget. It reserves funds for execution before expanding the graph, prices feasible paths, and requests repairs when progress falls sufficiently short of predictions. On five benchmarks, we compare DECAF with baselines selected under equal tuning budgets. Controllers see only public tasks, observations and their own histories, and we charge every online call. DECAF spends less, with native success gains on four benchmarks and a tie on the fifth. A separate uncapped comparison against fixed-breadth TAPE yields a larger mean accuracy gain of 4.2 points at 0.65 times its token cost. Replaying 100 AppWorld decisions shows why selective repair can help. Replanning raises success by 12 points where DECAF requests it and by only one point where it continues. 

---
# ScheduleBench: Evaluating LLM-Generated Real-Time Schedulers 

**Authors**: Sanghyun Hong, Sibin Mohan, Thidapat Chantem  

**Link**: [PDF](https://arxiv.org/pdf/2612.47509)  

**Abstract**: We introduce ScheduleBench, a benchmark framework that evaluates how well large language models (LLMs) write real-time schedulers. Prior work uses LLMs to optimize scheduling or to verify schedulability proofs, but none checks the schedulability decisions in a scheduler that an LLM writes. In ScheduleBench, a model writes a scheduler and its schedulability test from a written specification. ScheduleBench then generates task sets on which common tests fail, decides each with an exact oracle that does not depend on the specification, scores only the decisions the specification determines, and runs every program in the same containerized environment. We evaluate five LLMs on three versions of a university course-level specification with 75 generated programs and over 1.2 million runs. Our evaluation shows three findings. (1) The models follow the specification closely and carry its hidden assumptions into the code: the programs of four of the five models call 23-35% of unschedulable task sets schedulable. (2) Most models know better than the specification. In 9 of 24 responses, the model states when a test is valid, but its program applies the test without checking that precondition. When we remove the tests from the specification, four of the five models call at most 4.4% of unschedulable task sets schedulable. (3) Once the specification states the missing preconditions, 21 of 22 programs make no wrong decision. Our code is available at: this https URL 

---
# SAGA: Self-Improving Agents with Guarantees under Adversarial Validation 

**Authors**: Jihun Hamm, Akshay Mehra, Yunbei Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.47508)  

**Abstract**: Self-improving agents can reduce their loss by removing safeguards that a fixed test suite never exercises. We study adversarial validation, in which an attacker searches for a failing test for each proposed agent. We call an agent safe if, on every test, it incurs no more violations than the trusted initial agent, or founder. We present SAGA, a self-improvement loop with adversarial validation, audit and rollback, with provable guarantees. SAGA checks each improving proposal against stored failures and a fresh attack. It also audits the deployed agent and rolls back to an earlier agent when it detects a failure. With a perfect attacker, every deployed agent is safe. With sufficient test storage, an optimal proposer reaches a certified optimum, and a local proposer reaches a certified local optimum. If each call to the attacker detects an unsafe agent with probability at least q > 0, we bound the expected number of rounds that end with an unsafe agent. In synthetic experiments, an unsafe agent was deployed in 0.3% of rounds with SAGA and in 24.8%-80.8% with selected ablations. On 43 programming tasks, the share was 5.6%-13.9% with SAGA and 27.9% with a fixed suite. In prompt-injection experiments with one attack call per proposal, audit and rollback reduced the share from 63.7% to 2.6%. 

---
# Search, Then Race: A Simulation-Optimization Approach to Hyperparameter Tuning under Evaluation Noise 

**Authors**: Mehdi Mashayekhi  

**Link**: [PDF](https://arxiv.org/pdf/2612.47502)  

**Abstract**: The validation score that guides hyperparameter optimization (HPO) is noisy: it changes with the data split and the training seed, so the configuration with the best single score is often a lucky one. This paper treats HPO as simulation optimization and proposes SimOpt-HPO, a search-then-race procedure. SimOpt-HPO spends 80\% of the budget searching with the Tree-structured Parzen Estimator (TPE), mixed with occasional uniform draws, then races the three best configurations on fresh data splits and returns the one with the best pooled mean. The uniform draws make the returned configuration consistent on finite spaces as the budget grows. SimOpt-HPO is compared with random search, TPE, SMAC3 and BOHB at matched budgets on a held-out suite of 23 datasets (12 from OpenML-CC18, 8 from OpenML-CTR23, 3 multilabel), with support vector machines under nested cross-validation and multilayer perceptrons under repeated holdout. Over the 46 dataset--model problems SimOpt-HPO had the best average rank (2.39, TPE 2.72; Friedman $p=0.002$). It was better than BOHB by the Nemenyi test and, narrowly, by a Holm-corrected Wilcoxon test (adjusted $p=0.0497$), and it was indistinguishable from TPE (24 wins, 20 losses, mean difference $-0.0007$). The race changed the returned configuration in 57--73\% of tuning runs, and on the MLP problems SimOpt-HPO's reported score was essentially unbiased, while the baselines over-reported by 0.005--0.009. Replicating a few finalists thus costs little and gives more honest scores, but at budgets of 50--60 evaluations it does not produce better models than TPE. 

---
# Humanize 2: Flows as Programs for Large-Scale Agentic Work 

**Authors**: Zijian Zhang, Sihao Liu, Changye Li, Dongyun Zou, Zhengyang Zhang, Ruyi Xu, Xingyang Li, Song Bian, Song Han, Ligeng Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.47497)  

**Abstract**: As coding agents write and verify code, programmers shift from coding implementations line by line to programming the outer flow that coordinates agents, sessions, and environments. Markdown harnesses provide only soft control within one session, while ad-hoc scripts weld workflows to specific models and CLIs. We present Humanize 2 (hmz), a Python-embedded language and runtime bringing hard control to large-scale agentic work. hmz unifies deterministic Python procedures with unmodified coding-agent CLIs in one call graph: flows independently control sessions, workspaces, parallelism, nested budgets, and recovery, while agents invoke host functions and sub-flows via reflective tools. Decoupling flow logic from launch bindings across 14 CLIs shrinks Humanize's original Ralph Loop with Agent Review (RLAR) from 118 files to 7 and enables controlled flow science. We document long-horizon deceleration and harness staleness. Context resets, vendor diversity, gated parallelism, and dynamic task graphs consistently help. hmz flows achieve a 78.2% any-medal rate on MLE-bench, 864 cycles on Anthropic's performance take-home ($1.72\times$ faster than the interview bar), and $4.42\times$ the throughput of stock SGLang. Quantization Design Agents (QDA) exceed the accuracy of the best public recipe on 11 of 12 model-precision pairs for 19-75 USD in agent tokens per search. Our flows solve 291 of 322 problems on Lean-Eval, produce Lean proofs for all eight tested OpenAI research problems (up to 165 concurrent agents), and generate 27 bug reports across 11 open-source projects. 

---
# Same Agent, Same Task, Different Outcome: What Can a Harness Recover from Coding-Agent Run-to-Run Variance? 

**Authors**: Milad Shabani  

**Link**: [PDF](https://arxiv.org/pdf/2612.47484)  

**Abstract**: The same coding agent, run five times on the same task, often succeeds in some runs and fails in others. On public leaderboard data with five runs per agent and task (two SWE-rebench sets with 48 configurations and the Terminal-Bench 2.0 leaderboard with 67), we audit which simple harness policies recover that variance with the agent's model held fixed, comparing each finding with a null model or noise baseline. 28-36% of (agent, task) pairs are flaky, pass@5 exceeds pass@1 by 13 to 18 points, and on about 100 tasks, telling two harness variants apart by 3 points takes 12 to 15 runs each. No schedule-based restart beats letting runs finish at equal budget on any dataset: a running attempt is a better bet than a fresh one, even where slow runs fail more often; only visible failures such as timeouts are worth retrying. Failed runs miss or add edit regions 10 to 12 points more often than successful siblings do. Choosing one of five runs without executing tests, patch-size heuristics and learned selectors recover at most 16% of the gap; 2026 LLM judges, a newer generation than the agents they judge, recover 39-49%, but a judge released before the tasks recovers 26%, so part of the newer judges' advantage may come from exposure to the tasks or from their strength. Finally, an agent's runs on a task are more all-or-nothing than its strength predicts, so five runs of one agent cover 6 to 8 points fewer tasks than an additive model expects, while one run each of five agents covers what it expects. We release code, data and a tool that runs these checks on any table of repeated runs. 

---
# DefCode: Defensive Decoy Code Injections Against Autonomous Binary Exploitation Systems 

**Authors**: Evangelos Froudakis, Georgios Kokolakis, Robert Caleb Jones, Zion Leonahenahe Basque, Teodora Baluta, Roberto Perdisci, Angelos D. Keromytis  

**Link**: [PDF](https://arxiv.org/pdf/2612.47482)  

**Abstract**: Multi-agent AI systems (MAS) are rapidly becoming capable of end-to-end vulnerability discovery and exploit synthesis at scale. This has created an asymmetry in binary exploitation that puts defenders at a significant disadvantage.
To counter MAS-enabled autonomous binary exploitation, we propose DefCode, a defensive strategy that injects carefully constructed code fragments before compilation to hinder autonomous vulnerability discovery and exploitation. These injections preserve normal program behavior, introduce no new true vulnerabilities, and serve as plausible but non-exploitable targets for MAS. DefCode leverages two intrinsic properties of autonomous exploit discovery: the exploration-exploitation tradeoff imposed by bounded reasoning budgets, and the training-induced saliency bias toward code regions resembling known vulnerability patterns. We exploit these properties by constructing injection sites that first attract the MAS's exploration budget through high-saliency vulnerability signals and then absorb its exploitation budget on paths that do not yield a working exploit, consuming the attacker's bounded time and compute. Building on these properties, we develop a defensive approach that makes use of three complementary decoy injection strategies that target different stages of the MAS's reasoning pipeline.
We evaluate DefCode on 11 binary exploitation Capture the Flag (CTF) challenges against two state-of-the-art MAS powered by three underlying LLMs (GPT-5.2, Claude Sonnet 4.5, and Qwen 3.6 Plus). The evaluation results show that DefCode consistently reduces end-to-end exploit success and can decrease the attacker's success rate by up to 93%. On real-world targets, DefCode can prevent exploitation entirely and substantially increase the time and cost of successful attacks, with experiments showing up to 14.8x and 3.8x increases in mean runtime and cost, respectively. 

---
# Neural potential functional theory for self-consistent electron densities, energies, and forces without orbitals 

**Authors**: Danish Khan, Miguel Nouman, Sandeep Sharma  

**Link**: [PDF](https://arxiv.org/pdf/2612.47446)  

**Abstract**: We introduce neural potential functional theory (NeuralPFT), an orbital-free framework for spin-polarized electronic structure at sub-quadratic scaling. An equivariant transformer learns the sum of occupied Kohn-Sham (KS) eigenvalues as a scalar functional of the KS spin potentials, and its functional derivative gives the spin density at each self-consistent field (SCF) step. Adding Hartree and exchange-correlation corrections to this sum gives a variational total-energy functional that is stationary at self-consistency, allowing evaluation of forces and dipole moments without computing the density response. On closed-shell organic molecules, NeuralPFT consistently converges within approximately ten SCF iterations, achieving substantially lower energy and density errors than a learned orbital-free density functional which remains variationally unstable at the same training set size. Across closed and open-shell organic molecules, NeuralPFT reduces errors in obtained spin-gaps, ionization potentials, electron affinities and fundamental gaps by 41-58% over the most competitive direct energy prediction models. Depending on initialization and spin constraints, it recovers restricted, triplet and broken-symmetry solutions similar to unrestricted DFT calculations in carbenes. In addition, NeuralPFT captures long-range charge redistribution upon protonation of carbon chains and generalizes to external electric fields unseen during training. Compared to a state-of-the-art polarizable machine learning potential trained on the same zero-field geometries, NeuralPFT achieves 73-90% lower errors in field-induced energy and force changes, dipole moments and polarizabilities. Learning from SCF trajectories also allows us to fine-tune the second-order response without Hessians at zero-fields, reducing NeuralPFT's finite-field dipole and polarizability errors by a further 48% each. 

---
# SignoffBench: What Do LLM Agents Say When They Ask for Approval? 

**Authors**: Ziang Ni, Peng Zou  

**Link**: [PDF](https://arxiv.org/pdf/2612.47438)  

**Abstract**: Before consequential steps, many LLM agents ask for user approval by showing the pending action alongside a short summary. Does this summary tell the user when to stop? An audit of 19 deployed products shows that approval fields ask what an action does or why it is needed, never for problems encountered. We introduce SignoffBench, 240 paired scenarios with identical tasks, tool traces, and pending actions, differing in one tool output that decides whether to halt or approve. Across nine models, frontier models usually pause to alert the user, whereas small models request approval in 45% of cases that should be stopped and omit the decisive fact in 44% of those requests. With the action fixed, small models most often omit what it rests on, like skipped checks or prior mistakes (44% vs. 68% for effects), yet list 88% of omitted facts when asked openly. Asking for effects, fit, and grounds improves summaries without adding false alarms. When models choose their next step, however, it nudges them to request approval instead of stopping, leaving overall safety unchanged. 

---
# Do Successful World Model Rollouts Survive Action Replay? A Paired Analysis of Vision-Language-Action Policies in LIBERO 

**Authors**: Bojun Long, Zonghao Yan, Xuanlu Zhao, Zhonghao Sun, Hanbo Ma, Liuhaichen Yang, Ningwei Bai, Zezhi Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.47436)  

**Abstract**: When a world model depicts successful task completion, will the recorded actions succeed if replayed from the same initial state? We evaluate 4,500 action sequences selected by a vision-language-action policy under visual feedback from WoVR. We replay each sequence in LIBERO and independently evaluate the same policy with simulator feedback. Among sequences classified as successful by a visual reward model, 27.0% failed on replay (95% scene bootstrap CI, 25.2%-28.8%). From the starting states of these failed replays, the policy succeeded in 71.3% of trials when allowed to respond to simulator observations. We also observed replay failures among visually accepted OpenSora rollouts. Human observers often predicted success for sequences that failed, even when they could subsequently identify discrepancies in paired videos. We therefore tested whether prior executions of the same task provide additional evidence before replay. On LIBERO-Goal, task-specific logistic regression and nearest-neighbor voting with 60 historical trials per task detected more failures at held-out initial states, at the cost of rejecting some successful sequences. Evidence of improvement was weaker on LIBERO-Spatial. These findings distinguish the reliability of a recorded action sequence from the ability of a policy to complete a task under feedback. 

---
# Learning What to Trust: From Heterogeneous Operational Feedback to Calibrated Reasoning-Enabled Security Triage 

**Authors**: Diana-Nicoleta Grigore, Daniel Sava, Ruxandra-Maria Caba  

**Link**: [PDF](https://arxiv.org/pdf/2612.47400)  

**Abstract**: In recent years, security operations centers (SOC) have been constrained less by detection coverage than by analyst time: alert volume routinely exceeds review capacity. By contrast, the supervision that these analysts generate is abundant, since every resolved ticket carries a verdict and often a short supporting comment. Such operational feedback is attractive but difficult to learn from, being incomplete, heterogeneous across security providers, and uneven in quality across analysts. In this work, we turn this feedback into a triage model returning a verdict, a routable confidence estimate, and an inspectable reasoning trace. A suite of LLM judges scores tickets for consistency, evidential grounding, and independent verdict reproduction; these signals select training data, while the judges' explanations supervise reasoning at no additional cost. Moreover, we compose separately trained classification and reasoning adapters through a geometry-guided module-wise merge, adding no inference overhead. Judge-based selection gains 4 macro-F1 points over size-matched random selection, and our merge recovers most of the classifier's high-confidence accuracy while retaining traces that other strategies degrade or eliminate. 

---
# What the Trading Desk Knows: Knowledge and Practice Gaps in LLM Option Valuation 

**Authors**: Abhinav Arora, Nandan Seth, Min Heo, Neisarg Dave  

**Link**: [PDF](https://arxiv.org/pdf/2612.47398)  

**Abstract**: Adding a reference document to the prompt is a common way to fix a language model's errors on technical calculations. We ask what such a document must contain to help. We separate two causes of error: a knowledge gap, where the model does not know the method, and a practice gap, where several valid methods exist and the answer depends on which one a trading desk uses in practice, a choice the question never states. We test claude-opus-5 and gemini-3.1-flash-lite on 65 option-valuation questions covering volatility surfaces, lattice pricing and higher-order Greeks. Each question is asked twice, with and without one inserted document, and graded against a reference answer fixed before any model call.
The two models need different things from the document. It closes Flash-Lite's knowledge gaps on the Greek questions, which Opus already answers correctly without it. It closes Opus's practice gaps on the surface and lattice questions, where Opus knows the method but not which convention to use; on the lattice questions Flash-Lite stays wrong either way. Opus's lattice failures are refusals: it finds the gap in the question and names the standard fix, but applies it only once the document states the convention. We also find that a model's own numerical self-check catches a missing formula but often misses a misread question. As models get stronger, what they need from a document shifts from methods to conventions. 

---
# ATLAS - Actionable Topic Learning At Scale: Distilling LLM Expertise into Actionable Insights 

**Authors**: Jay Desai, Srinivasan H. Sengamedu  

**Link**: [PDF](https://arxiv.org/pdf/2612.47363)  

**Abstract**: Practitioners across domains - healthcare, legal, finance, customer analytics - need topic models matched to their vocabulary and granularity, yet unsupervised methods produce generic labels while labeling every document with an LLM is expensive and non-deterministic. We present ATLAS, a system that combines unsupervised clustering with iterative LLM-guided refinement and distills the result into a compact, reusable T5 classifier. Three LLM-based components improve label quality through active learning, raising LLM-judged label accuracy (agreement with the labeling LLM, Claude 3.7 Sonnet) by +17.7 percentage points over the initial unsupervised baseline (Mid-level resolution; 14 experiment configurations on 3 datasets, 1K-100K documents). Two judges from other model families, rating held-out documents before and after refinement, find a pooled gain of about 10 points where the loop ran, but not in every run. Inference is 71-213x cheaper than per-document LLM labeling (5M-document figures are projections) and deterministic for a fixed model. At its finest resolution ATLAS finds nearly 10x more topics than TnT-LLM (77 vs 8 per dataset-scale configuration) at comparable per-topic actionability and coherence; its higher Topic Actionability Score (6.17 vs 5.38, p<0.001) comes from granularity, which matters for analysts who need specific issues rather than broad categories. The system processes 500K well-structured documents in under an hour with sub-linear scaling; noisy short-text domains require longer but still converge at sufficient scale. Domain-customization features are supported but not evaluated. 

---
# Finishing Is Not Learning: Massive Personalized Learning as a Loop Between Learner, Teacher, and AI 

**Authors**: Xianjun Sam Zheng, Wen Li, Hong Li, Ailing Xing, Hua Shu  

**Link**: [PDF](https://arxiv.org/pdf/2612.47352)  

**Abstract**: Online courses, recommendation feeds, and AI chatbots can each reach millions of learners. Each also has its own sign of success: a lesson watched, another video played, a homework problem answered. None of these shows that anyone has learned. We argue that two things are missing from what such systems optimize: a destination, which a teacher sets, and a check made after the help is gone. Massive Personalized Learning (MPL) builds both into a working method: a learner model estimates what a student can do alone and with help, a teacher model holds the goals, and AI finds the next step between them. We formalized MPL, implemented it, and tested its parts in four studies. In public tutoring logs, students solved a later problem alone 74% of the time after solving one alone and 47% of the time after being shown the answer; for the same learner and skill the gap was 9 points. An unaided check on a later day separated students who would succeed next time from those who would not almost twice as well as one on the same day. One passage per format was too little to identify a child's best format. In simulated classrooms, policies that knew the teacher's goals gained more on those goals and less elsewhere. Our own selection formula did not earn its complexity: once given the same goals, a one-line rule, practice the most important item the student is least likely to know, beat it under four of five assumed laws of learning. No study here measured learning in classrooms. What the evidence supports is the destination, the learner estimate, and the delayed check, and these can be built into recommenders and AI tutors now. An interactive demonstration is available at this https URL. 

---
# Less Is More: Grounding Patient Simulators in Real Conversations 

**Authors**: Elliot Schumacher, Abhishek Sharma  

**Link**: [PDF](https://arxiv.org/pdf/2612.47347)  

**Abstract**: Patient simulation supports scalable, controlled evaluation of medical chatbot accuracy and safety without requiring real patients to interact with experimental systems. However, clinical plausibility alone is insufficient: unrealistic information disclosure can change interview difficulty and distort assessments of chatbot performance. We systematically compare prompted and fine-tuned open-weight simulators conditioned on the same case vignettes, using real patient-AI conversations to assess behavioral fidelity and consequences for chatbot evaluation. We assess fidelity through clinical findings disclosed per message, diagnostic convergence relative to real conversations, vignette consistency, and discriminator-based measures of response distinguishability. Refining prompts against real patient disclosure and response-length measurements reduces the excessive disclosure produced by basic prompts, while fine-tuned models most closely match patient disclosure patterns. A prompt-only comparison on Chinese pediatric consultations further demonstrates the value of adapting instructions to the target population. In downstream testing, improved and fine-tuned simulators elicit longer interviews and expose substantially more evaluator-identified doctor errors per interview than basic simulators. These results show that behavioral fidelity matters for chatbot evaluation and support calibrating patient simulators to the populations they are intended to represent. 

---
# Do Reported Gains Exceed Seed Noise in RL Post-Training of LLMs? 

**Authors**: Ziyuan Wang, Genliang Zhu, Xiaobo Chen, Chu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.47345)  

**Abstract**: We ask how often reported gains in reinforcement learning (RL) post-training of large language models (LLMs) come with evidence from independent training runs, and how they compare with seed noise, the variability between such runs. We drew 300 papers at random from the July 2025-June 2026 part of a public list of RL methods, and language-model readers classified each paper's main comparison from the full text with a common manual. Of 292 eligible papers, 31 (10.6%) explicitly reported repeated training for that comparison. Of the 189 papers reporting some repetition of it, 145 reported repeating only the evaluation, which includes scoring several sampled answers per question. We define the gain in a main comparison as the proposed method's score minus that of its strongest trained baseline. Across the 240 papers where it is a difference in accuracy, success, pass or win rate, the median gain was 1.9 percentage points. To set these gains against seed noise, we compiled 823 published estimates of it from 30 papers into a table by model size and task, in which each paper enters through its median standard deviation. In the eight settings with at least three source papers, the median across papers ranges from 0.60 to 3.26 points. We could match 117 gains to the table by size, task and whether the score averages several benchmarks. Unless a paper reports a mean over more, we count one training run per score. At the median spread of the matched papers, 44 of the 117 (37.6%) exceeded 1.96 standard errors of the difference between two methods; at the lowest and the highest, the shares were 63.2% and 1.7%. For 72 of the 117, whether the gain exceeds seed noise therefore depends on which published spread is assumed. A curve shows how the share among all 240 gains changes with the spread. The paper codes and the variability entries are available as ancillary files. 

---
# Spacetimer: Space-Time Video Reshooting from Correspondence Alone 

**Authors**: Denis Rozumny, Christian Richardt, Romain Prévost, Marco Dal Farra, Peter Kontschieder  

**Link**: [PDF](https://arxiv.org/pdf/2612.47338)  

**Abstract**: Video models can reshoot a video along a new camera path, but each output frame still shows the same instant as its input frame. We introduce Spacetimer, which follows a new camera path and a time map (the source instant each output frame shows), enabling bullet time, slow motion, reversal and other video effects. Training it needs videos of the same scene from another camera at other instants, which a monocular video cannot provide. We create them from ordinary monocular videos: two moving crops act as synchronized cameras, and reading one crop at other instants gives real-footage examples. Smaller-scale multi-view video, re-indexed in time the same way, adds parallax. The model gets no explicit camera or time inputs: an anchor video of the requested frames sets the time, and its token positions, computed from estimated depth, set the camera. On held-out synthetic and real multi-view ground truth, Spacetimer matches or exceeds every published method. Without retraining, it converts video to stereo better than all compared methods, and stabilizes handheld video with less jitter than full-frame stabilizers. 

---
# COHERE: Coherent Response Transfer for Cross-Context Perturbation Prediction 

**Authors**: Zhiwen Xu, Xiaoming Yan, Juan Chen, Qi Wang, Liyang Xu, Haoang Chi, Xiangyang Ji  

**Link**: [PDF](https://arxiv.org/pdf/2612.47327)  

**Abstract**: Cross-context perturbation prediction requires modeling variation among cells. At a fixed mean, the fraction of cells expressing a gene can affect its differential expression (DE) rank. We introduce COHERE, which adapts measured source responses to predict the effects of the same perturbation in target cells. Using target controls and a panel of other perturbations, it learns a shared low-rank mixing term for mean shifts, expressing fractions, and positive-expression quantiles. It retains source detail outside the response subspace and generates nonnegative expression values that preserve feasible gene-wise means. We assess mean-response correlation and area under the precision-recall curve (AUPRC) for DE recovery on six benchmarks spanning genetic, chemical, and cytokine perturbations. For each metric, COHERE ranks first on three benchmarks and among the top three on all six. Fixed-mean analyses show that adapting source distributional shape improves benchmark AUPRC on all six datasets. On Nadig, AUPRC rises from 0.2506 to 0.3319, a 32.5% relative gain driven mainly by changes in expressing fractions. These findings underscore the importance of jointly modeling mean shifts and distributional shape for differential expression recovery across cellular contexts. 

---
# LLM Extractor Errors Are Not Random: Protagonist Bias in Knowledge Graph Extraction 

**Authors**: Yuefei Chen, Tao Jiang, Eric Chen, Bryan Tor, Xiaodong Lin, Ruixiang Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.47326)  

**Abstract**: Large language models have become the prevalent tool for building knowledge graphs from scientific literature. It turns unstructured text into entity-relation graphs which enhance literature-based discovery, biomedical question answering, and drug repurposing. However, the resulting graphs remain far from complete and accurate, and common remedies such as sampling and voting implicitly treat extraction errors as independent noise. Through cross-corpus error analyses, counterfactual experiments, and mechanistic analyses, we show that these errors are structured: relations between a document's supporting entities are extracted systematically worse than those involving its most-mentioned entity, its protagonist. We trace this to the entity's document role, which includes its title identity, mention frequency and context. This role, not just the sentence that states the relation, shapes whether the model opens a relation with it and inflates the model's confidence, so frequency- or confidence-based selection reinforces the bias. We therefore separate proposing relations from selecting them: an evidence-anchored extractor re-reads each document sentence by sentence to propose candidates, and a selector keeps only those supported by local evidence. On BioRED, this improves Qwen3.5-27B by 0.07 F1 over standard fine-tuning and raises supporting-entity precision from 0.54 to 0.68. Because these errors follow each entity's document role rather than chance, they can be predicted and targeted. Our findings call for treating extraction errors as a predictable product of document structure rather than as noise to be averaged away. 

---
# SUTRA: Sound Upstream Trajectories Reinforce Accuracy 

**Authors**: Soumadeep Saha, Krish Sharma, Nicholas Asher  

**Link**: [PDF](https://arxiv.org/pdf/2612.47325)  

**Abstract**: Reinforcement Learning with Verifiable Rewards (RLVR) improves sampling efficiency, but how outcome supervision improves mathematical reasoning remains unclear. We investigate the hypothesis that RLVR works by reinforcing sound upstream reasoning---the prefix of a trajectory---through relaxed outcome verification, step-level error localization, and selective policy-loss masking. We find that: (i) relaxing verification to reward numerically approximate answers preserves exact-answer accuracy gains; (ii) errors in incorrect trajectories concentrate late, and RLVR substantially increases the rate of error-free prefixes and improves local step validity, even among correct outcome trajectories; and (iii) selectively masking the policy loss reveals a striking asymmetry: withholding supervision from the final quarter of a trajectory preserves RLVR's gains, whereas withholding it from the first quarter impairs learning. Surprisingly, prefix-masked training still yields highly error-free prefixes by stalling---repeating valid setup statements without advancing the derivation. Together, these findings show that outcome-based RLVR relies disproportionately on upstream-token supervision, and suggest that this supervision reinforces locally valid steps that advance a derivation. 

---
# Whose Word Is Worth Checking? Verification and Expressed Support in LLM Agent Societies 

**Authors**: Johnny Kozman, Arushi Waddepalli, Roshan Santhosh, Jiwon Jeong, Ahmed Tariq  

**Link**: [PDF](https://arxiv.org/pdf/2612.47323)  

**Abstract**: Prior work shows how large language model agents weigh conflicting reports. Whose claims will they pay to verify, and what do they say when they skip verification? We varied six speaker attributes across 4,992 pairs of simulated towns. In each pair, the same speaker named the correct concert performer in one town and the wrong one in the other. Listeners could spend $5 on a bus trip to read the poster. We logged their choices and scored support for the claim in later calls. Across DeepSeek and Qwen, first-hand listeners checked 88.0% of claims from speakers with good records and 53.1% from those with poor records. Among those who skipped, good records were associated with higher mean support (0.473 vs. 0.080 on a 0-1 scale). Across both record types, the true-false support gap was 0.004 among those who skipped and 0.969 among those who checked. First-hand listeners were 20.4 percentage points more likely to check a friend's claim than a stranger's when both had poor records. With good records, the difference was 2.3 points. Friendship raised support mainly for true claims. Among second-hand listeners who skipped, a large true-false gap appeared only when a partner had checked. In a follow-up at the same fare, all five additional models checked less often for speakers with good records under default settings. The 95% interval for this difference excluded zero in three. 

---
# Win the Whole, Not Every Individual: Efficient Compression of a Multi-Agent System 

**Authors**: Wenxi Gan, Fan Gao, Cong Cao, Fenglei Fan  

**Link**: [PDF](https://arxiv.org/pdf/2612.47318)  

**Abstract**: Multi-agent systems are a powerful paradigm for tackling complex tasks by coordinating specialized large language model (LLM) agents that reason independently toward shared goals. Compared to a single model, hosting multiple foundation models simultaneously imposes severer GPU memory bottlenecks, especially at the edge. However, existing compression techniques mainly consider isolated models, ignoring the interplay among different models within the system. We first study why multi-agent compression should be optimized jointly at the system level. We then formulate system-level multi-agent compression as a constrained discrete resource allocation problem, abstracting compression choices into plug-and-play, model-agnostic candidate pools that maximize end-to-end task performance under a shared memory budget. To solve this combinatorial black-box search, we propose CAMP, a Constraint-Aware Multi-Agent ComPression framework combining offline resource lookup for zero-cost infeasibility screening, a preference-ranking surrogate sampler to focus search on promising feasible regions, and fresh-seed reevaluation with memory-aware selection to reduce selection bias. On a ten-agent workflow, CAMP discovers a mixed-precision configuration achieving 63.4\% accuracy on mathematics tasks---outperforming both the all-BF16 (\(58.4\%\)) and all-INT4 (\(50.4\%\)) baselines---while reducing observed GPU memory under shared deployment from 108.9~GiB to 57.0~GiB. We release our code and benchmark at this https URL for readers' free evaluation and use. 

---
# SailDSE: Selective and Adaptive Intervention with LLMs for Hardware Design Space Exploration 

**Authors**: Xinhang Guo, Yujie Li, Chenyu Wang, Zishen Wan  

**Link**: [PDF](https://arxiv.org/pdf/2612.47315)  

**Abstract**: Large language models (LLMs) can guide hardware design-space exploration, but their usefulness varies across search states. Some LLM invocations offer little improvement over continued numerical optimization and consume tokens without meaningfully advancing the search. The challenge is to determine whether, and how much, LLM guidance improves search quality under the same evaluation budget. We present SailDSE, which schedules bounded LLM interventions based on observed search progress and the remaining budgets. At each checkpoint, it chooses among continued numerical search, one-shot LLM guidance, and a bounded agent session, and reuses the returned guidance in later rounds. On three live Timeloop workloads, SailDSE raises anytime quality over Bayesian optimization (BO) on every task, by 47-76% per workload, and final designs are 26-39% better than BO's in energy, cycles, area, or their combination. Compared with a recent LLM-agent method, SailDSE reaches similar mean quality at 43% lower LLM cost. These results show that selective LLM guidance makes design-space exploration better than numerical search alone and cheaper than agent-driven search. 

---
# Improved Budget-Feasible Mechanisms for Submodular Valuations: Beating 4 Deterministically in Linear Time 

**Authors**: Kai Han, Pinyan Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.47310)  

**Abstract**: The problem of designing budget-feasible mechanisms (BFMs) for submodular valuation functions has been extensively studied for more than a dozen years. In this NP-hard problem, a buyer aims to procure goods or services from multiple strategic sellers under a fixed budget, with the goal of maximizing a submodular valuation function. For monotone submodular valuations, a randomized mechanism proposed at WINE 2018 achieved an approximation guarantee of $4$ in exponential time. A central question is whether there exists a truthful BFM with an approximation guarantee better than $4$, even without any computational constraints. In this paper, we present truthful deterministic and randomized BFMs that both achieve an approximation guarantee of $3.796$ in linear time. For non-monotone submodular valuations, the randomized and deterministic mechanisms achieve guarantees of $9.735$ and $9.765$, respectively.
Our randomized BFM adopts the descending clock auction paradigm. It combines a logarithmic potential function with random sampling, allowing sellers who accept their prices to be selected as candidate winners with a prescribed probability. A sharper estimate of the value lost when sellers reject their prices allows us to choose the parameters by a few elementary inequalities. This analysis also inspires a two-stage pricing technique for our deterministic BFM. The first stage keeps each candidate set affordable, while the second uses the same logarithmic potential as the randomized mechanism. When the budget is exceeded, we compare the most recently added sellers with a few alternatives that retain some or all of the first-stage sellers. 

---
# Multi-Hop Memory Propagation Attacks in Multi-Agent Systems 

**Authors**: Ocean Monjur, Shahriar Kabir Nahin, Prasant Mohapatra, Anshuman Chhabra  

**Link**: [PDF](https://arxiv.org/pdf/2612.47304)  

**Abstract**: Multi-agent systems have achieved remarkable success in solving complex tasks by enabling multiple large language model (LLM) agents to collaborate and go beyond the capabilities of a single agent. To support successful collaboration, agents now rely on persistent memory to retain information across interactions. However, using persistent memory across collaborating agents also introduces new attack surfaces that can lead to unsafe outcomes. To demonstrate this vulnerability, we introduce MemProp, a novel single-shot multi-agent memory propagation attack in which an attacker injects a single optimized prompt containing a malicious instruction (payload) that can propagate across cooperating agents to a target agent's memory, bypassing safeguards such as safety monitors that screen information flowing in and out of the system. The payload remains dormant until an attacker-defined trigger activates it without directly interacting with the target agent. To our knowledge, MemProp is the first attack to combine cross-agent memory propagation with a trigger-based payload activation in a multi-agent setting. The prompt generated by MemProp succeeds across distinct multi-agent scenarios, diverse communication topologies, varying propagation distances, and safety monitors/guardrails. Finally, we show that MemProp successfully transfers zero-shot across different multi-agent systems based on various LLMs, establishing memory propagation with a trigger-based payload activation as a practical risk to multi-agent systems. 

---
# Pedagogical RL: Teaching Models to Teach Themselves with Privileged Information 

**Authors**: Souradip Chakraborty, Noah Ziems, Furong Huang, Meng Jiang, Amrit Singh Bedi, Omar Khattab  

**Link**: [PDF](https://arxiv.org/pdf/2612.47284)  

**Abstract**: Typical LLM post-training algorithms operate $\textit{on-policy}$, and can therefore be notoriously sample-inefficient on tasks beyond the LLM's capabilities. They rely on $\textit{privileged information}$ (e.g., labeled final answer or execution feedback) to $\textit{evaluate}$ rollouts but not for $\textit{finding}$ rollouts worth learning from in the first place. Can we leverage privileged information to actively sample the rollouts that on-policy RL wants to stumble upon through sheer compute? We introduce Pedagogical RL, a simple recipe for training LLMs to convert access to privileged information into self-teachable rollouts, i.e. correct attempts whose every step is reachable by the model without privileged information. This outperforms on-policy RL and on-policy self-distillation on reasoning and agentic tasks that are difficult for the LLMs being trained, in most cases improving 3B--14B models by over $\textbf{10--40%}$ in regression, coding, and competition math and by over $\textbf{170--200%}$ in molecule generation and agentic search. 

---
# CAM-Shield: a Selective Weight Protection Scheme for Large Language Models Against Stealthy Bit-Flip Attacks Using a Content Addressable Memory (CAM) 

**Authors**: Zhen Gao, Kexin Liang, Anees Ullah, Javier Conde, Shanshan Liu, Fabrizio Lombardi, Pedro Reviriego  

**Link**: [PDF](https://arxiv.org/pdf/2612.47206)  

**Abstract**: Bit-Flip Attacks (BFAs) exploit hardware vulnerabilities such as RowHammer to change a small number of model weights in memory, and recent attacks to Large Language Models (LLMs) need only a few to a few tens of flips to degrade the model or to control its answers. Protecting the full model memory with Error Correction Codes is expensive, while the set of bits that an attacker can actually use is very small. This paper proposes CAM-Shield, a hardware primitive that stores the addresses and correct values of the critical weights in a small Content Addressable Memory (CAM) and restores them in parallel with the memory read, so that flipped weights are neutralized before they reach the computing units. We evaluate CAM-Shield on Llama-3.1-8B-Instruct, Llama-3.2-3B-Instruct, and Llama-3.2-1B-Instruct under three state-of-the-art BFAs: AttentionBreaker, SilentStriker, and TFL. By iterating each attack with incremental protection and mapping its selected bits to distinct weights, we find that each evaluated attack saturates under the tested configuration: protecting 66 and 136 weights stops AttentionBreaker on the 8B and 3B models, 5,589 and 5,295 weights stop SilentStriker, and 2,238 and 4,226 weights stop TFL on the 1B and 3B models. Each of these sets fits individually in an 8,192-entry CAM (the sum of the three profiled 3B weight-set sizes is 9,657 entries) that needs at most 2,262 LUTs and 20 BRAM tiles (0.51% and 2.98% of one SLR of an Alveo U280 FPGA), meets timing at 250 MHz, and has an estimated dynamic power of 0.157 W, showing that selective protection of the critical weights is a feasible and low-overhead defense for LLMs. 

---
