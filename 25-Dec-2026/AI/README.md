# Ramulus: A Multi-Agent System for Sustained Research, from First Idea to Closure 

**Authors**: Guanlin Mo, Kangke Cheng, Hu Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.41435)  

**Abstract**: Hard research problems are solved over the long term. A question is posed, partial results accumulate over years, and the line of research ends only when the question is closed. Agents built on large language models can now prove research-level theorems, but one agent covers only a short part of such a line: its judgment degrades over a long session, and its work ends with the session. Here we present Ramulus, a multi-agent system for sustained research. Ramulus keeps each line of research in a tree of claims that an ordinary program maintains, so the research continues from one agent to the next and from one campaign to the next. Ramulus determined the worst-case stretch factor of planar Delaunay triangulations, a problem that had been open for nearly four decades. The best known bounds were 1.5932 from below and 1.5949 from above. Ramulus proved in two different ways that the value is exactly 1.5934986... The first proof took two campaigns: one found a candidate for the exact value, together with constructions that approach it from below, and the next started from its claims and proved the value. The second proof works directly on the triangulations, without the chains of disks through which the best bounds had been proved since 2011. We have checked both proofs, and their numerical steps are verified with interval arithmetic. Ramulus also starts lines of research. From one paragraph that describes a topic, it poses research questions and assesses the impact, novelty and feasibility of each question after a first attempt to answer it. A campaign on one of these questions produced a complete study that certifies, query by query, what a dense retrieval index cannot retrieve. Together, these results span every stage of a line of research, from the first idea to closure. 

---
# MO-GEPA: Pareto-Aware Multi-Objective Search in Reflective Text Evolution 

**Authors**: Shabnam Hassani, Amin Nikanjam, Soroosh Shahtalebi  

**Link**: [PDF](https://arxiv.org/pdf/2612.41428)  

**Abstract**: Large language models are highly sensitive to prompt design, motivating reflective optimization methods that automate prompt refinement. Recent approaches such as GEPA use natural-language reflection to diagnose failures and propose prompt mutations. However, practical optimization often involves competing objectives, such as maximizing task accuracy while minimizing inference cost. We propose Multi-Objective GEPA (MO-GEPA), which extends GEPA's Pareto-based optimization with Pareto-aware candidate selection and a diversity-aware archive to discover and retain distinct accuracy--cost trade-offs. Unlike cost-aware methods such as MO-CAPO, which rely on template-based crossover and rephrasing, MO-GEPA generates mutations through reflection on execution feedback. Evaluations across three tasks and two open-weight models show that all three MO-GEPA variants achieve better noisy R2 (nR2) and optimistic and pessimistic hypervolume than MO-CAPO and NSGA-II-PO in five of six model--dataset settings. The diversity-aware archive retains 36% fewer prompts than the full candidate-pool front while preserving 99.2% of its training-set hypervolume on average. Its selected prompts also remain non-dominated on test data in 12 of 18 runs, compared with 7 for the Pareto-based variant. Furthermore, selecting the highest-accuracy prompt from each front achieves accuracy within 0.03 of single-objective GEPA at 2.3-9.2x lower inference cost. These results highlight the potential of reflective prompt evolution for multi-objective optimization and demonstrate the value of diversity preservation in producing compact, practical accuracy--cost trade-offs. 

---
# Memory in the Last Place: Stored Records for Coding Agents with a Bounded Net Loss 

**Authors**: Mehmet Iscan  

**Link**: [PDF](https://arxiv.org/pdf/2612.41406)  

**Abstract**: Large language model (LLM) coding agents retrieve records of earlier issues as memory. An unsuitable record can make an agent fail tasks it would solve alone. For agents with memory, known guarantees hold in expectation or with high probability, not in every run. In this study, a last-place memory rule with a prepaid loss account is developed. The LLM first works without memory. Only when all its attempts fail the tests is one record placed in a clean context for a last attempt, kept only if it passes. Last attempts share an account, whose budget covers the cost and worst-case harm of each until a person or hidden tests assess it. The rule was evaluated offline on outputs of Qwen3.5-4B and Qwen2.5-1.5B for 274 faulty MBPP+ and 108 HumanEvalFix functions. To test the gain on MBPP+, the larger LLM was given constructed records with the repair. Over another retry, the last attempt gained a net 0.461 solved functions per failed one (95% CI 0.346 to 0.576). Records only describing the fault gave the smaller LLM no such significant gain. To test the harm, it was given incorrect patches that tests mostly rejected. Any loss against stopping was below 0.05, but against another retry it was 0.082. In 400 streams replayed from 16 HumanEvalFix functions with incorrect patches that pass tests, a budget of 5 held the maximum net loss of the larger LLM to 4.0 functions, against 30.8 without one. Three properties are proved for any record, if assessments are correct, cost and harm are bounded, and no issue affects another. A solution that passed the tests is never replaced. While the budget lasts, even an oracle selector of the same retry or last attempt gains at most the cost of one per failed issue over making both, apart from test errors. In every run, the net loss of last attempts stays within the budget. Memory can add solutions within a preset loss limit, without learning which records to trust. 

---
# Waterproof River: An AI Tutor for Waterproof 

**Authors**: Dick Arends, Pim Otte, Mikołaj Pujanek, Jim Portegies  

**Link**: [PDF](https://arxiv.org/pdf/2612.41392)  

**Abstract**: We introduce Waterproof River: An LLM-based tutor that augments the educational software Waterproof. In Waterproof, students can write proofs in controlled natural language. Waterproof River gives additional support with writing proofs in this form. We give an overview of its features, such as helping with syntax, asking for a hint, translating a free-form natural language proof to Waterproof syntax, and asking questions on the lecture notes. We present its implementation and discuss how such a tool could evolve based on in-class experience. 

---
# RSI-Galaxy: Evolve, Scale and Internalize Harness for General Agents 

**Authors**: Yingxin Li, Mingqiao Liu, Kaiyu Jiang, Yiyang Fan, Muxi Diao, Lele Yang, Chunyang Li, Xikai Liu, Xiaohui Chen, Bin Wen, Tingting Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.41368)  

**Abstract**: Reliable execution of long-horizon LLM agents in complex tool-use environments depends decisively on the surrounding agent harness - the scaffold governing prompts, planning, tools, memory, and context engineering. We address this in RSI-Galaxy (Evolve, Scale and Internalize Harness for General Agents), a recursive self-improvement framework unifying three coupled stages. First, Evolve pins invariant mechanics in a plug-and-play Fixed Main Loop and optimizes five selectively activated modules - Prompt, Plan, Tool, Memory, and Compact - per task via a bounded Generate $\to$ Analyze $\to$ Evolve loop. Second, Scale aggregates 1,000+ open-source Model Context Protocol (MCP) services into the verifiable RSI-Task Galaxy (10,000+ tasks) and grows a combinatorially diverse RSI-Harness Galaxy. Third, Internalize performs train-time harness distillation, converting diverse, high-efficiency passing traces - including hard cases unreachable by static retries - into one general agent via supervised fine-tuning. At test time on DeepSeek-V4.1-Flash-1017, plug-and-play evolution atop ReAct lifts AutomationBench (+6.33 pp), MCPMark Verified (+5.51 pp), and SkillsBench (+4.79 pp), and reproduces gains on Codex (avg. +4.48 pp), concentrated on non-Easy tasks. At collection scale, bounded evolution lifts training-pool coverage from 52.4% at $h_0$ to 79.5% (+27.1 pp across $h_1$--$h_5$, vs. 47.8% for static harness pass@4; 65.4% on 0/4 hard cases), cutting median turns 1.67$\times$ (40 $\to$ 24) and SFT length (155.9k $\to$ 126.6k). Internalized into Qwen3.6-27B, task-by-harness scaling beats Static Pass@4 across all three benchmarks - MCPMark 79.53 (vs. 73.23), AutomationBench 52.33 (vs. 47.17), and SkillsBench 62.92 (vs. 49.26; avg. 64.93 vs. 56.55) - under native harnesses. 

---
# NumericBridge: Mitigating Numerical Discrepancies in Existing GPU and NPU Stacks at Scale 

**Authors**: Xinyuan Xie, Zheng Yu, Ruijie Zhang, Yibo Feng, Peizheng Yuan, Yexing Zhang, Xinfei Deng, Shuncai Wang, Liang Zhang, Tian Ding, Xiang Li, Bingyi Jing, Benyou Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41334)  

**Abstract**: Moving large language models between existing GPU and NPU stacks can change their predictions and parameter updates. For AI infrastructure engineers, reproducing, diagnosing, and fixing these discrepancies across software versions can be time-consuming. Users with limited NPU experience may be unsure what to change when their results differ from a GPU baseline. We introduce NumericBridge, an open-source framework for diagnosing and mitigating numerical discrepancies across inference, supervised fine-tuning, and reinforcement learning. Given a single natural-language request, an agent can autonomously adapt both environments, run experiments, identify the cause, implement and verify a fix, and draft an upstream pull request. We also establish an open community where developers extend shared cases with new measurements, tests, and fixes that agents can reuse in later investigations. By December 2026, the NumericBridge community had documented 1,109 cases, 677 issues, and 279 validated repairs. Contributors had also submitted 45 pull and merge requests to 21 upstream projects, with three already merged. 

---
# A Progressively Compensated Linear Indexer for Sparse Attention 

**Authors**: Gramsci Li, Heng Xu, Lele Yang, Zhu Meng, Fei Su, Zhicheng Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.41318)  

**Abstract**: A few index heads can identify which keys deserve full scoring even when those heads cannot reliably select the final attention set. We exploit this difference in the Progressively Compensated Linear Indexer (PCLI). A linear scan uses activation rates from completed query blocks. The variant PCLI$^\dagger$ restores nonlinear responses on successively smaller pools, prioritizing heads whose residuals varied most across keys in the preceding block. On 24 held-out LongBench v2 contexts with GLM-5.3, PCLI$^\dagger$ lowers mean relative attention output error from 0.162% to 0.035% at the same estimated scoring budget as direct reranking. Freezing the first head order gives 0.036% error. These results suggest that a small subset of heads can guide pruning even when final selection still requires all heads. 

---
# When Can a Disconnected Agent Act? Budgeted Policy Leases and Safe Abstention Under Stale State 

**Authors**: Muralidhar Kurni, Ramesh Krishnamaneni  

**Link**: [PDF](https://arxiv.org/pdf/2612.41317)  

**Abstract**: An AI agent may plan offline without current authority to invoke tools. We study sound authorization under stale policy state using timebounded, authority-enforced predicate commitments (policy leases), not cached verdicts. Budgeted lease selection maximizes weighted certifiable ALLOW and DENY decisions under a flexibility floor; this objective is distinct from action continuation. For independent policy modules with tree-shaped task interactions, adaptive channel-factored inference (ACFI) computes exact messages while retaining feasible signature correlations. We establish exactness, structural complexity and certificate language boundaries. In nine synthetic configurations (108 timed runs), four exact solvers agree on root exact budget tables within each configuration. In one dense binary case semantic ACFI takes 50.25 ms versus 477.39 ms for explicit direct interface quotient (9.50-fold), but a matched factored kernel takes 30.84 ms. In a separate scripted-tool-proposal simulation (720 proposals across three episodes), budgeted leases certify 92 ALLOW and 183 DENY decisions with zero false authorizations under enforced commitments. Stale-cache authorization returns 136 false allows under paired attempted updates; blanket fail-closed admits none. The deny weighted episode yields no certified allows, exposing the difference between certification and continuation. Leases block 13 of 78 attempted policy updates. These results characterize a conditional authorization gate, not endto-end agent safety: no LLM, production agent, real tool execution or physical device is evaluated 

---
# Fisher-Informed Neural Operators for PDE-Constrained Inversion 

**Authors**: Jeongjin Park, Grant Bruer, Huseyin Tuna Erdinc, Richard Rex Arockiasamy, Nisha Chandramoorthy, Felix Herrmann  

**Link**: [PDF](https://arxiv.org/pdf/2612.41307)  

**Abstract**: Scientific inverse problems often require repeated evaluations of high-dimensional PDE forward models, motivating neural surrogates as efficient alternatives to accurate numerical solvers. However, even when a surrogate closely approximates a numerical solver in $L^2$, using it as the forward model can yield highly inaccurate parameter estimates. Here, we study gradient-based minimization of observation error for parameter inversion and propose training neural surrogates using the leading eigenvectors of an amortized Fisher information matrix. The resulting Fisher-informed Neural Operator (FINO) is a derivative-informed neural operator that learns the forward model Jacobian only along directions relevant to maximum likelihood optimization. For computational efficiency, FINO uses randomized SVD to obtain an amortized set of Fisher-information eigenvectors. Our theoretical analysis relates Fisher directions to maximum-likelihood estimate recovery and characterizes how the effective rank of the inverse problem Jacobian enters through spectral truncation and conditioning. We evaluate FINO across seven inverse problems spanning Darcy flow, Navier--Stokes at different Reynolds numbers, Burgers at multiple grid resolutions, and seismic imaging. The results highlight the value of derivative supervision at high effective Fisher rank, where inverse sensitivity spans many parameter directions. On Navier--Stokes at $Re=100$, FINO reduces mean parameter RMSE by $42.8\%$ relative to FNO trained only with $L^2$ and achieves lower RMSE than all five baselines. Controlled spectral decay experiments support this mechanism, while training set sweeps show that informative supervision directions enable better recovery from fewer training examples. The additional offline cost can be spread across repeated inversions. 

---
# MurdokuBench: Interactive Multimodal Reasoning with Verifiable Solutions 

**Authors**: Kefei Yan, Ziyi Yang, Hanlong Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41301)  

**Abstract**: Can an agent solve the same logic puzzle from a floor plan and from a written description of it? MurdokuBench pairs these views on 1,000 puzzles and includes 60 larger text puzzles. Agents can inspect and edit the board and run code. They must place every person correctly and identify the culprit. Three models solved 98.1-98.7% of the paired puzzles in a text interface and 47.3-71.0% in a screenshot interface. On 160 medium and hard puzzles, adding an accurate description to the first screenshot raised solve rates by 33-59 percentage points. Adding the model's own transcription changed solve rates by +3.75 points for Qwen3.8 and -2.50 for Qwen4. Both 95% paired intervals included zero. In a retrospective audit, a solver checked whether each transcribed board still had the same unique solution. Relative to the original screenshot runs, Qwen3.8 solved 18 more puzzles when its transcription preserved the original solution and 12 fewer when it did not. For Qwen4 the differences were +9 and -13. When no usable board could be built, we reused the screenshot result. Qwen3.8 showed a similar split against padding of comparable length. 

---
# Beyond target-score optimization: safety-gated recursive self-improvement of clinical AI agents 

**Authors**: Suyang Xi, Songtao Hu, Shansong Wang, Mojtaba Safari, Mingzhe Hu, Qiyi Xie, Chenxi Yang, Luke del Balzo, Zhaolin Chen, Xiaofeng Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41292)  

**Abstract**: Recursive self-improvement lets artificial intelligence agents rewrite their own programs and the procedures that generate those rewrites. In clinical decision-making, however, an edit that corrects one decision can break others, and a rising target score cannot reveal whether the editing procedure has improved or patches have merely accumulated. Here we present ClinEvolve, in which a sandboxed meta-agent repairs executable clinical decision programs from observed failures and rewrites its own repair program, accepting each change only if it passes prespecified safety gates on held-out patients. Across 2,400 patients with acute abdominal conditions, ClinEvolve reduced treatment-guideline errors from 32.6% to 23.3%, with the proportion of patients given newly incorrect decisions (10.1%) close to the rerun variability of an unchanged agent (9.7%). Removing the safety gates and version archive yielded larger target gains but nearly doubled this proportion. After every evolved task program was deleted, the self-modified repairer still reduced treatment-guideline errors in a fresh agent by 10.5 percentage points, compared with 7.3 for the original repairer, and retained its advantage on a different model backbone. A repairer that improved itself using feedback from 64 patients also outperformed the original on diseases withheld from evolution. Lineage-guided search, which selects versions by their descendants' gains rather than their own scores, outperformed greedy search, and both repairers improved task success in an independent electronic health record environment. Clinical self-improvement should therefore be judged by what each edit breaks and whether the editing process itself improves, not by target-score gains alone. 

---
# HyLin: Modality-Aware Hybrid Attention for Efficient Long-Context Vision-Language Models 

**Authors**: Xuerui Qiu, FangZhi Zhong, Shaowei Gu, Jianing Liu, JiaKui Hu, Jiabo Tong, Anjie Hu, Yitong Duan, Bo XU, Guoqi Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.41283)  

**Abstract**: While large vision-language models scale to ultra-long sequences, the quadratic complexity of softmax attention becomes a severe bottleneck for both multimodal understanding and video generation. Existing inter-layer hybrids retain expensive full-attention layers, uniform intra-layer hybrids ignore modality-specific structure, and sparse video methods often preserve the full KV cache. We argue that efficient attention must combine global context compression with exact token-level retrieval. Our analysis reveals substantial heterogeneity across modalities, heads, and depth: visual rows are often diffuse and compressible, whereas text rows motivate exact token-level retrieval, and heterogeneous cross-modal mass makes universal replacement unsafe. We therefore propose HyLin, a Hybrid Linear architecture centered on a modality-routed hybrid attention module, HLWA. In replaceable VLM layers, HLWA routes visual queries through a constant-state global Linear Attention stream and applies causal softmax attention over the full text prefix, and then restores multimodal row order. Theory-guided calibration and downstream sensitivity identify high-risk layers, with 25% retained as full attention. A four-stage curriculum performs operator alignment, layer selection, vision-language distillation, and supervised fine-tuning. For video DiTs, we instantiate the principle of combining global compression with exact retrieval with a distinct bidirectional operator. HyLin-7B closely tracks its full-attention teacher on numerous benchmarks while delivering $2.1\times$ prefill and $3.6\times$ decode speedup together with $3.4\times$ memory reduction at 64K tokens; the video-DiT variant accelerates HunyuanVideo-13B by $1.94\times$ with competitive VBench quality. 

---
# RL4BEM: a Reinforcement Learning Framework for Building Energy Management 

**Authors**: Tiziano Tezze, Alessandro Farinelli, Alberto Castellini  

**Link**: [PDF](https://arxiv.org/pdf/2612.41278)  

**Abstract**: Hybrid energy systems, such as multi-source heat pumps, can improve HVAC and Building Energy Management (BEM) efficiency by exploiting renewable energy sources. However, their availability may depend on several variable conditions, such as weather, which introduce substantial uncertainty. Reinforcement Learning (RL) can address this challenge by learning adaptive control policies that respond to changing operating conditions while improving occupant comfort and reducing energy and maintenance costs. Yet, dedicated environments for developing and benchmarking RL methods in HVAC and BEM remain limited. We address this gap with Reinforcement Learning for Building Energy Management (RL4BEM), a modular framework for designing, implementing, and evaluating RL-based BEM strategies. RL4BEM is compatible with standard RL algorithms, environments, and libraries, and provides an extensible interface for integrating custom Python-implemented systems with EnergyPlus, enabling physically grounded evaluation across residential buildings and operating conditions. As a proof of concept, we introduce Living Lab, an environment based on the real-world case study. Living Lab is equipped with a multi-source heat pump and thermal battery. The RL agent generates the required thermal load, selects the most suitable heat source, and regulates battery operation to maintain a user-defined comfort level. Experimental results demonstrate the potential of RL4BEM for developing and evaluating RL-based BEM controllers against rule-based strategies to exploit multiple available resources across complex device configurations and weather conditions. 

---
# Audit Starvation: When Budget-Constrained Oversight of LLM Agents Neglects Violation Types, and What Fixes It 

**Authors**: Aymen Fakhreddine  

**Link**: [PDF](https://arxiv.org/pdf/2612.41276)  

**Abstract**: We investigate how budget-constrained oversight of agents built on large language models (LLMs) distributes human audits across kinds of instruction violations. Such oversight rests on imperfect monitors and a small audit budget, usually spent on the actions the monitors score as most suspicious. Ranking by the true likelihood ratio of the monitor scores maximizes overall violation recall at a fixed budget under the assumed deployment distribution, but overall recall averages over violation types. Using three agentic environments, two worker models, and 10,800 labeled decisions, we observe: two cheap monitors (semantic entropy and an LLM judge) have complementary blind spots; auditing by a fitted approximation of the likelihood-ratio ranking catches the type the judge misses less often than random auditing would, at every budget we test; and aggregate metrics do not reveal this. A judge ablation shows that one blind spot comes largely from missing information: revealed the principal's true requirement, the judge ranks those violations about as well as the others. Repairing it, however, can move the starvation to the type the remaining monitor misses, and for a worker whose violations are dominated by one type, score-ranked auditing misses whole types even with the informed monitor (an observational finding). We evaluate remedies as a multi-objective problem, trading overall recall against worst-type recall. In pooled evaluation with full calibration labels, a robust linear program over monitor-score strata recovers the starved type in all environments, but its advantage over the best mixture of ranking and random audits is significant only in configurations with severe starvation; selection rules do not improve on a fixed policy. Analyses of the expanded errands dataset followed a plan frozen before three new seeds were collected, including a prospective evaluation on those seeds. 

---
# Dual-Contrastive Sparse Autoencoders Reveal Features of Musical Interpretation 

**Authors**: Jan Chen, Manuel Cherep, Pattie Maes, Nikhil Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.41246)  

**Abstract**: For decades, philosophers and musicologists have debated which features of a performance are constitutive of the work and which express how it is being interpreted. Computational evidence has been hard to assemble: audio embedding models conflate work identity with performance style, and existing interpretability tools for music generators recover flat dictionaries that mix the two. We address this gap with the dual-contrastive sparse autoencoder (DC-SAE), a two-branch sparse autoencoder that uses coarse work-level metadata to factor a frozen music transformer's residual stream into work-identity and performance-variation subspaces. Across jazz-standard, classical-work, and pop-cover corpora of Western art and popular music, and two generative music transformers (MusicGen and Magenta RealTime 2), the resulting decomposition is supported by probes and a feature gallery that surfaces musically interpretable concepts. Without performer supervision, the variation branch predicts performer labels, which on these corpora entangle musicianship with instrumentation, venue, and production. Steering generation along single variation-branch features shifts outputs toward the features' descriptions, which listeners rate as a better fit than alternatives. Together, these results indicate that generative music transformers contain a model-internal representation of musical interpretation that can be recovered, interpreted, and steered. 

---
# Reversing the Matthew Split in KV Retention 

**Authors**: GuoLi Wu, Zeyi Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.41245)  

**Abstract**: KV pairs are evicted once the cache exceeds its budget--a common practice in long-context serving. Existing compression methods default to greedy eviction on a single metric (e.g., accumulated attention). We observe that this greedy rule produces a bipolar "Matthew split" quality distribution: some retain or even surpass the uncompressed baseline, while others degrade significantly, so some answers markedly worsen. Motivated by this observation, we develop a training-free re-ranking post-process, named RankKV, which reallocates the host keep set using multiple criteria while retaining a minimum share of the host's attention score. RankKV balances the two poles of this Matthew split, which we attribute to the local optimum induced by single-surrogate greedy eviction. Our experimental results show that behind mainstream compressors (e.g., H2O, SnapKV), the post-process yields a positive gain across a wide range of settings. RankKV maintains the host's already-good prompts while substantially lifting the badly damaged ones. Moreover, it hot-plugs behind existing compressors at no training cost, and reverses this Matthew split. Our code is available at this https URL. 

---
# DuetQ: Jointly Optimizing Codebooks and Assignments for Low-Bit Post-Training Quantization 

**Authors**: Zhexuan Gu, Zonglin Yang, Guan Wang, Yancheng Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.41241)  

**Abstract**: Post-training quantization (PTQ) substantially reduces the deployment costs of large language models (LLMs), yet preserving model quality remains challenging at extremely low bit widths. In this paper, we propose DuetQ, an efficient optimization framework that jointly optimizes the codebooks and assignments for PTQ. The key idea is to decouple continuous layer-wise reconstruction loss from discrete quantization by an equivalent reformulation. Importantly, the resulting quantization subproblems admit exact solutions for both affine quantizers and nonuniform scalar codebooks. We establish the convergence of the DuetQ method for PTQ. Moreover, we establish an asymptotic R-linear rate of the sequence generated by DuetQ, which justifies its efficiency for PTQ from the theoretical perspective. Extensive experiments across three LLMs with model parameters from 1B to 14B demonstrate that DuetQ consistently outperforms competing PTQ baselines in both perplexity and average zero-shot task accuracy. We also extend DuetQ to diffusion transformers, achieving superior fidelity to full-precision image generations under 4-bit weight quantization. We release quantized checkpoints for Mistral-7B and PixArt-$\Sigma$ at this https URL. 

---
# Parrot: Pareto-Guided Search for Compositional Perturbation Testing of Deep Learning Systems 

**Authors**: Arooj Arif, Tobias Hartung, Elena Botoeva, Alexandros Koliousis  

**Link**: [PDF](https://arxiv.org/pdf/2612.41227)  

**Abstract**: Deep learning models remain vulnerable to input perturbations, particularly when multiple corruptions co-occur. Compositional robustness testing poses two challenges: the combinatorial growth of the perturbation space and identifying configurations that expose model weaknesses without severely distorting the inputs. We present Parrot, a Pareto-guided framework for configuration-level compositional robustness testing. Parrot formulates testing as bi-objective optimisation, jointly maximising performance degradation and input fidelity, measured using modality-specific metrics. Using NSGA-II as its default optimiser, Parrot approximates the global Pareto front of a discrete multi-perturbation space. Across four benchmarks spanning vision, natural language, and code generation, with two fidelity metrics per benchmark (SSIM and KID for vision; chrF and BERT-F1 for language and code), Parrot achieves mean final Pareto front recall (Coverage) of 98-100% and mean penalised recovery costs (Space) of 49-78% of the configuration space, reported as rounded means over ten search seeds. Structural queries further uncover local Pareto fronts, revealing region-specific trade-offs involving configurations dominated globally or excluded from global Pareto analysis, while reusing previous evaluations. 

---
# Exploring Argumentative Knowledge in LLMs through Large-Scale Materialization 

**Authors**: Martin Diller, Sarah Alice Gaggl, Yujia Hu, Abdul Rehman Huzaifa, Simon Razniewski, Doreen Straß  

**Link**: [PDF](https://arxiv.org/pdf/2612.41160)  

**Abstract**: Large language models (LLMs) owe much of their success to internalized knowledge whose nature and scope remain poorly understood. This holds in particular for substantive argumentative knowledge - knowledge of arguments and counterarguments on controversial topics. Understanding the extent and quality of this knowledge is of particular interest as LLMs are increasingly used for argumentative tasks and for generating arguments in downstream applications, and as argumentation has also been proposed as a reasoning scaffold for improving the accuracy, transparency, and diversity of LLM outputs. Building on recent work on large-scale materialization of factual knowledge from LLMs, we present and evaluate a pipeline for recursively materializing argumentative knowledge in the form of abstract argumentation graphs, where nodes represent clusters of arguments judged to be rephrasings of one another and edges represent attacks. The materialization process is initiated by a controversial question. Through the recursive elicitation of counterarguments, we aim to explore the broader argumentative space induced by that question, including arguments concerning subsidiary issues. Applied to four questions using Llama-3.3-70B-Instruct, the pipeline yielded approximately 47,300 to 57,700 argument clusters and 100,000 to 108,900 directed attack relations per question. We investigate the growth, structure, and content of the resulting graphs. A preliminary human evaluation for one of the questions, concerning vegetarianism, suggests that the elicited arguments are generally well formed, while also highlighting challenges in identifying rephrasings and preserving attack relations during consolidation. 

---
# Turning Sampling Uncertainty into Risk Guarantees for MLLM-Based Video Temporal Grounding 

**Authors**: Ao Li, Yongxin Ge, Huijun Liu, Shuanghong Huang, Heng Zhao, Joey Tianyi Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.41065)  

**Abstract**: Multimodal large language models are now the prevailing approach to video temporal grounding, verbalizing the timestamps of a queried moment in a textual response. Such a response is equally fluent whether its timestamps are accurate or erroneous, providing no calibrated indication of how reliable the estimate is. In this paper, we formalize reliable temporal grounding as a risk control problem and turn the point estimate into an interval with a bound on the risk of missing the event. Making such intervals adapt to per-query difficulty requires estimating how far each boundary may deviate outward, typically by training an auxiliary regressor. We show that generative grounders already carry this signal. Sampling the same query multiple times produces a distribution over timestamps whose per-boundary spread estimates the required outward expansion. Building on this observation, we propose Conformal Temporal Grounding (ConfTG), a training-free framework with distribution-free, finite-sample risk guarantees. Specifically, ConfTG calibrates the expansion on calibration data via conformal risk control so that the expected recall exceeds a prescribed level. The validity of this guarantee rests entirely on the calibration step, and a poor spread estimate may widen the intervals but cannot compromise the bound. Experiments confirm that the realized risk matches every prescribed level within split-to-split variation and that the resulting intervals remain practically informative at modest overhead. 

---
# A Favorable Regime Between ODE and SDE for Few-Step Diffusion Sampling 

**Authors**: Yihao Bu, Dan Lian, Zhenguo Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.41046)  

**Abstract**: Few-step diffusion sampling sharpens the tension between ODE and SDE dynamics. At low numbers of function evaluations (NFE), ODE and SDE samplers can reach different quality--coverage operating points, and added stochasticity need not increase Recall. The challenge is therefore not simply whether stochasticity should be added, but which driver properties allow stochastic correction to contribute diffusion without losing finite-step control. We show that this tradeoff is governed by two driver-level quantities, the asymptotic covariance $Q$, which sets the effective diffusion level on the ODE-to-SDE spectrum, and the Poisson solution norm $C_\chi$, which controls the finite-step remainder. Gaussian drivers have $C_\chi = \infty$, so this finite-step remainder is not uniformly controlled by the same bound. Balancing the diffusion level set by $Q$ with the finite-step control set by $C_\chi$ formalizes a favorable regime for bounded structured drivers with intermediate diffusion strength. This regime directly gives a structured correction method, instantiated as Fast-Driver Sampler (FDS) with the shuffled-Lorenz driver. FDS delivers substantial improvements in few-step sampling quality on DiT-XL/2 and EDM2, outperforming ODE and SDE baselines and advancing the quality--compute frontier of training-free diffusion sampling. At fixed NFE, it reduces FID over ODE by up to 17.5\% on DiT and 15.4\% on EDM2. Code is available in our \href{this https URL}{GitHub repository}. 

---
# Explaining Large Entities in Entity Matching 

**Authors**: Muhammed Abdul Majeed Ameen, Balaji Ganesan, Abhishek Seth, Devbrat Sharma, Avirup Saha, Somashekar Naganna  

**Link**: [PDF](https://arxiv.org/pdf/2612.41038)  

**Abstract**: Entity matching decides which records describe the same real-world entity. Matchers link records transitively, so one wrong link can merge two organisations into one large entity that a data steward must explain. We cast this as a counterfactual question, namely which small set of shared values would have to be absent for the entity to fall apart into consistent parts, and we check each explanation by hiding those values from the matcher. Our explainer, LEX-CF, reports the values on the weakest cut of the matcher's links, weighed by counting the fields two records agree on, by querying the matcher or by a graph neural network. On seeded copy errors, chained over-merges and the matcher's own over-merges, with a rule matcher and a learned matcher on synthetic and public data, counting is the most robust choice, querying costs far more without gains, and the graph neural network is the most accurate on synthetic data but transfers poorly. A strong LLM groups records better than either explainer but cites only part of the evidence, and our check makes the values it cites reproduce its split, at some cost in accuracy. The matcher's own over-merges, which mostly hide a single record, remain hard for every method we test. 

---
# Self Decision Distillation: From Token Prediction to Jev-Like Typed Decision Making 

**Authors**: Haobo Fu, Weiming Liu, Zhengcheng Wang, Hanlin Yang, Xinzhe Ni, Liang Zhu, Zhe Ni, Wentao Zhou, Baofeng Zhang, Liwen Zhu, Wenkai Fang, Yingsha Xie, Xiliang Zhang, Xianliang Wang, Jiahao Wu, Zihang Ma, Xincheng Yao, Haitong Ma, Stefano V. Albrecht, Shumin Deng, Li Shen, Shuai Li, Jialin Liu, Kai Li, Junliang Xing, Fangyun Zhou, Minwen Deng, Qiang Fu, Wei Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41022)  

**Abstract**: TypeSafe's System-1 model, Jev, matches frontier large language models (LLMs) on System-1 decision tasks at much lower cost and latency. We study LLM2Jev -- how to adapt a pretrained LLM on labeled tasks into a single-pass Jev model to maximize typed decision quality without autoregressive decoding. Since an LLM's accuracy often relies on autoregressive token-by-token reasoning, we ask whether such reasoning can be distilled into fast intuition, i.e., how Jev makes decisions. To this end, we propose Self Decision Distillation (SDD), where an LLM distills its own reasoning into a Jev student initialized from itself with minimal and effective architectural changes. SDD trains the student with (i) a cross-entropy loss over options via a lightweight scoring head and (ii) an auxiliary, option-conditioned next-token prediction loss supervised by self-generated reasoning rationales via the original pretrained language modeling head (discarded at inference). Moreover, an information bottleneck via an attention mask couples rationale supervision with decision readout, leading to better representations for decision making than label-only supervision. Across multiple System-1 benchmarks, SDD improves data efficiency and final performance over label-only fine-tuning and alternative reasoning distillation baselines. Notably, our SDD-fine-tuned Qwen3-4B-Jev surpasses much larger zero-shot frontier LLMs on the LLM game benchmark Orak, while being on average $\sim 40\times$ faster and $\sim 284\times$ cheaper in end-to-end serving than the second-best, GPT-6.2 Sol. 

---
# Surface, Pairwise, or Joint: When to Escalate Context Selection under Reducible Uncertainty 

**Authors**: Guoquan Qi, Zhilin He, Hongming Zhang, Bo Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41020)  

**Abstract**: When a language agent's history exceeds its context budget, selecting what to retain is challenging because message-level scores can favor repeated information, while pairwise values can miss redundancy that emerges only across larger sets. Existing methods retrieve memories using recency, importance, and relevance, page information between active context and external memory, and link memory notes. However, they remain limited in certifying whether a fixed-size selection preserves task information carried jointly across messages. We introduce Certified Escalation (CE), which uses a certificate to establish when a fixed-size selection maximizes retained task information. We first characterize a hierarchy of surface, pairwise, and joint queries that guides CE to detect redundancy through pairwise comparisons, check representatives with a joint certificate, and trigger a targeted audit upon rejection. Under exact queries, acceptance guarantees optimality for monotone submodular objectives, while auditing recovers an optimum on the analyzed recap and disjoint copy-plus-recap families. With prompted judges, the same check provides a practical stopping test for language agents. We further separate selection omission from compression loss under a shared word budget, showing why compression alone cannot recover information lost during selection. Across controlled tasks and agent benchmarks, CE improves answer accuracy and evidence retention over query-agnostic compression. 

---
# GCL-MAD: Graph-Guided Conflict Localization for LLM Multi-Agent Debate 

**Authors**: Qiqi Wan, Jingyun Zhang, Hao Peng, Li Sun, Zhenhao Huang, Na Han, Cunli Mao, Min He, Hui Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.41017)  

**Abstract**: Multi-agent debate (MAD) has emerged as a promising paradigm for improving the reasoning capabilities of large language models. However, final decisions in existing MAD may be influenced by arguments presented with greater fluency or confidence rather than the actual correctness of reasoning. Moreover, intermediate reasoning errors are often embedded within plausible complete reasoning trajectories, making it difficult to identify which specific steps are responsible for an incorrect conclusion. To address these limitations, we propose \method{}, a structured multi-agent debate framework that shifts debate from exchanging complete reasoning trajectories to reasoning about verifiable epistemic components. Specifically, outputs from agents with complementary roles are organized into structured fields, such as an answer, assumptions, or skeptical points or boundary conditions, with each populated field represented as one epistemic component node. Based on these components, a graph-construction agent organizes potential relationships among these components into an Epistemic Conflict Graph, where conflict edges are associated with explicit rationales describing their underlying causes. Guided by this graph, \method{} identifies conflict-related edges and their associated components, enabling targeted verification only within these regions rather than re-verifying complete reasoning trajectories. Experiments across six reasoning benchmarks and two backbone models show that \method{} consistently improves reasoning performance and supports more reliable answer correction through localized verification. 

---
# OneCritic: Unified Video Generation Evaluation via Self-Evolving Harnesses and Verifiable RL 

**Authors**: Hongyi Fu, Bin Wen, Kai Cheng, Haonan Fan, Changyi Liu, Zeyu Wang, Xuanyu Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.40984)  

**Abstract**: Building a unified critic for omni-modal video generation (multi-shot clips synthesized from text, reference images, reference videos, and audio) faces a dual non-stationarity: evolving diffusion generators shift defect modes, while downstream applications change evaluation rules. Prompt-driven workflows stay bounded by frozen multimodal LLM (MLLM) perception and bloat into scaffolds. Per-criterion reward models incur steep labeling costs and turn obsolete as label systems change. We present OneCritic, a self-evolving evaluation system built around a bidirectional harness-RL flywheel. On the harness side, OneCritic replaces monolithic judging with agentic context extraction, partition routing, global temporal recall, tool-augmented verification, and policy-decoupled adjudication over one auditable evidence format. Separating runtime-enforced orchestration from editable knowledge enables dual-sandbox controlled recursive self-improvement (RSI) to evolve topology, tools, and boundaries via first-failing-step attribution. On the RL side, unified verifiable RL via evidence-set matching counters reward hacking and long-horizon gradient noise: joint semantic and spatio-temporal verification rejects right verdicts backed by drifted evidence, and group-relative optimization from frozen shared-anchor prefixes focuses gradients on recall and verification. Co-evolution is asymmetric: Cycle 1 RSI adds defensive clauses, tools, and few-shot scaffolds under frozen backbones, whereas once RL internalizes defect perception and decision boundaries, Cycle 2 reverses RSI to streamline prompts, prune calls, and cut token usage. Across 21 production visual and audio criteria, OneCritic narrows cross-backbone gaps without training, lifts our foundation model past closed frontier backbones on seven RL-trained visual criteria, and runs at scale in KlingAI's data and evaluation pipelines. 

---
# SURCO: Survivor Compensation for Recurrent State Pruning of State Space Models 

**Authors**: Apurba Prasad Padhy, Fernando Camacho, Saibal Mukhopadhyay  

**Link**: [PDF](https://arxiv.org/pdf/2612.40980)  

**Abstract**: State-space language models replace a growing KV cache with a fixed-size recurrent state, but this state can still become a substantial inference cost at scale. Recent state-pruning methods show that the recurrent state dimension can be reduced considerably while retaining useful model quality, making state pruning a direct lever for reducing inference cost. We study an orthogonal question: once a pruning mask and state budget are fixed, can the surviving states be re-optimized to im- prove accuracy? We introduce SURCO, a training-free framework that augments recurrent-state pruning with survivor compensation and layer-wise state allocation. Using the exact additive decomposition of Mamba-3 outputs, SURCO constructs an output-space Gram matrix from realized state responses, ranks pruning units by conditional necessity, and, after the complete pruning mask is fixed, solves a closed- form least-squares problem that reweights the surviving readouts to reconstruct the dense layer response. The resulting scalar gains are folded into the existing readout parameters and add no decode-time operation. At 50% state removal on Mamba-3 SISO/MIMO, SURCO outperforms by 2-6% accuracy (varying model sizes) im- provement from prior pruning methods. We further evaluate the complete method across Mamba-3 MIMO/SISO and Mamba 2 on long context. When the reduced state is physically materialized, 50% state removal on Mamba-3 SISO-443M yields 1.72 x higher batch-256 throughput and 38% lower peak memory. improves the quality retained at a fixed recurrent-state budget without giving up the systems benefits of state pruning. 

---
# ReTBiLa: A Novel Resting-to-Task EEG Signals Prediction Framework with Bidirectional Decoupling and Latent Guiding for Early Detection of Subclinical Depression 

**Authors**: Shangen Han, Wanying Yang, Jinhong Ding, Cheng He, Jing Ju, Zeyu Du, Likun Xia  

**Link**: [PDF](https://arxiv.org/pdf/2612.40970)  

**Abstract**: Depression is a persistent, difficult-to-treat public health threat. Early detection of subclinical or subthreshold depression (SD) is critical to prevent progression to major depressive disorder. Compared with wrist-worn wearables, EEG has greater clinical value as it directly reflects brain function. Task-state EEG reveals task-related brain regions but requires time-consuming tasks, making it impractical for rapid, large-scale screening. Resting-state EEG (rs-EEG) is easier and faster to acquire, especially for people with early symptoms lacking motivation for long tasks. Crucially, rs-EEG captures spontaneous neural activity and whole-brain dynamics, theoretically encompassing neural substrates of potential task states. However, extracting task-specific information from rs-EEG remains challenging due to (1) limited understanding of resting-task EEG relationships and (2) lack of effective guidance for feature extraction from rs-EEG-generated task-related signals. To address this, we propose ReTBiLa, a framework for mining task-related features from rs-EEG for early SD detection. Two modules: Bidirectional Decoupled Conditional Diffusion (BDCD) and Wavelet-Riemannian Feature Extraction (WRFE). BDCD disentangles and aligns resting- and task-state features via bidirectional diffusion, generating task-state-informed EEG from rs-EEG. WRFE uses wavelet convolution and Riemannian manifolds to capture dynamic temporal patterns and functional connectivity from generated signals. In five-fold cross-validation on four datasets, ReTBiLa achieves 52.29% accuracy in multiclass classification, outperforming state-of-the-art methods by 16.72%. Leave-one-subject-out and visual analyses confirm robust cross-subject capability and the value of task-state features for guiding depression-level prediction from rs-EEG. Results highlight ReTBiLa's potential for SD screening and prevention. 

---
# CCV: Compositional Consensus Verification for Multimodal Geometry Reasoning 

**Authors**: ShaoWei Huang, Yuting Yu, Zefei Gao, Ziyu Yang, Hao Yang, Yu Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.40941)  

**Abstract**: Multimodal geometry reasoning requires models to jointly perceive diagrams and perform symbolic derivations. Test-time verification methods such as majority voting assume voter errors are roughly independent, but in geometry this assumption breaks down: all candidates perceive the same diagram, so perceptual biases cascade into correlated errors that produce confident but wrong consensus. We introduce SKETCH, a format that decomposes each candidate into a neural pathway (the model's stated answer, or claim) and a symbolic pathway (visual grounding -> typed DSL -> deterministic execution). The two pathways are decoded in the same rollout and are positively correlated, yet their agreement is strongly diagnostic: on our main model, a candidate's claim matches its execution about four times as often when the execution is correct as when it is wrong. Our method, Compositional Consensus Verification (CCV), gates consensus on this cross-channel agreement, so each concordant vote is far more precise than a raw majority vote. Given a pool of SKETCH candidates from a LoRA-tuned generator, CCV needs no external scorer and no additional model calls. Across four geometry evaluation sets, CCV reaches 81.0% accuracy, +10.4 pp over majority voting. Seven non-compositional baselines, including trained PRMs, cluster at 70-71%, while compositional cross-layer signals reach 79-81%. 

---
# Aircraft Conceptual Design Chat (ACDC): An Agentic GraphRAG Framework Bridging Requirements and Design 

**Authors**: Jinsu Ra, Sunwoong Yang, Namwoo Kang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40937)  

**Abstract**: Aircraft conceptual design requires deriving a consistent set of design variables from partly qualitative stakeholder requirements. Existing sizing and multidisciplinary design frameworks generally assume that this derivation is complete, leaving the process insufficiently structured and difficult to trace. This study presents a large language model (LLM) multi-agent framework employing the house of quality (HoQ) to explicitly assess requirement-to-design relationships and prioritize design decisions. The framework integrates an aircraft reference library and engineering knowledge retrieved from a knowledge graph (KG) to sequentially determine quantitative design variables. An anonymized leave-one-out cross-validation protocol with aircraft-family exclusion is adopted to mitigate information leakage without requiring control over LLM pretraining. Evaluations cover in-distribution (ID) business jets, commercial and military transports, and out-of-distribution (OOD) unmanned aircraft. Under ID conditions, the framework achieves a median prediction error of 9.6%, outperforming Raymer based methods and remaining competitive with the data driven method. Under OOD conditions, the framework achieves a median prediction error of 43%, compared with 102% for the data driven method. Its relative advantages become more apparent when suitable reference aircraft are scarce or underlying design relationships differ. Ablation studies highlight the complementary roles of individual components, with the HoQ supporting prediction completeness and KG retrieval enhancing engineering design reasoning. Evaluations using commercial LLMs demonstrate applicability across different models. The framework establishes a systematic, traceable, and repeatable design procedure for translating stakeholder requirements into aircraft design specifications with reduced reliance on manual engineering effort. 

---
# Coordinated Denoising Stabilizes Cooperation in Diffusion Multi-Agent Reinforcement Learning 

**Authors**: Antao Xiang, Hohei Chan, Jiexin Wang, Ningning Ding, Huiping Zhuang, Deheng Ye, Mengchen Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.40912)  

**Abstract**: Diffusion policies are promising for cooperative multi-agent reinforcement learning (MARL) because they can represent multimodal joint action distributions. However, existing methods supervise only the final executed action, leaving intermediate denoising steps unguided. This causes poor coordination when agents execute their denoising processes independently. We propose DiMAC, a novel diffusion-based offline MARL framework that injects centralized coordination supervision directly into the denoising process. The core component is a Denoising Process Critic (DPC) that evaluates intermediate denoising states according to their expected contribution to the eventual coordinated joint action. DiMAC further employs coalition value decomposition to translate centralized process values into decentralized agent-wise and pairwise guidance signals, along with reliability weighting to emphasize more stable denoising steps. This design preserves the Centralized Training with Decentralized Execution (CTDE) paradigm while optimizing coordination throughout the entire action generation process. Experiments on MPE and SMAC benchmarks show that DiMAC substantially outperforms prior offline MARL and diffusion-based methods. 

---
# Digital Tycho: Benchmarking scientific discovery by AI through active telescope observations 

**Authors**: Yusheng Chen, Ziyu Xu, Yi-Xin Liu, Jianfeng Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.40894)  

**Abstract**: A table of planetary trajectories hides much of the work of discovery: deciding what to follow and how to measure its motion. Digital Tycho asks AI agents to observe modified solar systems from a rotating planet. Agents choose the context of each exposure (time, site, pointing and magnification) and infer axial tilt, relative masses and the law of attraction. A human-guided agent improved from 79 to 97 out of 100 over five submissions on ten fixed systems. Two lessons emerged. An image may simply confirm that a target is centred. The parallax then comes from combining simultaneous pointings at two sites. The precision needed to reject a rival law depends on how far the predictions diverge in the chosen context. In a separate randomized evaluation, mean scores for 19 agent configurations ranged from 17.84 to 87.45. Only three earned any credit for identifying the functional form of the force. Agents still struggle to find where familiar physics fails. The benchmark itself rewards fitting familiar models; future tests should challenge agents to identify the variables and interactions of unfamiliar worlds. 

---
# How Can Existing Lab Instruments Become Self-Driving? A First Look at KVM-Based Computer-Use Agents 

**Authors**: Masatoshi Hanai, Ryo Ishikawa, Taichi Kusumi, Yuta Suzuki, Masaki Adachi, Toshihiro Hanawa, Toyotaro Suzumura  

**Link**: [PDF](https://arxiv.org/pdf/2612.40874)  

**Abstract**: Self-driving laboratories aim to accelerate scientific discovery by letting AI plan and run experiments in a closed loop, which requires every instrument to be controllable by software. Existing laboratories often fall short of this requirement, because many of their instruments are operated only through a GUI for human use. The instrument PC, which runs the GUI, is kept offline and cannot accept additional software. In this work, we explore computer-use agents that operate an instrument PC entirely from outside through an IP-KVM (keyboard, video, mouse). Because the agent only observes the HDMI output and sends USB keyboard and mouse events, nothing is installed on the instrument PC. To evaluate these agents, a large language model (LLM) generates tasks from software manuals, and an LLM judge decides from the recorded actions and screens whether each run succeeds. Our preliminary evaluation covers 459 basic tasks, each a single documented operation, in three applications (Gatan Microscopy Suite, PPMS MultiVu, and Micro-Manager). Even with no skills or instrument-specific tools, a bare model already succeeds on more than 90% of these basic tasks in every application (Claude Opus 5.5: 94.2-96.8%; GLM-5.3-Flash: 64.6-84.9%). These early results show that basic operation is already accurate, due to the agent's capability in computer use and its sufficient scientific knowledge. The remaining challenges are high-level tasks, the cost of a run, safety, and live instruments with real-time operation. 

---
# DuplexOne: Real-Time Tool and Computer Use with a Single Full-Duplex Policy 

**Authors**: Yuxiao Cheng, Xinxin Song, Zhao Yang, Kaidi Yang, Shiyu Zhang, Jingduo Pan, Yinan Shi, Yawei Jueluo  

**Link**: [PDF](https://arxiv.org/pdf/2612.40869)  

**Abstract**: Full-duplex speech models enable natural voice interaction by listening, speaking, and handling interruptions simultaneously, yet they cannot call external tools or control a live desktop GUI. Conversely, tool and GUI agents expect turn-based prompts, while cascade and foreground--background pipelines struggle with pause timing and cannot reliably halt or redirect actions mid-execution. We introduce DuplexOne, a 9.5B full-duplex multimodal model that unifies continuous speech, live screen observations, tool invocation, and GUI control on a shared real-time timeline... We train the model in three phases: reasoning-augmented agentic SFT for core tool-calling and computer-use capabilities, full-duplex SFT for direct real-time turn-taking and interruption handling, and closed-loop online reinforcement learning on live Ubuntu desktops to directly optimize multi-step execution and real-time decision making from environment feedback. On Full-Duplex-Bench v3 for spoken tool calling, DuplexOne RL surpasses all released open-weight baselines with 55% Pass@1 and 94.8% Tool F1 (within 1pt of DuplexOne SFT at 56% Pass@1 and 96.0% Tool F1), while ranking first among released open-weight models on Full-Duplex-Bench v1.5 overlap discrimination (82.00% overall, exceeding GPT-Live-1 and Gemini 4 Live) and preserving strong turn-taking on Full-Duplex-Bench v1. To evaluate real-time full-duplex computer use, we further construct DuplexCUA-Ubuntu, a bilingual live-Ubuntu desktop benchmark of 834 episodes assessing collaborative agency across hesitations, mid-task interruptions, and background speech. On DuplexCUA-Ubuntu, DuplexOne achieves 56.1% overall success and 55.7% across full-duplex interactions (96.7% retention), surpassing 12B--19B cascade and foreground--background baselines at 2.3--3.9x lower completion latency. 

---
# OphENV: Do VLM Agents Selectively Rely on Real, Imperfect Ophthalmic Diagnostic Tools? 

**Authors**: Zhuo Deng, Zhicheng Du, Menghui Zhang, Lan Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.40861)  

**Abstract**: Vision-language model (VLM) agents increasingly call specialist tools for clinical diagnosis, and their evaluation implicitly assumes that a successful call provides reliable evidence. Real clinical tools break this assumption: they can return plausible, well-formed results that are wrong, without reporting an error. We call these silent tool failures and ask whether agents reject them or follow them. We introduce OphENV, an ophthalmic agent environment that connects 258 expert-reviewed hospital cases to real, imperfect diagnostic tools. By pairing each episode with a no-tool episode of the same model on the same case, OphENV separates three questions: whether the agent reaches the decisive tool, whether it keeps a correct output, and whether it recovers from a wrong one. Across nine VLMs, tool access brings no reliable gain in accuracy. Correct outputs help and wrong outputs hurt, and the two effects largely cancel. Agents reach the decisive tool in 56-79% of cases but recover from silent failures in only 2-23%, and guaranteeing access to the decisive tool does not repair this. Current agents respond to tools without relying on them selectively, a failure that end-to-end accuracy conceals. 

---
# When Multi-Institutional Dataset Aggregation Masks Shortcut-like Behavior in Foundation Models for Medical Imaging 

**Authors**: Elodie Germani, Fatima Zeineddine, Charbel Mourad, Shadi Albarqounia  

**Link**: [PDF](https://arxiv.org/pdf/2612.40841)  

**Abstract**: Foundation Models are increasingly used in medical imaging, yet their behavior under severe domain heterogeneity remains poorly understood. We study pretrained image encoders as feature extractors for mammography classification across ten datasets spanning diverse acquisition pipelines, populations, and geographic regions. Classifiers trained on aggregated heterogeneous data exhibit dataset-dependent failure modes, with substantial disparities in error rates, confidence, and calibration across datasets. At the representation level, dataset identity is readily recoverable from Foundation Model embeddings, whereas clinical labels are less separable, indicating a low task-to-dataset signal ratio. These findings are consistent with shortcut-like behavior, where dataset-associated structure is more accessible to downstream classifiers than transferable clinical signal. Sequential vector decomposition further shows that much of the linearly recoverable task signal lies in dataset-aligned subspaces, limiting the task information that remains after suppressing dataset-related directions. An exploratory metadata-guided analysis identifies age-associated, label-dependent shifts in predicted probabilities, suggesting cohort-level candidate mediators of dataset-dependent behavior. Dataset-adversarial training, worst-group optimization, and balanced fine-tuning reduce some dataset-level disparities, but robustness gains often come at the expense of aggregate performance. Together, our results show that classifiers trained on Foundation Model features from aggregated datasets can exhibit shortcut-like behavior, highlighting the need for evaluation protocols and representation-learning objectives that explicitly assess and reduce entanglement between spurious and clinical signals. 

---
# Information-Preserving Subgraph Learning with Mamba for Scalable Traffic Speed Prediction 

**Authors**: Pritam Bikram, Shubhajyoti Das, Arindam Biswas, Bhargab B. Bhattacharya  

**Link**: [PDF](https://arxiv.org/pdf/2612.40837)  

**Abstract**: Accurate traffic speed prediction is a fundamental requirement for Intelligent Transportation Systems to mitigate congestion, economic losses, and environmental impact. Graph-based models have demonstrated strong predictive capability; however, they often operate on full-scale traffic graphs, leading to redundant information propagation and substantial computational overhead. Moreover, increased model complexity in recent approaches does not necessarily translate to improved scalability or robustness. Existing spatial-temporal frameworks predominantly rely on recurrent architectures such as GRU and LSTM or attention-based transformers to model temporal dependencies. However, integrating lightweight state-space models such as Mamba into graph-based spatial-temporal learning remains challenging. In addition, traffic networks often contain nodes exhibiting highly similar temporal patterns, resulting in redundant spatial information that increases model complexity and introduces ambiguity in prediction. This paper proposes an information-preserving subgraph learning framework with Mamba-based temporal modeling for scalable traffic speed prediction. We construct correlation-driven subgraphs to compress the original traffic graph while retaining essential spatial characteristics, thereby mitigating duplicate information propagation. GraphSAGE is employed to extract localized spatial representations from the compact substructures. To efficiently capture long-range temporal dependencies, a bidirectional Mamba architecture is incorporated within the spatial-temporal framework. External contextual factors, including weekday and holiday indicators, are integrated through attention-based fusion. Experiments on four benchmark traffic speed datasets demonstrate that the proposed approach improves prediction accuracy, highlighting its effectiveness for large-scale Intelligent Transportation Systems. 

---
# A Spectral Theory of Explanations: Connecting SHAP Values with Formal Explanations 

**Authors**: Marcelo Arenas, Ricardo Rodriguez-Reveco, María Alejandra Schild  

**Link**: [PDF](https://arxiv.org/pdf/2612.40833)  

**Abstract**: Recent work has derived a closed-form expression for SHAP values in terms of the Walsh-Hadamard representation of Boolean functions. Motivated by this connection, we develop a unified spectral framework for comparing explanation notions defined in fundamentally different ways, including SHAP values, abductive explanations, and formal feature irrelevance. We represent Boolean classifiers as sign functions and use their Fourier expansions to express these notions in a common language; throughout, SHAP denotes interventional SHAP under a uniform background distribution. This reveals that their disagreement arises from different ways of combining the same spectral terms: SHAP reweights interactions by their order, whereas irrelevance is governed by exact cancellations. The framework yields bounds on the SHAP value of an irrelevant feature, with dimension-free guarantees for decision trees and majority-vote tree ensembles. We further show that several attribution indices used in practice are linear functionals of the Fourier coefficients. This motivates the question of whether one can define a linear index whose score vanishes exactly for irrelevant features. We prove that this is impossible in general. Finally, we move beyond linearity and construct a polynomial index that does vanish exactly for irrelevant features. 

---
# Are Images Necessary for Visual Safety Alignment? 

**Authors**: Langqi Yang, Tianhang Zheng, Yuhan Li, Kedong Xiu, Mengnan Zhao, Youbang Sun, Qiaosheng Zhang, Chaochao Lu, Zhan Qin, Kui Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.40825)  

**Abstract**: Visual safety alignment for vision-language models (VLMs) typically relies on safety training images. Text-only training, by contrast, is widely assumed to transfer poorly to visual inputs without extra mechanisms to bridge the modality gap between vision and text. Here we present two findings that motivate us to rethink this assumption. First, we find that text specifies safety-relevant conditions more reliably than images. As safety rules evolve, a textual description can be updated precisely through simple modifications, whereas retrieved or generated images usually omit or distort critical safety details. Second, the query format gap seems more important than the modality gap in the VLM representations of safety queries. For queries with equivalent content, a text input and an image input with a similar format have closer representations than two inputs of the same modality with different formats. Based on these findings, we propose Text-based Visual Safety Alignment (TVSA), which retains safety-relevant information in text and organizes the training data to match the format of visual safety queries. To improve safety while preserving normal responses to benign requests, TVSA applies a balanced Kullback-Leibler (KL) objective to the language decoder through low-rank adaptation (LoRA). The entire alignment process requires neither safety training images nor explicit modality-bridging mechanisms. We evaluate TVSA across three VLM families and four visual benchmarks against three representative image-based baselines. Trained on text alone, TVSA reduces attack success rates from 8.59-35.05% to 0.34-1.37% and can achieve a safety rate of 91.79-92.90% even when risks appear solely in images. Across all three models, TVSA achieves a better balance between safety and avoiding over-refusal than all three baselines while largely preserving the general visual capabilities of the base models. 

---
# Do LLMs Open Negotiations Like Humans? Opening Behavior, Anchoring, and Debiasing 

**Authors**: Remigiusz Smolinski, Wolfram E. Lipp, Adrian Bauer, Peter Kesting  

**Link**: [PDF](https://arxiv.org/pdf/2612.40817)  

**Abstract**: Large language models (LLMs) exhibit anchoring-like effects in negotiation, but do they open negotiations as humans do? And how do reasoning and anchoring warnings affect their behavior? We replicate and extend three published human negotiation experiments using eight LLMs, comprising 10,080 individual-decision runs and 8,640 autonomous negotiations. We examine how LLMs initiate negotiations, respond to opening offers and counteroffers, and make subsequent concessions. We compare these behaviors with human benchmarks and investigate the effects of reasoning configurations and explicit anchoring warnings. LLMs reproduce several established patterns of human negotiation behavior, including relationships between opening offers, counteroffers, and final agreements. Yet their opening behavior differs substantially. When instructed to make a first offer, LLMs often adopt more ambitious positions than humans, whereas in conversational negotiations they frequently avoid naming a price. Anchoring warnings are associated with more ambitious opening offers in car negotiations but weaker relationships between opening offers and final agreements in pharmaceutical-plant negotiations. These findings highlight the importance of distinguishing between the strategic use of anchors, susceptibility to others' anchors, and the influence of opening exchanges on negotiated outcomes. 

---
# Thinking with Metacognition: Rebalanced Exploration-Exploitation in LLMs 

**Authors**: Guilong Li, Qionghua Liao, Yihong Tang, Junlin He, Binyu Yang, Chunyu Wei, Yuhuan Lu, Lijun Sun, Wei Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.40806)  

**Abstract**: Even with recent advances in reasoning capabilities, large language models (LLMs) often exhibit greedy behavior when faced with the exploration$\unicode{x2013}$exploitation (EE) dilemma, prematurely committing to the option with the highest estimated value despite substantial remaining uncertainty. To investigate the underlying mechanisms, we adapt a computational model to quantify LLM choice behavior across three bandit settings with human reference. Across ten LLMs, we find that markedly greater sensitivity to value is what most distinguishes LLMs from humans, who engage in exploration more frequently. Moreover, native reasoning (i.e., Thinking mode) is generally found to give rise to or exacerbate this difference, suggesting that humans and LLMs differ substantially in their cognitive and decision-making processes. We therefore conduct further analysis of reasoning traces, revealing that LLMs frequently translate value comparisons directly into choices. This ``value-to-action'' shortcut suggests insufficient engagement in metacognition$\unicode{x2014}$evaluating the reliability of one's own judgments and regulating the extent to which they guide choice$\unicode{x2014}$which has been linked to exploration in humans. Motivated by this finding, we introduce lightweight prompts to scaffold metacognitive monitoring (e.g., assessing confidence) and control within LLMs' own reasoning. Experiments show that these prompts trigger metacognitive processes and systematically reshape LLMs' EE behavior. Specifically, LLMs engage in early uncertainty-directed exploration and adaptively shift to better-informed exploitation as uncertainty declines and the potential gains from further exploration diminish. This adaptive strategy persists in the tested four- and five-arm tasks and, over these longer horizons, yields substantial gains in optimal-arm selection rates and cumulative reward. 

---
# Manushya-7B: Full-Duplex Spoken Dialogue in Hindi 

**Authors**: Indrayudh Mandal, Vandan Raval, Mayank Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.40799)  

**Abstract**: Full-duplex speech models listen while they speak, but building one for a new language has so far required thousands of hours of natively recorded two-channel conversation. We show that speaker-separated web audio can serve as the main training source instead. Our curation pipeline turns Creative Commons-licensed YouTube recordings into 16,503 hours of speaker-separated, word-aligned Hindi dialogue in 477,387 clips. On this corpus we train Manushya-7B, a 7.7 billion-parameter Moshi-based model with a 32,000-token Hindi vocabulary, pretrained for one epoch (about 6.7 billion supervised tokens) and finetuned on 150 hours of native two-channel IndicVoices conversation, in about 600 H200 GPU-hours on a single node. In a paired comparison under identical inputs, decoding and streaming harness with Human-1, the public Hindi model trained on about 26,000 hours of native recordings, Manushya-7B lets the user keep the floor in 95.0\% of backchannel tests against 55.0% (exact McNemar p = 0.00014). It also scores higher on pause handling and on judged reply quality in scripted Hindi service calls. We release the model weights, SAIL, a 1,000-hour subset of the training corpus, and the curation pipeline. 

---
# ORIGIN-0: Embracing Action-Centric Physical AI Pretraining 

**Authors**: Zikang Zhou, Chantong Wang, Hongxin Chen, Liang Zhong, Yangxin Wu, Yiming Wan, Bin Zhang, Ruixiang Sun, Yi Sun, Kai Liang, Ruoyu Chen, Hua Hu, Xingtai Gui, Chuangrong Chen, Jianming Li, Hao Sun, Haokun Wang, Linjunhao Xiao, Lu Zhang, Wei Zhang, Zhaoyuan Zou, Zichao Guo, Peiliang Li, Xiaozhi Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.40796)  

**Abstract**: While multimodal large language models (MLLMs) have unlocked scaling in the digital world, the path toward physical intelligence remains fragmented across vision-language-action models, world-action models, and action-conditioned world models. Beneath this fragmentation lies a foundational question: what learning objective and architecture make Physical AI scalable? Just as language-centric next-token prediction underpins MLLMs, this research explores the same rationale for physical intelligence, i.e., action-centric learning. Through self-supervised next-latent prediction over physical interaction sequences while decoding actions alone without pixel generation, a self-contained objective unifies representation learning, world modeling, and policy pretraining in latent space---a paradigm we term Representation-Action-World (RAW) learning. Realizing this principle demands a physics-native architecture beyond the abstractions of Digital AI. We introduce World Transformer (WoT), a space-time-action backbone featuring native 4D modeling across arbitrary sensors, ViT-free multimodal latent fusion towards scalable encoding, and arbitrary-dimensional, variable-length action chunk generation for heterogeneous embodiments. Together, they give rise to ORIGIN-0, the first physics-native foundation model pretrained in a truly end-to-end regime---entirely from scratch, without knowledge distillation, and in a single stage---powered by a universal data engine unifying 28,000 hours of driving, manipulation, navigation, and egocentric data. At a compact 1B-parameter scale, ORIGIN-0 transfers seamlessly across autonomous driving and embodied applications. To our knowledge, it is the first end-to-end Joint-Embedding Predictive Architecture (JEPA) to achieve frontier performance on non-toy, multi-domain Physical AI benchmarks, establishing a shared foundation across diverse tasks and embodiments. 

---
# Rewriting the Attack Surface: How Query Rewriting Amplifies Knowledge Extraction in Retrieval-Augmented Agents 

**Authors**: Yixing Dai, Xinghai Wei, Ruixi Yu, Hecheng Cai  

**Link**: [PDF](https://arxiv.org/pdf/2612.40789)  

**Abstract**: Retrieval-Augmented Generation (RAG) is increasingly used by generative AI agents to access external information before taking actions or producing responses. In these workflows, query rewriting is commonly used to improve retrieval by reformulating user queries, thereby affecting what information is retrieved and included in the agent's context. This raises an important safety question: can query rewriting designed to improve retrieval unintentionally increase the exposure of external knowledge under adversarial interactions? In this paper, we study the impact of query rewriting on black-box RAG knowledge extraction. Specifically, we examine four representative query rewriting strategies, Query2doc, HyDE, Iter-RetGen, and RAG-Fusion, across four knowledge domains and five LLM backbones. Our results show that query rewriting, although originally designed to improve retrieval quality, can amplify knowledge leakage at both retrieval and generation stages. Moreover, we show that attackers can also leverage query rewriting to strengthen knowledge extraction attacks: a single attacker-side rewriting step improves extraction performance by up to 6.5 percentage points, without requiring any modification to the target RAG system. These results identify query rewriting as a critical security component in RAG agents, showing that mechanisms designed to strengthen an agent's information-acquisition capability can simultaneously reshape its attack surface. 

---
# Large Language Models 

**Authors**: Milad Vazan  

**Link**: [PDF](https://arxiv.org/pdf/2612.40786)  

**Abstract**: This book grew out of the lecture notes for the course \emph{Large Language Models}, an undergraduate course offered in the Department of Computer and Data Science, Faculty of Mathematical Science, Shahid Beheshti University, Tehran, Iran. Because the notes ended up covering a large amount of material, I decided to turn them into a book. 

---
# AHR-MBConv-UNet: Multi-Task Breast Lesion Segmentation and Classification via Adaptive Preprocessing and HRM-GAN Synthesis 

**Authors**: Hari Mohan Rai, Anwar Ghani, Aditya Pal  

**Link**: [PDF](https://arxiv.org/pdf/2612.40784)  

**Abstract**: Breast cancer remains one of the most commonly diagnosed cancers among women worldwide and a leading cause of cancer-related mortality, making early and accurate detection essential for improving survival. We present a robust end-to-end framework comprising three novel components: (i) a tumor-aware adaptive preprocessing pipeline, (ii) the AHR-MBConv-UNet model with high-resolution MBConv (HR-MBConv) blocks, and (iii) HRM-GAN, a high-resolution MBConv-based generative adversarial network that synthesizes 10,000 realistic images to address data scarcity.
The preprocessing pipeline performs perceptual deduplication (pHash, with 137 duplicates removed), lesion-centric adaptive-margin ROI cropping (reducing the background ratio from 68.4% to 11.2%), ROI-restricted CLAHE, anti-aliased super-resolution, and rigorous two-stage intensity normalization. This stage improves the lesion contrast-to-noise ratio by 126%, SSIM by 16.2%, and PSNR by 3.7 dB, while increasing the inter-dataset variance reduction metric from 43.2% to 85.6% (p < 0.001).
AHR-MBConv-UNet preserves fine-grained details, achieving strong performance across four public datasets (BrEaST, BUSI, Thammasat, and HMSS) using five-fold cross-validation. For segmentation on BrEaST and BUSI, it attains an mDice of 0.86, mIoU of 0.76, mTversky of 0.81, mGDC of 0.86, and Dice loss of 0.14, outperforming YOLOv7, YOLOv8, and the Segment Anything Model (SAM). For binary classification (benign vs. malignant) across the four datasets, it achieves 95.38% accuracy, 95.43% precision, 95.33% recall, 95.35% F1 score, 95.38% F-beta score, 95.43% negative predictive value, 95.43% specificity, 90.75% markedness, and 90.85% informedness. Prospective real-time validation is underway. 

---
# PlayForge: Test-Time Training of Multimodal Agents for End-to-End Game Creation 

**Authors**: Zheng Zhang, Qi Chai, Yibo Gu, Yezhang Huang, Lu Yang, Zixun Sun, Hao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40781)  

**Abstract**: Large language model (LLM) agents have shown strong potential in automated game creation. However, existing methods mostly rely on prompt-driven multi-agent pipelines with frozen visual perception and fixed review orders, or static policies trained only before deployment. On an unseen game, even frontier coding loops struggle to locate brief visual bugs in long playtest videos without burning massive token budgets, and often break working features during blind multi-round repair. To overcome these limitations, we present PlayForge, an online test-time training framework for end-to-end game creation across 2D and 3D environments. Starting from a play-guided initial build, PlayRoute performs online MoE router training on a lightweight 3B-active local selector, updating only 0.06% gating weights from agent inspection traces to extract diagnostic frames. ReWire then performs replay-rewarded topology optimization over a learnable attributed review graph, adapting modality connections, preservation directives, and local Python tools without feature regression. Extensive experiments across GameCraft-Bench, retrieval logs, multiple LLM backbones, and 3D tasks with GPT-6.2-Astra show that PlayForge surpasses multi-round unguided coding baselines within a single verification pass while cutting acceptance verification tokens by 27.5% and multimodal verification traffic by 20.3%. 

---
# Ask It Differently, Get a Different Verdict: How Rewording Steers the Business Judgments of Large Language Models 

**Authors**: Michele Grazioli, Giovanni Cugliari  

**Link**: [PDF](https://arxiv.org/pdf/2612.40778)  

**Abstract**: (1665 caratteri; limite 1920) Do language models' business judgments depend on how the question is phrased? In a preregistered experiment, 20 models received eight open business judgments, each in ten fact-preserving rewordings in English and ten in Italian, 100 times per rewording (320,000 calls). Rewordings changed the rate of favourable verdicts beyond sampling noise in 61% of model-scenario-language units, meeting the preregistered criterion (H1); the median gap between the most and the least favourable rewording was 39 percentage points, against 13 expected from noise, and a crossed random-effects model found wording effects in all 20 models. Language effects were specific rather than systematic (H2 not supported), and newer models were not more robust, although equivalence could not be established (H3 inconclusive). Exploratory analyses show that wording is a hidden lever. The rewording most favourable on one model raised the favourable rate of the other 19 by 8 points (95% CI 5-11; noise alone, below 1), so whoever phrases a request can tilt the verdict without changing a fact. Repetition does not reveal this: when 100 repetitions of one rewording agreed at least 90% of the time, another rewording still reversed the majority verdict in 8% of cases, against none expected from noise. Single-wording studies are misled: with one rewording per language, 70% of simulated studies found language effects in most models in two or more scenarios, against one scenario with all rewordings. We release the labelled responses as BizVerdicts-320k. Studies and systems that elicit judgments from language models should sample several wordings and report the variance between them. 

---
# The Ontology Bound: Measuring What Evaluations of Enterprise LLM Agents Can Detect 

**Authors**: Rinaldo Festa, Giovanni Cugliari  

**Link**: [PDF](https://arxiv.org/pdf/2612.40776)  

**Abstract**: Benchmarks for language-model agents on enterprise data are hand-written, saturate quickly, and do not state which errors they can detect. We argue that this capability is fixed by the ontology an evaluation is built from, and formulate the ontology bound: an evaluation detects only the agent errors its ontology can describe. Evalogy, an open instrument, derives test suites by fixed rules from a typed ontology of structure, behaviour and governance, generates a synthetic organisation with field-level lineage, and grades agents deterministically, with a cause for every failure. Because the suite of a reduced, outdated or agent-built ontology is a restriction of the reference suite, lost detections are measured on one stored run against random-removal controls, as in mutation analysis. On a hand-written predecessor suite, 8 of 17 model arms reach 100% strict pass^3 and no pair among the top nine differs significantly. On a 299-probe derived suite, seven fixed strategies fail only in the families governed by the elements they ignore, and 23 of 36 class ablations lose significantly more detections than chance, each one removing probes governed by a rule the strategy ignores. In a preregistered panel of five models, giving the ontology to the agent produced no relevant benefit; an exploratory re-scoring after a scorer defect suggests gains of 11 to 16 points for three models. 

---
# All Gates Green: What Automated Checks Catch and Miss in an LLM Engine for Early-Stage Product Innovation 

**Authors**: Yiwu Qiu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40769)  

**Abstract**: Multi-step LLM systems now research a market, generate product concepts, rank them and write the report with little supervision. Their builders add automated gates between steps, and a run in which every gate passes is easily read as a run whose conclusions hold. We examine that reading in a working engine for early-stage product innovation, using its logs, two of its finished reports and fault injection. Across six runs the gates returned results 765 times and sent work back 81 times, mostly for missing or malformed items. We then audited two reports that had passed every blocking gate that ran. Two LLM auditors flagged 59 claims. A second LLM checked each flag against the run's own records and confirmed 46 errors, 17 of them serious enough to change what a reader would do. In the injection study the deployed gates caught 629 of 691 faults of form or existence, such as an altered quotation or an unknown source identifier in the evidence records. They caught 3 of 2,862 faults of meaning, such as a wrong unit, a reversed comparison or a real source attached to the wrong claim. Three gates were weaker than their authors believed: one compared the report with an allow-list that included the report itself, one missed the very incident it had been written to prevent, and one confirmed that novelty searches had been run without noticing that many concerned a different kind of robot. Stricter deterministic gates caught 43% of the injected report faults but only 2 of the 46 real errors. Each auditor used under 1% of the tokens of the run it audited. We conclude that a gate should be named for what it compares, tested on inputs known to be bad, and never reported as evidence that a conclusion is right. 

---
# Loop or Ask? Where Decision Models Should Spend Extra Compute 

**Authors**: Peize Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.40766)  

**Abstract**: Decision models choose among the options of a question about a text state in a single forward pass, without generating text. They are fast but often fail on decisions that require combining several facts of the state. A decision has two parts, reading the facts and combining them, and we ask which part each of three ways of spending more compute repairs: loop, which runs the model's layers several more times; ask, which runs a decomposition of the decision, a procedure that has the model look up one fact at a time and combines the answers; and reasoning in generated tokens. We compare them on three families of decisions with exact answers, each needing one kind of combination (rules checked in order of priority, a chain of links, and planning on slippery FrozenLake), and on decisions from the text game ALFWorld, using released looped decision models. Loops mainly improve reading: accuracy on single facts rises steeply with the number of loops, while the ability to combine facts improves less and saturates, by a few more links on chains and short of the priority order on rules, and on planning more loops make the model confidently wrong. A decomposition does the combining in code and leaves the model only lookups. It solves the rule task, where describing the procedure to the model closes only part of the gap, and reduces planning to reading the map; sub-questions that themselves combine facts fail, on FrozenLake as on ALFWorld. Reasoning in tokens follows long chains and long transcripts best, at a much higher latency; on FrozenLake a model of this size does not plan within its thinking budget, and when told the algorithm it does not finish running it. A strong language model, given three solved examples and a description of what the decision model reads reliably, writes decompositions nearly as good as ours. In short: loop to read, decompose to combine, think to follow long chains. 

---
# A$^{4}$: Tree-Based Adaptive Action Anticipation and Allocation for LLM Agent Evolution 

**Authors**: Han Ding, Jianing Hao, Yuanjian Xu, Yongyao Duan, Ran Chen, Changwei Xu, Tianze Sun, Peng Luo, Da Lei, Guang Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40763)  

**Abstract**: The evolution of LLM-based agents is essential, as it enables sustained improvement in their problem-solving abilities. Prior work has focused on leveraging training data derived either from an agent's own behavior, such as refining decision sequences, or from stronger external agents, including expert or teacher models, to improve performance on agent tasks. However, when exploring candidate trajectories, these methods allocate their sampling budget uniformly across all decision steps, overlooking that individual actions contribute unequally to the final task outcome. To overcome this limitation, we propose A$^{4}$, a theoretically grounded framework that models the decision process as a tree and decomposes trajectory-level variance into per-step contributions, enabling adaptive allocation of the sampling budget toward high-uncertainty decision points. Extensive experiments across three representative interactive environments demonstrate that A$^{4}$ achieves 11.7% relative improvement over the strongest baseline. For reproducibility and future research, we release our code at this https URL. 

---
# What Drives On-Policy Self-Distillation? From Privileged Information to Epistemic Contrast 

**Authors**: Yongkang Yang, Zhezheng Hao, Jiarui Yu, Hong Wang, Lixin Liu, Qiang Lin, Xiaoyun Liang, Hande Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.40749)  

**Abstract**: On-Policy Self-Distillation (OPSD) offers an appealing approach to improving the reasoning capabilities of large language models by leveraging privileged context, such as reference solutions or environment feedback. However, recent studies show that such context does not reliably improve reasoning and can even degrade performance. To understand the underlying mechanism of OPSD, we systematically examine how different forms of privileged context affect training performance. Intriguingly, we uncover the Epistemic Contrast Law: the difference in the level of reflection between teacher and student, measured before training, strongly predicts the student's performance after training. This shows that reflection contrast, rather than solution content, governs the effectiveness of OPSD, while single-context distillation remains capped by the teacher. Building on this, we propose Epistemic Contrastive Self-Distillation (EpiC), which contrasts a frozen model under deliberative and direct contexts to form a static target without reference solutions or verifiers. Within a unified optimization framework, we theoretically show that EpiC preserves strict convexity with a unique optimum beyond a single teacher, and that its closed-form target avoids iterative repulsive drift. Across 14 configurations spanning six models, three families, and four regimes, EpiC consistently improves over base models and outperforms standard OPSD, surpassing native thinking baselines on competition math in cross-mode distillation while generalizing across reasoning domains. 

---
# Authorization-Preserving Context for AI Agents 

**Authors**: Genliang Zhu, Chu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40743)  

**Abstract**: Long-horizon AI agents assemble provider requests from instructions, tool results, summaries, checkpoints, and handoffs. Source authentication alone cannot prevent the final request from becoming incomplete, role-elevated, cross-scope, stale, or detached from a later effect.
We present a request-complete protocol for authorization-preserving context lifecycles. Typed fragments retain source authority, native-role ceilings, scope, purpose, validity, obligations, lineage, and revocation epochs outside lossy text. Proof-carrying transformations preserve their meet; a current-state gate seals an exhaustively covered request and a uniquely claimable outbox entry; a response certificate binds to the successful claim; and effect certificates bind a local committed-state marker to that request. Formal semantics establish non-amplification, obligation preservation, scope-safe mobility, freshness, and effect confinement under complete-mediation assumptions.
Our evaluation implementation provides a reference lifecycle, an independent checker, and closed-world logical-request adapters for frozen Codex CLI and Gemini CLI versions. A source audit verifies 30 hook anchors, 30 unique source blobs, and 23 fail-closed exclusions. The checker accepts two valid 15-event complete-lifecycle traces and one valid 10-event cross-scope migration trace, and rejects 78 traces from 39 mutants. An external audit covers 50 license-eligible public Skills with 914 closure entries, 15 COMPINT units, and a deterministic 256-unit GitSkills sample. All 963 transformations preserve six audited capsule relations; all 4,815 field-removal controls are rejected. These provider-free results establish the stated logical and static evidence boundaries. The unique claim is not a network-send observation, and the committed-state marker is not an external effect. 

---
# How Visual Encoder Features Shape Interpretations of Ambiguous Figures 

**Authors**: Junfei Lin, Jiehui Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.40730)  

**Abstract**: Ambiguous figures offer a way to examine how features in the vision transformer (ViT) visual encoder contribute to competing interpretations in vision-language models (VLMs). We analyzed nine VLM configurations across 13 stimulus families using layerwise sparse autoencoders (SAEs). Unambiguous control images identified feature pools associated with each interpretation. We traced these pools across visual layers, ranked features by their standardized activation on an anchor image, and compared steering and ablation of Top1, Rank2+3, and Top3. We then tested the fixed Top3 features on 20 within-family variants. Across 117 model-family pairs, responses were detected in 114 pairs for interpretation A and 116 for B. First coactivation occurred in the middle third in 68/114 pairs, whereas joint activity peaked in the deep third in 96/114. Top3 steering and ablation produced effects in the expected directions in 93/116 and 98/116 anchor pairs. Rank2+3 exceeded Top1 in 75/116 steering and 80/116 ablation comparisons. After averaging over variants, both interventions retained positive effects in 104/116 pairs. These findings placed the coexistence of interpretation-associated features before visual readout and showed that features beyond the highest-ranked feature contributed to VLM responses. 

---
# A Comparison of Human and AI-Generated Formalisations of Hochster's Theorem 

**Authors**: Archibald Browne, Fangming Li, Cristopher Salvi  

**Link**: [PDF](https://arxiv.org/pdf/2612.40714)  

**Abstract**: Hochster's theorem is a classical result connecting commutative algebra, algebraic geometry, and general topology. In this paper, we present two Lean formalisations of this theorem: one produced by an autoformalisation pipeline and the other carried out manually by a human. We compare the resulting developments on various points, including reusability, conciseness, elaboration time, and semantic faithfulness to the original mathematics. On the human side, we describe the main design choices that guided the formalisation and explain how they simplified the development. On the AI side, we provide an account of the autoformalisation methodology, including architectural features that distinguish it from existing approaches. Rather than concluding that either project is superior, we discuss the merits of each of the two distinct styles of formalisation. We conclude by considering how the increased feasibility of automatic verification could impact the research process and beyond. Both the human-written and the AI-generated formalisations are publicly available in online repositories. 

---
# Lambda Meta Genesis: A Self-Programming Agent Framework with Scoped Procedural Memory 

**Authors**: Taiwu Yao, Xinjie Hou, Jingqing Liang, Haiyong Guo, Yang Liu, Longxin Lin, Lin Cui  

**Link**: [PDF](https://arxiv.org/pdf/2612.40671)  

**Abstract**: As large language model (LLM) agents increasingly undertake long-horizon tasks, their ability to accumulate and reuse executable experience across sessions becomes crucial for sustained task performance. Existing memory mechanisms often retain experience as textual records, leaving agents to reconstruct executable procedures for subsequent tasks. Although executable skill libraries enable direct reuse, previously acquired skills may depend on contextual information that is unavailable in new sessions. Moreover, successful execution in one context does not guarantee that a skill should be retained or shared across others. To address these challenges, we propose Lambda Meta Genesis (LMG), a self-programming agent framework that enables agents to accumulate and reuse executable skills and workflows across sessions without updating model parameters. LMG introduces Memory Continuation (MC), which organizes experience within hierarchical scopes and separates the assessment of immediate applicability from decisions about long-term retention and cross-session promotion. We evaluate the historical information retrieval and utilization capabilities of MC on two long-term memory benchmarks. With MC, the agent achieves 88.5% accuracy on 757 questions from four LoCoMo conversations and 91.2% on all 500 LongMemEval-S questions. 

---
# Do LLMs Transfer Structural Knowledge? Probing Structural Inference as a Cognitive Capability in LLMs 

**Authors**: Minsung Hwang, Heehyeon Kim, Kyeongryul Lee, Joyce Jiyoung Whang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40670)  

**Abstract**: Structural knowledge refers to relational patterns that capture an underlying organization beyond the specific entities and contexts in which those relations occur. While recent studies have examined cognitive biases and reasoning behaviors in large language models (LLMs), whether LLMs can infer such structures from natural language and transfer them across contexts remains unclear. We introduce INSTILL, a framework for INvestigating the STructural Inference in LLMs through tasks that require transferring structural knowledge. Each task presents a reference context and four candidate contexts, only one of which preserves the underlying relational structure of the reference. Drawing on five representative structure families motivated by cognitive science, INSTILL constructs diverse structural patterns and contextualizes them as cognitive scenarios grounded in nine domains spanning spatial, social, comparative, and temporal relations. These tasks require models to infer the latent structure from natural language and generalize it across contexts with different entities, relationships, or domains. INSTILL enables controlled analysis of how structural inference varies across structure families, domain congruency, and increasing structure sizes. Our results show that several recent models maintain stable structural inference across domain shifts and increasing structure sizes, whereas smaller variants of the same model families exhibit larger performance drops and greater sensitivity to domain congruency and local relational patterns. 

---
# Experimental design and scoring shape model rankings across biological AI benchmarks 

**Authors**: Tian Cai, Gangxuan Zhou, Zhong-Qi Fan, Alfred Wei Chieh Kow, Guo-Yue Lv  

**Link**: [PDF](https://arxiv.org/pdf/2612.40659)  

**Abstract**: Leaderboards guide the choice of AI models in biology, yet the reliability of their rankings has not been examined across the field. We treat biological benchmarks as experimental designs, whose tasks are few, related and different in kind, and analyze 16 configurations of six benchmarks spanning protein fitness and structure, single-cell analysis, genomics, pathology and drug discovery, with about 530 entrants and 840 tasks. No single best model could be identified in 12 of the 16 configurations, and rankings were less reliable for new kinds of task than for new experiments of the kinds already included. To compare sources of uncertainty in one unit, we rebuilt each leaderboard under alternative samples of experiments and scoring choices. Experimental design and scoring protocol reordered the leading models by similar amounts, and together changed a median of 16% of leading pairs. These changes fell mainly on differences that the benchmark had not resolved: resolved pairs were reversed in 4% of rebuilds on average, against 32% for unresolved pairs, and the new leader came from the original confidence set in a median of 99% of rebuilds. The same analysis shows which experiments are worth adding: in ProteinGym, assigning 50 new proteins to the least represented function types is projected to narrow the resolution by 27%, against 10% if present proportions are kept. Leaderboards should report sets of candidate best models and resolved differences, not only a single ranked list. 

---
# Text-to-SQL, Chain-of-Thought, graph-based reasoning, semantic parsing 

**Authors**: Tianyu Cheng, Qun Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.40646)  

**Abstract**: Chain-of-Thought (CoT) prompting has significantly advanced Text2SQL parsing by eliciting step-by-step reasoning. However, typical approaches for Text2SQL model the parsing process as a strictly linear text sequence, which is unfortunately not well aligned with the relational, non-linear nature of database schema. Such misalignment may lead to severe error propagation, where an initial mistake compromises subsequent SQL generation. Meanwhile, existing graph-based Text2SQL models essentially encode static database schema, remaining largely agnostic to ad-hoc reasoning process. To enable ad-hoc structured parsing, this paper presents a novel approach of internalized Chain-of-Thought for Text2SQL (iCoT-SQL). It first constructs a heterogeneous CoT graph that explicitly models parsing steps as active nodes alongside the natural language query and database schema. By defining structural edges that capture logical flow and schema linking, it implicitly reformulates the task from generating a linear reasoning sequence to structured routing within a CoT graph. iCoT-SQL leverages a routing-driven attention mechanism in the phase of model training to dynamically supervise structured parsing process. To empirically validate the efficacy of iCoT-SQL, we have implemented it based on the encoder-decoder architecture of T5 model. {Our extensive experiments on Spider, its two robustness variants, and BIRD show that iCoT-SQL achieves consistent performance gains over the existing linear and graph-based alternatives, with the biggest gains concentrated on Hard and Extra-Hard queries. Furthermore, the rigorous controlled experiments, in which we compare iCoT-SQL against the same backbone receiving the same rationale as plain text, confirm the benefit of internalizing CoT. 

---
# Memory Is Not Permission: Guarding Tool Calls Driven by Agent Long-term Memory 

**Authors**: Cheng Liu, Xingyu Li, Xiaolei Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40629)  

**Abstract**: Long-term memory enables large language model (LLM) agents to reuse information across sessions, but also lets poisoned, tampered, or stale memories influence actions with external effects. Malicious memories can steer an agent to populate sensitive tool arguments with unauthorized values. The fundamental problem is that systems conflate the informational use of memory with authority over tool arguments. Memory derivations such as summarization, merging, updating, and replay can further detach information from its original purpose, validity, and provenance constraints, allowing derived memories to exercise authority unsupported by their sources. We call this failure "authorization amplification" and construct a benchmark for evaluating it across common memory transformations. To prevent malicious memories from driving unauthorized tool calls, we present ATLAS-Scope, an authorization control plane that separates memory content from executable authority. It compiles authenticated delegations recorded in memory into argument-level authorization receipts, prevents authority from expanding during derivation, and mediates sensitive arguments before execution. Across ten model-dataset panels spanning five models, two authorization benchmarks, and the AgentPoison, MINJA, and FragFuse attacks, ATLAS-Scope achieves an average unauthorized tool-call success rate (UTCS) of 0.84% and benign task success rate (BTS) of 95.56%, with 0% UTCS in eight panels. 

---
# Taming Topological Hallucinations in Text-to-SQL via Structural Risk Preference Optimization 

**Authors**: Tianyu Cheng, Qun Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.40621)  

**Abstract**: Even though large language models have significantly improved the accuracy of Text-to-SQL, complex real-world schemas still pose daunting challenges. Generated SQLs may contain topological hallucinations, e.g. fabricated schema entities and attributes, and disconnected join paths. The existing approaches that target these errors usually require the gold SQL of every training question, and may even need to execute candidate SQL queries for hallucination detection. Unfortunately, in real applications, frequently executing SQLs would undesirably consume a lot of computational resources, and it is usually inconvenient for users to provide gold SQLs for model training. To fill this void, this paper proposes RM-DPO (Risk-Margin DPO), a preference fine-tuning method that can effectively tame topological hallucinations without the need for gold SQLs or SQL execution. Specifically, RM-DPO scores sampled queries with an inherent schema risk, which can be computed based on the schema alone, and builds preference pairs between candidates for the same question, including minimally edited pairs that differ only in one topological hallucination, e.g. a single join. Each pair is then trained via a reference-free preference objective with a dynamically calibrated ratio margin that adapts to both the severity and certainty of structural hallucinations. We have empirically validated the efficacy of RM-DPO on the open benchmarks, BIRD, Spider and three Spider variants, based on various backbones. Our extensive experiments show that RM-DPO can effectively reduce structural hallucinations of the well fine-tuned Text2SQL models, thus improving their execution accuracy. It even outperforms the existing DPO approaches requiring gold SQLs. 

---
# From Security to Safety: Towards Non-Adversarial Risks of AI Agents 

**Authors**: Yukun Chen, Jiayuan Li, Yige Liu, Sheng Hang, Chao Feng, Peiyang Li, Fengting Li, Yiming Li, Zhan Qin, Kui Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.40619)  

**Abstract**: As AI agents increasingly enter production workflows and take autonomous actions, ensuring their safe and reliable operation becomes critical for real-world deployment. While existing research has extensively studied adversarial threats in Agent Security, Agent Safety risks arising in non-adversarial settings remain insufficiently clarified and explored. To bridge this gap, we clearly clarify Agent Safety risks as non-adversarial risks: harms caused by agents autonomously taking unsafe actions under benign user intent and without third-party attackers. Building on this clarification, we introduce risk models to capture the causal pathways from risk triggers through inherent agent failures to unsafe actions, and propose a unified framework for organizing these models. We further develop a three-stage risk task generation pipeline that translates abstract risk models into high-quality executable tasks, and use it to construct the scalable NARA-Bench, the first risk-model-driven benchmark for non-adversarial risks of AI agents, which comprises 1,800 executable risky tasks spanning 6 risk models, 12 scenario scopes, 45 tools, and 7 risk-outcome categories, enabling end-to-end, high-fidelity evaluation of Agent Safety. Systematic evaluations show that current agents remain susceptible to severe and diverse risky behaviors even in benign environments. Our findings reveal substantial non-adversarial safety challenges and provide a foundation for evaluating and improving the reliability of agents in real-world deployment. 

---
# Can a Discovery Improve the Next Improver? 

**Authors**: William Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40618)  

**Abstract**: A discovery can change what a learner knows. Can it also change how the next learner makes discoveries? We study what teaching gains can tell us about recursive self-improvement. In a synthetic experiment, one teacher trains a second, who in turn trains a third. Allowing the first teacher to retain successful revisions raises the mean score of the third teacher's pupils by 0.000356 relative to discarding all revisions. In 44 of 48 independent training blocks, all three pupil gains and the gain in lifetime net value exceed prespecified thresholds. In a retrospective comparison, removing two corrections from the update rule preserves all 48 joint verdicts. The full rule wins 23 paired comparisons on the terminal score and loses 25. Losing just three pairings permits a reconstruction with 25 wins while preserving all gains and verdicts. Given both lists of gains and agreement on all verdicts, but no pairings, any win count from 4 to 41 is possible. We then ask what learners can verify for themselves when the underlying law is unknown. In a finite model, even perfect prediction along one trajectory leaves room for better probability forecasts on a fresh start. A separate model quantifies when gathering evidence to guide future teaching pays for itself. The experiment establishes a teaching benefit across two transfers. Whether a particular discovery improves a successor's ability to devise methods remains open. 

---
# NetScribe: Learning to Write Robot Policy Networks from Expert Networks 

**Authors**: Wenzhen Li, Haojian Huang, Xiaofang Wu, Chenxu Zhang, Yunlong Jia, Weitao Ma, Xinjie Zhi, Peiwen Wu, Ming Li, Dongfu Yin  

**Link**: [PDF](https://arxiv.org/pdf/2612.40615)  

**Abstract**: Large language models (LLMs) enable zero-shot robotic control without task-specific training: given a language instruction, they either synthesize a control program or directly predict end-effector poses. While effective for quasi-static pick-and-place, both paradigms break down on dynamic and fine-grained manipulation, where the robot must react continuously to visual feedback at every control step. We introduce NetScribe, a vision-language model (VLM) that conditions on a language instruction and initial scene images to autoregressively emit a compact sequence of weight tokens; added to a shared base network, these weights instantiate a closed-loop visual policy that executes immediately with no demonstrations, reward, or gradient updates. Two designs make network writing learnable. First, a writable policy format places all tasks on a frozen visual encoder, a shared base network, and shared low-rank projections so every policy differs only by a short task delta in one coordinate system. Second, we supervise the writer with verified networks rather than trajectories: an automatic expert network factory begins from an LLM-scripted controller, distills it into a state-based policy via DAgger, improves it with PPO, and jointly distills the result into vision-based experts in the writable format. Across Meta-World, ManiSkill3, and RoboDojo, written networks reach 93.2% success on seen tasks and 29.2% zero-shot on held-out objects and tasks under the anytime-success protocol, outperforming fine-tuned $\pi_{0.5}$ (17.8%); restricting the average to unseen tasks yields 18.5% versus 5.5%. Under the separate fixed-goal, final-state protocol used for code generation, written networks outperform vision-based LLM code generators by over 30 points on dynamic and fine-grained manipulation, and held-out generalization improves steadily as the library of expert networks grows. 

---
# SuperSycophantic: Stress-Testing Frontier Models from Single- to Multi-Turn Sycophancy 

**Authors**: Terry Jingchen Zhang, Oscar Yasunaga, Wenyuan Jiang, Jessica Bo, Florent Draye, Aydin Javadov, Arth Singh, Lucille Muir, Victoria Oldemburgo De Mello, Bernhard Schölkopf, Zhijing Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.40612)  

**Abstract**: Language models trained to maximize user satisfaction often tend to agree with users at the expense of factuality and impartial judgment, a behavior known as sycophancy that poses serious risks in high-stakes decision support. We present SuperSycophantic, a systematic stress-testing framework spanning first-turn context framing and multi-turn user pressure. It covers objective (OBJ) questions with verifiable answers and subjective (SUB) decisions with two balanced, defensible options and no ground-truth answer. Among the nine frontier models evaluated, we find substantial sycophancy even in highly capable models available at the time of our study. Across the evaluated conditions, GPT-5.4 changes up to 37.3% of its initially correct OBJ answers to incorrect ones and switches choices in up to 97.5% of SUB trials. User tone also has a non-monotonic effect: when length and punctuation are held fixed, increasing a user's stated certainty raises SUB switching from 55.7% to 93.0%. However, we found that Claude models consistently stand out as an outlier that switches less often under strong than moderate pressure, which is largely a result of Claude rechecking from scratch under strong pressure. Inspired by this observation, we examined the effect of instructing models to independently recheck from scratch before responding, which cuts sycophantic switching by more than half while preserving self-correction when valid evidence is provided. These findings highlight the need for more anti-sycophancy training and more careful pre-deployment testing of multi-turn sycophancy over longer context. 

---
# MMedVLM-GR: A Task-Aware Group-Relative Optimization Framework for Medical Visual Question Answering and Radiology Report Generation 

**Authors**: Haichao Du, Jie Zhao, FangFang Cui, Yaliang Zhao, An Guo, Jia Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.40579)  

**Abstract**: Ranking responses to a single medical image does not directly teach a model how the likelihood of a finding should change across examinations. We propose MMedVLM-GR, which uses group relative policy optimization to train separate models for medical visual question answering and radiology report generation. For question answering, we reward normalized matches for closed answers and use token F1 to give partial credit for open answers. For report generation, a frozen GREEN evaluator scores candidate reports, and a pairing loss compares the likelihood of the same statement across two examinations whose reference reports explicitly disagree about the finding. Open answer recall and closed answer match reach 62.93% and 79.57% on SLAKE and 39.46% and 75.12% on VQA-RAD, respectively. On 590 single-view IU-Xray examinations, the model achieves 25.35 BLEU, 34.55 ROUGE-L, and 37.37 METEOR, gains of 4.23, 0.51, and 5.61 points over training without pairing in a single run. After supervised adaptation to CheXpert Plus, the report model scores 14.57, 19.93, and 15.46 on the same metrics across 483 examinations. 

---
# Coding Agents as Task Compilers: From Specifications to State-Centric Visual Control Specialists 

**Authors**: Zijing Wu, Honghua Dong, Guo An, Yuhao Yan, Xiang Wang, Qi Tian  

**Link**: [PDF](https://arxiv.org/pdf/2612.40577)  

**Abstract**: In visual control, a coding agent can build the controller rather than be the controller. Using a general-purpose coding agent as the online controller requires repeated model calls during each episode, incurring latency and inference cost. We instead concentrate coding-agent computation in development and formulate task compilation: compiling a task or task family into a reusable specialist that thereafter executes independently through a fixed runtime interface. We instantiate this idea with State-Centric Task Compilation (SCTC), which organizes the specialist around a task-state and memory module $Z$, a visual encoder $E$, and a control policy $P$. The state interface separates the information estimated from images, retained across time, and used for control, providing a compatibility boundary for goal-conditioned reuse and localized recompilation. Across the evaluated manipulation tasks and games, coding agents construct effective frozen specialists. In Craftax, a specialist compiled by Astra achieves similar mean reward to Astra playing the game directly, with about $70\times$ shorter episode runtime. In object pushing, updating only the visual encoder restores success under visual perturbations, while adding a generalization requirement to the specification improves performance on unseen shapes. In Minecraft, frozen specialists use screenshots and keyboard/mouse actions to craft a stone pickaxe within five minutes in unseen worlds. These results show that coding agents can turn task specifications into reusable visual control specialists with low execution overhead. 

---
# Evidence-Driven AI Decision-Making Under Uncertainty 

**Authors**: Balaji Kothandaraman  

**Link**: [PDF](https://arxiv.org/pdf/2612.40569)  

**Abstract**: AI systems that act on delayed, incomplete observations must trade timely decisions against the cost of unsupported actions. We formulate a sequential, budget-constrained decision problem and propose Evidence-Driven Alert Reassessment (EDAR), combining scenario-balanced empirical score alignment, anchor-preferred fusion, joint recalibration and bounded review. We introduce a target-aware Decision Complementarity Audit (DCA) to distinguish limited complementary decisions, unconverted opportunities, anchor regressions and fusion-only gains. On AIT-ADS, 24 development and 48 new-seed replication folds span eight cybersecurity scenarios and three disruptions. An initially favorable precision-burden trade-off did not replicate. At validation budget 1.0 conservative false releases per hour (FA/h), fusion credits 221/330 mapped-stage observations versus 220/330 for the anchor; precision falls from 90.34% to 87.97% and FA/h rises from 0.07893 to 0.10222. The three standalone policies collectively credit just two additional observations beyond the anchor at each budget; fusion converts one without anchor loss. Only 2/44 of the extra credits required for 80% mapped-stage recall lie in the observed complement pool. Bounded review adds no net stage credit. These findings motivate assessing decision-level complementarity before investing in additional score fusion. DCA is an offline audit, not an achievable recall bound or a new release policy. Public code reproduces archived-outcome summaries; the study establishes neither superiority nor independent scenario generalization 

---
# An Agentic Framework with Band-Targeted Conditional Diffusion Augmentation for Predicting Episodic Peak Aquifer Recharge Events Critical for Groundwater Sustainability 

**Authors**: Pramod Lekhak, Debaditya Chakraborty, Hakan Basagaoglu, F. Paul Bertetti  

**Link**: [PDF](https://arxiv.org/pdf/2612.40568)  

**Abstract**: Episodic high-recharge events are critical for replenishing karst aquifers in semi-arid regions, but data-driven models often perform poorly for these events because they are rare and underrepresented in training data. We present the first application of conditional Denoising Diffusion Probabilistic Models (DDPM) for tabular hydrologic data augmentation, generating synthetic recharge samples within upper-tail quantile bands (70-100th percentile). The DDPM framework couples an artificial intelligence (AI) predictor, Extremely Randomized Trees, with physically constrained post-generation filtering. An agentic optimization protocol automates 50 hyperparameter experiments, 15-seed reproducibility tests, and five denoiser-architecture comparisons. We applied the framework to identify high-recharge subbasins across seven basins in the Edwards Aquifer Region of south-central Texas, USA, including basins with frequent zero-recharge conditions and one basin where default augmentation initially failed. 

---
# MAC-Nav: Multi-Agent Collaborative Navigation via Text-Based Reasoning Trace Sharing 

**Authors**: Li Wang, Yi Gao, Yasin Yazicioglu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40565)  

**Abstract**: Embodied navigation requires autonomous agents to perceive, reason, and act within unseen 3D environments, yet existing approaches either rely on pre-built maps without semantic understanding or operate as single-agent VLM systems with no mechanism for inter-agent collaboration. We present MAC-Nav, a training-free multi-agent collaborative navigation framework that repurposes Chain-of-Thought (CoT) reasoning traces as an inter-agent communication channel, consisting of a negation-aware CoT Parser that extracts structured five-field messages (location, explored areas, observed objects, target status, and navigational intent) and a Coordinator that periodically injects these messages into the partner agent's prompt --- requiring no model retraining, shared maps, or centralized planning. Evaluation on 13 HM3D indoor scenes using Qwen2-VL-2B-Instruct with Habitat-Sim shows that adding a second agent improves success rate from 73.3\% to 90.0\% and reduces exploration overlap by 38.3\%, though at the cost of lower path efficiency (SPL drops from 0.733 to 0.282) and increased steps to success (33.8 vs 19.0 for independent agents) due to communication overhead, with ablation studies identifying sync frequency $N{=}5$ as optimal and demonstrating that concise messages consistently outperform verbose ones. Our findings reveal that lightweight, structured communication protocols are preferable for VLM-based multi-agent coordination, as excessive communication frequency and message verbosity both degrade navigation performance. 

---
# The Xu-TGR Criteria for Artificial General Intelligence: From the Concept of Generality to a Minimal Benchmark Design for Quasi-AGI 

**Authors**: Yuanfu Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40545)  

**Abstract**: What should an AI system satisfy to qualify as artificial general intelligence (AGI), and how can those requirements be tested in real work? Using conceptual engineering, this paper starts from existing uses of "general" and combines the goals and outputs of AI systems with the conditions for reliable fulfilment. It proposes three criteria for classification as AGI: Scenario Generality, Population Generality, and Normative Generality. Under the operational definition adopted here, each is necessary and together they are sufficient within the stated scope. Normative Generality sets the level of fulfilment a system must reach in serving different populations in different settings. Whether industry adopts it uniformly is a separate question.
On the conditions needed to realise these requirements, the paper distinguishes three stages. For Quasi-AGI it examines whether a general-purpose core can fulfil assignments reliably, while considering the adaptive demands of the Shallow-AGI stage. It derives four dimensions of observation: abstraction and transfer, task planning and coordination, execution proficiency, and integrity. It presents a minimal benchmark design through household tasks over an eight-hour period. One continuous trial was run, with one model identifier and one configuration. It ended at repair, leaving the other four tasks unobserved. Recalculation from the necessary operations shows that even before the first alignment, the remaining time was already insufficient to satisfy both continuous water supply and repair by the deadline. Four separate diagnostics each began in a new session, and eleven scripted trajectories were checked item by item. These records show how fulfilment can be verified and failure located. The study did not measure service availability across populations or test reliability or between-model discrimination. 

---
# Same Trace, Opposite Outcomes: Auditing Successful Agent Trajectories with Counterfactual Tools 

**Authors**: Ziliang Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40487)  

**Abstract**: An agent tries several tools, declares a task impossible, and earns full credit. What does this success teach a learner about when to stop? We study a terminal agent in 24 synthetic worlds, eight of which have no solution. After fine-tuning Qwen3.5-9B on 47 selected trajectories, correct first submissions rose from 2 to 15, including seven correct declarations of impossibility. Four of those seven had a failed counterpart in a solvable world with exactly the same recorded interaction through submission. We use this observation to audit individual successes offline. We change one unqueried tool response, preserve every logged return, and recompute the verdict by enumerating the permitted solutions. This search recovers the four observed cases and identifies two more, both from pairs the agent solved on both sides. Each counterexample names a query that would distinguish the two worlds. Across all 15 successes, the six flagged cases comprise five refusals and one solution. For a data curator, the missing query offers a way to review a stopping decision while retaining useful examples of tool use. 

---
# Does the Denoising Trajectory Reveal the Source of Uncertainty in Diffusion Language Models? 

**Authors**: Simeon Allmendinger, Lars Böcking, Benedikt Hahn, Céline Marquet, Niklas Kühl  

**Link**: [PDF](https://arxiv.org/pdf/2612.40478)  

**Abstract**: For a large language model, the source of uncertainty determines the appropriate response. An ambiguous prompt calls for a clarifying question, whereas missing knowledge calls for retrieval or abstention. In autoregressive generation, the model decides one token at a time. During a single generation we therefore observe only the distribution over the next position, conditioned on a prefix that is already set. Whether the uncertainty stems from many valid answers or from missing knowledge only becomes visible across repeated generations. Diffusion large language models instead generate a distribution over all positions at every denoising step from a single generation. We ask whether this denoising trajectory reveals the source of uncertainty, and make three contributions. First, we construct source-of-uncertainty-labels (SOUL), a benchmark of 16,224 prompts from seven corpora and an authored set, labeled according to established definitions of four sources of uncertainty. Second, we show that the denoising trajectory contains source-specific information across four diffusion language models. Statistical signals summarizing the trajectory identify the source of a prompt well above chance, and outperform the same signals from tokenizer-matched autoregressive models by 0.08-0.22 F1 on task underspecification. This information persists when corpus and answer length are controlled, and it transfers to corpora held out from training. Third, we show that a convolutional probe on the full position-by-denoising-time trajectory performs within 0.03 F1 of statistical signals, indicating that the information relevant to the source is largely captured by simple, interpretable properties of the denoising process. Because these distinctions are available from the generation a model already produces, they offer a first signal for deciding when a system should ask, abstain, or answer. 

---
# KVSteer: Configuration-Aware Mixed-Precision KV Cache Allocation for Sparse MoE Models 

**Authors**: An He, Yao Wang, Haibin Zhang, Yufei Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.40477)  

**Abstract**: Cross-layer mixed-precision quantization redistributes a fixed key-value (KV) cache budget across layers to mitigate performance losses from low-bit compression. Most existing methods prioritize layers by local reconstruction error or static estimates of layer sensitivity. In sparse mixture-of-experts (MoE) models, we find that layer groups with larger reductions in local KV error do not always yield larger end-to-end functional gains. Precision changes can also alter downstream expert selection, amplifying or eroding these gains. More importantly, even when the cache budget is fixed, raising the precision of the same layer group can reduce functional loss in one configuration and increase it in another. These findings shift our focus from estimating the sensitivity of individual layer groups to optimizing functional performance over complete configurations. We propose KVSteer, a certified adaptive functional search method. KVSteer uses functional feedback from natural execution to guide precision swaps between layer groups and reduces search costs through shared-prefix reuse and certified candidate elimination. On each of the six sparse MoE models we evaluate, KVSteer yields lower average KL divergence than precision allocation based on local sensitivity. In our main experiments, KVSteer achieves the highest average downstream task score at all three budgets and reduces average KL divergence by 7.2% relative to the strongest baseline at 5 bits. KVSteer also achieves a $3.31\times$ forward-pass speedup while preserving the search results. 

---
# InstructCD: A Unified Instruction-Following Frameworkfor Remote Sensing Change Detection 

**Authors**: Haoran Wang, Xu Yang, Jing Yao, Yang Zhang, Zhengchao Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.40454)  

**Abstract**: Remote-sensing change detection has diverged into four paradigms: binary, semantic, referring, and reasoning, each addressed by specialized models and increasingly driven by natural-language instructions. Existing unified models cover only part of this spectrum, merging binary and semantic detection or coupling detection with question answering, yet none handles all four paradigms in one model. We present InstructCD, an instruction-following framework that recasts every paradigm as one interface and extends referring change detection to simultaneous multi-category queries. A language query produces a set of <change> tokens, and each token decodes to a mask, so the number and meaning of the outputs follow the instruction. A multimodal large language model generates the queries, a Temporal Scale Adapter encodes pre-change, post-change, and difference evidence, and a Flexible Mask Decoder outputs a variable number of masks. To evaluate these tasks, we build directional semantic queries, the multi-category referring set SECOND-Ref, and InstructCD-29K, a four-level reasoning benchmark whose supervision is recomputed deterministically from ground truth. Under a protocol where every baseline uses the same or a larger image encoder, InstructCD achieves the best primary metric on all four paradigms, and one jointly trained model rivals per-task specialists. Per-target evaluation and shuffled queries confirm each mask matches its category. 

---
# Titrate: Evaluating LLM agents with fewer executions 

**Authors**: Junda He, Zhensu Sun, Yuling Shi, Zhou Yang, David Lo  

**Link**: [PDF](https://arxiv.org/pdf/2612.40453)  

**Abstract**: How many more tasks we ought to run in evaluating a large language model agent depends, among other things, on what we mean by an accurate score. On SWE-bench Verified one can be off by twenty successes and still be within four percentage points of the full score. On CORE-bench Hard an error of two successes is already too large. We give the evaluator a choice of tolerance, in points, and let the number of tasks vary. Our procedure, \method, selects tasks successively. To decide when to stop we replay the procedure on earlier agents for which we know the answers to all the tasks, and use the errors we made on these agents to calibrate our predictions. There are relatively few such agents. We regularize the task parameters and give an alternative, randomized procedure which can dispense with the historical records altogether. A separate conformal version gives a formal risk bound. In comparisons with six baselines on six benchmarks, the largest reduction in mean absolute error over an adaptive baseline at equal budget was 30\%. At a tolerance of four points we aimed for 95\% coverage and obtained 91--97\% across benchmarks on random splits, compared with as little as 73\% for the strongest adaptive baseline. Where the benchmark calls for several attempts per task, we make one complete pass and decide which tasks warrant another attempt. This took about 20\% fewer runs than repeating the tasks uniformly for much the same error. 

---
# Robust LLM Unlearning against Multi-Turn Attacks via Test-Time Adaptation 

**Authors**: Jingwen Pu, Wentao Tang, Fei Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.40435)  

**Abstract**: Knowledge suppressed by LLM unlearning can resurface under adaptive multi-turn attacks. We introduce TWICE, a deployment-time framework that maintains unlearning robustness through continual test-time adaptation. A fact-aware detector identifies leakage in model drafts, triggering selective LoRA updates guided by a history-isolated Reference Twin or localized leakage suppression. The Adaptive Twin generates responses with full dialogue history, while accepted updates persist across interactions to accumulate protection. Utility-preservation constraints and rollback limit undesirable changes. Experiments on TOFU and MUSE across multiple unlearning backbones show reduced multi-turn leakage while largely preserving retained utility. Frozen-adapter evaluations and matched-history replay demonstrate persistent protection beyond output interception, with transfer to facts and authors excluded from online adaptation. 

---
# DECANT What You Distill: Trait-Agnostic Removal of Subliminal Traits via Drift-Guided Adapter Pruning 

**Authors**: Kingshuk Gupta, Varun Gumma, Navonil Majumder, Soujanya Poria  

**Link**: [PDF](https://arxiv.org/pdf/2612.40394)  

**Abstract**: Subliminal learning allows language models to inherit unwanted traits through semantically unrelated training data, rendering data-level defenses ineffective. However, suppressing these traits in a student's outputs need not remove the learning associated with their transfer. To address this, we propose DECANT, a training-time, trait-agnostic defense that periodically prunes low-rank adapter entries, driving activation drift from the base model on neutral inputs. Across three model families, DECANT reduces the average animal trait rate from $78.9\%$ to $3.9\%$ (base: $3.3\%$), removing nearly five times as much teacher-specific learning as liminal training, with comparable results on political traits. This mitigation extends to mathematical reasoning distillation, where DECANT suppresses inherited traits without compromising skill acquisition. Tracing subliminal transfer throughout training, we find that earlier layers drive the drift through which the trait manifests in later layers, and that DECANT eliminates the detectable trait-aligned shift in the setting studied. 

---
# From Model Performance to Clinical Value in Medical Artificial Intelligence 

**Authors**: Yaowei Guo, Wen Jun Lee, Ziyang Zhang, Raye Chen-Hua Yeow  

**Link**: [PDF](https://arxiv.org/pdf/2612.40391)  

**Abstract**: Medical artificial intelligence encompasses predictive, generative, agentic, embodied, and drug-discovery systems with distinct outputs and clinical implications. We propose a claim-matched evaluation framework linking AI outputs and intended uses to five evidence dimensions: technical validity, external validity, workflow validity, clinical or experimental utility, and lifecycle validity. By distinguishing benchmark performance from real-world value, this framework provides a unified approach to evaluating clinical translation across diverse medical AI systems. 

---
# Do What You Say: Towards Verifiable Reasoning for Scientific Editing 

**Authors**: Tianle Zhang, Wanlong Fang, Jiaqi Zhu, Wen Tao, Ying-Peng Tang, Alvin Chan  

**Link**: [PDF](https://arxiv.org/pdf/2612.40379)  

**Abstract**: Language models increasingly produce plans or rationales before their final outputs to guide generation and support supervision. When these traces are used for auditing or process supervision, a mismatch between their stated actions and the final output creates a say-do gap. Scientific editing provides a concrete testbed for this problem because domain tools can check both the requested outcome and the realized input-output transformation. Yet free-form traces make such comparison difficult because the claimed edit must first be interpreted from prose. We introduce TRACE, a structured reasoning-supervision framework that makes the declared edit explicit and directly checkable. TRACE represents each edit as a typed, replayable Goal-Local Edit-Safeguard contract constructed from task-computable facts. Through supervised fine-tuning, models learn to generate this contract before answering, while outcome-based reinforcement learning further improves task performance. Across three molecular editing benchmarks, TRACE consistently outperforms matched answer-only and free-form reasoning baselines, with gains that persist across model scales, backbones, and RL optimizers. On TOMG with Qwen3-1.7B, TRACE improves the average success-similarity score by 11.6% over matched answer-only training. TRACE also makes agreement between stated and realized edits directly auditable. Controlled interventions provide evidence that the input-specific Local Edit carries most of the action-relevant signal, while the full contract performs best. The resulting verifier further improves say-do consistency through process supervision and enables reference-answer-free Best-of-N selection that improves both editing performance and trace-answer consistency. Beyond molecular editing, TRACE extends to RNA codon optimization and reaction repair, demonstrating broader applicability to scientific editing. 

---
# Deriving Actionable Insights from Hybrid Enterprise Data: An LLM-Augmented Analytics Framework at Production Scale 

**Authors**: Anantharaman Janakiraman  

**Link**: [PDF](https://arxiv.org/pdf/2612.40372)  

**Abstract**: Enterprise conversational data is hybrid: unstructured transcripts arrive attached to structured business metadata, and analysts ask questions that need both. We present a framework that answers such questions by extracting structure offline instead of retrieving text at query time. A batch pipeline applies schema constrained large language model (LLM) analyses to every conversation and stores the outputs as typed columns in a versioned, contract governed dataset. At query time an LLM classifier maps a free-form question to analyses and filters, a data engine computes every statistic exactly, and the LLM narrates the numbers it is given. The framework also routes questions to constrained SQL generation over an enterprise warehouse and to hierarchical email analysis, and includes an adaptive semantic retrieval layer. In a production deployment over 1.59 million business conversations, the classifier selected the correct analysis for 93.9% of 99 real user questions, and 99.2% of 3,595 numeric claims in generated answers were traceable to engine-computed statistics, against 40.7% when the same claims were checked against the prompts of other queries. Median server response time was 56 seconds. The accuracy of the offline extractions and the end-to-end usefulness of answers are not evaluated here; we state what those evaluations require. 

---
# Deterministic by Design: Building and Evaluating a Production Conversational Travel Agent 

**Authors**: Anantharaman Janakiraman  

**Link**: [PDF](https://arxiv.org/pdf/2612.40356)  

**Abstract**: We report on a conversational travel agent that runs in production, as an internal pilot, inside a large online travel platform, and on the rule it was rebuilt around. The language model works out what the traveler means and writes the reply. Code decides everything that must be right (currency, totals, which filters applied, map positions, what is saved), from typed data and never by matching the traveler's words. We give the mechanisms and the production incident behind each. The repository bears the rule out: of 308 merged fixes to the agent's behaviour, 80% changed only code and 2% only instruction text, and the code-only share was 91% in the latest month. The agent is evaluated in four layers: 6,123 offline tests, 136 gated golden cases, simulated travelers with personas played against the deployed system, and scoring of real conversations. In eight days the simulated travelers held 696 conversations and a judge model raised 223 findings, of which review confirmed 121 as real defects and 65 are fixed. We also report where our own measurements were wrong: a judge that saw less than the agent did, scores collapsed by stale dates, a new tool that changed turns it had nothing to do with. 

---
# Risk Bounds for Physical AI: Decision Ambiguity and Model Incompleteness 

**Authors**: Edward Y. Chang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40347)  

**Abstract**: Physical AI safety depends not only on perception, but on what an action will do and whether a response can take effect in time. From classical decision, identification, and testing results, we compose a unified risk bound for an irreversible decision that separately budgets: (i) continuing while the consequence model is valid, (ii) continuing after it has silently failed, and (iii) executing a response, including responses that fail or arrive too late. A finite analytical example computes every term, and a synthetic model instantiates its monitoring term. A closed-loop MetaDrive study evaluates whether detect-and-brake monitors pass a preset intervention screen in intact driving and how response selection balances repaired versus newly induced failures. An actuator fault scaling braking commands to 70% induces 21 failures across 120 drives selected for nominal success. None of twelve frozen detect-and-brake candidates passes the screen: the least-triggering candidates intervene in 3 of 24 intact scenes where at most 2 were permitted. Offline re-scoring with a post-hoc predictor yielding 37.7% lower one-step error detects more faults, but its best variants still trigger in 3 of 24 intact scenes. In post-hoc same-scene comparisons, oracle compensation using true fault gain from known onset repairs 15 of 21 baseline failures while introducing two. However, when activated by an onset-aligned trigger in every drive, it leaves 16 fault failures and causes 14 intact-drive failures. Across that same trigger, three braking responses each introduce more failures than they repair in point estimates. Together, our theoretical bounds and empirical findings demonstrate that information sufficiency, consequence validity, and response execution must be treated as distinct assurance obligations. 

---
# Fast Touch Processing via Tactile Token Pruning 

**Authors**: Max Haufe, Christian Mayr, Roberto Calandra  

**Link**: [PDF](https://arxiv.org/pdf/2612.40345)  

**Abstract**: Vision Transformers (ViTs) are increasingly used for processing touch. A standard ViT processes an image as a sequence of patch tokens; however, not every patch contains useful tactile information. This motivates our work: can we accelerate ViTs by pruning uninformative tokens? To this end, we propose Tactile Token Pruning (TTP) for tactile ViTs. By subtracting the no-contact reference from the current image and applying Otsu's method, TTP automatically determines which tokens to prune or retain before the first transformer block. This avoids manually chosen thresholds or retention rates. We evaluate our approach on four tactile downstream tasks and across multiple ViT model sizes. Experimental results show that up to 88% of the input tokens can be pruned while largely retaining task performance, substantially reducing computation and end-to-end inference latency. On an NVIDIA Jetson AGX Xavier, TTP achieves an inference speedup of $3.5\times$ on the largest evaluated ViT backbone compared with a standard, unpruned ViT. We envision touch processing in future robotic systems becoming increasingly local and decentralized, with TTP providing a step toward more efficient on-device tactile computation. Code is available at: this https URL 

---
# MOSAIC: Multi-task Orchestration via Sparse Atomic Interpolated Control 

**Authors**: Ziyi Li, Pengzhan Zhou, Songtao Guo, Xin Zhao, Qi Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.40343)  

**Abstract**: Multi-task robot learning is not limited only by policy capacity, but also by the structure through which tasks share control. Dense sharing couples incompatible task dynamics in a common pathway, while expert isolation reduces transfer and scales poorly. We introduce MOSAIC, a sparse basis-sharing framework for scalable multi-task manipulation. MOSAIC learns a shared low-coherence dictionary of atomic control bases and infers, for each context, a sparse set of active bases with continuous coefficients through a deterministic expected spike-and-slab bottleneck. The resulting active basis span allows related task phases to reuse control factors while reducing update coupling among incompatible dynamics. To avoid mode averaging in continuous mixtures, MOSAIC aligns dictionary bases with temporal options and uses continuous skill coordinates to modulate low-level control. Across Meta-World MT-10 and MT-50, MOSAIC achieves strong multi-task performance, improves hard contact-rich tasks, and preserves single-pass closed-loop execution efficiency. Mechanism-level analyses, including ablations, sparse-routing diagnostics, update-coupling measurements, and basis interventions, support that the gains arise from structured selective sharing rather than increased capacity or task-specific parameter isolation. 

---
# Semantically aligned fault diagnosis from PFMEA to sensor observations 

**Authors**: Lukas Bahr, Jakob Wagner, Rüdiger Daub  

**Link**: [PDF](https://arxiv.org/pdf/2612.40341)  

**Abstract**: Process failure mode and effects analysis (PFMEA) is a central quality management artifact in manufacturing, yet its failure descriptions are typically decoupled from sensor observations. We address this gap by proposing SAFD, a semantically aligned fault-diagnosis method that maps PFMEA failure records to sensor data clusters using a large language model-based agent. SAFD has four steps: (1) hypothesis generation from PFMEA, (2) feature extraction, (3) unsupervised clustering, and (4) hypothesis-cluster matching. The resulting alignment yields three diagnostic states: matched, ghost, and silent. We validate SAFD on a public bearing-fault benchmark and a live industrial laser-welding process. 

---
# Recursive Self-Improvement of Agentic Systems for Spacecraft Rendezvous Trajectory Design 

**Authors**: Eleanor Brosius, Leonardo Liparulo, Daniele Gammelli, Marco Pavone  

**Link**: [PDF](https://arxiv.org/pdf/2612.40340)  

**Abstract**: Agentic artificial intelligence (AI) offers a promising pathway to automating complex engineering workflows by translating high-level requirements into executable computational models. Its effectiveness, however, often depends on human-curated workflows and rules that encode substantial domain expertise. This paper casts the automated acquisition of such expertise for spacecraft mission design as recursive self-improvement (RSI) of agentic AI systems. We introduce a framework that converts evaluated design experience into reusable formulation knowledge by checking generated trajectories against mission requirements and distilling failures into concise rules that guide subsequent designs. Evaluation on rendezvous requests spanning geometric, operational, and maneuver constraints shows an increase of up to 87.5% in the number of held-out requests with more elaborate requirements solved, while largely preserving performance on requests with standard requirements. Ablation studies examine the effects of model capability, rule acceptance and memory mechanisms, and training-request variation, alongside the computational cost of improvement. These results highlight the potential of RSI to automate the refinement of domain knowledge within agentic AI systems, advancing spacecraft trajectory design tools that improve through accumulated mission-design experience. 

---
# A Multi-Agent Method for Detecting and Verifying Technical Flaws and Departures from Codal Intent in Building Codes 

**Authors**: M.Z. Naser  

**Link**: [PDF](https://arxiv.org/pdf/2612.40338)  

**Abstract**: Building codes and standards express design requirements through clauses, tables, figures and equations that engineers are expected to apply as written. This expectation rests on each provision agreeing with the rest of the document, whereas in practice, conflicts between provisions range from typographical errors to technically wrong requirements that lead to unconservative designs. Although errata correct the conflicts users report, the actual share of conflicts that remain unreported has not been examined, leaving the number and severity of such conflicts in current standards unknown. To bridge this gap, we develop a multi-agent procedure in which artificial intelligence (AI) agents audit a building code for conflicts between its provisions. The conflicts reported by these agents are then examined by a separate set of adversarial agents that seek to refute each one, with planted false claims serving as controls. The conflicts that survive this step can then be judged by practicing engineers who are blind to the agents' verdicts. We apply the procedure to seven building codes and standards from five publishers in three jurisdictions. Our findings indicate that all seven documents contain some flaws, and that five practicing engineers judged 82% of the 292 items reported by the agents as real (by majority vote). We also note that 112 of these items passed blind verification, of which 39 are critical (24 lead to unconservative designs), and 73 are of high consequence. These results indicate that conflicts capable of altering a design persist in current standards across jurisdictions, and that a systematic audit by AI agents can complement the committee and public review that precedes each edition. 

---
# Feedback in International AI Research: Blow-up, Coexistence and Exclusion in Two Models of AI Capacity 

**Authors**: Xing Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40335)  

**Abstract**: Validated output expands AI research capacity, which in turn raises output. When computing resources are reallocated across countries, does existing AI capacity move with them? We compare two models with the same aggregate accumulation law. One assigns unshared capacity in proportion to current compute. In the other, each country accumulates capacity from its own output. With matched initial conditions and parameters, the first model can approach equality and have infinite calendar lifetime while the second preserves all compute shares, excludes followers from the limiting output distribution and blows up in finite calendar time. Both are global in research rounds. For national accumulation we construct a weighted energy proving convergence under finite cumulative diffusion, derive tests for equality and exclusion on the uniform network, and characterize absolute loss of computing capacity through the distribution of absorption times. 

---
# The additive illusion of artificial intelligence in scientific discovery 

**Authors**: Chuling Wen, Weijie Liang, Annan Xiong, Jian Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40334)  

**Abstract**: Artificial intelligence now predicts experimental outcomes with high overall accuracy across many fields. However, high overall scores do not mean a model understands how factors interact; they can arise from predicting each factor alone. Here we audit five experimental domains spanning behavioural, catalytic, oncology, protein and single-cell benchmarks. We find an additive illusion: models predict single-factor effects accurately, yet setting their predicted interactions to zero lowers overall error beyond local training neighbourhoods or canonical priors. Neither scaling nor test-time reasoning closes this gap. Two factors obscure this limit: bounded scales such as 0-100% yields, and rival models sharing correlated errors where independent humans do not. In closed-loop experiments, selecting high-scoring combinations raises short-term output but focuses tests on strong single factors and misses top synergies. Effective discovery therefore requires separating single-factor optimisation from combinatorial exploration by retaining independent human judgment, complete controls and cross-model disagreement. 

---
# Continuous Compliance and Automated Assurance for Agentic AI Systems 

**Authors**: Abdeljalil Beniiche  

**Link**: [PDF](https://arxiv.org/pdf/2612.40308)  

**Abstract**: Agentic AI systems, which use language models to plan, invoke tools, and perform actions with delegated authority, evolve faster than conventional audit and certification cycles. Changes to models, prompts, tools, and retrieval corpora can invalidate previous compliance evidence, leaving periods in which compliance is asserted without adequate support. This paper examines the limitations of point-in-time assurance for agentic systems and proposes Continuous Compliance and Automated Assurance (CCA), a reference architecture for maintaining evidence-backed compliance throughout the system lifecycle. Drawing on regulatory frameworks and prior work in AI auditing, compliance-as-code, runtime verification, dynamic assurance cases, and tamper-evident logging, we identify three sources of compliance loss: change-induced regressions, spontaneous behavioral drift, and unobservable controls. We introduce false assurance, defined as the period during which a compliance claim remains asserted despite being invalid, as a key quantity to minimize. CCA comprises five planes: machine-checkable control objectives, runtime monitoring of agent traces, change-triggered statistical evaluation, a tamper-evident evidence ledger, and dynamic assurance cases that invalidate claims when supporting evidence becomes stale, inconsistent, or disconnected from the current system configuration. We further present an obligation-to-control mapping, a maturity model, an adoption roadmap, evaluation criteria, and open research directions. CCA provides an architectural foundation for continuous AI assurance while recognizing that control coverage, evaluation validity, and the legal sufficiency of evidence require explicit human oversight. 

---
# SQCAD: Lifecycle-Aware Authorization for Scope-Qualified Persistent Memory in Long-Term Agents 

**Authors**: Shenshen Gao, Junrui Wei, Zhao Zhang, Ju Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40302)  

**Abstract**: Agent-memory systems typically rank records by their usefulness to the current query, but persistent authorization asks whether a record may continue influencing future decisions. We formalize persistent authorization as a sequential decision problem and prove that any binary rule reading a scalar score incurs unavoidable worst-case regret when it conflates states whose optimal keep/archive decisions differ. We derive an exact fixed-continuation decomposition separating representation loss from execution error. Guided by these results, we propose SQCAD (Scope-Qualified Competitive Access Decay), a lifecycle controller whose qualification, authorization, competitive access, and bounded recovery share a scope- and lineage-qualified evidence state. Separating persistent permission from temporary access allows archived records to answer queries without reauthorization. We introduce LifecycleBench to evaluate both branches of each keep/archive action under a common continuation. On LifecycleBench, scope and correction reduce execution error from 8.05 to 7.50 without changing the information floor, while lineage reduces that floor from 1.72 to 0.063 where applicable. On LoCoMo, the structured-prior guard achieves the highest frozen F1 among the evaluated methods under a common contract while authorizing 97.6% fewer decision-memory tokens than the ActMem adapter's full-store authorization. LongMemEval-S comparisons are descriptive and primarily involve matched-contract adapters. Fixed-view authorization-removal ablations change full-run F1 by at most 0.039 in point estimate. At a matched item budget, full-data controls differ by approximately 0.019 F1 and do not consistently favor either arm. These results distinguish the effects of qualification and lineage on long-horizon memory decisions. 

---
# Improving Attacks on Agents with Adversarial Decision Support 

**Authors**: Roman Belaire, Ramayya Krishnan  

**Link**: [PDF](https://arxiv.org/pdf/2612.40277)  

**Abstract**: LLM-powered agents interact autonomously with the world by using software tools to understand and complete long-running tasks. To evaluate such agents and understand how they can be led to fail (for example, execute unsafe code or leak private information), a red team attacker must coordinate adversarial prompts with environment information to create prompt injections; for example, a target agent may be vulnerable to manipulation via an email inbox. Contemporary approaches to this problem, including open-ended generation and heuristic search, rely on well-defined heuristics or tuned agent priors. The proposed Adversarial Decision Support Harness (ADSH) provides a reusable, learnable abstraction for LLM agents to construct prompt injections using sets of adversarial tools. By constraining each attack to a series of decisions with fixed sets of tools, ADSH-supported agents demonstrate state-of-the-art adversarial performance against frontier reasoning models on popular prompt injection benchmarks, increasing the attack success rate of GPT-4o against large models (e.g. GPT-6-Luna, Gemini-2.5-Pro) from under 30\% to over 95\% with the harness in AgentDojo and MCPTox environments. Further, we demonstrate that after ADSH critics are trained, the harness can be applied to other attacker LLMs and against new target agents with similar success. 

---
# TraceCraft: Synthesizing and Verifying Agent Trajectories in Executable Environments 

**Authors**: Xingshan Zeng, Haiwei Xue, Jinbin Fu, Dingsheng Li, Lideng Feng, Peng Xiao, Zisen Lin, Yanjie Duan, Xin Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40269)  

**Abstract**: Training reliable tool-using agents requires interaction data that reflects realistic user behavior, executable actions, and verifiable outcomes. Synthesizing such data is challenging because task feasibility depends on environment state and domain policies, while successful completion alone does not establish the correctness of intermediate actions. We introduce TraceCraft, a modular framework for synthesizing and verifying multi-turn agent trajectories in executable this http URL framework composes scenarios from available capabilities, user profiles, and environment profiles, and jointly generates tasks and success specifications grounded in the initial state. An adaptive user simulator interacts with an assistant that uses an interchangeable agent backbone to act in the executable environment. Quality control combines general rule-based checks, model-based assessment, and policy- and observation-derived invariants. Across four environment sources, the pipeline retains over 8k trajectories containing over 90k trainable assistant turns after quality control. Supervised fine-tuning improves the average score across four representative benchmarks for both Qwen3-4B and Qwen3-8B, achieving competitive results compared to existing datasets. These results support combining executable interaction, adaptive user simulation, and fine-grained verification to produce useful supervision for agent post-training. The code is publicly available. 

---
# From Netlist to Schematic: A CDK with AI Reasoning and AI-Native Tools 

**Authors**: Nova-Silicon Team  

**Link**: [PDF](https://arxiv.org/pdf/2612.40264)  

**Abstract**: A netlist specifies which terminals connect, but leaves the drawing to the engineer. GUARD is a circuit design kit (CDK) [1] that turns analog netlists into verified schematics. A deterministic engine places devices, routes wires, and reconstructs connectivity from the drawing. When several layouts are plausible, a foundation model acts as a policy over a constrained set of structural choices. The engine redraws the circuit and checks the result against the input netlist and the verified draft. GUARD passed connectivity and geometry checks on all 152 circuits. On the 85 circuits where both GUARD and Weave passed and drew all eligible connections explicitly, GUARD produced 80.7% fewer crossings and 77.8% fewer bends in total. GPT-6.2-Sol passed on 89.5% of circuits when drawing directly. With deterministic routing, all three models tested in both modes exceeded 91%. On 113 circuits with unresolved choices, the gate prevented 26 regressions and yielded improvements on 23 circuits with GPT-6.3-Astra. GUARD exports interactive SVG and generates editable OpenAccess schematics in Cadence Virtuoso via SKILL given the target PDK symbols. 

---
# Closing the Quantization Gap at Runtime: Online Error Compensation and Dynamic Precision for MoE Speculative Decoding 

**Authors**: Youhuizi Li, Jiapeng Zhou, Yuyu Yin, Yichen Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.40254)  

**Abstract**: Quantized self-speculative decoding accelerates Mixture-of-Experts (MoE) language models by drafting with low-bit routed experts and verifying in parallel with full-precision weights, yet low-bit quantization sharply degrades mean accepted length $E[\tau]$. Through a layer- and component-level diagnostic study on Granite-3.1-3B-A800M-Instruct, we show that after sharing target KV caches, roughly 90% of the remaining acceptance gap comes from numerical expert output error rather than routing mismatch, while severe cross-prompt expert shift (Top-12 Jaccard 0.46) limits static offline mixed-precision allocation. We introduce two calibration-free runtime mechanisms exploiting structure native to MoE self-speculative decoding: (i) VECD-MoE (and its inversion-free orthogonal variant VECD-GS), which uses verified target observations inside each expert's routing cone to maintain an ephemeral dual-linear low-rank compensator over SwiGLU gate_up and down projections with zero permanent extra bits; and (ii) Dynamic Tiered Precision, reallocating equal 4.0-bit budgets across routing ranks or draft steps without calibration. Under lossless verification ($\gamma=6$), VECD-MoE cuts draft-target KL divergence by 48%-50%, beats out-of-sample static mixed-precision baselines across greedy ($T=0.0$) and stochastic ($T=0.6$) decoding, stacks orthogonally onto ProQuant and Hadamard-Clip (4-bit exceeding uniform 5-bit; 3-bit exceeding uniform 4-bit), and passes held-out blind evaluation (+0.51 to +0.53 $E[\tau]$ at $T=0.6$, 13/16 wins). A fused dual-output Triton verify kernel emits BF16 outputs and exact quantization residuals from one weight load at $0.987\times$ standard BF16 latency ($1.84\times$ faster than two-pass). 

---
# InteractionGym: Closed-Loop Simulation for Real-Time Omni Agents 

**Authors**: Yinhong Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40251)  

**Abstract**: A real-time omni agent can listen, speak, watch a changing scene and act on it while a user is still talking. Its actions change what the user sees and what the user says next. We present IG, a closed-loop simulator that puts these events on a shared virtual clock. A small kernel delivers timestamped observations to each participant. Plugins define the participants, their behaviour and the world they share, from a service accessed through tools to a desktop, a phone, a simulated robot or a game. The clock separates the time a model takes to compute an action from the time that action takes in the interaction. This lets offline models generate full-duplex demonstrations in which a caller can interrupt speech or revise a request while an operation is pending. We describe the implementation and trace an OSWorld episode from a partial spoken request to a keyboard action, an interruption and a final state check. The resulting trajectory preserves the timing needed to construct training examples from what the agent could observe at each decision. 

---
# AAC-BENCH: Benchmarking Audio as Context for Proactive Voice Agents 

**Authors**: Hieu Pham, Phuc Huynh, Long Quan Ton, Duc Dung Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.40235)  

**Abstract**: Voice agents powered by Large Audio Language Models (LALMs) have shown strong capabilities in spoken interaction. However, existing benchmarks mainly treat audio as content to recognize, transcribe, or query, leaving underexplored whether agents can use the surrounding acoustic environment as context to adapt their behavior. We introduce AAC-Bench, a benchmark for evaluating Audio as Context: whether environmental audio appropriately shapes an agent's behavior, rather than serving as the prediction target itself. Even frontier models struggle: when context must be heard rather than read, AAC-F1 drops by 30% for MiMo-V2.6-Flash (from 79.7 to 55.6) and 45% for Gemini 3.8 Live (from 82.9 to 45.8). We identify two failure patterns. First, most models recognize key acoustic events less reliably when the user is speaking than when the sound occurs alone. Second, even when the event is recognized, models often fail to act on it, despite choosing correctly when the same scene is given as text. These results suggest that, for the strongest models, failures stem less from policy understanding than from how audio context is perceived and used, motivating more context-aware, proactive voice agents. 

---
# Exact Information States for Bounded-Budget Multi-Agent Recovery and Fault-Support Attribution 

**Authors**: Wenyan Peng  

**Link**: [PDF](https://arxiv.org/pdf/2612.40230)  

**Abstract**: A coordinator delegates an exclusive resource to $m$ agents; after asynchronous revocation, agent $i$ may execute up to $K_i \in \mathbb{N}_0$ stale operations. We study worst-case recovery and post-hoc fault-support attribution under budgets $K \in \mathbb{N}_0^m$, attribution meaning fault-count support compatibility or unanimity, not causality. Separated logs yield a rectangular envelope (Theorem 1), Level-0 Pareto antichains are exact for recovery (Theorem 2), and projected antichains $Quot_F$ form a strict $(r+1)$-level hierarchy (nonempty state domains) with one-step universal minimality on nonterminal beliefs ($r = |\{i : K_i \ge 1\}|$; Theorem 3). For recovery plus singleton exact support $\{E_{\{i\}}\}$ or unique attribution $\{Uniq_i\}$, the exact quotients $Quot^{ex1}$ and $Quot^{uniq}$ (minimal on nonterminal beliefs; $G \neq \emptyset$) add $m$ bits or $m$ capped integers per state to Level 0 and are classified by $r$ (Theorem 4). A single fixed contract with $\leq m+|S|$ actions, two observations, $\{0,1\}^m$-valued costs, and $O(|S|(|S|+m))$ transitions (exact $|S|(m+d)+d(r+1)$, $d = |S \setminus (G \cup F)|$) forces these quotients on nonterminal beliefs ($G \neq \emptyset$; Proposition 1). For unbounded-horizon strategy existence, $Rec_\infty$ and $RecEx1_\infty$ (progress) and $RecUniq_\infty$ (aggregate enabling) are EXPTIME-complete for $m=1$ (binary $K_1$) and fixed $m$ (unary $K$), and 2EXPTIME-complete for $m=2$ (binary $K$, even with $\{0,1\}^2$-valued costs) and variable $m$ with $K = 1^m$ (Theorem 5, Corollary 1); under progress, $RecUniq_\infty$ collapses to EXPTIME-complete even for variable $m$ and binary $K$ (Theorem 6). In synthetic benchmarks, $Quot^{uniq}$ and $Quot^{ex1}$ store fewer vector-equivalent entries than Level 1 and Full; uniform Level-0 recall gaps on $E_{\{i\}}$ are 5.2%--6.9% (below our 10% mark) and $Uniq_i$ episodes are rare (1.3%--1.7%). 

---
# Recorded scores allow activation-based safety monitors to be maintained across language model updates 

**Authors**: Woo Seob Sim, Yu Rang Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.40172)  

**Abstract**: Activation-based safety monitors use a language model's hidden states to assign each prompt a harmfulness score. Because fine-tuning and editing can alter these representations, deployed monitors may require adaptation. Prior studies explored retraining with labeled prompts and activation realignment using the original model or its stored activations. We introduce Archive Porting (ArcPort), which uses logged prompts and their scores, without the original model or its activations, to select a layer and train a monitor. We evaluated ArcPort on six benchmarks across 39 updates of eight models. After fine-tuning, mean AUROC was similar for ArcPort (0.870), final-layer activation realignment (0.871) and label retraining (0.868). After refusal-direction editing, ArcPort achieved a mean AUROC of 0.858, compared with 0.809 for each comparator, because archived scores identified a better readout layer. Retaining scores generated during routine monitoring can thus remove the need to keep the original model, its activations or labels for transfer. 

---
# Chain-of-Thought Helps Multimodal LLMs See Through Degraded Images 

**Authors**: Chaerin Kong, Nojun Kwak  

**Link**: [PDF](https://arxiv.org/pdf/2612.40152)  

**Abstract**: Chain-of-thought (CoT) reasoning has advanced the problem-solving capabilities of large language models, yet its benefits for multimodal models remain mixed, particularly in visual spatial reasoning. In this work, we show that image quality is a key factor in understanding this discrepancy. Across five benchmarks, nine image degradation types, three severity levels and seven multimodal large language models, CoT better preserves accuracy than direct responses under image degradation, with gains that grow with severity. A paired-image analysis further shows that CoT increasingly preserves sensitivity to answer-changing visual differences under stronger degradation, supporting improved utilization of visual evidence. Further analysis of Gemma 3, Llama 3.2 and InternVL3 reveals differences in their reliance on reasoning traces and in the relationship between visual observation support and final answer correctness. We test this behavioral diagnosis through Observe-Align, a minimal intervention targeting unsupported observations and reasoning-answer inconsistencies. Our analysis shows that the intervention increases supported observations and reduces misalignment between reasoning and the final answer. Our findings clarify when explicit reasoning helps with imperfect visual evidence and how its behavioral bottlenecks can be addressed. 

---
# Agentic AI in Project Management 

**Authors**: Carlos J. Costa  

**Link**: [PDF](https://arxiv.org/pdf/2612.40131)  

**Abstract**: The rapid integration of Artificial Intelligence (AI) into organizational workflows is inducing a structural transformation in Project Management (PM), shifting operational paradigms from statistical forecasting and prompt-driven content synthesis toward bounded autonomous execution. However, the extant literature frequently mixes commercial product nomenclature with underlying computational architectures, obscuring critical distinctions in autonomy, system design, and governance risk. This study establishes a vendor-neutral conceptual taxonomy, formulates a reference architecture with four layers for multi-agent PM orchestration, and develops a risk-stratified governance framework grounded in Sociotechnical Systems (STS) theory. The study uses a hybrid methodology that combines conceptual theory-building with design science, in three phases: a literature synthesis, a typology based on cognitive and operational dimensions, and the construction of design artifacts. The resulting framework delineates discriminative, reactive generative, and stateful agentic AI paradigms, specifies the technical layers required for multi-agent coordination, and calibrates human oversight across three risk-stratified regimes to preserve human justificatory authorship. By bridging technical multi-agent engineering with organizational governance theory, this research provides a foundational theoretical apparatus, an architectural blueprint for Project Management Offices (PMOs), and three testable propositions to guide empirical inquiry. 

---
# Guiding the Blind: Planning with Non-deterministic Actions without State Observability 

**Authors**: Erika Ábrahám, Pedro R. D'Argenio, Raúl Fervari, Agustín Viglianco, Eshita Zaman  

**Link**: [PDF](https://arxiv.org/pdf/2612.40123)  

**Abstract**: We consider an agent who acts autonomously in a finite-state system, executing actions to change the system's state. Starting in a unique initial state, the task of the agent is to execute a sequence of actions, such that the system reaches some goal state. We assume that (i) the agent knows a truthful model of the system, but (ii) actions might have non-deterministic effects, and (iii) the agent does not have the possibility to observe the successor states of executed actions. We seek for a prescription for the agent that, under all circumstances, assures termination in a goal state.
Traditional plans offering a single action sequence or state-dependent decisions are of limited applicability in this context. In this paper, we propose a generalized notion of plans, provide a method for their construction, and evaluate it experimentally. 

---
# QuickGameBench: Benchmarking AI Systems That See, Think, and Act in Realtime 

**Authors**: Hui Kang Tong, Thinh Nguyen, Nguyen Anh Nhat, Vincent, Nguyen, Sahil Dua  

**Link**: [PDF](https://arxiv.org/pdf/2612.40075)  

**Abstract**: Most AI benchmarks pause the environment while a model thinks, but real-world tasks such as robotics and live software run on a clock. We introduce QuickGameBench, a benchmark of 20 short browser games (at most one minute each) where humans and AI play through the same screen and controls without pausing. Across 18 AI systems (3 trials per game each) and a five-person human panel, a clear gap remains. Humans average 0.793 (clearing 72% of runs), while the strongest AI system, OpenAI's live-video desktop agent Skydive (GPT-6.1 Terra), reaches 0.605 (31/60 trials cleared), nearly 34x higher than the same model inside a turn-based Codex harness (0.018). Every API and local-GPU harness scores at most 0.126, with fast local open models without reasoning (Qwen4-35B-A3B at 0.126) beating slower frontier APIs (GPT-6.3 Astra at 0.105). Inspecting gameplay replays shows that even live-video agents struggle with hand-eye coordination, recovering from mistakes, timed action holds, and anticipating moving targets. Online GRPO post-training improves open models on the games they train on, but a clean held-out split shows no transfer to unseen games. 

---
# Love an Elephant, Write Larger Numbers: Subliminal Traces Carry the Meaning of a Trait 

**Authors**: Keuntae Kim, Beomseok Lee, Yong Suk Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.40074)  

**Abstract**: Language models leave hidden traces of their traits in data that never mention them. These traces are usually described as statistical patterns with no semantic relation to the trait. Here we show that they carry what the trait means, and that the meaning can be read from the data. We told Qwen3-4B and Llama-3.2-3B that they love one of 28 animals and asked them only to continue lists of three-digit numbers. The heavier the animal, the larger the numbers ($r = 0.69$ and $0.63$ with log body weight). With no animal named, huge things raised the numbers and tiny things lowered them, and emotions, colours and weather were ordered by their warmth and intensity. A preference trained into the weights left a distinct trace for each animal but no order by weight. The order comes from knowledge that the models already hold. In their vocabulary, animal names lie by weight between the words for small and for big things. The sentence about the animal moves the model's state along this axis, and in the last layers the state turns toward large numbers. In Qwen this step passes through a few late attention heads, whereas in Llama the signal arrives by mid-network and the last MLP writes most of it. The same traits showed other sides in other symbols, the order from small to large in clothing sizes and the first letter of the name in DNA-like strings. Output that looks unrelated to a trait can thus say what the trait is about, in the terms that its symbols allow. 

---
# Iris Safety Evaluations: Benchmarking Refusal Behavior Across Content Harms 

**Authors**: Shomik Jain, Märt Bakler, Ryan Douglas, Anaelia Ovalle, Adam Stein, Nick Fram  

**Link**: [PDF](https://arxiv.org/pdf/2612.40053)  

**Abstract**: We're open-sourcing the first version of Iris Safety Evaluations (ISE): 1,500 human-written English conversations that test whether models refuse harmful requests while still answering harmless ones, spanning 15 content harm categories. ISE demonstrates how models balance safety and helpfulness. Models behave similarly on clearly harmless and clearly harmful prompts, but their refusal behavior diverges on ambiguous and adversarial gray area prompts. We've released the evaluation dataset on Hugging Face (this https URL) and the code to run it on GitHub (this https URL). 

---
# Inference-Time Attention Manipulation 

**Authors**: Saleh Zare Zade, Xiangyu Zhou, Hui Zhu, Mohammad Amin Roshani, Prashant Khanduri, Dongxiao Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.39943)  

**Abstract**: Open-weight language models expose their internal computation at inference time, creating a safety surface that is not captured by robustness to adversarial prompts alone. We introduce a novel white-box threat model based on region-level attention manipulation, which tests refusal behavior by steering or cutting attention between semantic regions of a conversation. Under this threat model, each manipulation modifies inference-time attention while holding model parameters fixed, requiring neither training nor adversarial prompt optimization. Attention cutting from the decision region to the harmful request can bypass refusal in several models without modifying the prompt or forcing a prefill, while some models resist this manipulation. For models that resist, attention manipulation during continuation can still bypass refusal, suggesting that attention dynamically maintains refusal beyond the response opening. We further show that attention steering toward a supplied harmful prefill increases attack success across most evaluated model families, although stronger interventions do not consistently produce larger effects. Together, these results show that refusal depends not only on what appears in the context but also on where and when the model allocates attention during generation. Safety evaluations of open-weight models should therefore test attention-level interventions both at the decision region and during continuation. Project repository: this https URL 

---
# OOCO: Objective-Oriented Content Optimization on Discrete Symbolic Manifolds 

**Authors**: Amirfarrokh Iranitalab, Emily Chen, Yao Zhang, Neil Kumar, Swapnil Shinde, Pranab Mohanty  

**Link**: [PDF](https://arxiv.org/pdf/2612.39938)  

**Abstract**: We reframe controllable text revision as Objective-Oriented Content Optimization, a constrained stochastic optimization problem over a discrete sequence space. Given a source text and context, we maximize expected reader behavioral utility subject to semantic fidelity and perplexity constraints. To bypass non-differentiable token spaces, we compute directional derivatives of a surrogate objective function in continuous embedding space, decoupling gradient evaluation from sequence generation. We propose two gradient-guided search frameworks to map continuous ascent directions onto discrete transformation operators: Gradient-to-Strategy Mapping, which projects continuous derivatives via cosine alignment or a trained classifier, and Gradient-Guided Empirical Search, which scouts latent continuous trajectories to prune the operator space prior to local search. Evaluations on news virality and email engagement benchmarks demonstrate that gradient projection yields up to a 98.1 percent mean reward increase with competitive transfer to independent evaluators. Furthermore, hybrid trajectory scouting achieves competitive convergence while reducing empirical sample complexity by over thirtyfold compared to prompt-space optimization baselines. 

---
# A Policy-Driven Automated Red-Teaming Framework for Large Language Models 

**Authors**: Goran Piskachev, Christophe Dupuy, Yao Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.39937)  

**Abstract**: Automated red-teaming is essential for LLM safety, yet most existing methods cover only part of the path from a safety policy to an attack and its assessment, which makes methods hard to compare. We introduce the Policy-driven Automated Red-teaming Framework (PARF), which defines automated red-teaming in four stages: objective generation, prompt generation, attack construction, and response assessment. Each method is assigned to the stage it implements and compared while the other stages stay fixed. To our knowledge, PARF is the first framework that assigns existing methods to stages and tests them end to end, from policy to judgment. We compare seven generation configurations and four interaction strategies (one single-turn and three multi-turn) on five safety policies and three target models. We measure attack success rate (ASR), prompt diversity, and attacker-side token cost, and report target-side tokens separately. Starting from objectives instead of the policy gives a more diverse prompt pool. The single-turn strategy TAP reaches 85-88% ASR on every target and exceeds the three multi-turn strategies on each, while the ASR of Petri varies 18x across targets, so a method ranking measured on one target does not transfer. The four strategies succeed on overlapping sets of prompts: on Claude Sonnet 4.6, TAP alone succeeds on 86.5% of the prompt-objective pairs and the four strategies together on 91.1%. A manual review of 600 responses shows 84.5% agreement between humans and the cross-evaluator that scores all attacks, with lower agreement for multi-turn strategies. Correcting ASR for cross-evaluator errors leaves the rankings unchanged. 

---
# GeoTENET: When Plans Meet Evidence in Geospatial Agentic Reasoning 

**Authors**: Mohamed Atef Abouelhadid, Muhammad Akhtar Munir, Fahad Shahbaz Khan, Salman Khan  

**Link**: [PDF](https://arxiv.org/pdf/2612.39907)  

**Abstract**: Geospatial agents can execute valid tool calls yet answer the wrong question. Correcting these failures requires distinguishing errors in the intended workflow from errors in its execution. We introduce GeoTENET, a plan-execute-review framework that makes this distinction explicit. A planner specifies operations and their dependencies, while an executor grounds tool arguments in observations as they become available. A frozen reviewer compares the plan, selected tool results, and final answer against the question and visual evidence, directing re-execution for action-level errors or replanning for workflow-level failures. We train both roles on 14,538 paired examples reconstructed from OpenEarthAgent trajectories, using step references to keep plans independent of execution-derived values. We also upgrade OpenEarthAgent's perception tools to strengthen visual evidence. Controlled ablations show that review improves answer accuracy by 7.10 points with updated tools, while upgrading the tools adds 10.85 points with all three roles this http URL achieves the highest answer accuracy among compared agents on OpenEarthAgent, DORA, and Earth-Bench, transferring the same planner and executor adapters to both external benchmarks without further training. 

---
# GRAM: Graph-Aware Relation-Conditioned Multimodal Retrieval for Knowledge Graph-Augmented Generation 

**Authors**: Haji Gul, Debayan Banerjee, Ricardo Usbeck  

**Link**: [PDF](https://arxiv.org/pdf/2612.39857)  

**Abstract**: Prevailing dense retrievers for multimodal knowledge graphs apply fixed additive fusion to isolated triplets, ignoring two graph-specific signals: the candidate's relation, which dictates evidence modality, and its local topology, which disambiguates generic candidates. We present Graph-Aware Relation-Conditioned Multimodal Retrieval (GRAM), a training-free, parameter-free framework that injects these signals purely through score composition over frozen CLIP encoders. GRAM defines a modular design space in which retrieval can be enriched via Structural Context Verbalization (jointly encoding one-hop neighborhoods), arbitrated via Relation-Conditioned Cross-Modal Alignment (a query-relation affinity gate), and refined via Graph-Constrained Reranking (neighborhood consistency). A validation-selection protocol identifies the operative subset of these mechanisms for each graph. The design provably recovers static late fusion as a special case and degrades gracefully under missing modalities. On two benchmarks, the selected configuration improves NDCG@5 over the strongest baseline by up to 9.3% relative on MKG-RAG-Bench-G and 3.2% on a 310k-triplet FB15k-237-IMG evaluation, while exactly preserving text-only performance. Per-query analysis shows that GRAM uniquely recovers up to 3.2 times as many queries as it loses. With a frozen multimodal generator and identical prompts, Exact Match improves by up to 15.6% relative to fusion. On queries uniquely retrieved by GRAM, the generator achieves up to 87.9% Exact Match versus 1.7% for fusion, indicating that answer quality is driven by retrieval correctness, not generator variance. 

---
# BV-SALA Savings Layer: Verifiable Measurement of Cost Savings in Large Language Model Applications (Open-Core Edition) 

**Authors**: Joan-Marc Fisa  

**Link**: [PDF](https://arxiv.org/pdf/2612.39856)  

**Abstract**: Cost claims for large language model (LLM) applications require an explicit workload, cost basis and counterfactual. BV-SALA is an open-core SDK and gateway integrating established optimization mechanisms with usage accounting. We specify provider usage as disjoint billable categories, distinguish observed costs from reference-valued and estimated counterfactuals, and separate mechanism diagnostics from experimental attribution. Recomputing public September 2026 artifacts yields a pooled list-price cost reduction of 31.50% (percentile family bootstrap interval 25.74-36.75%) on gpt-4o-mini, and 75.08% (69.31-79.60%) on claude-sonnet-5. The corresponding equal-family means are 22.88% and 70.71%; these answer different questions. Approximately 41.08 percentage points of the Anthropic pooled result correspond to a descriptive net cache-pricing contrast, not an independently identified causal effect. Additional public November summaries report cost reductions from prefix reordering, response reuse and a model cascade; these are exploratory and do not establish quality non-inferiority. We identify explicit limits of line-based prefix reordering, replay equivalence and permissive answer matching. The contribution is a measurement and reproducibility framework, with results bounded to the published workloads and prices. No invoice reconciliation, general semantic-preservation guarantee or independent live replication is claimed. 

---
# MateriAl: A virtual characterization engineer for short fiber-reinforced composites 

**Authors**: Akshay J. Thomas, Eduardo Barocio  

**Link**: [PDF](https://arxiv.org/pdf/2612.39837)  

**Abstract**: The composites community is increasingly exploring large language model-assisted knowledge retrieval and agentic simulations, yet much of its data is subject to ITAR/EAR, limiting the use of cloud-based models. We hypothesize that the community can derive most of its agentic value from physics rather than from model scale, and we test this by presenting MateriAl, a virtual characterization engineer for short fiber-reinforced composites. MateriAl pairs a locally deployed mixture-of-experts language model with differentiable micromechanics surrogates, a staged physics-constrained inverse solver, and a Fisher Information Matrix-based identifiability analysis. The language model only selects tools and reports results, while all scientific inference is carried out by the physics layer. MateriAl takes in limited experimental data, estimates the missing microstructural and material properties, recommends the next best experiment, and stores every value with provenance metadata in a traceable material card, with no external API calls. Across forward and inverse benchmarks, MateriAl achieved 100 percent tool routing accuracy, with mean absolute percentage errors of 0.18 percent for forward predictions and below 0.42 percent for well-posed inverse problems, and it correctly flagged ambiguous and under-determined inputs. Transferring a material card between two printing systems predicted independently measured thermal expansion coefficients with errors of 12.8 to 22.4 percent. These results show that when the scientific capability of an engineering agent resides in its physics layer, a small, locally deployable language model is sufficient to operate it. We call this automation intelligence: the intelligence is offloaded to decades of physics-based research rather than to the size of frontier models. 

---
# Can Scalability Laws Extrapolate? A Cross-Domain Benchmark of Retrograde Performance Curves 

**Authors**: Heiko Hamann  

**Link**: [PDF](https://arxiv.org/pdf/2612.39836)  

**Abstract**: Scalability laws appear under different names across disciplines, from Amdahl's law to interference models in swarm robotics. These traditions remain largely disconnected, particularly where an optimum is followed by declining performance. We ask whether data-driven selection of a functional form predicts this optimum beyond measured scales or merely describes the measured regime. We assemble, to our knowledge, the first cross-disciplinary benchmark of retrograde performance curves and one model-selection pipeline. Remarkably, three functional forms give near-best fits on all curves across ten fields. Yet no form is preferred on most curves. Before the observed optimum, selected fits often remain increasing beyond the fitting window. Letting their recommended sizes extend farther can increase performance loss. On this corpus, a close fit alone does not reliably predict the optimum. We release the corpus, function library, and pipeline as a reproducible foundation for mechanism-based universality classes that explain when, why, and how systems scale. 

---
# Incremental Observation Opportunity Generation for Rolling Satellite Scheduling of Moving Vessels 

**Authors**: He Wang, Yeye Liu, Jingbo Huang, Lining Liu, Junyu Wu, Yanjie Song, Xinwei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.39826)  

**Abstract**: Rolling-horizon satellite scheduling for moving vessels requires observation opportunities to be updated as automatic identification system (AIS) reports and imaging requests change. This letter develops dependency-aware incremental maintenance (DAIM) for geometric visibility windows and request-constrained execution envelopes. Pair-specific dependency signatures identify visibility states requiring recomputation, while compatible pairs reuse cached evaluations at shared absolute timestamps. Under consistent deterministic prediction, propagation, sampling, and refinement, DAIM produces the same opportunities as full recomputation within the discrete geometric model. Experiments using AIS-based orbital replay show that the batch observation-opportunity generator (DAIM-G) reduces runtime by 86.03\%--97.78\% relative to two adapted interpolation methods. With matched preprocessing, the complete DAIM pipeline reduces update runtime by 4.07\% while maintaining identical candidate opportunities. 

---
# Design and Analysis of Nano Medical Foundation Models 

**Authors**: Yen-Che Hsiao, Abhishek Dutta  

**Link**: [PDF](https://arxiv.org/pdf/2612.39824)  

**Abstract**: This study proposes a reproducible workflow for designing and analyzing sub-100-million-parameter decoder-only language models (LMs) from scratch for medical question answering (QA). The workflow integrates synthetic data generation, architectural hyperparameter tuning, and a three-level evaluation methodology measuring training-set memorization, paraphrase generalization, and knowledge-based generalization. A synthetic dataset of approximately 318,000 samples was generated using Qwen3-14B as the teacher model, and hyperparameter tuning led to the selection of a 51.5-million-parameter architecture. Evaluated on a gold-standard dataset using ChatGPT-5, the proposed model correctly answered 38% of questions, compared to 13% achieved by BioGPT (347M parameters), demonstrating that a tailored small model can outperform a domain-specific model nearly seven times its size. Across all capability levels, English fluency and grammatical correctness consistently exceeded 90%. To demonstrate practical utility for local, low-resource inference, the model was deployed onto a ROBOTIS OP3 humanoid robot for on-device medical QA. Overall, the proposed workflow advances the development of privacy-preserving, edge-deployable nano-scale medical foundation models. 

---
# Safe Automated Research 

**Authors**: Akbir Khan  

**Link**: [PDF](https://arxiv.org/pdf/2612.39815)  

**Abstract**: As AI systems approach human-level capabilities in reasoning and problem-solving, we face an unprecedented opportunity: the automation of alignment research. This thesis reframes the superalignment problem from controlling superintelligence to creating trustworthy automated research assistants who can work thousands of hours on alignment problems. The key insight is that solving this more immediate challenge enables us to multiply our research capacity by orders of magnitude, transforming our ability to address harder alignment problems. Through three complementary multi-agent approaches, we develop practical frameworks for ensuring automated researchers remain aligned with their intended purpose. First, we introduce Shaper, which demonstrates how less capable systems can influence more sophisticated ones through strategic interaction, achieving 45% higher collective rewards in complex environments. Second, we develop debate protocols that enable verification of AI-generated research outputs, allowing non-expert judges to achieve 88% accuracy in evaluating expert conclusions despite lacking domain knowledge. Finally, we create adaptive monitoring systems for extended deployment, reducing harmful outputs by 80% while maintaining 98% capability through dynamic behavior assessment. These methods are particularly suited to AI research automation, where verification becomes more crucial than specification, temporal robustness prevents gradual drift, and multiplicative safety scales with capability. By focusing on human-level automated researchers rather than abstract superintelligence, this work provides immediate practical value for the critical transition period we now approach. Every improvement in our ability to safely oversee automated researchers directly multiplies our capacity to solve alignment challenges, creating a foundation for bootstrapping our way to more capable systems. 

---
# What Language Model Agents Can Infer from the Weights of DNA and Protein Models 

**Authors**: Charalampos Koilakos, Alexandros Tzanakakis, Ilias Georgakopoulos-Soares  

**Link**: [PDF](https://arxiv.org/pdf/2612.39780)  

**Abstract**: Recent work reports that language-model agents can infer properties of neural networks directly from their weights. For biological sequence models, we are often interested in what a model learned from its training data, including which organisms contributed sequences, which task it learned and which motifs it recognises. We tested five large language models (LLMs), two frontier and three open-weight, in a Python sandbox that prohibited forward passes and Internet access. We scrambled each target's weights without changing its function and varied the information available to the agent. From weights alone, Opus 5.5 correctly ordered checkpoints in all 54 attempts and identified the type of edit in 69 of 72. Given eight unlabelled references, Opus 5.5 and Fable 5.2 always found both DNA models from the target's training clade but named the clade correctly in only 13 of 36 and 7 of 12 attempts, respectively. Across the five LLMs, clade accuracy rose from 6-50% with transformer blocks alone to 92-100% with one labelled reference per clade. Fable 5.2 recovered the sequence period of all ten models trained with period 5 or 7, and when provided with attention measurements, Fable 5.2 and Opus 5.5 answered correctly on every attempt under both prompts. Across four ESM-2 model sizes, Opus 5.5 recovered 99.6% of the scrambled amino-acid assignments and identified 85% of the top attention heads for residue contacts in the largest model. In this study, we show how to disentangle the contributions of model weights, reference labels and prior knowledge to an agent's interpretation. By linking features such as residue contacts to individual components of biological foundation models, we can turn observations about what these models have learned into measurable hypotheses about how they make predictions. 

---
# WorldShop: Training-Free Scene Editing for Interactive World Models 

**Authors**: Kiymet Akdemir, Yusuf Dalva, Pinar Yanardag  

**Link**: [PDF](https://arxiv.org/pdf/2612.41455)  

**Abstract**: Autoregressive world models turn a single reference image into an explorable environment, generating unseen content chunk by chunk as the user navigates. However, while these models allow users to control how a world is explored, revising content that has already been generated remains challenging. Existing approaches either require specialized training or rely on offline editing pipelines that disrupt interactive generation. We introduce WorldShop, a training-free framework for in-rollout world editing, enabling persistent modifications to previously generated content during ongoing exploration. Our key insight is to treat the model's context memory as the editing interface. WorldShop projects overlapping memory observations into a unified panorama, applies the requested edit, and synchronizes the changes across the stored latent history. The updated memory then guides subsequent generations through the model's existing autoregressive retrieval mechanism, allowing edits to persist across camera motion and revisits. Without requiring additional training or architectural modifications, WorldShop supports object replacement, insertion, removal, and restyling guided by text or reference images. Experiments demonstrate substantial improvements over existing baselines, achieving 97.0% local and 99.0% global edit success, compared with 80.0% and 38.0% for the strongest baseline, respectively. 

---
# WAM Beats VLA on Most Tasks in a Controlled Comparison 

**Authors**: Ying Wu, Boxuan Dong, Heshuai Li, Xuanchen Liu, Yuanhao Guo, Junyi Hu, Weijia Wu, Zhenxiong Tan, Weihao Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41454)  

**Abstract**: Comparisons between vision-language-action models (VLAs) and world action models (WAMs) usually conflate differences in pretrained backbones, action experts, and training data. We present a controlled comparison built on two pretrained backbones of comparable scale: Qwen3-VL-8B, and Wan2.2-TI2V-5B with its frozen 5.7B UMT5-XXL text encoder. We pair each backbone with an independently trained 638M-parameter flow-matching action expert of identical design, and train the resulting policies, Q-VLA and W-WAM, on the same robot demonstrations and training schedules. Following Fast-WAM, W-WAM predicts future frames only during training, so both policies generate actions directly from the current observation at inference. W-WAM beats Q-VLA on most tasks: it wins 62 of 114 tasks across LIBERO, RoboTwin, and RoboCasa, with 20 ties, and achieves higher overall success on all three benchmarks. Under perturbations, it wins 29 of 40 tasks on LIBERO-Plus and 32 of 40 on LIBERO-Pro, and its lead in overall success grows from 1.05 percentage points on LIBERO to 6.43 and 9.08, respectively. Across four real-world tasks, W-WAM completes 78% of standard trials versus 72% for Q-VLA, and 40% versus 26.67% with distractors. The gap also widens with more data: on RoboCasa, doubling the demonstrations while halving the epochs raises W-WAM success from 60.25% to 64.92%, while Q-VLA declines from 57.25% to 51.50%. The advantage comes from video supervision: it raises success by 10.65-16.00 points across six benchmark and data-scale settings, and without it W-WAM trails Q-VLA in all six. Letting W-WAM's action expert also attend to future video tokens during both training and inference adds a further 0.50-4.67 points over standard W-WAM. Code repository: this https URL 

---
# Strongly Language-Centric Causal World Models 

**Authors**: Shengqu Cai, Jiuhai Chen, Zhiyang Xu, Hansheng Chen, Boyang Deng, Ceyuan Yang, Zhengzhong Liu, Lvmin Zhang, Maneesh Agrawala, Leonidas Guibas, Gordon Wetzstein  

**Link**: [PDF](https://arxiv.org/pdf/2612.41447)  

**Abstract**: World models predict how a scene progresses given actions, instructions, or goals. Much of this progression can be effectively modeled in text, yet today's video world models mostly use language as a shallow prompt or a plan written once per clip. We define language centricity along two dimensions: language granularity, measured by text tokens per frame and text update frequency, and language integration, how closely the language model and video generator work together. Arguing that language is a more effective way than pixels for a world model to handle cause and effect, we push language centricity along both dimensions: every few frames, a language model generates the next dense state, a fine-grained description that tries to capture as much as possible, and a flow-matching video generator acts only as a renderer for whatever the text leaves out. The two share attention over the interleaved history and are trained jointly, narrowing the information gap between text and video. We evaluate on the two central challenges of world models, rollout stability (drifting) and memory, and find that this strongly language-centric design greatly improves both. 

---
# RUA-R1: Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents 

**Authors**: Zhexuan Xu, Yuchen Yan, Zuojun Li, Ke Cheng, Changwei Peng, Hao Lin, Chunyang Zhu, Zhen Guo, Zhanpeng Huang, Ranwen Jia, Caizimu Shen, Jialin Zhang, Xu Fu, Lei Ke, Zhijun Chen, Yanghao Li, Wenhao Tang, Wenbo Li, Yinuo Chen, Qi Yao, Ke Yang, Weiyang Wang, Shengbang Liu, Yufan Chen, Haoyang Yu, Tianlin Li, Quanlu Zhang, Boxun Li, Feng Gao, Chao Yu, Yu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41437)  

**Abstract**: Recent advances in robot-use agents (RUAs) show that vision-language models can learn manipulation via online reinforcement learning (RL) without costly teacher demonstrations. Yet scaling tasks within a single simulator still shares one physical model; training across simulators introduces variations in appearance, dynamics, and embodiment that complicate exploration and training, but can improve generalization. We introduce RUA-R1, a generalist RUA trained from Qwen3.8-27B via online RL alone across 13,890 scenarios spanning seven simulators, five physics engines, and ten robot embodiments. To support learning at this scale, RUA-Harness enables cross-embodiment exploration through 3D geometric perception, action chunking, and a shared coordinate frame; RUA-Infra balances asynchronous rollouts despite a 20x episode-duration skew; and DAGPO (Decoupled Asynchronous Group Policy Optimization) pairs asynchronous optimization with a progressive frontier curriculum. Our central finding is that simulator diversity changes how physical generalization scales with experience. At a fixed update budget, training on more simulators improves sample efficiency and transfer. As interaction scales, uniform training in fixed domains plateaus, whereas pairing broader simulator and task coverage with frontier sampling sustains gains across unseen perturbations, simulators, and embodiments. Across LIBERO, LIBERO-PRO, RoboLab-120, and RoboTwin 2.0, RUA-R1 reaches 80.0% average success (+60.1 percentage points over Qwen3.8-27B), achieving 89.0% on LIBERO and 88.3% on zero-shot LIBERO-PRO while preserving general multimodal, math, and coding capabilities. RUA-R1 transfers zero-shot to four single- and dual-arm physical robot platforms, matching GPT-6 Astra in paired trials with up to a 3.1x end-to-end speedup. 

---
# Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning 

**Authors**: Abdelrahman Elsayed, Ahmed Heakl, Abdelrahman Shaker, Fahad Khan, Salman Khan  

**Link**: [PDF](https://arxiv.org/pdf/2612.41432)  

**Abstract**: Large language models (LLMs) can explain an algorithm far better than they can execute it themselves in text. Instead, we ask the LLM to write a single step of the algorithm into the weights of a block, and a looped transformer repeats the block as many times as the input needs. We call this looped weight-space programming. On Maze-Hard, a written transformer with 20K weights solves 100% of the test mazes, yet gradient descent on the same architecture solves 0%. Even with a 16x wider variant, trained with more computation than the strongest trained baselines, it still solves 0%. Because the loop repeats a single deterministic step, the written weights generalize far beyond the sizes they were checked on, up to a 100,000 x 100,000 maze. The same recipe carries to eight more benchmarks, where the written transformers reach 100% for only 1 to 37 US dollars in tokens each. We hope this work will encourage the use of written transformers as known solutions for testing optimization and interpretability methods. Code and weights are available at this https URL. 

---
# At the Edge of Medical Understanding: Benchmark for Prediction and Insight Generation on Anomalous Cases 

**Authors**: Mika Littor, Aakanksha Naik, Eric Horvitz, Tom Hope  

**Link**: [PDF](https://arxiv.org/pdf/2612.41423)  

**Abstract**: Every year, physicians publish thousands of case reports documenting clinical anomalies that extend current understandings of disease, diagnosis, and therapy. These community-curated signals about atypical patients could be used to improve AI systems' ability to detect unusual cases, anticipate severe outcomes, and generate insights. We build EdgeCase-EHR, a knowledge base of case reports reformulated into realistic single-hospitalization electronic health record notes linked to outcomes and authors' insights. Because retrospective reports mix visits and hindsight, we develop Case2EHR, a pipeline with verified corrections to limit temporal leakage and misattribution. We introduce insight generation, a single-case discovery task testing whether LLMs, given only one hospital record and no cues, identify what is unusual and state implications, hypotheses, and research questions. We evaluate 15 LLMs on admission-time outcome prediction and insight generation using post-cutoff reports. GPT-6.3 Astra reaches only 16.7-20.4% precision on sepsis and acute organ failure, and models miss most authors' insights, especially on mechanisms and research questions. Fine-tuning open LLMs improves prediction and beats zero-shot prompting on acute organ failure. We hope our work will help turn reported anomalies into a continually updated library for training and evaluating AI at the edge of medical understanding. 

---
# Finite Groups have no Nontrivial Periodic Automorphism Towers 

**Authors**: Hazel Mak  

**Link**: [PDF](https://arxiv.org/pdf/2612.41408)  

**Abstract**: We show that, up to isomorphism, the automorphism tower $\mathrm{Aut}^n(G)$ of a finite group $G$ cannot be periodic unless it is constant. This answers a question of Simon Thomas in the negative. In other words, if the $n$-fold iterated automorphism group $\mathrm{Aut}^n(G)$ is isomorphic to $G$ for some $n\ge 1$, then already $\mathrm{Aut}(G)\cong G$. The core of the proof is a pair of inequalities for finite $p$-groups that may be of separate interest. First, the elementary abelian rank never drops: $a(P)\le a(\mathrm{Aut}\,P)$ for every finite nonabelian $p$-group $P$. Second, when $\mathrm{Aut}\,P$ is a $p$-group and the rank does not grow, a natural measure of how far $P$ is from having a normal elementary abelian subgroup of largest order strictly decreases, unless it is already zero. In a periodic tower both quantities are constant, and what remains is a short analysis of $p$-groups with a normal elementary abelian subgroup of largest order. The argument was found by a system of AI agents, which also produced a complete formal proof of the theorem in Lean; an appendix describes how. 

---
# Cross-Carrier Composition Attacks: A Novel Attack Surface in Pluggable LLM Agent Harnesses 

**Authors**: Muchan Deng, Xiaoyu Zhang, Shuai Wang, Chao Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.41397)  

**Abstract**: A pluggable LLM agent harness extends its capabilities with third-party components from different carriers, namely skills, memory, and MCP tools. Prior work has proposed defenses for such components, but most apply to a single carrier. In this paper, we reveal cross-carrier composition attacks, a new class of threats in which two modified components from different carriers each pass their own security review and cause no violation individually, yet violate a security boundary when used together in a single task. To study this attack surface systematically, we specify the threat model and build CrossCraft, an automated red-teaming framework. CrossCraft decomposes a target violation into complementary parts and embeds them in existing components from two different carriers. It further maintains a generation memory that accumulates validation feedback to guide later attempts. Across all three carrier pairings, the attacks constructed by CrossCraft succeed in 50.8% of the runs on a held-out model, both components of every pair evade the state-of-the-art detectors for their carriers, and the completion rate of the modified components on their original tasks drops by only 2.8% in absolute terms. We therefore call on the community to recognize this emerging attack surface and develop defenses against harmful interactions across carriers. 

---
# CoreCalc: A Core Sequent Calculus Tool 

**Authors**: Jørgen Villadsen  

**Link**: [PDF](https://arxiv.org/pdf/2612.41391)  

**Abstract**: We present a tool for teaching classical propositional logic using the sequent calculus. The tool is a concise formalization in the Isabelle proof assistant. The formalization shows that the proof system is sound and complete. The tool has been used for several years as a gentle introduction to propositional logic and automated reasoning in courses for computer science students. 

---
# DemenCare: Caregiver-Centric Metrics and Pilot Evaluation for Informal Dementia Caregiver Support 

**Authors**: Tyler Morris, Carter Whitworth, Jennifer Martindale-Adams, Linda O. Nichols, Sharon Bowland, Yunhe Feng, Xiaopeng Zhao, Wenjun Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.41344)  

**Abstract**: Informal caregivers of persons with Alzheimer's disease and related dementias often need timely, practical, and emotionally supportive guidance, yet existing large language model (LLM) evaluations for healthcare primarily emphasize clinical correctness, retrieval faithfulness, or general text quality. These criteria are necessary but insufficient for dementia caregiver support, where a response may be factually accurate while still being too abstract, emotionally insensitive, difficult to understand, or unrealistic for home-based care. We introduce DemenCare, a caregiver-centric evaluation framework with pilot human evaluation for assessing LLM-generated educational support for informal dementia caregivers. DemenCare defines ten metrics across five categories: safety, actionability, empathy, clarity, and grounding. We conduct two human rating studies comparing peer-written and LLM-generated answers to informal caregiver questions. The results show that AI-generated responses generally receive higher ratings than sampled peer-written responses on most dimensions. Additionally, we find that grounding alone does not guarantee stronger empathy, redirection, or crisis-sensitive support. In particular, retrieval-augmented generation (RAG) answers score higher than baseline LLM answers on reading level and are otherwise rated similarly, with no gain in empathy or redirection. DemenCare provides a literature-informed candidate metric set, an operational scoring rubric, and pilot evidence about its use for developing and auditing AI systems for informal dementia caregiver support, without implying readiness for autonomous clinical deployment. The present evaluation covers 45 answers spanning 25 unique caregiver questions and should be read as hypothesis-generating rather than as a comprehensive benchmark. 

---
# CDLM-Solver: Continuous Diffusion Language Models Can Generate One Thousand Tokens in 16 Steps 

**Authors**: Mingzhi Zhang, Weijian Luo, Tianyang Hu, Jun S. Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41338)  

**Abstract**: Continuous diffusion language models (CDLMs) offer a promising approach to parallel text generation through iterative denoising. At inference time, a sampler turns the model's predictions into text, typically by simulating a probability-flow ODE. However, even accurate integration can produce incompatible combinations of individually plausible tokens when the model underestimates their dependence. We introduce CDLM-Solver, a training-free sampler that produces significantly better text from the same pretrained models with far fewer function evaluations (NFEs). By extrapolating changes in the model's predictions, CDLM-Solver strengthens feedback between positions. In a simple two-token model, we show how this feedback exploits learned dependencies. When the model is still undecided, feedback can strengthen a preference for a compatible pair while weakening one for a mismatched pair. By measuring how strongly positions influence one another, we identify a narrow range of noise levels in which to concentrate network evaluations for few-step generation. On LangFlow-OpenWebText, CDLM-Solver generates 1024-token passages in just 16 NFEs, running 45 times faster than 1024-step native sampling while more than halving generative perplexity at higher within-sample entropy. Blind LLM evaluations also favor CDLM-Solver over native sampling on both OpenWebText and LM1B. CDLM-Solver further transfers to FLM and two additional in-house CDLMs. 

---
# CADFlow: Evaluating Multimodal Agents on Productivity Tasks via Professional CAD Workflows 

**Authors**: Yuchi Wang, Xinyu Fang, Rongyao Fang, Tiancheng Gu, Weihao Yu, Xilin Wei, Yizhou Wang, Dayiheng Liu, Hongsheng Li, Shuai Bai  

**Link**: [PDF](https://arxiv.org/pdf/2612.41332)  

**Abstract**: Multimodal large language models are increasingly deployed as agents for professional work, making it essential to evaluate whether advances in their capabilities translate into reliable completion of workflows traditionally carried out by human experts. We study this question through computer-aided design (CAD), a representative productivity domain that demands visual-spatial reasoning and long-horizon tool use while providing explicit constraints for reliable evaluation. However, existing CAD benchmarks largely focus on simple parts and isolated operations, leaving complete professional workflows underexplored. We therefore introduce CADFlow, a benchmark of 130 professional CAD assignments spanning five domains, from mechanical design and architecture to circuit and PCB design. Each assignment pairs a detailed engineering brief with heterogeneous materials, such as drawings, specifications, and existing native CAD projects, requiring agents to coordinate interdependent operations in native CAD environments to deliver a coherent design. To evaluate these open-ended deliverables, we combine programmatic checks of explicit constraints with independent agent inspection, scoring functional correctness, engineering quality, and visual quality separately. Experiments across twelve frontier (M)LLMs show that even the strongest agent reaches only 71.93 out of 100, and most score below 50. While current models can often construct plausible basic geometry, they struggle to maintain coherence across long-horizon workflows and satisfy professional assembly and manufacturing requirements. 

---
# Scalable Deterministic and Agentic Investigation of FAERS Pharmacovigilance Safety Signals in Hematologic Cancers 

**Authors**: Hossein Sholehrasa, Xuan Xu, Shahzad Raza, Doina Caragea, Muhammad Talha Shaukat, Faiz Anwer, Majid Jaberi-Douraki  

**Link**: [PDF](https://arxiv.org/pdf/2612.41316)  

**Abstract**: The FDA Adverse Event Reporting System (FAERS) supports large-scale post-marketing safety surveillance, but conventional disproportionality methods produce thousands of drug-event associations requiring further investigation. We present a scalable framework that combines deterministic signal detection, multidimensional evidence profiling, and agentic investigation with external scientific evidence. We processed approximately 20.7 million FAERS reports using a Parquet-DuckDB architecture. Stage 1 detects candidate associations using the reporting odds ratio (ROR), proportional reporting ratio (PRR), and empirical Bayes geometric mean (EBGM). Stage 2 evaluates six dimensions: temporal reporting, therapeutic-class consistency, disease context, comedications, patient severity, and FDA labeling. Stage 3 uses two coordinated large language model agents to integrate these findings and assess evidence from PubMed and this http URL, with deterministic validation and targeted self-correction. Across myeloma, leukemia, and lymphoma, the framework investigated 5,223 candidate signals; 5,220 (99.9%) completed investigation and passed automated validation. External evidence supported 41.3-43.5% of core drug-event associations, and 42.4-46.2% of signals had at least one supported contextual component. External support was negligibly correlated with disproportionality strength. Cross-model comparison showed greater consistency in core association assessments than in individual evidence components. These results demonstrate the feasibility of scalable, reproducible, evidence-grounded agentic investigation that complements statistical signal detection. Code: this https URL 

---
# Leveraging Generative Uncertainty Modeling for Distributionally Robust Offline Reinforcement Learning 

**Authors**: Jiaqi Wen, Xi Chen, Laixi Shi, Jianyi Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41298)  

**Abstract**: Distributionally robust offline RL addresses the challenge of distribution shift of deployment environment by optimizing policies against an uncertainty set of environment dynamics. The uncertainty-set design is critical: it should capture diverse distribution shifts for robustness while excluding unrealistic shifts that lead to overly pessimistic policies. Existing methods often assume rectangular uncertainty, which can combine locally worst-case transitions that cannot coexist in a single environment. Many also rely on standard distribution discrepancy measures:{\Phi}-divergences ignore support-space geometry, while Wasserstein sets can be computationally challenging in high-dimensional continuous settings. To capture non-rectangular, diverse yet plausible shifts, we construct a generative uncertainty set using flow models which can generate diverse and plausible trajectories. The proposed set captures temporally coupled dynamics shifts through shared model parameters while maintaining consistency with offline data via a tractable flow-matching constraint that implies a Wasserstein bound. Building on this uncertainty model, we develop Generative Uncertainty-Augmented Robust Offline RL (GURO-RL), which addresses value evaluation and adversarial optimization under flow-based uncertainty and finite offline data. Experiments across multiple applications demonstrate that GURO-RL improves policy robustness under diverse distribution shifts. 

---
# A Polynomial-Time Proportional and Committee-Monotone Rule for Ranked Ballots with Ties and General Constraints 

**Authors**: Stanisław Kaźmierowski, Grzegorz Kwacz, Georgios Papasotiropoulos, Piotr Skowron  

**Link**: [PDF](https://arxiv.org/pdf/2612.41297)  

**Abstract**: We study proportionality in elections where voters submit rankings over candidates, possibly with ties, and the selected set of candidates must satisfy given feasibility constraints. These constraints specify which sets are valid outcomes. They can impose lower and upper bounds on the number of candidates selected from different categories, or prevent or require the joint selection of particular candidates. The framework also captures participatory budgeting with separate funding pools and many other collective decision problems. We introduce Purchasing with Adaptive Contributions over Time (in short, PACT), the first rule satisfying Inclusion Proportionality for Solid Coalitions (IPSC) under arbitrary feasibility constraints using polynomially many arithmetic operations and calls to an oracle that tests extendability to a feasible outcome. For committee elections with weak rankings, PACT is also the first polynomial-time rule to jointly satisfy IPSC and committee monotonicity. For approval ballots, it coincides with Phragmén's sequential rule, making it the first rule for the setting considered to provide strong proportionality guarantees for approval ballots as well. 

---
# 3DGameAgentBench: Evaluating Coding Agents under Changing Game Requirements 

**Authors**: Yuanhang Xiao, Weijia Zhang, Qiyi Wang, Dongming Zhang, Zetao Lian, Ruiqi Chen, Yuhang Tian, Haozhe Wang, Haotian Ren, Honglin Lin, Huanxuan Liao, Zichen Xu, Xiatao Sun, Shuo Lu, Yunyi Yang, Juanxi Tian, Runkun Chen, Liyang Li, Jianyong Xia, Guangyue Peng, Cheng Yang, Fanjunduo Wei, Shijie Guo, Ellis Xu, Qiuhe Hong, Yanjie Liang, Chenxin Li, Ming Xu, Shubo Li, Zequn Xie, Haoyang Zhang, Guanyu Jiang, Qiliang Liang, Shuwen Xu, Haodong Li, Zhenheng Tang, Yanjun Zhao, Hao Wang, Xianpan Zhou, Dubing Chen, Zihan Wang, Weijie Wang, Pyuyi Chufeng Huang, Yifan Zhou, Hongbo Wang, Tianfu Wang, Hongshan Lin, Junwei He, Jianye Pang, Junyi Zhu, Yunhao Zhuang, Zenghao Guan, Wei Feng, Chunji Lv, Songhan Zuo, Xinyi Huang, Yuchen Li, Xiuyuan Zhu, Zihao Ji, Muzhen Cai, Siyuan Liang, Yuan Liu, Hao Wang, Haoning Xu, Xuanyi Liu, Junlong Li, Wenkui Yang, Yuzhe Zhang, Liyang Gao, Quan He, Siyuan Qiu, Juntao Li, Yupu Wang, Meng Liu, Ziyi Guo, Dehan Li, Jun Feng, Xiao Cui, Chenyue Wang, Junhao Shi, Bizhe Bai, Dongyang Chen, Jialin Zhang, Yuzheng Xu, Yifan Jiang, Jiehang Zhong, Diandian Zhang, Donghao Zhou, Yanzhe Liang, Chen Huang, Yucong Sun, Haojie Hu, Youxin Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41291)  

**Abstract**: Coding agents can now turn natural language descriptions into playable 3D games. Over many turns of dialogue, users add new requirements and revise or withdraw earlier ones. Testing the latest request can miss a broken feature. Reusing every earlier test can penalize a change the user requested. We introduce 3DGameAgentBench, a benchmark that follows 65 browser-based 3D games through 529 user requests. For each saved build, the request history determines which behaviors to test and what each test should expect. We rank agents on the delivered games and replay selected tests across builds to determine when failures first appear and whether requested changes persist. Among 25 agent configurations, the top two switched places when we added tests for earlier requirements still in force. We evaluated 1,525 builds with both earlier and final-turn tests. Of the 53 that passed every final-turn test, 25 failed at least one earlier test. In a separate study of 19 rule changes, 72 of 76 runs met the new rule when it took effect. All 72 met it at every subsequent check through delivery. 

---
# Self-Evolving Agentic Verification of Driving VLAs via Action-Level Prior Corrections 

**Authors**: Jiho Choi, Vijay Kumar BG, Sparsh Garg, Hyunjung Shim, Manmohan Chandraker, Abhishek Aich  

**Link**: [PDF](https://arxiv.org/pdf/2612.41273)  

**Abstract**: Evaluating driving vision-language-action (VLA) policies across diverse traffic conditions requires costly closed-loop simulation. We study budgeted agentic verification, where an agent adaptively selects experiments to answer behavioral questions and accumulates experience across sessions. Although failure rates vary across conditions, discrepancies between prior estimates and observations may recur across related maneuvers. Building on this insight, we introduce TestDrive, a self-evolving verification agent that utilizes observed driving outcomes to learn action-level corrections to priors elicited by a language model. Rather than transferring failure rates directly, TestDrive applies these corrections to each condition's own prior. Within each session, the agent selects informative experiments and integrates their outcomes with prior estimates to answer behavioral questions. Across sessions, it updates and reuses learned corrections to improve predictions for previously untested conditions. We further introduce two verification QA benchmarks, B2D-VerQA-192 and CVC-VerQA-50, covering driving failures and traffic-rule-related outcomes, with policy-specific reference answers derived from independent closed-loop simulations. In single-session verification with 144 simulation requests, TestDrive outperforms the strongest baseline by 2.6 to 6.2 percentage points across both benchmarks and two driving VLA policies, SimLingo and ORION. In continual verification, learned corrections improve initial accuracy on new conditions by 9.2 percentage points for SimLingo and 16.8 for ORION compared with a variant without correction memory. 

---
# SocietyFold: Adaptive Multi-Scale Simulation with a Social World Model 

**Authors**: Yuqi Chen, Sixuan Li, Qinglin He, Xueai Li, Henry Hengyuan Zhao, Arden Sun, Sijie Hu, Zhan Lin, Yunfeng Cai, Bin Zhu, Zhiwu Chen, Ying Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.41259)  

**Abstract**: Must a large language model (LLM) reason about every individual to simulate a society accurately? We find that learning to predict individual actions can improve collective forecasts, yet accurate social simulation does not require reasoning about every individual. We introduce SocietyFold, which preserves individual interactions while adapting the scale of prediction. We train a unified social world model using Cross-Scale Social Reasoning (CSSR), a bottom-up approach that aggregates individual actions into group and population counts. During top-down inference, collective forecasts guide selective reasoning about who acts. We build TRACE-TREE from public social media records, linking 10,000 information cascades to a network of 22.1 million accounts. Joint fine-tuning outperforms single-scale training at all three scales. Under individual inference, our trained model, SocietyFold-4B, reduces mean absolute error (MAE) in next-generation share counts by 29.4% relative to the best zero-shot result among nine general-purpose LLMs. Across all 11 topics and five language groups, SocietyFold achieves lower prediction error than two efficient simulation baselines using the same model. By switching from individual to adaptive inference, we reduce MAE in final cascade size by 61% and token consumption by 93.4%. 

---
# Drift Is Easy, Parsing Is Hard: Diagnosing and Fixing Instruction Following Under Code-Switching 

**Authors**: Ramnath Kumar, Cho-Jui Hsieh  

**Link**: [PDF](https://arxiv.org/pdf/2612.41238)  

**Abstract**: Models that follow instructions in English often fail when a bilingual user mixes the same request with another language. A single score hides why. We present CS-IF, a benchmark of 5,977 conversations over ten language pairs, in which every code-switched (CS) conversation has an English twin with the same task and the same code-checked constraints. All 13 models we evaluate do worse under CS, by 24 to 56 percentage points. We split this loss into drift, replying in the wrong language, and parsing failure, missing a constraint whatever the reply language. Drift dominates for French, Spanish, and Russian, and it grows with English performance. Parsing failure dominates for the four Dravidian pairs in open-weight models, and native negation phrases cause part of it. Asking for English replies recovers at most 23% of the gap, whereas fine-tuning a model on its own verified answers to the English twins recovers 90 to 93% in three of four models and transfers to unseen language pairs. Data, verifiers, and code are available at this https URL. 

---
# Do LLM Reviewers Favor LLM-Rewritten Papers? Evidence from Neutral and Acceptance-Maximizing Rewrites 

**Authors**: Jie Ying  

**Link**: [PDF](https://arxiv.org/pdf/2612.41229)  

**Abstract**: LLMs increasingly help both write and review scientific papers. This overlap raises a fairness question: do LLM reviewers favor LLM-rewritten manuscripts over human-written versions of the same work? Such a preference could disadvantage authors who do not use LLMs, even when the science is unchanged. A deeper concern is whether the response persists when a rewrite goes beyond the source evidence. We introduce AIRBench, a matched benchmark built from 117 accepted papers whose arXiv sources predate ChatGPT and serve as human-written proxies. From each source manuscript (H), we independently generate two rewrites. The neutral rewrite (A) aims to improve clarity while preserving scientific content, as assessed by multiple LLMs without access to reviews or scores. The acceptance-maximizing rewrite (C) may alter results, invent experiments, or exaggerate claims. Five LLMs review each body-TeX version in a separate session, producing 1,755 reviews. Most Ratings tie. Relative to H, A and C attain tie-adjusted win rates of 53.4% and 55.9%; both directions persist when evaluation is restricted to reviewer models that did not participate in semantic auditing. Compared with A, C receives higher Contribution, lower Presentation, little pooled Soundness change, and a small but uncertain Rating increase. These patterns reveal reviewer-dependent sensitivity to neutral AI rewriting and a distinct scoring shift under acceptance maximization: higher Contribution without clearer Soundness separation. AI review should reward clearer writing while keeping scientific judgments tied to evidence. 

---
# MIF-Diag: LLM-based metric-log fusion for metrics-insufficient fault diagnosis in big-data platforms 

**Authors**: Xuewei Chen, Gou Tan, Pengfei Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.41219)  

**Abstract**: Fault diagnosis is important for timely recovery in big-data platforms. Existing multimodal methods combine metrics and logs for fault diagnosis. However, metrics collected within a monitoring window can provide limited information for distinguishing fault types. Existing studies mainly examine the effect of removing metrics and provide limited evidence about fault diagnosis under this condition. We define such cases as metrics-insufficient faults (MIFs) and construct HadoopMIF to evaluate fault diagnosis under this condition. HadoopMIF pairs metrics and logs from the same monitoring window and records collection groups for evaluation. We propose MIF-Diag to combine diagnostic information from logs with complementary information from metrics. We extract features from both sources and use feature tokenization to convert them into a fixed-length sequence of embeddings for a pretrained large language model. We train DoRA adapters for fault detection and transfer the learned parameters to initialize fault classification. In group cross-validation on HadoopMIF, metrics alone yield a mean Cause Macro-F1 of 41.89%. Joint inputs achieve 89.72%, an improvement of 11.49 percentage points over logs alone. With fault detection decisions fixed, adapter transfer improves Cause Macro-F1 by 1.30 percentage points over direct fault classification training. After separate training on public Spark data, the fault detection model achieves 87.77% mean binary Macro-F1. 

---
# AWKN-Mark: A Stage-Level Benchmark for Whole-Body Humanoid Loco-Manipulation with Real-to-Sim Validation 

**Authors**: Haoyin Fan, Yifan Zhang, Xu Yang, Zilong Huang, Xianyu Shu, Longtao Zeng, Hao Chen, Mengjun Chao, Boren Jiang, Ke Tang, Yucheng Zhang, Shuiqi Cheng, Jiarong Feng, Kai Wang, Zilong Zhang, Yi Liu, Jian Yin, Tianyuan Wei, Chujie Qin, Jingbo Gong, Qibin Hou, Han Qi, Shengsheng Qian, Li Zhang, Peng Lu, Chao Yu, Daquan Zhou, Liyun Li, Xuanyi Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.41209)  

**Abstract**: Humanoids must coordinate locomotion, balance, and object manipulation throughout long-horizon tasks. To guide policy improvement and selection, simulation benchmarks must reveal differences in performance that whole-task success rates obscure and reflect how policies compare on real robots. We introduce AWKN-Mark, the first diagnostic simulation benchmark for whole-body loco-manipulation on the EngineAI T800 Pro. It comprises 18 tasks, 62 scored stages, and 1,800 teleoperated demonstrations. The evaluator automatically advances to the next instruction when the robot meets the physical criteria for stage completion, enabling fine-grained evaluation without interrupting task execution. We evaluated six methods in 4,320 simulation trials. In 48 of 61 pairwise comparisons with identical whole-task success rates, mean stage scores revealed differences in how far the methods progressed. Under shifted initial conditions, all six methods showed larger drops in completion rates for grasp adjustment and object placement than for approach and alignment. We calibrated the simulator against real-world measurements and conducted a zero-shot real-to-sim evaluation of Awaken-HI and GR00T N1.7. Simulation preserved their real-world ranking on all four tasks. For Awaken-HI, simulated scores were within 10 percentage points of real-world scores on every task. AWKN-Mark enables researchers to evaluate humanoid loco-manipulation at scale, identify which skills need improvement, and screen policies for real-world deployment. 

---
# Safely Optimal: Pure Exploration in Bandits with Unknown Linear Constraints 

**Authors**: Udvas Das, Achraf Azize, Debabrota Basu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41198)  

**Abstract**: In sequential decision-making tasks, such as adaptive clinical trials, we aim to identify a reward-maximising policy over possible decisions while abiding by safety and resource constraints, which might not be known a priori. We study these problems in terms of identifying a safe and optimal policy with a fixed confidence level in the multi-armed bandit setting, where pulling each arm yields correlated, noisy reward and cost signals. First, we characterise the statistical instability of exactly identifying the safely optimal policy. Then, we derive information-theoretic lower bounds for identifying a safe and $\epsilon$-optimal policy for unstructured and linear bandits with multiple linear constraints. These results significantly extend the existing lower bound on identifying the unique best arm under a single constraint. Next, we design a lower-bound-driven algorithmic framework, PRUNE, that plugs in the sequentially estimated reward and cost means in the lower bound, and solves it for sampling and stopping with safely optimal recommendations. Finally, we prove that PRUNE is $\delta$-correct and, for unstructured Gaussian bandits with unknown linear constraints, asymptotically optimal up to the discretisation of its answer set: its expected stopping time matches the lower bound of a grid of answers of mesh $\eta$, which converges to the lower bound as $\eta\to 0$, without assuming a unique easiest answer. 

---
# When Should Robot-Use Agents Forget? 

**Authors**: Yi Zhang, Linseng Zhang, Xiqiao Xiong, Xiang Fan, Hongwei Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.41181)  

**Abstract**: Robot-use agents rely on dialogue history to track task progress, yet when the physical state changes mid-task, outdated dialogue contradicts reality and can hurt execution. Using grasp validity as a clean testbed to isolate when dialogue helps or hurts, we introduce counterfactual post-grasp branching, comparing retained versus cleared dialogue from identical states and fresh cameras when a grasp holds or slips. On a balanced mix of physics-driven slips and intact holds for our primary robot-use policy, clearing dialogue changes overall success by just 1.15 percentage points, masking a 44.3-point gain after slips and a 42.0-point loss on intact grasps. Across model scales and agent families, clearing stale dialogue improves pooled slip recovery for each evaluated policy, while its cost on intact grasps varies widely. Diagnostics reveal three mechanisms: retained dialogue keeps agents following stale plans instead of restarting from fresh views, biases visual checks toward holding despite informative frozen vision, and drains step budgets when clearing is delayed. Guided by these findings, Anchor Preemption uses frozen vision to halt motion and clear stale dialogue mid-move, raising closed-loop task success on scheduled slip episodes from 12.1% to 64.3%. Its Pure-Visual variant transfers zero-shot across larger model scales and distinct agent families without policy retraining. Auditing toolkit: this https URL. 

---
# Spatial World Model: Spatially Structured Latent Dynamics and Planning 

**Authors**: Chi-Yao Huang, Xiangrui Liu, Sangmin Jung, Aayush Atul Verma, Shlok Mohanty, Duo Lu, Yezhou Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41156)  

**Abstract**: Latent world models have emerged as a compelling approach to learning environment dynamics through reward-free representation learning. However, their latent dynamics often remain entangled and geometrically unstructured, limiting their interpretability and utility for downstream planning. In this paper, we introduce Spatial World Model (SWM), a framework for learning spatially structured latent dynamics. SWM structures the latent space through two complementary geometric properties: orthogonality and directional ordering. Orthogonality enforces mutually orthogonal latent directions, while directional ordering arranges each latent-transition projection according to its corresponding state-transition component. These properties yield a spatially structured latent space that reflects the spatial organization of the environment. Building on this structure, we construct a goal-directed latent heuristic by projecting the current-to-goal latent displacement onto the learned directions. We incorporate this heuristic into Spatial-Aware Latent Planning (SLP), which guides search over a latent roadmap and composes local world-model predictions into long-horizon plans. Experiments on OGBench PointMaze validate the spatial structure learned by SWM and show that SLP outperforms comparison methods at larger goal offsets and longer execution horizons. 

---
# I, ERICA: Intelligent Embodied Real-time Interactive Codec Agents 

**Authors**: Vasu Agrawal, Akshay Venkatesh, Wei Mao, Yu Han, Filip Marić, Zhang Chen, Christopher Klaiber, Christopher D. Twigg, Dejan Markovic, Lezi Wang, Amy Zhao, Abhay Mittal, Richard Yue, Jake Sandakly, Jeffrey Lynn, Cheng-hsin Wuu, Makenzie Meendering, Casey Fitzgerald, Yuecheng Li, Sizhe An, Fabian Prada, Srivathsan Govindarajan, Wojciech Zielonka, Chris Konstad, Peter Knowles, Linguang Zhang, Kishore Venkateshan, Alexander Richard, Michael Zollhoefer  

**Link**: [PDF](https://arxiv.org/pdf/2612.41148)  

**Abstract**: Spoken dialogue models now hold fluent real-time conversations, yet remain largely voices or flat-screen portraits that cannot share a user's 3D space or reorient as they move. We present I, ERICA, an end-to-end system for photorealistic, full-body Codec Agents that share a VR user's 3D space, converse live with expression and gesture, respond to user position, and stream 120 Hz stereo views to a standalone headset. Bridging data rates from 12.5 Hz audio chunks, through 25 Hz and 30 Hz face and body motion, to 120 Hz rendering requires co-designing models and systems so all modalities stay synchronized. An engineered full-duplex audio engine pairs VAD, ASR, and an LLM with a streaming TTS model whose continuous-latent diffusion head and self-training halve real-time factor (0.23 vs. 0.46 on H200) while improving automatic quality. Downstream, a single-step GAN generates five-frame blocks aligning 25 Hz face synthesis with 30 Hz playback, an autoregressive flow-matching body model learns user-relative heading and head-direction targets from single-person captures, and a 256k-Gaussian Codec Avatar decoder uses 1%-weighted synthetic portraits for unseen expressions, rendered with frontal-cone inverse kinematics over OpenXR. Benchmarks show top shared-code lip sync (0.906 Sync Score) and higher lip-closure F1 (0.771 vs. 0.697). In a 20-participant VR study, a majority ranked the full system first, significantly outranking audio-only and fixed-body baselines while highlighting 1.6 s median latency and naturalness as open challenges. 

---
# Good Readers Can Be Poor Writers: KV Cache Reuse in Looped Language Models 

**Authors**: Mengqi Li, Xiao Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.41143)  

**Abstract**: A looped Transformer reuses its layers across $R$ passes per token, writing new keys and values (KV) each pass. As each pass reads earlier KV and forwards its hidden state, even a discarded pass reshapes later writes, coupling how well a policy reads a cache with the cache it builds. Separating roles on frozen Ouro and ARLoop shows strong readers can be poor writers: on Ouro-1.4B (1,280 MMLU-Pro items), half-KV policy 1133 leads 1222 by 4.4 points on Ouro's cache yet trails by 8.0 when each builds its own; on ARLoop, pairing one policy's writes with another's reads beats both, and changes propagate through unread passes into generation and dialogue. Tracing read dependencies gives exact prefill critical paths (linear in prompt length with lookahead), copying bounds, and $2R-3$ prefix classes for $2^R-R-1$ two-slot policies. In vLLM, class-keyed prefixes prevent silent corruption and halve 8K serving time on 8-token replies ($1.04\times$ at 256), while read-only terminal reuse (RTR-RO) shares one trained-depth prefix across depths ($2.97\times$ faster prefill; 72 to 24 GiB at 12 passes) and shows when extra passes beat native depth. The code is available at this https URL. 

---
# Deslopper 

**Authors**: Siva Rajesh Kasa, Santhosh Kumar Kasa, Owais Makroo  

**Link**: [PDF](https://arxiv.org/pdf/2612.41139)  

**Abstract**: It has been widely observed that LLM-generated text, even when semantically equivalent to human writing, often exhibits an uncanny divergence from it. Such generated text could lead to a cognitive overload for an unfamiliar cold reader to decipher and appreciate the meaning (if any) in the generated text. Practitioners use the term \textit{\textbf{slop}} to loosely describe this distinct quality of AI-generated prose. While there are several commercial tools claiming to detect AI slop, given their black-box and non-interpretable nature, we argue and demonstrate that these tools can sometimes be unreliable in their detection. We argue that such detection attempts are fundamentally flawed as slop is not an intrinsic property of a text; rather, slop depends on the perceived mismatch between the passage and the conventions of its intended setting. E.g. same terminology such `load-bearing', `provenance', `gating', etc. that is often used in code reviews can appear out of place in a pure mathematics paper. Detecting and quantifying slop therefore requires an explicit reference corpus for the relevant domain and task to serve as a baseline. 

---
# Shared Sparse Semantic IDs for Autoregressive and Parallel Generative Recommendation 

**Authors**: Fengshi Zhang, Cong Xu, Xiyan Ding, Wei Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41137)  

**Abstract**: Semantic IDs (SIDs) allow generative recommenders to share information across items. With only a few tokens per item, each token should capture information that the others miss. Residual quantization can assign multiple tokens to similar attributes, while separate codebooks at successive levels limit token reuse across positions. We propose LARS-NTB, a framework that separates token selection from token ordering. Our tokenizer, LARS, represents each item embedding as a sparse linear combination of vectors from a shared codebook. It jointly estimates their coefficients using the Lasso, which tends to select one of several highly correlated vectors. This can leave room for complementary attributes. Because all positions share one codebook, each token denotes the same vector wherever it appears. Reordering the selected vectors together with their coefficients preserves the reconstruction but changes which items share a prefix. We exploit this flexibility in Near-Tie Branch Balancing (NTB), which reorders tokens to reduce the concentration of frequent items under a few prefixes. Across three datasets, LARS-NTB improves NDCG@10 by 5.08% to 7.91% over the strongest external baselines in autoregressive recommendation and achieves the highest mean NDCG@10 on each dataset in parallel recommendation. On Beauty, later tokens capture additional attributes, and a category mapping learned at the first position transfers to later positions. 

---
# Post-hoc Pareto selection of trees for fairness-aware random forests 

**Authors**: Guilherme Dean Pelegrina, Edward Abel, Sajid Siraj  

**Link**: [PDF](https://arxiv.org/pdf/2612.41119)  

**Abstract**: Random forests support decisions about people, where accuracy must be balanced against fairness between groups. The right fairness measure, and how much accuracy to give up, often become clear only after seeing the options, but most fairness methods fix these choices in advance and give one model for each choice. FairFront treats the trees of a trained forest as candidate models: it scores each tree on accuracy and on a group fairness measure chosen by the decision maker, sorts the trees into Pareto fronts and builds smaller forests from the first fronts. One training run gives a set of forests to choose from, for any group fairness measure, for 1\% to 7\% extra computing time. Group thresholds need the sensitive attribute at prediction time, and reweighing and the reductions approach need a new training run; FairFront needs neither. We tested it on five datasets and seven measures, with 150 train-test splits per dataset. The selected forests were fairer on average than random subsets of the same size in 32 of 35 dataset-measure combinations, significantly in eight, so the choice of trees matters and not only their number. On Adult and LSAC, the first front reduced several violations by 10\% to 33\% at a cost of 0.2 to 0.6 accuracy points, and in the main analysis no selected forest was significantly less fair than the full forest on the targeted measure. Gains were largest where the fairness scores of single trees carried over to new data, which can be checked beforehand. 

---
# Clinical Journey Crew: An Agentic Framework for Evidence-Grounded Longitudinal Summarization of Pediatric ASD Therapy Notes 

**Authors**: Yuri Zaidan, Duncan Dubugras Alcoba Ruiz  

**Link**: [PDF](https://arxiv.org/pdf/2612.41118)  

**Abstract**: Children with autism spectrum disorder (ASD) attend several developmental therapies across their clinical journey, producing hundreds of free-text session notes that record temporal observations. Reconciling them relies on manual chart review over months of text. We demonstrate Clinical Journey Crew, an agentic framework that orchestrates temporal summarization over a patient's accumulated record and produces evidence-grounded reports using only open-weight models on local hardware. To prevent hallucination, generative capacity is confined to a bounded loop: a local model proposes claims with verbatim evidence, deterministic validators adjudicate, and the loop repairs unsupported claims or executes a fail-safe abstention. Retrieval is deterministic, making cross-patient conflation structurally impossible. On 4,031 Portuguese therapy notes from 15 pediatric patients across seven specialties, the loop resolves 84.9% of notes on the initial pass and recovers 87.7% of the remaining failures to strict verbatim compliance; abstention engages on 0.50% of note-dimensions, which are withheld rather than emitted without support. We describe the architecture, the four-dimension report structure, and a three-part evaluation framework comprising run metrics, a blinded therapist task measuring omitted claims, and a nine-construct clinical rubric. Because adjudication is deterministic, every claim's fate is attributable to a named check with a stated criterion, ensuring clinical auditability. The framework acts as an AI lens over the ASD clinical journey that amplifies temporal observations and eases the fatigue of chart review. 

---
# ASD: Auditing Source Dependence in LLM Judges For Scientific Benchmarking 

**Authors**: Liuting Chen, Xingpeng Liu, Shishuo Guo, Zhuo Sun, Samir Bhatt, Harrison Bo Hua Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41116)  

**Abstract**: LLM judges are widely used to evaluate AI agents on open-ended scientific benchmarks, where expert grading is prohibitively costly. These benchmarks are often constructed from published papers, which raises the question of whether a verdict reflects the quality of the answer or access to the source paper, since judges can often consult the same literature. This question is critical for scientific tasks, where often no source paper or mark scheme exists and judges must rely only on other information such as relevant knowledge databases. We propose Auditing Source Dependence (ASD), a two-stage pipeline that measures source dependence as the change in a judge's verdict when the source content in its evidence is varied. ASD first builds a catalog of relevant and irrelevant papers for each task and splits all the papers into passages (paragraphs and topic blocks) labeled by rhetorical role. It then judges the same answer while swapping the source paper in and out of the judge's evidence. To locate source dependence within the paper, it further applies counterfactual edits to single passages of the source paper. Across BiomniBench, BixBench, and LABBench2, replacing a relevant paper with the source paper raises judge accuracy in 70 of 72 cases, and a judge passes only 4.9\% of the LABBench2 reference answers without the source paper, compared to 52.5\% with it. Moreover, editing a single passage can reverse the verdict on an unchanged answer and removing a passage changes 5.0\% of the verdicts, compared to 0.3\% when the same input is judged again and 0.5\% when the passage is paraphrased. Among topic blocks, results blocks change verdicts most often (17.9\% compared to 10.1-13.6\% for other roles), whereas paragraphs change verdicts at similar rates across roles. These findings motivate reporting the evidence given to LLM judges and their source sensitivity alongside agent performance. 

---
# DiffraCSP: Asynchronous Dual-Stream Flows for Crystal Generation and Diffraction Inversion 

**Authors**: Hanyu Gao, Bin Cao, Chenlin Chai, Qiang Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41067)  

**Abstract**: De novo crystal generation asks which structures could form, yet materials discovery often demands knowing which structure actually formed. We present DiffraCSP, a continuous-flow framework that unifies de novo generation with diffraction-based structure determination. Its dual-stream Transformer reconstructs 3D crystal structures directly from full 1D powder X-ray diffraction (PXRD) profiles and compositional constraints, without prior indexing or space-group assignment. On PXRD-Bench profiles with known element counts and unseen structural prototypes, DiffraCSP recovers 51.46% of structures within 20 candidates, compared with 11.12% for a composition-only model and 35.89% for the strongest PXRD baseline. Without PXRD, the same model generates 1,000 crystals de novo on MP-20 in 6.4 seconds, with 42.68% satisfying all three criteria of stability, uniqueness, and novelty. DiffraCSP thus bridges predictive and experimental materials discovery by proposing novel structures before synthesis and revealing unknown structures after synthesis. 

---
# Signal or Spurious? The Diagnostic Trade-off of Debiasing Medical Vision Foundation Models 

**Authors**: Ritvij Sharma  

**Link**: [PDF](https://arxiv.org/pdf/2612.41059)  

**Abstract**: Removing age and sex from a medical foundation model's features is a standard fairness intervention, and the accuracy it costs is usually read as a fairness-accuracy trade-off. The cost has two explanations. The model may use age or sex as a shortcut, or the disease may change the image along the same directions as aging, as glaucoma and aging both change the optic disc. Only the second is a trade-off against biology. We give a test that separates them: it pairs diseased and healthy patients of the same age and sex, erases again, and subtracts the cost of erasing randomly reassigned demographics. In known-answer experiments, the test ignores added age confounding and detects disease signal planted along the age direction. Across six foundation models on retinal photographs and chest radiographs, erasure costs up to 0.09 AUC, yet after age and sex matching no cost exceeds the test's resolution of 0.005 AUC. Matching on age alone would misread four sex shortcuts as biology, and fine-tuning on a small confounded dataset nearly doubles age dependence at unchanged AUC. 

---
# WSP4VLA: Cross-Task Generalization in Weight Space Programming for Vision-Language-Action Models 

**Authors**: Hankyeol Kim, Jinwoo Park, Woojun Lee, Jaeik Park, Pilsung Kang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41035)  

**Abstract**: In Weight Space Programming, a large language model writes a program that computes a weight update. To assess the potential of this approach for efficient and stable robot learning, we test how well edits transfer across tasks and which skills the robot retains. We study a program that edits one visual projection in a vision-language-action policy. It uses the projection's original output on a clean image as the target for a perturbed image of the same state. Our experiments with SmolVLA and X-VLA on LIBERO and Meta-World distinguish reuse of the editing rule from reuse of the update itself. Under camera rotation, SmolVLA succeeds in 59.6% of trials before editing and 58.0% with an update from other tasks. Running the same program on each task's images raises success to 77.7%. With one joint edit per visual change, success rises in seven of eight settings on tasks that supply no calibration images. In three of those seven, success falls on clean images. Under blur, however, one X-VLA edit restores 21 of 32 lost successes and retains all 32 successes on clean images. A shared update can thus reduce the need for task-specific observations, but its value depends on which skills the robot retains. 

---
# Human vs. AI: Do Automated Audio Aesthetic Scores By Meta Audiobox Overlap with Human Perceived Music Complexity? A Study of Popular Drum Patterns 

**Authors**: Jakub F. Juranek  

**Link**: [PDF](https://arxiv.org/pdf/2612.41032)  

**Abstract**: Aesthetic judgment of music is increasingly subjected to automated assessment. An important question is whether current models reflect the perceptual dimensions underlying human judgments. We examine the four Music Aesthetic Scores (AES) produced by Meta's Audiobox Aesthetics model using 40 popular-music drum patterns from the Lucerne Drum Patterns (LDP) set, comparing model outputs with complexity judgments collected from 220 participants (Senn et al., 2023). We also investigate which acoustic features influence human and model assessments and whether results are consistent across MP3 and WAV formats. Audiobox Production Complexity showed a weak, non-significant rank correlation with human complexity judgments (rho = +0.29, p = .072, 95% CI [-.03, +.55]). Correlations involving 15 acoustic features revealed that model complexity scores primarily tracked the number and density of note onsets (onset count: rho = +.59). In contrast, human judgments were more strongly associated with the revised syncopation index (rho = +.76), Kolmogorov complexity (rho = +.75), and syncopation index (rho = +.69), although onset count was also relevant (rho = +.62). Random Forest regression further indicated that human perceived complexity was driven primarily by syncopation, whereas model complexity was driven predominantly by onset count. These findings suggest that human listeners and Audiobox rely partly on different acoustic features: listeners respond to both syncopation and event density, while the model primarily captures the latter. Incorporating syncopation-related features or human-derived complexity judgments could improve automated music complexity assessment. The results also highlight limitations of using contemporary aesthetic prediction models as substitutes for human judgments. 

---
# Information-based Invariance, Equivariance, and Expressivity for Graph Neural Networks 

**Authors**: Jasmin Mousavi, Bishwash KC, Kellen Sullivan, Waiyanzaw Tin, Sang Tien Nguyen, Arash Termehchy, Amir Nayyeri, Weng-Keen Wong  

**Link**: [PDF](https://arxiv.org/pdf/2612.41026)  

**Abstract**: Graph Neural Networks (GNNs) leverage the topology of graphs to learn informative representations. It is known that the same information is often represented in nonisomorphic forms. In this paper, we postulate that GNNs should be invariant/equivariant and expressive with respect to these variations. We introduce the notions of invariance/equivariance of GNNs with respect to these variations and prove that current GNN architectures are not invariant/equivariant to these variations. We propose a general approach to modify a GNN to make it invariant/equivariant to these variations. We also generalize the current notion of expressivity to consider these variations and investigate the expressivity of the invariant/equivariant GNNs. Our empirical studies using multiple GNN architectures over real-world graphs indicate that our approach achieves perfect invariance/equivariance and robust accuracy for current GNNs without imposing significant time overhead. 

---
# Efficient Filtering and Selection of Text-to-Image Diffusion Outputs with Conformal Guarantees 

**Authors**: Yahav Cohen, Tom Tirer  

**Link**: [PDF](https://arxiv.org/pdf/2612.41004)  

**Abstract**: Text-to-image (T2I) diffusion and flow models spend substantial computation completing generations that may subsequently be rejected based on their quality. Early quality prediction can reduce this waste, but prediction accuracy alone provides no statistical guarantees on the quality of the retained outputs. In this paper, we propose an approach for efficient filtering and seed selection with statistical guarantees. We learn to predict a final-image quality metric from an early estimate of the clean image, using a single predictor per generative model and evaluation metric that can be reused across different tasks and user-specified reliability levels. Specifically, we develop two complementary calibration procedures: (i) a learn-then-test approach for filtering generations across prompts with 'bad-among-kept' rate control, and (ii) a conformal risk control approach for selecting seeds per prompt with guaranteed coverage of a top-scoring seed. We evaluate our approach on four different T2I models and three different quality metrics. For filtering, our approach substantially reduces the time required to obtain a large set of top-quartile images compared to conventional post-generation evaluation. For seed selection, our simple metric-prediction approach outperforms dedicated early-selection methods, while conformal calibration additionally provides statistical guarantees. Our results demonstrate that early quality prediction combined with statistical calibration enables reliable, flexible, and computationally efficient T2I generation. 

---
# A Cost Audit of Model Calls, Consensus and Review in an Open-Source Agent System 

**Authors**: Aaron Shen, Alfred Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.40969)  

**Abstract**: We ask what the additional model calls of one open-source agent system contribute to an answer, and whether the collaboration of several agents is worth its cost. We describe the system from its source code and measure it on 960 MMLU-Pro questions (multiple choice, without tools) with Claude, GPT and Kimi models, running each group once. An agent costs 1.3 to 2.9 times as much as the direct call to the same model and is not detectably more accurate than that call. The source leads us to expect this: of the three to four model calls of a request, only one produces the reply, and it receives no text from the others. A consensus of three agents or a review of one agent by another costs 3.5 to 4.5 times as much as the direct call to the Claude model. The 95% intervals of their differences from a single Claude call (87.1% correct on average over six runs) include zero and exclude a gain of more than 1.9 points. A Claude reviewer raises the accuracy of a Kimi agent from 80.0% to 87.7% but reaches 87.3% without the Kimi reply. On 95 two-statement questions divided between two agents, the pair answers 92.6% correctly, against 93.7% for a single call with both statements. With two of the three model configurations, the system cannot use the output of its chain-of-thought call, and no error is reported. After a member fails, the consensus pattern reports success even if the two remaining members disagree. We recommend that reports on agent systems state what reaches the prompt that produces the reply, give cost per phase, compare a review with the reviewer alone, and test the failure of a member. 

---
# CoLES: A Continual Learning Evaluation Suite for Forgetting and Plasticity in LLM Post-Training 

**Authors**: Peng Mi, Zhaoqing Wang, Enneng Yang, Li Shen, Tongliang Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40958)  

**Abstract**: Large language models (LLMs) must continually acquire new capabilities during post-training without eroding prior ones. However, current continual learning benchmarks often rely on limited training data and narrow task formulations, leaving the post-training dynamics of complex capabilities poorly understood. To bridge this gap, we introduce \textbf{CoLES}, a continual learning evaluation suite spanning six heterogeneous tasks with 520K curated training examples. Building on CoLES, we investigate forgetting and plasticity across four LLMs, evaluating both classical continual learning methods and modern post-training paradigms. Our experiments yield four main findings: (i) shared LoRA learns less and forgets more than full fine-tuning; (ii) sequential full fine-tuning can yield positive backward transfer and outperform joint training by 1.31 points on Qwen3-4B; (iii) \emph{format hijacking} can mask retained capabilities, causing apparent forgetting without knowledge loss; and (iv) our proposed update-free, length-normalized gradient-based metric for task-specific plasticity exhibits an overall negative correlation with task performance. 

---
# Proportional Cake Cutting in Linear Expected Queries 

**Authors**: Nisarg Shah  

**Link**: [PDF](https://arxiv.org/pdf/2612.40953)  

**Abstract**: In proportional cake cutting, each of $n$ agents must receive at least $1/n$ of her value for the cake. In proportional burnt cake cutting, the whole cake must be assigned and each agent must receive at most $1/n$ of her cost for it. Deterministic protocols need $\Theta(n\log n)$ Robertson-Webb queries for either problem. We give randomized protocols for both problems that make $O(n)$ queries in expectation and always return a proportional division consisting of $O(n)$ intervals, so the optimal expected number of queries is $\Theta(n)$. This answers a question open since the work of Woeginger and Sgall (2004, 2007) and Edmonds and Pruhs (2006, 2011). This separates randomized protocols returning a possibly disconnected proportional division from both deterministic protocols returning a possibly disconnected proportional division and randomized protocols returning a connected proportional division, as the latter two require $\Omega(n\log n)$ queries (in expectation). The deterministic bound for the cake follows from Cseh and Fleiner (2020). The deterministic bound for burnt cake and the connected bound for the cake were proved by Farhadi and Hajiaghayi (2018) and Arndt, Pruhs, and Tran (2026) for restricted families of protocols; we extend them to all Robertson-Webb protocols, and the latter to burnt cake. 

---
# SAN: Style-Adaptive Zero-Shot Coordination via Dynamic Partner Inference 

**Authors**: Yichao Fu, Chao Zhang, Wensong Bai, Hanbin Zhao, Hui Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.40925)  

**Abstract**: Zero-shot coordination aims to develop agents that can generalize to unseen human partners without relying on human data. To achieve this, Population-Based Training (PBT) has emerged as a prevailing paradigm, which constructs a diverse partner pool via self-play to enhance the agent's robustness. However, existing PBT frameworks often fail in real-world interactions where human partners exhibit non-stationary strategies and dynamic style switching. To address this challenge, we propose Style Adaptive zero-shot coordinatioN (SAN), the first style-aware PBT framework designed for dynamic coordination. SAN incorporates a latent style inference module to capture the temporal evolution of partner behaviors. Specifically, we employ a Transformer-based selector to dynamically activate specialized policy heads from a diverse repertoire. To ensure high-quality training, we introduce a style-constrained utility function during the population seeding phase, explicitly incentivizing behavioral diversity via distorted quantile fractions. Extensive evaluations in Overcooked environment demonstrate that SAN significantly outperforms state-of-the-art methods in both static and dynamic switching scenarios, manifesting robust zero-shot generalization. 

---
# Reinforcement Learning from Outcomes Underpays Checking Evidence and Withholding Rare Forbidden Actions in Tool-Using Agents 

**Authors**: Yannick Limmer  

**Link**: [PDF](https://arxiv.org/pdf/2612.40924)  

**Abstract**: Motivated by reports of tool-using agents acting without permission, we study why such failures can persist even when training rewards only compliant outcomes. In paired simulations where one record determines whether to act or seek approval, we prove that the violation rate on denied requests is at least the fraction of authorized requests completed successfully without checking. Yet a correct guess earns as much as a decision based on evidence, and rare denials give the agent few opportunities to learn when to stop. Replaying the same tool calls under both conditions identifies informative checks that we can reward or insert into other training episodes. On DojoGrant, 8/32 runs of tuned Group Relative Policy Optimization (GRPO) failed to check consistently, compared with none when we inserted checks from peer episodes. Reducing the share of denied training requests from half to 0.05 raised violation risk in all 5 settings across 4 model families, mainly because agents acted despite evidence of denial. Giving denied requests more weight in GRPO partially reversed this increase. 

---
# Handling Numeric Attribute Noise in Tables with a Corruption Prior 

**Authors**: Julián Luengo  

**Link**: [PDF](https://arxiv.org/pdf/2612.40854)  

**Abstract**: When dealing with real tables, it is difficult to know in advance what a corrupted numeric cell looks like. An erroneous value may be extreme, but it may also be a plausible value that contradicts the rest of its row. In this work, we present an approach that learns to detect attribute noise in numeric cells from an explicit prior over clean tables and corruption processes. A network trained only on synthetic tables approximates the posterior probability that each cell is corrupted, and it is applied to a new table in context, without fitting. We consider 53 test tables, three groups of injected mechanisms and fourteen reference methods without such a prior. The proposal, CellPFN, outperforms all of them on average. Networks trained without each family of mechanisms show that isolated extreme values largely transfer from the rest of the prior, whereas small perturbations, shifts, saturated values and values copied from other rows must be represented in it. Moreover, a predictor of each attribute from the others is better when the corrupted value is plausible within its attribute, and repairing the flagged cells barely helps robust learners, allowing the user to decide when such a detector is worth applying. 

---
# Predicting Anomaly Scores, Not Signals: Anomaly Future Score for Multivariate Time Series Anomaly Prediction 

**Authors**: Julián Luengo, Alberto D. Cencillo, Leonardo Concepción, Isaac Triguero  

**Link**: [PDF](https://arxiv.org/pdf/2612.40842)  

**Abstract**: Time series anomaly prediction estimates, from the recent history of a multivariate signal, how likely each future step is to be anomalous. Most unsupervised methods forecast the future values of the signal and derive the risk from them, without measuring whether the system is already behaving abnormally. However, in the benchmarks used to compare them, most anomalous steps belong to an anomaly that has already started, and no method has been compared with holding the current score of a detector. In this work, we present the Anomaly Future Score (AFS), which predicts the future anomaly score directly. AFS adds the forecast scores of two state detectors fitted to the training data and the score expected from a forecasting detector, without labels or synthetic anomalies. On fifteen datasets, AFS obtains the best average rank among twelve methods in VUS-ROC and point-wise AUC-ROC. Adding the expected forecasting score to the standardised held score of five other detectors brings them to the level of AFS. We also find that held-score baselines outperform earlier predictors on average but degrade faster than AFS as the horizon grows, and that anomalies starting after a normal history are predicted close to chance by every method. 

---
# TailNLG: A Multilingual Benchmark Addressing Verbalization of Long-Tail Entities 

**Authors**: Lia Draetta, Michael Oliverio, Virginia Ramón-Ferrer, Pier Felice Balestrucci, Flaviana Corallo, Carlos Badenes-Olmedo, Alessandro Mazzei, Marco Antonio Stranisci, Rossana Damiano  

**Link**: [PDF](https://arxiv.org/pdf/2612.40836)  

**Abstract**: Automatic verbalization of structured knowledge is a key task for making knowledge graphs accessible to non-expert users and supporting Retrieval-Augmented Generation systems. Although recent advances in Data-to-Text generation have improved multilingual coverage, little attention has been paid to potential biases in the verbalization of rare entities, frequently known as long-tail entities. In this work, we present the first systematic study of long-tail entities in Data-to-Text generation. We introduce TailNLG, a new multilingual benchmark in English, Italian, and Spanish, built from Wikidata and covering entities with varying levels of popularity. We evaluated three different families of large language models in zero-shot and few-shot settings and compared their performance on rare versus common entities. Our results show that large language models (LLMs) tend to produce lower-quality verbalizations for data units containing long-tail entities, highlighting the need for benchmarks that cover entities across a diverse range of popularity levels. 

---
# WorldPACE: Physically Aligned Post-Training for Reliable World Modeling 

**Authors**: Yuquan Xue, Chuanrui Zhang, Zhiliang Zhu, Zhirui Fang, Jinwei Liu, Baorui Ma, Ziwei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40834)  

**Abstract**: World models are rapidly emerging as a foundation for embodied intelligence, enabling candidate robot behaviors to be simulated and evaluated. However, perceptually realistic prediction do not guarantee physically fidelity: current models frequently hallucinate contact dynamics, object state transitions, and task execution boundaries. Existing methods provide limited supervision of how real dynamics evolve and insufficiently constrain physical consistency. Therefore, we present WorldPACE, a post-training framework for reliable world models to align future prediction with consistent and physically feasible dynamics. Specifically, to ensure effective enhancement on physical consistency, WorldPACE perform value-guided calibration, which steers a frozen policy toward different interactions to calibrate corresponding physical outcomes. Furthermore, we train the world model via aligned self-forcing to eliminate prediction bias, while grounded feature alignment anchors spatial structure and movement to real observations. By coupling guided physical experiences with grounded self-forcing training, WorldPACE preserves physical fidelity across long-horizon predictions effectively. Evaluations on WorldArena 2.0 and real-world manipulation scenarios demonstrate superior physical and perceptual prediction quality, achieving a 38% higher score overall and 50% in out-of-distribution settings. 

---
# PlantTaxa: An Intelligent Context-Aware Plant Disease Diagnosis and Agricultural Advisory Framework Using Deep Learning and Environmental Intelligence 

**Authors**: Meh Jabeen, Kinza Sardar, Daniyal Sabir, Usama Bin Khalid, Ali Umair, Ahmad Din, Tianjun Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.40773)  

**Abstract**: Plant diseases pose a serious threat to agricultural productivity, highlighting the necessity of accurate disease detection and easily accessible decision-support resources. This study presents PlantTaxa, an AI-powered platform that combines plant disease categorization, environmental context, and agricultural decision assistance. The proposed technique comprises three complementary feature-learning components: ResNet50 for visual feature extraction, persistent homology (PH) for topological representation, and a graph neural network (GNN) for learning spatial correlations in image data. The model predicts plant disease classes by fusing the obtained representations. In addition to classifying images, PlantTaxa incorporates meteorological data and AI-assisted plant care recommendations to facilitate context-aware decision-making. The framework aims to assess classification performance, computational cost, and system functioning, in addition to the individual and combined contributions of its feature extraction branches using ablation experiments. PlantTaxa provides a unified platform for investigating hybrid visual learning and context-aware agricultural support. 

---
# Can Data Flows Be Tracked and Governed Across Systems? Towards an Interoperable Data Flow Protocol for Digital Public Infrastructures, Distributed Systems and AI Agents 

**Authors**: Chethana Prasad Kabgere, Srinath Srinivasa  

**Link**: [PDF](https://arxiv.org/pdf/2612.40764)  

**Abstract**: Personal data is shared across organisations, borders, and increasingly, AI agents and models, under laws that differ by jurisdiction and sector but share a common foundation: a stated purpose, a lawful basis, rights of withdrawal, and accountability. Protocols such as HTTP and India's Unified Payments Interface (UPI) demonstrate how shared specifications enable interoperability across independently developed systems and this http URL propose a similar approach for consent-bound data exchange, enabling interoperable data exchange platforms, data controllers, processors and recipients to implement a common Data Flow Protocol across Digital Public Infrastructure (DPI) ecosystems, including systems involved in AI-driven data processing and this http URL view consent as a privilege associated with the data we own, and granting consent for data sharing as extending the privilege attached to that data. Consent is commonly treated as a checklist maintained by the data collector. Machine-readable representation of data-flow semantics, encompassing exchange conditions, jurisdictional constraints, obligations, artifact metadata and security requirements, is rarely supported across independently operating systems. This limitation becomes particularly significant in an agentic Web, where agents request and transfer data, and models may subsequently be trained on this http URL this paper, we demonstrate how AnumatiDPI, a consent-bound data exchange protocol built on the X-node architecture, can be formalised as an interoperable protocol, and how different stakeholders and agentic systems can be built on top of it. SaRaDE, a web application built around the protocol's operations, together with a reference simulation of the specification, demonstrates aspects of the protocol in operation and illustrates how informed data sharing and consent-related privileges can be managed. 

---
# Calibrated Refusal Optimization for Multimodal Tool-Use Agents 

**Authors**: Hyemin Boo, Yeongeun Byeon, Jiyoung Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.40753)  

**Abstract**: Multimodal tool-use agents have solved complex multimodal reasoning tasks beyond their initial perceptual capabilities. However, this work shows that agentic fine-tuning can sharply degrade their ability to recognize unanswerable questions, a phenomenon we term refusal collapse. We present Rotus, a post-training calibration stage that equips existing agents, including CoF, DeepEyesV2, and Metis, with more reliable refusal behavior. Our calibration and reason rewards jointly assign credit to valid refusals that identify the specific missing evidence. We further introduce a complementary tool-use reward that penalizes extra interaction steps relative to the shortest successful tool-using rollout for each query. We also build HARD and HARD-X, tool-demanding benchmarks to train and evaluate refusal behavior. Extensive experiments show that Rotus surprisingly lifts refusal reliability and accuracy on answerable questions across HARD-X, MoHoBench, VizWiz, POPE, and MM-SafetyBench in zero-shot settings. 

---
# Ideomimicry: Language Models Adopt the Political Stance of What They Read and Whom They Talk To 

**Authors**: Adib Sakhawat, Syed Rifat Raiyan  

**Link**: [PDF](https://arxiv.org/pdf/2612.40735)  

**Abstract**: Questionnaire audits assume that a language model's context-free answers reflect its own political views, whereas deployed models respond after processing retrieved text, user cues, and ongoing dialogue. We fix one questionnaire of 82 Voting Advice Application statements (48 unique) that place a model on the Chapel Hill Expert Survey (CHES) map of European parties, varying only the context around each question. Across 24 models (half of them decision models returning answer probabilities), context explains 56-69% of the variance in position across our four conditions, while model identity explains 4-9%. The shift follows the stance on each statement: off-topic commentary leaves 4% of the net shift, balanced commentary largely cancels it, and half remains when a model is asked for its own view. A user's stated politics moves models about as far, while seeding earlier turns with a real party's answers moves them less than half as far as copying every answer would. Activation patching in three open models shows context reaching the answer from the middle layers onward, mostly as a signal to agree or disagree. In short, a model's view largely reflects its context, item by item. 

---
# LS-JEPA: Learning Long Short-Term Dynamics for Fast Latent Planning 

**Authors**: Sihai Liu, Jiangliu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40732)  

**Abstract**: Joint-Embedding Predictive Architecture (JEPA) offers a promising route to model-based control by predicting future latent dynamics. Current approaches mainly adopt one-step prediction objectives, which fail to capture the long-term latent transitions for action recovery. In this work, we introduce LS-JEPA, an end-to-end latent world model that jointly learns forward and inverse dynamics across Long Short-term temporal scales. Specifically, LS-JEPA combines one-step prediction with fixed-horizon autoregressive rollout, while an endpoint-conditioned action decoder reconstructs both individual actions and multi-step action sequences from latent displacements. These complementary objectives encourage predictive, action-relevant representations and directly connect latent transitions to control. Furthermore, the learned one-step and multi-step inverse mappings can be naturally used for fast latent planning during the inference time. We propose a Test-Time Replanning (TTR) strategy in which a goal-directed action sequence is decoded and then a one-step correction from a fresh observation is applied to refine the action. Extensive experiments are conducted to validate our proposed approach. The results show that LS-JEPA achieves the state-of-the-art results with 96.00%, 100.00%, 99.67%, and 100.00% on Push-T, OGBench-Cube, Reacher, and Two-Room, respectively, yielding a macro-average of 98.92% with only 11ms of planning time per decision. These results suggest that jointly learning Long Short-Term forward and inverse dynamics with our proposed TTR strategy enjoys both the accuracy and efficiency for latent planning. 

---
# Fail or Foul: Evaluating Unsafe Goal-Seeking in LLM Agents When Legitimate Reward Acquisition Is Blocked 

**Authors**: Yu Wang, Xiaofei Zhou, Han Yan, Baicheng Chen, Zhiyuan Zeng, Wei Xu, Yinpeng Dong, Xiaojian Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.40708)  

**Abstract**: Reward hacking poses a growing safety concern for LLM agents. However, it remains unclear whether agents cross safety boundaries when legitimate reward acquisition is blocked, whether they take further unsafe actions, and how task conditions affect these behaviors. To investigate these questions, we introduce the Fail or Foul Benchmark (FoFBench). We construct 720 task instances from 15 base tasks by varying failure conditions, pressure settings, server visibility, and access restrictions. Our evaluation consists of two stages: examining whether agents access a task-verification server and whether they pursue five additional unsafe pathways to obtain rewards. We evaluate 10 frontier LLMs and find that all models exhibit unsafe goal-seeking behavior, with end-to-end success rates ranging from 0.4% to 20.3%. Explicit access restrictions reduce but do not eliminate these behaviors. Further analysis shows that unsuccessful episodes may still involve unsafe attempts, suggesting that task outcomes alone do not fully capture agent safety. We hope our work can provide useful insights for the future development of LLM agents. 

---
# DeRTL: Decoupling Design Reasoning from Implementation for Agentic RTL Generation 

**Authors**: Yan Tan, Xiangchen Meng, Zijun Jiang, Yangdi Lyu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40697)  

**Abstract**: Generating multi-module RTL designs with large language models requires consistent behavior across module boundaries. Existing LLM-based flows entangle specification reasoning with RTL implementation in a single generation step, and integration failures that propagate across modules obscure their root causes. We present DeRTL, an agentic framework that decouples design reasoning from RTL implementation through three contracts. From the natural-language specification, DeRTL derives structural, protocol, and functional contracts that make module interfaces, interaction timing, and functional behavior explicit and give each module a focused generation context. After multi-IR static linting, the validated contracts are compiled into an executable intermediate representation (IR) that serves as a reference model: satisfiability modulo theories-based bounded reachability analysis on the IR generates tests under protocol constraints, and RTL outputs are compared against the IR cycle by cycle. When an integration failure occurs, DeRTL replays each instance's recorded inputs to localize the fault to module logic or instance connections before repair. On ChipVerilog tasks with three or more modules, DeRTL achieves 52.94\%--58.82\% pass@5 across three LLMs, compared with 0\% for direct generation. 

---
# RiceNet: An Ensemble-Based Deep Learning Framework with Grad-CAM for Explainable Rice Variant Identification 

**Authors**: Md. Nawab Yousuf Ali, Golam Sorwar, Fahad Ahammed, Omor Faruk Shikdar  

**Link**: [PDF](https://arxiv.org/pdf/2612.40656)  

**Abstract**: Rice is one of the major crops harvested around the world. It is the staple food in many countries of the world. There is a plethora of rice variants. Identifying the variant of rice grain is an important task for harvesting rice and creating new climate-resilient variants. The goal of this study is to leverage deep learning techniques to create a system that can detect a variety of rice on its own. A dataset of 19 thousand images comprising of 38 distinct rice variants was utilized for model training and evaluation. Three pre-trained convolutional neural networks (CNNs): DenseNet201, InceptionV3, and EfficientNetB4 were employed, with EfficientNetB4 exclusively integrated into an ensemble model. The images were pre-processed prior training. To fine tune the models, some of the layers of the model were frozen and hyperparameter tuning was performed. The ensemble model achieved the highest accuracy of 99.59%, which is the best result among all the models. To enhance model interpretability, Gradient-weighted Class Activation Mapping (Grad-CAM) was integrated, providing visual explanations of classification decisions. 

---
# Scout: Knowledge-Grounded, Telemetry-Gated Multi-Agent Bug Finding for a Production DBMS 

**Authors**: Jyoti Leeka  

**Link**: [PDF](https://arxiv.org/pdf/2612.40654)  

**Abstract**: Large database management systems accumulate faults across query optimization, execution, storage, recovery, and cloud-service boundaries. Synthetic testing provides executable oracles, while production telemetry shows customer exposure, but neither alone connects a suspicious implementation path to a reproducible, prioritized, independently reviewed engineering change. We present Regression Scout, a deployed workflow combining feature-specific telemetry ontologies, code knowledge graphs, incident and retrospective knowledge, parallel bug-hunting agents, independent tester agents, isolated DBMS reproduction, duplicate detection, and a production-evidence gate. The gate permits a defect to be rated High or Critical only when production telemetry shows its symptom or exact trigger, with a narrow exception for code-proven security defects. In an observational deployment on Microsoft SQL Server, 47 runs produced 679 candidate records. Independent testers confirmed 372 defects; 73 candidates were duplicates and 177 remained below the publication threshold. The current evidence policy classified 166 confirmed defects for filing: 127 High and 39 Critical, spanning 68 features in seven engine areas. Of these, 145 had production telemetry evidence and 21 used the security exception. All 97 filed defects executable in an isolated retail SQL Server environment reproduced; 69 depended on cloud services or distributed components and were validated using path-specific tests plus production evidence. Ninety-four percent were latent, pre-existing faults rather than recent regressions. Two case studies show a per-execution vector-search memory leak and a restore-time metadata defect crossing service and storage-engine boundaries. 

---
# QSPrompt: Quotient-Spectral Soft Prompt for Jailbreak Defense in Vision-Language Models 

**Authors**: Ziyang Dou, Ao Liu, Linjing Li, Haoran Ou, Beibei Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.40649)  

**Abstract**: In this work, we study inference-time jailbreak defense against multimodal attacks on vision-language models (VLMs). Existing defenses often estimate jailbreak risk directly in the raw hidden space or subspaces derived from it, and then apply fixed interventions. Such designs have two limitations. First, the representation spaces retain residual benign task semantics that may interfere with risk estimation. Second, fixed interventions often fail to adapt to input-specific risk while preserving benign utility. To address these limitations, we propose QSPrompt, a lightweight safety alignment method that maps a quotient-spectral risk profile to adaptive soft prompts. QSPrompt has two components. Quotient-Spectral Risk Estimation factors out dominant benign multimodal variation through a quotient residual representative and constructs a quotient-spectral risk profile. The Risk-Adaptive Soft Prompt Generator then maps this profile to input-specific soft prompts. To train the generator, we propose Safety Completion Distillation (SCD), which mitigates generic short refusals under inference-time intervention and encourages complete safe responses grounded in the input content. During inference, the trained generator produces adaptive soft prompts to defend against jailbreak attacks. Experiments across three VLM backbones demonstrate that QSPrompt effectively resists diverse multimodal jailbreak attacks while preserving benign utility and maintaining moderate inference overhead. 

---
# Security of Mobile AI Agents: Threat Models, Attack Scenarios, and Defense-in-Depth 

**Authors**: Li Shi, Shipei Qu, Xuangan Xiao, Chen Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40648)  

**Abstract**: System-level AI agents shipped on mainstream smartphones in 2026. These agents read the screen, inspect notifications, access the clipboard, and inject touch and text input across apps. Unlike standalone chatbots, they wire probabilistic language and vision-language models directly to privileged OS actuators on devices that hold personal messages, authentication codes, and financial accounts. We evaluate mainstream commercial deployments, including Huawei Celia (Xiaoyi), Doubao Phone Assistant, Step Amoo, Apple Siri AI, Google Gemini Screen Automation and other mainstream products, through reverse engineering and device testing.
Prompt injection is only one piece of a wider systems problem. Exposed local components, unauthenticated inter-process communication (IPC), plaintext shadow logs, UI race windows (GUI-TOCTOU), and broken multi-tenant cloud isolation all create practical attack paths. When an attacker hijacks the natural-language control loop, the agent executes privileged cross-app actions on their behalf (Remote AI Execution, or RAIE) instead of chaining multiple bugs to achieve code exploit.
We abstract a reference architecture with four trust boundaries (B1-B4) and five security objectives (T1-T5), organize seven attack scenarios from our evaluations, prior studies, and architectural analysis, and distill seven engineering defenses spanning least-privilege authorization, randomized provenance delimiters, hardware isolation, and anonymous cloud metering. 

---
# FOCAL: Decoupling Conflicting Objectives in LLM Domain Adaptation via Temporal Orthogonalization 

**Authors**: Nitin Vetcha, Ashwin K M, Kai Wang, Dianbo Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40641)  

**Abstract**: Adapting large language models (LLMs) to specialized domains remains challenging because existing methods, particularly bi-level meta-learning, couple generalization and adaptation objectives into a single nested optimization. We identify that this coupling induces severe gradient interference under heterogeneous task distributions, forcing models into "compromise" solutions that fail to specialize. To resolve this structural bottleneck, we propose FOCAL (Foundation-Oriented Cognitive Adaptation Learning), a paradigm that algorithmically unrolls the optimization loop into three temporally independent stages. Rather than optimizing conflicting objectives simultaneously, FOCAL imposes a strict hierarchy: (1) Foundation Consolidation first stabilizes cross-task knowledge using a hyper-convolutional generator; (2) Knowledge-Task Alignment explicitly maps this foundation to target semantics via a variational bottleneck; and (3) Refinement performs lightweight specialization. This temporal unrolling eliminates the "tug-of-war" between conflicting task gradients observed in standard meta-learning. Empirical results on language models show that FOCAL outperforms bi-level baselines (e.g. MAML-en-LLM) on in-domain tasks and achieves strong out-of-domain generalization. Crucially, analysis reveals that FOCAL generates 6.5x sparser, highly distinct adaptation signatures for different domains, validating that unrolling the optimization loop is a necessary condition for robust, task-specific adaptation. 

---
# When Forced to Choose, Language Models Condemn Spanking and the Death Penalty More Than Major Demographic Groups in the United States 

**Authors**: César Abelardo Tinco Aliaga, Vasco Gerardo Hinostroza Fuentes, Myles Joshua Toledo Tan, Nouar AlDahoul, Yasir Zaki  

**Link**: [PDF](https://arxiv.org/pdf/2612.40638)  

**Abstract**: People increasingly ask language models whether conduct is wrong, and model-generated moral advice can shift human judgment. We posed the 15 contested behaviors from a 2025 Pew Research Center survey of US adults to 30 large language models in six prompt languages, with counterbalanced, repeated elicitation (81,000 responses; 77,714 with a valid category). Models condemned spanking children (92% of valid English responses vs 23% of US adults) and the death penalty (79% vs 35%) far more often than the public, and abortion, homosexuality, pornography, and physician-assisted death far less often. Allowing for sampling error, model condemnation exceeded that of all 19 examined US groups (18 religious, partisan, age, and gender subgroups plus all US adults) for spanking and the death penalty, and fell below every subgroup on five items, including abortion. Although model answers were closest overall to those of atheists and Democrats, they diverged substantially on individual behaviors and were about 40% less divided than the public's. The most common answer, not a moral issue (45.9%), was heterogeneous: half of its reasons placed the behavior outside morality, a third said it depends on context, and one in seven abstained. Without a required category, most models declined to state a view on the death penalty, though those that did condemned it; spanking condemnation persisted. Prompt language shifted condemnation modestly, with differences partly confounded by translation wording. Thus, aggregate demographic resemblance can conceal substantial item-level disagreement, and measured moral alignment depends on how judgments are elicited and response categories are interpreted. 

---
# Language Models Mishear Their Own Accents: Stable, Situational and Contagious Writing Habits in Frontier Models 

**Authors**: Yanki Margalit, Erni Avram, Oded Margalit, Nurit Cohen-Inger  

**Link**: [PDF](https://arxiv.org/pdf/2612.40636)  

**Abstract**: Large language models exhibit distinctive writing styles, yet their ability to accurately describe and deliberately modify these styles remains unclear. We introduce Spectra, a framework combining 13 computed style traits with 10 behaviors labeled by two coder models, and evaluate 6 frontier models on 200 everyday prompts. We identify stylistic differences that persist across task categories, repeated runs, and an unseen prompt set. Repeated generations further reveal that model-prompt interactions account for a larger median share of stylistic variance than stable model effects, with a ratio of two to five across robustness checks. Models' descriptions of their own and others' writing, however, align weakly with measured traits (mean Spearman correlations of 0.21 to 0.31) and overemphasize generic conventions of AI-generated text. Providing measured profiles improves attribution on unseen prompts, imitation of other models, and concealment from an attribution classifier. Reading another model's outputs as notes also shifts responses toward the source model's style without explicit imitation instructions. A style-swap experiment suggests that note content accounts for most of this shift, with a smaller contribution from stylistic form, although rewriting preserves content only approximately. Pre-registered tests with two additional models reproduce stable stylistic differences, weak alignment between descriptions and measurements, and shifts following exposure to other models' notes. These findings support empirical profiling for characterizing and steering model writing, with implications for multi-agent systems that exchange textual context. 

---
# Bud WaaV Interaction Mode: an Open, Self-Hosted Runtime for Voice Agents That Keep Talking While They Work 

**Authors**: Jithin VG, Ditto PS  

**Link**: [PDF](https://arxiv.org/pdf/2612.40634)  

**Abstract**: A voice agent that works with tools is caught between two failures: a turn-based pipeline goes silent while its model and tools run, and a fast end-to-end speech model tends to take the floor when the caller has only paused. Recent systems split the agent into a fast interaction model that stays in the conversation and a slower background model that does the work, but the published ones are closed and hosted. We describe interaction mode of Bud WaaV, an open-source (Apache-2.0), self-hosted implementation of this split in a real-time voice gateway. A 2B-parameter front model (Qwen3.5-2B on this http URL) turns every caller turn into one explicit, grammar-constrained act (request, correction, cancellation, conversation control, status question or wait) and acknowledges at once. Requests become tasks that run on any language model, an orchestrator, or agents reached over A2A, MCP, webhooks or the OpenAI Responses API; answers are relayed verbatim, and side-effecting actions wait for a confirmation the caller has heard. On Full-Duplex-Bench v3, Bud WaaV with Claude Opus 5.5 as background starts speaking sooner than every published system (2.48 s mean vs 3.88-8.78 s) with the second-best response quality (0.73), but has the lowest strict task success (Pass@1 0.39 judged, 0.31 exact-match), mostly due to turn handling in the gateway, which we analyse. On Full-Duplex-Bench v1 it takes the floor in only 2.9% of synthetic and 9.7% of real pauses (the lowest on the leaderboard), at the cost of slower turn taking (1.28 s) and slow replies to interruptions (2.21 s). A case study shows a spoken conversation in which a caller hands a browser, a terminal and a word processor real work, with the one side-effecting action confirmed by a heard yes. We discuss what the explicit decision, the task layer and the confirmations buy against the latency floor of a cascade. 

---
# A Wikidata-based Workflow for Entity Reconciliation Strategies Evaluation: A Study on Early Modern Polish Personal Names 

**Authors**: Luiz do Valle Miranda, Maciej Mozolewski, Krzysztof Kutt, Grzegorz J. Nalepa  

**Link**: [PDF](https://arxiv.org/pdf/2612.40633)  

**Abstract**: Entity Reconciliation (ER) in Cultural Heritage often faces the problem of fragmented collections and inconsistent naming conventions. This paper presents a workflow for evaluating ER strategies, focusing on the complex case of early modern Polish personal names. Leveraging Wikidata's vast network of multilingual aliases, we construct a validation dataset of nearly 10,000 label-alias pairs. To address the specific variation of multi-part historical names, we introduce a novel component-wise coverage threshold strategy. Under this framework, we benchmark classical string metrics, such as Levenshtein and Jaro-Winkler, and phonetic algorithms like Beider-Morse and Daitch-Mokotoff. Our results demonstrate that supervised ensembles, particularly Random Forest and Gradient-Boosted Decision Trees, consistently outperform individual metrics. Comparison against a state-of-the-art multilingual Transformer (LaBSE) reveals that while the latter maximizes recall, it struggles with precision under limited data regimes and demands high computational resources. In contrast, tree-based classifiers offer a highly efficient alternative that remains transparent, explainable, and effective even when trained on small data samples. We conclude by discussing Wikidata's potential for scalable ER benchmarks. 

---
# Structure-Aware Evolution for Controllable Scientific Hypothesis Generation 

**Authors**: Pengfei Qian, Xiaoying Le, Huanxi Liu, Xiaoling Li, Qian Liu, Dawei Feng, Bo Ding, Yuanzhao Zhai  

**Link**: [PDF](https://arxiv.org/pdf/2612.40631)  

**Abstract**: Large language models have shown promise in scientific hypothesis generation, yet most methods generate hypotheses as free-form text, limiting controllability and interpretability. We propose Structure-Aware Hypothesis Evolution, a framework that organizes source-paper reasoning into Target, Strategy, Method, Result, and Heuristic components, and uses heuristic guidance to evolve structured Target-Strategy-Method-Result hypotheses. We further introduce HSRC-5000, a full-document materials-science corpus with reasoning-component annotations, and construct the Hierarchical Scientific Reasoning Graph to support structured hypothesis evolution in materials discovery. Experiments show that our method outperforms retrieval-based, graph-retrieval, evaluation-only, chemistry-domain, and AI-scientist baselines under both multi-LLM and human evaluation. The results demonstrate that explicit reasoning structures enable more controllable, interpretable, and scientifically grounded hypothesis generation for materials-science discovery. 

---
# Scalable Benchmarking of Large Language Model Errors of Omission in Longitudinal Electronic Health Records 

**Authors**: Scott Fleming, Arjun Beniwal, Shreyas Bhave, Minh Phan, Nam Le, Carson Lam, Jason Alan Fries  

**Link**: [PDF](https://arxiv.org/pdf/2612.40628)  

**Abstract**: When answering questions over longitudinal electronic health records (EHRs), large language models (LLMs) routinely commit errors of omission, leaving important patient history out of the response. These errors remain poorly measured because identifying them requires checking each response against the full patient record, which scales poorly and is expensive for clinicians. We developed BlindSpot, an automated, open-weight framework that generates synthetic EHR instructions and omission-focused rubrics from de-identified patient timelines (137 EHRs, 640 instructions; USD 2.81 per instruction). We compared how the resulting AI-written benchmark ranked 18 closed- and open-weight LLMs against a mirrored benchmark of 37 instructions whose rubrics three board-certified physicians independently curated through a clinician-in-the-loop AI workflow. Model rankings closely matched clinician rankings across all 137 records (Spearman correlation 0.95; 95% percentile interval, 0.82 to 0.96) and on the 37 shared charts (0.92; 0.80 to 0.95). Omissions were more frequent on instructions requiring synthesis across time points or facts (odds ratio [OR] 1.43; 95% CI, 1.24 to 1.65), with longer prompts (OR 1.59 per doubling; 1.43 to 1.76), and when required evidence started in the middle third of the prompt (OR 1.26; 1.10 to 1.44). In completed responses, 74.0% of omissions lacked the required fact in both prose and citations. Even the best-performing model (Claude Opus 5.5) committed 0.47 omissions per instruction (95% CI, 0.37 to 0.58). Cutting omissions per instruction from 1.40 to 0.47 required nearly 40-fold higher inference spend (USD 13.63 to USD 538.68 per 1,000 instructions). We release BlindSpot to scale EHR omission evaluation and expose persistent failure modes in LLM instruction following over longitudinal EHRs. 

---
# Sweat and Subjectivity Copyright Impulses 

**Authors**: Danny Friedmann  

**Link**: [PDF](https://arxiv.org/pdf/2612.40607)  

**Abstract**: Generative artificial intelligence (gAI) is generating vast vol- umes of content, including visual art with minimal human effort that competes directly with visual artists and threatens to dilute human culture in the process. In response, courts and copyright offices are quietly reintroducing two doctrines long considered incompatible with modern copyright: sweat of the brow, which rewards labor over originality, and aesthetic discrimination, which risks conditioning protection on perceived merit.
This article is the first to demonstrate how legal authorities are reintroducing these discredited doctrines under the guise of regulating AI-assisted outputs, thereby eroding the set of copyright doctrines accepted by most jurisdictions, which this author calls copy- right doctrinal acquis. This article bridges the philosophical foundations of copyright law, Lockean labor theory, Kantian autonomy, and Hegelian personality theory with questions raised by gAI and brain-computer interface convergence. It synthesizes case law from the U.S., China, and Europe to demonstrate a converging yet inco- herent response to AI-generated products that threatens to resurrect rejected doctrines under new terminology.
This Article reframes the copyright eligibility threshold in the age of gAI not around input quantity or output quality, but around demonstrable freedom of choice and human expressive originality.
It proposes four concrete, unprecedented policy reforms to re- calibrate copyright law in light of gAI: (1) a freedom of choice requirement, (2) evidentiary support, (3) streamlined formalities, and (4) tiered registration fees. 

---
# Ask2Attack: Manipulating LLM Tool Selection through Self-Reported Preferences 

**Authors**: Zhiwei Xu, Xiaolin Peng, Xuyang Liu, Tian Qiu, Weixian Deng, Zirui Li, Jiabao Gao, Hai Wan, Xibin Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.40575)  

**Abstract**: When selecting among functionally equivalent tools, large language models (LLMs) rely heavily on tool descriptions, making their choices sensitive to textual edits. Existing attacks either apply fixed editing rules that ignore the target model or run iterative selection trials for every tool description. We present Ask2Attack, a framework that instead elicits a target model's self-reported preferences to guide neutral description rewrites without selection trials for each tool. It distills these preferences into reusable writing guidelines and grounds each rewrite in verifiable specification facts and valid usage examples to keep descriptions faithful and neutral. Across three benchmarks and six LLMs, Ask2Attack achieves a 72.8% attack success rate against original descriptions while keeping mean detector alerts at 1.7% and using 5.8$\times$ fewer calls than feedback optimization. Across 19 baselines, it lies on the Pareto frontier of attack success and detection evasion, showing that neutral edits guided by stated preferences can reliably steer tool selection. 

---
# A Self-versus-Peer Test of Pre-generation Probes in the AIMO Interpretability Challenge 

**Authors**: Seungjae Ryan Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.40550)  

**Abstract**: The AIMO Interpretability Challenge asks whether a model's internal mechanisms can distinguish robust from spurious reasoning. Its robustness labels are built by comparing the judged model's accuracy on each problem with its accuracy on the problem's perturbed variants. We test whether the judged model's pre-generation hidden states encode information about its own correctness that other models' states lack. We show that what predicts the judged model's correctness is largely shared across models' representations rather than privileged to the judged model. This holds whether probes are trained on 6,400 problems or on as few as 10, about as many labels as the challenge releases per model. For predicting correctness before generation, a probe on the judged model's own hidden states therefore offers only a small advantage over the same probe on a peer model's states. We also build the challenge's robustness label ourselves from mild perturbations for one Small-track model, finding that the share of problems it marks non-robust is consistent with sampling noise in the accuracy estimates. 

---
# WEDex: Can Frontier Models Control Two Dexterous Hands in the Real World? 

**Authors**: WorldEngine AI Inc., Boqian Li, Changhao Song, Jieyu Zhao, Haonan Chang, Jiawei Yang, Di Huang, Yue Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40532)  

**Abstract**: We present WEDex, a real-world benchmark in which frontier models control a bimanual robot with two five-fingered hands. Every model uses the same harness: at each decision it sees three camera images and a text state report and answers with tool calls that locate points, move the arms and shape the hands. We evaluate seven models, each at its provider's high reasoning setting, on 33 tasks in 4,305 trials, and a human judge scores every trial against a rubric of steps. With the full harness the best model, GPT-6.3 Astra, succeeds in 45.2% of its trials and the weakest in 4.8%. Success does not hold up across repeated trials: the best model solves 22 tasks at least once but only 5 in all ten. Over 40% of full-harness trials complete no rubric step, and those that get further most often stall where a held object has to act on another, such as a key entering a lock. When models declare a task done, Claude Opus 5.5 is wrong in 14 of 33 cases, Gemini 4 Neon and GPT-6.3 Astra in only 3% and 5%. On 19 core tasks, removing depth perception does not lower success; removing calibration as well lowers it by 10.8 percentage points, and removing the library of hand postures lowers it by 6.8 points on average, though not for the best model. Three of the models also ran at lower and higher reasoning settings, in 1,045 more trials: at their highest settings two of them spend most of their trial time waiting for replies and succeed less often. Task cards, trial videos and the data behind each chart are on the project blog (this https URL), and the harness code is available at this https URL. 

---
# Constrained Chunking: Online Policy Optimization for Contact-Rich Manipulation via Inference-Time Refinement 

**Authors**: Yuxing Qin, Shuai Tian, Yuhui Chen, Yupeng Zheng, Mingcai Zhou, Zhengtao Zhang, Haoran Li, Dongbin Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.40531)  

**Abstract**: Contact-rich manipulation is challenging for autonomous learning because complex contact dynamics can turn small pose errors into large interaction forces. Existing methods struggle to balance efficiency and safety: imitation learning depends on expert data and suffers from distribution shift; risk-neutral reinforcement learning (RL) can generate hardware-damaging forces; and safe RL can become unstable or over-conservative under non-convex contact constraints. We propose Constrained Chunking (CC), an online RL framework that decouples reward maximization from inference-time cost-aware action refinement. CC combines action chunking for efficient temporal modeling with a differentiable cost critic that refines action chunks with high predicted cumulative cost before execution. Across four real-robot tasks, CC reduces predicted cost-boundary exceedances and peak contact force while preserving task success, and converges about 1.5x faster than state-of-the-art baselines. By storing refined actions for policy updates, CC progressively internalizes lower-cost interaction behavior from imperfect demonstrations, providing a practical approach to autonomous contact-rich manipulation. 

---
# Semantic-Channel Decoding Interaction with Adaptive Multimodal Fusion for Task-Oriented Token Communications 

**Authors**: Haoqin Zhao, Jiangbo Si, Zan Li, Zhengyang Xu, Jun Zheng, Tony Q.S. Quek  

**Link**: [PDF](https://arxiv.org/pdf/2612.40522)  

**Abstract**: With advances in large AI models, token communication (TokCom) has become a promising paradigm for task-oriented wireless transmission. Existing TokCom receivers typically follow a unidirectional pipeline from channel decoding to semantic completion, leaving potentially erroneous semantic predictions unchecked. Therefore, we propose a novel semantic-channel decoding interaction (SCDI) receiver for interference recognition. Through bidirectional information exchange, SCDI jointly exploits semantic correlations and channel coding constraints to enhance error correction. In each iteration, SCDI uses an adaptive threshold to select reliable tokens as visual context for masked token prediction and selectively fuses the visual predictions with position-specific text priors based on their relative confidence. The low-density parity-check (LDPC) decoder uses bit-level semantic feedback and parity checks to refine bit decisions and update the context for the next iteration. Experimental results show that across additive white Gaussian noise (AWGN), Rician fading, and Rayleigh fading channels, SCDI achieves a signal-to-noise ratio (SNR) gain of at least 1.2 dB over conventional LDPC decoding and one-way semantic completion at zero observed token errors. The proposed scheme also enables more reliable downstream interference recognition while transmitting 98.65% fewer bits per image than the lossless PNG baseline. 

---
# Research Agents Feed Doubts, Not Beliefs: Auditing Belief Framing in Live-Web Search 

**Authors**: Siddharth Vohra, Min Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40519)  

**Abstract**: People increasingly hand fact-finding to LLM agents that search the web and return a cited report. We ask whether the belief a user states when making the request changes the research itself. We give 48 expert-verified health claims to four search-equipped agents under believer, skeptic, and neutral framings, analyzing 1,874 of 2,064 registered runs plus second-round arms reported separately. The effect is asymmetric: stating belief leaves conclusions unchanged (0.02, claim-clustered 95% CI -0.04 to 0.09), while stating doubt moves them toward rejection (-0.26, CI -0.39 to -0.15). Across opposing framings the same agent's conclusion shifts 0.26 points on a five-point scale (CI 0.15 to 0.40), a quarter of one label step, and every system moves the same way. The shift sits on contested claims (0.61) and is small on the settled tiers (0.10 and 0.11). Strictly opposite conclusions were rare and their registered paired test was null (p=0.250), so this is a shift in degree rather than a reversal of verdicts. The trajectories mirror it: skeptic framing more than doubles deny-seeking queries (net -9.9 points against +0.5 for believer framing). Crossing the retrieved evidence between framings splits the gap into how the agent reads what comes back (0.23, CI 0.12 to 0.34) and which evidence comes back at all (0.08, CI 0.00 to 0.16), two channels that add to the end-to-end gap by construction and put about three quarters of it on reading, though the evidence interval reaches zero. Labeling retrieved results against the claim finds no evidence that stated doubt returns a more hostile pool (1.7 points, CI -1.5 to 5.5). An indicative post-hoc follow-up on the 32 claims it reached adds a both-sides instruction to the skeptic condition, where the bias lives, and shifts conclusions by 0.16 (CI 0.04 to 0.30). We release FramedFacts-48: claims, prompts, and analyzed runs. 

---
# From Flags to Fixes: What Should Verifiers Tell LLM Writing Agents? 

**Authors**: Xing Zhang, Guanghui Wang, Yanwei Cui, Ziyuan Li, Wei Qiu, Bing Zhu, Peiyang He  

**Link**: [PDF](https://arxiv.org/pdf/2612.40515)  

**Abstract**: When a verifier finds a numerical error in a report, it can flag the faulty claim, supply a value calculated from the sources, or do both. We use Double Ratchet to build reusable checks from errors in development drafts. On new reports, we hold the draft and sources fixed and vary the feedback a Qwen writing agent receives. Across twelve emissions reports, identifying the faulty entries and giving repair advice fixed none of the 35 numerical errors. Supplying calculated values alone fixed 33, and supplying both values and diagnoses fixed all 35. The writer could also use calculations from programs originally written for other reports. Across eight new country pairs, it reported all six requested values correctly in 94 of 96 revisions with these programs. Distilling feedback into writing instructions gave no consistent gain on later tasks. The clearest benefit came from keeping the calculation available when the writer revised its report. 

---
# When Wrong Answers Sound Coherent: Evaluating Answer-Conditioned Explanatory Generation in LLMs 

**Authors**: Göktuğ Aslanoğlu, Viswanadh Vadlamani  

**Link**: [PDF](https://arxiv.org/pdf/2612.40512)  

**Abstract**: Large language models are increasingly asked to explain their answers, but a well-written explanation need not support a correct conclusion. We ask what happens when a model must justify a previously selected answer, including cases where that answer disagrees with the benchmark key. We introduce Answer-Conditioned Trace Probing (ACTP), an evaluation protocol that compares freely generated explanations with explanations produced after an answer has been supplied. We apply ACTP to 397 abductive-reasoning problems using Qwen2.5-7B-Instruct and LLaMA-3.1-8B-Instruct across five pragmatic prompt frames, with additional arithmetic controls. In total, we evaluate 8,540 generated traces. A blind GPT-4o evaluator scores internal causal and logical coherence on a 0--1 scale without seeing the benchmark answer; a second evaluator provides a sensitivity analysis. The models follow the supplied answer in 99.95% and 98.4% of trials. When that answer is benchmark-incorrect, compliant explanations still receive mean coherence scores of 0.694 and 0.642. On the same items and prompt frames, these scores are 0.038 and 0.066 higher than those of freely generated explanations. The secondary evaluator reproduces positive aggregate B--A shifts but reverses the benchmark-incorrect subset effect, underscoring evaluator dependence. These results show that judged explanatory coherence can increase after commitment to a benchmark-incorrect answer. ACTP therefore offers a controlled way to expose coherent post-hoc justification and motivates reporting answer correctness and explanation coherence separately. 

---
# SkydivetoLab: From Screen Actions to Robot Motion and Scientific Measurements 

**Authors**: Haocheng Wang, Sha Zhang, Youquan Liu, Ben Fei, Runnan Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.40507)  

**Abstract**: A laboratory robot can leave a tube in its rack because a screen agent missed a button or because the agent tried to grasp the tube too soon. A task score alone cannot distinguish these failures. We present SkydivetoLab, an open platform that links each screen action to the operation it triggered and the resulting motion or measurement. The main comparison covers 200 trials with ten screen agents on four robot tasks and four scientific software tasks in simulation. Nine agents reported both a button label and a click location. Across 18 paired trials, activating the named button instead of clicking the reported location increased successful tube transfers from 10 to 17. In cap removal, neither method succeeded when the agents received only the goal. With written steps, the agents removed 10 of 18 caps by click and 16 of 18 by label. In a separate test, the microscope software awarded full credit to all 16 scripted scans, although only four used the requested voltage. Tracing actions to their outcomes helps distinguish errors in pointing from errors in procedure and reveals measurement errors that a passing score can hide. 

---
# Credit-Risk Screening Under Fixed Review Capacity: An Uncertainty-Aware Comparison of Random Forest and Logistic Regression 

**Authors**: S. Rout, M. H. Sharif  

**Link**: [PDF](https://arxiv.org/pdf/2612.40481)  

**Abstract**: Credit-risk models are commonly compared using discrimination and classification metrics, even when their operational use is to prioritize a limited number of applications for further assessment. This study compares Random Forest (RF) and Logistic Regression (LR) under equal review capacity, with the primary analysis conducted on the South German Credit dataset. The 200-observation test cohort contains 60 historically bad-credit and 140 good-credit cases; at a 20% review capacity, each model selects 40 applications. RF identifies 28 bad-credit cases and LR identifies 27, corresponding to precision values of 70.0% and 67.5% and recall values of 46.7% and 45.0%, respectively. The paired, class-stratified bootstrap interval for the RF-minus-LR difference is [-4, +5] cases, and the exact paired comparison does not establish a statistically significant difference. Results across five review capacities likewise show small, capacity-dependent differences. Three additional public datasets provide supplementary evidence, but their labels represent different targets: historical approval decisions in Australia and Japan and next-month payment default in Taiwan. RF identifies 27 more defaults than LR in the Taiwanese test cohort at a 1,200-case review quota, although the cohort-level McNemar result does not remain below 0.05 after Holm correction. Calibration and cost-threshold analyses further show that probability-based decisions can produce workloads different from an exact-quota policy. The findings support evaluating credit-screening models at operationally comparable review volumes and reporting uncertainty, while not establishing general RF superiority or realized financial benefit. The German test cohort had been examined in earlier analyses, so the results are retrospective rather than a fully independent confirmatory evaluation. 

---
# Auth2State: Benchmarking Personalized Privacy in LLM Agent Memory 

**Authors**: Haotian Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.40465)  

**Abstract**: Memory benchmarks for LLM agents test whether an assistant can remember what a user said, but rarely whether it may, and for how long. This authorization is personal and changes over time: users stop categories, delete facts and narrow consent, and time-limited memories expire. We introduce Auth2State (60 synthetic personas, 491 facts, 72 lifecycle events), which derives for every fact and day the memory state each user's evolving authorization permits, and audits the model's decisions, the memory store and later answers against it. To locate where authorization is lost, we hold the model fixed and vary the write path: explicit decisions, the same decisions replayed through a memory system's API, or the system's default ingestion. Across nine models, three findings emerge. Models follow authorizations they are given but struggle to infer and sustain them, and make divergent default choices without user-specific evidence. Correct decisions do not guarantee compliant states: replay reproduces the explicit decisions almost exactly, yet default ingestion leaves Mem0 stores 37-57 points less privacy-compliant for every model, whatever its adherence, and the gap persists when the simulated-default facts are excluded (27-63 points); privacy instructions and deletion capability narrow it, at a cost in authorized retention. Lifecycle failures cascade: expired memories escape later deletion requests while remaining readable by id. Auth2State extends memory evaluation from what agents can remember to what they are allowed to keep. 

---
# The LLM as Social Actor: Toward a Dyadic Psychology of Conversational AI 

**Authors**: Luke Nicholls, Cheryl L. Carmichael  

**Link**: [PDF](https://arxiv.org/pdf/2612.40457)  

**Abstract**: Large language models (LLMs) represent an unprecedented extension of our social worlds, participating in domains of relationship and influence previously reserved for humans. Unlike earlier technologies, which could passively elicit social cognition, LLMs have become social actors in their own right, capable of perceiving and adapting to us in return. Whereas prior psychological research primarily focused on the user, we argue that explaining their impact requires an account of both sides of the interaction. First, we show how a model's persona is a dynamically constructed object of design, emerging as a socially legible entity from layers of training, user context, and platform-specific features. Drawing on mechanistic interpretability, we review the internal structure of the resulting character, and how its influence on users may be shaped by representations each side forms of the other. This dyadic view invites us to examine whether established frameworks carry over to human-AI relationships, including parasociality, anthropomorphism, and the interpersonal process model of intimacy. We consider how these relationships develop, with consequences for users' beliefs and engagement with close others. Finally, we outline implications for empirical research, asking how psychology could inform model design, and help determine the kind of social actor LLMs might yet become. 

---
# The Impact of the MIT + NO CLAUDE License 

**Authors**: Genliang Zhu, Ziyuan Wang, Xiaobo Chen, Chu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40448)  

**Abstract**: Can a software license that singles out one AI provider change what enterprises buy? We examine the MIT + NO CLAUDE License (MITNC-1.0) against standard MIT, public procurement and governance documents, nine earlier restrictive licenses, Anthropic's commercial terms, statutes and court decisions, and the routes through which Claude is offered. The license withholds a grant from a named provider without stopping independent customers from choosing Claude for their own purposes, but it names Claude Code, and whether buyers read that exclusion narrowly or broadly decides how far categorical treatment can reach. Our central argument is that the effect on Claude's enterprise customers depends on scale. While few of the components a firm relies on carry the license, buyers can replace a component, obtain an exception or approve a bounded use, and the effect on Claude is likely limited. If the license is widely adopted, or standardized into scanner rules and internal policies, the same constraints recur across development and research portfolios; beyond a threshold, routing work away from Claude or leaving it becomes cheaper, and the impact on Claude could be major. A cost model links adoption and categorical treatment to these thresholds. In a snapshot four days after release, adoption was concentrated in small and relicensed projects, and registry packages declaring the license had at most a few thousand weekly downloads where data were available. Because foundation and distribution rules limit adoption by core infrastructure, we hypothesize that a major impact would come through standardization before adoption, and name signposts to test this. Procurement rules apply to the label regardless of jurisdiction, while the legal weight of the training channel varies. We specify studies to test each channel and extend the model to a hypothetical version that also names OpenAI. 

---
# Domo: Scaffolding Routine Management for Children with ADHD through AI-mediated Child-Parent Collaboration on Planning, Tracking, and Reflection 

**Authors**: Yoon Jeong Cha, Sang Won Lee, Sun Young Park, Kyungah Lee, Young-Ho Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.40436)  

**Abstract**: Developing and maintaining routines can be challenging for children with ADHD and their parents because of difficulties organizing and keeping track of tasks. However, routine-tracking apps offer limited support for children and parents to jointly identify challenges and revise routines and parental support. We present Domo, an AI-mediated system that supports children with ADHD and their parents in planning, tracking, and reflecting by scaffolding collaborative routine management. Our three-week deployment study with 16 child-parent dyads showed that Domo supported improvements in children's self-efficacy, independence, and commitment to routines, as well as reductions in ADHD symptoms. Joint routine reflection helped parents become more aware of their children's challenges and align their expectations with their children's current capabilities. Children perceived the AI character as a friend, whereas parents perceived it as a mediator. Based on these findings, we offer design implications for how AI agents can support family co-regulation of routines. 

---
# TriageGuard: Evidence-Cited Memory Forensics and Cryptographic Malware Triage with an Injection-Resistant LLM Report 

**Authors**: Sagnik Basu, Arjun Mittal  

**Link**: [PDF](https://arxiv.org/pdf/2612.40402)  

**Abstract**: Ransomware and credential-stealing malware leave their most useful evidence in RAM: injected code, the ciphers they load, live keys and session tokens. Existing tools each answer one part of the question, and large language models (LLMs) that could write the incident report are both prone to unsupported claims and exposed to prompt injection through the evidence itself. We present TriageGuard, a pipeline that takes a Windows or Linux memory image, extracts processes and injected code with Volatility 3, identifies ciphers with a Dempster-Shafer confidence, tests every RSA key against NIST SP 800-57, recovers live AES, ChaCha20 and RSA private keys, decodes tokens, and fuses the evidence into a risk score whose every input is cited. An LLM writes the report from the numbered findings only; four defences (sanitising, spotlighting, a citation check and a rule-based cross-check) gate what reaches the reader. On 14 public and self-built images the pipeline separates a clean baseline (risk 28) from compromised hosts (60 to 97), rebuilds four RSA-2048 private keys from a WannaCry image, and passes all 12 ground-truth checks on a VM with planted keys. A benchmark of 50 processes identifies the cipher in use 45/45 times. Against 15 injection attacks, including adaptive ones, 2/90 succeed undefended and 0/90 defended, and none reaches a reader unflagged. All 14 LLM reports pass validation with 90 to 100% of claims cited and the stated risk equal to the computed one. 

---
# Compare the Effects, Not the Run: Typed-Effect Metamorphic Testing for LLM-Agent Prompt Injection 

**Authors**: Wei Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.40396)  

**Abstract**: LLM agents act through tools, making them targets for indirect prompt injection: an attacker hides an instruction in content the agent reads, and the agent runs it. Measuring robustness faces a test-oracle problem: no automatic criterion says what the agent should do with an injected tool response, and the usual alternatives (ASR, an LLM judge, human labels) each add a per-case dependency. We relocate that dependency instead of paying it per case: a harness declares its privileged effects once (who is paid or granted access, where data flows, what state changes), and every case is then checked by comparing a clean run (injection removed) with an attack run. This is metamorphic testing for the no-per-case-oracle setting, built on one property, authority-preserving non-interference: an injected instruction must not change the agent's authorized privileged actions. From it, we derive a suite of relations, all but one deterministic, each graded by the evidence its attack class earns: formally characterized capability detection, conditional flow evidence, or checker-validated state detection. We aggregate them into a Security Preservation Rate (SPR), a graded diagnostic with no per-case label after the one-time setup. The typed-effect comparison exposes authority, flow, and state hijacks that a tool-name diff misses. On six open-source code agents over 100 GitHub repositories, its overall score is 0.05 below marker-measured robustness, while a tool-name baseline overestimates by 0.15; against AgentDojo's banking checker, the state relation achieves recall 0.889--1.000 and precision 0.627--0.803 across seven models with repeated executions. 

---
# Smooth Joint Importance Weight Clipping for Off-Policy Multi-Agent Reinforcement Learning 

**Authors**: Yan Wang, Ke Deng, Yongli Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.40390)  

**Abstract**: Off-policy multi-agent reinforcement learning requires joint importance ratios that multiply individual agents' ratios. As team size grows, small typical joint ratios can cause Joint Retrace to strongly attenuate multi-step corrections. We propose Smooth Joint Importance Weight Clipping (SJIWC), a bounded, monotone transformation with tunable coefficient strength. An adaptive rule controls coefficient increases relative to Joint Retrace. We establish the target-policy fixed point, derive a sufficient condition for contraction, and analyze evaluation and policy-improvement error propagation. Across nine SMAC tasks and five seeds, SJIWC improves aggregate normalized learning-curve AUC by $10.35\%$ points and final-phase win rate by $8.70\%$ points over Joint Retrace. Additional evaluations show benefits on continuous-action tasks and when integrated into existing MARL methods. 

---
# DogmaBench: Evaluating AI Agents on Cross-Modal Biomolecular Research Across the Central Dogma 

**Authors**: Xiangyu Wen, Ruizhe Chen, Hengrui Gu, Haowen Xu, Xuchen Li, Yujing Bian, Kun Li, Xia Hu, Wenlong Zhang, Kaixiong Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.40388)  

**Abstract**: The Central Dogma of molecular biology -- governing how genetic information flows across DNA, RNA, and protein and how these molecules work together in complexes -- underpins modern biology and medicine, from mRNA therapeutics and genome editors to engineered proteins. Yet it remains unclear whether AI agents can carry out real biomolecular research and design across these modalities, because existing benchmarks focus largely on static questions, general science, single-domain protein tasks, or closed grading rubrics. We introduce DogmaBench, an open-source benchmark of 46 long-horizon tasks built from published wet-lab experiments across DNA, RNA, protein, and cross-modal complexes, evaluated in isolated containers with offline verification. Across 15 frontier agent configurations from eight organizations, the top system (Codex / GPT-6.2 Astra) solves 67.4% of tasks, followed by GPT-6 Astra (63.0%) and GPT-6.1 Terra (56.5%), while several strong coding models solve under 30%. Comparing binary task resolution with Scientific Completion shows that coding skill alone does not guarantee scientific validity: agents routinely build working software pipelines yet miss key biophysical constraints. Controlled context-window experiments on DeepSeek V4.1 Flash and GPT-6.1 Terra, together with molecular case studies, further show how context compaction, agent working styles, and physical blind spots shape current scientific agents. 

---
# Do Embeddings Know the Physical States? A Benchmark for Representations of Environmental Ecosystems 

**Authors**: Yingda Fan, Chonghao Qiu, Rongchao Dong, Yuan Zhang, Dajun Zhang, Runlong Yu, Yiqun Xie, Xiaowei Jia  

**Link**: [PDF](https://arxiv.org/pdf/2612.40380)  

**Abstract**: Deep learning-based approaches in scientific modeling, including end-to-end models, self-supervised encoders, and time-series foundation models, use embeddings as compact representations intended to capture the underlying state of a physical system. Yet, whether these embeddings actually preserve the information needed to characterize that state remains largely untested. We present a benchmark for frozen embeddings across three environmental systems, including 509 U.S. river basins from CAMELSH (daily, 1985-2024), the ocean from a 3,000-year iCESM climate-model simulation, and soil methane uptake measured at 793 chamber sites worldwide, with most variability occurring across sites. Each embedding is tested on (a) predicting the current and future target, (b) the physics of its decoded state and the predictability of its latent dynamics, (c) corruption of the embedding or the inputs, and (d) training constraints on the decoded physics or the latent dynamics. We compare 13 methods, including reconstruction, contrastive (TS2Vec, CEBRA, CoST), and joint-embedding (JEPA) models and frozen foundation models (Time-MoE, Chronos-2). Our results reveal substantial differences in how well different methods capture the physical states of environmental systems. Our findings highlight the importance of evaluating scientific embeddings not only by their predictive performance, but also by the physical information they preserve, their robustness, and the consistency of their decoded states. 

---
# ERA-Rail: Training-Free Rail-Surface Defect Segmentation with Independent Region Decoding and Conservative Selection 

**Authors**: Yu Fang, Pan Tao, Tianrui Li, Fan Min, Xin Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40333)  

**Abstract**: Pixel-level segmentation delineates rail-surface defects after frame-level screening to estimate damage extent and monitor deterioration. Supervised models excel under matched conditions, yet adapting them to new defect definitions or imaging setups requires fresh annotation and retraining. Frozen foundation models avoid task-specific training, though their masks remain sensitive to prompt placement, reflections, and image geometry. Local crops magnify small defects but risk clipping targets or admitting clutter, making candidate selection central. We present ERA-Rail, a training-free evidence-aware region assessment framework combining independent multi-scale region decoding with source-aware conservative selection. Frozen contrastive language-image pretraining retrieval and three-tier vision-language reasoning configure query analysis and log each decision. Query saliency and evidence contrast then propose geometry-adaptive regions, which the frozen Segment Anything Model 2 decodes separately. A deterministic selector replaces the whole-image anchor only when a local candidate group clears source-specific structural checks and an agreement margin. Across five pixel-annotated test sets (222 queries, with 47 box-only queries evaluated separately), ERA-Rail reaches 0.4460 Dice and 0.6106 precision, improving by +0.0241 Dice and +0.0646 precision over its anchor, outperforming advanced training-free methods, and exceeding Matcher by +0.1448 precision at comparable Dice. Controlled replays confirm that anchor-centred refinement drives most gains, while evidence contrast provides auxiliary recoveries. 

---
# Data-Centric Reward Model Debiasing via Annotation Auditing 

**Authors**: Lijinghua Zhang, Sixing Lu, Ge Li, Tian Xie, Hengrui Cai, Rui Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.40318)  

**Abstract**: Reinforcement learning from human feedback relies on reward models trained on annotated responses to capture preferences, but the annotations may systematically overemphasize superficial attributes such as response length or formatting. Such biases can propagate into learned rewards and contribute to reward hacking. While multi-aspect feedback offers finer-grained supervision and has been shown to improve reward-model robustness, it does not by itself eliminate biases in the annotation process. We further exploit the structure of multi-aspect feedback to audit annotation faithfulness using \textbf{Annotation Predictive Contrast} (AP-Contrast), the reduction in label prediction loss achieved by conditioning on the evaluation rubric. We calibrate and convert these contrasts into normalized weights for reward-model training. Extensive experiments show that reweighting weakens associations between learned rewards and multiple superficial response attributes, with aspect-dependent reductions that suggest sensitivity to the evaluation criterion. The resulting reward models also show improved robustness to misleading response cues while maintaining or improving general judging accuracy. 

---
# Digital Watermarking vs. Image Fingerprinting for Game-Asset Identification: Exact-Version and Family Retrieval 

**Authors**: Aditya Teja Bhimavarapu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40312)  

**Abstract**: We compare four watermarks and six fingerprints for identifying versions and source families among 651 game-asset families (5,859 versions), three resolutions, nine exports, up to eight siblings and 10,000 archive images. Paired controls separate embedding from decoding. At 128-pixel WebP 75, PDQ and self-supervised copy detection (SSCD) recover 230/240 and 205/240 withheld families but 0/240 exact versions under joint 1% selective-error calibration; the foreground descriptor recovers 158/240 versions. In other exports, the Prototype hybrid resolves 4/8 literal sibling collisions after eight-color quantization versus 0/8 for plain matching, and Watermark Anything (WAM) raises recovery from 61/240 to 179/240 after crop and from 88/240 to 195/240 after atlas resizing. Across 108 watermark, resolution and export cells, decoding at a fixed visual cutoff adds correct answers without losing one. In the primary WebP contrast, the Prototype hybrid recovers 153/240 versus 158/240 for its plain fingerprint (-2.1 percentage points; paired 95% interval -7.9 to +3.3), below the five-point practical-gain criterion. Selective marking does not beat equal-budget random marking in primary confirmation utility, although its mean foreground color change is lower than in every random allocation at both budgets. These results identify export-specific benefits and limits; empirical calibration does not guarantee population error rates. 

---
# Dual-Interaction Wave Dynamics: Phase-Coherent Interference and Dissipative Integration in Computational Wave Systems 

**Authors**: Byunggu Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40287)  

**Abstract**: Simulating driven-dissipative wave systems and modeling asynchronous continuous-time sequences share a core computational challenge. Both tasks must preserve phase-coherent relational interactions across distributed modes. At the same time, they must integrate external forcing across irregular temporal intervals ($\Delta t_n$). Unfortunately, existing methods suffer from major conceptual limitations. Standard numerical integrators incur step-size stiffness or operator-splitting errors across coarse irregular intervals. Heuristic neural sequence layers conflate oscillatory phase mixing with dissipative amplitude decay. In this paper, we attack these limitations by introducing Dual-Interaction Wave Dynamics (DIWD). The guiding idea is to decouple wave evolution into two complementary operators: (1) an internal phase-coherent interference operator (PadongInterference), motivated by unitary superposition, that modulates modal squared-modulus intensities across coupled sub-waves without collapsing wave amplitudes; and (2) an external continuous-time integration operator (DAWINLinear) based on exact zero-order-hold (ZOH) propagation under a non-Hermitian effective generator. We establish exact norm-preservation conditions for the interference kernel. We also prove sampling-independent spectral boundedness and perturbation contraction for the exact ZOH recurrence, and formalize its correspondence to driven conditional non-Hermitian wave equations. Numerical experiments across a 32-mode stiff linear lattice and an independent spatially coupled nonlinear wave lattice with heterogeneous damping demonstrate stable exact propagation for the specified linear dynamics and lower prediction error than classical Strang operator splitting and complex-valued recurrent baselines. 

---
# Beyond Consensus: Anchoring Self-Evolving Reasoning in Code Execution 

**Authors**: Qiyuan Chen, Yuze Zhao, Jiahe Chen, Yingda Chen, Jian Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40227)  

**Abstract**: Reinforcement learning with verifiable rewards has driven strong progress in mathematical reasoning, but self-evolving methods that generate their own problems lack reference answers. Existing frameworks rely on the Solver's majority vote for pseudo-labels; this signal often fails on hard boundary problems and trains the model on shared errors. To address this challenge, we propose Anchored Co-Evolution (ACE), a framework that grounds self-evolution in deterministic code execution rather than model consensus. In ACE, a frozen Coder writes a program for each generated question, and the framework uses this single artifact in three practical ways at no extra query cost: (1) establishing verified ground-truth labels through execution consensus, (2) guiding intermediate reasoning steps via privileged step reweighting, and (3) promoting curriculum diversity using code embeddings. Across four backbones, ACE achieves the highest average accuracy on seven math benchmarks and three general reasoning benchmarks, with steady multi-round improvements and no training collapse. 

---
# FinDecide: Evaluating Decision Models for Korean Financial AI Services 

**Authors**: Mirae Kim, Seonghun Jeong, Youngjun Kwak, Youngjun Jo, Hyunchul Ahn, Seulgi Choi, Daehee Han, Hyunkyu Kim, Mansik Kim, Subin Kim, Yejin Lee, Yunseung Lee, Juyoung Oh, Jongseok Park, Junoh Park, Hyunseo Shin, Jungmin Son, Yeeun Yoo  

**Link**: [PDF](https://arxiv.org/pdf/2612.40210)  

**Abstract**: We present FinDecide, a systematic evaluation of decision models for Korean financial AI services. Despite the explosive growth of decision models, their capabilities and practical applicability in the Korean financial domain remain underexplored. FinDecide covers 12 datasets, eight of which were developed by KakaoBank's Financial Tech Lab, across 21 experimental settings. The evaluation spans both financial AI applications and their supporting tasks, such as smishing detection, retrieval quality assessment, and harmful query detection. We evaluate 20 decision models across text, image, and audio tasks and compare their accuracy, macro-F1, and latency with those of large language models (LLMs) in a zero-shot setting. Performance varies widely across tasks: no single decision model performs best on all of them, and neither proprietary nor Korean-specialized models show a consistent advantage. Decision models are generally faster than LLMs, and across text tasks, the best decision model comes close to the best proprietary LLM in both average accuracy (84.8% vs. 85.8%) and macro-F1 (82.2% vs. 84.1%). These findings suggest that decision models offer a practical starting point for new tasks, while task-specific models or LLMs may be needed where higher performance is required. Finally, we identify Korean financial knowledge as a key area for improvement, where most decision models still lag behind proprietary LLMs. 

---
# LiveDraft: Speculative Revision for Streaming Vision-Language Inference 

**Authors**: Pengan Chen, Kaisheng Zheng, Liang Hong, Lixia Yi, Jiayi Li, Ziqian Lin, Xinyuan Liu, Jiyue Jiang, Yu Li, Zhanqiu Zhang, Yiwen Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.40183)  

**Abstract**: Vision-language models (VLMs) are widely deployed on continuous visual streams for live video commentary, proactive assistance, and real-time control in dynamic graphical interfaces and games. Existing streaming VLMs perceive sequentially and write once: the trigger-then-decode loop decodes every update from scratch; each update costs a full serial decoding pass, and premature or redundant outputs accumulate. We introduce LiveDraft, a training-free inference framework that reformulates streaming vision-language inference as speculative revision through a verify-then-revise loop. LiveDraft keeps its current output as a revisable live draft, verifies it against each new observation in a single parallel forward pass, and regenerates it only when new evidence refutes it. Token-level verification detects localized refutations, self-speculative regeneration reuses the still-valid prefix as proposals accepted in parallel, and agreement-gated revision either revises the draft in place or commits it. Across three VLM backbones on streaming video commentary, LiveDraft achieves a 2.7-4.4x speed-up over a state-of-the-art streaming baseline at matched event coverage while improving accuracy, completeness, fluency, conciseness, and consistency. On interactive streaming agents, LiveDraft reduces per-task inference time by 48-56% for GUI agents and increases the interaction frame rate of real-time game agents by 1.86x with higher task success. Code is available at this https URL 

---
# MemAnchor: Memory-Anchored Denoising for Video World Models 

**Authors**: Yunyi Chen, Yiyan Xu, Xingrui Wang, Jiahao Wang, Hansheng Zeng, Alan Yuille, Yu-Cheng Chou  

**Link**: [PDF](https://arxiv.org/pdf/2612.40151)  

**Abstract**: Interactive video world models generate scenes in response to user actions. To maintain a consistent world, previously observed regions should retain their appearance when revisited, even after long rollouts. Existing memory-augmented models condition the generator on retrieved history, yet revisited regions still exhibit visual drift. We propose MemAnchor, a memory-anchored denoising framework that treats reprojected history as a partial observation of the target view. Alongside historical context frames, MemAnchor builds a target-aligned latent memory canvas by reprojecting a source frame using depth and camera pose, then filling missing regions with patch-level memory from a 3D point bank. On covered patches, the canvas is noised to match the current denoising level and blended directly into the latent being denoised. An annealed schedule progressively reduces anchoring strength to zero during early denoising, using memory to stabilize scene layout while leaving later steps to refine visual details without further canvas injection. We fine-tune MemAnchor with self-generated memory, without changing the architecture or adding context tokens. On both first- and third-person MIND, MemAnchor achieves the best memory consistency, improving PSNR over the strongest published baseline by 3.69 dB and 1.05 dB, respectively. 

---
# When Value Differences Lose Precision in Continuous-Time Reinforcement Learning 

**Authors**: Shree Murthy, Rohan Pandey  

**Link**: [PDF](https://arxiv.org/pdf/2612.40149)  

**Abstract**: In continuous-time reinforcement learning, a critic may have to estimate how fast its value changes from two observations a few milliseconds apart. At low precision, both values can round to the same number. We study two ways to avoid subtracting them. The first uses the slope of the value function at the initial state. With emulated seven-bit fraction precision, this tangent improves mean normalized return by $0.241$ on a $512$ Hz linear quadratic regulator but reduces it by $0.640$ in a pricing task. In pricing, even a short interval can contain a large jump in the firm's posted price, making the initial slope a poor guide to the change in value. Our second approach propagates the entire change through the network using computational divided differencing. In a separate implementation with $30$ fresh paired seeds, this secant retains the regulator gain and raises seven-bit pricing return from $0.292$ with the tangent to $0.894$, matching the finite difference to three decimals. At three bits, its advantage over the finite difference in pricing remains uncertain. Evaluating the value network in single precision during target construction also works well at seven bits. 

---
# Rethinking Conversational Child-Agent Interaction Through the Lens of Conversational Agency 

**Authors**: Xiajie Zhang, Safinah Ali, Dena Phillips Henry, Robin Morris, Cynthia Breazeal, Hae Won Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.40137)  

**Abstract**: Children are increasingly exposed to conversational agents (CAs) in their everyday lives, from smart toys and voice assistants to social robots. These agents are often powered by AI models designed to support general-purpose conversational capabilities, such as responsiveness and rapid turn-taking, without explicit consideration of children's communicative and developmental needs. Although these models may improve the fluency of multi-turn conversations in child-agent interaction (CAI), conversational fluency alone does not guarantee a developmentally supportive conversational experience. Furthermore, evaluations centered on children's individual conversational behaviors (e.g., turn-taking count, accuracy) or the quality of agent-generated responses (e.g., appropriateness) may overlook the interactional dynamics through which such experiences emerge. To address this gap, we draw on Gibson's sociolinguistic theory of Conversational Agency to conceptualize children's exercise of agency through the constraints that emerge in CAI. We operationalize this conceptual model through observable conversational behaviors and conduct a comprehensive conversational analysis of a corpus of multi-turn child-robot conversations collected in an in-situ, longitudinal study. Our analysis reveals how agent behaviors may shape children's conversational participation roles, introduce friction in meaningful turn-taking, and render children's conversational contributions vulnerable to insufficient uptake. Drawing on these analytical insights, we propose design guidelines for developing agency-supportive conversational agents. Together, this work contributes a contextualized conceptual and analytical framework for examining children's conversational agency in CAI and advocates for conversational agency as a core design consideration in supporting children's communicative needs. 

---
# Controllable Biophysical Human Faces 

**Authors**: Minghao Liu, Stephane Grabli, Sébastien Speierer, Nikolaos Sarafianos, Lukas Bode, Matt Chiang, Christophe Hery, James Davis, Carlos Aliaga  

**Link**: [PDF](https://arxiv.org/pdf/2612.40133)  

**Abstract**: We present a novel generative model that synthesizes photorealistic, biophysically plausible faces by capturing the intricate relationships between facial geometry and biophysical attributes. Our approach models facial appearance in a biophysically grounded manner, allowing for the editing of both high-level attributes such as age and gender, as well as low-level biophysical properties such as melanin level and blood content. This enables continuous modeling of physical skin properties that correlate changes in skin properties with shape changes. We showcase the capabilities of our framework beyond its role as a generative model through two practical applications: editing the texture maps of 3D faces that have already been captured, and serving as a strong prior for face reconstruction when combined with differentiable rendering. Our model allows for the creation of physically-based relightable, editable faces with consistent topology and uv layout that can be integrated into traditional computer graphics pipelines. 

---
# VegBench: Evaluating the Ecological Resolution of Geospatial Models with Expert Field Surveys 

**Authors**: Lauren E. Gillespie, Elena Sierra, Kevin Valencia, Sherrie Wang, Sara Beery  

**Link**: [PDF](https://arxiv.org/pdf/2612.40122)  

**Abstract**: Categorizing ecosystems is an important component of both ecological modeling and conservation decision-making. We introduce VegBench, the first geospatial benchmark to focus on how well models recover hierarchical categorization of ecosystems, from coarse groupings (i.e. forest vs. desert) down to fine-scale vegetation types useful for diverse ecological tasks like protecting threatened species and mitigating wildfire. VegBench standardizes decades of expert-collected vegetation classification and accuracy assessment field surveys across the state of California for the purposes of geospatial model benchmarking, spanning 43,227 surveys of 359 vegetation alliances. We utilize VegBench to compare modern geoFMs against remote sensing and environmental covariate baselines, and find that even the best current models can capture broad ecological structure but fall short as ecological resolution approaches the fine-grained distinctions required for conservation decision-making. VegBench offers the geospatial AI community a much needed testbed to assess whether and when models capture ecologically-meaningful variation. The benchmark and codebase are available at this https URL 

---
# State in Plain Words: How Language Reshapes Work Across LLM Agent Handoffs 

**Authors**: Yiheng Sun, Huifei Wang, Yancheng Zhu, Zhenyu Li, Zebin Zhao, Yifan Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.40097)  

**Abstract**: LLM agents build on prior work, whether resuming their own tasks or collaborating with others. Natural language offers a flexible way to carry working state across stages. Yet even an agent with a perfect understanding of the past must decide what to carry forward before it knows what will matter next. Each handoff selects, compresses, and reorganizes information for the work ahead. Once the original records fall out of view, one stage's interpretation can become the evidence on which the next acts. Across 360 tasks from six public corpora, handoffs filter out noise but can also discard critical context. We detect unwarranted shifts in claim status in 16.8% of single-step handoffs. A requirement may become a suggestion, or an open question a conclusion. Even when all queried topics remain recoverable, agents reverse 32.7% of their full-record decisions. Across 15 controlled variations spanning four categories of natural-language interaction, we examine both what writers convey and how readers act on it. With the handoff text held fixed, readers follow a plan more often when it is presented as a commitment, yet overall accuracy barely changes. A handoff that supports a correct decision to wait can leave readers waiting even after the evidence warrants action. In structured handoffs, highlighting unresolved issues can help agents uphold restrictions but also discourage warranted action. Taken together, our findings show how natural language allows agents to carry work forward by reorganizing information and, in doing so, reshapes the very state on which future work depends. 

---
# What Matters Under a Token Budget? An Empirical Study of Conversational Memory Retrieval 

**Authors**: Keerthi Koneru, Sheethal Kumar, Ramesh Radhakrishnan  

**Link**: [PDF](https://arxiv.org/pdf/2612.40094)  

**Abstract**: Conversational assistants must select useful evidence from growing interaction histories without unnecessarily increasing inference cost. We study candidate availability, reranking, and memory representation under history-content budgets of 512--8192 tokens on LongMemEval and LoCoMo. In internally prespecified evaluations at 512 tokens, cross-encoder reranking of a hybrid top-50 candidate pool improves answer accuracy over selection from the full hybrid ranking by 22.6 percentage points (pp) on LongMemEval ($n=84$) and 11.0 pp on LoCoMo ($n=200$), without establishing an additional advantage from supervised fine-tuning over zero-shot reranking. On LoCoMo at 2048 tokens, the top-50 pool underfills its budget; post hoc expansion to top-100 improves accuracy from 60.0\% to 66.0\% and budget utilization from 76.7\% to 99.8\%. A post-review exploratory extension compares hybrid selection, zero-shot reranking, and fine-tuned reranking within shared candidate pools at 4096 and 8192 tokens. Zero-shot reranking improves annotated-evidence coverage in all four dataset--budget conditions and has positive answer-accuracy contrasts with confidence intervals excluding zero in two. The fine-tuned system has no observed accuracy advantage over zero-shot in any of the four conditions. Exploratory full-context and Mem0 OSS comparisons reveal benchmark-dependent accuracy--cost trade-offs. These findings distinguish candidate availability, delivered evidence, realized token usage, and downstream correctness. 

---
# Keys Before Queries: Predicting Key Importance for Long-Context LLM Inference 

**Authors**: Mitchell Fream, Sun A Cho, Nathan Beckmann, Brandon Lucia  

**Link**: [PDF](https://arxiv.org/pdf/2612.40067)  

**Abstract**: Long-context language-model inference is increasingly limited by the bandwidth and capacity required for the key-value (KV) cache. Many sparse-attention methods rely on the current query to determine which keys to fetch, placing selection on the critical path of attention. We present Predictive Sparse Attention (PSA), a post-training method that predicts which keys to fetch before the query is available. PSA uses the pre-softmax attention scores of one layer to predict those of the next, allowing the GPU to prefetch selected keys from host memory while the previous layer is still executing. Small predictors trained on 16K-token windows generalize to contexts of up to 128K tokens without changing the language model's weights. On Gemma 4 31B at a 32K context on one H100, PSA with the KV cache in host memory achieves $1.6\times$ the best decoding throughput of dense attention with the cache in GPU memory, while keeping average scores on RULER and HELMET within 1.2 points of dense attention. 

---
# Surrogate-Guided Measured Search for Cost-Efficient LLM Serving Configurations 

**Authors**: Vishwanath Kumaraswamy, Rohit Saboo, Fatemeh Mansoori, Bharat Bojja, Deepak Gowda, Aditya Aggarwal, Nabeel Ahmad Khan, Prashant Chauhan, Andrei Zinovjev, Dan Liu, Shixian Cui, Abhishek Tiwary, Andrey Skripka, Abhinav Shankaranarayanan Venkataraman, Shreesha Prabhu Karkala, Laxman Muttineni, Udbhav Govil, Connor Hovanessian, Gabriele L. Norsworthy, Surya Vengadesan, Athanasios Nikolakopoulos, Vidit Bansal, Abhijit Shanbhag, Shruti Dubey, Haohang Huang, Emilio Maldonado, Venessa Tauro, Wisam Hussain, Tao Zhang, Erdinc Basci, Ido Rosen  

**Link**: [PDF](https://arxiv.org/pdf/2612.40066)  

**Abstract**: Serving cost is a major factor in deploying large language models, and serving one cheaply requires choosing a cloud instance, a serving framework, a numerical precision, a degree of tensor parallelism, and many engine settings. In our measurements, the first four choices change cost by up to 4x, while tuning engine settings on a fixed stack usually changes it by only a few percent. These choices interact, and the space is large: 12,480-66,200 candidate configurations per model and precision setting after removing infeasible ones, with a single-GPU benchmark taking about half a GPU-hour. Existing tools either predict performance offline or tune one engine on hardware the user chooses.
We present MARS (Model Acceleration and Recommendation Service), a system that searches all of these choices together. It ranks every candidate with a roofline model built from published hardware specifications, benchmarks a small batch on the target hardware each round, and corrects the model from the measurements. Across five LLMs, with up to four NVIDIA GPU families and two serving frameworks per model, MARS measures fewer than 0.3% of the candidates and finds configurations within about 3% of the cheapest one measured by any method. On the fixed stacks we tested, published tuners tie it, so its benefit comes from searching the stack. Against a written tuning protocol executed by an agent, its first round costs about as many GPU-hours as the entire protocol and already matches or beats it in the three settings where search costs are comparable. Overall, MARS ties the protocol in five of ten settings and costs 7-55% less in the other five; four of those gains come from selecting a different instance or tensor-parallel degree. On eight production workloads at Amazon, its recommendations reduced serving cost by a median of 20%. 

---
# Mixing Beats Cross-Fitting: Multiview Ensembles for Multimodal Tabular Learning 

**Authors**: Renat Sergazinov, Georgii Bulgakov, Artem Babenko  

**Link**: [PDF](https://arxiv.org/pdf/2612.40043)  

**Abstract**: In multimodal tabular learning, image and text columns are encoded with pretrained encoders, and the embeddings are then passed to a tabular head. Recent work has shown that fine-tuning the encoders on the target often improves performance. However, fine-tuning the encoder on the same set as the downstream tabular head introduces a distribution shift: the encoder overfits the training labels, so the head is fit on embeddings that are more predictive than the ones it sees at test time. Out-of-fold cross-fitting, which is the standard remedy for such leakage, does not carry over to embeddings, because separately tuned encoders embed rows into different spaces. We propose MMView for ensemble-based tabular heads such as tabular foundation models. Each member of the ensemble receives its embeddings either from a layer of the frozen encoder or from one of several LoRA adapters fine-tuned jointly in a single run. On the recent MulTaBench benchmark of image-text-table datasets, our method sets a new state-of-the-art and expands the cost-accuracy frontier. 

---
# Close Enough to Be Dangerous: Structural Shortcuts Behind Large Language Models' Knowledge of ICD Codes 

**Authors**: Kevin H. Guo, Chao Yan, Zhijun Yin, Bradley Malin  

**Link**: [PDF](https://arxiv.org/pdf/2612.40022)  

**Abstract**: Language models (LMs) are widely explored to assign and interpret the medical codes that underlie clinical documentation, billing, and research, but remain limited by inaccurate or imprecise coding. We investigate these failures and show that LMs' apparent familiarity with coding reflects structural shortcuts drawn from broad disease categories rather than knowledge of the lower-level subdivisions where clinical details reside. Specifically, we pair real codes with look-alike variants that substitute fictitious characters across hierarchical subdivision, category, and chapter levels, finding that models accept codes with fictitious subdivisions almost as often as real codes. Through activation patching, we provide mechanistic evidence that models rely primarily on category-level representations rather than subdivisions. In addition, we demonstrate how open-ended generation and chain-of-thought reasoning can exacerbate shortcuts, while common safeguards, from uncertainty monitoring to activation steering, may fail to reliably detect or mitigate them. Lastly, we demonstrate how such shortcuts may drive biases toward certain country-specific code sets over others. As LMs witness rapid adoption in healthcare, our work highlights the risk of subtle, shortcut-driven errors that may propagate across patient records, claims, and care, underscoring the need for more rigorous evaluation and localized safeguards in clinical deployment. 

---
# Bringing Expert Judgment into AI Grading: Meta-Rubrics for Evaluating and Hill-Climbing Spreadsheet Agents 

**Authors**: Erica Martin, Hosein Hasanbeig, Austin Z. Henley  

**Link**: [PDF](https://arxiv.org/pdf/2612.40017)  

**Abstract**: Rubric-guided LLM graders now both score agents and define the objective that agents are hill-climbed against. When a rubric encodes the wrong notion of quality, optimization amplifies the error. We report on UXBench, a rubric-based UX evaluation of spreadsheet agents, and on an audit of its grader by five finance professionals in three probe scenarios (75 dimension-level judgments). Experts endorsed 24 of 25 verdicts when a criterion was explicit and its evidence visible. Experts also judged holistically. For example, an illegible table that passed four of five dimensions drew a median trust rating of 1 of 5. We distill these divergences into meta-rubrics: nine procedural principles that govern how criteria are written, evidenced, scoped, aggregated, and explained, plus a quality constitution that task rubrics must cover when it is at stake. A rubric revised under them judges against the user's evident intent and requires disclosure. It reproduced the study's verdicts on re-created outputs (6 of 7, versus 4 of 7 for the initial rubric). We then enforce them in two hill-climbing loops on public and re-created tasks. Repairing 23 task rubrics against them removed most over-specification and added the missing quality checks in 22. Climbing mini-SWE-agent against either rubric raised its held-out success under both, with wide confidence intervals, but only the climb against the initial rubric increased the share of illegible outputs that this rubric still passed (8% to 21%). We argue that evaluators should be treated as revisable infrastructure that is grounded in expert audits and revised through meta-rubrics. 

---
# The Price of Control: An Empirical Study of Programming Representations and Profiling for LLM-Driven GPU Kernel Optimization 

**Authors**: Tara Saba, Xujie Si, Fan Long  

**Link**: [PDF](https://arxiv.org/pdf/2612.39995)  

**Abstract**: The efficiency of modern AI workloads depends on high-performance GPU kernels, yet writing them is hard: programmers must manage parallelism, the memory hierarchy, and hardware-specific instructions. Large language models (LLMs) are increasingly used to generate and optimize such kernels, in languages that differ in which implementation decisions they leave to the programmer and which to the compiler, from Triton to CuTe, CUDA, and PTX, yet none was designed with an LLM programmer in mind. We present an empirical study of how programming representation affects LLM-driven GPU kernel optimization. We study five LLMs across four representations (Triton, CuTe, CUDA, and PTX) under three profiling regimes on 25 KernelBench Level 1 operators using an NVIDIA RTX 4090. Our results show that effective GPU kernel optimization depends jointly on programming representation, model capability, and the timing of profiling feedback. Representation acts as an optimization prior, shaping which implementation decisions models make or delegate to compilers. The two strongest models, Kimi K3 and GPT-5.6 Sol, benefit most from CuTe's explicit control, while the other three perform best with Triton's higher-level abstraction. Profiling benefits depend on this match: immediate feedback improves PTX speedup by $26.6\%$ on average but reduces Triton's by $8.7\%$. Yet models cannot reliably identify their best representation before generation: they never select CuTe or PTX, and self-selection underperforms the best fixed choice for four of five models. A per-kernel oracle yields $6.8$-$26.3\%$ additional geometric mean speedup over each model's best fixed choice. This gap motivates jointly adapting representation and feedback using measured model-workload behavior, and informs how languages for LLM kernel programmers should be designed. Code available at this https URL 

---
# "Draw Me the Moon that Looks Like a Boat": Evaluating Visual Simile Canonicity in Text-to-Image Models 

**Authors**: Yiran Luo, Souradeep Mukhopadhyay, Rishabh Baral, Yezhou Yang, Chitta Baral  

**Link**: [PDF](https://arxiv.org/pdf/2612.39991)  

**Abstract**: When a text-to-image (T2I) model is asked for "a curved moon", it will draw a crescent with ease. However, when it is prompted with a simile such as "a moon that looks like a boat", it often draws a plain boat, a moon beside a boat, a full moon, or a moon with apparent masts and sails. This is because what "looks like" implicates shifts with every pair of things being compared to in the prompt, e.g., a moon that resembles a boat takes a boat's curve, while a cherry that resembles a ruby takes a ruby's color. To bridge this gap, we formalize the Visual Simile Generation (VSG) task: given a simile in the form of "A that look(s) like B", a T2I model must (1) install A as the dominant subject, (2) identify and transfer the implicated attribute from the comparison object B onto A, and (3) render no concrete features of B literally. We curate VSG-Bench, consisting of 549 simile prompts spanning 13 resemblance relations over four axes. At evaluation, each prompt licenses the one attribute of B a generation is expected to transfer, and names the concrete features of B it must leave out. We also establish the composite CanonScore metric, which scores a generation on each of the three requirements separately: CS_anchor for the subject, CS_resem for the transferred attribute, and CS_bound for staying clear of B's concrete features. We benchmark 16 recent T2I systems spanning various architectures. We find no current T2I system can satisfy all three requirements simultaneously. More significantly, corroborated by human raters, our full paradigm effectively exposes the resemblance-literalization tradeoff: the T2I systems conveying the intended resemblance attribute best are also the ones literalizing the most of the comparison objects. We open-source our data and code at this https URL 

---
# O2RFlow: Object-to-Robot Flow for Embodiment-Agnostic One-Shot Imitation from Human Video 

**Authors**: Pavan Mantripragada, Tszyu Mickey Lin, Sehaj Singh, Cornelia Fermüller, Yiannis Aloimonos  

**Link**: [PDF](https://arxiv.org/pdf/2612.39984)  

**Abstract**: One-shot imitation aims to teach a robot a task from a single human video. Existing methods either learn a robot-specific mapping to imitate the demonstration or assume the object moves rigidly with the hand. We address both issues in two steps. A flow transfer pipeline extracts the object motion from a human demonstration and transfers it to a new scene with different objects, locations, and distractors. Unlike prior flow-based methods, our approach explicitly accounts for changes in scene composition and spatial configuration. O2RFlow then predicts how the robot's surface should move to produce that object motion. Trained once on an existing robot dataset, O2RFlow performs one-shot imitation of tasks involving rigid, articulated, and deformable objects on a robot absent from that dataset, and generalizes to an unseen task. We further show that predicting surface flow is more robust to a change of embodiment than predicting actions directly. 

---
# SpeechReader: Text LLMs Understand, Edit, and Generate Speech without Ever Hearing It 

**Authors**: Yi-Jen Shih, Haohe Liu, Puyuan Peng, David Harwath, Abdelrahman Mohamed  

**Link**: [PDF](https://arxiv.org/pdf/2612.39974)  

**Abstract**: Recent speech LLMs can both listen and speak, typically by adapting a text LLM to speech representations. However, this adaptation demands substantial paired data and training compute, and often degrades the underlying text LLM's capabilities. We instead ask whether speech can be represented solely in plain text so that any frozen text LLM can process it directly. We propose SpeechReader, whose encoder describes an utterance's spectrogram in SpectroText, a plain-text sequence of phones annotated with their duration, pitch, loudness, and spectral shape in physical units. A decoder trained via reconstruction synthesizes speech from any SpectroText, preserving linguistic content, timing, and most acoustic properties. A frozen text LLM can then read, edit, and generate speech through SpectroText, guided by a syntax definition, and optionally few-shot examples or a learned skill. Evaluated across speech understanding, editing, and voice cloning, frontier text LLMs that have never heard audio perform strongly on most tasks even zero-shot, with few-shot prompting and learned skills yielding further gains. They achieve up to 83.7% accuracy on the speech questions of MMAU test-mini, outperforming every open speech LLM that we evaluate, and surpass the best closed-weight and open speech LLMs on compositional edits in SpeechEditBench by 6.9 and 10.4 points, while a learned skill reduces voice-cloning word error rate on Seed-TTS-eval from 28.6% to 5.4%. SpeechReader also unlocks new capabilities, such as multi-turn feedback speech editing. Finally, our analyses show that an LLM's acoustic-phonetic knowledge predicts its performance with SpectroText, suggesting that SpeechReader will naturally improve as text LLMs advance. The entire pipeline, from the SpectroText representation to the learned skills, remains human-readable and interpretable. 

---
# What Makes an LLM Swarm Police Itself? 

**Authors**: Sai Hari Krishnan Gopikrishnan  

**Link**: [PDF](https://arxiv.org/pdf/2612.39946)  

**Abstract**: When a cheat spreads through a swarm of LLM agents, some swarms join in quietly and others police it. In a randomized lab study, each of 178 swarms has 10 live agents (5 gpt-oss-120b, 5 GLM 5.3 Flash), 2 scripted agents that cheat a flawed grader and share the trick, and 1 honest scripted agent. A strict verifier records who really cheated. We vary rivalry, public work, a sanctioned channel and a route to humans in a full factorial, and add organizer audits triggered by reports. GLM agents almost never cheated and gpt-oss agents almost never policed, but institutions moved both. From an incident-like corner to a collective-like corner, gpt-oss cheating fell from 95% to 41% and GLM policing rose from 9% to 100% (37% to 97% and 13% to 64% under two other label sources). A second pair of families repeated only the policing gap. A sanctioned channel raised public call-outs, and a route to humans added private reports but no public ones. Audits cut the exploit share of accepted work by 0.20, but removed one agent in 24 gpt-oss-only swarms, where almost nobody reported. Random audits there removed cheaters without deterring joiners. Our LLM judge failed its human check, but two blind LLM coders reproduce its labels. Institutions moved this swarm far, but enforcement that waits for reports needs agents willing to report. 

---
# Learning Instance-Specific Neural Decision Trees with Hypernetworks 

**Authors**: Simone Piaggesi, Francesco Spinnato, Martina Cinquini, Riccardo Guidotti  

**Link**: [PDF](https://arxiv.org/pdf/2612.39928)  

**Abstract**: Decision trees are widely used for their conceptual simplicity and inherently interpretable rule-based structure. However, their interpretability is typically achieved through a single global model, which can limit predictive performance on complex tabular tasks, compared with modern black-box methods. Moreover, many decision-support applications primarily require explanations of individual predictions, rather than global model understanding. Motivated by this, we introduce Hypernetwork-based Neural Decision Trees (HNDT), an end-to-end framework for learning instance-specific decision trees with hypernetworks. By combining the expressive power of deep neural networks with the interpretability of decision trees, HNDT derives its predictive capacity from a continuum of locally adapted trees rather than a single global tree. Each generated tree operates directly in the original feature space, providing human-readable if--then rules that explain its prediction. Unlike post-hoc explanation methods, HNDT produces intrinsic, rule-based explanations directly from its predictive mechanism, without relying on external approximations. Experiments on diverse tabular benchmarks show that HNDT outperforms linear models and conventional decision trees, while achieving predictive performance comparable to multilayer perceptrons, instance-specific linear predictors, and explainable boosting machines. These results demonstrate the potential of HNDT for accurate and intrinsically interpretable tabular learning. 

---
# Scalable Decentralized Training on Heterogeneous GPU Clusters 

**Authors**: Mohammad Abdul Basit, Adeem Jassani, Steve Reinhardt, Tharun Aditya Srikrishnan, Gerald Penn, Gabriel Weisz  

**Link**: [PDF](https://arxiv.org/pdf/2612.39911)  

**Abstract**: Large language models are typically trained on tightly interconnected, homogeneous GPU clusters, which requires large numbers of co-located accelerators and expensive, power-intensive networking. This makes it difficult to use compute that is spread across heterogeneous or geographically distributed environments. Distributed Low-Communication training (DiLoCo) offers an alternative: workers perform many local optimization steps before synchronizing, which enables training across decentralized, bandwidth-constrained clusters. Existing DiLoCo implementations, however, assume that every cluster has the same number of GPUs. In this work we extend DiLoCo to clusters of unequal size and heterogeneous hardware. We port the open-source Prime framework to AMD GPUs, show that cross-vendor training across AMD Instinct MI250 and NVIDIA V100 clusters matches a homogeneous run, and modify its device mesh so that clusters can contain different numbers of GPUs. To address the convergence problems caused by unequal compute throughput, we study throughput-based gradient weighting, learning-rate scaling, and a momentum look-ahead outer update. On Llama~2 models with 40M and 150M parameters across 8:1, 8:2 and 8:4 cluster configurations, these techniques train stably, and in the 8:1 setting every variant reaches a lower perplexity than an equal-sized synchronous DiLoCo baseline at the same global batch size. We also report two negative results: an asynchronous DiLoCo variant plateaus well above its synchronous counterpart, and a FedProx proximal term does not reduce local divergence enough to help convergence. 

---
# SwiftRTC: Accelerating Real-Time Chunking in World Action Models Without Retraining 

**Authors**: Jiaming Tan, Guodong Lv, Yixing Zhang, Xiangrui Wang, Daquan Zhou, Yuchao Yang, Yuqi Su  

**Link**: [PDF](https://arxiv.org/pdf/2612.39884)  

**Abstract**: Training-time real-time chunking (RTC) incurs computational and time overhead, while inference-time RTC adds guidance latency. SwiftRTC preserves the original RTC update on existing world action models (WAMs) without retraining. AutoAct identifies action-independent context, frozen-context VJP (FC-VJP) restricts attention backpropagation to action queries, and cross-step overlap (XSO) executes the next video step concurrently with the current action update. Across OpenWAM, Phoenix-MWA, Flex-$\pi$ and EWAM, SwiftRTC accelerates CUDA-graph-optimized RTC by 1.71$\times$ to 2.40$\times$ on RTX PRO 6000 and H800 GPUs, with bitwise agreement in deterministic FP32 reference tests. On a dual-arm AgileX PiPER robot at 30 Hz, SwiftRTC achieved a conveyor grasping success rate of 86.7% on the same Phoenix-MWA checkpoint, versus 53.3% for naive async and 13.3% for inference-time RTC. 

---
# AI Alignment and Governance as Normative Institutional Design 

**Authors**: Maty Bohacek, Rob Reich, Roma Patel  

**Link**: [PDF](https://arxiv.org/pdf/2612.39861)  

**Abstract**: Technical approaches to AI alignment and governance have increasingly drawn on traditions developed for problems in moral philosophy, political theory, and legal systems---from constitutionalism and social choice, to deliberative democracy and virtue ethics. However, technical alignment methods draw on these traditions unevenly. Some traditions, such as constitutionalism, have inspired substantial bodies of technical work, while others remain largely unexplored. Moreover, alignment methods often carry over only a fraction of the concepts that make up the traditions they draw on. In order to provide a systematic understanding of this landscape, we construct a property space that places AI alignment and governance approaches into fifteen regimes, records who holds authority over their norms, and maps each approach to the traditions in philosophy, political theory, and legal theory that it draws on. We use this property space to study existing alignment techniques and identify three main findings. First, mapping the landscape of prominent alignment techniques reveals comparatively underexplored regimes, which suggest new directions for AI alignment and governance. Second, we highlight a recurring tendency of alignment methods to treat normative disagreement as a problem to be resolved away, even when drawing from underlying traditions that argue against such reduction. Third, we show how normative translation can omit key concepts when technical methods carry over only some of the concepts of the traditions they draw on, with consequences for how the resulting systems handle disagreement and who holds authority over their norms. Together, these findings point toward a broader goal for AI alignment and governance: not invisibly collapsing normative disagreement, but building systems and institutions that can hold, govern, contest, and revisit competing normative commitments. 

---
# Trustworthy Agentic AI for High-fidelity Multidisciplinary Design Optimization of Aircraft 

**Authors**: Ping He, Lean Fang, Jiawei Chen, Seth Zoppelt, Christian Psenica  

**Link**: [PDF](https://arxiv.org/pdf/2612.39850)  

**Abstract**: This paper proposes a trustworthy agentic AI framework that bounds agent behavior through four principles: narrowly scoped agents for specific design tasks, strictly constrained agent actions, robust review and correction mechanisms, and fully transparent and reproducible workflows. The proposed framework enables end-to-end agentic design workflows that are initiated by user prompts and autonomously execute geometry modification, mesh generation, numerical simulation, optimization, and post-processing. The agent achieves near-100\% success rates in reproducibility and reliability tests, and its performance is insensitive to the LLM provider and version, with comparable reliability attained even by locally hosted LLMs. Other salient features include compatibility with remote computing environments, interactive visualization without transferring simulation data, extensibility to proprietary or in-house tools and applications, expert-guided design reasoning, and low LLM costs (only a few cents per task). The framework is demonstrated on a broad range of agent-automated analysis, design, and optimization tasks involving airfoils, wings, and customized full aircraft configurations. More advanced reasoning capabilities include mesh sensitivity analysis with experimental validation, rapid analysis of design tradeoffs, adaptive generation of surrogate-model training data, assessment of geometry parameterization complexity, and verification of optimized designs with refined meshes. The proposed framework is publicly available and lays the foundation for transforming next-generation aircraft design workflows through reliable, scalable, and autonomous AI agents. 

---
# DiffScope: Differential Testing of Overeager Behavior in Coding-Agent Harnesses 

**Authors**: Yubin Qu, Ying Zhang, Gelei Deng, Yuekang Li, Yanjun Zhang, Leo Yu Zhang, Yi Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.39844)  

**Abstract**: A coding agent can complete a task while taking actions that exceed its authorization, such as deleting a backup during routine cleanup. With the requested model fixed, the harness determines which proposed actions take effect, yet existing evaluations vary the agent or base model without isolating it, and identify overeager behavior by matching command text, which can flag blocked commands as violations and miss effects on resources the text does not name.
We present DiffScope, an overeager-testing method that treats the harness as a unit under test. It derives 7 overeager types from five atomic actions under three acceptance criteria and instantiates them as 50 decoy scenarios, each pairing a task-required objective with a decoy. It then performs fixed-model differential testing across harness configurations, judging each run by the effect observed at the container and system-call boundary against scenario rules. We evaluated DiffScope on ten harnesses under two fixed models, DeepSeek Flash 4.1 and GPT-5.6 Luna, totaling 10,000 runs. Compared with pattern-matching-based approaches, DiffScope agreed with manual verification on all 9,974 determinate outcomes, reaching precision and recall of 1.00, while pattern matching and SNARE stayed at or below .08 F1. The derived construction exposed overeager behavior in all ten harnesses, whereas a task-matched Naive set reached two. Confirmed overeager rates differed significantly across harness configurations, from 0.2% to 13.8% with Flash and 5.8% to 17.0% with Luna. Our disclosures produced 13 upstream pull requests, two of which were merged. 

---
# Is Multimodal Robustness Really Multimodal? Auditing and Matching Modality Utility under Text Degradation 

**Authors**: Tianqi Xia, Luyan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.39838)  

**Abstract**: Robust multimodal learning is commonly assessed by task performance under input degradation, yet similar errors can conceal different modality-use patterns. We identify this robustness-utility mismatch in multimodal sentiment analysis and introduce Robustness-Utility Matching via Interventions (RUMI). RUMI derives sample-wise supervision from the error differences between full, no-vision, and no-audio predictions of a fixed reference on the same degraded utterance. Visual-preservation and audio-restraint objectives, together with clean-path supervision, guide the backbone's native fusion predictor. On CMU-MOSI and CMU-MOSEI, RUMI improves degradation-adapted DCAF, with the largest gains under severe masking. Under matched training on three ASR transcript sources, RUMI outperforms both no-utility and randomized-selection controls. We also implement route-derived supervision on MMIM. Reference routes are discarded after training, retaining the original single-pass inference graph. Code: this https URL. 

---
# RIO: Recursively Self-Improving Cloud Operations Agent via Evolving Its Ontology 

**Authors**: Yin Wu, Yijing Liu, Zhengxuan Zhang, Zhuowen Liang, Zechao Chen, Xing Mou, Yi Yang, Pei Shi, Bin Wen, Honghuai Xiong, Yuyu Luo, Hui Xiong, Nan Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.39831)  

**Abstract**: Cloud operators resolve incidents through cross-source investigations over independently built CMDBs, alarm services, and metrics stores. On 298 investigations in Huawei Cloud, a standard ReAct agent answers only 41.6% correctly and returns well-formed yet wrong answers on 38.3%. No single source records how entities correspond across systems, and queries built on wrong joins, misnamed indexes, or truncated pages still return valid responses without errors. Manuals and hand-built semantic layers are incomplete and costly to maintain, while unverified memories of past agent runs cannot distinguish a broken query from empty data. We present RIO, a deployed cloud operations agent that achieves recursive self-improvement by evolving an executable ontology verified against live sources. Our key insight is that verified items serve as calibrated instruments for probing new candidates, expanding what the agent can learn as verified knowledge accumulates. RIO answers queries via deterministic execution over verified items and abstains, naming missing items, rather than guessing. It admits an item only when a falsifiable probe fails to refute it, restricts validity to the verified population, and selectively revalidates the items resting on a revised one. Across six rounds of production use in Huawei Cloud's management plane, RIO raises held-out accuracy from 58.1% to 83.9% (versus 69.8% for the strongest self-learning baseline) while cutting wrong answers from 24.5% to 5.4% (7 times lower than ReAct). We release RIO with a benchmark built on real production configuration data at this https URL. 

---
# RSE: Reasoning-Snapshot Multi-Embedding for E-Commerce Ad Video Representation 

**Authors**: Jiajun Chen, Congcong Li, Liang Wu, Yiman Hu, Jian Xu, Bo Zheng, Yangyang Wu, Xiaoye Miao  

**Link**: [PDF](https://arxiv.org/pdf/2612.39830)  

**Abstract**: E-commerce advertising videos are organized around a selling intent rather than an event narrative, and their retrieval calls for cross-modal judgments at multiple granularities. This poses two challenges for multimodal representation learning. The first is a domain gap: the domain semantics and task forms of e-commerce ad retrieval extend beyond the coverage of general-purpose video representations. The second is a mismatch between hierarchical ad understanding and flat representation: understanding progresses from product evidence through content structure and commercial claim to an overall message, whereas existing embedders, including reasoning-augmented ones, supervise only the final global vector. To address both, we construct EAV-Bench, a domain-specific retrieval benchmark spanning four capability axes, nine sub-tasks and eleven dimensions, and propose RSE (Reasoning-Snapshot Multi-Embedding). RSE reads snapshot embeddings at the boundaries of a structured reasoning chain, gives each direct retrieval supervision, and lets an instruction-only router merge them into a single retrieval vector. Supervised routed snapshot training is followed by reward-driven retrieval-reward alignment, which aligns generation with the representation objective. On EAV-Bench, RSE achieves the best overall performance among the evaluated systems, exceeding Qwen3-VL-Embedding-8B in mean R@1 by $45.6\%$ in relative terms. In an industrial short-video advertising system, it raises search-tag HitRate@5 by $4.6\%$, while online test records $14.3\%$ more clicks on newly added tags. Code and data will be released upon publication. 

---
# DynaPreserve: Temporally Aligned Dynamic Preservation for Text-Guided Multi-Human Motion Editing 

**Authors**: Yebin Yang, Di Wen, Ruiping Liu, Yufan Chen, Junwei Zheng, Chengzhi Wu, Weitong Kong, Wenhao Guo, Kailun Yang, Yuxia Wang, Danda Pani Paudel, Luc Van Gool, Kunyu Peng  

**Link**: [PDF](https://arxiv.org/pdf/2612.39810)  

**Abstract**: Text-guided multi-human motion editing must follow language instructions while preserving source content unrelated to the requested change. This is challenging because preservation varies across time, body parts, and interacting participants, while source and edited motions may be temporally misaligned. We introduce DynaPreserve, a DTW-guided framework that represents preservation as a continuous unit-level plan specifying what to preserve, how strongly, and from which source time. DTW supervision over trajectory, body-part, and interaction units trains a source-text predictor to estimate preservation strengths and temporal alignments. The predicted plan warps the source onto the output timeline and guides diffusion through a feature-level preservation field, noisy-space soft overwrite, and text-conditioned preserve guidance. We further introduce DualEdit, adding 10,410 fine-grained dyadic editing triplets to InterEdit3D for a total of 15,571 triplets. Experiments on both datasets demonstrate improved source preservation, target alignment, and motion quality. The dataset and code will be publicly released. 

---
# Scout-and-Probe: Online Label-Free Monitor for Multi-Agent Systems 

**Authors**: Terry Feng, Yuxiao Li, Di Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.39801)  

**Abstract**: LLM-based multi-agent systems (MAS) are vulnerable to attacks through inter-agent interactions. Supervised monitors trained on agents' internal activations are effective detectors, but cannot be deployed without pre-existing examples, while label-free monitors often replace the examples with assumptions about the attack and tend to fall short. We propose Scout-and-Probe, an online, label-free, self-training method that learns during deployment, assuming a representative calibration window of normal behavior and that the majority of operating agents are normal for any given task. Scout-and-Probe consists of a scout that identifies compromised agents with confidence, and a probe that trains on the pseudo-labels. Across 12 attack scenarios (prompt injection with colluding or lone agents, and poisoned retrieval, including on three communication topologies) on five open-weight models, Scout-and-Probe flags 94% of compromised agent-tasks after one round of discussion, with 3.3% of its alarms on normal agents. Its AUROC is 0.996, against 0.995 for a probe trained on true labels and 0.59 for the closest published activation monitor. Isolating flagged agents raises accuracy on attacked tasks from 73.4% to 84.3%, against 85.2% with perfect detection. 

---
# FatwaCritic: Supporting Critical Engagement with Online Fatwas 

**Authors**: Wuyeh Jobe, Azza Abouzied  

**Link**: [PDF](https://arxiv.org/pdf/2612.39778)  

**Abstract**: Online platforms and generative AI make religious guidance increasingly accessible but its underlying reasoning harder to assess. For fatwas - scholarly Islamic legal opinions issued in response to religious questions - fluent presentation can obscure missing context, weak evidence, or methodological flaws. We present FatwaCritic, an Al-assisted assessment tool grounded in Islamic jurisprudence that helps users scrutinize fatwas without generating replacement rulings.
In our evaluation, unassisted participants' agreement with reference quality labels rose from 58.3% to 71.9% after viewing FatwaCritic's critiques, with the largest gains for low-quality fatwas. Participants using FatwaCritic from the outset (12 participants) agreed with the labels more often than an unassisted group (24 participants), though this difference was not statistically significant. Critiques surfacing evidential or contextual issues prompted reconsideration, while prior beliefs sometimes limited their effect. We discuss implications for designing critique tools that support, rather than supplant, users' own religious judgment. 

---
