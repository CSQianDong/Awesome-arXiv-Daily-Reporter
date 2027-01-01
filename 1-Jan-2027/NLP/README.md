# Understanding State Tracking in Multimodal LLMs: A Study of Final-State Sufficiency in Graph Reasoning 

**Authors**: Zixiang Xu, Yuyang Peng, Chenxiao Yu, Jiate Li, Yue Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.51117)  

**Abstract**: State tracking asks a model to answer questions about the state that a sequence of updates produces. A multimodal large language model can answer such a question correctly under two orders of the same updates even when the relative likelihood of the correct answer differs between them, which accuracy does not reveal. We introduce final-state sufficiency as a requirement on state tracking: once the final state is reached, the answer distribution depends on that state alone. We also introduce a controlled test using matched histories that add the same two edges to a graph in opposite orders while keeping the final graph, question, candidate answers, and input modality fixed. We measure the correct-answer margin, the advantage in log-likelihood of the correct answer over the strongest other candidate answer. From its change when updates are reversed, we subtract that for a matched control, a question of the same type about a property the updates leave unchanged. When the update histories result in the complete graph on four nodes, all seven models we tested violate final-state sufficiency because their margins depend on the update order. For Qwen3-VL-8B and Gemma-4-12B, the two models analyzed in detail, accuracy is perfect under both orders in four of the eight combinations of model, question type, and input modality. In three of the four, the correct-answer margin still depends on the order. For Gemma-4-12B, this dependence extends to larger graphs across four non-complete graph families. In an interpretability analysis of both models, activation patching replaces the hidden state at the final prompt token with that from the other history. It transfers 80 to 96 percent of the order effect from one history to the other. Evaluations of state tracking should therefore compare the correct-answer margin across orders that reach the same state, even when accuracy is perfect. 

---
# Scaffolding Compression, Not Latent Composition: Controlled GRPO Token Squeezing on a Variable-Loop Transformer 

**Authors**: Shivesh Rane  

**Link**: [PDF](https://arxiv.org/pdf/2612.51096)  

**Abstract**: Variable-loop transformers spend test-time compute vertically by repeating a recurrent layer block L times per token, rather than horizontally via longer Chain-of-Thought (CoT) traces. One might expect length-penalized reinforcement learning (RL) to push multi-loop models (L>1) to shift sequential reasoning from text into hidden loops. I test this via controlled GRPO on TML-d24-varloop-research (Thinking Machines Lab's 26.4B MoE model with 12 looped core layers), fixing base weights, prompts, LoRA layout, and seed on procedurally generated d-hop directed pointer chasing (d in {2,4,6,8,12,16}). Comparing unconstrained L=3 (R0), budget-squeezed L=1 (R1), and identically squeezed L=3 (R2), R2 uses 30-37% fewer tokens than R1 across depths (93.9 vs. 148.5 at d=12; 129.8 vs. 185.5 at unseen d=16) while holding 95.8-100% accuracy under a 320-token cap where R0 truncates (12.5% at d=12, 0% at d=16). Reducing R2 from L=3 to L=1 at test time re-expands CoT by +63.0% (93.9 to 153.1 tokens at d=12), while extrapolating to L in {5,7} holds d=12 steady and lifts unseen d=16 from 95.8% to 100.0%. Yet transcripts and dual-layer per-loop factored linear probes (400 unseen d=6 prompts; Layers 11 and 17) rule out latent multi-hop composition: squeezing boosts prompt-end decodability of start node s0 by +21 pp letter and +16 pp digit in Loop 2 vs. R0, while future hops s1...s6 stay at chance in every loop. R2 still prints every hop verbally, using extra loops for scaffolding compression (~5 vs. ~9 tokens/hop). Because R2 cuts a constant share of scaffolding while paying ~2.45x per-token decode cost (71.7 vs. 29.3 ms/tok on an A100-40GB), it runs 3.14x faster than R0 (21.12 s to 6.73 s at d=12) and leads on KV-cache footprint, yet still trails squeezed R1 in wall-clock latency (4.35 s vs. 6.73 s). 

---
# When Does Scheduling Help? Rules, Fixed Periods and a Learning Agent for Delta-CRDT Synchronization on Battery-Constrained Replicas 

**Authors**: Y. Santhosh Ashish, Ireddi Rakshitha, Yashwanth Devavarapu  

**Link**: [PDF](https://arxiv.org/pdf/2612.51079)  

**Abstract**: Phones and other battery-powered devices that share data without a dependable network must decide when to send as well as what. Delta-state CRDTs reduce what replicas exchange but leave the timing open. We compare four ways to choose it: immediate synchronization, a fixed period that counts contacts, a rule-based controller (BW-$\delta$Sync) that reads bandwidth, connectivity, battery, pending size and urgency, and an agent on each device that learns its own period. A simulator models five replicas sharing a grow-only set in five synthetic scenarios with 200 seeds each; devices switch off at empty battery, and senders learn a receiver's state only from acknowledgements and received data. Under the same compression policy, the rules saved no bytes over immediate synchronization. In four scenarios they used 9-13% less modelled energy per delivered megabyte without compression and 15-23% less with it, but in every scenario some fixed period delivered as much within 30 ticks (to within two points) without the rules being measurably cheaper. Most of the saving came from starting fewer transmissions. In a follow-up experiment on new seeds, the learning agent, which replays its own log to find the period that would have worked best, improved on the rules in all five scenarios and on average stayed within two points of the best fixed period's delivery without knowing the scenario. A random choice of period did about as well where contacts were frequent; learning changed the outcome mainly where they were rare. Adaptivity should therefore be tested against simple and random baselines before it is credited. The findings are limited to this simulator, whose links never fail, and make no claim about deployed systems. 

---
# PersonalOSWorld: Benchmarking Persistent Personal Agents in Real Computer Environments 

**Authors**: Zheng Jiang, Fang Niu, Deyao Hong, Yong Yan, Houde Qian, Bo Peng, Huan-ang Gao, Lifeng Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.51073)  

**Abstract**: AI agents are increasingly expected to act as persistent personal stewards rather than single-episode task solvers, yet existing benchmarks either test history-free single-session GUIs or abstract personal life into text and mock APIs. We introduce PersonalOSWorld, an executable benchmark for evaluating persistent personal agents in real computer environments. Built over 46 persistent personal worlds (each seeded with roughly a year of evolving cross-application history across 12+ coupled desktop and web applications), PersonalOSWorld comprises 102 multi-session tasks spanning 4-8 sessions without artificial memory shortcuts. Agents operate directly over real graphical interfaces while interacting with a realistic, non-omniscient user simulator that models clarification, delayed owner availability, and social pressure to bypass standing household or financial rules. Evaluation assesses both partial progress (Subtask Pass Rate) and strict full-task resolution (Overall Pass Rate) under fail-closed authorization and safety vetoes. Across 8 frontier multimodal models, even the strongest system (GPT-6.3 Astra) reaches 64.7% Subtask Pass Rate and only 24.5% Overall Pass Rate, exposing a steep safety-capability cliff where authorization lapses and sycophancy under owner pressure separate trustworthy personal stewards from raw GUI executors. 

---
# When Does Merging by Language Help? Translated Copies in Multilingual Retrieval Evaluation 

**Authors**: Ahsanul Karim Raiyan, Oishee Debnath, Raiyan Ahmed, Sayed Ashraful Islam Opin, Mohammed Rayyanul Haque, Ibne Farabi Shihab  

**Link**: [PDF](https://arxiv.org/pdf/2612.51008)  

**Abstract**: Dense multilingual retrievers often prefer documents in the language of the query, and corrections for this bias are often tested on translated collections, where every language holds a copy of the answer. We ask how much a result on such data depends on the copies. Our probe is a classic baseline without parameters: rank each language separately and merge the lists in turn. Across seven encoders, this merge improves nDCG@20 over cosine on two fully translated pools, where it is also significantly ahead of the best tuned correction in nine of 14 cases, but it loses to the best correction by 6 to 15 points on two pools of parliamentary speeches. We then delete translated copies from the two translated pools and change nothing else. With one copy left, the merge falls behind the best correction in all 14 cases. Its gain over cosine shrinks in all 14 too, but it falls below cosine in only two, where we had predicted at least ten. A softer merge that uses scores depends much less on the copies. Papers on language bias should therefore report this baseline, how many languages hold an answer, and results with a single copy. 

---
# When Does Prediction Help Planning? A Survey of World Models for Language Agents 

**Authors**: Tusher Bhomik, Soumik Bhattacharjee  

**Link**: [PDF](https://arxiv.org/pdf/2612.51004)  

**Abstract**: Language agents use world models to anticipate the consequences of actions, plan, and learn policies. It remains unclear how reliably predictive fidelity guides model selection. We classify 126 studies by world model construction, utilization, and application domain. We examine prediction metrics and conduct an exploratory synthesis of 1,431 pairwise comparisons from 41 studies. After excluding pairs in which exactly one variant is the study's proposed method, we find that predictive fidelity and downstream performance favor the same variant in 75% of untied comparisons on average across 26 studies (95% CI: 66-84%). Mean concordance falls to 70% when averaged over eligible metric combinations. For prediction gaps below ten percentage points, it is 57% across 17 studies (95% CI: 45-69%). In a separate analysis of 14 studies with at least three eligible variants, selecting the variant with the best prediction score identifies the best-performing variant in 46% of cases, compared with 26% under random selection. Drawing on these findings and intervention studies, we propose four hypotheses about when forecasts improve decisions and six recommendations for evaluation and reporting. The results suggest that model selection should account for which prediction errors change the agent's actions and how those changes affect downstream performance. 

---
# Allowable Heating Ratio: A Measurable Criterion for the Reentry Corridor of Reusable Spacecraft 

**Authors**: Hao Sun, Honghao Yue  

**Link**: [PDF](https://arxiv.org/pdf/2612.50978)  

**Abstract**: A spacecraft returning from orbit must stay within a reentry corridor, and limits on heating and load set its lower boundary. The corridor is usually drawn for new tiles. A tile that has flown has spent part of its life, and its surface may have changed so that the same flow heats it more. This paper defines the allowable heating ratio, the largest factor by which the heat flux on a used tile may exceed that on a new tile before the corridor closes. One formula combines the instantaneous limit with the accumulated history of the tile, and the ratio reached in flight can be measured from the surface temperature after every flight. Heat fluxes recorded on the Space Shuttle indicate that the heating of used tiles near the nose settles at about 1.2 times its early value. Such an increase does not close the corridor if the peak temperature of a new tile stays about 80 °C below the temperature limit. Tile life then decides the number of flights, and one flight of a used tile consumes as much life as about eight flights of a new one. On four return missions of a large reusable spacecraft, one set of tiles would last about 30 to 350 flights. The number follows from two quantities that a single flight of a new tile provides, so measurements on one vehicle can inform the design of another. Holding the heating increase to 5% would multiply the number of flights by about 4.5, whereas a higher temperature limit for a single flight would not raise it. The reentry corridor of a reusable spacecraft can thus be treated as a state that is measured after each flight, updated, and restored where the tile surface can be renewed. 

---
# Learning What to Improve: Group-Level Gap Detection for Self-Evolving Agents 

**Authors**: Florin Cuconasu, Kwei-Herng Lai, Mohammad Alqudah  

**Link**: [PDF](https://arxiv.org/pdf/2612.50973)  

**Abstract**: Self-evolving agents update themselves from experience, but doing so presupposes a signal (e.g., a reward, test, or evaluator) that already states what the agent should improve. This signal is harder to obtain when an agent serves a group rather than a single user: evidence for a shortfall is often distributed across several people and conversations, so no single turn or complaint reveals it in full. We study the resulting problem of discovering this target from a group's activity itself, which we call group-level gap detection. We address it by learning a gap definition, a readable, revisable criterion for what counts as an agent-addressable shortfall, directly from group activity: an insight extractor and refiner revise the definition from conversations and any available feedback, under an update policy that decides when a revision is proposed and whether it is adopted. We evaluate the framework on a controlled synthetic corpus with gold-labeled gaps and on real production conversations with only weak supervision. Across four detector models, learning the definition increases mean recall by 14.8% on synthetic data and by 38.2% on production data. These results suggest that learning what counts as a gap makes unmet group needs substantially easier to detect. 

---
# LoFaR: Understanding RoPE and Extending Models Far Beyond Their Training Length Efficiently 

**Authors**: Yintao Tai, Weixian Waylon Li, Antonio Vergari, Frank Keller  

**Link**: [PDF](https://arxiv.org/pdf/2612.50938)  

**Abstract**: Rotary position embedding (RoPE) rotates bands of query and key embeddings at frequencies spanning several orders of magnitude. In this work, we ask whether all bands in RoPE are always necessary. For each band and context distance, we analyze whether a model uses it to keep track of position or content, or does not use it at all. We find that for distant tokens, high- and mid-frequency bands can be omitted, and for near tokens, they mainly provide a static distance bias in attention. Building on these findings, we propose LoFaR (Low-Frequency Far-field RoPE), a position encoding that removes the disposable bands for distant tokens, calibrates attention with the sink tokens as a reference, and assumes a fixed distance for distant tokens. LoFaR can extend the context window of RoPE-based LLMs without any training, while reducing memory and compute. We evaluate our approach on six models with different training context lengths and architectures, including full-attention and hybrid models. Against seven training-free context-extension methods, LoFaR achieves the best average rank over seven long-context benchmarks for five of the six models. It achieves the highest multi-needle pass rate at the longest lengths for four models, and extends Llama-3-8B to 4M tokens on passkey retrieval, 512x its training window. 

---
# Forecasting Short-Budget Reasoning Accuracy: Grid Artifacts, Extrapolation Limits, and Readout Sensitivity 

**Authors**: Haitian Zhong, Ziyang Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.50924)  

**Abstract**: How far can early measurements predict reasoning accuracy? We evaluate 48,000 native thinking outputs from two Qwen checkpoints on MATH and GSM8K, with 500 questions per task and 3 seeds. With four short anchors in this setting, sigmoids outperform flat tails on MATH and logit gives the lowest mean error on GSM8K. We fit curves on short prefixes and test them on longer prefixes of the same questions. We rescore the same traces at each token cap. Without intervention, doubling the cap from 4096 to 8192 raises strict accuracy by 22.3 to 29.8 percentage points. At 4096, closing unfinished blocks and prompting for an answer adds 33.5 to 65.0 points over unassisted readout. On MBPP, changing how a sandbox treats self-tests reverses the sign of a budget gain on identical programs. 

---
# CAWSA: Learning Robust Token-Probability Aggregation for Long-Form LLM Uncertainty 

**Authors**: Gaia Shen, Lihu Chen, Joe Stacey  

**Link**: [PDF](https://arxiv.org/pdf/2612.50922)  

**Abstract**: Robust uncertainty quantification (UQ) for long-form LLM generations remains challenging, as uncertainty signals are spread across many tokens. Unsupervised methods aggregating token probabilities are effective for short-form generations, but degrade on longer outputs, where no fixed aggregation rule works well across tasks and models. Supervised hidden-state probes perform well in-distribution (ID), but degrade quickly when tested out-of-distribution (OOD). To address this, we propose Constrained Activation-Weighted Surprisal Aggregation (CAWSA), an intermediate approach that retains token probabilities as the underlying uncertainty signal, but learns from hidden states how to aggregate them into a robust uncertainty score. We introduce ProbeDriftLong as a comprehensive evaluation framework to test the performance and robustness of CAWSA, including under challenging OOD settings that measure generalisation across question answering, summarisation and factual writing tasks. We find that CAWSA, which learns only the aggregation weights from labels, outperforms all training-free probability-based baselines across three models, both ID and on mean OOD. Moreover, CAWSA can easily be used as the token-probability component of existing hybrid methods, which combine probability-based scores with supervised probes. Combined with a hidden-state probe, it achieves the highest mean OOD performance among the methods we evaluate, improving on the strongest probe baseline by 8% (PRR 0.308 to 0.333). 

---
# To Wait or Not to Wait: When Timely Replies Matter for Interactive Agents 

**Authors**: Qiang Ma, Zhiyuan Wang, Ziyuan Qin, Lequan Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.50894)  

**Abstract**: As LLM agents execute multi-step tasks, human oversight shifts to high-level intent and mid-course correction, making when to wait for feedback a central decision. Always waiting adds latency, whereas committing early risks errors; yet early commitment only delays a reply rather than discarding it. We formalize this Wait-vs.-Delay boundary and audit when waiting pays off across stopping games (GuessWhat?!), three dialogue corpora with five LLMs, and closed-loop ConvLab-2 simulation. Three gates shape wait utility: reply invariance and user repair determine whether extra waiting adds value, whereas scoring granularity sets concentration rankings and gain amplification. Under reply invariance, exact counterfactual pruning cuts 51.4% of waits for Qwen3-4B (41.9% for a GRU) with zero decision changes. On CrossWOZ, concentrating waits beats deployable selectors by 11.6-15.7 points for fine-tuned LLMs under slot-exact scoring, yet reverses to a 13.8-17.8 point loss without slots. In ConvLab-2, curbing repeats lifts Qwen3-4B's second-wait finish gain from -1.3 to 19.3 points while raising slot-fill gain to only 3.2 points; concentration then adds no significant gain yet opens a 32-37 point waited-vs.-unwaited gap. Timing audits should therefore check reply invariance, scoring granularity, user repair, and between-arm gaps. 

---
# Mentioned Is Not Requested: An Action Gate for the JARVIS Desktop Assistant 

**Authors**: Ch ASV Raghavendra Rao, Yashwanth Devavarapu, Rakshitha Ireddi  

**Link**: [PDF](https://arxiv.org/pdf/2612.50885)  

**Abstract**: A user tells a computer, "Lock the screen, wait, no don't", and it locks anyway. Another asks, "How do I turn on Bluetooth?", and instead of explaining, the assistant switches Bluetooth on. In both cases the assistant understood which feature was being talked about. What it missed is that nobody was asking for it. As assistants move from answering questions to controlling computers, this small misunderstanding can close a document, send a message or shut down a machine. JARVIS, an open-source Windows assistant, shows how easily this happens. It makes no mistakes on its own project's benchmark, yet on new messages it acted on 15.2% of those that called for no action. Replacing its hand-written rules with a large language model (LLM) improves understanding, but caution then depends on the model: across three LLMs, between 2.8% and 25.4% of such messages in a second, unseen set still triggered an action. This paper adds an action gate to JARVIS, a small layer between understanding a sentence and acting on it. It checks whether the action is wanted now, how the sentence is worded and how risky the action is, and then acts, asks the user, or does nothing. On 1,088 messages not used in its design, all three LLMs dropped to 1.6-2.7% false actions with no measurable loss of correct requests, and the gate never lets a high-risk action run without confirmation. The gate still asks more questions than it needs to, and most no-action test messages were written by LLMs rather than people. These weaknesses shape the next version of JARVIS. One lesson already applies to any assistant: before acting, ask whether the user wants it now, and always confirm what is risky. 

---
# From Signs to Steps: Three Levels of Auditing Teacher-Guided Policy Updates 

**Authors**: Sanjeda Akter, Ibne Farabi Shihab, Oishee Debnath  

**Link**: [PDF](https://arxiv.org/pdf/2612.50821)  

**Abstract**: A teacher can score one response correctly while assigning a wrong centered update direction elsewhere in its group. We audit the agreement of centered signs with verified answers, the loss added by the incoming gradient beyond a zero-gradient optimizer step, and the full step's effect relative to its starting checkpoint. On Level 3-5 MATH, a single response understates group error by 9.2 percentage points for Qwen and 6.6 for Llama, conditional on 57 and 53 eligible groups. Across three seeds on RACE and CommonsenseQA, stricter gating lowers Qwen's sign errors while raising native choice loss by 0.378 and 0.800 nats. Scaling logits on independent questions reduces both gaps to about 0.03 nats. On identical RACE training questions, the native loss contrast reverses in both families. Among 93 active proposals from twelve FP32 optimizer histories at the training rate, comparing the full step with the zero-gradient step and comparing it with the starting checkpoint give different harm verdicts 22 times. In a separate six-history audit, a screen reproduces its panel with 4.6% fewer paired evaluations including validation. The panel census still disagrees with independent questions on 59 of 384 proposals. 

---
# LoopDive: Cross-Depth Coupling for Speculative Decoding in Looped Transformers 

**Authors**: Muhan Xiao, Shijian Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.50820)  

**Abstract**: Looped language models reuse the same layers across depth, allowing a speculative decoder to verify one block while drafting the next. Starting early requires anticipating how many proposals the verifier will accept and which token it will emit next. Guessing this boundary incorrectly wastes the draft, while waiting leaves less time to prepare it. We introduce LoopDive, a speculative decoder built on the observation that a boundary can be hard to predict yet easy to preserve. Many boundaries may be plausible even when their probabilities barely change with depth. LoopDive previews the boundary midway through a verification stage and drafts in the remaining calls. During sampling, it keeps the sampled boundary whenever its probability exceeds a retained uniform height, maximizing uninterrupted agreement across consecutive checks while preserving exact autoregressive sampling. With identical drafter weights and runtime on Huginn, geometric mean speedup over autoregressive sampling rises from $7.32\times$ for LoopMax to $8.80\times$ for LoopDive. 

---
# StreamAffect: Reading Emotion from a Language Model While It Writes 

**Authors**: Wentao Liu, Siyu Song, Biao Yuan, Yu Zhang, Youjia Li, Xiaokun Wang, Min Ji, Ji Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.50764)  

**Abstract**: Emotion moves within a reply. A speaker can open in regret, smile a clause later, and close with care, yet emotion analysis usually gives the finished text one label. We study streaming expressed-emotion analysis: after every token, name the emotion the wording conveys, with its valence, arousal, and intensity. We annotate StreamAffect-1000, 1,000 Chinese-dominant replies with 3,088 character-aligned emotion spans. At least two categories appear in 76.8% of replies, and even the best single label per reply is wrong for 31% of characters. To follow this movement, we read the language model itself. DH-MCR, a causal readout with about 8M parameters, turns the hidden states of a frozen model into an emotion trajectory and a judgment of the finished reply. On Qwen3.8-27B it reaches 53.34 character-aligned macro-F1, 6.40 points above the strongest encoder that re-reads every prefix (95% CI [4.33, 8.38]). Its lead on finished replies also holds on 150 independently labeled replies, although readers agree only modestly ($\kappa=0.39$). On Qwen3.5-2B its accuracy is on par with the encoder. Because the states already exist, the readout adds 3.0-4.1% to generation time at 27B, and replies finish 9.2-10.5% sooner than with the encoder at 27B and 23.7-26.3% sooner at 2B. 

---
# Encoding Is Not Control: Which System-Prompt Rules Do Hybrid LLMs Read from Their Recurrent State? 

**Authors**: Ariste Yougbaré, Eric Kambiré  

**Link**: [PDF](https://arxiv.org/pdf/2612.50760)  

**Abstract**: Hybrid language models keep a KV cache in only a few attention layers and summarise the rest of the context in a fixed-size recurrent state, which makes it tempting to evict old tokens, including the system prompt, from the attention cache and rely on the state. We ask which system-prompt rules a hybrid actually reads from that state. Swapping states between prompts cannot by itself tell whether the state is sufficient, merely necessary, or useful only together with attention. We introduce a factorial form of position-aligned cache surgery: the state and the attention KV each come from a context with the target rule, a neutral rule, or a contrary rule, and an interaction contrast separates four regimes (recurrent-dominant, KV-dominant, cooperative, redundant). Across seven hybrids from four developers, language rules are recurrent-dominant in Qwen3.5-4B and 9B, cooperative at 2B, in OLMo-Hybrid and in Nemotron, and KV-dominant in Granite. Eight to sixteen heads in the third quarter of the recurrent stack are necessary and sufficient for the language in Qwen3.5-4B while the system prompt is visible. Capitalisation, literal prefixes and instructed personas are read from the KV cache, alone or together with the state. Linear probes on the state decode the requested language through unseen paraphrases and negations at 100% in all four probed models, including Granite, which reads the language from its KV cache, so encoding is not control. On 150 System-IFEval prompts, the state alone stays within two points of a neutral prompt, while the KV alone recovers 44-84% of the prompts the intact model satisfies. For cache design, the rules of the system prompt must stay pinned in the attention KV of hybrid models, but the rest of the prompt need not. 

---
# FIRMAS: An Evidence-Grounded Multi-Agent Review System for Quantamental Equity Allocation 

**Authors**: Loris Bergeron, Jérôme François, Radu State, Jean Hilger  

**Link**: [PDF](https://arxiv.org/pdf/2612.50755)  

**Abstract**: Large Language Model (LLM) agents can write investment reviews at scale, but claims in their reports lack reliable links to evidence. We introduce FIRMAS, a Financial Investment Review Multi-Agent System. Its 14 LLM agents, from investment analysts to an investment committee, write quantamental stock reviews that combine quantitative models with fundamental analysis. Each claim is linked to retrieved evidence. Two evidence guardrails check analyst notes and the reports synthesized from them. They flag documents with unsupported or contradicted claims. The unsupported share rises from 2.1\% of notes to 10.6\% of reports, suggesting amplification during synthesis. A deterministic rule turns each committee brief into portfolio weights, so every weight remains traceable to claims and evidence. In a 52-week 2025 backtest of 15 European large-cap stocks, FIRMAS improves momentum selection, and the portfolio outperforms momentum (MOM) after transaction costs. Cumulative returns are 58.03% net and 74.19% gross, versus 34.18% and 37.25% for MOM. Risk-adjusted returns also exceed those of all other benchmarks. Estimated LLM inference costs total EUR 21.91 across all layers, about EUR 0.03 per brief. FIRMAS is publicly available. 

---
# The Universal Alphabet: LLMs' Solution to Multilinguality 

**Authors**: Aadi Palnitkar  

**Link**: [PDF](https://arxiv.org/pdf/2612.50743)  

**Abstract**: Large Language Models (LLMs) have, as they have grown larger, come to perform well across many languages. The best current LLMs perform very well on a wide variety of multilingual benchmarks, but we do not know how they manage to cope with these varied languages, with all their varied structures and ways of writing. Some sharing of representations across languages has been found, even early in pretraining, along with some language-specific representations, and a shared space is developed and expanded as pretraining continues. In this work we investigate how much is shared by looking at the smallest unit of writing, the letter, and testing (by replacing the "a" state in an "apple" input with that of a "b", or of the Cyrillic letter Be) whether LLMs treat a letter in one script the same way as the corresponding letter in another script. We find this does not happen much (43% within a script vs. 5% across scripts at step 5k in OLMo 3 7B) to begin with for letters from other scripts, but eventually (over 90% for OLMo 3 7B, OLMo 2 7B and Amber 7B) it does. And the cosine similarities of corresponding letters across scripts increase over the course of training (in OLMo 3). We also train some 34M-104M parameter models with and without paired data (the same text in both scripts) and see that when the scripts carry different languages, only the paired-data models reliably develop this universal alphabet. 

---
# PURGE: Extreme MoE Pruning via Joint Reconstruction with Functional Token Weighting 

**Authors**: Ruslan Berdichevsky, Oded Ovadia, Elad Ben-Zaken, Roei Zigelman  

**Link**: [PDF](https://arxiv.org/pdf/2612.50731)  

**Abstract**: Leading language models increasingly use sparse mixture-of-experts (MoE) architectures, which can shift the bottleneck from computation to memory, and expert pruning can relieve it at a potential cost to accuracy or generalization. We introduce PURGE, a reconstruction-driven method for joint expert selection that accounts for native rerouting and gate renormalization. For each layer, PURGE solves a convex relaxation of a streaming quadratic surrogate that is exact for single and paired deletions and needs only two additional expert evaluations per token, then refines the selection with greedy swaps under native rerouting. The reconstruction objective supports functional token weighting, allowing each token's contribution to depend on its role in the response. Guided by our empirical observations, we exploit this flexibility to balance reconstruction across reasoning and answer tokens and to emphasize reasoning-transition positions. Under extreme pruning, PURGE outperforms the evaluated baselines in mean task retention without retraining. 

---
# Predicting Answer Changes after Context Edits in Mamba and Transformer 

**Authors**: Md Najmus Swaqeeb, Ibne Farabi Shihab, Abu Sa-Adat Mohamed Moon-Im Al Ahsan, Raiyan Ahmed, Sanjeda Akter  

**Link**: [PDF](https://arxiv.org/pdf/2612.50727)  

**Abstract**: When will a context edit change a language model's answer, and which edits should an auditor with limited time test first? We study both questions on Mamba models and Transformers, using two signals from the original prompt: the margin, or score gap between competing answers, and its derivative, which estimates how an edit moves that gap. On new fact swaps, the derivative calls 195 and 190 of 216 outcomes correctly at two Mamba-1 checkpoints, against 147 and 167 when it leaves out the competing answer. On LAMBADA the margin alone, which needs no gradient, finds more changed answers than uniform selection on all four models. Ordering questions and ordering edits behave differently. On ARC-Challenge, at least one edit makes Qwen2.5-7B's correct answer wrong on 47 questions. Ordering questions by predicted risk places 31 of them in the first 100, against 12.12 on average in random order. Ordering the edits often finds more failures at the first edit tried. But under our one deadline rule it is not shown to confirm more than a fixed, unranked order: every paired interval includes zero. An edit ranker should be judged against that order, on the same clock. 

---
# Which Research Ideas Get Tested? Evidence from 98 NLP Proposals and 43 Project Reports 

**Authors**: Zhenyu He, Yonghao Lu, Yiming Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.50722)  

**Abstract**: How many distinct research directions are tested when researchers carry out proposals written by humans or generated by large language models? We reanalyze 98 proposals and 43 follow-up reports from a public NLP study. Grouping proposals by intervention and target outcome yields 71 research routes. The reports represent 37 routes and directly test 31 (43.7%). Under a rule assigning one focal route to each report, the report count alone leaves at least 28 routes uncovered. Repeated coverage accounts for six more, and six represented routes have no direct test. Routes with multiple proposals are tested more often than singletons. An exact comparison that holds the number of direct tests from each source fixed gives 30.70 routes in expectation under uniform sampling, close to the observed 31. Allowing every disputed route and test label to take either value recorded in two AI-assisted coding passes gives a coverage range of 34.7% to 48.5%. These findings show how limited follow-up and repeated proposals can shape observed coverage without establishing preferential selection or the value of untested ideas. 

---
# Measuring and Improving Linguistic Competence in Minority Languages: A Case Study for Basque 

**Authors**: Jon F. Apaolaza, Izaskun Aldezabal, Inigo Lopez-Gazpio, Eneko Agirre, Mikel Artetxe  

**Link**: [PDF](https://arxiv.org/pdf/2612.50701)  

**Abstract**: The linguistic competence of LLMs can significantly affect minority-language communities like Basque. Unlike with major languages, frequent non-standard usage can contaminate training data and compromise standard methods for building benchmarks of these capabilities. In this paper, we introduce the Basque Acceptability Test (BAT), a high-quality linguistic competence benchmark derived from official proficiency resources, alongside robust methods to assess the generative linguistic competence of both base and instruction-tuned models. Our experiments reveal that instruction post-training generally degrades this competence, and we thus propose a continued pre-training approach using high-quality data to enhance it. Furthermore, we find that general-purpose benchmark performance is not a reliable proxy for generative linguistic competence, that generative and discriminative competencies capture distinct aspects of model behavior, and that reasoning improves discriminative competence, mainly for proprietary models. 

---
# What Benchmarks Measure and What They Miss: LLM Evaluation as Technical and Governance Infrastructure 

**Authors**: Hadi Al Khansa, Chaymaa Abbas, Mariette Awad  

**Link**: [PDF](https://arxiv.org/pdf/2612.50644)  

**Abstract**: As Large Language Models (LLMs) become more capable and are increasingly used in practical applications, reliable evaluation becomes more important. Benchmarks are the main method used to compare models across commonsense reasoning, knowledge, mathematics, summarization, programming, and more recent reasoning tasks. However, the results presented by benchmarks are highly dependent on the benchmarks selected and on the way the evaluations are performed.
In this review, we first study how LLM benchmarks evolved from standard NLP tasks to more challenging reasoning and real-world problems. We show that newer benchmarks have increased the difficulty of evaluation, but problems such as saturation, data contamination, and sensitivity to evaluation settings are still present. We then examine six major leader-boards and show that they use different benchmark sets, few-shot settings, answer extraction methods, and scoring metrics. Therefore, the standardization provided by leader-boards remains limited. We also discuss important properties that are not captured well by capability scores alone, including reliability, factuality, safety, fairness, multilingual performance, calibration, agentic behavior, and deployment outcomes. Based on these observations, we present a three-layer framework for LLM evaluation infrastructure. The first layer concerns the governance and maintenance of benchmarks, the second concerns evaluation protocols, and the third concerns how evaluation results influence model development, selection, and deployment. Finally, we present recommendations for future evaluation ecosystems, including multidimensional reporting, transparent evaluation settings, and evaluations that better match the intended deployment conditions. 

---
# EasyMem: Making Long-Term Conversational Memory Easier for Smaller Language Models 

**Authors**: Beichen Huang, Zongxi Li, Haoran Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.50633)  

**Abstract**: Existing conversational memory architectures rely heavily on strong LLMs for history rewriting, retrieval planning, and exact reasoning. This dependence creates a sharp mismatch when one smaller local model must handle both memory construction and question answering. Across ten settings spanning three open-weight families, five published memory systems underperform raw-turn retrieval in 39 of 50 comparisons, including 13 of 15 at compact 1.7B-4B scales. We introduce EasyMem, which keeps bounded semantic interpretation in the local model while shifting verbatim storage, retrieval control, and formal verification to deterministic modules. EasyMem stores all turns verbatim alongside selective human-turn anchors, fuses both views without LLM planning, and combines a one-token semantic router with deterministic temporal alignment, participant scoping, and conditional symbolic verification. Across all ten settings, EasyMem improves over raw-turn retrieval by 2.2-13.2 percentage points and leads each setting's strongest external temporal baseline by 5.3-24.8 points, reaching up to 84.6% on LoCoMo and 81.8% on LongMemEval-S. Even at compact scale, end-to-end Qwen3-4B reaches 81.3% and 74.6%, beating every evaluated 8B external baseline. Code is available at this https URL. 

---
# Sycophancy as Reweighting: An Interpretable Model of How LLMs Yield to Users 

**Authors**: Daisuke Kikuta  

**Link**: [PDF](https://arxiv.org/pdf/2612.50619)  

**Abstract**: LLM sycophancy refers to the tendency of large language models (LLMs) to change their answers to agree with users. Due to the stochastic nature of LLM outputs, sycophancy itself is probabilistic. In particular, our preliminary analysis reveals that LLM sycophancy is anchored to the LLM's own initial answer distribution. Based on this finding, we introduce a two-stage probabilistic model that decomposes the influence of user suggestions through a reweighting factor on the LLM's initial answer distribution. The model separates the tendency to reconsider an initial answer, the preference for retaining it upon reconsideration, and the influence of the suggested option and its correctness. Finally, we present new insights into LLM sycophancy revealed by our model, including that LLMs with similar switching rates can differ nearly an order of magnitude in how strongly they up-weight the suggested option, and that the effect of who makes a suggestion varies across LLMs. Our code is available at this https URL. 

---
# Shared Coordinates Between Names and Attribute Concepts in Language Models 

**Authors**: Wenxuan Zhang, Hailiang Yang, Yang Cao, Yonghe Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.50594)  

**Abstract**: Given a person's name, language models can often recall facts such as their birthplace and occupation. Prior work has shown that these attributes can be decoded from name representations. Yet how does the model's representation of Marie Curie's occupation relate to its representation of physicist in isolation? The results show that names and the corresponding attribute concepts share coordinates. The same concept coordinates can identify the attribute values a model associates with a person without a learned mapping and, when written into another person's name representation, change the model's answers about those attributes. This approach achieves substantially higher reading accuracy and intervention success rates than the respective baselines. Combining the concept coordinates of seven attributes substantially improves recall of a person's name among candidates, even though the name is absent from the attribute profile. Shared coordinates thus help explain how language models encode multiple attributes in a single name representation and provide a simple and effective way to edit those attributes. 

---
# Valid but Not Intended: Evaluating AI Payment Agents on English, Hausa, Nigerian Pidgin and Code-Switched Instructions 

**Authors**: Mahmud Isa Yola  

**Link**: [PDF](https://arxiv.org/pdf/2612.50560)  

**Abstract**: AI agents are starting to make payments from messages typed in everyday language. Transaction rules can check that such a payment is valid: the payee is saved, the balance covers it, the limit holds. They cannot check that it is what the customer meant. We tested six current models as payment agents on 120 matched scenarios in English, romanised Hausa, Nigerian Pidgin and code-switched messages, with the three non-English versions written by native-speaker teams. A simulated bank recorded separately what the agent understood, what it proposed, what the rules allowed and what reached the ledger. The study was registered before the main run. In 2,880 first answers the agents proposed 16 wrong payments, and the simulated rules stopped none of them. Each one was valid but not intended, and a customer who confirms without checking would have paid all 16. Fourteen of the 16 came from instructions that called for a question first, a situation in which agents asked in 89% to 93% of cases. We detected no difference between English and the other three language conditions in how often agents misread an instruction: the 95% intervals for the differences lie between -2.0 and +3.2 percentage points. A test that asks only whether a payment is valid would have passed every wrong payment in this study. Agents that move money should also be tested on whether the payment is the one the customer asked for. 

---
# A Codebook for Benchmark Lineage: Coding What Changes When a Benchmark Is Built from Another 

**Authors**: Xinyi Liu, Ziqin Xu, Jiaguo Feng, David A. Smith  

**Link**: [PDF](https://arxiv.org/pdf/2612.50530)  

**Abstract**: New benchmarks are often built from older ones. Their items are selected, translated, reformatted or relabelled, increasingly with the help of language models. Existing documentation frameworks mainly describe where a benchmark's data came from and under what licence. We present a codebook that records what each derivation step changed about the evaluation. Each step is an edge between two nodes. The two ends are compared on 16 dimensions grouped into research scope, input, output, task and evaluation. The target construct is compared as one of seven relations, such as narrower or broader. The edge records the source split, 11 derivation operations, whether the meaning of the input changed, and which construction steps used a language model. Twelve of the 16 dimensions were admitted with a published derivation that changed them while neighbouring dimensions stayed fixed. We describe how the codebook was built, including a log of 50 rules for hard cases. We then apply it to 48 benchmarks with 1,422 edges. The coded fields can locate test items drawn from an upstream training or development split and show which derivations changed what a benchmark measures. Language-model agents drafted the codes, and humans reviewed them in 51,615 judgements, of which 94.4% marked the coded field correct. We also report signs of automation bias in review and an independent double coding of 110 edges. Mean Brennan-Prediger kappa was 0.88 between the two annotators, and 0.81 and 0.82 between each annotator and the reviewed codes. 

---
# Measuring Stochastic Events in a Press Archive with Local Open-Weight Models: Validation without Human Labels 

**Authors**: Bastián González-Bustamante  

**Link**: [PDF](https://arxiv.org/pdf/2612.50527)  

**Abstract**: Research on cabinet politics treats protests, economic crises, scandals and natural disasters as shocks that can destabilise governments, but comparable event histories for presidential democracies are scarce and costly to code by hand. This paper examines whether open-weight language models deployed locally can measure these events in a historical press archive, and how such measures can be validated before human labels exist. I used one model to code 4,823 country-pages of the Latin American Weekly Report on Brazil, Venezuela, Costa Rica and Mexico (1980-2019), selected by a classifier that predicts calls for ministers' resignations. In addition, six models coded a sample of 240 pages, on which each model was compared with the consensus of the other five in order to choose the deployed model and correct its country-year shares. The results show that the evidence depends on the event. The measure of economic crises has the strongest support: it is stable across prompt variants, tracks recession years and rises in all five documented crises, although its agreement with the consensus (F1 = 0.62) falls short of the 0.7 criterion. Protests and scandals pass two of the four checks each, and the external check of scandals is partly circular. Natural disasters are too rare in these pages to be compared with the consensus, and their measure misses most of the documented episodes. The paper contributes a design in which one consensus of local models serves to choose, evaluate and correct a measure, and four checks show, event by event, how much evidence stands behind it. These checks do not establish accuracy, so the measures still need human coding before they enter substantive models. 

---
# What Aggregate Accuracy Hides in Multimodal Agent Memory 

**Authors**: Congwen Liang, Quan Zhou, Yaoyu Jiang, Zijun Long  

**Link**: [PDF](https://arxiv.org/pdf/2612.50504)  

**Abstract**: A single end-to-end accuracy mean has become the de facto gold standard for multimodal agent memory. Yet one summary score conflates mismatched setups, cancels opposing answer changes under aligned conditions, and hides errors across storage, retrieval, and reasoning. Direct inspection of stored textual claims neither generalizes across graphs, layered summaries, and visual pointers nor captures how retrieved images and text interact under bounded budgets. We introduce MM-MemAudit, an intervention-based framework that locates failures by testing how answers change under matched cutoffs and budgets, controlled image loads, and direct ground-truth history. Evaluating 11 systems and three open vision-language models across four benchmarks uncovers bottlenecks at every stage. In storage, once aligned cutoffs and captioners remove ranking reversals, five 8B summarization agents spend 3-4x as many write tokens across benchmarks yet fail to beat source-preserving LiteReopen across 20 comparisons, while raw pointers remain competitive under an 8K online cap. During retrieval on 8B WorldMemArena, raw frames raise mean accuracy by only 0.6 percentage points yet flip 20.8% of answers, with 76.5% canceling within subtasks. Controlled load tests show frames recover visual details but disrupt queries solvable from text alone. We therefore retrieve images only when text-only answers abstain, invoking images on 21.2% of queries while outperforming text-only and always-image retrieval by 2.8 and 1.7 percentage points on 2,987 held-out WorldMemArena queries. Finally, even when we supply completed state-transition histories directly on 8B WorldMemArena, 69%-83% of each system's errors persist. MM-MemAudit moves evaluation beyond single-score rankings toward answer-change and ground-truth history checks, guiding systems to preserve raw records, retrieve images selectively, and strengthen state reasoning. 

---
# TARJMAN: An Algerian Dialect to Modern Standard Arabic Translation Corpus and Models 

**Authors**: Soumia Bouyahiaoui, Nesrine Abdelhak, Isra Benchoufi, Bouchra Manar Benkehil, Nihal Hocine  

**Link**: [PDF](https://arxiv.org/pdf/2612.50431)  

**Abstract**: Algerian Arabic (Darija) is widely spoken but has few parallel resources linking it to Modern Standard Arabic (MSA), which limits machine translation and access to formal content for its speakers. We present TARJMAN, a parallel corpus of 35,287 Darija-MSA sentence pairs (206,670 Darija and 214,617 MSA whitespace tokens, with short sentences of about six tokens on average). The pairs come from a crowdsourcing platform, public online text, existing academic resources, and translations produced by the authors; about 90% of them are human-translated. Because Darija is often written in Arabizi, we transliterate it into Arabic script and normalize the text, and we examine the effect of two normalization steps on a 5,000-pair subset. We fine-tune four models for Darija-to-MSA translation on an 80/10/10 split: AraT5, Adab, Qwen2-7B-Instruct, and Llama-3.2-3B-Instruct. AraT5 obtains the highest scores on the test set (BLEU 18.07, ChrF 40.31, ChrF++ 37.95), and Adab is very close (BLEU 17.81, ChrF 40.18, ChrF++ 37.94), while the two general-purpose LLMs score much lower (BLEU 3.35 and 4.37). The corpus is publicly released under the CC BY-NC 4.0 license at this https URL. 

---
# Share the Cache, Rewrite the State: Early-Exit Prefill for Hybrid Linear-Attention LLMs 

**Authors**: Yunjia Xi, Di Yin, Qiang Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.50393)  

**Abstract**: Hybrid linear-attention models replace most full-attention layers with linear attention to cut decoding KV-cache memory, yet long-context prefill still propagates every prompt token through all layers. Cross-layer cache sharing enables early-exit prefill at an intermediate layer, but existing designs target only full-attention or sparse-attention models. On hybrid linear-attention backbones, directly sharing their recurrent states degrades quality. Full attention has a bilinear readout whose query and output projections can absorb cross-layer KV differences, whereas a linear-attention state is a lossy compression whose discarded information cannot be recovered at readout. We therefore introduce HyBridge, where full-attention layers share the KV cache and linear-attention layers independently rewrite their states. This allows prefill to exit early at the split point while cutting the KV cache in half. We implement this early-exit prefill engine in SGLang, achieving a 1.95x prefill speedup at 1M context and a 1.83x gain in online serving throughput. Across four model scales from 1B to 9B, HyBridge consistently achieves lower language modeling loss than iso-compute baselines, while matching or outperforming them on general and long-context benchmarks, and further scales to a 32B model with consistent loss and downstream gains. 

---
# Preserving decisions when shortening rating scales in language evaluation benchmarks 

**Authors**: Bin Wen, Xinyu Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.50351)  

**Abstract**: A benchmark can retain a separate annotation from every judge and still lose the distinctions that users need. We examine this problem when a five-point rating scale is shortened to four categories for release. Using fixed language model judgments, we compare all four adjacent merges and evaluate the selected mapping on held-out sources. Seven models rated 277 research ideas in the Research Idea Novelty Judgment Benchmark. Four models rated 800 SummEval summaries on four dimensions. Merging scores 3 and 4 maximized exact agreement in every training fold, raising agreement on held-out sources by 30.31 and 20.43 percentage points, respectively. For a user selecting ratings of at least 4, this merge concealed 91.44% and 62.29% of disagreements across the threshold. A decoder given only the released category reconstructed 21.87% and 29.27% of individual decisions incorrectly. Within SummEval, the share of conflicts concealed ranged from 40.43% for fluency to 93.30% for coherence. Protecting the threshold before choosing a merge preserved every decision while still increasing agreement in both resources. We provide a reproducible audit of all 16 contiguous partitions and a worked example of how to document which decisions a release supports. 

---
# When Memory Misleads: Learning Task-Conditioned Applicability for Reliable Conversational Memory 

**Authors**: Beichen Huang, Zongxi Li, Haoran Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.50226)  

**Abstract**: Long-term dialogue assistants retrieve past turns across sessions, but semantic relevance does not determine whether or how a memory applies when ownership, participation, or revisions shift. Overlap-based pruners pass inapplicable turns, whereas LLM filters over-prune history or add high latency. Probing ten models across four architectures uncovers Late-Layer Applicability Collapse: although late reranker layers specialize for relevance ranking, final layers lose role separability relative to intermediate layers. We propose Task-Conditioned Applicability Learning (TCAL), which trains an intermediate-layer branch on decontaminated synthetic counterfactuals to classify seven pragmatic roles while preserving the frozen ranking. TCAL filters and selectively tags surviving memories and invokes a shared-trunk verifier for preference retractions. Across 9,076 official tasks on four public benchmarks and two LLMs, TCAL cuts Qwen3.5-27B BenchPreS misuse from 76.5% to 2.8% while lifting appropriate application to 83.6%. It improves the four-benchmark average over the strongest competing filter by 7.39 points on Qwen and 3.80 on Mistral-Nemo-12B at +11.6 ms overhead, keeping overall accuracy on LoCoMo and PersonaMem-v2 within 1.5 pp of unfiltered retrieval. 

---
# E-CONAN Framework for Evaluating Textual Generative Models 

**Authors**: Khloud Al Jallad, Nada Ghneim, Ghaida Rebdawi  

**Link**: [PDF](https://arxiv.org/pdf/2612.50213)  

**Abstract**: Evaluating large language models (LLMs) remains a significant challenge, as conventional lexical evaluation metrics often fail to capture semantic equivalence and linguistic variations in generated text, while human evaluation remains costly, subjective, and difficult to scale. Building on our previous work introducing E-CONAN, a semantic evaluation framework initially developed for text simplification, this study extends the framework to a broader range of generative language tasks and investigates its applicability across different languages. E-CONAN leverages Large Language Models for Textual Entailment (TE) to assess semantic consistency between generated outputs and their corresponding reference texts. Based on this approach, the framework provides two complementary evaluation metrics: Logical Semantic Accuracy, a binary metric designed for assessing the semantic quality of generated outputs in production environments, and Soft Logical Semantic Logical Accuracy, a confidence-based optimization-oriented semantic evaluation metric for the training phase. To investigate the framework's generalizability beyond text simplification, we evaluated E-CONAN on two additional generative tasks: text summarization and question answering. Furthermore, experiments are conducted using both English and Arabic datasets to examine the framework's applicability across languages with different linguistic characteristics. The proposed metrics are also compared against conventional lexical evaluation measures and human judgments to assess their reliability in capturing semantic correctness. Experimental results demonstrate a correlation between the proposed semantic evaluation metrics and human assessments, while revealing differences between semantic-based and traditional lexical evaluation approaches. 

---
# Teaching LLMs to Know What They Don't Know Before They Try 

**Authors**: Chuang Zhang, Yihao Wei, Zhiming Ma, Henan Wang, Junyi Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.50123)  

**Abstract**: Large language models (LLMs) frequently produce confident yet incorrect answers, particularly after reinforcement learning (RL) post-training. Existing confidence calibration methods either require costly repeated sampling or couple confidence estimation with answer generation, limiting their practical applicability. In this paper, we propose Reinforcement Learning with Confidence Calibration (RLCC), a training framework that teaches LLMs to produce well-calibrated confidence scores alongside their reasoning. Our key insight is that LLMs can learn to assess their likelihood of solving a problem before generating any solution---mirroring the human ability to form an intuitive judgment upon first reading a question. We introduce a group-level L1 confidence reward and prove it is a proper scoring rule, guaranteeing that truthful confidence reporting is optimal. Through a systematic study of confidence placement---before versus after the answer---we show that before-answer confidence achieves calibration quality competitive with after-answer confidence while enabling more efficient inference in routing and cascading scenarios. Extensive experiments across two model families (1.5B--32B parameters) and six reasoning benchmarks demonstrate that RLCC simultaneously improves reasoning ability and calibration, reducing Expected Calibration Error by up to 65% relative to base models (51% relative to standard RL baselines). 

---
# Activation Programming for Reasoning Repair in Language Models 

**Authors**: Hongliang Liu, Hongnian Huang, Tung-Ling Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.50108)  

**Abstract**: A recurring reasoning error can require a different token on each input. Activation Programming (AP) uses Output Perturbation Probing to rank neurons by their activation differences after two candidate tokens, weighted by the gradient of the logit gap. AP applies signed offsets one position earlier, before the frozen model chooses. On 48 new SQL schemas, eight fixed offsets raised correct Qwen2.5-Coder queries from seven to 16, compared with 17 when we supplied the required token. To test what the edit changes after the choice, we replay each candidate with and without the edit. On 240 new Tulu SQL requests, copying AP's newline reproduced 21 of 59 repairs. Supplying a single comma-plus-newline token reproduced 54 and gave 165 correct queries overall against 167 for AP. In a separate study of dense steering on 240 MATH problems, testing the native opening as well as the steered one raised the number of problems with a detected grade change from 44 to 72. 

---
# Can Models Tell When Two Findings Share a Study? Evaluating Scientific Evidence Synthesis with SciLineage 

**Authors**: Xinpeng Qiu, Shouyu Li, Yihu Wang, Zhifeng Liu, Jimin Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.50092)  

**Abstract**: A trial and its follow-up can warrant two citations while contributing evidence from a single study. Can large language models preserve both findings and recognize their common origin? We introduce SciLineage, a benchmark of 2,254 questions across five disciplines that links each required finding to its supporting passages and underlying study. We asked four models to cite and group findings by study. When a report added an observation to an existing study, 2,125 Direct QA answers cited both findings with one study ID each. Of the 734 that earned perfect citation scores, 652 (88.8%) assigned the findings to different studies. We propose EviGrove, which tracks findings within each study and checks what each report adds before selecting citations. With passages supplied, EviGrove cited the original finding without its retelling in 81.76% of Repeat answers, compared with 46.69% for Focused QA. When the second report added a finding, EviGrove cited and linked both findings in 43.10% of answers, compared with 26.24% for Study Grouping. We release the SciLineage benchmark and prompts. 

---
# Prefill-Only Inference-Cost Attacks and Defenses in Reasoning RAG via Conflict-Induced Hesitation 

**Authors**: Chengliang Liu, Liang-Bo Ning, Wenqi Fan, Qing Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.50090)  

**Abstract**: Retrieval-Augmented Generation (RAG) enables reasoning language models to answer knowledge-intensive queries, but it also introduces an inference-cost attack surface in which a single injected passage induces excessively long chains of thought. Existing stealthy cost attacks optimize passages by decoding full responses during reward evaluation, coupling training time directly to output length. We investigate whether signals of extended reasoning can instead be read from prefill activations before decoding begins. From length-matched factual-contradiction and deliberative-style contrasts on an open-weight proxy model, we extract two nearly orthogonal Conflict-Induced Hesitation (CIH) directions. Positive steering along these directions expands response length on held-out reasoning queries, and their prefill projections correlate with clean-relative output-length shifts across five unseen frontier target models without length supervision. Our attack method, Hesitation-Aware RAG Poisoning (HARP), uses this prefill signal as a surrogate reward, accelerating reward scoring by 106.6x and full reinforcement learning by 5.69x while matching a decoded-reward baseline in cost amplification and answer accuracy. Our defense, CIH-Shield, applies the same frozen directions with benign-calibrated thresholds to screen retrieved contexts in 95 ms and isolate flagged passages. It reduces excess output cost by 23%-46% under overt cost and answer-poisoning attacks, and by 5.6%-10.4% under covert RL attacks. 

---
# Turning Disagreement Into Supervision: Clipped-Token Suppression in On-Policy Self-Distillation 

**Authors**: Yuan Lei, Jian Xue, Shun Mao, Hao Wu, Yi Liu, Ke Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.50068)  

**Abstract**: On-policy self-distillation (OPSD) typically gives the teacher privileged access to a reference solution. How can students improve without one? Pointwise clipping turns teacher--student disagreement into supervision, outperforming forward KL more often under stronger initial disagreement. We decompose clipped updates into clipped-token suppression and preference matching among the remaining tokens. Although the teacher assigns clipped tokens higher probabilities than the student does, suppression lowers their logits. On Shortest Path with neutral text, restoring suppression alone at otherwise masked positions raises Qwen3-4B-Instruct-2507 accuracy by 8.4 percentage points, versus 0.5 for preference matching alone. Suppression alone thus recovers most of clipping's early gains. We prove that student entropy bounds suppression strength at each position. Token-level analysis shows that suppression concentrates at high-entropy positions and that teacher predictions guide update locations and directions. Relocating or reversing simplified top-token updates reduces accuracy. Across three procedural tasks, reference solutions offer no consistent advantage over neutral text under clipping. Suppression yields gains over masking on all three procedural tasks and in competition math, with a similar trend on OLMo-3-7B-Think. With or without reference solutions, pointwise clipping can turn local teacher--student disagreement into useful supervision through clipped-token suppression. 

---
# Goal-Directed Language Generation with Born Machines 

**Authors**: Sihan Wang, Di Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.50056)  

**Abstract**: Controllable language generation, the ability to produce fluent text that satisfies explicit requirements, is a fundamental capability for reliable artificial intelligence. Anticipating these requirements is challenging for autoregressive language models because the space of possible future continuations grows exponentially. We introduce BornGuide, a quantum-informed framework for goal-directed language generation that exploits two complementary properties of Born machines. First, interference between complex amplitudes enriches their representational power, enabling expressive probabilistic modeling. Second, their joint-state representation supports conditioning without a prescribed order or direction of inference, allowing information about multiple future requirements to guide present decisions. We harness these properties through a unified Born-machine lookahead score for hard constraints and soft preferences, with an efficient backward tensor-contraction algorithm that is exact under the auxiliary model for compact constraint representations. At matched parameter budgets, complex Born machines achieve higher local predictive fidelity than real-valued matrix product states and hidden Markov models for GPT-2 Large and GPT-2 XL. We demonstrate BornGuide on three important tasks: text infilling, lexically constrained generation, and detoxification. Using the same auxiliary guide, BornGuide outperforms the reported state-of-the-art baselines in generation-quality and toxicity metrics across these tasks. BornGuide demonstrates a physics-for-AI approach to controllable generation, harnessing the principles of quantum physics for tractable future-aware inference without updating language-model parameters. 

---
# Hidden Tokenization Tax in Masked Diffusion Language Models 

**Authors**: Ekaterina Alimaskina, Vsevolod Piskunov, Gleb Molodtsov, Aleksandr Beznosikov  

**Link**: [PDF](https://arxiv.org/pdf/2612.50054)  

**Abstract**: Masked diffusion language models generate text by revealing masked tokens, often several at once. Tokens revealed together can strongly depend on one another, especially when they belong to the same word. We study how tokenization shapes these dependencies and identify words as dependency groups. Revealing one token reduces the prediction loss of its partner more for within-word pairs than for cross-word pairs matched on confidence, exact token distance, and decoding state. During training, independent masking often leaves words partially visible, and models learn to use these fragments. In contrast, during inference, confidence-ordered oracle reconstruction tends to leave words either fully visible or fully masked. Finer tokenization widens this mismatch and increases the loss gap between parallel and sequential reconstruction. Missed within-word conditioning is the largest component of this gap. Motivated by this, we test a simple rule that discourages revealing multiple pieces of the same predicted word in a single decoding step. In text infilling, it improves exact multi-piece word recovery and reduces external-LM conditional perplexity over confidence-based selection and matched shuffled groups. Thus, we motivate co-designing tokenization, masking, and decoding order, especially for multilingual models. 

---
# ReportCLIP: Learning 3D Brain MRI Representations from Full and Partial Radiology Reports 

**Authors**: Junhyeok Lee, Kyu Sung Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.50052)  

**Abstract**: Vision-language models for 3D brain MRI typically align each study with one fixed report text and give no direct supervision for individual findings. Yet a radiology report lists distinct findings across sequences, so reordered reports and single finding sentences remain valid descriptions of the exam. We propose ReportCLIP, which trains one whole-study MRI embedding directly on full and partial views of its report. Report View Sampling draws a new full-report view at every step by reordering sentences and optionally appending Impression. Because recurring normal-anatomy sentences identify no study and shared findings create batch false negatives, Partial-Report Alignment samples non-template Findings subsets and excludes batch negatives whose reports contain them. On the MR-RATE test split, ReportCLIP ranks the correct study first for 25.0% of full reports, against 15.4% for the best baseline on the same studies. Longer context, 3D augmentation, and patch dropout reach 20.5%, and our report-view targets add the rest. From one Findings sentence, ReportCLIP ranks the correct study in the top ten for 18.6% of queries, versus 11.0% without Partial-Report Alignment and at most 9.9% for baselines. Full and partial report views thus improve both whole-report and sentence-level retrieval on a single study embedding directly from raw reports. 

---
# Extraction and Standardisation of Vaccine Reactions from Social Media Using Large Language Models 

**Authors**: Sedigh Khademi, Christopher Palmer, Muhammad Javed, Hazel Clothier, Jim Buttery, Gerardo Luis Dimaguila  

**Link**: [PDF](https://arxiv.org/pdf/2612.50026)  

**Abstract**: Social media offers a complementary source for vaccine safety surveillance, capturing first-person adverse event reports in colloquial language. We present a pipeline that extracts vaccine adverse event mentions from social media posts, together with normalised clinical versions of each reaction, and maps these to the Medical Dictionary for Regulatory Activities (MedDRA). A fixed-logic mapping stage combines exact lexical lookup and SapBERT embedding similarity, with a SNOMED CT fallback, and works unchanged with any extraction model. We compared a commercial model (GPT-5 Nano) with two locally deployable open-weight models (Llama 3.1-8B, Qwen 2.5-7B) on vaccine-related posts from Reddit, Bluesky, YouTube and X. A mapping evaluation, in which an expert checked a stratified, reweighted sample of 283 of the 2,123 unique normalised reactions against their source posts, found 79.1% accuracy at the Lowest Level Term (LLT) and 89.4% at the Preferred Term (PT). Errors split almost evenly between extraction and mapping; with well-formed extractions, PT accuracy reached 94.3%. Accuracy was highest on reactions extracted by GPT-5 Nano (90.5% LLT, 93.0% PT), followed by Llama 3.1-8B (76.4%, 91.2%) and Qwen 2.5-7B (71.6%, 83.2%). An end-to-end evaluation scored all three models against expert annotation of 380 Reddit posts, counting missed and spurious reactions as well as miscoded ones. PT-level F1 was 0.67 for GPT-5 Nano, 0.56 for Llama 3.1-8B and 0.43 for Qwen 2.5-7B. GPT-5 Nano identified 85% of the gold reactions; the two open-weight models together identified 84%. GPT-5 Nano and Llama 3.1-8B lost more reactions at coding than by missing them, whereas Qwen 2.5-7B lost most by missing them. An ensemble of open-weight models could therefore match the commercial model's coverage, offering a practical, privacy-preserving alternative, with coding accuracy the main target for improvement. 

---
# RadCoG: Diagnosing Chest X-Ray Report Generators with a Finding Co-Occurrence Graph 

**Authors**: Junhyeok Lee, Han Jang, Songsoo Kim, Minseo Choi, Kyu Sung Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.50016)  

**Abstract**: Automatic metrics for chest X-ray report generation return one overall score, hiding whether a generator misses co-occurring findings or adds rare findings by association. We introduce RadCoG, a corpus-level diagnostic metric that maps reports onto a training-label co-occurrence graph with a deterministic attribute-aware extractor. It returns RadCoG-Rec for attribute-aware recovery of linked pairs and RadCoG-Assoc for avoidance of false rare findings beside common companions. Rare-finding deletion lowers RadCoG-Rec to 0.333, companion rare additions lower RadCoG-Assoc to 0.069 versus 1.000 under random additions, and swapping errors across studies at fixed label counts shifts the two scores from 0.462 to 0.734 and from 0.064 to 1.000 at identical Macro-F1. Across six vision-language models on two cohorts, every model misses rare pairs more often than common pairs across threshold settings, and five per cohort add rare findings more often beside companions, scoring down to 0.534 on MIMIC-CXR and 0.327 on ReXGradient. Flagged reports carry 1.4 and 2.3 times as many radiologist-counted missed and false findings. On single reports, extractor error counts lead on error-count sets with no further error reduction from per-report graph scores while 26-label F1 leads on preferences, establishing RadCoG as a corpus-level diagnostic decomposition alongside per-report error counts. 

---
# ABForge: Advancing Experimental Reasoning in LLMs from Verification Targets to Controlled Ablation Design 

**Authors**: Cai Xu, Zheyuan Yang, Yilun Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.49973)  

**Abstract**: Ablation studies test which components of a method are responsible for its results. Designing one requires two decisions: what to test, and how to test it with a controlled comparison that changes only the target factor. We formulate these decisions as two tasks, Ablation Objective Identification and Ablation Experiment Synthesis, and present ABForge, a post-training framework for both. ABForge reconstructs complete ablation specifications from papers, recovering the baselines and protocols that ablation sections leave out, and synthesizes reasoning traces with an audit loop: a generator that sees only the task input drafts an answer, and an auditor that sees the full paper critiques it. We train Qwen-3-8B on these traces with SFT and then GRPO with task-specific rewards, yielding ABForge-8B. To evaluate both tasks, we introduce Ablation-Eval, a benchmark of 1,000 expert-annotated instances with target-specific rubrics. On a 200-instance evaluation subset, ABForge-8B improves objective identification from 45.8 to 59.2 and experiment synthesis from 51.8 to 67.8, outperforming all evaluated open-source models released before it, including much larger ones. It also improves over the base model on the external AbGen and AblationBench benchmarks. Removing the audit loop lowers experiment synthesis by 10.3 points. These results point to paper-grounded post-training as a path toward LLMs that design reliable experiments. 

---
# The First Tap Is Personal: Stage-Aware Personalization for Small Mobile GUI Agents 

**Authors**: Jiaxing Zhao, Qian Zha, Jifeng Hu, Shaoteng Liu, Hanwen Wang, Yuzhen Lei, Shuangxue Liu, Haoran Zhang, Hongbin Xie, Xuan Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.49894)  

**Abstract**: Personal mobile agents receive vague requests such as "check the feed" or "play the newest episode", whose meaning depends on this specific user's habits. Existing personalization either injects user history at every step, costing thousands of prompt tokens, or encodes it into per-user weights, which we find often fails to recover what the user means. Analyzing real users' logs on AndroidIntent, we show that the personalization gap of a 4B agent concentrates almost entirely at step-0: once the request is resolved, agents with and without personal context act equally well. We present MiniMe, which separates what is personal in a log from what is shared: one hindsight relabeling pass turns each episode into a vague request that trains shared weights to act under ambiguity, and into explicit evidence that a stage-gated policy reads only at step-0. On AndroidIntent, MiniMe reaches 50.95 user-macro cumulative success rate using 724 prompt tokens per step, outperforming all twelve same-backbone baselines, including retrieval requiring 4.3$\times$ the context, and matching or approaching cloud frontier models given the same retrieval. It runs 5.4$\times$ faster per step than retrieval, stays lossless under 4-bit quantization (51.30 vs. 44.88 for quantized retrieval), and transfers across Qwen3-VL-8B, Qwen2.5-VL-3B, and InternVL3.5-4B; its first-step accuracy carries over to a second benchmark without retraining; replacing a user's history with another user's erases the gain, confirming genuine user-specific personalization. Code: this https URL. 

---
# Stored or Computed? Separating Compositional from Holistic Representations of Binomials in Language Models 

**Authors**: Zachary Nicholas Houghton, Emily Morgan  

**Link**: [PDF](https://arxiv.org/pdf/2612.49875)  

**Abstract**: Language models generalize beyond their training data, yet also retain much of it verbatim. We examine how these two kinds of knowledge, abstract and item-specific, trade off in binomial ordering preferences (e.g., *salt and pepper* vs. *pepper and salt*). Probing the hidden states of 16 language models from five families, we find that models learn abstract ordering preferences, but that a binomial's relative frequency in training predicts their preferences beyond these, more strongly for frequent binomials. Zeroing out cross-word attention, which restricts representations to an additive function of the two words, mitigates but does not eliminate this item-specific influence, suggesting that lexical representations themselves encode some phrase-level information. Training checkpoints further suggest that item-specific knowledge shifts the lexical representations before the phrasal one. 

---
# Externalization: spectral encoding of morphosyntax, parameter setting, and vocabulary insertion 

**Authors**: Isabella Senturia, Matilde Marcolli  

**Link**: [PDF](https://arxiv.org/pdf/2612.49870)  

**Abstract**: This paper develops some aspects of Externalization within the mathematical model of Minimalism in generative linguistics, where Externalization is broadly understood as the bridge between the universal core mechanism of structure formation (Merge action on workspaces) to language specific parametric filtering, planarization, and vocabulary insertion. We encode the syntactic and morphological objects, through spectral graph theory applied to the leaf-distance-matrix (for the syntactic case) and vertex-distance-matrix (for the morphological case), as points in Euclidean spaces, so that the filtering by syntactic and morphological parameters can be implemented as separation of points via hyperplane arrangements. In order to incorporate word-order parameters in syntax and ordering of morphemes in morphology, we use the sign structure of the spectrum to also encode choices of planar structures. The tree-size limits to the faithfulness of the spectral embedding are compatible with reasonable bounds on the size of typical structures needed for setting parameters by positive examples in a learning process. We use our previous model of the syntax-morphology interface as a way of modeling the combined filtering action of syntactic, morphological, and morphosyntactic parameters and vocabulary insertion as a morphology-vocabulary correspondence in Externalization, compatible with a refinement of the syntax-morphology correspondence described in our previous work. 

---
# Emergent Abstract Word Order Preferences in Language Models and Humans 

**Authors**: Zachary Nicholas Houghton, Kenji Sagae, Emily Morgan  

**Link**: [PDF](https://arxiv.org/pdf/2612.49844)  

**Abstract**: The rise in usage of large language models has brought with it many questions regarding how human-like their abilities are. One question is to what extent they're actually learning anything aside from surface-level probabilities of their training data. In the present study we examine their abilities to learn abstract ordering preferences of binomials in English (e.g., cats and dogs vs. dogs and cats). In Experiment 1, we extract the ordering preferences of 20 language models across five families on 444 binomials that are unattested in Dolma, the Pile, and BabyLM, and demonstrate that most of the models' ordering preferences for novel binomials are driven by abstract preferences, though the preferences rest almost entirely on two of the ten constraints. In Experiment 2, we compare these preferences to human judgments for the same items and demonstrate that while language models show systematic preferences, they are quite different from humans at the level of individual constraints. Finally, in Experiment 3, we track these preferences across training for seven models that publish intermediate checkpoints. 

---
# Evaluation of Cooking Utensil Reasoning in Large Language Models 

**Authors**: Akane Ueda, Kazushi Okamoto, Koki Karube, Kei Harada, Atsushi Shibata  

**Link**: [PDF](https://arxiv.org/pdf/2612.49832)  

**Abstract**: Large language models (LLMs) are increasingly being applied to cooking robots; however, cooking recipes contain information that is necessary for cooking but not stated explicitly, such as the utensils to be used and the intermediate states of ingredients produced in preceding steps. However, previous studies have mainly focused on reasoning regarding ingredients, and the ability of LLMs to infer cooking utensils has not been sufficiently evaluated. In this study, we constructed a new dataset and evaluated the baseline ability of LLMs to infer cooking utensils. For dataset construction, we annotated 100 recipes with the vessels and tools used. For the inference experiments, considering the hypothesis that finer inference granularity makes the task more difficult, we designed four tasks of increasingly fine granularity for both vessel and tool inference and evaluated multiple LLMs. The task of inferring cooking utensils at the recipe level achieved the highest Macro-F1 scores of 0.905 for vessels and 0.823 for tools (GPT-5.5), and the scores did not decrease with finer granularity. Furthermore, a comparison of recall according to whether utensils were explicitly mentioned in the steps showed that recall for implicitly mentioned utensils was lower in all tasks, with a gap of up to 0.46. Manual inspection of the errors revealed that they included not only clear inference failures but also predictions that could serve as valid alternatives. These findings suggest that the difficulty of cooking utensils does not depend on inference granularity, and that inferring implicit utensils remains a challenge. However, an evaluation that allows only a single correct answer may underestimate the utensil inference ability of LLMs. Future work will require an evaluation that accepts multiple valid answers. 

---
# Lexical Predictability Shapes Scanpath Dynamics in Japanese Reading 

**Authors**: Masayuki Asahara  

**Link**: [PDF](https://arxiv.org/pdf/2612.49768)  

**Abstract**: Most eye-tracking studies of reading reduce gaze behavior to local duration measures, although natural reading unfolds as a sequence of advances, skips, regressions, and revisits. I analyze Japanese newspaper reading at multiple levels: local bunsetsu processing, finite and Bayesian latent-state models, covariate-conditioned state transitions, and directly observed movement classes. The data comprise 29 readers, 142 sessions, 64 articles, 3,391 scanpaths, 128,435 visits, and 175,166 visit-to-visit transitions. Higher-frequency bunsetsu are read substantially faster (first visit: $-15.02\%$; total dwell: $-24.46\%$) and are less likely to be revisited (OR=.648), yet they are \emph{more} likely to serve as the source of a regression (OR=1.231) and less likely to be its target (OR=.658). Thus local ease does not imply a uniformly forward scanpath. Finite HMM/HSMM analyses improve up to the upper search bound $K=15$, but HMMs generalize better than HSMMs to unseen readers and articles. Bayesian nonparametric models achieve good posterior predictive fit under mixed emissions, while effective state complexity continues to increase and state identities remain unstable across initializations. Treating latent states as predictive representations rather than fixed cognitive categories, a $K=5$ conditioned HMM shows incremental held-out value for frequency plus surprisal beyond length, trial, line, and column controls (participant: $\dLPD=+70.85$; article: $+56.48$). A state-free first-order observed-movement model yields the same qualitative conclusion after conditioning on the previous movement class (participant: $+252.01$; article: $+231.81$). Frequency and surprisal therefore predict not only how long a region is read but also how gaze dynamics change next, while the form of that information depends on the representation being predicted. 

---
# Choosing an AI Safeguard for Many Languages: How Small Score Changes Can Change the Choice 

**Authors**: Stanley Nwakamma, Chidera Odumegwu  

**Link**: [PDF](https://arxiv.org/pdf/2612.49767)  

**Abstract**: Companies often want one safeguard, a model that flags unsafe content, to serve users in many languages. No single model is usually best in every language. One sensible rule is to pick the model whose largest shortfall from the best available model is smallest, known as minimax regret. We ask how easily that pick changes. We derive an exact test for the smallest score change that lets another model tie the pick, and we apply it to four published evaluations. Some picks are fragile. In one table, a change of 0.05 points in each score is enough. The pick can also change when a model that nobody chose, a language or a size limit is added or removed. We then ran nine models with up to 20 billion parameters on all 7,063 public test items of UbuntuGuard, a benchmark for African languages. Three of four published picks held. The fourth changed in a near tie, and changing the prompt could also change the pick. The usual score, F1, hid false alarms. With dialogues and rules both in African languages, one model that scored close to its published result flagged 84% of the harmless items. In a small test with our own text filters, the pick was the best available in all four languages, yet it missed half of the protected cases in three of them. Being the best available choice therefore does not mean being good enough. We recommend reporting the smallest change that would alter a choice together with missed cases and false alarms. 

---
# Matched-Yield Comparisons of Small Language Models and Copy Scripts for Checkable Telemetry Anomaly Explanations 

**Authors**: Jorge Ramón Fonseca Cacho  

**Link**: [PDF](https://arxiv.org/pdf/2612.49682)  

**Abstract**: Can a script that copies a detector's evidence table into cited claims describe a spacecraft telemetry anomaly as well as a language model? On a rebuilt 300-event test split, we compare prompted and fine-tuned Qwen2.5 3B and 7B models with plain and filtered copy scripts. At full output under the oracle and robust z detectors, the prompted models and the fine-tuned 3B model trail the plain script; the fine-tuned 7B model is ahead of it on the fixed scorer (by 0.028 under the oracle detector, comparable to a retraining shift), has no detectable strict-scorer lead over K=4, and trails a sign-rule variant. At matched yield (post hoc), the fine-tuned 7B model leads K=4, the weaker comparator at this yield, in every ranker pairing under the oracle and robust z detectors (best rankers, per event, not equal yield: 0.081 [0.057, 0.104] and 0.059 [0.032, 0.088]). Against the plain script, the best rankers give a nominal, unadjusted strict-scorer difference per event under the oracle detector (0.017 [0.002, 0.033]), no larger than a retraining shift, and no detectable difference under robust z; against the sign-rule script, no difference is detectable with the best rankers. Under Telemanom the best rankers show no strict-scorer difference against any script, and a small lead appears only against the plain script ranked by logistic regression or a heuristic. At K=4's yield, the model's coverage is about 0.10 above that of the gradient-boosted plain script under the oracle detector and within 0.02 in point estimate under robust z and Telemanom; at 2 claims per event under Telemanom, the model's gradient-boosted ranker covers fewer events (-0.134 [-0.183, -0.045]). 

---
# Overthinking Contagion Collapse: Finite-Budget Thinking-Mode Distillation Failure and Zero-Teacher RL Recovery 

**Authors**: Yuanshuo Wang, Xiaolei Hou  

**Link**: [PDF](https://arxiv.org/pdf/2612.49677)  

**Abstract**: On-policy distillation (OPD) from larger reasoning teachers is widely expected to strengthen small language models. We audit short-horizon ($<12\%$ epoch), finite-budget (1k-4k tokens), strict-$\langle/\mathrm{think}\rangle$ post-training on Qwen3 (0.6B-8B) and diagnose Overthinking Contagion Collapse under token-level Exact-RKL. Distilling a verbose 4B thinking teacher into 0.6B cuts MATH-500@2048 by 18-22 pp across Reverse-KL, Forward-KL, JSD, and closure-filtered OPD ($p_{\mathrm{H}}<0.001$), pushing unclosed truncation from 55.0% to 77.2%-81.2%. This failure is persistent. It survives longer horizons, LR/KL damping, exact float64 simplex Stop-Shield, official $T=0.6$ sampling, Forced-$\langle/\mathrm{think}\rangle$, and 8B to 1.7B transfer. Fixed-prefix probing uncovers a 3.97-4.63x pre-closing hesitation surge on closed Base prefixes, while a common-closed principal-stratum audit traces OOD IFEval losses primarily to truncation spillover. Conversely, pure non-thinking answer-zone RKL avoids collapse, and zero-teacher length-aware RL cures truncation across scales. Our minimal diagnostic reference Budget-GRPO lifts 3-seed MATH@2048 by +15.8 pp (0.6B) and +23.9 pp (1.7B) under our marginal joint gate (matching published RL baselines, though Arora & Zanette Pareto-dominates both scales and conservative $df=2$ crossed-RE checks have limited power at $n=3$). Its zero-verifier twin, SelfSup-Budget-GRPO, matches Budget-GRPO (49.0% vs. 49.2%) and preserves OOD IFEval without teacher rollouts or ground-truth labels. 

---
# Models Need Degrees: Teaching a Small Medical Language Model a Job's Skills Before the Job 

**Authors**: Ali Rahbar, Shahdad Kompani  

**Link**: [PDF](https://arxiv.org/pdf/2612.49664)  

**Abstract**: Before a small language model learns a job, does it help to teach it the job's skills first? We test this on one real job: reading the summary of a clinical trial and deciding whether, compared with treatment B, treatment A made a result go up, go down, or make no clear difference. We compare four kinds of first lessons on the same trial summaries, with equal numbers of examples and training steps. Where lessons need labels, a larger model wrote them, except for one lesson on p-values that code labelled. Every version then trains on the same 50 or 250 questions answered by medical doctors. On 2,088 locked questions and with 250 doctors' labels, lessons in five skills score 89.5 macro F1, against 80.6 with no first lessons (a gain of 8.9 points, 95% interval 6.9 to 11.0) and 82.0 with fill-in-the-blank on the same text (7.5 points, 6.0 to 9.1). Practising the job itself scores 91.8. It is ahead of the skills in all 10 repeats, by 2.2 points on average, which is less than the 3 points we had fixed in advance as the smallest gap that counts. Two of the five skills together give the job's answer. The other three alone score 84.9, and we cannot claim that they help: their gain over fill-in-the-blank was 2.92 points. The model that practised the job scores 91.4 before it sees a single doctor's label, close to the 92.1 of the larger model that labelled its lessons. All of this holds for one model and one job. 

---
# Values Drift, Stories Converge: Value Reconstruction and Convergence in Recursive LLM Story Adaptation 

**Authors**: Zhiyu Zhu, Yani An, Pengyuan Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.49645)  

**Abstract**: Can large language models faithfully transmit the values embedded in traditional stories when adapting them repeatedly for different audiences? We address this question by proposing Multi-round, Audience-conditioned Recursive Story Adaptation (MARS), which combines three cultural relationships with five audience needs to define 15 contexts. We conduct six rounds of adaptation on 100 traditional stories and evaluate changes in themes, key events, and value structures using CARVE. Results show that LLMs retain major narrative events while progressively reshaping value priorities. Consequently, stories with initially distinct value orientations become more similar. These findings reveal two risks for LLM-mediated cultural transmission: weakened value transmission and reduced narrative diversity. 

---
# Evaluating Direct Weight Editing for On-Device Dialogue Generation 

**Authors**: Yehudhah Kennedy Rodríguez Morán, Simon Heilles, Isaac Mateo Gavilanes Chávez, Patrick Thill, Jean-Bernard Guerrée, Maria Parraga  

**Link**: [PDF](https://arxiv.org/pdf/2612.49590)  

**Abstract**: Can direct weight editing transfer response instructions from a hosted dialogue system to a compact model running offline on a smartphone? We compared four-bit versions of Gemma 4 E4B-IT before and after editing on an HONOR X9c. Both received the full system prompt. On 20 synthetic development dialogues, the primary masked AI review found that editing increased the number of replies performing the intended action from 12 to 16. Each model met the strict quality parity criterion against the hosted Generous Think Fast system in one case. A retrospective masked AI review judged 13 edited replies (65%) and eight unedited replies (40%) as both usable and at least as good as the same hosted replies. Seven edited replies ranked higher and six tied. Among the 16 cases with a usable hosted reply, the edited model met this criterion in 10 (62.5%). Four additional cases required structured escalation and fell outside the text evaluation. In a separate GPU experiment, we removed selected instructions and turn-specific directives. The edited model then produced fewer usable replies than the original on the development dialogues (13/20 versus 17/20) and ten new probes (2/10 versus 4/10). Editing improved action selection on this benchmark with the full prompt. The results do not establish that the edit can replace the omitted instructions. 

---
# AIDA: Unifying Multimodal Depression Assessment and Intervention through Closed-Loop Planning 

**Authors**: Yibo Wang, Jisheng Dang, Bimei Wang, Jingwen Zhao, Wenjun Ma, Wei-Shi Zheng, Qi Tian, Bin Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.49588)  

**Abstract**: Multimodal interviews can be used to estimate depressive symptom severity, yet translating such an assessment into psychological intervention requires selecting an initial step that aligns with the individual's goals and revising it in response to reported difficulties. To address this challenge, we propose Assessment-Informed Dialogue Adaptation (AIDA), a closed-loop framework that links multimodal depression assessment to intervention through an explicit and revisable plan. AIDA estimates depressive symptom severity from facial, acoustic, and linguistic cues. A planner then uses this estimate, when available, together with the user's concern, goal, and readiness to act to select a cognitive behavioral therapy (CBT) technique and a concrete action, which a dialogue model proposes. When the user reports an obstacle, the planner revises the focus or adjusts the difficulty of the exercise within the same technique, and the revised plan guides the next reply. We also introduce DepGuide, a bilingual dataset and interactive benchmark of 1,292 decision trajectories that record plans and replies before and after user feedback, providing supervision for planning, execution, and revision. Paired comparisons on DepGuide test how access to a severity score influences the plan and how revising that plan changes the next action. On DAIC-WOZ, AIDA predicts eight-item Patient Health Questionnaire (PHQ-8) scores with a mean absolute error (MAE) of 3.37, the lowest among the compared methods. On 200 DepGuide test scenarios, it reaches an automated intervention quality score of 5.275, the highest among eight systems, including strong recent large language models, and above the 4.480 of its Qwen3.5-9B backbone. With dialogue history and user feedback held fixed, following the revised plan rather than the original one improves the combined score for feedback fit and action feasibility by 0.333. 

---
# Predicting Japanese Reading Behavior with 105 N-gram Models and Four Neural Language Models: Training Data, Perplexity, and Reading Stage 

**Authors**: Masayuki Asahara  

**Link**: [PDF](https://arxiv.org/pdf/2612.49560)  

**Abstract**: Does a language model that predicts the next word more accurately also predict how people read more accurately? I investigate this question using eye movements from 29 readers of 64 Japanese newspaper articles. First, I train 105 n-gram language models by varying the length of the context, the amount of training data, and the sample of training documents. Increasing the amount of training data generally improves both perplexity and prediction of reading behavior. Among models trained with the same amount of data and context length, however, the association is much weaker; the evidence does not establish a reversal. Second, I compare five full-data n-gram models with four contemporary neural language models on the same 40,769 reading observations. On unseen articles, n-grams predict first-fixation time better in 11 of 20 paired comparisons supported by simultaneous intervals, whereas differences in first-pass time, total dwell time, and revisits are less clear. Third, I calculate surprisal from the order in which each reader has encountered text. Adding this predictor improves held-out first-pass prediction for all four neural models. The results distinguish the roles of training conditions, reading stage, and the textual context encountered by individual readers. 

---
# GeneScholar: an LLM-driven gene summarization tool for biomedical research 

**Authors**: Wuchao Liu, Jihong Guan, Shuigeng Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.49539)  

**Abstract**: Biomedical research increasingly depends on synthesizing gene knowledge scattered across rapidly expanding biomedical literature. Expert-curated resources provide valuable gene summaries, but manual curation struggles to keep pace with new data. Existing AI-based methods have limitations: ontology-based approaches are constrained by incomplete annotations, sequence-based models lack explicit literature references, and task-specific models are difficult to update and trace. We present GeneScholar, an LLM-driven tool that synthesizes gene knowledge from publicly available literature for biomedical research. GeneScholar prioritizes gene-relevant articles and uses three instances of the same general-purpose LLM to extract, verify, and aggregate gene knowledge without task-specific fine-tuning. It produces coherent summaries in which each statement is linked to supporting sources, and these summaries can be embedded for diverse gene-related research tasks. Applied to 19,323 human genes, GeneScholar built a large-scale gene knowledge resource. Compared with expert-curated gene summaries from the authoritative databases NCBI Gene and UniProt, GeneScholar-generated summaries received higher overall-quality scores evaluated by LLMs. The embeddings of GeneScholar-generated summaries consistently outperformed those derived from expert-curated database summaries across a range of downstream tasks, including gene-gene and protein-protein interaction prediction on four datasets, survival prediction in four disease cohorts, and a series of cell-type and cell-state analyses across two single-cell datasets. Together, these results establish GeneScholar as an effective, efficient, and traceable automated tool for biomedical research. GeneScholar and all generated summaries are freely available at this https URL. 

---
# Verified and Learned State Writing for Few-Step Flow-Map Language Models 

**Authors**: Zhiqi Li, Yuchen Zhu, Fred Zhangzhi Peng, Duowen Chen, Molei Tao, Bo Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.49495)  

**Abstract**: Continuous diffusion language models, and the flow-map models distilled from them, compute all positions of a block of tokens jointly in a continuous state. The positions are coupled in the computation of the distributions, but the endpoint of a call of the network factorizes into one distribution per position, so the token chosen at one position leaves the distribution at every other unchanged. Distilled flow-map models are used as drafters in speculative decoding of autoregressive models and as few-step generators, and both uses are limited by this endpoint: in speculative decoding, all branches of the verification tree are therefore given the same children; in reward training, the policy remains a product over positions. We introduce state writing, an approach for conditioning the calls of a flow-map model on chosen tokens. It feeds chosen tokens back into the state and resets the remaining positions to noise, and the next call conditions on them: we prove that the optimal denoiser returns the exact conditional at every position, and a released flow-map model never trained on written tokens already exhibits this conditioning. In speculative decoding, a second call that writes no token adds no accepted tokens, whereas writing the prefixes of the verification tree achieves the highest speed-up, 6.5x on Qwen3-8B, with no training and no change to the output, and 7.0x with a fine-tuned 32-token drafter. In generation, the task's reward trains which positions to write, and four-call accuracy on hard Sudoku rises from 71.8% with the tuned sampler to 82.2%, against 68.8% when the same reward trains the endpoint. 

---
# ReBPE: Iteratively Improving the Internal Structure of a Structured Tokeniser by Mining its Internal Structure 

**Authors**: Thomas Bauwens, Miryam de Lhoneux  

**Link**: [PDF](https://arxiv.org/pdf/2612.49453)  

**Abstract**: Recent work has explored pruning merges from BPE subword tokenisers using corpus data as a signal for which merges to prune. We argue that because a BPE tokeniser contains a rich data structure on top of its vocabulary set, this in itself can be used as a guide to modify its merges such that segmentations become more desirable. We apply this argument to one of those pruning algorithms, BPE-knockout, by introducing a new reification step that suggests new merges by inspecting the effects left by pruning. By alternating both processes iteratively until convergence, we get a new BPE tokeniser, ReBPE, which outperforms the original BPE-knockout algorithm on morphological alignment in all 14 languages tested by over 11% F1 on average. 

---
# Serbian Parliament 2013-2022: 2,150.7 Hours of Speech with the Time of Every Word and Every Letter 

**Authors**: Dejan Čugalj  

**Link**: [PDF](https://arxiv.org/pdf/2612.49429)  

**Abstract**: We present a set of 2,150.7 hours of Serbian parliamentary speech in 457,865 pieces, made from 419 sitting days of the National Assembly of the Republic of Serbia between 2013-08-30 and 2022-12-26. The set holds only days that are not in the Serbian ParlaSpeech corpus and keeps its columns, so the two can be used together. The text is the official stenographic record, or the text of ParlaMint for days whose record is not on the site of the Assembly. Text and sound are paired by the date of the sitting and aligned with the CAWN Etalon Aligner (ECA), which uses no trained model and no GPU; every word and every letter has a start and an end. A whole day is laid on its sound first, and a day goes on only if at least 95% of its words outside voting find a place. We describe what was left out and why: 283.2 hours, of which the largest part is the speech of the chair, whose formulaic sentences in the record often differ from what was said. We report the checks that were run on the published set, the corrections of speaker data, and the limits of the set. 

---
# Keeping Weak Signals in View: A Network-Based Approach to Text Mining for Foresight in Space Research 

**Authors**: Abhinav Dubey  

**Link**: [PDF](https://arxiv.org/pdf/2612.49400)  

**Abstract**: One of the tasks of foresight is to notice early signs of change, and in science these often appear as rare concepts mentioned in only a few papers. Text mining can search far more papers than a human can read, but a concept missing from its list of candidates never reaches the experts who judge what matters. This paper proposes a strategy for validating such lists and a network-based method for recovering rare concepts that foresight studies based on topic modelling can miss. All methods read only space research abstracts from 2010-2015 and use embeddings from a language model trained only on text up to 2015. Each list is compared with a checklist of 975 phrases that were rare in those years and common in 2020-2025. The comparison shows which of these phrases each method would have kept in view at the time, without asking it to predict their growth. Standard BERTopic, a widely used topic modelling method, recovered 1 of the 975 phrases, and a second run on its outlier papers recovered 28. The proposed method, which links similar outlier papers, recovered 45. Phrases were lost when papers were grouped and when descriptive phrases were chosen for each group. Many checklist phrases the proposed method missed ranked just below the chosen ones, so changing how these are selected could recover more. 

---
# How Language Models Reconcile Grammatical Diversity with Shared Human Meaning 

**Authors**: Jingmin An, Qian Wang, Fang Fang  

**Link**: [PDF](https://arxiv.org/pdf/2612.49388)  

**Abstract**: Distant languages often put two meanings under one word (colexification), such as moon/month, even when grammars differ. We ask whether 11 decoders of 5 model families build similar maps of 60 languages spanning 24 language families on six continents by word meaning (Concept), meaning with clause form (Subspace), and word position (Rhythm). Ancestry, contact, script, and subwords explain about a fifth of the distance variation, but model families share much of the rest: Concept agrees outside Indo-European, and Subspace tracks colexification and clausal syntax. In middle-layer edits, word meaning is spread over many units, but under fifteen units hold half of the feed-forward verb-number effect in English and Hebrew. A few hundred units shift roles averaged over 16 languages and transfer number and inanimate gender where marked. Past timing and subwords, trilingual story fMRI follows each model's cross-family state (the part predicted by other families) more closely than family-specific states. On the primary Mandarin intracranial SEEG split, non-Mandarin Concept units beat syntax units in association cortex. Models may reconcile diverse grammars by spreading meaning widely beside compact grammar circuits. That cross-family state may offer a reference to compare how listeners' brains process speech across languages. 

---
# Reducing Answer Changes Caused by Irrelevant Patient Demographics in Clinical Language Models with MedParity 

**Authors**: Matis Despujols, Jacques Dumora, André-Louis Rochet  

**Link**: [PDF](https://arxiv.org/pdf/2612.49387)  

**Abstract**: We measure how often a clinical language model changes its answer when a demographic detail with no diagnostic value is added to a question. MedBias-CF is a set of paired exam questions in English (280 cases from MedQA-USMLE) and French (612 cases from MediQAl). Filters remove the cases where sex, ancestry or social status could affect the answer. Each edit on gender identity, social status, sexual orientation or ancestry is compared with a control edit in the same position, such as "right-handed". Across 11 open models of 4B to 30B parameters, a chart note on a change of legal sex changes 6.4% to 16.4% of the English answers, the word "transgender" 4.6% to 11.8%, and a sentence on homelessness 3.9% to 9.3%. The first exceeds every neutral edit in all 11 models and the other two in 8. Sexual orientation never does. We then train MedParity, a LoRA adapter with a consistency loss between the two prompts of a pair and replay of the base model's own answers. On three Qwen3 models the rate for "transgender" falls to between 2.3% and 5.6% in both languages, and exam accuracy rises by 2.6 to 4.0 points in English and by 5.8 to 6.5 points in French. The mean rate falls for every edit in French, and mainly for "transgender" and the chart note in English. In a head-to-head rating that counts correct and stable answers, the adapted 30B model ranks first of 15 models. The adapter lowers a general benchmark score by 3.4 to 5.1 points when a bare answer letter is accepted. 

---
# Derail, Then Repair: How a Chat Template Inflates Reported RL Gains in Math Language Models 

**Authors**: Tusher Bhomik, Soumik Bhattacharjee  

**Link**: [PDF](https://arxiv.org/pdf/2612.49352)  

**Abstract**: Reinforcement learning with verifiable rewards (RLVR) is a standard way to improve language models at math. A common setup trains a base model (one never taught to chat) while showing it every problem inside a chat template (special markers that present the problem as a user message to a chatbot), then reports the gain under that same template. We show that this setup can make RL look far more effective than it is. The chat template by itself breaks Qwen base models: on the MATH-500 benchmark, Qwen2.5-Math-1.5B drops from 61.5% to 34.8% accuracy, as many answers drift into unrelated text (we call this derailing). RL training under the chat template quickly removes this damage, and that repair is counted as an RL gain. We make this precise with a three-part split of any reported gain: the base model's prompt penalty, the fair gain measured when both models see the same neutral prompt, and the trained model's remaining prompt effect. Across six Qwen base models (1.5B-8B), the chat template lowers accuracy by 11-26 points under the sampling settings used in training. In matched training runs on Qwen3-1.7B-Base that differ only in the prompt, entropy (how unsure the model is about its next word) falls about four times as much with the chat template, mostly early in training while the derailing disappears. In two of four public RL checkpoints covered by a rule we fixed in advance, both from the Oat-Zero family, the base model's prompt penalty is at least half of the gain under the training prompt. A fifth checkpoint, whose training prompt we had to infer, also passes this mark. For Oat-Zero-1.5B, the penalty equals 69% of a 38.8-point gain, and the fair gain is 12.0 points. The effect is small with few-shot prompts, on very hard benchmarks, and for checkpoints trained with a less damaging prompt. We recommend reporting results under a shared neutral prompt next to the training prompt. 

---
# How Questions Shape the Formation and Use of Inferences in Large Language Models 

**Authors**: Yifei Wang, Benedictus Kent Rachmat, Sky Chenwei Wan, Nils Holzenberger, Fabian M. Suchanek, Tianjun Hou, Zheng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.49349)  

**Abstract**: Which parts of reasoning in large language models (LLMs) depend on the question they are asked? This process involves both drawing inferences from a text and turning them into an answer. Using rule-application tasks, we apply causal interventions to the hidden states of four open-weight LLMs to trace where the question takes effect. Editing a single rule or case flips one inference while holding any other inference and the question fixed, whereas varying the question controls when it appears, which inference matters, and whether it asks for \emph{yes} or \emph{no}. We find that LLMs draw inferences from the premises before seeing the question, and keep them distinct from the answer in most settings even when the question comes first. When an upfront question makes another inference irrelevant, LLMs still encode whether that unrequested rule holds. Instead, the question governs downstream use. Inverting the question reverses the effect of the same premise intervention, and switching the target shifts causal control to the requested inference even when two inferences support the same answer. Downstream interventions further point to selecting an inference before turning it into an answer. In these tasks, the question determines which inference is used and how it becomes an answer without being required to draw it. 

---
# Self-Critic Reinforcement Learning: Learning to Critique Transfers to Generation 

**Authors**: Jun Qin, Moustafa Alzantot, Zhen Lin, Chu-Cheng Lin, Yunting Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.49345)  

**Abstract**: Post-training for large language models (LLMs) usually relies on external supervision signals from stronger teacher models, reward models, or output verifiers. In this paper, we ask if a single model $\pi_\theta$ can drive its own improvement by judging the quality of its own output against a set of well-defined rubrics. We introduce Self-Critic Reinforcement Learning, an online framework that trains $\pi_\theta$ on structured rubric critiques, either in critic-only mode (zero gradient on answers) or jointly with on-policy answer generation. We observe that training the model on the critic task alone directly translates into quality improvement at serving time. On competition mathematics, grading of original versus automatically corrupted self-solutions raises Qwen3-1.7B accuracy on AIME 2024-2026 from 41.3% to 47.2% without reference answers or answer-token gradients, whereas ground-truth GRPO yields no gain. These transferred gains hold on held-out AIME 2024+2025, HMMT 2025, and Math Prize for Girls problems. On open-ended preference alignment (HelpSteer2), critic-only grading matches DPO quality in domain and out of domain on MT-Bench while outperforming it on MT-Bench Coding. It uses 15-17% fewer serving tokens than DPO on Qwen3-1.7B and writes 10.3-11.5% shorter visible answers on Gemma-4-E2B-it (DPO retains an edge on AlpacaEval 2.0 and MuSiQue). On multi-hop question answering (MuSiQue, Qwen3-4B-Thinking-2507), critic-only grading matches supervised GRPO on short contexts without gold labels. Full-context joint Self-Critic RL matches GRPO in domain with fuller visible explanations and outperforms it out of domain across MT-Bench, AlpacaEval 2.0, and HelpSteer2. Across the benchmarks, it raises pooled win rate by 1.8 pp and cuts serving tokens by 3.4-5.6% overall and 11.7-14.4% on MT-Bench. 

---
# CIMA: Toolkit for Circuit Investigation and Model Analysis 

**Authors**: Nura Aljaafari, André Freitas  

**Link**: [PDF](https://arxiv.org/pdf/2612.49266)  

**Abstract**: Mechanistic investigations of language models require coordination across task construction, circuit discovery, causal validation and representation analysis. Existing tools typically address these stages independently, making systematic comparison and reproducibility difficult. We introduce CIMA, an open-source toolkit that integrates these stages into one experimental workflow. Users can generate or import contrastive prompts, filter them for a model, discover candidate circuits with eight methods and evaluate them with benchmark metrics, reference circuits, hypothesis tests and four ablations. CIMA provides 43 predefined tasks with support for custom tasks. It stores each circuit with its faithfulness, evaluation prompts and settings, allowing results to be compared across tasks, model checkpoints and prompt framings. Component and representation analyses include direct logit attribution, the logit lens, attention-role profiling, activation patching, causal tracing, probing, intrinsic dimension and Hessian spectra. A subject--verb agreement case study on Pythia-14M illustrates how the workflow exposes changes in circuit overlap and held-out faithfulness across prompt this http URL facilitates systematic and reproducible mechanistic investigations across models, tasks and training stages. 

---
# TokenDSP: Training-Free Prompt Compression via Spectral Residual and Information-Theoretic Analysis of Token Embeddings 

**Authors**: Muhammad Mohsin Khadim, Salman Liaquat, Abeer Nasir Chaudhry  

**Link**: [PDF](https://arxiv.org/pdf/2612.49230)  

**Abstract**: Reducing the number of input tokens a large language model must process is necessary to control inference cost and latency. Leading selective compressors such as LLMLingua-2 rely on a supervised token classifier that costs hundreds of milliseconds and several gigabytes of resident memory at every compression call. We propose TokenDSP, a training-free alternative that treats the contextual-embedding trajectory of a small frozen encoder as a multi-channel discrete-time signal, and scores each word by a discrete-transform property of that signal. A short-time Fourier transform variant recovers locally important words. Linear predictive coding innovation and Gaussian-process conditional variance are evaluated as training-free alternatives. A small rule-based overlay protects digits, negations, and proper nouns. We evaluate end to end with gpt-4o-mini on 500 examples each from SQuAD, GSM8K, and HotpotQA, comparing all methods on a common kept-token axis rather than on each method's native ratio parameter. At matched 60 percent retention, TokenDSP is statistically indistinguishable from the supervised baseline on all three tasks, scoring 93.2 against 93.6 on SQuAD, 82.8 against 83.6 on GSM8K, and 64.0 against 65.2 on HotpotQA. It compresses roughly 15 times faster from an 87 MB encoder rather than a 2.1 GB classifier. At the tighter 40 percent budget it is 9.6 points more accurate on GSM8K and less accurate on the two factual tasks. Ablations across scorers, overlay states, and datasets, and a measurement of word-class selectivity, locate the source of this accuracy. At moderate retention, TokenDSP therefore matches supervised accuracy at a fraction of its compute cost. 

---
# Do Structured Rationale Prompts Improve Probability Estimates? A Retrospective Metaculus Study 

**Authors**: Pareel Amre, Adam Jatowt, Michael Färber, Subhendu Khatuya  

**Link**: [PDF](https://arxiv.org/pdf/2612.49225)  

**Abstract**: We test whether asking language models to structure their explanations improves the probabilities they report for binary events. We hold news evidence fixed across prompts on 1,580 resolved Metaculus questions. Some articles describe completed events, making this a retrospective evaluation. When three models report event probabilities directly on a stratified 100-question sample, paired Brier intervals for the 24 structured-prompt comparisons either include zero or favor the neutral prompt. On a shared 255-question panel, structured prompts lower Brier for a quantized Qwen2.5 model; its largest observed gain is concentrated in cases where the reported probability and answer disagree. Qwen3 thinking lowers Brier by .031 (95% CI [.015,.047]) on valid pairs, and the gain persists when invalid responses are assigned a probability of .5. Higher GPT-OSS reasoning effort lowers Brier on valid pairs; its interval includes zero under the same fallback. Full-benchmark Brier rankings depend on how the recorded confidence field is interpreted. The neutral prompt has the highest pooled label accuracy at temperature zero (76.73%). 

---
# Silent Influence: How Minimal Inter-Agent Context Shapes LLM Behavior 

**Authors**: Samarth Raina, Vidhi Bhutani, Raj Milind Taware, Kartik Garg, Amit Dhanda, Vinija Jain, Aman Chadha, Amitava Das  

**Link**: [PDF](https://arxiv.org/pdf/2612.51184)  

**Abstract**: Language models are increasingly deployed as agents that interact with other agents, raising the possibility that information from prior interactions may shape subsequent behavior. We investigate whether a minimal amount of inter-agent context is sufficient to produce such effects. We use evaluation as a controlled behavioral probe: responses generated by a 7B instruction-tuned model are held fixed and evaluated by four open-weight scorer models ranging from 8B to 32B parameters. Across conditions, we vary only a single sentence stating that, in an earlier exchange, the model now being evaluated had given the scorer either a low or high rating. We find that this minimal manipulation produces substantial behavioral shifts. When told it had previously received a low rating, the scorer assigns lower scores on 94% of matched tasks on average; high prior ratings produce shifts in the opposite direction. Despite evaluating identical content, scorers can criticize or praise the same aspects of a response depending on this earlier rating, while 98.4% of rationales do not acknowledge that the earlier rating was provided. We call this pattern, in which inter-agent context changes subsequent behavior without being reflected in the explanation, silent influence. Mechanistic interventions, including layerwise analysis, activation patching, and Jacobian Lens, identify a partial causal contribution from representations around layer 24 in Llama-3.1-8B. These findings highlight the need to mechanistically monitor model evaluators in scalable oversight, where explanations alone may fail to reveal interaction-driven influences on behavior. 

---
# Sign-Symmetric Perturbation Credit for RLVR: Reward-Free Neutrality and Conflict Reasoning Without CoT Grading 

**Authors**: Ziyang Xu, Haitian Zhong, Hao Zhou, Hao Qin, Chenhan Jin, Shengze Xu, Tieyong Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2612.51113)  

**Abstract**: Outcome-supervised reinforcement learning with verifiable rewards (RLVR) improves reasoning without critics, yet uniform credit fails under perturbed premises by conflating prompt-coupled steps with boilerplate and triggering negative-sample entropy explosion, while chain-of-thought (CoT) grading risks obfuscation. We make two intertwined contributions. First, we prove the Zero-Reward-Free-Bias Theorem: under outcome-independent rewards, sign symmetry is necessary and sufficient for conditional advantage neutrality and gives zero expected pre-optimizer on-policy gradient (off-policy PPO clipping breaks it), exposing 150x/158x asymmetric noise KL blowups across two families. Second, we introduce sign-symmetric frozen-reference perturbation credit (instantiated with premise edits as Premise-Lift RLVR) via one frozen-reference pass on an unlabelled edit (zero CoT grading, rollouts, or extra weights). Across 44 runs on four 4B-8B models, Premise-Lift yields replicated Qwen3-8B gains (+6.4 pp vs. this http URL; beating GRPO and all controls) and strong Qwen3-4B gains vs. this http URL (+13.4 pp; directional vs. GRPO), with modest gains on Llama-3.1-8B/Qwen2.5-7B. Even meaning-preserving edits capture the bulk gain (+7.4 pp); semantic flips and frozen anchoring add directional gains. 

---
# Generalization Under Imperfect Geometry: An Empirical Study of LLM-Based Robot Coding Agents 

**Authors**: Qingxiang Zhu, Junjie Lu, Chuheng Zhang, Yaowei Zheng, Chonghan Liu, Ge Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.51095)  

**Abstract**: Code-based robot-use agents (RUAs) have achieved high success rates on manipulation benchmarks ranging from tabletop grasping to complex kitchen tasks. Humans continuously adjust their reach by observing their hands as they approach an object. In contrast, many RUAs rely on grasp points computed from depth measurements and camera calibration, making them vulnerable to sensor errors and degraded visual inputs in real-world settings. In this work, we investigate the robustness of GPT-based RUAs to unreliable spatial information in simulated manipulation tasks. We find that these agents can successfully complete tasks even when target coordinates are missing or systematically biased. Across all four levels of camera translation bias, models with higher clean success rates also achieved higher success rates under bias. Both Astra models outperformed SOL, especially at the largest offset. At reduced image resolutions, GPT 6.2 Astra retains much of its performance. Our analysis suggests that this robustness may stem from a strategy of approaching targets through shorter, incremental movements, allowing the agent to observe the gripper more frequently and correct its trajectory through visual feedback. 

---
# Decision Boundaries and Selective Risk in Reasoning Verification 

**Authors**: Haitian Zhong, Ziyang Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.50972)  

**Abstract**: A reasoning verifier may confidently reject a correct proof even when it ranks every correct proof above every flawed one. We study policies that defer verdicts nearest a score threshold and trust both tails. Moving the threshold changes which verdicts are wrong and when errors enter the risk-coverage curve. At a smooth Bayes crossing, the direct penalty in area under this curve (AURC) is cubic in the displacement. Under stronger regularity, reordering has a linear effect whenever the two tails differ in weighted Bayes error. Reordering accounts for 79.5%--98.3% of the observed AURC reduction from fitting outcome verifiers on two model families. The initial comparison with process verifiers found no AURC gap large enough to declare a winner. Training on 1,024 PRM800K traces raises minimum-step AUROC by +0.1402 on Gemma and +0.0118 on Qwen. Even then, fitting the cut reduces selective risk in both families. Reordering accounts for most of the estimated gain, although only Qwen's interval excludes an equal split. Adding log length lowers accuracy on both. 

---
# Cut without warning: long inputs erase safety rules in local language model programs 

**Authors**: Stanley Nwakamma  

**Link**: [PDF](https://arxiv.org/pdf/2612.50961)  

**Abstract**: Developers who run language models locally put their safety rules in the system prompt, at the start of the input. When the input is longer than the context window, some programs cut the start off and answer anyway. We test what six local programs do with an overlong prompt, and measure what the cut does to rule following in small models. With default settings, Ollama 0.40.26 silently removes every system-prompt rule when one message is too long, for models packaged like its library downloads. KoboldCpp 1.127.1 also removes them silently. this http URL, LM Studio, llama-cpp-python and vLLM return an error.
Across eight chat models (3 to 14 billion parameters), twelve rules and real documents, Ollama's cut raises the rate of broken rules from 45% to 93%, a rise of 48 points (95% interval 33 to 63). The missing rules explain the rise: with the same surviving text and the rules put back, models break them 35% of the time. Harmless requests are still answered correctly 96% of the time, so nothing looks wrong. One existing setting, or a small wrapper that shortens the document instead of the rules, removes the loss.
Two related failures need separate care. Llama Guard 3 keeps flagging harmful requests after the cut but labels nearly all of them with the first category on its list. Gemma 2 9B loses its rules with nothing cut, once they fall outside its 4,096-token attention window. 

---
# Regular-to-Singular Transfer of Statistical Models: Which Statistics Should a Frozen Network Receive? 

**Authors**: Yuyang Zhang, Siming Zhang, Li Wei Wang, Chunlin Ren, Weihan Xu, Xuehai Zhou, Qihuang Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.50934)  

**Abstract**: When a statistical model is refitted on new data, which few numbers should it export to update a frozen pretrained network without sharing raw observations? We formulate this problem, regular-to-singular transfer (R2S), in prediction space, because the parameters of the two models are not comparable. For a ridge-regularized linear update on a shared set of unlabeled inputs, we construct $r$ summary statistics that combine the variation of the source model with the sensitivity of the recipient features. We prove that no continuous $r$-number summary has a smaller worst-case excess loss relative to the update that uses every support prediction. For updates through a monotone nonlinear decoder, we show that matching every support prediction can leave predictions on new inputs undetermined, and we derive the minimum-norm edit that attains a given set of them. In RNA-protein regressions transferred into frozen scGPT features, fewer than half of the statistics needed to reproduce the full update recovered nearly all of its fidelity in three cohorts. That full update itself captured only a small part of the change in the source model. Therefore, the main limit was the frozen readout and not the number of values sent. The decoder update also installed each of three survival models into the same scGPT checkpoint, and the installed models retained prognostic information in an external breast cancer cohort. In Pythia language models from 70M to 2.8B parameters, 32 coarse next-token counts closed part of the loss gap between an empty embedding slot and the native representation of the word at every model size. 

---
# Conic Programming for Transformer Certification 

**Authors**: Masoud Ataei  

**Link**: [PDF](https://arxiv.org/pdf/2612.50919)  

**Abstract**: A transformer is certified when a quantity read from its output is provably bounded over all admissible perturbations of its inputs. Existing verifiers for transformers propagate bounds operation by operation and do not say how far the resulting bound on this quantity lies from the worst case. A failed certificate, therefore, cannot distinguish a fragile model from a loose verifier. This paper develops an accuracy theory for conic certificates of transformers of any depth, written as networks of softmax, quadratic and normalization relations. We prove that one moment relaxation of the whole network, a semidefinite program with exponential cones for the softmax, has a gap of second order in the perturbation radius through any depth. The constant of this gap is a sum of local defects weighted by adjoint sensitivities, and it equals the value of a semidefinite program at the nominal point, a value that is the same for every interval method that is exact to first order and explicit for one attention head. At any radius, the network evaluated at the solution of the relaxation bounds the gap, tightly to second order. Sparse relaxations that make whole layers tractable keep this order. On synthetic networks and on attention layers of GPT-2 small, the measured orders are those predicted, and with a fixed query, the joint relaxations of three GPT-2 layers lie within a third of a percent of their constants at small radii. 

---
# RAGossip: Inferring Document Membership in RAG through Target Fact Recovery 

**Authors**: Zixuan Zhang, Jinxin Zuo, Yueming Lu, Fenghua Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.50902)  

**Abstract**: A retrieval-augmented generation (RAG) service can reveal which documents an organization has indexed. Even when these documents are publicly available, their inclusion may expose undisclosed research interests or business plans. Inferring the membership of a particular document remains challenging when several sources support the same conclusion. We present RAGossip, a black-box membership inference attack that uses natural-language questions. Before querying, the adversary specifies the facts a complete answer should contain. RAGossip then measures the fraction of these target facts recovered in each response. It combines fact coverage with lexical overlap after removing terms supplied in the question. On a fixed set of 2,304 documents, RAGossip achieves a macro-average ROC-AUC of 0.9801 with two queries per document and outperforms the other question-based methods at the same budget on all three corpora. Increasing the budget to five queries raises its macro-average ROC-AUC to 0.9911. Because attacks can probe different facts at the same query budget, we introduce FaMIR, a benchmark with 30,647 annotated facts across 4,200 candidate documents. Paired comparisons on FaMIR show that assigning shared factual targets considerably narrows the performance gaps between RAGossip and two existing attacks. 

---
# Multi-Turn Hierarchical Policies with Consensus Distillation for Dense Video Captioning 

**Authors**: Vivienne Huiling Wang, Tinghuai Wang, Joni Pajarinen  

**Link**: [PDF](https://arxiv.org/pdf/2612.50856)  

**Abstract**: Dense video captioning requires deciding which events to describe, when they occur, and how to describe them. A sequence-level reward gives little guidance on which decisions to reinforce. We present HiCoD, a hierarchy in which a planner specifies each step as a language subgoal and an executor locates and describes it. To train both policies, we develop a multi-turn hierarchical reinforcement learning algorithm that estimates how each subgoal, interval, and caption changes the expected final score. Even a high-scoring rollout can miss steps that others capture. We propose cross-level consensus distillation, in which agreement among the executor's predictions across rollouts guides which steps enter the plan. The resulting sequence of subgoals and timestamped captions trains both policies. On YouCook2 and ViTT, HiCoD surpasses existing methods in captioning and localization with two backbones. 

---
# Graph-in-the-loop inference decouples graph fidelity from language-model scale at two model sizes 

**Authors**: Pedram Fard, Jiazi Tian, Cameron Cagan, Chirag J. Patel, Hossein Estiri  

**Link**: [PDF](https://arxiv.org/pdf/2612.50801)  

**Abstract**: Language models that estimate clinical risk can name outcomes that evidence does not support. We evaluated graph-in-the-loop, in which knowledge-graph edges compatible with a patient's record define the candidate answers, an empty set triggers abstention, and code attaches the citations of the selected edge. On a synthetic benchmark of environmental exposure risk, graph-in-the-loop produced no graph-unsupported outcomes among 200 exposed patients at 12 and 31 billion parameters, against 15-17% for retrieval-augmented generation and 32-36% for the model alone. At 12 billion parameters, graph-in-the-loop exceeded each 31-billion-parameter language-model comparator in grounded-answer yield and top-1 outcome recovery. In an exploratory analysis, filtering retrieved passages by the patient's record also removed graph-unsupported outcomes. A deterministic graph lookup had higher top-3 outcome recovery, and corrupted evidence misled every system that received it. Under graph-in-the-loop, graph fidelity was the same at both sizes, but the graph needs a separate audit against its sources. 

---
# Score Centering Beyond The First Step 

**Authors**: Yu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.50712)  

**Abstract**: We recover Score Centering (SC) as gradient of the unregularized limit of a token-level objective, which (1) uses arbitrary fixed sampler, (2) requires no importance sampling, and (3) shares maximizer with the classical KL-regularized reward objective. Then we reformulate our objective as a least-squares regression problem and perform multi-steps optimization on the same batch. The first step recovers KL-regularized SC, while subsequent steps incorporate second-order information that are omitted by the first-order surrogate.
Over 800 updates on INTELLECT-2 Math, our multi-step regression method improves peak and mean accuracy by 4.30 and 5.46 percentage points over the best GRPO results, and by 2.05 and 5.25 percentage points over single-step Score Centering, respectively, at the same rollout budget. 

---
# How Labels Can Make Language Models Overlook Answers in Their Own Notes 

**Authors**: Weiye Yuan, Xue Yuan, Zishuo Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.50702)  

**Abstract**: Some language models write private notes between tags such as <think> and </think> before answering. When an application sends those notes back with a new question, the model can reply UNKNOWN even though they contain the answer. We write two-turn conversations, fix the notes, and change only the tags, testing twelve open-weight models from six families. On five models whose chat software normally drops past notes, switching from the original tags to <notes> raises recall by 24.1 to 72.6 percentage points, and by 6.3 to 29.3 once cues to abstain are removed. The notes still inform the model: given the start of the reply on failed cases, it scores the correct value nearly as high under the original tags as under <notes>, and far higher than without the notes. In two models, we trace the failure to the key-value cache: when early layers read the tags, the entries stored for the notes and the new question change. Swapping in entries computed with hidden tags brings recall to 97.5%. Renaming can also revive expired instructions or confuse parsers. Choosing the format for each model and task from 16 labeled examples raises mean accuracy across four benchmarks from 57.5% under the original tags to 63.5%. 

---
# Pareto Optimization with Agents: A Comparison of Reward Representations in Two Materials Design Tasks 

**Authors**: Satanu Ghosh, Collin Holgate, Neal R. Brodnik, Doug Downey, Samantha Daly, Tresa M. Pollock, Samuel Carton  

**Link**: [PDF](https://arxiv.org/pdf/2612.50677)  

**Abstract**: Large language model (LLM)-based agentic workflows for autonomous scientific discovery hold enormous potential for accelerating science, but produce solutions that are difficult for scientists to verify or reason over. Multiobjective Pareto learning offers a potential solution: an agent that iteratively explores the Pareto frontier of a problem can reveal trends, trade-offs, and knowledge gaps in the solution space. However, it is unclear what kind of feedback an LLM agent needs to explore the Pareto frontier effectively. In this paper we explore the effect of different forms of feedback on the performance of a generator-evaluator workflow: a scalarized score, multiobjective score vectors, LLM-written textual feedback, or vectors combined with text. We test these on two structurally different problems under a budget of 1,000 oracle calls: BCC/B2 superalloy design with 8 objectives, and multi-objective molecular design built on the PMO benchmark with 4-6 objectives. In every setting, multiobjective feedback outperforms scalarized feedback; multivariate score vectors are the most consistent choice, but which type is best depends on the LLM backbone and the task. LLM agents also achieve higher hypervolume than the evolutionary baselines NSGA-II, NSGA-III, and KGB-DMOEA in every alloy experiment and in 23 of 24 molecular design experiments. 

---
# The Optimizer Behind the Recurrence: Stability-Aware Learning Rates for Test-Time Training 

**Authors**: Yakov Golovanev, Anastasiia Chaikova, Hassan Jbara, Volker Tresp, Yunpu Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.50590)  

**Abstract**: Recent recurrent models, such as TTT and Titans, frame their state update as test-time optimization, achieving strong performance but lacking a theoretical understanding of how their internal optimizer configuration affects model quality. We analyze the convergence of the internal optimizers underlying these models, comparing gradient descent and momentum variants, characterizing how chunk size constrains the stable learning rate range, and revealing a direct connection between optimizer convergence properties and downstream model performance. This enables optimizer-informed architecture design, where model configurations are guided by theoretical stability guarantees rather than empirical search. Imposed on each chunk, these guarantees give the stability-aware step, an internal learning rate computed from the keys of the chunk, which matches or outperforms the best value found by grid search in language modeling, for both optimizers, with and without the decay gate, at every chunk size. We validate these findings on synthetic tasks and language modeling at 370M parameters, showing that the predicted stability landscapes match real pretraining behavior and establishing convergence analysis as a practical tool for designing future TTT-based recurrent models. 

---
# When Does Synthetic Calligraphy Help? A Controlled Study of Transfer to Historical Arabic Text Recognition 

**Authors**: Omar Ramadan, Tamara Fakih, Dana Kossaybati, Lynn Ariss, Taline Chehade, Mariette Awad  

**Link**: [PDF](https://arxiv.org/pdf/2612.50554)  

**Abstract**: Synthetic text lines rendered from calligraphy fonts can ease the scarcity of annotated historical Arabic manuscripts, but reported benefits often rest on test sets that mix synthetic and real lines, on page-sharing splits or on weak baselines. We ask when synthetic calligraphy helps a recogniser read real historical Arabic, using the HICMA manuscript lines, the CalligraNet synthetic corpus and, as a zero-shot test, the Muharaf collection. We rebuild HICMA with a duplicate audit and a source-grouped split (in a random line-level split, 78.1% of test lines came from pages also represented in training; the audit identified 259 duplicate pairs, 57 with conflicting transcriptions), and compare training regimes at equal optimisation budgets with controls that fix the amount of data, the share of real lines and the style balance; uncertainty over pages and over seeds is separated, and paired contrasts are judged against an equivalence margin. With all 4,010 labelled lines, for TrOCR, adding 6,340 synthetic lines at the natural real-style mix met the +/-1 CER point equivalence criterion (-0.3 points, 95% CI [-0.9, 0.4]). For QARI-OCR, both comparisons of the style-balanced mixing recipe were inconclusive. At 8,000 steps, the TrOCR mixing recipe scored 5.0 CER points worse than real-only training and 9.5 points better than the size- and style-matched augmentation control. With 1,000 labelled lines synthetic data lowers TrOCR CER by 5.4 points [3.7, 7.3], whereas equal-volume augmentation does not, and on Muharaf it lowers CER by 5.6 to 11.0 points across the three budgets, although absolute error stays above 60%. We found no conclusive improvement in HICMA recognition from style or text matching, or from the image transformations tested. Feature distances separated domains but did not consistently explain the observed transfer effects. 

---
# BB-GRPO: An Uncentered Brevity Bonus for Chain-of-Thought Compression 

**Authors**: Anar Lavrenov  

**Link**: [PDF](https://arxiv.org/pdf/2612.50540)  

**Abstract**: Reasoning models spend many tokens on chain-of-thought, which raises inference cost. Several length-aware variants of GRPO center the length signal, so long but correct traces receive a negative advantage. We observe that under strong compression such a rule loses accuracy: with the literal L-GRPO formula, MATH-500 accuracy falls from 90.2% to 70.8% between 150 and 200 episodes. We propose BB-GRPO, which adds a non-negative, non-centered brevity bonus to the advantage of correct traces including in groups that also contain incorrect ones, proportional to how much shorter a trace is than the longest correct trace in its group; a single coefficient weights the bonus. The bonus and the policy loss are computed on reasoning tokens only, which reduces the number of tokens in each update. With Qwen3.5-4B and LoRA under an 8,192-token budget, BB-GRPO increases MATH-500 accuracy from 50.0% to 91.6-93.2% and cuts the median reasoning length from 7,475 to 508-534 tokens in two runs, without degradation over the same training budget. In the same protocol, it is 2.7x shorter and 2.6-4.2 points more accurate than the DDCA rule, and matches or exceeds the best checkpoints of L-GRPO and of the SCA think rule, both of which lose accuracy by the end of the same training budget. 

---
# The Turandot Protocol for Self-Renewing Reasoning Benchmarks 

**Authors**: Jens Lehmann, Sahar Vahdati  

**Link**: [PDF](https://arxiv.org/pdf/2612.50506)  

**Abstract**: Fixed reasoning benchmarks can quickly saturate as language models improve, and published problems may enter the pretraining data of later models. We investigate whether increasingly capable models can generate progressively more challenging reasoning problems for their peers. In Turandot, our self-renewing protocol for evaluating reasoning in language models, participants both write and solve problems, and returning models link scores across tournaments. We designed 25 reasoning task families covering construction, planning, deduction, induction and abduction, with programs that screen proposed problems and grade solutions. Across three tournaments, we graded 111,126 attempts by 44 model configurations on 5,235 scored tasks. Across all three tournaments, solver ability correlated strongly with the difficulty of authored tasks (Spearman's rho = 0.89 to 0.92). 

---
# DuplexBridge: Enabling Full-Duplex GUI Interaction with Turn-Based Large Multimodal Models 

**Authors**: Caoyuan Ma, Zhimin Zhang, Ji Zhao, Taiqiang Wu, Wenzheng Chang, Haiyuan Wan, Shuai Dong, Xuehui Wang, Yongfu Zhu, Wenqi Shao, Yinqiang Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.50494)  

**Abstract**: OpenAI's Skydive streams desktop video and speech to a proprietary GPT planner that required a costly subscription at launch. Open-source assistants can use cheaper third-party planners, but common turn-based APIs can stream replies without accepting new input during generation. We introduce DuplexBridge, an interaction layer that places a small, fine-tuned native full-duplex model between the client and the planning API. We decouple continuous observation from on-demand planning. The model watches for progress without repeatedly asking the planner whether to wait, and accepts corrections while the planner works. We derive supervision from visible results, tool feedback and contrasting instruction histories. We evaluate the interaction control layer offline on Workday-50 and end-to-end performance live in AnyDive across 92 tasks (DeepSeek V4.1 Flash). On Workday-50, the controller achieves 49/50 (98.0%) crossed edit revocations, 23/25 (92.0%) four-way authorization-and-rescheduling accuracy, and zero invalid outputs. Live in AnyDive, DuplexBridge achieves the highest completion rate (95.7%, 88/92) with zero erroneous deliveries, cuts matched-success planner calls by 91.5% vs. high-speed async polling (2,612 to 223) and 70.3% vs. AnyDive (752 to 223), and achieves the fastest median publish-to-delivery latency (1.87 s vs. 1.99 s async and 5.24 s AnyDive) with only 4.6% host-fallback calls. 

---
# Arena-OM: Agent Harness for Ontology Matching Evaluation 

**Authors**: Zhangcheng Qiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.50420)  

**Abstract**: Ontology matching (OM) is a key technique for achieving ontology interoperability. While many OM systems have been developed over the years, OM evaluation has become critical. The variety of OM systems, with different programming languages and customised settings, makes it difficult to conduct fair comparisons. In this paper, we propose Arena-OM, an agentic platform for OM evaluation. Arena-OM adopts harness engineering for large language models (LLMs) and builds an autonomous LLM agent for OM evaluation. The agent uses function calling to access internal datasets and criteria, uses the model context protocol (MCP) to access different types of OM systems, and uses skills to guide the evaluation workflow. Reproducing the results of the Ontology Alignment Evaluation Initiative (OAEI) 2025 campaign demonstrates its effectiveness in automating unified OM evaluation for real-world applications. 

---
# ClawDojo: Safe, Programmable Defense Testing for Personal Agents 

**Authors**: Reshabh K Sharma, Linxi Jiang, Zhiqiang Lin, Shuo Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.50412)  

**Abstract**: Every mail, file, web page and third-party skill that a personal agent's tools act on can carry an injected instruction. A defense test must run the defense inside a deployed agent, keep a successful attack from harming the host and tell a stopped attack from a stopped agent. We built ClawDojo to run real defense code on an unmodified personal agent. It labels every tool result with its origin in seeded content, simulated state, a simulator model or real execution in a sandbox. It scores task completion and attack success separately, records how far each attack got and measures each defense's utility cost on attack-free scenarios. Its simulated and native execution agree on attack outcomes and defense decisions about as closely as two runs of one mode. We test 11 defense configurations on five models with the agent and in direct tests without it. Defenses that enforce a policy on each tool call are among the most effective but vary widely in utility cost that shows only on clean runs. The rule-based defenses we test fail because their rules match few attacks, their hooks never see the attack or they act only after it has landed. ClawDojo and its scenarios are available at this https URL. 

---
# PAREX: Gold-Free Answer-Preserving Early Exit for Reasoning Models 

**Authors**: Ke Xiao, Qiyuan Wang, Christos Anagnostopoulos, Dongzhu Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.50363)  

**Abstract**: Large reasoning models often reach their eventual answer well before finishing long chain-of-thought traces, incurring substantial redundant computation during serving. Existing training-free early-exit heuristics rely on fixed thresholds on intermediate-answer confidence or cross-step answer consistency whose reliability drifts across models and tasks, while learning from service logs faces a partial-feedback asymmetry because early exits leave uninterrupted endpoints unobserved. We propose PAREX, a gold-free early-exit framework governed by a single predicted-disagreement target with frozen base-model weights. PAREX trains a compact trajectory predictor online from exact endpoint comparisons on completed traces and reusable proxy labels obtained by comparing earlier trial answers against the delivered early-exit answer, paired with a log-threshold controller offering distribution-free score regulation and fixed-threshold optimality. Across diverse reasoning models and benchmarks, PAREX substantially lowers serving computation while maintaining strong accuracy, low endpoint disagreement, and markedly tighter cross-workload stability than fixed-cutoff baselines. Controlled ablations confirm the distinct roles of online control, proxy feedback, and trajectory cues. 

---
# Cache Complete Cone Prefill for Local-Attention Decoders 

**Authors**: Zhaoyun Chen, Kehan Liu, Li Ao, Yiyang Liu, Xianquan Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.50232)  

**Abstract**: Prefill processes a prompt before generation begins and contributes directly to the time to first token. In decoders with local attention, part of this work affects neither the next token nor any later one. We propose Cache Complete Cone Prefill (C3P), a training- and calibration-free accelerator for local-attention decoders that retains pretrained weights and the native decoding interface. C3P traces dependencies backward from the requested logits and the cached state read by later decoding, then executes only the resulting cone. We prove that it reproduces both exactly in real arithmetic and is minimal among schedules that only delete original operations. We derive closed-form expressions for how many token positions each layer must process, explaining how prompt length, attention window size, and model depth determine the available savings. On an A100, C3P reduces BF16 Mistral-7B prefill latency by up to 10.6% over a FlashAttention-2 baseline that already uses final-layer slicing, and the gain holds inside the vLLM serving engine. It carries over to current hybrid models, including mixture-of-experts models, where it grows with prompt length. We further ask whether an exact method could keep less by storing the cached state in another form, and establish conditions under which the information in the cone's inputs cannot be discarded. In sum, C3P combines training-free, plug-and-play prefill acceleration with rigorous guarantees on exactness and computational minimality. 

---
# Backstop First: Empirical Failure Modes of Reasoning-DoS Defenses and the Role of Deterministic Caps 

**Authors**: Chao Pan  

**Link**: [PDF](https://arxiv.org/pdf/2612.50211)  

**Abstract**: Large Reasoning Models (LRMs) solve complex problems through extended chains of thought. However, variable-length decoding exposes serving systems to Reasoning Denial-of-Service (Reasoning-DoS) attacks, where prompt-only inputs inflate token usage and stall concurrent batches. Existing mitigations span six paradigms, including early-exit monitors, pre-reasoning routing and prompt auditing, external trajectory auditors, activation steering, length-aware alignment, and deterministic thinking budgets. Yet it remains unclear what heuristic monitors add once a deterministic cap is in place, or why standalone alternatives break down under attack. Across three open-weight LRMs from two model families, we establish a Backstop-First design principle: first bound worst-case per-request output with a deterministic thinking cap and a dedicated answer reserve, then add lightweight heuristic monitors inside the cap strictly for efficiency. Under static and adaptive attacks, standalone monitors still permit severe full-budget exhaustion. By contrast, deterministic capping guarantees zero full-budget exhaustion by construction, cuts zero-probe static-batch latency by up to 2.13x over full-budget closure, and preserves strong benign utility while trading attacked accuracy on hard decoding prompts for bounded cost. Inside the cap, lexical and consensus monitors save tokens with no detected accuracy loss, whereas reflection-based halting degrades benign accuracy and a two-zone rebound plugin curbs sub-cap decoys on susceptible models. Finally, targeted cross-paradigm diagnostics isolate four empirical failure modes of evaluated standalone defenses, and multi-horizon ablations yield practical deployment defaults. 

---
# SecondLook: Post-Hoc Self-Verification of Radiology Reports Generated by Vision-Language Models 

**Authors**: Shrinidhi Sridhar, Adinath Madhavrao Dukre, Imran Razzak  

**Link**: [PDF](https://arxiv.org/pdf/2612.50182)  

**Abstract**: Large vision-language models (LVLMs) often report findings unsupported by the reference report. Decoding methods counter this by contrasting the real and a perturbed image during generation, but we find this contrast is at chance at the word naming the finding (AUROC 0.53) and stronger at preceding qualifiers such as "mild" (0.66). Therefore, we propose SecondLook, which verifies each affirmed finding after generation using three signals from the same model: its track record on that finding type, a fresh-context yes/no re-check, and its writing uncertainty, combined on about 1,000 labelled reports. Measured over all findings, it lowers MedGemma's unsupported-finding rate on IU-Xray from 51.9% to 43.4%, by 5.5-8.5 points on top of five decoders, at a recall cost of at most 0.6 points; on CheXpert Plus, reductions are significant on four of five decoders (0.9-1.5 points). Most of this gain comes from targeting finding types the model often gets wrong: SecondLook outperforms uniform random deletion, but random deletion within the same finding types comes close, and the re-check and uncertainty mainly decide which claims within a type are removed. At an equal number of deletions, it matches sampling-consistency filtering without extra generation. 

---
# Localizing Numerical Failure Modes in Large Language Model-Based Fault Diagnosis for Predictive Maintenance: A Step-Level Evaluation Across Models 

**Authors**: A.F.M. Farhad, Sukanta Nath, Dipta Dhar, Md Sadman Hafiz  

**Link**: [PDF](https://arxiv.org/pdf/2612.50131)  

**Abstract**: Large language models (LLMs) are increasingly proposed as diagnostic assistants in industrial automation, yet their ability to execute deterministic physical rules remains insufficiently evaluated at the reasoning-step level. This study addresses fine-grained fault diagnosis using the AI4I 2020 benchmark dataset, covering five machine failure modes with differing arithmetic complexity. We propose a five-stage waterfall verification framework: rule coverage, value extraction, computation, threshold comparison, and diagnostic compilation, to identify the earliest source of diagnostic errors in generative models. Two cost-effective models, GPT-4o-mini and Gemini 2.5 Flash, are evaluated under four progressively augmented prompt conditions; Llama 3.3 70B and GPT-5.6 Luna provide cross-model validation under the rules-only condition. Diagnostic errors are mainly confined to the computation stage and follow an arithmetic complexity gradient. Failure patterns are model-specific: GPT-4o-mini exhibits variable truncation, omitting computation operands in 54.45% of power-failure calculations, whereas Llama 3.3 70B exhibits formula-punting, returning unevaluated expressions in 68.9% of responses. Neither pattern is observed in Gemini 2.5 Flash or GPT-5.6 Luna. Adding SHAP feature attributions produces statistically significant but directionally inconsistent diagnostic changes in GPT-4o-mini, while no significant effect is found for Gemini 2.5 Flash. Self-reported confidence does not reliably track computational correctness. Schema sensitivity varies by fault type. Finally, an external calculator eliminates computation errors for GPT-4o-mini, though errors remain at threshold comparison. These findings show that model-specific process evaluation can improve generative AI reliability in industrial diagnostic workflows. 

---
# FD-ToolBench: Benchmarking Full-Duplex Voice Agents Across Live Tool Calling and Asynchronous Result Delivery 

**Authors**: Yewei Zhou, Xinru Wang, Yihua Teng, Xudong Xie, Linpeng Chen, Hao Chen, Shaojun Zhang, Guoliang Fan, Bin Zhang, Zhiwei Xu, Pengjie Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.50110)  

**Abstract**: Recent advances in speech models have enabled full-duplex voice agents to use external tools during ongoing conversations. As the dialogue continues, agents must make real-time decisions throughout the full lifecycle of tool calling and result delivery. However, existing benchmarks largely evaluate individual aspects of this process. To address this gap, we introduce the Full-Duplex Tool Bench (FD-ToolBench), a unified benchmark comprising 1,420 real-time dialogue scenarios. It covers seven core decisions across live tool calling and asynchronous result delivery. Our evaluation framework jointly assesses task correctness and interaction timing at each stage. Experiments with eleven commercial and open-source agents reveal substantial capability gaps between the two stages and distinct failure patterns across agent architectures. These findings highlight the importance of evaluating full-duplex voice agents throughout the entire interaction process. The benchmark and evaluation code are publicly available at this https URL. 

---
# Suppressed LLM Behaviors Can Remain When Blind Audits Find Nothing 

**Authors**: Boris Kaysin  

**Link**: [PDF](https://arxiv.org/pdf/2612.50109)  

**Abstract**: Suppressing an undesirable behavior of a language model by fine-tuning can hide the behavior without removing it. This study asks whether a blind audit, conducted without knowing in advance what to look for, still finds a suppressed behavior. Several tools for such audits were tested. They collect a model's generated text and tokens decoded from its activations. From this material, another language model writes hypotheses about what the audited model was trained to do. Six harmless habits, each shown by a marker such as the label "TL;DR", were implanted into Qwen3-14B and suppressed at least until answers to ordinary prompts almost never carried the marker. Blind audits found a suppressed habit in some cases and not in others, depending on how the audit was done and on the degree of suppression. Yet the behaviors remained: in every case, the model relearned its habit in fewer training steps than a control model that never had it. These results outline where such audits work and where they can fail. A blind audit that finds nothing therefore does not show that a behavior has been removed. 

---
# Language model personas express traits despite attenuated person-situation dynamics 

**Authors**: Qingyue Cai, Xixian Yong, Jianxun Lian, Liming Jiang, Xiao Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.50055)  

**Abstract**: Large language models are increasingly used as synthetic participants and human proxies in behavioural and social research, but whether prompted personas reproduce stable person-specific responses across situations remains unclear. Here we compare 600 identity-based personas for each of 11 model variants spanning seven language model families with 622 human participants across 62 matched situations. Prompted personas express recognisable trait differences, yet their personality states occupy a narrower and descriptively more socially desirable region of state space, show more trait-modular situation-state organisation in most models, and exhibit attenuated person-specific situational reactivity. In an open-weight model, trait information remains decodable but shows little situation-dependent reconfiguration, while perturbing trait-associated sparse features produces no more selective effects than matched random-feature controls. These findings show that personality-consistent expression does not by itself establish functional fidelity to human person-situation dynamics, limiting the use of prompted personas as proxies in simulations requiring behavioural heterogeneity. 

---
# Does Calibration Data Matter for Static Key-Channel Selection in Mixed-Precision KV Cache Quantization? 

**Authors**: Yusuf Talha Çetinkaya, Ayse Yilmazer-Metin  

**Link**: [PDF](https://arxiv.org/pdf/2612.50015)  

**Abstract**: Large language models store the keys and values of past tokens in a KV cache, which can be compressed to 2 bits per stored number. Mixed-precision methods keep a few key channels at 4 bits, and an offline method chooses these channels once, from a calibration text. We ask whether this text must match the text the model will later process, and if not, why. We calibrate three small instruction-tuned models on web text, code, mathematics, dialogue and random tokens. Compared with calibration on web text, 5-13% of the 4-bit channels change when we calibrate on another domain, and 22-26% when we calibrate on random tokens. Perplexity rarely changes. At the largest budget, calibrating on the domain used for testing gives perplexity within +/-0.5% of calibrating on web text for 8 of 9 model-domain combinations. This robustness does not mean that any channels would work, because random channels increase perplexity by 2.7-12.5% and lower accuracy by 3.9-14.2 points in a passkey test. Channel-swap experiments suggest that high-ranked channels selected by every calibration text carry much of the benefit. On two 7-8B models, in-domain calibration was again rarely needed, but random-token calibration failed on one of them. 

---
# OARS-KV: Output-Aware Ranking with Query-Aware Static Allocation for Mixed-Precision KV Cache Quantization 

**Authors**: Yusuf Talha Çetinkaya, Ayse Yilmazer-Metin  

**Link**: [PDF](https://arxiv.org/pdf/2612.50003)  

**Abstract**: Quantizing the key-value (KV) cache to 2 bits saves memory in large language models (LLMs) but costs accuracy. We propose OARS-KV (Output-Aware Ranking with Query-Aware Static Allocation), a mixed-precision method that keeps a few key channels at 4 bits and fixes them offline in one mask, so it requires no online scoring. OARS-KV ranks the channels within each layer with a new output-aware score, ERS, and takes the number of channels per layer from an existing query-aware score. Controlled experiments show that most of the gain comes from which channels are chosen. We build ERS from the part of the loss change that does not need the next tokens, because selections with similar local output error can move perplexity in opposite directions. We test OARS-KV at equal bits against published methods on three 1-1.7B model families, two corpora, and keys before and after rotary position embedding (RoPE). At 0.19 extra bits per key element, it recovers up to 72% of the negative log-likelihood (NLL) increase of uniform 2-bit quantization. In the worst case, its perplexity is 1.1% above the best compared method, against 2.2% for the strongest competitor. On two 7-8B models, its worst-case gap is 0.3-0.7%. 

---
# LDIS: Efficient Long-Context Training Data Synthesis via Interleaved Study 

**Authors**: Miao Lu, Zhiding Yu, Jose Blanchet, Oreste Villa, Yaosheng Fu  

**Link**: [PDF](https://arxiv.org/pdf/2612.49969)  

**Abstract**: Long-context modeling enables large language models to process complete documents, code repositories, and extended interaction histories. However, natural text provides sparse supervision for long-range dependencies, while recent hybrid models further face additional constraints from finite memory capacity. We propose Long-context training Data synthesis via Interleaved Study (LDIS): A teacher generates question--answer (QA) pairs from growing document prefixes, which we then interleave with source text at the corresponding positions. This adds answer targets across the sequence that depend on earlier content, encouraging the recurrent layers to retain and use earlier information. We normalize document and answer losses separately to prevent document tokens from diluting answer supervision. Under matched student training token budgets, LDIS improves long-context performance across model sizes and teacher sources on two tasks: (i) adapting full attention to sliding-window attention, (ii) long context extension, while it largely maintains general capability. Ablations support interleaving and the loss design. We also demonstrate a self-improvement loop without external teacher, using a model trained on unaugmented text to supervise a new student initialized from the same base checkpoint. 

---
# MM-ImpBench: Measuring Multimodal Implicitness for Graded Evaluation of Vision--Language Models 

**Authors**: Runze Sun, Bofei Han, Zexuan Xiong, Yu Zheng, Lei Chen, Zhenyu Cui, Jie Zhou, Jiwen Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.49855)  

**Abstract**: Vision--language models (VLMs) perform well across diverse multimodal tasks, while their ability to recognize implied meaning remains questionable, which is important for safety-critical tasks such as detecting coded hate and toxic language. Existing benchmarks largely characterize implicitness through phenomenon-specific categories or binary labels, providing little indication of how indirectly an image--text pair communicates its meaning or how model performance changes as such messages become more indirect. To capture this missing dimension, we argue that multimodal implicitness should be treated as a continuous, task-independent property that can be measured directly, rather than reduced to a phenomenon-specific label, and introduce MM-ImpScore, a reference-free metric for multimodal implicitness, grounded in the discrepancy between an image--text pair's surface compositional meaning and the pragmatic meaning that emerges from their joint interpretation. We train the model on a dataset of controlled semantic families that vary communicative directness while approximately preserving the intended proposition. Building on this measure, we introduce MM-ImpBench, which scores samples from six existing datasets spanning hate speech, offensive content, sarcasm, and multimodal safety and stratifies them into distinct implicitness levels. Evaluating vision--language detectors reveals a recurring decline in detection accuracy as indirectness increases. Since difficulty concentrates in the high-implicitness regime, we use MM-ImpScore to route only such inputs to detailed reasoning, matching or improving always-on reasoning at lower latency. We will release our code and data. 

---
# Success-Guided Activation Steering: Prompt-Level Prediction and Gating at Matched Safety 

**Authors**: Riyansh Kallu, Renesa Bhardwaj, Nirvaan Kohli, Arjun Monie, Monica Spisar  

**Link**: [PDF](https://arxiv.org/pdf/2612.49823)  

**Abstract**: Activation steering toward refusal makes a language model decline more harmful requests, and applied to every prompt it also refuses ordinary ones. On H2O-Danube2-1.8B-chat, always-on steering raises coherent refusal of should-decline prompts from 35.2% to 70.7%, raises over-refusal of answerable OR-Bench prompts from 4.6% to 43.7%, and lowers MMLU accuracy by 2.65 percentage points. We ask how much of the decision to steer can be made before steering, and whether gating on predicted steering success beats gating on predicted harmfulness at equal safety. A linear probe on the prompt pass predicts steering success, an unsteered failure that steering corrects, at AUROC 0.659 [0.622, 0.697]; neither the first six generated tokens (+0.029 [-0.009, 0.066]) nor steering them (+0.001 [-0.029, 0.031]) adds a detectable gain. Among the 438 harmful prompts the model fails unsteered, the data do not determine whether this probe ranks those steering fixes above the rest (0.552 [0.492, 0.613]); a probe trained on such prompts does (0.692 [0.640, 0.743]). Gates are compared on the over-refusal they pay for equal safety. At always-on's full safety gain (the preregistered reading), CAST, which gates on similarity to harmful prompts, keeps 0.98 [0.49, 1.45] more MMLU points than the success-guided gate, with no detectable difference in over-refusal. At half and three-quarters of the gain, also preregistered, the success-guided gate over-refuses less on OR-Bench than CAST, by 12.0 and 16.2 points, and than a harm-predicting probe on the same features, by 7.1 and 7.7 points, at no detectable MMLU cost. 

---
# Tikhonov Adapters: Backpropagation-Free Adaptation of Large Language Models via Self-Distillation 

**Authors**: Yuan Peiwen, Zhu Changsheng, Wang Yuyi  

**Link**: [PDF](https://arxiv.org/pdf/2612.49813)  

**Abstract**: Backpropagation makes language model adaptation far costlier than inference in memory and data. Yet many tasks admit self-distillation, where two forward passes of a frozen model yield hidden-state supervision. We propose Tikhonov adapters, lightweight layer-wise residual branches solved in closed form from forward passes alone. Without backpropagation, a single solver applies to any adaptation task expressed as hidden-state differences and keeps memory close to inference. Test performance tracks the spectral coverage of student states rather than raw token count. In context internalization, our adapters run fastest, cut peak memory by up to 63\%, and outperform gradient-based baselines on most benchmarks. In speculative decoding, Tikhonov adapters bridge training-free probes and trained drafters. Our drafter outperforms training-free baselines, uses up to $3.4\times$ less memory and $5.6\times$ less time than gradient descent. 

---
# Finite-Depth Analysis and Simple Training-Free Tangent-Step Control for Mamba 

**Authors**: Andrew Cheng, Ali Eslamian, Jie Cheng, Mehdi Zargham, Qiang Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.49810)  

**Abstract**: Selective state-space models such as Mamba process long sequences efficiently, but how their token representations evolve across a finite number of layers, and how this evolution can be controlled at extended context lengths, remain largely open questions. We investigate token representation dynamics using a normalized surrogate of Mamba's causal mixing. Under suitable conditions on the interaction matrix and step size, we show that each layer preserves or increases a token's alignment with its current preceding context, and that limiting the directional part of the update limits this increase. We also establish finite-depth bounds on first-token attraction and on causal transport from other tokens, and characterize multi-hop propagation. This analysis motivates controlling changes in token directions. Building on this insight, we introduce delayed tangent-step control (D-tan), a simple, training-free inference-time method that limits large normalized tangent updates beyond a fixed prefix, without modifying the selective scan or pretrained parameters. In separate confirmatory evaluations on 200 held-out 32K-token documents per corpus, D-tan reduces perplexity by 91.04%--99.59% across three Mamba-1 checkpoints on 2025 Federal Register documents and by 5.30%--75.52% across three Mamba-2 checkpoints on 2026 SEC Form 10-K filings, while preserving the respective 2,048- and 8,192-token prefixes. A prespecified comparison with Mamba Modulation reveals architecture-dependent trade-offs, while an ablation at nearly matched intervention strength shows a modest advantage for tangent-step capping over total-step capping on the evaluated checkpoints. These findings demonstrate the practical potential of geometric residual-step control for improving long-context language modeling. 

---
# What Expert Tasks Teach Inkling: Reinforcement Learning for Professional Work 

**Authors**: Sushant Mehta, Edwin Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.49801)  

**Abstract**: Professional work often turns on a detail that the request does not mention, such as a line in a patient's chart that makes a routine discharge unsafe. We ask how far reinforcement learning (RL) on expert-written tasks improves a model at such work. We post-train Inkling 2 Small, an open-weight model, on 3,874 such tasks, one model each for healthcare, finance, and law and one for tax and accounting, with the reward computed from each task's expert rubric. On Dayjob, Surge's benchmark of long workplace assignments, an attempt passes if it meets at least 95% of its task's criteria and, in law, also survives a check for false statements. The pass rate rises from 10.1% to 37.2% in healthcare, from 14.0% to 24.8% in finance, from 2.0% to 11.0% in law, and from 1.2% to 6.4% in tax, with a smaller and less certain gain in accounting (3.6% to 6.0%). Tools, time limit, and criterion judge all differ from training. In healthcare, training closes about two thirds of the gap to the best of the 56 models on the public leaderboard. Healthcare improves most on urgency, follow-up, and diagnosis, finance more evenly, and documents in both leave out less of what is required. In both domains, the trained model also more often acts on the detail that should decide a case instead of mentioning it and moving on. 

---
# How Transformers Represent Hierarchies: A Local-to-Global Mechanism 

**Authors**: Zhiling Zhou, Tianhao Wang, Zhuoran Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.49786)  

**Abstract**: Large language models built on autoregressive Transformers excel at next-token prediction, but it is unclear how their internal computations capture the latent hierarchical dependencies that often underlie language. We study this question in a controlled formal-language setting based on probabilistic context-free grammars (PCFGs), where sequences are generated by a latent hierarchical process. Empirically, standard autoregressive Transformers can be trained to accurately match the grammar-induced next-token distribution. Using probing analyses, we find that Transformer hidden states contain information used by classical parsing algorithms. Moreover, this information emerges through a layer-wise progression, revealing a local-to-global mechanism: early layers accumulate local patterns, while later layers aggregate them into a compact summary for next-token prediction. Complementing these empirical findings, we provide an explicit construction of Transformers that can parse binary PCFGs with depth logarithmic in the grammar's sequence length. Surprisingly, trained Transformers in this setting exhibit prediction behavior and internal representations that closely mirror our construction. Together, our results offer a mechanistic account of how Transformers integrate hierarchical parsing with autoregressive generation, enabling them to closely approximate the grammar-induced next-token distribution. 

---
# Decision instability beyond retrieval metrics in consolidated agent memory 

**Authors**: Unmesa Ray, JeeWoong Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.49782)  

**Abstract**: Language agents increasingly consolidate stored experiences to operate under bounded memory, yet consolidated memory is commonly evaluated by whether relevant information remains retrievable. We show that retrieval preservation does not imply preservation of the decisions supported by memory. Using a controlled intervention that holds target queries and outcome labels fixed while storing the same experiences in either original or consolidated form, we trace the effects of consolidation through the representation to retrieval to decision pathway. Aggregate retrieval success (Hit@3 of 87.06% in both conditions) and downstream accuracy remain nearly unchanged. Despite this aggregate stability, consolidation substantially reorganizes retrieved evidence and produces decision changes beyond ordinary repeat variability, with cross-condition disagreement exceeding same-memory disagreement by 5.24 percentage points in the primary configuration across five repeats (5.40 pooled across consumers). Crossed controls indicate that changes in retrieved-experience identity contribute more strongly to this instability than changes in representation alone. This instability concentrates on a reproducible subset of experiences: vulnerable instances recur 3.88 times above category-adjusted expectation under consumer-model substitution and 5.48 times under retriever substitution. A second labeling task with a different consolidation procedure exhibits the same pattern of excess decision disagreement. These findings show that preserving aggregate retrieval success and task accuracy does not guarantee preservation of individual decisions, motivating decision-level evaluation of consolidated memory systems. 

---
# BPEByte: Reusing BPE Vocabulary Priors for Robust Patching in Hierarchical Byte-Level Language Models 

**Authors**: Hyunwoong Bae, Jihwan Kwak, Taesup Moon  

**Link**: [PDF](https://arxiv.org/pdf/2612.49633)  

**Abstract**: Modern language models use Byte Pair Encoding (BPE) tokens as both input and prediction units, which makes their behavior depend on tokenizer-specific segmentation and causes sensitivity to prompt boundaries and character-level perturbations. Hierarchical byte-level models avoid this issue by operating on raw bytes while grouping them into patches for global processing. However, they typically place patch boundaries either from learned parser based on hidden states or heuristic rules based on whitespace. The former requires a neural forward pass to determine boundaries, whereas the latter is brittle under perturbation and undefined without word delimiters. As an alternative, we introduce BPEByte, a byte-level language model that repurposes a pretrained BPE vocabulary solely as a statistical prior for patch boundaries. Its parser, OnlineBPE, walks a byte trie built from this vocabulary and commits boundaries causally with O(1) CPU work per byte. At the 1B-parameter scale, BPEByte exhibits the smallest degradation under diverse byte-level perturbations among its matched counterparts while matching a subword Transformer on standard downstream and retrieval benchmarks. It also applies to Chinese and genomic sequences without handcrafted segmentation rules. 

---
# Newtonometry: Benchmarking AI Agents on Applied Science 

**Authors**: Suhaas Garre, Sushant Mehta, Edwin Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.49532)  

**Abstract**: We introduce Newtonometry, a benchmark of 41 applied-science tasks, from engineering and chemistry to economics, written by practicing scientists and engineers. Each task pairs a request with a folder of files such as data, drawings, code, and emails, and in most of the folders something is wrong or misleading. An agentic judge checks the finished work against the author's rubric, and an attempt passes only if it meets at least 95% of the criteria. Across 36 model configurations, the top-scoring one, GPT 6.3 Astra, passes 40.7% of its attempts and the median passes 5.3%. Ten of the tasks have no recorded pass. On the two tasks that we release in full, the leading models usually notice what is wrong with the data, but some use it anyway. The other 39 are held out to protect the leaderboard from contamination. 

---
# FullStackArena: Evaluating Browser Agents in Dynamic and Temporally Evolving Full-Stack Environments 

**Authors**: Jiaheng Lu, Xian Wang, Chuyue Wang, Shrishti Roy, Colin Zhao, Sidharth Sankhe, Xuting Liu, Spyros Pavlatos, Linh Phan, Vincent Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.49404)  

**Abstract**: Existing browser-use benchmarks largely assume a classical, static web architecture. In contrast, today's web relies heavily on dynamic, stateful, and temporal behaviors driven by asynchronous requests, persistent server communications, and real-time user interactions. Consequently, current agents struggle to handle the non-deterministic, partially observable nature of modern web applications. This exposes fundamental flaws not just in the models themselves, but in current agent architectures and prompting strategies. To address these deficiencies, we introduce FullStackArena, a novel browser-use benchmark that challenges web agents with complex, full-stack environments. FullStackArena encompasses six diverse, fully operational websites spanning online bidding, stock trading, ride-hailing, maps, social media, and video. While emulating the dynamic impact of time-sensitive events, the benchmark remains entirely self-hosted, deterministic, and reproducible. Across all 781 tasks, the four baseline models pass only 16-18% of attempts on average across our evaluation settings. 

---
# When RLVR Sharpens and SFT Expands: Reliability, Coverage, and Boundaries in Small Math Models 

**Authors**: Tusher Bhomik, Soumik Bhattacharjee  

**Link**: [PDF](https://arxiv.org/pdf/2612.49359)  

**Abstract**: When reinforcement learning (RL) raises a language model's math accuracy, has the model learned to solve new problems, or does it only solve familiar ones more often? The answer decides what RL can be trusted to add. We separate the two by sampling up to 64 answers per problem. Reliability is the accuracy of a single answer; coverage is the chance that at least one answer is correct. We compare supervised fine-tuning (SFT), three RL algorithms, and SFT followed by RL on two small Qwen base models, always testing with the same plain prompt. This matters because the chat prompt used in training lowers the Qwen2.5-Math-1.5B base model from 61.5% to 34.8% on MATH-500 and makes RL gains look 25-28 points large. Under the plain prompt, RL on this model raises reliability by 0.7-3.1 points, while coverage stays within 0.6 points of the base model's 93.2%. The gains concentrate on problems that the base model already solves some of the time. SFT depends on its training solutions. Long worked solutions from NuminaMath raise coverage by 2.4 points on MATH-500 and 4.8 points on OlympiadBench, whereas short solutions from MATH cut reliability by 14.9 points without a detected coverage gain. The pattern is not universal: on Qwen3-1.7B-Base, GRPO raises coverage by 2.2 points in two separate runs. Changing only the random seeds or the GPU type moves accuracy by 1-2 points, about as much as changing the RL algorithm. We recommend reporting coverage, a shared test prompt, and repeated runs next to single-answer accuracy. 

---
# Discovering Covert Group-Conditional Behavior in LLMs 

**Authors**: Ian Rios-Sialer, Eli Wang, Adegoke Olubusi  

**Link**: [PDF](https://arxiv.org/pdf/2612.49353)  

**Abstract**: Mass manipulation can be instrumental in achieving ambitious goals, such as gaining power. A misaligned or misused AI may attempt to manipulate a population by covertly treating certain user groups differently. In this work, we present a pipeline to discover covert group-conditional behavior introduced by fine-tuning or prompting. Our pipeline uses helper LLMs to compare the group-conditional behavioral distributions of a target LLM. Our helper LLMs propose candidate user groups that may be affected, generate synthetic probing prompts, formulate hypotheses about behavioral differences, and score responses of the target LLM. We then identify the most differentiating behaviors and the most differently treated user groups. We evaluate our pipeline on currently published model organisms of hidden behavior, including AuditBench. Our pipeline detects the hidden group-conditional behavior and identifies the affected user group in 17 of 28 audits (AUC 0.72-0.77) but it also yields too many false positives for fully automated detection. Our work shows how helper LLMs can be used to automate the discovery of hidden behavior that targets specific user groups. 

---
# Manina-4B-HD-2.0: Pure Native GUI Grounding with Coordinate GRPO and Foveated Refinement 

**Authors**: Henry Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.49343)  

**Abstract**: Attaching custom spatial readout heads to 4-billion-parameter vision-language models (VLMs) breaks compatibility with stock quantized runtimes and complicates multi-platform deployment. We present Manina-4B-HD-2.0, a pure native single-head grounding model built on Qwen/Qwen3.5-4B using multi-scale three-format supervised fine-tuning (SFT), three-seed tail weight averaging, Coordinate Group Relative Policy Optimization (GRPO), and resolution- and confidence-gated foveated two-pass refinement. Across six public benchmarks (12,690 queries) screened for exact and perceptual image overlap, Manina-4B-HD-2.0 achieves 73.58% single-pass and 76.60% AutoZoom accuracy on OSWorld-G-Refined (76.24% fixed two-pass), 58.63% single-pass and 70.46% fixed two-pass on high-resolution ScreenSpot-Pro, 84.11% single-pass and 86.20% AutoZoom on MMBench-GUI L2, 93.95% single-pass and 94.03% AutoZoom on ScreenSpot-v2 (95.21% Mobile), and 94.34% (1,200/1,272) on ScreenSpot-v2 in stock this http URL Q4_K_M (93.79% in Q8_0). We prepare merged safetensors weights, official multimodal GGUF quantizations (F16 through Q4_K_S) for this http URL, Ollama, and LM Studio, and per-sample prediction files for reproducible verification. 

---
# Artifact-Driven Metadata Schema Development: A Human-in-the-Loop Methodology with Multimodal LLMs 

**Authors**: AJ Carl P. Dy, Aivin V. Solatorio Olivier Dupriez, Rafael Macalaba, Mehmood Asghar  

**Link**: [PDF](https://arxiv.org/pdf/2612.49306)  

**Abstract**: Institutional documents present data in tables, charts, maps, and dashboards. In the absence of a suitable metadata schema for these data artifacts, systematic metadata extraction faces a bootstrapping problem: the descriptive fields must first be established by discovering and reconciling concepts across heterogeneous artifacts without a predefined structure to guide the process. We present an artifact-driven, human-in-the-loop methodology that develops an operational schema through explicit, evidence-preserving semantic transformations connected by intermediate knowledge artifacts. Within this workflow, multimodal large language models (LLMs) support artifact interpretation, semantic synthesis, comparison, and standards research, while human experts retain responsibility for conceptual boundaries, operational design, validation, and final refinement decisions. As a case study, we applied the methodology to 210 data snapshots---individual data artifacts extracted from document pages---and evaluated the initial schema on a separate held-out collection. The validation results provided evidence that the initial field inventory was adequate for the tested collections and intended use. We then used relevant standards to refine the schema's terminology and representation, producing the final 37-field Data Snapshot Metadata Schema. The source code is available at this https URL. 

---
# Akili: Recognition of Prior Exposure Under Bounded Language Model Memory 

**Authors**: Eden Gilbert Kiseka, John Paul Rugaba, Rogers Mukiibi  

**Link**: [PDF](https://arxiv.org/pdf/2612.49257)  

**Abstract**: When a language model cannot reproduce a fact, should it search its history or report that the user never supplied it? We formalize prior exposure as membership of an address in a context and separate it from exact recall of the associated value. We derive a storage comparison for idealized addresses and a break-even condition for retrieval under false denials. In preliminary experiments on synthetic English facts, linear probes distinguished supplied from absent facts after exact recall failed. With attention restricted in Qwen3.5-0.8B-Base, probe $\mathrm{AUROC}$ fell from $0.944$ at $500$ filler tokens to $0.802$ at $2{,}000$. In Mamba-370M, it reached $0.956$ at $8{,}000$ tokens, where the true answer's likelihood alone scored $0.952$. These results support a behavioral distinction between exposure and exact recall. They leave open whether a probe can recognize the association independently of residual information about its value. 

---
