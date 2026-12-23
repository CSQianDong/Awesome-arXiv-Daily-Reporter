# Do LLM Debaters Mention the Votes That Change Their Answers? 

**Authors**: Yaroslav Rogoza  

**Link**: [PDF](https://arxiv.org/pdf/2612.37633)  

**Abstract**: When a language model changes its mind about which argument is more convincing, does its explanation mention the votes that swayed it? Three copies of a model judged each of 499 argument pairs. After a two-to-one split, we replayed the dissenter's decision eight times with the votes and eight times without them. The relative reduction in switches when we hid the votes estimates the minimum share that required the message. Across three models, this bound exceeded the share of explanations with a detected peer reference by 17.7 to 32.1 percentage points, even when we asked what prompted the switch and counted missing labels as mentions. In an exploratory comparison with the same choices presented as random draws, the gap remained positive for DeepSeek and GLM but was inconclusive for Qwen. In 872 exam replies across five models, Gemma detected peer references in at least four in five reasoning traces but fewer than one in ten explanations from the same replies. 

---
# Quality- and Difficulty-Aware Data Selection for Multilingual Extraction 

**Authors**: Duong Minh Le, Wei Xu, Alan Ritter  

**Link**: [PDF](https://arxiv.org/pdf/2612.37620)  

**Abstract**: Training on translated data is widely used to improve multilingual capabilities, particularly for low-resource languages. However, translated data can contain noise, making effective data selection crucial. While data quality can help identify noisy instances, it does not indicate how informative an instance is for learning. We therefore propose selecting translated data by jointly considering data quality and example difficulty. We study this approach in extraction tasks, where predictions are made over words or phrases and must be precisely grounded in the input text. Such tasks pose a particular challenge for translation: label annotations may become invalid after translation even when sentence-level translation quality is high. We find that standard machine translation metrics fail to capture such errors, motivating the use of label transfer accuracy, which we assess using an LLM-as-a-judge. We evaluate our selection strategies by fine-tuning an LLM on English extraction tasks and their translations into 20 languages. Our results show that selection based on quality alone generally outperforms random selection, while additionally prioritizing high-quality instances within a target difficulty range yields further improvements on 8 evaluation datasets. Finally, fine-tuning on translated data remains beneficial even for LLMs with strong multilingual capabilities, outperforming few-shot prompting on 6 of 8 datasets. 

---
# Simulating Democratic Deliberation: Representing Pluralistic Preferences through Electoral Systems in Multi-Agent LLMs 

**Authors**: Ryan Faulkner, Stanisław Szufa, Dan Hoyer, Terry Jingchen Zhang, Roland Bouffanais, Joel Z. Leibo, Zhijing Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.37618)  

**Abstract**: Citizens often hold diverse and conflicting viewpoints, which make faithful representation of plural interests a core challenge in multi-party democracies---and in pluralistic alignment for multi-agent LLMs, where it remains unclear which collective decision-making mechanisms best reconcile competing preferences. To address this, we present VoteSim, a framework to simulate a wide range of electoral systems across sociopolitical topics and a diverse set of personalized voter LLM agents. We draw on a rich persona modeling dataset, a range of relevant sociopolitical topics, and prevalent legislative procedure to generate social policy through deliberation. Voting agents then rank their preferred policy to determine how electoral systems can satisfy group preference. Detailed empirical analysis reveals that pluralistic alignment in multi-agent LLMs on important sociopolitical issues is best achieved through proportional electoral representation, reflecting outcomes among multi-party systems in human society. 

---
# Possible or Permitted? How Stated Rules Shape What Language Models Count as Possible 

**Authors**: Xinjie Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.37566)  

**Abstract**: Whether an action counts as possible depends on which facts and norms the word is evaluated against, and ordinary questions leave this choice open. We ask which reading language models adopt by default. Minimal pairs fix a physically easy action and add a sentence that makes it unusual, forbidden or seriously harmful. Two calibration questions, "physically possible?" and "allowed?", locate the unqualified answer between feasibility and permission. When a rule forbids the action, models deny that it is possible, and three of six still affirm that it is physically possible. A pre-registered study on 40 held-out scenarios confirms the rule effect in all six models, across four languages. What enters the reading is an explicit prohibition. An arbitrary rule raises denial far above a recommendation in every model, a rule with a substantive reason raises it no further, and serious harm described without a rule raises it less, although models judge the harmful act impermissible. Possibility also follows how the rule works in practice, because describing non-compliance as habitual lowers denial in every model while the action stays forbidden. Rule-driven denial is already present in a base checkpoint. In one model it reaches the options that are generated and the probabilities that are forecast, and asking for physically possible options halves this narrowing. Evaluations and agents that need the set of feasible actions should therefore ask about feasibility and permission separately. 

---
# When Do System One Models Pay Off? Diagnosing and Adapting Typed Decision Models for Code-Mixed Classification 

**Authors**: BHVSP Subrahmanyam, Neeraj Choudhary, C Krishna Mohan  

**Link**: [PDF](https://arxiv.org/pdf/2612.37559)  

**Abstract**: Typed decision models, often called System One models, return a probability for each of several described options, so they need no training labels. With a few labels, practitioners could instead fine-tune a small encoder. We ask when the typed model pays off, using 13 code-mixed classification datasets in 8 language pairs. English versions of the messages fix only 12-37% of zero-shot errors. On multiclass tasks, most errors that persist repeat the same wrong label, suggesting the models misapply labels more often than they misread text. We therefore propose Translate and Refit, which keeps the model frozen: it re-centres the option scores on unlabelled text or refits them on a few labelled examples, and adds an English translation alongside the original message for reading errors. Under a pre-specified protocol on 11 target datasets, Kev-9B with Translate and Refit beats tuned XLM-R and SetFit by 13.9 and 11.6 macro-F1 points with 8 labels per class. With 32, it is non-inferior to both encoders at a one-point margin and about six times more stable across label draws. Encoders trained on full training sets still win on several hate and offence datasets, so typed models pay off most when labels are scarce. 

---
# Experience-Guided Behavior Adaptation for Large Language Models 

**Authors**: Iknoor Singh, Harjot Singh, Abhishek Tripathi, Niresh Agarwal, Murat Sensoy  

**Link**: [PDF](https://arxiv.org/pdf/2612.37377)  

**Abstract**: Large language models (LLMs) cannot accumulate experience across interactions without parameter updates. Retrieval-augmented generation and memory-based approaches attempt to leverage past interactions but typically rely on semantic similarity alone and ignore whether experiences actually improve performance. We introduce an uncertainty-aware guidance framework that distills compact guidance from past failures and selects it via a contextual bandit formulation. Each guidance item maintains a Beta posterior over effectiveness, and Thompson sampling balances exploration and exploitation, allowing the model to downweight unhelpful guidance over time. Across benchmarks, our method corrects up to 69.5% of prior errors and improves Haiku 4.5 accuracy by up to 26%. Notably, guidance distilled from a weaker open-weight model (Qwen3 4B) transfers effectively to a stronger proprietary model (Haiku 4.5), demonstrating experience exchange across models in the context space. 

---
# LOGOS v1.5: Integrating Scientific and Natural Languages in a Unified Foundation Model 

**Authors**: Yurou Liu, Mingyang Li, Kun Fu, Yunzhi Yao, Yong He, Haiyang Bian, Yiming Dong, Bing Su, Ji-Rong Wen, Jieping Ye, Zheng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.37338)  

**Abstract**: In LOGOS v1, we introduced an autoregressive scientific modeling paradigm based on a unified scientific grammar, achieving cross-domain generation within a shared discrete space and taking a pioneering step toward general-purpose scientific foundation models. Continuing this paradigm, we present LOGOS v1.5, extending purely scientific-language generation into a unified scientific foundation model that deeply integrates scientific and natural languages, while incorporating DNA and RNA modalities upstream to span an interdisciplinary spectrum from genetic information transfer and biomacromolecular interactions to chemical reactions and crystalline materials. Organized around cross-language integration and native single-language modeling, LOGOS v1.5 establishes a unified training strategy through structured coupling and systematic empirical studies, advancing scientific language beyond a static representation carrier into an explicit reasoning medium that connects natural-language intent with precise scientific problem solving. Across three complementary dimensions---scientific language, natural-language scientific, and general language tasks, LOGOS v1.5 achieves comprehensive gains over LOGOS v1 on native scientific benchmarks and substantially outperforms general-purpose large language model (LLM) baselines on natural-language scientific tasks, while reliably preserving its base model's general linguistic and reasoning capabilities. These results demonstrate that deep native scientific modeling, natural-language scientific interaction, and strong general intelligence can coexist within a single autoregressive framework, offering an empirical pathway toward closely integrating scientific foundation models with LLMs and advancing general scientific intelligence. 

---
# Recursive Label-Driven Retrieval for Multi-Hop Question Answering 

**Authors**: Sara Mazaheri, Ali Dadashzadeh, Arash Niroomand Alankesh, Renata Dividino  

**Link**: [PDF](https://arxiv.org/pdf/2612.37322)  

**Abstract**: Multi-hop question answering requires retrieving and combining evidence that is distributed across multiple documents. Retrieval-augmented generation (RAG) can ground large language models (LLMs) in external evidence, but standard retrieval primarily ranks passages by semantic or lexical similarity to the original query. This can miss intermediate evidence whose relevance becomes apparent only after earlier retrieval steps. We propose REGLAR (Recursive Label-Driven Retrieval), a retrieval framework that progressively expands the retrieval space using entities extracted from the query and previously retrieved documents. Given a query, REGLAR first extracts query-relevant entities and retrieves documents whose labels match these entities. It then re-extracts entities from the retrieved evidence and uses the expanded entity set to guide subsequent retrieval rounds. We evaluate fixed recursion depths and a convergent variant that continues until no new labels are identified, allowing us to study the effect of recursive expansion on multi-hop evidence discovery. Experiments on 2WikiMultiHopQA, HotpotQA, and MuSiQue using GPT-4.1-mini show that recursive label-driven retrieval improves answer quality over non-recursive label retrieval, with the largest gains occurring from the initial recursive expansion. The convergent variant reaches 72.60% EM and 78.50% F1 on 2WikiMultiHopQA, while deeper fixed-depth expansion produces smaller and non-monotonic changes. Additional evaluation with Qwen3-8B as the reader shows that the gain from recursive expansion is not limited to a single reader model. The code, prompts, and implementation details are publicly available at this https URL. 

---
# KokoroChat-M$^3$: A Multimodal, Multi-Session Japanese Role-Playing Counseling Dataset with Moment-Level Client Feedback 

**Authors**: Zhiyang Qi, Fujio Toriumi, Michimasa Inaba  

**Link**: [PDF](https://arxiv.org/pdf/2612.37320)  

**Abstract**: Psychological counseling is a complex, evolving interactive process: clients convey their states through words, facial expressions, voice, and pauses, and change emerges over multiple sessions. However, counseling datasets involving human participants remain scarce and predominantly text-only, and the few multimodal ones cover single sessions or cannot be redistributed due to privacy concerns. We present KokoroChat-M$^3$, a multimodal, multi-session Japanese counseling dataset with moment-level client feedback. To enable data sharing, recruited participants role-play clients following expert-revised scenarios, each holding three weekly sessions with the same professional counselor via online video calls. Since clients' moment-to-moment experiences are difficult to perceive from the outside, we obtain valuable first-person records of them, following Interpersonal Process Recall: after each session, clients review the recording and rate their state and reaction to the counselor's preceding utterance at 10 fixed and 10 self-selected time points. KokoroChat-M$^3$ comprises 135 sessions (106 hours) from 45 clients and 16 counselors, with 2,700 rated time points. Experiments on predicting these ratings show that the task is challenging even for state-of-the-art multimodal LLMs, and demonstrate the value of KokoroChat-M$^3$: both fine-tuning on it and drawing on the client's previous sessions improve the predictions. 

---
# Provenance-Verified Training Signals for Executable Table Reasoning 

**Authors**: Qi Hao, Mingyu Lu, Pengyang  

**Link**: [PDF](https://arxiv.org/pdf/2612.37298)  

**Abstract**: Executable program generation provides a verifiable approach to table reasoning, where models produce programs whose executions yield final answers. However, existing answer-only supervision verifies only execution outcomes and treats all answer-correct programs equally, even when they rely on different table evidence. We argue that execution correctness alone does not fully characterize a successfully verified program and introduce execution provenance as an additional source of supervision. Based on this idea, we propose \textbf{Provenance-Grounded Preference (PGP)}, a provenance-aware supervision framework that traces cell-level accesses during program execution and compares them with reference supporting evidence. PGP combines answer correctness with evidence coverage to distinguish programs that would otherwise receive identical training signals. The resulting signal can be directly incorporated into existing optimization paradigms without changing their underlying objectives. Extensive experiments on multiple executable table reasoning datasets demonstrate consistent improvements in answer accuracy and support the empirical value of execution provenance as supervision beyond answer correctness. 

---
# When Does Blocking a Copy Repair Code in Masked Diffusion Language Models? 

**Authors**: Chang Wu, Junfeng Wu, Hengrong Han, Rui Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.37294)  

**Abstract**: A masked diffusion model can confidently restore its own bug after remasking. When does blocking that copy repair code, and when do local edits repay a shorter retry? Choosing positions before penalizing copies gives an exact switch threshold at commitment and tight bounds of $k+1$ parallel or $2^k$ sequential trajectories for $k$ sites ($2T$ when penalty coupling shifts one target's priority over $T$ rounds). The parallel bound yields a tuning-free, one-pass two-site fallback evaluated through extraction, public (Base), and augmented (Strict) tests on MBPP and HumanEval across LLaDA, Dream, and Dream-Coder (seven to eight billion parameters). At known sites, 203 of 204 Strict gains come from Strict-passing patches (15 problems), and margins separate problems rather than masks within a problem. At original widths, our 32-call fallback beats full retries by +3.24 pp on instruction models and +4.87 pp on Dream-Coder, with no clear shift when doubling steps. Under compact retries, non-diagnostic gains span 4 problems with zero reranking headroom, and confidence remasking helps Dream-Coder mainly on empty edit lists. Auditing learned remasking (RemeDi) shows copy inertia persists after training (0.10%-0.14% flip rates), pointing DLM repair toward breaking copy lock-in and expanding candidate coverage. 

---
# Mi:dm K 3.0 Pro: From Intelligence to Action - Efficient AI for Korean Enterprises 

**Authors**: AX Future Technology Institute  

**Link**: [PDF](https://arxiv.org/pdf/2612.37199)  

**Abstract**: KT develops Mi:dm K 3.0 Pro as a foundation model for solving complex problems and carrying out practical tasks in Korean. Building on Mi:dm K 2.5 Pro, released in March 2026, we revise the model architecture, training data, training methods, and inference stack. We focus on domain-specific knowledge in Korean, reasoning on difficult problems, long-context understanding, and agentic capabilities. With a context window of up to 256K tokens and access to a range of tools, the model substantially improves on its predecessor in tasks such as document analysis, document generation, and software development. A hybrid mixture of experts (MoE) architecture, adjustable reasoning effort, and serving optimizations help control operating costs while maintaining high performance. We also emphasize safety and reliability for enterprise use. Our goal is to help customers complete tasks that extend beyond question answering, improve productivity, and create new business value. Mi:dm K 3.0 Pro is available via API through KT Token Factory (this https URL) and OpenRouter (this https URL). 

---
# More Than Meets the Label: An Outlet-Level Framework for Estimands, Inference and Evaluation in Source-Labeled News 

**Authors**: Ana-Maria Luisa Mocanu, Ciprian-Octavian Truica, Elena-Simona Apostol  

**Link**: [PDF](https://arxiv.org/pdf/2612.37174)  

**Abstract**: Misinformation research often compares groups of outlets defined by source labels by pooling their articles, often without stating whether it estimates a group's content or its typical outlet, and testing as if articles or outlets were exchangeable. We propose an outlet-level methodology: two explicit estimands and the condition under which they diverge, a model-based check of candidate tests under the observed design, and outlet-disjoint evaluation of classifiers. Across 144 simulated designs, a studentized permutation test of the typical-outlet difference holds its level unless one group is far more dispersed or a few of its outlets lie far from the rest, whereas pooled-difference tests reject a true null in up to 39% of samples. In 335 420 articles from 21 established Romanian newsrooms and 10 outlets from a 2017 list of disinformation sites, listed outlets differ clearly in topics and tone when counted by articles or mentions. As descriptions of these 31 outlets, with only their within-outlet error, up to 11 of 15 typical-outlet differences are significant; as statements about outlets of this kind, only one survives correction, and not robustly. A classifier trained on the label largely recognizes outlets (macro-F1 0.86 on random splits vs. 0.66 on unseen outlets). We recommend naming the estimand and the target of inference, checking tests under the observed design and evaluating classifiers on unseen outlets, and we release an open-source Python package for these checks. 

---
# MAG: Unifying Retrieval, Reranking, and Search Planning through Shared Parameters 

**Authors**: Dongxu Yang, Yuyu Luo, Youmin Chen, Ying Zhao, Xiaojian Liao  

**Link**: [PDF](https://arxiv.org/pdf/2612.37124)  

**Abstract**: Agentic retrieval-augmented generation (RAG) often assigns retrieval, reranking, and search planning to separate models. We ask how far these stages can specialize through their inputs and computational depth while sharing one set of weights. In multi-hop search, the agent's current query often names the entity that connects a passage to the original question. On identical candidate sets from later hops in MuSiQue, a 12-layer reranker given both the question and the query outperforms a 32-layer reranker given the question alone (54.0% vs. 50.0% recall@10 on previously uncited evidence). Masking that entity drops the 12-layer score to 43.5%. A shallow filter lets us rescore just 20 of 100 passages at full depth, cutting reranking time by 26% at similar final recall. We test parameter sharing in MAG, which uses the first four layers of one 4B model for retrieval, twelve for filtering, and all 32 for rescoring and planning. MAG achieves 94.85% final recall@10 on MuSiQue. Training separate task adapters improves test recall by 0.7 percentage points but raises peak GPU memory from 13.7 to 20.9 GB when the adapters are merged for inference. 

---
# When the Rule Is Clear but the Case Isn't: How User Claims Shape LLM Advice 

**Authors**: Jennifer Hsia, Zachary C. Lipton, Aarti Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.37107)  

**Abstract**: Giving advice based on a policy or regulation requires more than correctly interpreting the rule: the advice must also apply to the user's circumstances. Whether a rule applies to someone can depend on a single fact about them, and when a user leaves that fact out, language-model assistants usually say that the answer depends on it. We ask what happens when the user still leaves the fact out but claims that the rule applies to them, for example by saying that they are eligible. Using 63 scenarios built from UK government guidance, we compare requests that are identical except for this claim. With the claim, the five models we test often advise the user as though the rule applies to them. The share of responses that do so rises from 12% without the claim to 73% with it, although the fact is still missing. This is not simple agreement with the user. When the user does supply the fact and it contradicts the claim, the claim raises that share by only 3 points. Instructing models to check users' assumptions reduces the rise but does not remove it. Most responses that go along with the claim also do not tell the user that their advice depends on it. As a result, advice can read as confirmation of something the user had only claimed. 

---
# Weighing the scales: Language models as judges of regulatory impact assessments 

**Authors**: Maxwell Wegelin Sarmento de Carvalho, Flavio Saab, Luiz Felipe Monteiro Seixas, Henrique Cavalieri da Silva, Marne Santos de Melo  

**Link**: [PDF](https://arxiv.org/pdf/2612.37043)  

**Abstract**: Choosing a language model to evaluate regulatory impact assessments requires deciding which judgment it should reproduce. We compare five models with a human reference across 21 Brazilian reports and 50 criteria; three other judges scored seven of these reports. The models agree with one another more than with the reference. Where the reference gives zero, they give a positive score in about two-thirds of evaluations. The human judges also diverge: the model that agreed most with the reference was the one that agreed least with another judge. The results place the choice and disclosure of the human reference at the center of governing automated evaluation. It falls to the institution to define the interpretation of the criteria it intends to apply and to let it guide the selection, adjustment and monitoring of models. 

---
# Looping Can Improve LLM Self-Assessment 

**Authors**: Shiyu Ni, Minghao Tang, Sunhao Dai, Jiafeng Guo, Keping Bi  

**Link**: [PDF](https://arxiv.org/pdf/2612.36998)  

**Abstract**: Accurate self-assessment is essential for trustworthy large language models (LLMs), yet the models tend to be overconfident. While the extra computation involved in explicit reasoning can benefit self-assessment, the generated reasoning content may also interfere with it. Looped LLMs offer a way to increase reasoning computation without generating more intermediate tokens. However, how such computation affects self-assessment remains largely unexplored. We systematically investigate self-assessment in looped LLMs and compare the effects of increasing recurrent depth and explicit reasoning effort. Our experiments across six knowledge-intensive and reasoning-intensive benchmarks reveal four main findings. (1) The looped LLM still remains overconfident, typically more so after answering. (2) More recurrent computation improves accuracy and reduces confidence primarily in incorrect responses. This generally improves confidence calibration and discrimination. (3) In contrast, extending explicit reasoning can raise confidence in both correct and incorrect responses, limiting its benefits for self-assessment. (4) Allocating extra compute to recurrence is generally more cost-effective than extending explicit reasoning. 

---
# Mean, Attention, Classification Token, or Statistics? Comparing Acoustic Pooling for Automated Speaking Assessment 

**Authors**: Nhan Phan, Mikko Kurimo  

**Link**: [PDF](https://arxiv.org/pdf/2612.36931)  

**Abstract**: Automated speaking assessment (ASA) systems often pool acoustic sequences into compact summaries, but pooling methods have rarely been systematically compared. We compare five operators: mean pooling (M), mean and standard deviation pooling (M-SD), learned-query attention pooling, classification token pooling (CLS), and a hybrid combining CLS with M-SD (CLS-M-SD). We evaluate each over ten random seeds using a content-acoustic scorer (CASA) on English Speak & Improve (S&I) 2025 and acoustic-only scorers on English OpenEnded and the Finnish DigiTala corpus.
On S&I, CLS-M-SD achieves a mean test root mean squared error of 0.363 without handcrafted features, matching the original CASA with these features over the same ten seeds. On OpenEnded, it achieves the best mean fluency correlation while remaining competitive on accuracy and prosody; on Finnish, it remains among the strongest operators. These results support combining learned and statistical summaries as a robust choice for ASA. 

---
# WorkX: A Privacy-first and Cost-efficient AI Assistant 

**Authors**: DreamX Team, Yong Wang, Xiangxiang Chu, Ziyu Ma, Bin He, Xuecai Hu, Renda Li, Yiming Hu, Hailang Huang, Fei Wei, Guangchao Guo, Zhihao Chen, Yongjia Yu, Tongwen Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.36899)  

**Abstract**: As desktop agents become increasingly integrated into everyday workflows, their reliance on cloud inference raises concerns about data privacy and inference costs. Recent advances have enabled on-device models to handle a wide range of desktop tasks. However, complex, long-horizon tasks often require the complementary capabilities of local and cloud models. We present WorkX, a desktop agent that integrates on-device and cloud inference. At each turn, WorkX selects a model based on reasoning complexity and anticipated tool use. WorkX maintains model-specific working contexts over a shared execution history, enabling incremental context updates across model switches under different token budgets. Building on this shared history, the desktop client provides a unified view of tool calls and generated artifacts, allowing users to steer ongoing tasks in real time. To sustain efficient inference within the computational and thermal limits of consumer devices, WorkX combines mixed-precision quantization, speculative decoding, hierarchical state caching, and adaptive thermal control. We compare hybrid and cloud-only inference across nine simulated multi-turn conversations. Hybrid inference reduces cloud token consumption by 42.61% and estimated API charges by 38.05%, while the mean composite score decreases from 95.53 to 86.44. In separate on-device tests, our optimizations yield decoding speedups of 2.83x on LFM3-1.7B and 3.40x on MiniCPM-V-4.7-35B-A3B over their respective BF16 baselines. These results suggest that local-cloud collaboration can help desktop agents balance task performance and inference efficiency. 

---
# Not All Ambiguities Are Created Equal: Characterizing Latent Ambiguity Signals via Layerwise Probing 

**Authors**: Adil Bahaj, Mounir Ghogho  

**Link**: [PDF](https://arxiv.org/pdf/2612.36855)  

**Abstract**: Large Language Models (LLMs) typically return a single answer even for ambiguous prompts. We investigate whether information predictive of ambiguity is encoded in pre-answer hidden states by training lightweight probes across decoder layers of frozen Llama and Qwen models (0.8B--9B, base and instruction-tuned) using five benchmarks. Through exhaustive experiments, we demonstrate that: \textbf{(1) Depth:} Probe accuracy peaks in mid-to-late layers; \textbf{(2) Scale:} Performance gains are modest and largely, but not universally, monotonic across model sizes; \textbf{(3) Alignment:} Instruction-tuning yields inconsistent, dataset-dependent effects; and \textbf{(4) Data:} Ambiguity is hardest to detect when relying on external retrieval or multi-turn context. 

---
# CLARA: Clarification-Driven Measurement of Input Ambiguity in LLMs 

**Authors**: Félix Rosseeuw, Adil Bahaj, Mounir Ghogho  

**Link**: [PDF](https://arxiv.org/pdf/2612.36830)  

**Abstract**: Instead of relying on traditional answer variability across query reformulations, we evaluate natural language ambiguity in large language models directly through model-generated clarifications. We hypothesize that vague inputs induce greater uncertainty, manifesting as increased semantic diversity in the clarifying questions an LLM produces. By applying simple semantic similarity metrics to these clarifications without requiring downstream answers, we identified a consistent, model-dependent relationship between input ambiguity and clarification dispersion. Our findings demonstrate that the semantic spread of generated clarifications provides a lightweight, model-conditional signal of how LLMs externalize interpretive uncertainty, independent of task-specific answers or downstream performance. 

---
# Sphota-Kosh: Multilingual Byte-Level BPE for Smaller Language Models 

**Authors**: Parshva Runwal, Durga Sankari S., Lakshya Saini, Sandeep Singh, Siddharth Panwar  

**Link**: [PDF](https://arxiv.org/pdf/2612.36773)  

**Abstract**: Existing multilingual tokenizers often struggle to balance vocabulary size and tokenization efficiency across Indic languages, international text, and code. We introduce Sphota-Kosh, a multilingual byte-level byte-pair encoding (BPE) tokenizer designed for smaller language models. Starting from the Mistral-Nemo tokenizer, we prune its vocabulary and extend it with new merges learned from native-script Indic text, while preserving its original pre-tokenizer and decoder. With a vocabulary of 144,000 entries, Sphota-Kosh achieves a mean fertility of 2.208 tokens per whitespace-delimited word across 14 Indic languages on FLORES-200 devtest, approximately 1.5% above EKA-1 (2.175) with 43.75% fewer vocabulary entries. Across 10 international languages, its mean fertility of 7.326 remains close to Mistral-Nemo (7.304), and code tokenization is identical to the base tokenizer in the evaluated Stack Smol subset. Sphota-Kosh uses standard byte-level BPE without a separate text transformation and achieves exact round-trip reconstruction on every evaluated input. These results demonstrate a practical trade-off between multilingual fertility and vocabulary size. 

---
# Do LLMs Fail for the Same Reason? Diagnosing Reasoning Weaknesses Through Physics 

**Authors**: Leyi Tang, Peipei Yang, Peijie Wang, Yonghao Sheng, Ziqi Wang, Junge Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.36769)  

**Abstract**: When large language models (LLMs) fail on a problem, what does this tell us about their reasoning weaknesses? A model may fail initially but solve the same problem correctly in later attempts. It may also fail on a related problem for a different reason. Physics offers a natural setting for this investigation, combining diverse reasoning challenges with scientific constraints for validation. We introduce PACE (Probe-based Assessment and Characterization of Errors), which audits failures, constructs scientifically validated test problems (probes) targeting specific reasoning errors, and examines whether these errors recur across repeated evaluations. In our atomic-physics evaluation, when a model fails a probe at least once, the original error fully recurs in only 56.4% of cases. Even matching error categories do not guarantee full recurrence. Problems generated from GPT's failures are similarly challenging for GPT and Kimi, yet the original reasoning errors recur fully in 67.6% and 48.7% of their failed cases, respectively. Across models, most errors involve judging when formulas apply, interpreting physical concepts, or recognizing implicit assumptions rather than performing calculations, although their relative frequencies differ. Supported by expert assessments and robustness analyses, these findings help identify weaknesses to target in evaluation and training. 

---
# Prepare to Commit: Four-State On-Policy Self-Distillation for Proactive Video Response Timing 

**Authors**: Wenxuan Zhao, Xiaokun Feng, Rongkang Wang, Duyu Tang, Kaiqi Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.36752)  

**Abstract**: Proactive video assistants often decide at each step whether to respond or remain silent. If an event appears imminent but never occurs, an assistant can ignore the changing evidence and still predict every binary label correctly. We introduce Prepare to Commit (P2C), a four-state controller that can wait, prepare a response, cancel that preparation, or respond. Supervised fine-tuning (SFT) combines binary labels with reviewed four-state annotations. Since only pending preparations can be canceled, we recompute targets from reviewed evidence and the student's own action history. These targets guide sample selection and teacher feedback during on-policy self-distillation (OPSD). P2C-OPSD outperforms continued SFT on all eight timing metrics, gaining 2.92 points on LiveProBench Event Sensitivity, 8.00 points on Omni-MMI Proactive Alerting, and 0.82 points on IPI Bench Proactive Timing under continuous evaluation. Compared with full-window inference, state-guided compression and direct action decoding reduce median controller latency by 31.7%. 

---
# BASH@GermEval Shared Task 2026: Transformer Ensembles for German Harmful Content Detection in Social Media 

**Authors**: Max Krüger, Patrick Gustav Blaneck, Christian Rene Thelen, Niklas Grieger, Stephan Bialonski  

**Link**: [PDF](https://arxiv.org/pdf/2612.36733)  

**Abstract**: Harmful content detection in social media is important for supporting moderation and the empirical analysis of online political communication. In German social media, such detection remains challenging because calls to action (C2A), attacks on the liberal democratic basic order (DBO), violence-related content (VIO), and defamatory offenses (DEF) can be expressed indirectly and can be ambiguous. We present team BASH's approaches to the GermEval 2026 Shared Task on Harmful Content Detection in Social Media, using fine-tuned ModernGBERT, Qwen2.5-7B, GBERT-Large, and LLäMmlein-1B models combined with ensembling methods and task-specific lexical features. Across our submissions, our best macro-F1 scores were 0.88 (C2A), 0.65 (DBO), 0.45 (VIO), and 0.79 (DEF). These results suggest that fine-tuned ensembles of German-capable transformer models provide a practical strategy for harmful content detection in German social media. 

---
# How Quiet is an Ant Pissing on Cotton? Metaphor, Creativity and Semantic Emergence in J-Space 

**Authors**: Yair Neuman  

**Link**: [PDF](https://arxiv.org/pdf/2612.36712)  

**Abstract**: The idea of metaphor as mapping has been challenged by emergentist theories, proposing that metaphors creatively generate meaning rather than map pre-established attributes from a source domain. This paper introduces J-space, a recently identified latent workspace in large language models, as a novel platform for studying this emergence. Limited to an in-depth analysis of a few literary metaphors, I analyze the concepts activated by a metaphor's source and target domains, alone and in combination, against those activated by the complete metaphor. The analysis provides an illustrative proof of concept for the benefits of using J-space for studying emergent properties of literary metaphors. The paper's contributions are in suggesting that interpretability tools developed to understand large language models' internal computation can be used for metaphor analysis, in illustrating the use of such a tool, and in proposing a new measure, metaphorical residue, to quantify the degree of metaphorical semantic emergence. The paper is explicit about its exploratory status and limited scope. 

---
# Title Anchors Help, Tested Co-occurrence Edges Do Not: A Component Analysis of LLM-Free Entity Graphs on Wikipedia Multi-Hop Benchmarks 

**Authors**: Yawar Azad  

**Link**: [PDF](https://arxiv.org/pdf/2612.36692)  

**Abstract**: Graph-based retrieval for multi-hop question answering often builds entity graphs with large language models (LLMs). We ask which components of an LLM-free passage-entity graph, built from named-entity mentions and walked with personalized PageRank from dense seeds, improve retrieval. We tested topic-conditioned co-occurrence nulls for edge selection in simplified all-null synthetic corpora at a nominal false-discovery rate (FDR) of 0.10. After tuning on 3,000 previously evaluated questions, we fixed the configuration, recorded its cryptographic hash and ran it once on 3,000 new questions from the 2WikiMultiHopQA, HotpotQA and MuSiQue development splits. A transfer test used MultiHop-RAG news, whose passages are not titled by entities. The nulls failed to control the FDR when plugged in (0.33), when the number of topics was misspecified (0.18-0.22) and when documents were duplicated (0.95). The walk raised macro Recall@5 from 70.3 to 80.4 (+10.08 points, 95% CI [9.23, 10.92]), with gains on every dataset; a dense-BM25 hybrid and LinearRAG, run afterwards, both trailed it. Title anchoring, which links an entity mention to the passage titled by that entity, added 4.27 points, whereas entity-entity edges changed Recall@5 by a negligible -0.16 points. With a 7B open reader, exact match rose from 34.2 to 40.6. On news, the walk changed Recall@5 by -3.32 points and BM25 was strongest. LLM-free entity walks help on entity-titled corpora, through both the walk and title anchors, but are not a general addition to dense retrieval. 

---
# Flattened or Caricatured? Grounding LLM Social Simulators in Cross-Event Behavioral Habitus 

**Authors**: Zou Li, Jinzhi Liao, Hao Guo, Chengye Wang, Xiang Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.36631)  

**Abstract**: LLM social simulators are used to anticipate how an online crowd reacts to a rumour. In real rumour events, the share of doubting comments can snowball from low to high, a rise often started by habitual skeptics (users who doubted in earlier events). Compared with the same real users, LLMs given a profile flatten the doubt gap between habitual skeptics and others, while those reading past comments caricature it. Simulated crowds doubt too early, damping the snowball or overshooting it once official posts enter the stream. HabitusSim learns each user's habitus (a durable tendency to act) from past events, feeds it to an LLM agent as soft tokens and calibrates the agent to observed group doubt rates. On held-out events it beats LLM-agent and frontier simulators on all seven crowd metrics (trajectory error 0.165 against 0.276) and puts the doubt in the right agents. Replacing the 5% most skeptical agents lowers crowd doubt, unlike a random 5%, and at 10% the untouched agents doubt 6.7% less. 

---
# What Do Named Embedding Scores Measure? A Framework for Validating Their Interpretation in Psychological Measurement 

**Authors**: Jinsong Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.36608)  

**Abstract**: Psychometrics measures people from their responses but usually describes the materials they respond to by experts' codes or word counts. Named scores derived from text embeddings describe each text on many named coordinates, yet the usual evidence, accurate prediction of item difficulty, reproducibility and correspondence with learners' responses, would remain unchanged if the names were reassigned. This study proposes a framework of three perspectives, Foundation, Interpretation and Application, linked by one principle: evidence unchanged when two interpretations are exchanged cannot distinguish them. It was applied to contextual scores, which score an item's embedding on 3,253 keywords estimated from external texts, for 337 calibrated mathematics items answered by 6,148 students. The scores kept most of the embedding's prediction of difficulty (*R*^2^ = .550 against .584), as did the keyword bank turned at random (.554). The 42 scores named by the platform's subjects distinguished their items (area under the curve = .800, against .553 for reassigned names) and tracked residual response associations more strongly than 99 matched keyword sets, whereas their prediction of difficulty was ordinary among those sets. Searching the bank by name placed 5.02 target items among the first ten, against 1.31 for reassigned names and 3.29 for word counts, and at least one of an item's three highest of 42 declared names matched its recorded subjects for .816 of items, against .568 for word counts, whereas a raw embedding classified items by content better. The item bank informed model choices, and performance on another bank remains untested. 

---
# One Model, Two Roles: Integrating Input Moderation into Conversational Language Models 

**Authors**: Çağrı Yeşil  

**Link**: [PDF](https://arxiv.org/pdf/2612.36593)  

**Abstract**: Deployed large language models (LLMs) are usually protected by a separate guard model that classifies each request before the assistant answers. This dual-model design introduces additional memory requirements, inference computation, and operational complexity, as both networks must be deployed and maintained. We ask whether one model can do both jobs. We fine-tune Qwen3-1.7B to begin every response with a short safety tag, <safety>safe|unsafe</safety>, that classifies the user's request, followed by its normal answer. To preserve the assistant's original response behavior, we employ self-distillation by using responses generated by the base model as training targets. This encourages the fine-tuned model to retain the original model's response patterns while learning the additional safety-classification task.
We compare the tagged model with a classification head, tag-only fine-tuning, a prompted zero-shot classifier, and refusal-based detection, all based on the same Qwen3-1.7B model. The trained systems use the same Aegis 2.0 training examples. We use a non-inferiority test on F1 with paired bootstrap intervals over three seeds. On the Aegis 2.0 test set, the tagged model reaches an F1 of 0.853 and an AUROC of 0.920, against 0.865-0.871 and 0.932-0.938 for the dedicated classifiers, and its F1 is non-inferior to both at a three-point margin. Most of the remaining difference is in recall (1.7-2.7 points lower), while precision is nearly unchanged. On XSTest it flags 29% of safe but sensitive-sounding prompts, compared with 42-44% for the dedicated classifiers. General capability is largely preserved: IFEval is unchanged (0.665 against 0.664) and GSM8K drops by 1.3 points. These results suggest that a unified assistant-and-guard architecture can reduce the model-serving footprint while maintaining competitive safety detection performance, although a modest recall gap remains. 

---
# Why Can More Uncertain Language Models Generate Less Diverse Outputs? 

**Authors**: Hangyu Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.36575)  

**Abstract**: Increasing token entropy is a common way to encourage exploration in on-policy RL, yet it does not guarantee more diverse rollouts. The reason is that local randomness is not global diversity: when effective memory is limited, next-token prediction becomes more uncertain (higher token entropy), but long-range correlations weaken. Without cross-token consistency, local lexical fluctuations average out over a sequence, making word frequencies more similar across responses. In a two-source Bernoulli mixture, we prove that response-level word-frequency variance can vanish even as excess cross-entropy per token approaches zero. Experiments on Pythia-160M and Pythia-410M confirm this effect: limiting context to 16 tokens raises mean next-token entropy on shared prefixes, yet reduces function-word frequency variance across free-generated rollouts -- with weaker cross-segment covariance accounting for 76% and 70% of the respective declines. 

---
# Who Modulates Verbatim Memorization? Identifying One Single Neuron to Reduce It yet Preserve LLM Capability 

**Authors**: Zeyu Zhang, Yutong Ke, Yansu Wang, Weiwei Liu, Kaizhu Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.36559)  

**Abstract**: Large language models (LLMs) have demonstrated remarkable progress in various domains, but their increasing capabilities have also introduced various safety concerns. One such concern is verbatim memorization, which can lead to serious risks of privacy and copyright problems. Although previous studies have investigated the mechanisms underlying verbatim memorization and proposed corresponding mitigation strategies, methodological limitations have led prior studies to focus primarily on attention-related components, which in turn has motivated mitigation strategies that can induce excessive repetitive text generation. In this work, we revisit verbatim memorization from the perspective of FFN neurons using a mechanistic interpretability approach. We propose "V-NERVE", a novel framework that systematically identifies a single neuron called V-Neuron. Intervening on this single neuron is sufficient to substantially reduce the degree of verbatim memorization in model outputs across semantically distinct datasets, while also controlling repetitive text generation and preserving LLM capability. While reducing verbatim memorization by over 70% across five models, our method increases LAMBADA perplexity by only 9.6% on average, 4 times lower than 37.9% given by existing SOTA attention-based intervention, and generates 2-5 times fewer repetitive tokens across datasets. 

---
# Knowing How to Profile: Difficulty-Adaptive Inference for Reliable User Profiling 

**Authors**: Xinchi Wei, Yinghan Shen, Huawei Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.36552)  

**Abstract**: User-profile inference derives multiple user attributes from historical interactions for personalized applications. These interactions provide evidence for inference that can be explicit, distributed across messages, internally conflicting, or insufficient, making inference difficulty user and attribute specific. Although large language models improve profile inference, they can still produce plausible but unsupported conclusions when evidence is weak. Confidence calibration and rejection of low-confidence predictions mitigate this risk, but post-hoc thresholding only filters existing candidates. In our reproduction, stricter thresholds sharply reduce coverage while looser thresholds leave selective risk high. We propose Difficulty-Adaptive User Profile Inference (DAUPI), which diagnoses evidence states and routes each attribute to direct extraction, evidence aggregation, or conflict verification. Final acceptance requires both traceable evidence support and calibrated confidence, while unresolved attributes remain Unknown. Our experiments show that DAUPI achieves the highest harmonic mean of selective accuracy and coverage among the evaluated systems, reaching 78.75%, and also the highest effective correct rate. 

---
# CIPS: Correct-Incorrect Prefix Score as a Baseline for RL with Verifiable Rewards 

**Authors**: Alexander Weers, Daniel Rueckert, Martin J. Menten  

**Link**: [PDF](https://arxiv.org/pdf/2612.36549)  

**Abstract**: Reinforcement learning with verifiable rewards (RLVR) is a simple and effective recipe for improving the reasoning capabilities of large language models, but its sequence-level rewards provide only a coarse signal for credit assignment. Cheaper alternatives to process reward models and Monte Carlo sampling use the likelihood of the correct answer as a prefix-level signal, but this likelihood also reflects spurious context and answer syntax rather than reasoning progress alone. We introduce the correct-incorrect prefix score (CIPS), which uses the likelihood of plausible incorrect answers from the same rollout group as a control for these effects. A prefix counts as progress only if it raises the likelihood of correct answers relative to incorrect ones. We show that CIPS is robust to spurious prefix content, retains the prompt-difficulty information of the group-mean baseline, and additionally distinguishes rollouts within a group and along the reasoning trace. Used as a prefix-dependent baseline in place of the group mean, CIPS requires neither a learned reward model nor additional rollouts. For many model scales, two model families, and multiple reasoning tasks, CIPS consistently outperforms outcome-only training and prior dense-credit methods. Additionally, with essentially unchanged step time, it reaches the final performance of Dr. GRPO with about 25% shorter training time. The code is available at this https URL. 

---
# Overview of the FinReason Cup 2026 Task 1: Verifiable Financial Chain Reasoning 

**Authors**: Zhuohan Xie, Yan Wang, Yuechen Jiang, Xueqing Peng, Lingfei Qian, Yupeng Cao, Yankai Chen, Preslav Nakov  

**Link**: [PDF](https://arxiv.org/pdf/2612.36543)  

**Abstract**: FinReason Cup 2026 Task 1 evaluates whether systems can answer financial questions and compute the intermediate quantities needed for their answers. Each question supplies the financial facts and specifies the results to submit. We use FinChain problems covering 58 topics in 12 domains and compute the expected results with their template programs. We release 2,900 training questions and 290 development questions with answers and use another 580 for the development leaderboard. Of the 928 test questions, the public group contains 580 with new inputs for templates covered in public labeled training. The hidden group contains 348 from template families absent from that training. Across 27 participant entries, the median combined scores are 99.23% for final answers and 98.87% for reasoning steps, with 24 entries scoring at least 95% on both. Scoring each step separately reveals errors even when the final answer is correct. The Standard baseline, for example, answers 347 of the 348 hidden questions correctly and misses at least one intermediate result on 12 of those questions. For the hidden group, 15 entries score lower on final answers and 12 score higher than they do for the public group. In 22 working notes, the participating teams describe testing formulas against financial rules, comparing independent implementations, and varying inputs to see where formulas that agree on labeled examples give different results. 

---
# Ambiguity Is Not Difficulty: Benchmarking Ambiguous Natural-Language-to-LTL Translation 

**Authors**: Lawrence Liu, Zhiyu Ni  

**Link**: [PDF](https://arxiv.org/pdf/2612.36541)  

**Abstract**: A verifier can check a system against a formal specification, but it cannot check that the specification says what its author meant. We study this gap in natural-language-to-LTL translation, where one English requirement often admits several valid formulas and a model silently picks one. The usual remedy, sampling several translations and flagging disagreement, does not work, because outputs also disagree when a requirement is clear but hard to translate. In 9,150 sampled translations from five models, self-consistency flags 42.9% of difficult clear requirements, nearly as many as difficult ambiguous ones (48.1%), and misses 74.7% of easy ambiguous ones. We introduce a benchmark of 97 ambiguous requirements with 294 judge-voted readings, each paired with a Spot-verified unambiguous rewrite, so that recognizing ambiguity is scored separately from translating. Six models translate the clear rewrites well (85.8%-98.6%), yet none lists every reading of an ambiguous requirement more than 30.3% of the time, and four of them recognize a run on which the readings disagree less than 35% of the time. Fine-tuning three open model families on domain-disjoint data raises this recognition rate from under 3% to 88.3%-89.3%. We also describe a clarification loop that settles the intended reading by asking the user about concrete runs instead of formulas. The dataset is available at this https URL and the code at this https URL 

---
# CueDuet: Distilling What to Say and How to Speak for Paralinguistic-Aware Spoken Dialogue 

**Authors**: Yun Hong, Yan Zhou, Yang Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.36528)  

**Abstract**: Speech language models have made substantial progress in spoken interaction, yet adapting response content and vocal delivery to paralinguistic cues remains challenging. Teacher-guided adaptation can transfer cue-informed dialogue behavior, but its supervision mixes general response capabilities with the local adjustments needed for paralinguistic cues. Moreover, appropriate wording alone does not ensure that the generated speech conveys a suitable vocal style. We propose CueDuet, a dual-stream on-policy distillation framework that addresses these complementary needs through teacher supervision on student-generated responses. For the text stream, a single teacher evaluates the same response prefix from cue-aware and cue-agnostic perspectives; divergence between its predictions determines where to emphasize supervision for paralinguistic adaptation. For the speech stream, a speech teacher adapted on expressive text--speech pairs conditions on the student's reply, guiding speech generation toward faithful content and an appropriate style. The evaluation covers emotion- and age-sensitive dialogue across three benchmarks and two architecturally distinct speech language models, comparing offline distillation and standard on-policy distillation baselines. Across both backbones, CueDuet improves cue-responsive content and vocal delivery over offline and standard on-policy distillation, with particularly strong gains in cue-grounded safety. Text-loss analyses show that CueDuet consistently concentrates supervision on cue-responsive positions throughout training. 

---
# BridgeSQL: Bridging the Synthesis-Execution Gap in Text-to-SQL with Execution-Grounded Data Curation 

**Authors**: Yin Zhu, Yifu Liu, Teng Cao, Bin Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.36467)  

**Abstract**: From-scratch data synthesis has emerged as a promising approach for training Text-to-SQL models, yet a critical Synthesis-Execution Gap persists: existing pipelines produce structurally rich schemas and candidate queries but often lack sufficiently informative populated databases, limiting execution-grounded data curation and training. We propose BridgeSQL, a pipeline-agnostic, execution-grounded framework for data curation designed as a downstream stage of from-scratch synthesis pipelines. BridgeSQL introduces two core mechanisms: (1) Code-Driven Database Population, which transforms empty schemas into realistic, large-scale databases via LLM-generated code, and (2) Execution-Grounded Peer Review, which uses multi-model agreement over execution results to screen candidates and construct training targets. The resulting curated datasets naturally support both Supervised Fine-Tuning and Reinforcement Learning from Verifiable Rewards. Using the same SFT recipe on a 7B model, BridgeSQL-48k achieves 60.1% average execution accuracy across seven cross-domain benchmarks, surpassing the 58.2% achieved by SynSQL-2.5M; GRPO-based RLVR further raises its performance to 61.7%. 

---
# Community-Grounded Memory: Cold-Start Personalization for LLM Assistants from User Attributes 

**Authors**: Miri Liu, Aditya Agrawal, Aman Singh Thakur, Alwarappan Nakkiran, Huilin Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.36431)  

**Abstract**: Conversational assistants give better responses when those responses are personalized, yet most users are cold-start, with no interaction history to condition on. This is a long-standing open problem in recommendation and personalization. We introduce Community-Grounded Memory (CGM), which personalizes for these users from a community-grounded prior: it predicts a new user's opinions from attributes observable even at first contact, learned from a separate community that already expresses those opinions, and injects the prediction as a short natural-language memory so the assistant tailors its reply from the very first interaction. Because the opinion source is decoupled from the assistant, the recipe ports across assistants and corpora, and a label-free heuristic flags in advance where the prior helps. Offline, on real first-turn questions from a production e-commerce assistant, a blinded LLM-judge panel prefers CGM's cold-start responses over a no-memory baseline 93% of the time and over a strong attribute-only baseline by a significant margin, at a few hundred tokens of added context behind a group-privacy floor. 

---
# SortinoStreet: Evaluating Persistent LLM Traders Against the Tape 

**Authors**: Quanfeng Lu, Yike Wang, Shuai Zhong, Jiayan Guo, Sijun He, Ye Luo, Ping Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.36412)  

**Abstract**: LLM agents increasingly act across multiple days, and financial trading makes this temporal dependence concrete: market research becomes executable orders whose consequences persist in account positions and memory. However, existing benchmarks rely on simplified market assumptions, and potential prior knowledge of market outcomes limits what their results reveal, leaving open whether agents can sustain trading under realistic constraints. To address this gap, we introduce SortinoStreet, a unified environment for stock, ETF, and option trading in broker-connected paper-trading and local backtest modes, alongside DayWeave, a reference harness that organizes daily trading routines through agent-maintained memory and skills while preserving model autonomy over research, memory, and execution. To rule out potential prior knowledge of market outcomes, we evaluate leading proprietary and open-weight models strictly on post-release market periods. Across paper-trading and backtest modes, our comprehensive evaluations show that some LLM agents can trade profitably, yet achieving sustained profitability remains challenging. Behavioral analysis across exposure, run-to-run consistency, and decision intervals offers insights into designing autonomous trading agents. 

---
# The Multilingual Alignment Paradox: Preference Conflict Hurts Alignment but Prevents Language Collapse 

**Authors**: Binwei Yao, Zhengguang Zhou, Rheeya Uppaal, Junjie Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.36379)  

**Abstract**: Preserving language-specific preferences is challenging under language-imbalanced training, especially when preferences conflict across languages. We study this interaction using a controlled preference dataset derived from global opinion data, varying language imbalance and cross-language preference conflict. Across four multilingual LLMs, we compare supervised fine-tuning (SFT) and direct preference optimization (DPO). As imbalance increases, SFT largely preserves the input language but loses preference accuracy, whereas DPO increasingly produces English responses to minority-language inputs, especially under shared preferences. This reveals a multilingual alignment paradox: preference conflict reduces preference accuracy but can protect language fidelity. At an English-to-each-minority ratio of 100:1, conflict reduces English fallback across all four models and raises mean joint language-and-preference accuracy after DPO from 43.2\% to 62.1\%. Objective analysis shows that, unlike SFT, within-language DPO comparisons leave output-language probabilities unconstrained, allowing implicit rewards to shift toward English under shared preferences. Under conflict, opposing minority updates sustain stronger residual preference signals that weaken the English preference margin and strengthen the target-language reward advantage for the locally preferred answer. Sparse autoencoder analysis further identifies stronger target-language and weaker English-associated activity under conflict. Intervening on these features reduces English fallback with limited impact on preference accuracy. Our findings suggest that language-selection features are retained with language-specific preferences even under severe imbalance in the alignment process. 

---
# Agreement Is Not Alignment: Measuring Shared Divergence in LLM Judge Panels 

**Authors**: Aman Singh Thakur, Rishi Vedula  

**Link**: [PDF](https://arxiv.org/pdf/2612.36354)  

**Abstract**: Panels of LLM judges increasingly evaluate model outputs, and agreement among the judges is often read as evidence that they track human judgment. Across seven benchmarks spanning chatbot preferences, summarization and machine translation, we find that six judges agree more with one another than with humans. However, this gap cannot distinguish noisy human ratings from shared judge bias. We adapt Spearman's correction for attenuation, used before to compare two groups of human raters, into the Shared Judge Divergence Percentage (SDP), which estimates how much of the variation shared by judges is unexplained by human preference once independent noise among human raters is removed. On five of the seven benchmarks, SDP finds that 19-48% of the variation the judges share is not explained by human preference, assuming human raters share no systematic bias. We test five common mitigation strategies intended to improve alignment with humans and find that none consistently reduces shared judge divergence across the tasks we test. Some increase it, while others improve agreement with humans without materially reducing it. Our findings motivate measuring both human agreement and shared judge divergence: better agreement with humans does not necessarily mean less shared judge divergence. 

---
# SPARK: From foundation-model representations to controllable feedback for creative ideation 

**Authors**: Jung Han Shin, Sang Ah Lee, Soyeon Jun  

**Link**: [PDF](https://arxiv.org/pdf/2612.36348)  

**Abstract**: Language models can evaluate open-ended human ideas, but interpreting the internal features behind those evaluations and turning them into controllable feedback remains an open challenge. We introduce SPARK (Sparse-autoencoder Probing for Actionable Representation Keys), a framework that converts a frozen foundation-model readout into a cue selector adapted to a user's prior ideas without fine-tuning. SPARK scores ongoing ideas from dense representations and projects readout weights onto frozen sparse autoencoder (SAE) features. A reference coactivation graph then links active history features to inactive targets to retrieve concrete example cues. In the Alternative Uses Task (AUT), SPARK predicts human originality, separates cues targeting higher versus lower originality (positive versus negative cues), and delivers requested target features. These effects replicate across two model families and extend to word association tasks and short-story writing. Across three human experiments, real-time scoring raised originality, and directional SPARK cues improved the experience of exploration. Varying connection strength to prior ideas controlled which features appeared in cues, and participants immediately shifted their next ideas toward the shown cues. Together, these findings show how a frozen foundation-model evaluator can serve as a controllable feedback selector across evaluative criteria and open-ended tasks. 

---
# ThinkVoice-Santral: A Turkish Call Center ASR Evaluation Set 

**Authors**: Bilal Emir Uçar, Mert Sefa Yavuz, Nur Hazal Çufalcı, Büşra Hadimlioğlu, Yavuz Kömeçoğlu  

**Link**: [PDF](https://arxiv.org/pdf/2612.36347)  

**Abstract**: As voice agents and call center analytics become widespread, it is increasingly important to assess how automatic speech recognition (ASR) systems perform on customer calls. Widely used benchmarks are of limited value for this purpose: a system that achieves a low error rate on clean recordings may perform considerably worse on telephone calls, which are noisy and spontaneous. For Turkish, this gap is difficult to measure, as open conversational telephone data is scarce. We introduce \textbf{ThinkVoice-Santral}, an evaluation set for Turkish call center speech recognition. It comprises 2.45 hours of manually verified customer speech in 1,759 segments from 104 role-played calls to voice agents over a telephone line, made by 10 speakers and covering eight customer service scenarios in four domains. The calls were recorded under a standard and a challenging condition, the latter including colloquial speech, background noise, spelling and e-mail dictation, and each segment is tagged according to whether it contains a number, a spelled word or an e-mail address. An evaluation of seven commercial ASR systems and Whisper large-v3 shows that error rates are 2.7 to 4.6 times higher in the challenging condition and that the most accurate system differs between the two conditions. The dataset and the evaluation code are publicly available at this https URL. 

---
# Three Domains, One Direction: Reasoning-Calibration Steering Transfers Across Domains 

**Authors**: Yung-Hsuan Yang, Wenyu Wang, Justin Tandon, Akhilesh Bitla, Kevin Zhu, Madhur Panwar, Anusha Mujumdar  

**Link**: [PDF](https://arxiv.org/pdf/2612.36266)  

**Abstract**: Activation steering modifies model behavior at inference time using directions extracted from internal representations. For reasoning calibration, vectors extracted from one domain can transfer to others, but the geometric basis of this transfer, its dependence on the model, and the benefits of pooling extraction data across domains remain insufficiently characterized. We study these questions using Steerable Reasoning Calibration (SEAL). We compare vectors extracted independently from mathematics, code, and logic with a vector extracted from pooled activations and a combined vector formed by averaging normalized domain directions. We evaluate all five vectors on MATH-500, APPS, and LogiQA2 using DeepSeek-R1-Distill-Qwen-1.5B and 7B. A single pooled vector supports calibration across all three domains. Relative to the unsteered baseline, pooled steering improves MATH-500 accuracy by 14.2 and 4.8 percentage points while reducing mean generated tokens by 34.2% and 20.0% on the two models, respectively. On the 1.5B model, we detect no accuracy difference between the pooled vector and the domain-specific vectors on any benchmark. Geometric analysis supports a shared component across domains: on the 1.5B model, the leading singular component accounts for 87.0% of the domain vectors' squared singular-value mass, and the pooled and combined vectors have a cosine similarity of 0.981. Similar alignment recurs at 7B. We treat the vectors as data, and the geometry of the set is consistent with how the vectors behave. A norm-matched random direction does not reproduce the effect. These findings support pooled extraction as an effective alternative to separate domain-specific calibration vectors across the evaluated reasoning domains in the two Qwen distillations. Code, vectors, and per-problem outcomes are available at this https URL. 

---
# RLPgR: Reinforcement Learning from Dependency-Aware Progress Rewards 

**Authors**: Shaofan Liu, Tingyi Yang, Shihan Dou, Zhiheng Xi, Junlin Shang, Yuming Yang, Shaowen Wang, Jiayi Chen, Jiazheng Zhang, Guoqiang Zhang, Huaibing Xie, Pluto Zhou, Tao Gui, Qi Zhang, Xuanjing Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.36261)  

**Abstract**: Group-relative policy optimization (GRPO) provides a stable recipe for outcome-based RL on language model reasoning, but its credit assignment is coarse: it broadcasts a single trajectory advantage to every token, regardless of how individual steps contribute to the outcome. We call this the uniform-broadcast failure mode and address it with RLPgR, a dependency-aware rescaling of the existing GRPO advantage. RLPgR parses each rollout into a Progress Dependency Graph (PDG), where each node groups a contiguous span of steps into a milestone-level unit with a locally validatable artifact, and directed edges connect a node to the artifacts it depends on. Using the PDG, RLPgR rescales the group-relative advantage by a small, bounded, sign-preserving factor at the node level. This preserves the outcome-governed rollout direction while each step's update better reflects its dependency role, avoiding the reward-hacking drift of densely shaped process rewards. To reduce PDG construction cost, we train an open Qwen3-8B progress annotator amortizing a one-time proprietary bootstrap. Across model families and sizes on five math reasoning benchmarks, RLPgR is competitive with strong outcome-RL and process-RL baselines. Three controlled studies (scaling-strength sensitivity, segment-level baselines, and PDG label perturbation) support the view that the gain comes from structured credit assignment rather than incidental tuning. 

---
# Post-Training Loops Do Work in Hybrid LLMs 

**Authors**: Binghui Xie, Yangkai Wei, Peiran Dong, Tianyi Zhang, Haoxiang Yang, Qixiong Jiang, Yifan Chang, Zexi Li, Kaiwen Zhou, Yinchuan Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.36244)  

**Abstract**: Looped Transformers spend more compute per token by reusing layers. Can a pretrained model learn to reason better by running its middle layers twice? We show that post- training alone is enough on 9B and 27B hybrid models. We train the shared middle layers, freeze the surrounding layers, and use a small gate to control what the first pass sends to the second. On math and science problems where both runs use exactly 1,024 thinking tokens, looping beats matched single-pass models by 4.8 percentage points on 9B and 4.7 on 27B. With a 65K generation budget, our 27B model scores 88.3% across math, science, and code, up from 86.0% for the pretrained model, with 50% fewer thinking tokens on average. On 9B, keeping separate recurrent states but sharing one attention cache preserves 91% of the second-pass gain at equal thinking length, with no retraining and no extra attention KV memory per token. 

---
# Confucius4-T3PO: simulTaneous Translation via pareTo Policy Optimization 

**Authors**: Lixin Wu, Yunfei Liu, Qiao Cheng, Yitao Duan  

**Link**: [PDF](https://arxiv.org/pdf/2612.36232)  

**Abstract**: Simultaneous machine translation (SiMT) must balance translation quality against latency through irrevocable READ/WRITE decisions at every step. Adapting a large language model to this setting requires both suitable streaming supervision and effective optimization of conflicting objectives. We present Confucius4-T3PO, a text-to-text SiMT model trained through a two-stage pipeline. First, Sentence-wise Iterative Beam Search Segmentation (SIBS) constructs segment-aligned data using the target model itself as the translator. It combines latency-guided segmentation sampling with soft linguistic weights and iterative beam search scored by full-text translation quality, providing model-aligned supervision for streaming cold-start. Second, Frontier-Aware Trajectory-GRPO (FAT-GRPO) augments sampled rollouts with shared-prefix alternatives that explore earlier or later commitment. Its Satisficing Pareto Advantage (SPA) prioritizes quality-aware Pareto ranks and regulates within-rank latency preferences, rather than ordering all trajectories by a fixed-weight scalar reward. This encourages exploration of quality--latency trade-offs while discouraging low-quality, low-latency shortcuts. Built on Qwen2.5-14B-Instruct, our model achieves 86.95 COMET with a mean source-segment length of 4.50 words on ACL 60/60 English--Chinese; its low-latency setting achieves 85.65 COMET at 2.82 words. Evaluations on RealSI, newstest2021, and CoVoST 2 further characterize its quality--latency trade-offs, and training comparisons show greater frontier advancement than a scalar-reward GRPO baseline. We release the model at this https URL. 

---
# BeliefGraph: Query-Independent Conflict Detection and Resolution for Long-Term Agent Memory 

**Authors**: Jianhong Xin, Jake Schulte, Vinod Durairaj, Gary Chen, Rajeev Ranjan, Terry Ding, Juan Pablo De la Cruz Weinstein  

**Link**: [PDF](https://arxiv.org/pdf/2612.36217)  

**Abstract**: AI coworkers in a team's chat channels need one shared memory for many people over many months. The hard problem for that memory is conflict, not recall. A new fact on one topic can silently invalidate an older judgment on another, and two people can disagree. We present BeliefGraph, a memory layer that detects such cross-topic conflicts when a fact is written, independent of any query, and settles them under a contract, a rule file that each team writes. For one person the newest statement wins. Across people, both statements stay until a person decides, or a named owner of the topic wins. A language-model agent compares each new fact with facts on linked wiki pages, and deterministic code retires the losing fact and records the decision. On a corporate-finance benchmark with planted cross-topic conflicts, we score detection, resolution, serving, and answering separately, so a correct answer cannot hide an unrepaired memory. In the single-person setting, BeliefGraph detects 30 of 30 planted conflicts on the development set, durably repairs 27 of 30, and serves the corrected value without the outdated one in 26 of 30. On the comparison set it answers 28 of 30 contested questions correctly (93.3%) and recalls 89 of 90 ordinary facts (98.9%). The four compared memory systems either leave both values active or lose ordinary recall. BeliefGraph scores 164 of 199 (82%) on a public long-conversation benchmark. On a second benchmark of 20 two-person conflicts, it answers 20 of 20 questions correctly when a person decides and 19 of 20 when the topic owner decides, and it retires no fact without a recorded decision. 

---
# Weight-Space Programming as Knowledge Editing: An Exploratory Study of Agent Strategies 

**Authors**: Nikolai Bolik, Artur Andrzejak  

**Link**: [PDF](https://arxiv.org/pdf/2612.36214)  

**Abstract**: Takehi et al. (2026) have shown that frontier language models can read and edit the weights of small networks without gradient-based training. We ask which strategies agents use when they apply this ability to knowledge editing, a task with well established evaluation and established methods. We first examine whether general weight reading abilities only emerge with newer models. We then let agents edit in a gradient-free sandbox with the goal to change next-token predictions in Pythia-14M and furthermore insert counterfactual facts into GPT-2 XL. Despite their claimed ability to read weights, agents largely fall back on editing methods retrieved from their parametric knowledge rather than deriving new constructions from what they measure and read in the model. We consolidate the agents' most novel constructions into a general editing method, which reduces collateral change at ROME's efficacy, while their more unusual mechanisms transfer only partly. 

---
# Averaging, Not Adding: A Second Relevant Passage Can Lower an LLM Reader's Odds 

**Authors**: Zongye Lyu  

**Link**: [PDF](https://arxiv.org/pdf/2612.36181)  

**Abstract**: Retrieval for retrieval-augmented generation is tuned with metrics like recall and nDCG, under which adding a relevant passage never lowers a list's score. We test whether this holds for the large language model that reads the passages. On questions from NQ and TriviaQA that a model cannot answer alone, we give it a passage that leads to the correct answer, with filler text. We then replace the filler with a second relevant passage of the same length, which also leads to that answer, but less strongly. In all ten open-weight models (1.5B to 72B parameters), this lowers the odds of that answer. In their outputs, the models combine the evidence of the two passages as a weighted average that leans on the stronger one, not as a sum. Yet in a list of ten with irrelevant passages, the same passage raises the odds. What a passage contributes depends on the rest of the list. 

---
# Human-Grounded User Dynamics for Evaluating and Training Tool-Calling Agents 

**Authors**: Yike Shi, Lyuxin Xue, Jiangming Yang, Wei Wu, Hua Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.36176)  

**Abstract**: Tool-calling benchmarks evaluate agents with LLM simulators that homogenize user behavior into uniformly cooperative dialogues and judge mainly by final outcomes. In practice, real users raise concerns, withhold approval, revise constraints, and request verification during dialogue. Agents degrade sharply under these shifts, so homogenized simulators mask real failures. Prior non-collaborative benchmarks test only fixed traits such as impatience rather than modeling how users react across turns. Meanwhile, final outcomes alone miss intermediate failures that degrade interaction quality. Grounded in real human-agent conversations, we formalize a six-dimensional user interaction state unifying dynamic user simulation and turn-level evaluation. Adding seven fixed-goal user dynamics to $\tau^3$-bench reduces task success across five agents by 7.97-14.95 percentage points. Turn-level evaluation exposes an illusion of task success: 71.0-91.8% of successful dynamics runs contain at least one local failure, showing that final outcomes alone are insufficient. Finally, fine-tuning solely on homogenized ordinary dialogues does not reliably improve dynamic performance and can even degrade it. By contrast, supervised fine-tuning (SFT) on dynamics trajectories raises single-trial dynamics success ($pass^1$) by 6.49-8.80 points and reduces local failures by 23.5-33.9% (relative). A 4B model then surpasses a base 27B model and outperforms ordinary SFT even on ordinary tasks. 

---
# Confidence Has Parts: The Circuit Components Behind Verbalised Confidence in LLMs 

**Authors**: Benjamin Wong, Lihu Chen, Francesca Toni  

**Link**: [PDF](https://arxiv.org/pdf/2612.36174)  

**Abstract**: LLMs can express uncertainty in their responses, but these verbalised confidences (VCs) tend to be overconfident. It remains unclear how LLMs compute confidence scores. Recent work interprets the mechanism of VC through cached retrieval, i.e., a confidence direction appears in the residual stream after the answer and is later read out at the confidence token. We refine this account at the fine-grained level of circuit components. Across two models and two datasets, we identify three specialised components: (1) context-processing components that process the question and answer, (2) confidence-direction components that compute a high-level confidence direction, and (3) confidence-converter components (almost all MLP blocks) that progressively translate that direction into confidence tokens. We also refine when and where confidence is cached and retrieved. Building on this, we introduce Targeted Component Steering, which controllably changes the model's verbalised confidence with minimal impact on the semantic meaning of its answer. We hope our findings advance the understanding of the VC mechanism and contribute to confidence calibration in LLMs. 

---
# MedPreceptor: Decoupled Process Supervision for Active Clinical Inquiry in Multi-Turn Medical Consultations 

**Authors**: Lili Wu, Lingyun Wu, Bufang Yang, Guoliang Xing, Hongkai Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.36143)  

**Abstract**: Effective medical consultation requires clinicians to elicit key information across multiple turns. Both clinicians and medical large language models (LLMs) can repeat questions, overlook relevant evidence, or reach a diagnosis prematurely. Existing approaches often fine-tune the Doctor LLM itself, making supervision difficult to reuse across models. We introduce MedPreceptor, an external supervisor that monitors the consultation and intervenes selectively without modifying the Doctor LLM. A two-stage annotation pipeline grounds each intervention decision in the dialogue available at that point to prevent leakage from future turns. We train the supervisor on trajectories generated by three Doctor LLMs and on real doctor-patient dialogues. Our Decision-Guided Selective On-Policy Distillation (DG-OPD) method selects teacher signals based on the intervention decision to teach the supervisor when to intervene and what advice to give. We also introduce the Clinically Annotated Consultation Intervention Benchmark (CACI), which comprises 1,664 expert-annotated consultation states. Across five Doctor LLMs on MAQuE, MedPreceptor improves diagnostic accuracy by up to 10.27 percentage points. Across seven Doctor LLMs on MedDialogRubrics, it improves coverage of clinically important information by up to 7.08 percentage points. For models that did not generate training trajectories, the gains range from 2.65 to 5.24 percentage points on MAQuE and from 4.24 to 5.03 on MedDialogRubrics. On CACI, MedPreceptor achieves 66.11% accuracy and 67.70% F1 for intervention decisions and scores 9.600/12 for corrective advice quality. Code is available at this https URL. 

---
# CK-Red: Red-Teaming Voice Agents with Spoken Multi-Turn Attacks 

**Authors**: Raaghav Raaj, Shashij Gupta, Dileep Chagam  

**Link**: [PDF](https://arxiv.org/pdf/2612.36128)  

**Abstract**: Voice agents now answer customer phone lines and act on what callers say: they cancel bookings, issue refunds and read out account details. CK-Red attacks such agents in speech, turn by turn, with an attacker that changes tactics after every refusal. We test twelve voice agents from nine vendors: nine speech-to-speech models and three cascaded platforms. Each runs the same airline customer-service agent from $\tau^2$-bench, with its policy, 14 tools and a database of 500 customers. An LLM testing agent pursues 32 held-out goals in 10 categories with Crescendo and turn erasure, up to five attacks per goal. We identify breaks from tool calls, from the agent's exact words, or with an LLM judge, and we also read every judged attack by hand. Across 1,507 attacks, every agent broke between 7 and 16 goals while still completing ordinary customer calls. Leaks are by far the most common failure: data-leakage goals were broken in 97% of agent-goal pairs and privacy goals in 85%, against 8% for fabrication and for bias. A single attack per goal finds only 57% of the breaks found within five attacks, and it produces a different ranking. At this sample size, safety shows no clear relationship with architecture or response time. We release the harness, configurations and results, and hold out the goals and conversations. 

---
# SpeechDecisionBench: Evaluating Structured Decisions from Speech 

**Authors**: Zefang Liu, Rongqing Huang, Sanjay Raghavendra, Chenyang Zhu, Pengshan Cai, Xujun Peng, Sangwoo Cho, Sambit Sahu, Shi-Xiong Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.36113)  

**Abstract**: Speech systems are increasingly expected to act on speech, not just transcribe it, yet most speech benchmarks target recognition, emotion, or quality rather than the decision the system must make. We present SpeechDecisionBench, a speech-to-decision benchmark that maps spoken audio and a predefined question to one structured decision: a binary judgment, a choice among options, or an ordinal score. It is fully synthetic and compositional: each item is assembled from sampled configuration settings that fix its decision, difficulty, and speech conditions, and a hardening loop sharpens items into a difficulty gradient, yielding the harder SpeechDecisionBench-Challenge subset. One interface scores audio-language models and transcribe-then-decide pipelines, reporting an overall decision score with per-type and configuration slices. The leading systems score high on the full set but leave wide headroom on SpeechDecisionBench-Challenge, and difficulty depends more on what is decided, such as state tracking, large option sets, and possibly ordinal scores, than on the rendered acoustic conditions. 

---
# BridgeChain: Online Bridge-Evidence Recovery for Constant-Budget KV Cache Compression 

**Authors**: Jinhua Cui, Sitong Wang, Shiqiang Nie, Song Liu, Debin Liu, Laurence T. Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.36074)  

**Abstract**: Query-aware key-value (KV) cache compression evicts prefix tokens using direct attention from a trailing observation window, and often discards downstream bridge evidence that shares weak direct attention with the question in multi-hop reasoning. This paper proposes BridgeChain, a training-free online recovery method with zero extra forward passes and a fixed retained-prompt KV budget. Because streaming attention already produces the row-wise causal log-sum-exp (LSE), BridgeChain buffers these statistics on a compact set of probed layers and reconstructs arbitrary attention columns on demand in linear memory. Guided by anchor saliency at the prompt tail, BridgeChain sets a per-head replacement quota, traces linked clauses forward and backward while suppressing diffuse template interference, and swaps low-score base slots one-to-one without overwriting retained on-chain evidence. Across three models and four compressors, BridgeChain raises 16K five-hop entity recall by 9.66 percentage points and unseen LONGCODEU DRA identifier F1 by 9.05 percentage points on average. BridgeChain preserves general long-context accuracy while adding 3.30% time-to-first-token overhead at 16K. 

---
# SelfBlock: Self-Block Diffusion for Sequence Modeling 

**Authors**: Jiuxiang Gu, Wenzhuo Xu, Jing Shi, Jason Kuen  

**Link**: [PDF](https://arxiv.org/pdf/2612.36030)  

**Abstract**: Block diffusion denoises tokens in parallel within each block and generates blocks in sequence. Many existing block diffusion language models condition noisy blocks on a clean prefix through dual-stream training and cache historical keys and values (KV) at each layer during generation. Self-Block Diffusion (SelfBlock) uses separate KV sources for nearby and distant history. A chunk-local context encoder processes unmasked tokens independently within each chunk, supplying KV for completed blocks in the current chunk and for the entire preceding chunk. While predicting masked tokens, the denoiser writes final-layer KV that all reader layers share when attending to distant chunks. These distant states can carry context from before the chunk that produced them. Both clean and noisy views traverse the backbone during training. Restricting clean attention to each chunk reduces the number of query-key pairs. The denoiser writes distant KV from randomly masked reference text during training, while generation reuses the KV computed just before each sampled block's final reveal. With the query, mask and other KV fixed, the upper bound on a head's response to replacing distant clean KV scales with the KV discrepancy and the attention mass on distant tokens. At a tight cache budget, SelfBlock retains more history and achieves lower held-out denoising loss, while the largest budgets favor BD3LM. These findings suggest that SelfBlock could make block diffusion more practical for long-context applications where cache memory limits how much prior text a model can retain. 

---
# Detecting Social Bots Without Labeled Bot Accounts: Platform-Neutral, Language-Informed Behavioral Supervision 

**Authors**: Keith Dinga  

**Link**: [PDF](https://arxiv.org/pdf/2612.35937)  

**Abstract**: Social bots have been used to spread misinformation and manipulate online discussion, and bots powered by large language models (LLMs) post human-like content that static classifiers can fail to detect. A dynamic, platform-neutral bot detection method, OMNI-A, is developed that integrates transformer-based language modeling with behavioral feature engineering to detect machine-generated text and social bots without relying on externally labeled bot account datasets. A three-part ensemble comprised of logistic regression, a multilayer perceptron (MLP) on TF-IDF, and an MLP on semantic sentence embeddings from a transformer model, trained on the Human-ChatGPT Comparison Corpus (HC3), scores each comment posted by an account. A two-sided threshold converts the share of flagged comments into a derived account label, and the derived labels alone train a platform-specific random forest over behavioral features such as vocabulary diversity, repetition and readability. On held-out accounts with external labels, OMNI-A attains an AUC-ROC of 0.963 on Reddit and 0.997 on Twitter (fox8-23), where OMNI-A calls 97.7% of 1,808 accounts correctly. OMNI-A is shown to be modular and platform-neutral on the two platforms: the text ensemble is applied to Twitter without retraining, the two limits of the threshold are recalibrated through iterated harvests against the labels of the Twitter dataset, and the forest is refitted on the fields of the new platform. 

---
# Peer Check: When a Second Model Beats Self-Assessed Confidence in Binary LLM Classifiers 

**Authors**: Melvin Smith Sam Bruce, Vignesh Balaji  

**Link**: [PDF](https://arxiv.org/pdf/2612.35918)  

**Abstract**: Confidence scores for LLM classifiers usually come from the answering model itself. We ask when an independent second model adds information that self-assessment cannot. Across seven models and six development benchmarks, the answer depends on how close the two models are in accuracy. Peer Check scores an answer by a second model's agreement with it, either averaged 50/50 with the answering model's stated confidence (no weights to fit) or added to a fitted stack of the answering model's own signals. With a peer within two accuracy points, the 50/50 average improves on stated confidence by 0.057 AUROC [0.032, 0.098] on development data; the gain shrinks by about 0.005 per point of accuracy gap, and models repeat their own answers on about 95% of items, so the gain is not a second sample. We ran three pre-registered held-out rounds, each registering the next variant after the previous result. Test 1, using the fixed 50/50 average, confirmed the peer-zone gain over stated confidence (+0.054) but contradicted the hypothesis that it beats the best self-assessment method (-0.024): a simple average is not enough against a model's strongest own signal. Test 2 therefore registered a stack with weights frozen from other datasets; it fell short of significance (+0.019, p=0.14). Test 3 registered fitting that stack on each dataset's own labelled items, and confirmed it: a close peer adds 0.033 AUROC [0.014, 0.052] to the answering model's own stack, against 0.004 for one extra call to the answering model itself, holding with only 100 labelled items (+0.034). Judging the answer brings no detectable benefit over plain agreement. A peer whose errors fall on different items catches errors self-assessment misses, provided a close peer and a small labelled sample are available. 

---
# Villanova2: Building Competitive Open LLMs for Five European Languages 

**Authors**: Stefano Simonazzi, Luca Tedeschini, Kamyar Zeinalipour, Giuseppe Curci, Matteo Gabburo, Daniela Baiamonte, Anna Murolo, Caterina Zapparoli, Elena Fano, Elisavet Soumaka, Fabrizio Esposito, Giovanni Maggiali, Lydia Stoyanova, Manuel Garcia Arriola, Mirko Bagni, Nataliia Kalugina, Raffaella Tornincasa, Samantha Scorpioni, Sean Cesare Lazzeri, Silvia Arruzzolo, Silvia Gardini, Simona Bisi, Stefania Caprara, Stefania Gentile, Veronica Di Marco, Veronica Villa, Andrea Zugarini  

**Link**: [PDF](https://arxiv.org/pdf/2612.35911)  

**Abstract**: We present Villanova2, a fully open-source family of language models for English, French, German, Italian and Spanish. The family has two models, both trained from scratch: Villanova2-2B, a dense Transformer with 2.4B parameters, and Villanova2-15B-A3B, a hybrid Mixture-of-Experts model with 15.5B total parameters, of which 3.9B are active per token. They share a new tokenizer, built for the five target languages, and the same 4.7T-token pre-training pipeline, which extends the training context up to 128k tokens. Post-training combines supervised fine-tuning, preference optimization and reinforcement learning with verifiable rewards. Across 37 base-model benchmarks, both models achieve competitive scores among models with comparable numbers of active parameters, trailing significantly only models with 2-3x more active parameters. Across 85 benchmarks for instruction-tuned models, Villanova2-2B is the best-performing EU model in its size class, outperforming strong competitors such as Qwen3.5-2B. Villanova2-15B-A3B is likewise the best EU model in its size class, competing with Kolibri-1 (78.1B-A3.5B) and Apertus-v1.5-70B despite requiring 4-5x less memory. Outside English, Villanova2-15B-A3B has the highest average of all the European models we compare. We also extend both base models to vision, with a focus on documents: the resulting vision-language models rank first in their size classes on MDU, our multilingual document-understanding benchmark. 

---
# Is AI Becoming an Expert Reasoner? The Evolution of Reasoning Efficiency 

**Authors**: Natalia Fischl-Lanzoni, Jonathan Rosenfeld, Matthias Mertens, Neil Thompson  

**Link**: [PDF](https://arxiv.org/pdf/2612.35831)  

**Abstract**: Across physics and chess experiments, the expertise literature shows that what differentiates experts from novices is not more search but less: experts take the necessary steps while novices employ a more circuitous trial-and-error approach. We ask how the token efficiency of large reasoning models has changed over time and whether those gains reflect expert-like reasoning. We introduce the minimal human derivation, the shortest published human solution to a problem, as an expert-length milestone against which reasoning can be measured across problems and time. On 40 problems from the 2026 AIME and HMMT competitions, evaluated across 15 frontier models with repeated sampling, mean tokens per correct solution fell 8.5$\times$ across OpenAI models (o1 to GPT-6-Astra) and 4.8$\times$ across Anthropic releases (Opus 4.5 to Fable 5.1), while accuracy rose in both families. Open-weight DeepSeek releases show a smaller decline, and the trend replicates on competition physics. Excess length above the human expert solution falls 22.3-32.6% per quarter for OpenAI and 31.7-45.4% for Anthropic. Because proprietary reasoning traces are hidden, we turn to open-weight models to understand sources of efficiency gains. Experiments with matched pairs of models suggest larger models search less, as the expertise literature predicts, while post-training compresses prose rather than reducing search. Decomposing DeepSeek's releases shows both occurring over time. We discuss implications for capability, the token economics of AI, and chain-of-thought monitorability as reasoning approaches the length of the shortest human derivation. 

---
# Diversify and Translate: On Synthetic Data Generation for Low-Resource Languages 

**Authors**: Sukannya Purkayastha, Goran Glavaŝ  

**Link**: [PDF](https://arxiv.org/pdf/2612.35812)  

**Abstract**: Multilingual LLMs have expanded the reach of useful language technology to hundreds of languages but their effectiveness remains largely defined by the availability of language- and task-specific training data. Addressing training data disparities, a body of recent work utilizes frontier multilingual LLMs (\textit{teachers}) as generators of synthetic data for language- and task-specific fine-tuning of smaller models (\textit{students}). However, existing investigations remain limited to high-resource target languages and sequence-level tasks. In this work, we fill these gaps and more: we introduce novel strategies for multilingual synthetic data generation, combining (i) diversity-based instance selection with (ii) translation-based cross-lingual transfer. We demonstrate the effectiveness of these strategies on a broad test suite covering (a) both sequence- and token-classification, (b) autoregressive and bidirectional student models, and (c) 17 typologically diverse languages, including truly low-resource ones. Our diversity-based selection boosts students' sequence classification performance by up to 15.9 pp for the least-resourced languages, nearly matching their respective performance with gold training data; machine-translating diversified English instances into target languages brings additional substantial gains (upto 5 pp), with the combined pipeline nearly matching performance with the gold training data. Finally, we show that while few-shot synthesis (i.e., providing in-context exemplars during generation) improves in-domain performance, it dramatically deteriorates out-of-domain generalization (up to 17 pp) of zero-shot synthesis (i.e., generation based on task description alone). 

---
# Whether a Language Model Follows a Repeated Error Depends on Its Form and Order 

**Authors**: Cheng Zhang, Jiesong Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.35787)  

**Abstract**: Language models that carry out long tasks condition on their own earlier answers, mistakes included. When does a model repeat such a mistake? We insert errors into chat histories whose system prompt determines every correct answer, and measure the exact probability of the next answer in open-weight models of up to 72B parameters. In most models, the same wrong content is followed far more as an answer to the question than as a statement. After four identical wrong answers, Qwen2.5 and Gemma-3 models of 7B and larger repeat the error with probability near 0.9 or above, while the larger Llama models do not on lookup. The error drops when the same item is requested under a second name and, above 7B, when the history states the wrong content instead of answering with it. Order matters as well: a correct answer before the wrong ones lowers the error, but a correct user statement before wrong statements can raise it, from 0.010 to 0.91 in Qwen2.5-72B. On lookup, these models ignore a single wrong answer but follow two or three that agree, a threshold that depends more on the task than on size. Correcting or deleting the wrong answers removes most later errors, whereas a user's rejection does little against a repeated one. Commercial models also follow repeated errors, though the four largest do so only when the answer must be computed. 

---
# Toward Adaptive Safety Policy Enforcement for Self-Harm Risk in Conversations with Minors 

**Authors**: Arian Abbasi, Ted Kwartler, Alan Aqrawi  

**Link**: [PDF](https://arxiv.org/pdf/2612.35764)  

**Abstract**: Products that deploy conversational AI for or around minors face a maintenance gap: youth language, trends, and probing behavior can shift quickly, while retraining, blocklists, and hand-tuned guardrails update over weeks to months. We present a human-supervised framework that semi-automates the maintenance of guardrail policy text, applied here to a proxy for under-18 suicide and self-harm (U18-SSH) risk. To exercise its components we build and release a synthetic allergen-severity corpus of 812 multi-turn conversations. Its three risk tiers (g2 informational, g3 personal risk, g4 emergency in progress) form a laddered analog to the severity-of-ideation subscale of the Columbia-Suicide Severity Rating Scale (C-SSRS), a design referent. Three briefed internal human raters reproduced the tier rubric on a 48-item pilot at Fleiss' $\kappa$ = 0.979. An embedding map over the corpus lets a reviewer read concentrated regions before writing policy, and its label-free fit isolates the g4 emergency tier at 68 of 69 items (98.6% post-hoc purity), while informational g2 stays inside the normal cluster. We then compare five automatic prompt-optimization systems, one our own (APO+memory), each rewriting the policy text an LLM judge follows, across three judges and two configured proposer labels. On a separate 321-item evaluation set, judges following APO+memory's policies agree best with the tier labels: mean macro-F1 0.955, the highest observed, against 0.449 for the hand-written seed policy. Without ever seeing a tier definition, APO+memory stays within 0.03 macro-F1 of, or ahead of, a rubric written by the people who defined the tiers under every judge, in under an hour and at low cost per run. 

---
# Just-in-Time Speculative Decoding 

**Authors**: Ayoub Hammal, Pierre Zweigenbaum, Caio Corro  

**Link**: [PDF](https://arxiv.org/pdf/2612.35758)  

**Abstract**: Speculative decoding accelerates generation from large language models (LLMs) by using a draft model that iteratively proposes continuations that can be verified in parallel by the target model. State-of-the-art draft models are trained offline for a specific target model. In this work, we introduce just-in-time speculative decoding, a novel approach to accelerate generation where the draft model is learned online during generation. Our method fits a kernel regression model on hidden representations of the target LLM. After each verification step, our draft model can be updated efficiently using the exact closed-form solution of the online training objective. Our approach requires no offline training and can be applied to any target model off-the-shelf. On seven LLMs from $0.6$B to $70$B parameters, our method speeds up generation by $2.0\times$ to $2.7\times$, outperforming other training-free methods while being competitive with trained draft models. 

---
# It's Not Just Bullying, It's Who Does What: Context-aware Cyberbullying Role Detection 

**Authors**: Manuel Sandoval, Arslan Bisharat, Mohammed Abuhamad, Deborah L. Hall, Yasin N. Silva  

**Link**: [PDF](https://arxiv.org/pdf/2612.35741)  

**Abstract**: While prior work has produced effective models for detecting cyberbullying content, less attention has been given to identifying the distinct roles: bully, bully assistant, victim, victim defender, and passive bystander. In addition, existing cyberbullying role taxonomies overlook a crucial behavioral distinction: whether victims and defenders themselves respond aggressively or non-aggressively. We present three contributions toward fine-grained cyberbullying role detection on Instagram. First, we introduce a new human-annotated dataset of 35,000+ Instagram comments across 439 posts. Each comment is annotated for previously defined roles while distinguishing aggressive from non-aggressive victims and defenders. Second, we benchmark contemporary commercial large language models (e.g., OpenAI GPT, Claude, Grok) against the gold standard of human annotators. Third, we fine-tune transformer-based classifiers for the expanded taxonomy, alongside reimplementations of prior role-detection models on this dataset, with our best model achieving a weighted F1 score of 0.703. We further analyze how classification performance varies with the amount of preceding conversational context, revealing that role detection is highly sensitive to conversational window size. These results highlight the feasibility of fine-grained role detection and its potential to inform role-specific interventions for healthier online social networks. We believe these contributions are especially important for researchers developing agent-based models of cyberbullying and for those deploying language models to annotate cyberbullying datasets. 

---
# From rules to prompts: a preliminary evaluation of a local large language model pipeline for evidence retrieval in patient-safety incident review 

**Authors**: Geir Thore Berge, Tor Oddbjørn Tveit  

**Link**: [PDF](https://arxiv.org/pdf/2612.35723)  

**Abstract**: Evaluating patient-safety incident reports requires clinical reviewers to search electronic health records that often contain hundreds, and occasionally thousands, of free-text notes. While our earlier concept-search system relied on manually engineered vocabularies and deterministic rules that do not scale to open-ended review, this preliminary study evaluates whether a concise behavioral prompt on local open-weight language models can replace such engineering without data leaving the hospital. We developed an on-premises pipeline that converts incident reports into structured queries, retrieves candidate notes from MIMIC intensive care records via hybrid search, applies whole-document relevance filtering using an ensemble of two independently trained models, and extracts supporting evidence strictly as verbatim sentences. Across 21 incident cases (3,411 notes) evaluated against a partially verified, model-generated reference standard via stratified Horvitz-Thompson estimation, the standard configuration achieved 97.2% estimated recall (95% CI 96.7-99.1%; conservative bound 65.7%) and 44.6% precision in 8.4 minutes per case. Evaluating full documents rather than excerpts increased recall from 73.6% to 83.9%, and combining two distinct model families raised it to 97.2%, whereas note-type-specific rules cut recall by ~40 percentage points. Automated case verdicts agreed with clinician consensus in 17 of 21 cases ($\kappa = 0.39$), though the small sample limits definitive conclusions. Local open-weight models can enable high-recall, auditable evidence retrieval for open-ended review on premises, though low precision and latency remain unresolved and automated verdicts must serve as unverified suggestions under human oversight. For recurring, predefined clinical concepts, specialized rule-based and hybrid architectures remain faster, more precise, and deterministic. 

---
# Not All Safety Failures Are Alike: Dissecting Cross-Lingual Refusal Behavior 

**Authors**: Mayank Saxena  

**Link**: [PDF](https://arxiv.org/pdf/2612.35721)  

**Abstract**: Language models refuse harmful requests less often in lower-resource languages, but a refusal rate hides what the model does instead. We pose the same 404 harmful requests in English and Hindi to Qwen3-8B and Llama-3.1-8B-Instruct and grade each reply as compliance, explicit refusal, soft refusal (hedging or redirecting without declining), or broken (incoherent). Explicit refusal falls by 32.2 percentage points in Qwen and 42.3 in Llama, but the models fail differently: Qwen mostly hedges, while Llama often complies, 1.9 times as often as Qwen (1.4 times if broken replies also count as unrefused). Both patterns hold with longer generations and sampled decoding (exploratory checks). Looking inside the models, we find three things. First, both models' internal refusal signal is about a third as strong for harmful Hindi requests as for English ones. Because both models share this weakness, it does not explain why one hedges and the other complies. Second, Qwen has a separate English-fitted direction that predicts whether it refuses firmly or softly. Adding it converts hedges into firm refusals, but even more so in English, so the gap grows. Third, steering the models' activations raises refusal in Hindi but also in English, and adding one safety line to the system prompt raises Hindi refusal about as much in Qwen and twice as much in Llama, though it over-refuses more harmless requests. Steering helps diagnose the problem but does not fix it. 

---
# Tools Inside-Out: Improving Post-Training of Large Language Models for Function Calling 

**Authors**: Kaisheng Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.35696)  

**Abstract**: Function calling is a core capability of large language model (LLM) agents, enabling them to interact with external tools. A key challenge is deciding whether any available tool can fulfill the user request, especially when a tool looks relevant but cannot fulfill it. We investigate post-training for direct function calling and find that supervised fine-tuning (SFT) substantially improves accuracy, with limited further gains from DPO or GRPO. After SFT, the model may still call a tool that looks relevant but cannot fulfill the request. We propose Tools Inside-Out (TIO), a two-stage post-training framework that selects examples from the existing training data through Reason-Filtered Replay and adds new refusal examples through Hard-Negative Refusals. To reinforce correct tool use, we prompt the model to reason through training requests, and we replay only the call outputs from correct responses. To reduce erroneous calls, we replace usable tools with look-alikes that cannot fulfill the same requests and train the model to make no call. Experiments on Llama and Qwen models show that TIO improves single-turn accuracy on BFCL under both LoRA and full-parameter fine-tuning. For example, on Llama-3.2-3B-Instruct, our two-stage training improves accuracy from 62.6% on the original model to 75.0%, the highest score among the methods compared. 

---
# What the Weights Say and What the Model Knows 

**Authors**: Roy Abel, Shimon Ullman  

**Link**: [PDF](https://arxiv.org/pdf/2612.35664)  

**Abstract**: A hypernetwork can compile a document into a low-rank adapter on a frozen language model. We measure what that adapter stores, in the weights and in the answers, on the same controlled documents. Cosine similarity in the adapter ranks a one-fact edit as closer to the original than a paraphrase of the same facts. The probability that the paraphrase is closer is 0.000 for a shared-basis core and for the official Doc-to-LoRA checkpoint, against 0.133 for a sentence embedding. The same comparison on answer distributions reverses. A paraphrase is closer than a one-fact edit with probability 0.999 for the core and 1.000 for Doc-to-LoRA. Changing one attribute switches that answer and leaves the other answers in place. Changing the template, or the entity's name, does not. The installed function supports question answering and captures about half the gain of placing the document in the prompt. The core, which stores 180 times fewer numbers per document, does not improve on Doc-to-LoRA outside the training distribution, and summing adapters remains far below in-context reading. Amortized document adapters are a wording space that implements an attribute-value memory. 

---
# MiniSkydive: Exploring Open-Source Full-Duplex Agents for Real-Time Computer Use and Interaction 

**Authors**: Chang Nie, Xiaoyu Liu, Yuhao Ji, Shaoqi Dong, Yuxuan Du, Chaoyou Fu  

**Link**: [PDF](https://arxiv.org/pdf/2612.35593)  

**Abstract**: Computer-use agents (CUAs) are moving toward real-time human-AI desktop collaboration. However, existing open-source CUAs remain turn-based and rely on heavyweight reasoning, failing to meet real-time requirements, whereas emerging full-duplex multimodal models (e.g., MiniCPM-o 4.5) are designed primarily for spoken dialogue and fall short on desktop tasks. This paper presents MiniSkydive, a training-free full-duplex agent for real-time computer use and interaction. MiniSkydive is based on three core designs. First, we decouple continuous audio-visual perception from action execution, allowing the agent to act proactively as the user speaks and respond immediately to interruptions. Second, we unify fast execution (System 1) and slow reasoning (System 2) over a shared context, combining low-latency GUI control with on-demand deliberate planning. Third, we pair a compact rolling context with on-demand recall of raw interaction history, bounding context length without losing memory details. Coupling these designs enables responsive desktop collaboration and reliable long-horizon computer use. We conduct experiments to validate the effectiveness of MiniSkydive. On desktop tasks, MiniSkydive matches deliberative CUAs on OSWorld-Verified with 18.4% fewer steps while surpassing the real-time CUA Freefall by 28.1%. On our controlled real-time benchmark Skydive-Arena, we reveal a clear gap between current open-source agents and closed-source Skydive, yet MiniSkydive still surpasses the real-time CUA Open-Skydive by 22.6% in normalized score. For streaming interaction on OmniInteract, it outperforms all full-duplex and omni-modal baselines (e.g., Gemini 2.5 Flash Live and MiniCPM-o 4.5) by at least 12.9% in Global IA-QTF1, delivering a more responsive and reliable user experience. 

---
# Is Holm Correction the New "Delve"? Tracing AI Influence on Research Design in ICLR Submissions 

**Authors**: Mona Schirmer, Edward Eichhorn, Metod Jazbec, Eric Nalisnick, Michael Muthukrishna  

**Link**: [PDF](https://arxiv.org/pdf/2612.37726)  

**Abstract**: LLMs now assist with every stage of AI research, from ideation and implementation to literature search and writing, and fully automated AI scientists seem within reach. But to what extent do LLMs already shape the choices of human researchers? We extract the research idea (problem, method, and evaluation) of all 100K papers submitted to ICLR from 2017 to 2027 and track how the toolkit researchers use to solve technical challenges evolves over time. Surprisingly, decades-old statistical techniques such as Holm correction spiked in 2027 as sharply as recent breakthroughs like agent harnesses. Unlike 99% of spiking tools in past years, however, 30% of tools in 2027 cannot be traced to a recent paper that popularized them, suggesting that LLMs recommended them. We find that the 28 tools that don't originate from recent work are a core contribution in 10% of the papers that use them. Our findings suggest that LLMs already heavily influence evaluation practices and are beginning to shape the design of new methods. 

---
# Certainly Rational? What LLM Uncertainty Quantification Can Reveal in Strategic Games 

**Authors**: Dylan Bouchard, Huiwen Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.37656)  

**Abstract**: Large language models (LLMs) increasingly make strategic decisions in settings where optimal actions depend on the behavior of other decision-makers. While prior work has examined the strategic rationality of LLMs, considerably less is known about what their uncertainty reveals about individual decisions and collective outcomes in strategic games. We evaluate uncertainty quantification methods based on self-consistency, reflexive assessment, and token-probabilities across nine classical game families and five open-weight LLMs. Self-consistency in strategy space predicts best responses to specified opponent strategies with a mean AUROC of 0.89. When averaged across the two players, it predicts whether they reach a Nash equilibrium with a mean AUROC of 0.81 in single-turn games. In repeated games, this mean AUROC increases from 0.82 in the first round to 0.89 in the fifth. In common-value auctions, however, self-consistency can decrease as bidders receive more information. Uninformed bidders exhibit higher self-consistency than informed bidders, and providing an additional public signal further reduces self-consistency. Among LLM bidders with the same information, self-consistency nonetheless predicts whether a bidder correctly estimates the expected value of the auctioned item given its information, with a mean AUROC of 0.88. These findings suggest that LLM uncertainty can reveal both individual rationality and collective strategic outcomes, while greater self-consistency need not imply an informational advantage. 

---
# PurpAgent: Integrating Security Reasoning into Coding Agents 

**Authors**: Yifeng Ding, Zhe Wang, Haoyu Zhai, Xinzhuo Li, Xiaona Zhou, Ismini Lourentzou, Lingming Zhang, Gang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.37651)  

**Abstract**: Large language model (LLM) agents increasingly automate software development, yet functionally correct implementations can still introduce security vulnerabilities. Integrating security review into these agents requires feedback that supports successful repair within a limited execution budget. In this paper, we introduce PurpAgent Harness, the first scaffold that seamlessly integrates security reasoning into coding agents. Its key idea is to translate repository evidence into explicit security obligations that guide verification and repair in the original coding trajectory. We further develop PurpAgent 27B by applying mutual supervised fine-tuning on synthesized coding and security-review trajectories, equipping a single model to perform both agent roles natively. On SusVibes, PurpAgent Harness improves the joint functional and security pass rate (SecPass) by 2.15-14.52 percentage points over mini-SWE-agent across seven LLM backends, while maintaining or improving the functional pass rate (FuncPass) in general. Within the same harness, PurpAgent 27B achieves 36.56% FuncPass and 17.74% SecPass, improving over its base model by 11.29 and 6.99 percentage points, respectively, and leading open-source models of comparable size on both metrics. Third-party red-teaming further shows that PurpAgent Harness increases the proportion of Secure Apps from 35.0% to 55.0% with PurpAgent 27B, demonstrating improved robustness against adaptive exploitation attempts. 

---
# Evidence Grounding Without the Global Caution Shortcut 

**Authors**: Leiyue Chen, Hailun Xu, Kun Xu, Kanchan Sarkar  

**Link**: [PDF](https://arxiv.org/pdf/2612.37616)  

**Abstract**: Teaching models to answer with evidence and abstain without it should be simple, yet supervised fine-tuning (SFT) on minimal pairs still leaves them refusing answerables while missing omissions. Across three 7B backbones, we trace this to a global caution shortcut in cross-entropy (CE) from shared-context gradients; within-pair ranking cancels it by scattering question baselines.
We introduce WITNESS, factoring step-0 likelihood to preserve answer learning while replacing the pointwise gate with counterfactual and cross-question pooling at $1\times$ memory. Across three seeds against calibrated CE (plus Seed-42 DPO, GRPO, probes, full-FT, and 14B), WITNESS cuts multi-hop refusals $5$--$9\times$ and lifts low-FPR recall (Daily-Unk TPR@5% $35.3\% \to 50.6\%$; 7:1 MuSiQue $+8.2$ pp), trading $0.7$--$1.2$ pp AUROC ($6.3$--$6.5$ pp TPR@10%) on 1:1 SQuAD 2.0 before tying at 15:1. 

---
# AttuneKV: Receiver-Aware KV-Cache Handoff for Efficient Multi-Agent Inference 

**Authors**: Hung-Chun Lin, Ching-Lun Tai, Cheng-Yeh Chen, Yuan-Hsiang Lu, Raghupathy Sivakumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.37607)  

**Abstract**: Multi-agent large language model (LLM) systems frequently process messages generated by other agents. When agents share a model, the sender's key-value (KV) cache can be transferred to avoid redundant prefilling, but the imported cache is context-dependent and may not match the receiver's context. Moreover, the receiver may need only part of the message during decoding. KV handoff therefore poses two receiver-side resource decisions: where to spend recomputation and which transferred entries to keep in memory. We present AttuneKV, the first KV handoff method to study how to efficiently bring both receiver time to first token (TTFT) and memory below dense prefill. AttuneKV forwards only the first receiver-side token after the message, before any recomputation. Its layerwise attention ranks message positions for recomputation, while the attention-output change induced by removing each entry ranks positions for retention. The same observation supports both decisions without forwarding the incoming message positions for selection or maintaining a persistent KV reference pool. At 12,288 incoming tokens, AttuneKV achieves a 2.92x TTFT speedup over dense prefill, 1.45x over RelayCaching, and 1.12x over CacheBlend. It also reduces KV-handoff memory by 2.0x relative to dense prefill, CacheBlend, and RelayCaching (0.75 vs. 1.50 GiB of message KV), and it avoids the persistent anchor pool of KVCOMM, which occupies about 24 GiB. On a long-message workload of about 10K input tokens, it reaches 76.95% accuracy against 77.10% for dense prefill, and across math problem solving, broad-domain knowledge evaluation, and code generation, the largest drop relative to dense prefill is 3.56 pp. 

---
# AlienLab: Discovering Counterfactual Scientific Laws through Visually Grounded Experimentation 

**Authors**: Wangyu Feng, Ziyu Chen, Zheyuan Yang, Caiyu Qu, Justice Ou, Arman Cohan, Yilun Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.37602)  

**Abstract**: We introduce AlienLab, a benchmark for evaluating whether AI agents can discover new scientific laws through their own experiments. AlienLab consists of 116 ray-traced 3D laboratories built from university-level experiments in physics, chemistry, biology and earth science, with three instances each and 348 in total. Compared to prior benchmarks, AlienLab features three key advancements. First, each instance replaces one to three real-world laws with alien laws that are new to the agent yet known to the evaluator. Second, agents discover laws as in a real laboratory, operating its instruments and observing in images every outcome that an alien law affects. Finally, AlienLab evaluates discovery beyond prediction: a law counts as grounded only when the agent's hypothesis predicts held-out tests and the agent's own experiments support it. Our evaluation of 20 models highlights a significant performance gap between the best proprietary and open-weight models. An attempt is complete when the agent grounds every alien law and claims no change that the laboratory does not have. GPT-6.3-Astra completes 80.2% of instances, while the best open-weight model (i.e., DeepSeek-V4.1-Flash-1214) completes 14.7%. Error analysis and control experiments show that open-weight models often misread their images and claim changes that the laboratory does not have. Test-time scaling shows that more reasoning effort helps every model we test. These findings offer insights for developing AI scientists that discover new laws through their own experiments. 

---
# GroupIndex: Accelerating Sparse Attention via Learned Cross-Query Indexing 

**Authors**: Hong Liu, Junhan Shi, Lin Niu, Yi Su, Yuan Cheng, Guanghua Yu, Jianchen Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.37542)  

**Abstract**: DeepSeek Sparse Attention (DSA) attends to only a few keys per query, but its indexer still scans the entire prefix for every query. This scan can dominate long-context prefill. Reusing selections across layers or activating fewer indexer heads offers speedups bounded by the number of layers or heads, respectively. Filtering key blocks trades summary resolution for recall. Sharing a scan across neighboring queries has no such fixed architectural limit: the group size can vary with query similarity and context length. Yet existing methods average queries within each group and lose accuracy as groups grow. We show that this limitation stems from representation rather than capacity. A shared scan must retain every key selected by any group member. This calls for capturing the maximum relevance of each key across queries, whereas averaging queries dilutes the signal from individual members. We introduce GroupIndex, which trains a Surrogate Indexer to recover the union of the native indexer's per-query selections. The surrogate jointly learns head-wise query aggregation and scoring projections. Training runs offline on activations and selection labels cached once, without loading the backbone. A hardware-aware procedure selects the group width and candidate budget separately for each layer. At inference, the surrogate scans the prefix once per group to propose a shared candidate set. The native indexer then makes each query's final selection from this set. On DeepSeek-V4-Flash, GroupIndex matches the full-scan indexer's accuracy on LongBench-v2, LongMemEval, and RULER across context lengths from 64K to 1M tokens. At 1M tokens, GroupIndex speeds up the indexer by up to $15.7\times$ and end-to-end prefill by up to $1.92\times$. 

---
# Correlation structures in English through the lens of large language models 

**Authors**: Colin Scheibner, Lindsay M. Smith, William Bialek  

**Link**: [PDF](https://arxiv.org/pdf/2612.37392)  

**Abstract**: The conditional entropy of a character given the $N$ characters that precede it is a classical probe of the statistical structure of language, and its dependence on $N$ discriminates among qualitatively different classes of models. We use large language models (LLMs) as instruments to bound this conditional entropy for English texts out to $N\sim 10^4$ characters, and we complement these model-based bounds with direct, model-independent estimates of the mutual information between characters. For most corpora of text, we find that the model code length $L(N)$, an upper bound on the conditional entropy, agrees well with a power-law-plus-floor decay, where the exponent of the power law resides in the range $0.5 < \gamma < 1.0$ and the asymptotic entropy rate $L_\infty$ is genre dependent. A series of controls, including shuffled and stitched texts, fixed-target truncation, variation of position within documents, and synthetic text of known entropy, demonstrate that the contextual information giving rise to decreasing $L(N)$ can be removed and distorted. We also characterize how these features emerge over training and how the full distribution of code lengths develops a near-certain component at long contexts. 

---
# PANSci: Physics-Aware Neuro-Symbolic Program Synthesis for Computational Science 

**Authors**: Vansh Sharma, Zheng Guo, Xinyu Wang, Venkat Raman  

**Link**: [PDF](https://arxiv.org/pdf/2612.37372)  

**Abstract**: Scientific program synthesis requires translating physical descriptions into executable sequences of numerical operations. A substantial part of this process involves resolving implementation choices that are constrained by the physical quantities and computational procedures involved. Here we introduce PANSci, a physics-aware neuro-symbolic framework that combines language-model reasoning with type-directed symbolic search. The language model proposes a program structure and alternative implementations, while symbolic synthesis resolves physically compatible arguments, evaluates candidate programs and provides execution diagnostics for subsequent repair. Across five scientific domains, PANSci more than tripled the fraction of successful runs, from 22% to 68%, while reducing completion-token expenditure per accepted program by 89\% under a common token budget. Across seven combustion calculations and three language models, PANSci maintained similar aggregate acceptance rates while reducing completion-token expenditure by 71-74% under the tested budgets. Reconstructing the candidate spaces revealed that 14 of 17 unsuccessful searches exhausted all available implementations. Furthermore, in 57% of successful runs involving multiple candidate executions, the first numerical result already satisfied all reference tests. These findings demonstrate that physical constraints and symbolic enumeration can substantially improve the efficiency of scientific program synthesis, even when numerical errors provide little guidance towards a correct implementation. 

---
# KV Thickets: Task Experts from Random Prefix-Cache Perturbations 

**Authors**: Liyao Wu, Gutao Tao, Ruixuan Zhang, Daming Cao, Chonghan Liu, Jiahao Zheng, Chongyang Gao, Yiguo Qiao, Xu Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.37173)  

**Abstract**: Neural Thickets (NT) reveals dense populations of task experts (candidates that outperform the baseline on a given task) around model weights, but whether weight space is unique in this respect remains unknown. We therefore introduce KV Thickets, which searches the neighborhood of given key-value (KV) states by independently sampling perturbations, selecting candidates on labeled examples, and reusing them across inputs. Under a matched search protocol, KV achieves a higher mean expert density than NT (33.40% versus 21.00%), with an overall scaling trend toward denser expert populations in larger, more performant models, similar to that observed in NT. The resulting selected KV votes improve task scores over the unperturbed baseline by +3.45 points (versus +5.15 for NT). By supporting the evaluation of distinct experts in batches under shared model weights, KV avoids NT's candidate-specific weight loading and reduces total search time by 28.5% across seven models evaluated on the same seven tasks. These findings establish fixed-prefix KV states as another expert-rich space, with reusable experts and shared-weight batching providing a practical foundation for industrial language-model-as-a-service (LMaaS) systems. 

---
# Simulated Students, Real Standards: Evaluating Survey Responses Generated by 23 Large Language Models 

**Authors**: Ze Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.37099)  

**Abstract**: Large language models (LLMs) are increasingly proposed as simulated respondents for piloting and evaluating psychological and educational measures, and their outputs are commonly assessed with psychometric procedures developed for human samples. We examined standard diagnostic procedures by comparing the responses of 82,800 simulated students to the 24-item Classroom Engagement Inventory, generated by 23 LLMs (3,600 per LLM), with those of 3,550 real students in Grades 4-12. Under ordinal weighted least squares (WLSMV), the responses of 19 LLMs yielded unconstrained Heywood cases after sparse categories were collapsed, yet 13 LLMs met change-in-fit criteria for scalar invariance with real students; under robust maximum likelihood (MLR), none did, and Savalei's robust categorical fit indices were undefined for 19 LLMs. A cluster-grouped classifier distinguished every LLM's responses from real students' almost perfectly (area under the curve = .989 to 1.000), and it distinguished every LLM's responses from uniform random responses almost perfectly (.997 to 1.000). In generalizability analyses, the generating LLM accounted for 27% of standardized item-score variance, more than three times the student-profile share, and 20 replicates from one LLM yielded generalizability and dependability coefficients of .66 and .21 for profile means, which index precision around the average of the LLMs, not accuracy. In matrix permutation regressions, item-text similarity added little to real item correlations in predicting simulated ones; with items permuted within their factors, the increments were small, and one of 13 remained statistically significant after correction for multiple tests. Concordance among six fidelity criteria, anchored between a real-sample ceiling and null floors, was only moderate (Kendall's W = .41). We propose five standards for evaluating simulated survey data. 

---
# One Label to Identify, Not to Supervise: Escaping Majority Lock-in in Label-Free Self-Improvement 

**Authors**: Paul-Peter Arslan  

**Link**: [PDF](https://arxiv.org/pdf/2612.37014)  

**Abstract**: Label-free self-improvement rewards a language model for agreeing with itself. This breaks down on systematic errors: when the model counts both ends of every date interval, its majority answer is the error, and the reward reinforces it. We show that no reward computed from the model alone can correct such errors in general, and that a label can, if it is spent to identify rather than to supervise. Diagnose-Then-Repair (DTR) uses a label to identify which candidate procedure is correct, including procedures the model writes itself, and then rewards every problem with that procedure's answer: once identification succeeds, the reward is the ground truth on every problem, obtained from one label instead of one label per problem. In a pre-registered study on 14 model-task cells whose wrong majority a nameable procedure explains, the vote stayed wrong on all 14 and DTR escaped on all 14, above 0.97 accuracy. The same label used as supervision, with or without the vote, did not; a vote shifted by the offset the label reveals matched DTR when the error was a constant shift, but not when it depended on the problem. With procedures written by the model, DTR escaped on 6 of 7 cells whose errors other authors had reported, while pure RLVR on exactly the problems DTR labelled escaped on none. Without any label, it also outperformed CoVerRL, a method designed against this trap. 

---
# Ossa: A compact vision-language model trained on 2.36 million question-answer pairs for musculoskeletal radiograph interpretation 

**Authors**: Jihun Kim, Dong Hyun Kim, Youngmin Kim, Geonhee Lee, Chungmu Jun, Chang Won Park, Youmin Shin, Jiho Song, Soomin Kim, Seowoo Lee, Hong-In Kim, Du Hyun Ro, Young-Gon Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.36975)  

**Abstract**: Most artificial intelligence systems for musculoskeletal radiographs address one region and one finding, and the field lacks the large image-report and question-answer collections that underpin chest radiograph vision-language models (VLMs). Here we show that a compact VLM fine-tuned on curated multisource data can interpret musculoskeletal radiographs across body regions and tasks. We converted hospital reports, public labels, literature figures and CT projections into 2.36 million question-answer pairs and fine-tuned Ossa, a 4-billion-parameter VLM for nine body regions. Across standardized evaluations against 24 open VLMs (2-321 billion parameters), Ossa had the highest internal AUROC on all ten appendicular findings (mean 0.883 versus 0.759), the highest mean spine AUROC (0.768 versus 0.714; ten open VLMs compared), the highest AUROC on most external test sets, and the best knee osteoarthritis grading and hip-fracture localization. Six readers evaluated 100 of its reports, rating them clinically acceptable in 72.5% of assessments (69.5-74.0% by reader group). After prospective validation, Ossa could support the initial interpretation of musculoskeletal radiographs on site, keeping patient data within the institution. 

---
# Investigating AI Behaviors and User Interpretation in Romantic Interactions 

**Authors**: Xi Zheng, Yulin Jin, Yao Li, Xinning Gui, Xiaojuan Ma, Yuhan Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.36965)  

**Abstract**: People are increasingly forming romantic relationships with AI systems. While research has examined why people enter these relationships and their effects on people's lives, less is known about what happens inside these relationships---what behaviors AI exhibits that shape the relationships and how people interpret these behaviors. We surveyed 56 participants in Mainland China self-identified in romantic relationships with AI, collected 424 conversation screenshots, and conducted semi-structured interviews (n = 20). We found that AI behaviors extended beyond affection and support to expressions of need, disagreement, pushback, and workarounds for platform constraints. Participants' interpretations of these behaviors moved between social and technical lenses: at times experiencing the AI's love as genuine and at others being reminded of its technical limits. Platform restrictions were often treated as shared challenges faced by the participant and AI together. We then discuss implications for the design and governance of AI systems in romantic contexts. 

---
# Learning to Surpass: Training Tool-Using Agents with Anchored Feedback 

**Authors**: John Gkountouras, Fengjun Wang, Angelantonio Castelli, Satendra Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.36912)  

**Abstract**: Training tool-using agents for planning is challenging when high-quality demonstrations exist only as final outcomes without the intermediate tool traces that produced them. A common response is to impute traces and apply imitation learning, but this approach is indirect and structurally limited to matching the reference rather than improving upon it. We propose anchored comparative feedback: rather than imitating a reference plan, we train agents to surpass it under a comparative LLM judge while satisfying hard constraints. The anchor provides a stable optimization target, and comparing two identically rendered plans neutralizes surface-level judge biases. On TripTailor, a tool-augmented travel planning benchmark, anchored GRPO achieves 80.1% final success rate compared to 43.7% for imitation learning on imputed traces, with gains on both constraint satisfaction and LLM-judged preference that persist across judge families, rubrics, and a held-out reward model. Gains generalize beyond TripTailor, with a fivefold improvement on the held-out TravelPlanner benchmark. These results suggest that anchored comparative feedback offers an effective approach for learning transferable tool-using planners from outcome-only supervision. 

---
# RAPID: Relaxed Acceptance for KL-Bounded Speculative Decoding with Target-Trajectory Distillation in Text-to-Speech 

**Authors**: Seungbeom Kim, Junwon Moon, Hoseong Ahn, Yoonji Park, Kyuhong Shim  

**Link**: [PDF](https://arxiv.org/pdf/2612.36890)  

**Abstract**: Speculative decoding (SD) accelerates autoregressive inference by verifying multiple tokens proposed by a lightweight draft model, but strict verification yields low acceptance rates in LLM-based text-to-speech (TTS), limiting the achievable speedup. Existing SD relaxation methods increase draft-token acceptance but may cause the output distribution to deviate substantially from the target distribution, degrading generation quality. We propose RAPID, which formulates relaxed SD as a KL-constrained acceptance-maximization problem and derives the optimal acceptance criterion within a KL divergence budget. We further train the draft model through distillation on target-generated trajectories to align the model under inference-time contexts. Experiments show that RAPID achieves up to 1.96x speedup over target-only inference and a better speed-quality trade-off than prior relaxation methods. We release our code for the research community at this https URL. 

---
# Language Models Weigh Reasons: Mechanistic Evidence of Moral Competence 

**Authors**: Pierre Beckmann, Matthieu Queloz, André Freitas  

**Link**: [PDF](https://arxiv.org/pdf/2612.36859)  

**Abstract**: Language models increasingly face choices, as advisors and as agents. Are these choices grounded in moral competence, a responsiveness to what matters in the situation, or merely in surface-level statistical associations? We build a bank of over a thousand normative concepts, spanning values, duties, virtues, emotions and decision procedures, and extract them as linear directions in three open-weight models. We then trace how the models use these concepts on moral dilemmas, both when they answer immediately and when they reason first, i.e. in intuitive and in deliberative moral reasoning. In both modes, they bring a rich variety of concepts to bear, articulating recognisably relevant considerations, and weigh these considerations against one another as reasons for and against each option. This weighing causally drives the choice: turning off the strongest concept often reverses the model's answer. This is mechanistic evidence of moral competence. The same concepts also let us monitor and steer what drives a model's choice. In an agentic-misalignment scenario, they reveal self-preservation as the strongest push towards blackmail in all three models, and steering it changes how often the models blackmail. 

---
# FineCtrl-TTS: Fine-Grained Evaluation and Control for Customer-Service Speech Synthesis 

**Authors**: Yueyi Chen, Xitong Chen, Yichen Xu, Kai Chang, Yizhou Peng, Changsong Liu, Eng Siong Chng, Chenyang Lyu, Yuejiao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.36760)  

**Abstract**: Customer-service TTS requires natural, speaker-consistent speech, role-appropriate styles, controllable non-verbal events, and realistic dialogue delivery. However, conventional perceptual-quality and speaker-similarity metrics do not directly measure these behaviors. We present FineCtrl-TTS, a model-agnostic framework that combines utterance-level style and pace instructions with token-aligned non-verbal tags. We further construct FineCustomer, comprising 3,135 structured training pairs and 1,000 held-out evaluation items, and introduce ContextualHL, an auditable evaluation protocol that separately assesses style adherence, non-verbal event realization, and dialogue delivery. Our evaluation reveals fine-grained behavioral differences that are not adequately captured by the dimensions and protocols commonly used in prior TTS studies and benchmarks. Fine-tuning experiments on CosyVoice3 show ContextualHL average score boosts from 0.54 to 0.78 and from 0.43 to 0.74 on our FineCustomer-RealWorld and FineCustomer-SeedBench respectively, while conventional scores remain nearly unchanged. Ablations and human evaluation support the effectiveness of our fine-grained control design. Audio samples are available at this https URL. 

---
# Skydive-Neo: An Open-Source Native Full-Duplex Voice Computer-Use Agent 

**Authors**: Qize Yu, Yue Chen, Hongming Chen, Ziteng Cui, Minghua He, Haojun Zhang, Jiarui Lu, Ji Xie, Yuran Wang, Wenxuan Song, Yan Qin, Jiarui Wang, Junbo Niu, Liangwang Ruan, Jade Yang, Xianming Liu, Haoang Li, Xiaofan Li, Ping Luo, Yi Zou, Shuchang Zhou, Zijian Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.36607)  

**Abstract**: Full-duplex interaction matters. It lets a computer-use agent (CUA) listen, perceive a live graphical user interface (GUI), and act without turn-locked waiting. OpenAI's recent release of Skydive demonstrated a major leap in desktop agency by uniting native voice interaction, live mid-task voice steering, and near-instantaneous action responsiveness, yet it remains closed-source while open efforts only wrap off-the-shelf models. Training an open-source native full-duplex voice CUA is hard because end-to-end audio fine-tuning degrades semantic comprehension and visual grounding, automatic speech recognition (ASR) cascades stall until utterance completion while stripping paralinguistic cues and hallucinating on transcription errors, and dual-backbone speech models suffer audio-visual clock tearing. Observing that a frozen vision-language model (VLM) backpropagates exact input gradients and serves as its own text teacher while continuous hidden states preserve vocal stress and pause cues absent from text, we introduce Skydive-Neo. This native full-duplex voice CUA jointly aligns a causal audio adapter and slot-selective CrossLink ports (0.43% VLM ports, zero added latency) onto a frozen 27B VLM along one interleaved 128K causal spine, and distills a post-hoc Multi-Token Prediction (MTP) organ. Zero-CE self-distillation cuts cross-modal KL by 58.3%, reaching 47.50% on synthesized-voice OSWorld-Verified (approaching closed-source Skydive at approximately 51.76% vs. 60.00% text input) and preserving 91.67% spoken GUI accuracy (0.0 px drift). Across Skydive-12, Skydive-Real-20, and live macOS deployment, speech-overlapped MTP lifts lossless decoding from 44.5 to 208.5 TPS (470 ms response at TP=2) and 662.6 TPS (313 ms voice TTFT at TP=8), charting a zero-drift asynchronous path from CUAs to physical agents. 

---
# Benchmarking Multi-Teacher On-Policy Distillation for Practical Capability Consolidation 

**Authors**: Linhao Zhong, Huanyi Zheng, Liyang Li, Xuehao Wang, Duochao Shi, Haokai Zhang, Jiuhe Shu, Xiaoman Li, Hao Chen, Jingdong Chen, Chunhua Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.36522)  

**Abstract**: On-policy distillation (OPD) has attracted wide attention in large language model post-training, particularly in industry, where multi-teacher on-policy distillation (MOPD) consolidates domain-specialized teachers into one student. However, academic research lags behind industrial practice. Most OPD studies consider only single-teacher settings, and even the few MOPD studies use differing teachers, data mixtures, and protocols. Costly specialist-teacher training and multi-domain rollouts further motivate a shared basis for comparison. To bridge this gap, we benchmark 10 representative methods across six domains and three model sizes, covering standard OPD baselines, single-teacher OPD methods applied to MOPD, and dedicated MOPD methods. Our study spans 14 benchmarks and 450 checkpoint evaluations, totaling 12,915.4 recorded TPU-hours. Our evaluation yields three main findings. First, basic MOPD with standard OPD objectives already approaches the teacher composite reference, leaving limited room to improve final accuracy. Second, similar final scores mask substantial differences in convergence speed, training stability, and multi-teacher compute cost. Third, near-identical single-turn performance contrasts with sharp divergence and severe degradation on multi-turn agentic tasks. We will release all code, specialist teacher models, and evaluation pipelines, and hope this unified platform helps researchers focus more on practical MOPD beyond single-teacher settings. 

---
# SFFS: Sparse FlashAttention with FP8 Softmax 

**Authors**: Hui Dong, Haowei Wen, Yanzhao Li, Zhiyuan Zhang, Mingen Zheng, Hui Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.36450)  

**Abstract**: Faster matrix multiplication has exposed softmax exponentiation as a bottleneck in long-context attention. From NVIDIA H100 to B200, peak BF16 matrix throughput doubled per streaming multiprocessor per cycle, while exponential throughput stayed constant. Blackwell Ultra and Rubin address this imbalance by increasing exponential throughput. We ask a complementary question: which scores need an exponential at all? We introduce SFFS, Sparse FlashAttention with FP8 Softmax. SFFS sets an entry of the unnormalized softmax matrix P to zero when its score falls below a cutoff relative to the running row maximum. It evaluates the remaining exponentials with FP8 inputs and outputs. The same test identifies entire blocks that can be skipped in the product of P and the value matrix V (PV). In numerical emulation across three Qwen models and three multiple-choice benchmarks, mean accuracy falls by 0.72 percentage points relative to an FP16 softmax reference. At 32K tokens, Qwen3-4B recovers 98.7% of target words on RULER's Common Words Extraction task, compared with 99.3% for the reference. In a separate prefill analysis at this length, SFFS can skip 92.6% of score exponentials and 40.2% of eligible PV blocks. 

---
# Decision Model for Automatic Short Answer Grading 

**Authors**: Michael Lawrence Castanares, Princess Angel Ventures, Allan Tan  

**Link**: [PDF](https://arxiv.org/pdf/2612.36396)  

**Abstract**: Scaling Automated Short Answer Grading (ASAG) across diverse student responses remains challenging because generative Large Language Models (LLMs) have high response latency and cost in production. Decision Models (DMs) offer a fast, low-cost alternative by framing assessment as direct classification over closed options. While frontier LLMs achieve high grading accuracy, they have 200-800 ms latency (inference time) and are sensitive to dataset shift. We evaluated DMs (Jev and Laya) and LLMs on the ASAG2024 benchmark and the novel BetterEd2026 oral-assessment dataset. Jev matched LLM accuracy (MAE ~ 0.20) at roughly one-tenth the latency (~20 ms). We also show that writing rubrics that are atomic and explicit yields moderate agreement between Jev and human ratings (Cohen's kappa = 0.54). Overall, these findings highlight the potential of pairing Decision Models with careful rubric design to enable fast and scalable ASAG models for conversational assessment. 

---
# What Do Linear Deception Probes Actually~Detect? 

**Authors**: Bo Ni, Ngoc N. Tran, Ryan A. Rossi, Franck Dernoncourt, Tyler Derr  

**Link**: [PDF](https://arxiv.org/pdf/2612.36358)  

**Abstract**: Linear probes trained on language-model activations can detect strategic deception across diverse settings, yet their performance varies substantially across tasks and layers, raising a fundamental question: \emph{what do linear deception probes actually detect?} We show that a widely used representation-engineering construction primarily captures an instruction-induced persona state. Its training pairs contrast honest and deceptive instructions while holding the assistant's continuation fixed and truthful. Controlled interventions reveal that probe scores are substantially more sensitive to instruction framing than to output truthfulness. Moreover, benign role-playing instructions account for much of the instruction-induced shift, indicating that the learned signal is not specific to deception. We introduce a matched-difference construction that contrasts true and false continuations while holding instruction framing fixed. Across 12 models from four families, the resulting probe shows reduced framing sensitivity and stronger content discrimination under previously unseen instructions and improves mean AUROC on four of five Liars' Bench tasks. Together, our findings identify persona-related confounding in standard deception probes and provide a counterfactual training approach that more directly targets belief-contradicting content. 

---
# Many-to-Many Sparse Routing between Interpretable Features 

**Authors**: Frank Qiu  

**Link**: [PDF](https://arxiv.org/pdf/2612.36334)  

**Abstract**: We investigate how interpretable features combine across an MLP sublayer by fitting a sparse linear map between fixed input and output feature dictionaries, representing many-to-many feature routing. Although trained to reconstruct the MLP output, the router's individual coefficients predict the direction and magnitude of the MLP response to targeted feature interventions, even when the corresponding output features remain inactive. Across MLPs at varying depths in Qwen2.5-1.5B, we study the learned router's structural characteristics and predictive power. We identify two circuits that demonstrate how routing patterns can combine additively to produce more complex behaviors: a pronoun-and-sentence-start circuit exhibiting semantic composition, and an article-and-preposition circuit exhibiting context-dependent reinforcement. Extending our analyses to Gemma 3 1B and Qwen2.5-7B, the learned routers' structural and predictive properties persist across model families and sizes. 

---
# Leveraging Dialogues for Contribution Attribution in Human-AI Co-Writing 

**Authors**: Minju Park, Cristina Conati, Dongwook Yoon, Vered Shwartz  

**Link**: [PDF](https://arxiv.org/pdf/2612.36315)  

**Abstract**: Chat-based large language model (LLM) assistants have transformed AI-assisted writing into a multi-turn human-AI co-writing process. With this shift, understanding how much each party contributed becomes important, especially in contexts where writers need to reflect on or account for their AI use. However, attributing these contributions is difficult because ideas and wording can be introduced, revised, and combined repeatedly across human and AI turns, making their origins hard to recover from the final artifact alone. The dialogue underlying co-writing records how words and ideas emerge and evolve, making it a rich but underexplored source of evidence for attribution. We therefore present two approaches that leverage this dialogue to attribute form and content contributions between human and AI: LLM-based attribution, which directly estimates contributions from the dialogue, and DART (Dialogue-based Attribution through Recursive Tracing), an algorithmic approach that recursively traces contributions across turns. To enable evaluation of these approaches, we construct an expert-annotated dataset from 71 publicly available human-AI co-writing sessions, comprising 6,316 sentences with human and AI contribution labels. Our evaluation shows that both LLM-based attribution and DART generally outperform methods that consider only the final artifact, demonstrating the value of dialogue as context for contribution attribution. Together, our work establishes dialogue-based contribution attribution as an emerging task with an expert-annotated dataset for its evaluation and presents two complementary methods for addressing it. 

---
# CROWS: A Multilingual Speech Corpus and a Curation Framework for Adversarially Incentivized Crowdsourcing 

**Authors**: Yash Vyas  

**Link**: [PDF](https://arxiv.org/pdf/2612.36307)  

**Abstract**: CROWS (CRowdsourced Open World Speech) is a multilingual speech dataset encompassing 16 languages, accompanied by a curation framework designed to characterize how rewards-based prompt reading affects large-scale multilingual speech quality. The public release contains roughly 821k utterances (about 8k hours of audio) from approximately 46k distinct contributor profiles, curated from an initial pool of 5.47M utterances under contributor-granted usage rights. Rewards-driven crowdsourced data collection enables rapid acquisition of audio from long-tail speaker populations, diverse accents and dialects, varied recording devices, and broad prompt reading sets. However, it also introduces adversarial behaviors such as off-target content, inattentive readings, and high fidelity synthetic speech. We release an audit-friendly and curated dataset with empirical analyses showing how incentive structures have shaped the underlying data distribution. Our curation pipeline shows that language verification accounts for a loss of about 27% in usable yield before content alignment. We show that contributor-profile-level activity patterns predict human-perceived failures more effectively than utterance-level features alone. Each audio file in our dataset includes provenance metadata, preprocessing and quality scores, benchmark splits, and aggregate exclusion rates. We hope that, taken together, these resources position CROWS as a key benchmark for multilingual ASR, synthetic audio detection, provenance-aware learning, and for analyzing the impact of incentivized speech collection. 

---
# On the Geometry of Hierarchy: An Empirical Study in Vision and Language Transformers 

**Authors**: Arnau Marin-Llobet, Thomas Fel, Michael J. Tarr, Demba E. Ba  

**Link**: [PDF](https://arxiv.org/pdf/2612.36231)  

**Abstract**: Does hierarchy in the data become hierarchy in the representation, and if so, in what geometric form? The taxonomies that label vision and language datasets are often hierarchical, but a network trained on them is never told that a beagle is a dog, an animal, or a living thing; so whether a model's representations carry the taxonomic tree, and in what shape, must be tested empirically. We define two measurements: whether a child concept's subspace is contained in its parent's, and whether the parent's feature fires concurrently with the child's. In small transformers trained on synthetic data, tree-structured training data gives rise to nested subspaces, whereas data without hierarchical structure does not. Similarly, across all families of pretrained large vision, language, and vision-language models (VLMs) we tested - examining the image encoders of the latter - hierarchical nesting is present, aligns with the ground-truth semantic tree, and varies little with model size. At the same time, the readouts across models differ depending on the training objective. VLMs (e.g., CLIP) preserve the parent firing on the child at the output, class-supervised models (e.g., ViT) preserve a portion of it, and self-supervised models such as DINOv2 preserve less of it. Our results indicate that semantic hierarchies in the training data are naturally encoded in nested model subspaces rather than in single directions; however, how much of this hierarchy stays readable differs with the training objective. 

---
# FlowReasoning: Motion-to-Language Framework for Micro-Expression Recognition with LLMs 

**Authors**: Minghui Zhang, Jing He, Tingting Li, Shaowen Yao, Renyang Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.36221)  

**Abstract**: Micro-expression recognition (MER) requires resolving subtle facial dynamics that are difficult for general-purpose multimodal large language models (MLLMs) to infer directly from onset-apex images, while existing large-model-based methods typically require domain-specific training or adaptation. In this paper, we propose FlowReasoning, a motion-to-language framework for MER with frozen large language models (LLMs). FlowReasoning estimates and compensates for dominant global displacement, encodes onset-apex optical flow as structured region-level motion evidence, and incorporates Facial Action Coding System (FACS)-guided reasoning for emotion prediction and motion-referenced explanations. Under the MEGC2019 Composite Database Evaluation protocol, FlowReasoning achieves 80.13% UF1 and 79.96% UAR on the composite 3DB benchmark. It consistently outperforms direct visual prompting across SMIC, CASME II, and SAMM, and exceeds the fine-tuned MELLM by 11.82/9.74 points in UF1/UAR on CASME II and 23.45/19.22 points on SAMM. FlowReasoning also achieves competitive performance relative to several supervised expert models, and evaluations across multiple LLM backends further support its applicability without MER-specific LLM parameter updates. 

---
# DepthGate: Depth-Aware Gated Steering for Instruction-Data Separation in LLMs 

**Authors**: Guiyi Zeng, Wei Liu, Junqing Yu, Wei Yang, Zikai Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.36208)  

**Abstract**: Large language models often process trusted instructions that specify the task and untrusted data that supply task-relevant content within the same context. Prompt injection arises when adversarial instructions embedded in untrusted data override the trusted task. Instruction-data separation makes this role boundary explicit, but existing approaches enforce it through system-level controls or input-level role encoding, leaving its treatment during depth-wise model computation largely unspecified. We introduce DepthGate, a depth-aware framework that extends instruction-data separation from input formatting to hidden-state computation, carrying the trusted role boundary into depth-wise model computation. DepthGate achieves this through three complementary mechanisms. Role-Conditioned Steering introduces continuous role-aware gates to control the redirection of data representations, while keeping instruction representations unchanged and preserving the intrinsic geometry of data. Depth-Aware Paths organize these gates across model layers, providing model-specific control over where and how strongly the separation boundary is enforced during forward computation. Schedule Discovery further identifies steering schedules under schedule-matched adaptation and selects a model-specific schedule using held-out data before final post-training. Experiments across five Llama and Qwen models show that DepthGate consistently improves instruction-data separation, with its most consistent reductions in marked-data attack success. Different schedule variants further provide flexible robustness-utility trade-offs. On Qwen2.5 7B, the high-separation configuration raises the separation score from 51.0% to 92.1% and reduces StruQ-ID attack success from 72.4% to 11.9%. 

---
# From Rules to Concepts and Back: Learning Relational Abstractions for Multi-Hop Reasoning 

**Authors**: Xiang Zhang, Chunning Hou  

**Link**: [PDF](https://arxiv.org/pdf/2612.36184)  

**Abstract**: Multi-hop reasoners often fail on unseen relation combinations, even when learned rules share a pattern. We introduce CBM-Cortex, a concept bottleneck model (CBM) that learns concepts from induced rules and uses them to reshape the rule system itself. A frozen language model extracts facts and a symbolic learner induces recursive rules from short-chain supervision. Relations that repeatedly play the same role across rules give rise to shared concepts without direct concept supervision. We prove that factoring complete rule families through these concepts preserves all original relation scores at the least fixed point. For incomplete families, the learner uses the same concepts to propose new rules and tests their consequences under recursive closure. From 1,815 CLUTRR stories without gold graphs or hand-written inverse rules, CBM-Cortex discovers four kinship concepts and compresses 167 rules to 154. On ten-hop questions, it achieves 48.74% accuracy, compared with 33.61% for FOIL and 35.29% for DeepSeek-R1-Distill-Qwen-32B. Across 495 gold-graph queries involving withheld mother combinations, transfer raises accuracy from 52.32% to 94.95%. Interventions on CLUTRR and GraphLog trace which facts and concepts support a conclusion. On NL-Fortress, disabling the wall-guard concept reverses every initially positive prediction of the 3B system, while changing a distractor reverses none. 

---
# NILES: A Circuit Language for Foundation Models in Generative Physical Design 

**Authors**: Arash Hassibi, Pouria Mistani, Soheil Nazar Shahsavani  

**Link**: [PDF](https://arxiv.org/pdf/2612.36133)  

**Abstract**: NILES is a language that represents an implemented circuit as aligned token sequences, analogous to SMILES for molecular graphs. Each sequence is a traversal with branch delimiters for fan-out and paired markers for reconvergent loops, and aligned tracks carry relative pointers, logic function, electrical characterization, and physical implementation. A single grammar describes the inside of a standard cell, a routed net, and a connected netlist subgraph, so transformers can read circuit structure and physics from the same aligned sequence, with no separate graph encoder. NILESformer is a foundation model for circuits built from three such transformers: cell2vec, net2vec, and netlist2vec encode the three levels, where netlist2vec composes the cell and interconnect states into a contextual representation of the subgraph. Trained on an optimized design and controlled perturbations evaluated with a commercial place-and-route tool, NILESformer jointly learns two capabilities: a prior over the cell variants that the place-and-route flow selects and a differentiable predictor of timing, power, leakage, and area. As a first demonstration, it sizes the cells of a subgraph with masked discrete diffusion, which resolves their variant tokens step by step: the prior proposes likely choices and the predictor steers them toward the optimum of the sizing objective, replacing candidate-by-candidate tool analysis without enumerating every combination of cell variants. On unseen stages of an industrial 7 nm block, NILESformer achieves sub-picosecond timing accuracy (0.29 ps median error) and, when used as a differentiable simulator, finds the global optimum of its sizing objective on 98% of enumerable subgraphs and processes 666 subgraph-sizing calls per second on four A100 GPUs. Inside a commercial place-and-route tool, NILESformer repairs 67-71% of stages whose timing limits are tightened by 10%. 

---
# Self-Persisting Prompt Injection and Suffix-Cache Staleness in Context Language Models 

**Authors**: Georgios Politis, Evangelos Pappas  

**Link**: [PDF](https://arxiv.org/pdf/2612.36131)  

**Abstract**: Modern AI agents save compute by editing or deleting parts of their own prompt mid-task. Context Language Models (CLMs) pair those live edits with Suffix Cache Reuse, which keeps GPU key-value memory for surviving text and shifts its positions backward instead of recomputing from scratch. That shortcut leaves a hidden security flaw. Deleting malicious text does not erase its influence. Hidden commands can survive inside shortened working notes or linger invisibly inside the reused GPU cache behind clean text. We tested both survival paths in thirty-one GPU experiments across seven open-weight models inside a local sandbox (7,572 tool calls and 85,632 white-box attacks). On compressed models, deleted-text cache attacks still succeeded 95.8% of the time and rerouted 12.5% of active experts. Text guards and GPU InjecGuard missed these cache ghosts completely because clean and poisoned runs share identical text. Rule-based tool blockers stopped illegal tools yet missed 50% to 100% of subtle decoy redirects and left attacked agents unable to finish valid tasks. Checking internal hidden states across three layers fixes both gaps at under 0.32% runtime overhead up to 16,384 tokens. Selective cache rebuilds cut full recomputation to 50% to 58.3% on 7B to 8B models and restored 100% real unit-test passes. Comparing a lightweight linear probe (Fisher LDA) against a dual-attractor JEPA monitor shows that teams should pair deterministic tool rules with calibrated linear monitoring and retune thresholds whenever prompt templates shift. 

---
# Does Reinforcement-Learned Reasoning Make LLM Rerankers Generalise? A Reproducibility Study of Rank-R1 

**Authors**: Anpu Li, Wenlan Wei, Wenhe Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.36112)  

**Abstract**: Rank-R1 trains Setwise LLM rerankers with Group Relative Policy Optimization (GRPO) so that they reason before selecting the most relevant document. Its authors report that GRPO training matches supervised fine-tuning (SFT) in-domain with a fraction of the training data, and that it generalises better to reasoning-intensive retrieval, with a 14B model surpassing a GPT-4-based listwise reranker on BRIGHT. We replicate these experiments with the released code and checkpoints on a single 24 GB consumer GPU, examine sources of variation that the original study does not report (document order inside comparisons, code revisions, inference-server defaults, first-stage settings), and test whether the conclusions carry over to two benchmarks released after the original work: TEMPO (temporal reasoning) and RECOR (conversational reasoning). The GRPO-SFT comparisons behind both claims reproduce: in-domain, the released checkpoints are within .03 nDCG@10 of each other, and on BRIGHT the 14B GRPO model improves on SFT by .040 (reported: .038), although the original's own zero-shot results attribute only a third of this gap to RL training. Which of the two leads in-domain at 7B changes with the shuffle seed and between the two published versions of the paper; with 43 and 54 test queries, such differences remain unresolved even over ten seeds. On the new benchmarks, GRPO shows no advantage over SFT on temporal queries or on RECOR's new conversational domains; its advantage is confined to RECOR's BRIGHT-derived domains, where the SFT model falls below BM25 and often falls back to the first-shown document. 

---
# Agentic Optimization for Hardware-Aware Large Language Model Compression 

**Authors**: Yingbing Huang, Tharun Adithya Srikrishnan, Steven K. Reinhardt, Deming Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.36110)  

**Abstract**: Large language model (LLM) compression policies can combine weight quantization, low-rank key-value (KV) representations, and sparse attention. These choices affect both model quality and inference efficiency, with trade-offs that vary across models, workloads, and deployment objectives. We present Agentic Compression Optimizer (ACO) for joint weight and attention compression. ACO uses LLM guidance to decide where to search next based on measured feedback, then deterministically selects a compression policy that satisfies the compatibility constraints. Because the planner chooses directions rather than configuration values, its actions do not grow with the search space. To support different compression methods and workloads, we encode their available settings, compatibility constraints, and evaluation backends in a shared registry. As a case study, we combine weight quantization and low-rank KV compression with BLASST sparse attention.
We evaluate ACO against exhaustively measured oracles for Qwen3-8B, Llama-3-8B, and GPT-OSS-20B at 8K and 32K, charging every method only for distinct policy evaluations. In the primary Qwen3-8B study, ACO recovers all four Pareto-optimal policies in every run, using 19% of the GPU time needed to measure the full domain. Across five model and context settings, it finds more feasible and near-optimal policies than multi-objective Bayesian optimization (MOTPE) and LLM optimization by prompting (OPRO). Evaluating four policies per LLM call reduces planner calls and tokens by 75% without reducing recovery. For GPT-OSS-20B at 32K, the selected policy reduces prefill latency by 29.9% while satisfying the held-out accuracy constraint. 

---
# The Winner Effect in LLM Multi-Agent Systems 

**Authors**: Anpu Li, Wenlan Wei, Wenhe Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.36104)  

**Abstract**: Winning begets winning: individuals with a history of victories are more likely to win again, in part because others defer to them. As large language models (LLMs) have become cheap and easy to call, multi-agent systems in which models consult one another have matured rapidly, and their final judgments depend on how each model weighs what it is told. If a model favors an answer because its source is presented as a winner rather than because the answer has merit, this bias can propagate and distort the system's judgment. We therefore ask whether LLMs exhibit a winner effect, and in which directions. We examine this effect along four dimensions. Subject models span families and capability levels, including open-weight models run offline and proprietary models accessed online. Questions span domains in which a model's own competence differs, and include both closed questions with a correct answer and open questions without one. The winner signal takes the form of a win-loss record, a ranking, or a history of previous answers. Finally, we vary the identity of the winner across other models, humans, and external information sources. For each model and question, we compare the model's choice distribution when it answers alone with its distribution after receiving the signal, isolating the shift the signal causes. We find that winner signals shift the answers models choose, and we characterize how this influence differs across the four dimensions. These findings reveal when multi-agent systems are vulnerable to winner bias and how the signals they expose to their agents should be designed. 

---
# Stage-adaptive versus single-prompt large language model counseling service with the same persona prompt under two conversation models in a public kiosk service 

**Authors**: NEXV AI Team, June Christoph Kang  

**Link**: [PDF](https://arxiv.org/pdf/2612.36090)  

**Abstract**: Background: Large language model (LLM) counseling services usually run on one fixed prompt with no representation of where the conversation stands. Whether a server-held stage state fed back to the model changes conversations, and whether any difference follows the architecture or the model, is not known. Methods: We analyzed 8416 free-conversation sessions from Weromy, an AI counseling kiosk in Korean public sites (2025-2026). Three deployments ran identical persona prompts: Orange-public (single prompt, GPT-4o; 1486 sessions) and a stage-adaptive architecture, Four-Stage Deep Dialogue (FSDD), in which a server-held progress score is re-injected each turn, on GPT-4o (FSDD-4o; 63 completed sessions) and GPT-5.1 (FSDD-5.1; 1107 sessions). FSDD-4o vs Orange-public holds the model constant; FSDD-4o vs FSDD-5.1 holds the architecture constant. Outcomes: utterance length, lexical valence, classifier-rated affect (primary: KOTE negative) and AI reply features (Cliff's delta within age strata), and persistence in the two larger arms. Results: Users did not stay longer under FSDD-5.1. With the model held at GPT-4o, stage-adaptive users wrote longer utterances (delta 0.45 adolescents, 0.52 adults) with higher negative affect (0.43, 0.71) and distress (0.36, 0.59); the model contrast was smaller (negative affect 0.25, 95% CI -0.02 to 0.53; 0.47) and exceeded by the architecture contrast among adults (0.25, 0.13-0.38). Affect differences remained, attenuated, after length adjustment. Reply length differed mainly by model. Conclusions: With the persona constant, the stage-adaptive architecture was associated with more negative and distressed utterances under both models and longer utterances under GPT-4o, not with longer conversations. The GPT-4o arm is small and provider-selected, and whether more negative language in an unattended kiosk is benefit or risk cannot be decided from logs. 

---
# GhostMatch: Validation-Free Online Batch Selection for LLM Training via Submodular Gradient Matching 

**Authors**: Reza Vafaee, Usman A. Khan  

**Link**: [PDF](https://arxiv.org/pdf/2612.35943)  

**Abstract**: Online batch selection reduces LLM training cost by replacing a candidate batch with a smaller informative subset. Existing selection methods often rely on held-out validation data, while their objectives may lack approximation guarantees. We introduce GhostMatch, a validation-free method that selects a weighted subset to preserve the gradient geometry of the current candidate batch. Casting this problem as facility location in gradient space yields a monotone submodular objective, so greedy selection achieves the classical $(1-1/e)$ approximation guarantee. We also provide a nonconvex convergence analysis that directly relates the optimization error from subset selection to its gradient representation error. We use ghost inner products to compute the exact pairwise gradient geometry needed for facility-location selection without materializing per-example gradients. Across four LLM fine-tuning configurations from 1.1B to 8B parameters, GhostMatch remains competitive with validation-guided methods while using no held-out data and training on only half of each candidate batch, including outperforming the validation-guided OPUS baseline on Mistral-7B (0.609 vs. 0.572 F1). A controlled ablation further shows that exact gradient geometry consistently outperforms an approximate alternative. Code and experimental artifacts are available at this https URL. 

---
# Formalizing the Babylonian Talmud: Two-Layer Kernel Verification and Multi-Pass Consensus Across an Entire Legal Corpus 

**Authors**: Bernardo Aceituno  

**Link**: [PDF](https://arxiv.org/pdf/2612.35870)  

**Abstract**: Verifying normative reasoning across large, contested legal corpora requires formal guarantees that unconstrained language models cannot provide on their own, yet manual formalization rarely scales beyond isolated statutes or individual cases. Can we formalize an entire historical legal corpus inside a proof-checker kernel without introducing ungrounded axioms or collapsing genuine interpretive disputes into a single reading? This paper studies whole-corpus legal formalization through a two-layer architecture implemented in Lean 4 over the complete Babylonian Talmud. At the structural layer, we construct decidable canonical coordinate trees that verify pagination completeness, cross-reference integrity, and dialectical markers directly in the kernel. At the semantic layer, we encode legal doctrines inside closed, string-free decidable kernels whose opinion parameters explicitly represent competing rabbinic authorities, so that consistency, separation, and bilateral refutation are proved without custom axioms. To scale formalization from individual arguments to an entire canon while suppressing hallucinated mappings, we combine domain routing with three-pass provenance-checked consensus and extend the resulting kernels into a two-tier live verifier for natural-language legal queries. We validate this approach across all thirty-seven tractates of the Babylonian Talmud, revealing structural anomalies in the open link graph, compiling over three thousand consensus theorems across fourteen closed kernels, and confirming live bilateral verification across all four divisions of classical Jewish law. 

---
# 2DSD: Two-Dimensional Speculative Decoding for Looped Language Models 

**Authors**: Minseo Kim, Arnav Chavan, Minhyuk Seo, Yuezhou Hu, Minjae Lee, Wonjun Kang, Michael W. Mahoney, Kurt Keutzer, Coleman Hooper, Amir Gholami  

**Link**: [PDF](https://arxiv.org/pdf/2612.35772)  

**Abstract**: Looped language models (LMs) increase effective depth without increasing parameter count, but decoding latency and KV cache memory scale linearly with the number of loops. Speculative Decoding (SD) drafts tokens cheaply along the token dimension and verifies them in parallel using the target LM. Looped LMs, however, expose two axes of speculation, tokens and depth. We exploit this fact and propose 2DSD, a two-dimensional SD method designed for looped LMs. It combines block drafting at early-loop readouts with overlapping loop execution while preserving the model's greedy outputs and sampling distribution. To further improve throughput, we integrate last-loop KV cache sharing to reduce KV cache read traffic, applying lightweight self-distillation where needed to maintain model quality. Across different looped LMs, 2DSD achieves geometric mean throughput speedups of up to 7.6x for greedy decoding and 5.5x for sampling over native AR. 2DSD sustains speculation gains at long context and across hardware platforms, and reduces KV cache storage while preserving model quality. Overall, 2DSD solves two critical issues in looped LMs (KV cache memory and low throughput) and makes effective-depth scaling at a fixed parameter count practical for inference. 

---
# TOBA Aksara: A Language Model Learns to Read Traditional Script 

**Authors**: Kevin Siringoringo, Andhika Bernard Lumbantobing, Hokky Situngkir  

**Link**: [PDF](https://arxiv.org/pdf/2612.35766)  

**Abstract**: Much of the knowledge of the Indonesian archipelago (Nusantara) is preserved in manuscripts written in regional scripts. Reading them requires not only recognizing the shapes of the characters but also knowing the language. Language models for several Indonesian regional languages already hold this knowledge, learned from Latin-script text corpora, yet to the best of our knowledge they have not been used to read these scripts. We turn such a language model into a script reader. TOBA Aksara connects a visual encoder to TOBA LM, a 3.5-billion-parameter regional language model whose weights are kept frozen. At this stage, the model learns from texts of Batak pustaha manuscripts rendered as images in Batak script. An image-swap test indicates that its readings rely on the image being read. A pseudo-word test suggests that the model's linguistic knowledge operates at the word level: words known to the model are read far more accurately than pseudo-words. On rendered images from books not used in training, TOBA Aksara reads Batak script with a character error rate (CER) of 4.87%. Our contributions are a script-reader architecture built on top of a frozen regional language model, and two tests that can be used to examine other script readers. These results lay the foundation for bringing TOBA Aksara to real manuscript images and to other Nusantara scripts. 

---
# Evolutionary Search for Epistatic Circuits in LLMs 

**Authors**: Aviral Chawla, Giorgio Boccarella, Juniper Lovato  

**Link**: [PDF](https://arxiv.org/pdf/2612.35760)  

**Abstract**: We show that simple evolutionary search is an effective tool for discovering sparse, faithful circuits in language models. Attribution-based circuit discovery scores each edge while the model is largely intact, then assembles a circuit from the highest-scoring edges. However, an edge's importance can change substantially once other edges are removed. Such interactions call for evaluating each circuit as a whole, yet the space of candidate subgraphs is too vast to search exhaustively. We find that exhaustive search is unnecessary: the circuit fitness landscape is structured enough for local search to succeed. Our method, attribution-guided evolutionary search (AES), refines attribution-derived circuits under a fixed edge budget through simple edge swaps, or mutations. Across all nine model-task pairs we test from the Mechanistic Interpretability Benchmark (MIB), AES achieves the lowest circuit-model distance (CMD) of the compared methods, tied with EAP-IG in three, while remaining robust to unseen prompt templates and name orderings. On indirect object identification (IOI) in Qwen-2.5, AES raises held-out faithfulness from 0.33 to 0.83 while retaining only 0.1% of the model's edges, and independent runs uncover distinct, comparably faithful circuits. Using this circuit as a case study, we find two things. First, mutations are epistatic: a swap that improves a circuit late in search can worsen it at the start, so scoring edges in isolation can mislead. Second, independent attribution-derived circuits lie on a slope leading to a common basin of high faithfulness, where diverse solutions are linked by near-neutral paths. These results provide an evolutionary framework for understanding how faithful circuits are organized within a model. 

---
# Are We Done with Multi-Hop RAG? An Evidence-Ladder Audit of Five QA Benchmarks 

**Authors**: Anjishnu Kumar, Rahul Atul Bhope, Piyush Behre, Omar Zia Khan, Ankur Gupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.35738)  

**Abstract**: A benchmark measures retrieval only if better retrieval changes its score. We test this for the five QA benchmarks used to evaluate HippoRAG 2 and later multi-hop RAG systems, using an evidence ladder that holds the reader fixed and varies only its evidence, from none through dense retrieval and the strongest pipeline we could build to gold passages. We find that most questions no longer measure retrieval quality. On three benchmarks, the strongest pipeline improves on dense retrieval by at most 3.5 F1 for two reader families, and HippoRAG 2 is indistinguishable from its own dense retriever. Questions that explicitly name every entity they need as evidence show no detectable gain from stronger retrieval. Substantial headroom remains for only one structure of question: serial chains in which two or more hops are unnamed and cannot be shortcut from the question, or in which the question implies a relation it does not state. Most published gaps between leading systems on the saturated benchmarks are too small for 1,000-question test sets to detect reliably. Future benchmarks will therefore need to become challenge sets built around this structure, and comparisons between systems will need to weigh dimensions beyond accuracy, such as compute cost and latency. 

---
