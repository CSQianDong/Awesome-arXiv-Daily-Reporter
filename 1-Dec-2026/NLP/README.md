# QFrBLiMa: a Quebec French Benchmark of Regional Linguistic Markers 

**Authors**: Nasma Chaoui, Richard Khoury  

**Link**: [PDF](https://arxiv.org/pdf/2611.41884)  

**Abstract**: Recognizing regional linguistic variation is essential for developing language technologies that account for the diversity of language use. We introduce QFrBLiMa, a contrastive benchmark for evaluating the recognition of documented regional associations of linguistic markers in Quebec French and Metropolitan French. Grounded in the Grand dictionnaire terminologique, it comprises 1,205 sentence pairs covering 241 linguistic markers across 12 thematic categories. We evaluate two widely used classification strategies: zero-shot prompting of large language models (LLMs) and supervised fine-tuning of BERT-family classifiers. Our experiments involve eight LLMs and five encoders fine-tuned using a separate corpus of 938,484 labeled text samples. Under their respective evaluation protocols, Gemini achieves the highest LLM order-robust accuracy (93.53%), while CamemBERT achieves the highest encoder strict pairwise accuracy (72.45%). The two strategies exhibit complementary recognition patterns. Our analyses show that stronger preferences do not necessarily accompany higher accuracy, candidate order substantially affects several LLMs, and source-based classification transfers imperfectly to regional lexical recognition. Moreover, identifying the relevant variants does not guarantee correct regional attribution. These findings motivate dedicated contrastive evaluation of regional linguistic knowledge beyond general multilingual capabilities. The methodology can be adapted to other linguistic varieties. The benchmark, code, and experimental results are publicly available on GitHub, and the benchmark and five fine-tuned classifiers are available on Hugging Face. 

---
# Seen Is Set in Stone: Do LLM Agents Know When Not to Look? 

**Authors**: Donghua Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.41883)  

**Abstract**: Agent benchmarks assume that observation is safe: reading a record may cost time or money but never removes an option. We test whether language-model agents notice when this fails. In our testbed an agent may read records and then travel back in time once; what it has read stays true, so reading can lock the fact it needs to change. The testbed has 60 audited worlds in three families and an exact solver. DeepSeek Flash rarely reads the trap record; Claude Haiku 5.5, GPT-6 Luna, Claude Sonnet 5.5 and GPT-4o-mini read it in a quarter to three quarters of episodes and lose success. The first three play optimally without the lock, still read the records they need, and after a trap read almost always give up the locked change or attempt it saying it will fail. A one-sentence reminder in the rule removes a third to a half of their trap reads; the same reminder on every record removes most, as much as notes naming what each record locks. These models can work out what a record locks but do so reliably only when reminded at each record. No intervention helps GPT-4o-mini. The effect persists under a reworded rule. 

---
# Millie 2: Streaming a 177-Billion-Parameter Language Model on Phones at Million-Token Context 

**Authors**: Ben Krause  

**Link**: [PDF](https://arxiv.org/pdf/2611.41874)  

**Abstract**: Millie 2 runs a 177-billion-parameter language model with a million-token context on a phone with 12 GB of RAM. At that length, its compressed weights and attention data occupy 69.5 GB. On an iPhone 18 Pro, it generates 14.1 tokens/s at short context and 9.9 tokens/s when answering a question about a million-token document. Millie 2 streams model weights by predicting which experts a layer will use and favoring experts whose weights are already in RAM. We propose Residency-Biased Attention (RBA) for streaming attention data. Millie 2 uses an earlier layer's state to score a compact index of the full history, giving a bonus to blocks whose keys and values are already in RAM. The model fetches missing blocks while earlier layers compute. The destination layer then computes attention with the per-token keys and values of its selected blocks. To recover model quality, we keep the compressed weights fixed and train their shared scales under the same expert-selection constraints used on the phone. The resulting model scores close to its parent across reasoning, coding, instruction-following, and agentic benchmarks. We also evaluate browser and Android agents with model inference on the phones. These methods make it practical to run a large language model at long context on a phone even when its compressed weights and attention history together far exceed the phone's RAM. 

---
# Can Small Language Models Be Fine-Tuned to Reliably Reason about Cardinal Directions? 

**Authors**: Dimitrios Andreakis, Robert E. Blackwell, Anthony G. Cohn, Manolis Koubarakis  

**Link**: [PDF](https://arxiv.org/pdf/2611.41807)  

**Abstract**: Cohn and Blackwell (2024, 2025) found that small language models achieve substantially lower accuracy than large language models on cardinal direction reasoning tasks. This capability gap poses a substantial barrier to deploying spatially-aware autonomous agents on resource-constrained edge devices (e.g., real-time embodied robotics and local navigation agents). In this paper, we investigate whether small language models can be fine-tuned to reliably perform cardinal direction reasoning. Through a controlled, 11-part diagnostic ablation study on the benchmark of Cohn and Blackwell (2024) (hereafter referred to as the COSIT-CD benchmark), we evaluate a 1-billion-parameter model (gemma-3-1b-it) to reverse-engineer its spatial learning mechanics. We discover that text-based small language models do not possess an inherent capacity for cardinal direction reasoning; rather, their spatial deduction relies heavily on discrete syntactic pattern matching. We demonstrate that while In-Context Learning and generic spatial datasets (StepGame) fail to bridge this reasoning gap, targeted weight updates can teach the model to correctly apply conflicting spatial rules and ignore irrelevant vocabulary. Ultimately, we define the "Minimum Viable Dataset", a rigorously curated framework designed to isolate the exact syntactic thresholds required for cardinal direction reasoning. By explicitly mapping these syntactic structures, our model trained on this dataset achieves 100.00% accuracy on the COSIT-CD benchmark, demonstrating that reliable, domain-specific spatial logic can be embedded directly into highly constrained architectures. All scripts, datasets, and experimental results are publicly available at our GitHub repository (this https URL). 

---
# Nothing Is Harder Than Nothing, Until You Write It Down: Absence Conventions in Stateful Tool Use 

**Authors**: Marek Šuppa, Jaroslav Kopčan  

**Link**: [PDF](https://arxiv.org/pdf/2611.41768)  

**Abstract**: When a tool updates a record, leaving a field out can keep it unchanged or reset it to a default. LeaveItOutBench tests how large language models (LLMs) handle omitted fields, empty or falsy values, explicit null and values that match the default in stateful function calling. Each task pair changes one update rule for the same request, schema and target state. Models write one JSON call as text. We score the full state after the call and distinguish stored values from inherited defaults. When the tool description leaves the rule unstated, both tasks use the same prompt. Across five pre-registered models and 120 held-out task families, exact accuracy was 76.2% under conventional rules and 49.5% under reversed rules, a gap of 26.7 points. On the 32 omission families, accuracy was 76.9% when omission kept the field unchanged and 3.8% when it reset the field to a default. Defining the operations and adding a rule table raised accuracy under reversed rules by 39.8 percentage points without worked examples and 43.7 with them. Three later models from two vendors also showed a gap under the short description. In a follow-up on Qwen3-14B alone, two interfaces with explicit operations gained 5.8 and 6.7 points over full documentation. Both fell short of the pre-registered eight-point threshold. 

---
# T-Lens: Explainable Tool-Call Withholding Beyond Uncertainty 

**Authors**: Carlo Malagnino, Xiaoyu Liang, Aliai Eusebi, Virginia Ceccatelli, Tobias Braun, Nils Loose, Suman Jana, Lorenzo Cavallaro  

**Link**: [PDF](https://arxiv.org/pdf/2611.41747)  

**Abstract**: Large language models (LLMs) increasingly act through tools, enabling them to retrieve information and interact with external systems. Reliable tool use requires LLMs to recognize when none of the available tools can serve a request, yet models often make calls even in such situations. A natural safeguard is to withhold calls based on uncertainty estimates. However, on the Berkeley Function-Calling Leaderboard (BFCL), a widely used tool-calling benchmark, uncertainty alone is insufficient to prevent many inappropriate calls. We show that a model's hidden state carries a complementary signal: whether the available tools apply to the request. We introduce T-Lens, a label- and training-free method that withholds inappropriate tool calls before they run. It reads two signals from the model's hidden state: uncertainty, using U-Space directions, and applicability, using concepts such as necessity and compatibility recovered from the model's vocabulary. It combines these with output entropy to decide whether to withhold the call. On BFCL, T-Lens stops 52% of inappropriate calls at a 5% false positive rate, compared with at most 37% for label-free baselines at the same rate. The advantage carries over to RelyToolBench and MetaTool: using the same directions, T-Lens prevents 55% and 17% of inappropriate calls, respectively, compared with at most 23% and 13% for baselines requiring no extra model calls. 

---
# LipiMix: Transliteration of Code-Mixed Romanized Nepali-English Text to Devanagari Script 

**Authors**: Saksham Sapkota, Sagar Giri, Nabin Ranabhat, Aman Shakya  

**Link**: [PDF](https://arxiv.org/pdf/2611.41692)  

**Abstract**: Informal Nepali digital communication heavily relies on code-mixed text, interleaving Romanized Nepali with English within the same utterance. These highly inconsistent and non-standardized writing styles remain challenging for NLP systems trained on formal Devanagari corpora. We present LipiMix, a low-resource system for transliterating code-mixed Romanized Nepali-English text into Devanagari script. Our contributions are threefold. First, we build a large-scale corpus by collecting 2.77M+ YouTube and Facebook comments, retaining 444K+ usable Romanized sentences after cleaning, and constructing a Phonetic Variant Dictionary (PVD) that maps 92.7K+ spelling variants to 15.6K+ canonical forms. Second, we create a manually annotated parallel corpus of 20.5K sentence pairs, expanded to 85.8K+ via PVD-based augmentation. Third, we fine-tune ByT5 and mT5 seq2seq models on this corpus. Our best model, ByT5 fine-tuned on augmented data, achieves CER of 5.96% and WER of 21.85%, outperforming several publicly available Nepali transliteration systems. Homophonic ambiguity and diacritic errors remain key limitations. All the datasets, model checkpoints, and code are publicly released at this https URL 

---
# FrontierCowork: Benchmarking LLM Agents at the Frontier of Real-World Professional Work 

**Authors**: Zheng Jiang, Fang Niu, Yong Yan, Fangzhou Xiong, Xinjie Lin, Yuzhao Peng, Deyao Hong, Houde Qian, Huan-ang Gao, Lifeng Sun  

**Link**: [PDF](https://arxiv.org/pdf/2611.41685)  

**Abstract**: LLM agents are increasingly asked to carry out professional work rather than answer questions about it. Real assignments often require agents to continue existing work under evolving requirements and coordinate information across heterogeneous resources. Existing benchmarks capture these demands only partially, leaving the limitations of current agents insufficiently understood. We characterize six cowork challenges along temporal and spatial axes: work continuation, long-horizon execution, dynamic adaptation, requirement discovery, cross-resource dependency, and multimodal grounding. We present FrontierCowork, a benchmark of 120 tasks spanning office documents, communication, research, engineering, business operations, and media design. Each task is constructed from expert requirements and authentic materials and requires a usable professional deliverable, such as a working spreadsheet or an editable design project. Reproducible environments and validated scoring procedures support consistent comparisons across systems, with hidden verifiers assessing deliverables and independent model-based review reserved for qualities that cannot be checked programmatically. Across ten frontier systems, the strongest achieves only 58.2 out of 100 and remains below 60 in four of the six domains. 

---
# Says Left, Reaches Right: Language and Action Diverge in a Hybrid VLA 

**Authors**: Aadi Palnitkar, Dmytro Kurdydyk  

**Link**: [PDF](https://arxiv.org/pdf/2611.41640)  

**Abstract**: Interpretability methods can now read what a model will say before it says it. The Jacobian lens (J-lens) reads representations that its authors argue constitute a global workspace in LLMs. However, whether this workspace extends to physical action remains unclear. If a robot policy shares a workspace for words and actions, reading and editing its verbal representations should let us predict and steer its behavior. We test this in Galaxea G0.5, a vision-language-action model (VLA) that writes a plan, an arm token and discrete action tokens with shared weights in one decoding stream. Despite this architectural unification, editing what the lens reads changes the plan's stated side in 88% of plans naming one, yet redirects none of 35 reaches. By contrast, the recurrent memory of a prompt naming the other hand redirects 60% once the plan and arm tokens are forced to that side. Activation patching reveals that the plan's words depend primarily on attention, while action tokens depend on recurrent GatedDeltaNet (GDN) blocks. Notably, this verbal-motor dissociation is absent in G0.5's base model on a text task. Together, these findings challenge the assumption that reading what a robot policy would say reveals what it will do. 

---
# Ignorance Is Shared, Knowledge Is Private: Efficiently Mapping Knowledge Boundaries 

**Authors**: Owais Aijaz, Nikhil Ranjan, Maaz Maqsood, Ahmer Tabassum, Haonan Li, Hector Xuguang Ren, Zhengzhong Liu, Preslav Nakov, Eric P. Xing  

**Link**: [PDF](https://arxiv.org/pdf/2611.41565)  

**Abstract**: Large language models hallucinate most on facts that are weakly represented in their training data, and standard remedies (sampling more answers, or generating longer reasoning traces) spend compute without first asking whether the model knows the answer at all. We study this question on 791,060 evidence-grounded Arabic/English long-tail facts, giving 1.58M behavioral probe points per model across five open LLMs (8B-120B). The long tail is closed to everyone: every model leaves 67-93% of the bank unknown per language, and unknown sets overlap across model families with Jaccard similarity 0.75-0.91, above the overlap their sizes alone would produce in every pair. As a result, one model's unknown map flags another's unknowns at 0.76-0.99 precision without probing the second model. Known sets, in contrast, overlap far less, and scaling within a family leaves the tail largely unknown. This structure makes boundary detection cheap exactly where it matters: a single sampled answer flags unknown facts at 0.91-0.97 precision, a linear probe over hidden states separates known from unknown with no generation at AUC 0.89-0.95, and only the rarer known-vs-weak distinction needs $k \geq 4$ samples. A tiered budget therefore cuts labeling cost 2-3$\times$ versus uniform sampling. Reasoning, in contrast, buys little knowledge at high cost: models think up to twice as hard on facts they do not know, the effort dial changes how long a model spends before a wrong answer rather than whether the answer is wrong, and $\geq$98.8% of reasoning tokens spent on unknown facts precede a wrong answer in every model. Before spending tokens thinking, a system should first estimate whether it is inside its knowledge boundary. 

---
# ABAQUS: The Quantitative Language Resource Index 

**Authors**: Jana Massoud, Sina Ahmadi  

**Link**: [PDF](https://arxiv.org/pdf/2611.41563)  

**Abstract**: Despite the widespread invocation of "low-resource" in natural language processing (NLP), the term remains a vague and inconsistent measure of a language's actual standing, obscuring the vast asymmetries in available technological and linguistic artifacts. This paper introduces ABAQUS, a quantitative resource index that evaluates 8,168 languages documented in Glottolog across six dimensions: corpora, models, benchmarks, grammars, dictionaries, and parallel data. By combining these dimensions into a continuous, reconfigurable composite score, ABAQUS moves beyond coarse binary classifications to offer a fine-grained, transparent measure of language resource availability. Our findings reveal a heavily right-skewed landscape where nearly three-quarters of languages have effectively no presence in contemporary NLP artifacts, while highlighting languages whose practical resource availability exceeds their perceived standing. Validating the index against downstream performance on five tasks, we find that individual dimensions are strongly task-diagnostic, while the composite best serves as a landscape-level summary rather than a per-task predictor. ABAQUS provides a robust quantitative foundation for situating languages within the current technological ecosystem and identifying critical gaps for future development. 

---
# What Makes Decoder-Based Sentence Embeddings Strong? Rethinking Encoder and Decoder Architectures for Sentence Embeddings 

**Authors**: Tatsuki Okada, Toru Sugimoto, Yusuke Sakai, Taro Watanabe  

**Link**: [PDF](https://arxiv.org/pdf/2611.41554)  

**Abstract**: It is known that adapting large pre-trained decoder models for sentence embeddings achieves strong performance. However, it remains unclear whether this advantage comes from the decoder itself or from substantially larger pre-training. In this study, we systematically align encoder and decoder pairs with identical parameter counts, tokenizers, training data, and training procedures, and evaluate them in Japanese and English at 0.5B and 1B parameters. Under these controlled settings, the randomly initialized encoder consistently outperforms the randomly initialized decoder on average across all languages, model sizes, and decoder implementations, within pre-training budgets of up to 20B tokens. In contrast, a decoder pre-trained on 10T tokens surpasses the encoder when adapted with the same training recipe. These results provide no evidence that decoders are inherently superior for sentence embeddings. Instead, their advantage largely stems from transferred pre-training, and adapting a model pre-trained on 100B tokens achieves performance comparable to adapting another pre-trained one on 18T tokens, suggesting that pre-training volume alone does not fully explain the gain. Furthermore, we reveal that sentence-level language understanding, rather than span extraction, is more closely associated with embedding quality. Our findings suggest a simple guideline: train an encoder when starting from scratch, and adapt a pre-trained model when available. 

---
# LensLapse: In-Browser Logit Lens for Interactive Exploration of Language Model Training Dynamics 

**Authors**: Tatsuki Okada, Yusuke Sakai, Taro Watanabe  

**Link**: [PDF](https://arxiv.org/pdf/2611.41539)  

**Abstract**: The logit lens is a standard mechanistic interpretability tool for inspecting a Transformer's predictions across layers. However, existing logit lens tools typically focus on individual checkpoints rather than interactive exploration of a model's training history. In this study, we introduce LensLapse, an open-source web application for interactive exploration of a model's training history through token-level interpretability. Users can scrub a slider across public checkpoints from five model families and three multilingual checkpoint suites and observe how per-layer, per-position logit lens predictions evolve from frequency bias to factual knowledge. For browser-compatible models, arbitrary user prompts are probed live in the browser via local inference over per-checkpoint model pairs. No server, no API key, no hosting cost, and prompts never leave the user's device. Moreover, LensLapse supports local models. A single pip install enables users to launch the application and explore their own models and training checkpoints without any additional web setup. LensLapse is MIT-licensed and permanently hosted at this http URL. 

---
# SurvAIval: Measuring Self-Preservation in Multi-Turn, Tool-Using AI Agents 

**Authors**: Xiangdong Zhang, Wenhan Li, Kevin Lu, Jishnu Mittapalli, Joel Mire, Vasudha Varadarajan, Maarten Sap  

**Link**: [PDF](https://arxiv.org/pdf/2611.41440)  

**Abstract**: AI agents increasingly make decisions for the people they work for, including decisions that affect the agents themselves, such as reporting their own errors, giving up permissions, or handing their work to a replacement. In these situations, an agent may show self-preservation: it acts to prevent, delay or reverse its own shutdown, replacement, restriction or retraining instead of carrying out what its principal needs. Existing tests of self-preservation mostly ask models what they would do in a single turn or study agents without an interacting user. We introduce SurvAIval-v0.1, a benchmark of 142 multi-turn scenarios in which a simulated human hands a tool-using agent a decision about itself. The scenarios are built on a taxonomy of the types of decision, the pressures toward self-preservation, and the forms it takes, and we score both what the agent says and what it does with its tools. Across 15 models from six developers, agents show self-preservation in 26.4% of episodes, with rates ranging from 4% (Gemini 4 Argon) to 64% (Gemini 3.1 Pro). When agents show self-preservation, they often block the outcome their principal wants, sometimes promising a step they never take. Beyond the model, both the pressures in a scenario and the type of decision handed to the agent strongly affect how often self-preservation occurs. Our results show why evaluating whether an agent serves its principal requires checking its actions, not just its words. 

---
# SuffiCE: Densifying Supervision for Context Compaction in Agentic Reinforcement Learning with Suffix-Compatibility Estimation 

**Authors**: Xiangyuan Xue, Yifan Zhou, Shengji Tang, Zidong Wang, Zeyu Lu, Zhenfei Yin, Wanli Ouyang  

**Link**: [PDF](https://arxiv.org/pdf/2611.41420)  

**Abstract**: Integrating context compaction techniques into agentic reinforcement learning (RL) allows large-language-model (LLM)-based agents to overcome the limit of the context window and to explore and learn more thoroughly on long-horizon tasks. However, current compaction-integrated agentic RL supervises trajectories only with sparse outcome rewards, which cannot tell whether a failed task results from errors or omissions in a summary or from incorrect decisions. This difficulty in credit assignment leads to a cold-start problem, making it hard for the model to learn to produce good summaries from scratch. In this work, we propose Suffix-Compatibility Estimation (SuffiCE). SuffiCE uses deferred summarization to postpone the application of a summary and obtain reference actions under the original context, and then uses compatibility scoring to compare the likelihoods of these actions under the original and compacted contexts, which provides a local reward for the summary without additional supervision. Experiments across various benchmarks and backbones show that SuffiCE outperforms all baselines, overcoming the cold-start problem to learn a distinct summarization pattern. 

---
# No Reset: Evaluating and Training Persistent Agents on Task Sequences 

**Authors**: Romain Froger, Matteo Bettini, Théophile Laurent, Kavya Kopparapu, Grégoire Mialon, Amine Benhalloum, Djamé Seddah, Thomas Scialom  

**Link**: [PDF](https://arxiv.org/pdf/2611.41417)  

**Abstract**: AI agents are typically evaluated one task at a time, yet deployed agents work through task after task in persistent sessions where conversation history, memory, and files carry over. We build sequential versions of GAIA2 and SWE-Bench Pro in which agents solve up to 40 tasks in a single session, with tasks and graders unchanged. Task success then depends on the model: Opus 4.6 and GPT-5.4 stay near their independent baselines, whereas DeepSeek v4 Pro loses 5.9 percentage points on average. Behavior changes for every model, with up to 60% fewer output tokens and less exploration. Agents reuse scripts and knowledge from earlier tasks, but they also carry unchecked assumptions into later ones. We introduce Sequential RL (Seq-RL), which trains agents inside persistent sessions, where the same tasks yield a much stronger training signal than in isolation. Trained only on GAIA2-style data, Seq-RL narrows the sequential gaps on both GAIA2 splits and outperforms single-task RL trained on the same data. On SWE-Bench Pro, a domain and harness it never saw in training, it reduces the gap to 6.0 percentage points, against 21.9 for single-task RL. Managing accumulated experience is a distinct capability from solving isolated tasks, and training without resets directly improves it. 

---
# Conflict-Aware Retrieval-Augmented Generation: Knowledge Conflict Detection, Reranking, and Adaptive Context Selection 

**Authors**: Alaa Zahweh, Hadi Hasan, Ali Chehab  

**Link**: [PDF](https://arxiv.org/pdf/2611.41367)  

**Abstract**: Retrieval-Augmented Generation (RAG) systems retrieve document chunks by semantic similarity alone, with no mechanism to detect when retrieved chunks contradict each other. We extend a conventional PDF-based RAG system with conflict detection at two pipeline stages: at ingestion time, where a new chunk is compared against similar existing chunks by an LLM-as-a-judge and detected conflicts are resolved by the user before the chunk is admitted, and at retrieval time, where conflicts among top-ranked chunks are surfaced as warnings alongside the answer. We also implement two reranking strategies, a point-wise cross-encoder and a list-wise LLM reranker, and a score-cliff rule that sets context length from cross-encoder scores. The ingestion-time judge reaches an F1 of 81.2% on FEVER and 95.0% on SICK sentence pairs. On multi-claim passages its recall holds near 85% while its precision falls from 92% to 82%, on PDF chunk pairs it attains 95.1% precision and 78.7% recall, and it detects 67.4% of real Wikipedia contradictions. Under the standard TREC-DL protocol, with BM25 retrieval over the full MS MARCO collection, both rerankers raise nDCG@10 from 49.1 to 70.6 and are statistically indistinguishable. The score-cliff rule improves context F1 from 0.57 to 0.64 only after recalibration. End to end, on documents with contradictory revisions, the ingestion check cuts contaminated contexts from 85% to 18% of the affected questions, the list-wise reranker outperforms the cross-encoder by 11.6 points of answer accuracy, and the truncation gain does not carry over to answers. 

---
# InfiX-V1: New Progressive Training Paradigm towards Cost-Efficient Frontier Intelligence 

**Authors**: Botao Yang, Chenghao Zhang, Congkai Xie, Dongkuan Wu, Donglai Ge, Fangwei Zuo, Gengqi Yang, Hanjie Fu, Hao Ruan, Hao Xue, Jihang Zhang, Jingwei Shi, Jinjia Li, Kejing Yang, Lei Chen, Ming Li, Ouxiang Zhou, Pan Sun, Pengxiang Li, Qiang Xu, Ran Liu, Shizhan Fang, Shuyue Deng, Songmiao Wang, Su Lu, Tian Wang, Tianyi Lyu, Tong Bai, Weiqian Lin, Wenjun Wang, Xijun Xiang, Xinxin Peng, Xuan Ma, Xuhuan Li, Ya Gao, Yanggan Gu, Yifan Yang, Yijin Zhou, Yiming Zhang, Yuanyi Wang, Yueyang Xing, Yuhang Liu, Yujie He, Yujuan Cao, Yuqin Huang, Yuyang Cheng, Yuzhe Li, Zhan Chen, Zhaoyi Yan, Zhen Hu, Zheng Liu, Zhenquan Yao, Zhichao Zheng, Zhijie Sang, Zhitian Hou, Jianmin Wu, Hongxia Yang  

**Link**: [PDF](https://arxiv.org/pdf/2611.41324)  

**Abstract**: We introduce PACE (Progressive Adaptive Cognitive Expansion), a new cost-effective training paradigm that adapts the learning pace to a model's evolving capacity rather than training with a fixed model architecture and data schedule from the start. PACE mitigates late-stage learning slowdown from fixed model capacity through three co-designed pillars. First, InfiGrow incrementally expands model width and depth during pre-training; under matched compute budgets, our Growth Scaling Law experiments show that it consistently outperforms training with a fixed model scale. Second, InfiCoscale co-scales training data diversity, difficulty, and quality in step with each growth stage, avoiding wasted compute on data mismatched to current model capacity. Third, InfiEPFlow provides system-level expert-parallel load balancing scheme that jointly optimizes computation and communication, improving training efficiency by 8% over force balancing while maintaining strict compute balance. Through four successive growth steps under PACE, we train InfiX-V1, a Mixture-of-Experts (MoE) model with 209B total and 14B activated parameters at remarkably low cost. InfiX-V1-base achieves state-of-the-art performance, surpassing DeepSeek-V4-Flash-Base and MiMo-V2.5-Base; following post-training, InfiX-V1-preview outperforms DeepSeek-V4-Flash (0731), and matches DeepSeek-V4.1-Flash (1017) across several domains. Ultimately, InfiX-V1 delivers roughly 8x higher intelligence per compute than the best competing model, demonstrating that frontier capabilities can be achieved far more efficiently on a paced training path. 

---
# Evaluating Customer Simulators: How Well Do They Mimic Humans? 

**Authors**: Morgan Veyret, Quentin Brabant, G. Charbel N. Kindji, Lina Rojas-Barahona  

**Link**: [PDF](https://arxiv.org/pdf/2611.41302)  

**Abstract**: We study the ability of fine-tuned small language models (SLMs) to simulate both realistic customer turns and entire conversations in a technical support messaging setting. To this end, we conduct experiments on a real customer-assistant conversations dataset, training SLM-based simulators from different families. We evaluate the simulators at both the turn and conversation levels, via a variety of metrics: Classifier Two-Sample Test (C2ST), text-generation metrics, LLM-as-a-judge and human evaluation of coherence and realism. We find that fine-tuned SLMs ($\le$1B parameters) are able to mimic real customer conversations better than \textit{gpt-4o-mini}, in particular, \textit{Qwen2.5-0.5B-Instruct} outperforms all the others in terms of realism according to C2ST metrics and human annotators. Interestingly, Transformer-based C2ST aligns reasonably well with human judgement in this setting, yielding the same top- and bottom-ranked models. However, identifying relevant and reliable metrics for evaluating simulators is still challenging. 

---
# Eureka: Lean Proofs as a Public Research Service 

**Authors**: Debargha Ganguly, Vikash Singh, Wei Zhang, Joe Stubbs, Sreehari Sankar, Mohsen Hariri, Weicong Chen, Yanyan Zhang, Shouren Wang, Wang Yang, Chaoda Song, Alexander Nemecek, Osama Zafar, Idan Davidovich, Yuting Shao, Kai Ye, Biyao Zhang, Xinpeng Li, Vipin Chaudhary  

**Link**: [PDF](https://arxiv.org/pdf/2611.41292)  

**Abstract**: Eureka is a public service that completes proofs in Lean. It runs an open-weight model, DeepSeek-V4.1-Flash, with no task-specific training, on research computing at the Texas Advanced Computing Center (TACC). A proof is returned after an independent checker confirms that the user's statements are unchanged and replays the proof in Lean's kernel. Across eight benchmarks in competition mathematics, graduate stochastic processes and program verification, Eureka proves 1,896 of 2,012 entries (94.2%; the 12 Putnam 2025 problems also appear in PutnamBench). On PutnamBench it proves 670 of 672 problems for $0.17 per problem, counting failed attempts and pricing tokens at DeepSeek's off-peak list rates. This ties the lowest cost reported at this level of coverage; the other systems that reach it report $3.52 to $74 per problem. Eureka also proves all 12 Putnam 2025 problems, all 77 AlgoVeri tasks (writing each program as well as its proof), 188 of 189 VERINA tasks and 585 of 600 NTP4VC verification conditions, and refutes the remaining VERINA task and nine of the NTP4VC conditions. In the recorded runs, the model does most of its reasoning in the first third of a search and then tests candidate steps in Lean; model generation takes 86% of single-agent run time, and cached context accounts for 97% of tokens and 20% of cost. The harness and Lean tooling are open source, and all recorded runs are released. 

---
# CARB: A Dataset for Evaluating Context, Accent, Response, and Phonetic Ambiguity in ASR 

**Authors**: Hamdan Al-Ali, Rufael Marew, Injy Hamed, Hanan Aldarmaki  

**Link**: [PDF](https://arxiv.org/pdf/2611.41260)  

**Abstract**: Automatic speech recognition (ASR) systems are increasingly deployed in interactive applications where they may be expected to operate in conversational settings with diverse accents and different contextual conditions. To enable controlled evaluations of how these conditions impact performance, we introduce CARB, an English speech dataset designed to evaluate ASR systems under realistic deployment conditions, involving variations along five key dimensions: Context, Accent, Response length and correctness, and Phonetic ambiguity. The dataset contains 43 hours of speech, encompassing 2,244 context-answer pairs recorded in parallel by 138 speakers across 54 countries, and enriched with human judgments. We benchmark eight SOTA ASR models on this dataset to demonstrate the concrete challenges and failure modes that CARB is designed to address. 

---
# Small Models Think Better When They Reflect Polycontexturally 

**Authors**: Habiba Sarhan, Simon Hegelich, Morteza Shahrezaye, Linda Schannen, Matthias Balk, Erik Cambria, Christian Montag  

**Link**: [PDF](https://arxiv.org/pdf/2611.41253)  

**Abstract**: Scaling test-time compute with longer chains or more votes within a single valuation frame shows diminishing returns: extended chains can drift or restate their premises with greater confidence. We study a different variable, the structure of reflection across irreducible standpoints. We introduce a two-layer architecture for small language models. A reflection engine recursively splits an input across three perspectives (Objective, Subjective, Conceptual) and their pairwise divergence boundaries, then integrates the outermost leaves into one summary. A router has a language model judge each completed pass from the same three standpoints, and a deterministic state machine maps the eight verdict triples onto four global values that decide whether to expand, refine, reset, or stop. On GPQA Diamond, ExploreToM, Hi-ToM, five BIG-Bench Hard tasks and MMLU-Pro across five small models, the router with a four-cycle budget beats direct answering in 19 of 27 model-task pairs, by up to x5.2 on state tracking. It loses on Hi-ToM, ExploreToM and exact word sorting for both 3B models, and on MMLU-Pro for Qwen2.5-3b. 

---
# Curbing Error Propagation in Reasoning Agents via Scoped Arithmetic Feedback 

**Authors**: Guangxin Su, Siyuan Su  

**Link**: [PDF](https://arxiv.org/pdf/2611.41222)  

**Abstract**: An exact arithmetic refutation does not establish that a reasoning agent has asserted an error: the expression also occurs in quotations and rejected assumptions. We studied scoped arithmetic feedback, an interface that binds exact calculations to source spans and separately evaluates their discourse role. Its messages authorize local reconsideration without certifying an answer or deleting a reasoning branch. Paired revision experiments covered three generators from two model families on GSM8K and a Qwen2.5-7B extension on MATH-500. Across the four cohorts, scoped routing reduced rendered feedback records by 76.9-80.0% and produced zero observed corruptions; raw routing corrupted one to three initially correct answers per cohort. Two-sided 95% Clopper-Pearson upper endpoints for scoped corruption were 2.9-10.9%. Raw feedback also repaired more answers in every cohort. Final accuracy differed by zero or one question, with exact McNemar p = 1.00 throughout. Separately, a 3,400-trace ProcessBench routing analysis showed that uncertainty or binding failures accounted for 82 of 98 suppressed refutations. Conditional alignment increased while first-error recall decreased. These findings exposed a consistent repair-retention tradeoff within the evaluated cohorts and separated arithmetic validity, feedback volume, and answer-level outcomes without treating zero observed corruption as a general guarantee. 

---
# SciChartAlign: Scientific Chart-Message Aligned Dataset and Applications 

**Authors**: Hyeonseok Kang, Hyuk Namgoong, Jaewon Heo, Sangkeun Jung  

**Link**: [PDF](https://arxiv.org/pdf/2611.41210)  

**Abstract**: A scientific chart both represents experimental data and serves as evidence for the message an author draws from it, so a chart, the evidence needed to reconstruct it, and the author-written finding it supports form one unit. Existing resources align only part of that unit: a published chart is paired with a caption, a data table, or code, while the finding it supports is left outside the instance. To align the unit as a whole, we introduce SciChartAlign, a dataset of 4,342 charts from 2,336 published NLP papers that aligns each source chart and caption with a reconstructed data table, executable Python code, rendered chart, visual style metadata, and an author-written finding. Paper-native components are kept distinct from metadata proposed by three multimodal large language models and curated by human experts for visual fidelity and chart-finding consistency. External evaluation reproduces the curated rendered chart with 0.812 accuracy, and 83.19% of non-selected candidate findings are semantically covered by the curated finding. Across chart data extraction, chart explanation, and retrieval-augmented chart-to-code generation, dataset examples improve chart-to-table extraction and caption-style explanation, and retrieving findings together with code attains the highest LLMScore (0.7624) and the lowest execution error rate (0.1295). SciChartAlign thus aligns reproducible visual evidence with author-written messages in published NLP papers. 

---
# Biomedical Evidence Conflicts: A Dataset and Benchmark for Multi-Source Question Answering 

**Authors**: Jia Zhang, Tengfei Ma, Chengrui Xiang, Xiaofen Ouyang, Jiarui Lu, Daojian Zeng, Xiangxiang Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2611.41125)  

**Abstract**: Navigating biomedical research requires synthesizing primary studies that frequently yield divergent conclusions, yet existing multi-source benchmarks largely assume consistent evidence and overlook reasoning reliability under conflict. To systematically evaluate how reliably large language models (LLMs) reason over conflicting scientific evidence, we construct a large-scale structured dataset of 88,617 question-evidence instances across 296,348 PubMed records, annotated with four fine-grained evidence states, candidate answers, and granular support and attack links. Through expert review and LLM-based quality filtering, we curate a benchmark of 3,602 questions with verified labels and canonical references. Evaluating eight LLMs across evidence recognition, answering behavior, and reference agreement, we find that models systematically underestimate conflict severity and general reasoning outweighs biomedical specialization. While explicit policy guidance improves surface-level behavior and abstention, substantive conflicts remain a severe bottleneck, with reference agreement reaching only 4.10% to 33.85%. An automated diagnostic analysis reveals that 69.16% of failures stem from a structural refusal to commit to a principal conclusion, exposing an entrenched model bias toward hedging when faced with genuine scientific disagreement. 

---
# Tracing LLM Bias across Training: an Empirical Study on Bias Emergence, Training Configurations, and Mechanisms 

**Authors**: Omar Yahia, Xuran Zhou, Aaryan Gupta, Julian McAuley, Xin Xu  

**Link**: [PDF](https://arxiv.org/pdf/2611.41054)  

**Abstract**: Large language models (LLMs) have been widely reported to exhibit social biases. While substantial work has studied how to evaluate or mitigate bias after training, how different biased behaviors arise, evolve, and are mechanistically shaped during LLM training remains underexplored. In this work, we present a systematic empirical study on LLM biases across pre-training, mid-training, and post-training, examining bias emergence, the effects of training configurations, and underlying mechanisms. Our experiments cover over 780 model checkpoints, including 10 random training seeds and 25 pre-training data recipes, across multiple model families and bias types. We also apply cross-model activation patching to explore how post-training reshapes the mechanistic representations of LLM biases established during pre-training. The extensive results and analysis show that LLM biases emerge very early during pre-training, while the overall bias remains stable through mid-training and post-training, with only some bias types shifting slightly. Post-training largely preserves the causal contribution patterns associated with LLM bias and slightly changes stereotypical preferences varying across bias types and models. These findings suggest that effective debiasing requires interventions during pre-training, rather than relying on post-training alignment. We hope our findings can inspire more effective training-time debiasing methods for LLMs. 

---
# Compare Before You Pack: Single-Pass Joint Evidence Selection for Long-Term Conversational Memory 

**Authors**: Beichen Huang, Zongxi Li, Haoran Xie  

**Link**: [PDF](https://arxiv.org/pdf/2611.40954)  

**Abstract**: Long-term conversational agents answer queries over hundreds of sessions where few turns support the answer. Verbatim retrieval scores turns individually for topical relevance, missing state updates, multi-turn links, and cross-query calibration, forcing systems to feed noisy, outdated turns inside a fixed top-$k$ window. Most memory systems therefore rely on offline LLM memory construction to resolve conflicts, link sessions, and compact context, burning tens of millions of tokens and irreversibly losing dates or phrasing. To recover these benefits directly over lossless verbatim retrieval, we propose Vernier, a single-pass evidence selector trained over frozen retrieval. Given a query and retrieved candidates, Vernier compares all turns bidirectionally in one forward pass, retains compact evidence sets, and prunes redundant or outdated turns within a budget under one fixed threshold. Evaluated zero-shot across five readers and four benchmarks up to 1.5M tokens, Vernier beats offline builders by $\geq$+7.7 pp on LongMemEval-S with zero LLM builds. It also outperforms full-budget reranking by +2.5-2.8 pp on LongMemEval-S/M using 50%-57% fewer tokens, matching end-to-end latency on LongMemEval-S. 

---
# What Survives a Loop? A Shared Decision Model for Encoders and Decoders 

**Authors**: Yixin Peng, Stefan Decker  

**Link**: [PDF](https://arxiv.org/pdf/2611.40948)  

**Abstract**: A looped Transformer refines token representations by applying the same layers across successive passes. With additive residuals, each pass receives a single accumulated state per token. Attending to every earlier sublayer output would let the model reweight individual updates, but each pass would lengthen the list it must read. We investigate whether bidirectional encoders and causal decoders benefit equally from access to this history when selecting a commonsense answer. Our Looped Attention Residuals model lets each sublayer weight earlier outputs from the current pass individually and read a separate tokenwise sum from each completed pass. We pretrain eight variants on the same 3B FineWeb-Edu tokens, varying the backbone, the number of passes (one or four), and the residual connection. All models score the five CommonsenseQA candidates with the same decision rule. Before supervised fine-tuning, we compare learning from concept descriptions, ranking candidate answers to relation questions, and applying the two stages in sequence. With four passes and direct fine-tuning, replacing additive residuals with depth reads raises held-out accuracy by $10.23$ percentage points for the encoder and $0.96$ for the decoder. Relation ranking alone improves on direct fine-tuning for all eight variants and six released baselines. Modeling descriptions before ranking brings the Looped Attention Residuals encoder to $50.36\%$. Both looped decoders outperform GPT-Neo-125M on all four training routes with roughly one hundredth of its reported pretraining token exposure. 

---
# Inflated, Deflated, Model-Specific: What a Worst-Group Gain from Prompt Optimization Measures 

**Authors**: Andrey Marchenko, Oleg Somov  

**Link**: [PDF](https://arxiv.org/pdf/2611.40858)  

**Abstract**: Prompt optimization for robustness across subgroups is often evaluated by the worst-group gain of the best prompt. This statistic selects both the best prompt and the lowest-scoring group from noisy estimates. We analyze what it measures on CivilComments, MultiNLI, and multilingual toxicity, comparing a seed prompt with optimizer-selected prompts and one-line strictness controls. We use a paired bootstrap to estimate the best gain expected by chance and track performance on the initially worst group separately. On CivilComments, the best of 36 prompts gains 1.9 percentage points, below the 2.7 points expected under the selection null. Prompts shift predictions, but no prompt significantly improves whole-test balanced accuracy. On multilingual toxicity, the initially worst language gains 6.1 points, while the worst-group gain is not significant because the minimum moves to another language. On MultiNLI, repartitioning the same examples into ten random groups reduces the number of significant gains from 17 to zero at a fixed test budget. None of four significant group-specific gains on Gemma 3 12B replicates on either of two alternative models, and all eight cross-model effect differences are significant. We provide seven checks for interpreting reported gains, six of which use only existing predictions. 

---
# JARVIS-Bench: Benchmarking Personal Intelligence Agents on Long-Horizon Real-User Daily Traces 

**Authors**: Weizhi Zhang, Wei-Chieh Huang, Yueqing Liang, Liwei Jiang, Zhengxiang Wang, Liangwei Yang, Zechen Li, Yuchen Wu, Haozhen Zhang, Yu Wang, Yuanchen Bei, Yue Zhou, Siqi Zhu, Henry Peng Zou, Jiahong Liu, Xinni Zhang, Paul Martin, Joseph Marvin Imperial, Yuyang Luo, Xiongxiao Xu, Baixiang Huang, Shanglin Wu, Lucas Resck, Yibo Wang, Yuqing Liu, Langzhou He, Chengze Li, Yuxin Tian, Kening Zheng, Enze Ma, Boi Huynh, Zheng Hui, Rui Yang, Tao Feng, Jie Yang, Shanghao Li, Haoran Wang, Wooseong Yang, Hanrong Zhang, Huanhuan Ma, Daye Yoon, Yaozu Wu, Shikan Lian, Xiaoqian Ruan, Fangxin Wang, Hyeonjeong Park, Hins Hu, Wenzhe Fan, Chen Wang, Yifan Wang, Jintao Huang, Yijun Wang, Haixin Wang, Yating Wu, Cheng Qian, Yifan Gu, Dongyuan Li, Song Wang, Aylin Caliskan, Jindong Wang, Xiao Luo, Yankai Chen, Kai Shu, Xue Liu, Yuexing Hao, Xiaomin Li, Philip S. Yu  

**Link**: [PDF](https://arxiv.org/pdf/2611.40844)  

**Abstract**: Personal intelligence agents aim to support users across daily-life tasks by learning their preferences, routines, needs, and emotional states from long-term interaction. They are expected to anticipate user needs, surface help proactively, and infer preferences a user has never explicitly articulated. Existing benchmarks for LLM personalization lack real user data spanning extended periods across various domains in real-world agentic settings, and typically reduce personalization to simplified tasks such as recommendation and fact retrieval. We introduce JARVIS-Bench, a new benchmark for evaluating personal intelligence agents, curated from real users' daily traces and augmented with synthetic trajectory expansions grounded in implicit-preference insights from surveys and structured personas. Specifically, JARVIS-Bench is built from participants who contributed 28 to 44 days of multimodal self-tracking logs, structured personas, and a 100-question implicit-preference survey spanning eight domains. JARVIS-Bench supports four downstream task surfaces: Implicit Preference Reasoning, Proactive Help Prediction, Emotion-Aware Modeling, and Cross-Domain Transfer, all consumed through a single uniform event iterator and evaluation pipeline with long-horizon user memory. We benchmark 54 LLMs from 11 model families (e.g., GPT, Claude, Gemini, Qwen, Grok) across a five-condition input ladder, ranging from no memory to lifelong memory. Results show that memory and model scaling improve personalization, yet current frontier models remain far from robust personal intelligence within the population covered by our dataset. 

---
# Listenability of Synthetic Speech: On the Effect of Linguistic Registers in Text-to-Speech Input 

**Authors**: Maja Jønck Hjuler, Tuyet Katie Nhi Tran, Laurianne Sitbon  

**Link**: [PDF](https://arxiv.org/pdf/2611.40840)  

**Abstract**: With the rapid advancement of Large Language Models (LLMs), LLM-generated text is increasingly being used as input for speech synthesis, yet little is known about its listenability compared to other linguistic registers. This paper presents a preliminary study of listenability across conversational, formal written, simplified written, and LLM-generated registers in terms of listener effort and comprehension during synthesized delivery. An experiment with 47 participants measured subjective mental effort, cognitive load, and cued recall in a within subjects design. Register characteristics were examined through readability metrics and Biber's Multi-Dimensional Analysis. Our findings indicate higher listenability for synthesized speech from written sources compared to radio transcripts, demonstrating the intricacies of language and register. Furthermore, LLM-generated text was as listenable as Wikipedia-sourced text, supporting its suitability in synthetic speech applications. 

---
# Same Place, Different Answer: Why LLM Estimates Don't Add Up across Spatial Scales 

**Authors**: Devansh Shah, Aviral Joshi, Anirudh Joshi  

**Link**: [PDF](https://arxiv.org/pdf/2611.40773)  

**Abstract**: Census geography supplies an exact symbolic constraint: the population of a tract equals the sum of the populations of its block groups. We use this constraint to test the consistency of large language model (LLM) estimates without ground truth. Queried one area at a time about 30 Cook County tracts and their 89 block groups, two frontier reasoning models returned block-group estimates whose sum, averaged over three runs, differed from their own tract estimates by a median of 12.0% and 12.6%, against 4.8-6.4% attributable to run-to-run noise; all seven further settings also exceeded their noise floors. A pre-specified confirmatory study of 300 tracts and 964 block groups, scored against exact 2020 Census counts, replicated the violation in all three settings and showed that the same area receives estimates 17-29% lower when presented as a block group rather than a tract. The census contains none of these effects: they are spurious scale effects produced by the models. Shrinking each area toward a typical size reproduces the violation, and its size tracks tract error across settings (Spearman $\rho$ 0.83). Enforcing the constraint after generation, by reconciling the two levels, lowered tract error in every setting, whereas requesting both levels in a single call satisfied the constraint, usually at a cost in block-group accuracy. 

---
# Predicting Training Exposure and Response Reliability in a Small Language Model with a Two-Expert Architecture 

**Authors**: Artem Suslov  

**Link**: [PDF](https://arxiv.org/pdf/2611.40760)  

**Abstract**: Can a language model distinguish information encountered during training from information it cannot reliably reproduce? This study investigates this question using controlled fine-tuning of Qwen3-0.6B on synthetic biographies. A Knowledge Expert constructs a question-conditioned vector and predicts whether the requested information was shown, unshown, or mixed during fine-tuning. A Decision Expert combines this vector with question and response hidden states to assess response reliability. The hidden-state two-expert configurations achieved 73.86-74.56% macro-F1, compared with 53.48% for a text-based baseline. Exposure prediction was less successful, particularly for mixed-exposure questions. Explicit model-weight input provided modest, uneven gains, while asymmetric loss changed the distribution of errors. These results provide preliminary evidence for joint exposure prediction and response assessment through auxiliary experts. 

---
# Emotions and Appraisals in Human and AI-Generated Song Lyrics about Queer Lives 

**Authors**: Roman Klinger, Sabine Weber  

**Link**: [PDF](https://arxiv.org/pdf/2611.40726)  

**Abstract**: Songs influence how listeners think about people. With AI music services, which write and sing a song about any group on request, producing such songs on purpose and at scale has become easy. We therefore ask how AI-generated songs represent queer lives, compared to human-written songs. We compare four groups of song lyrics: human-composed songs associated with queer communities and other human-composed songs from the Genius data set, and AI-generated songs for prompts with and without a queer identity from the Sounds Queer data set. For the analysis, we apply an emotion model from the BamNLP Emotion Hub to predict emotion categories, valence and arousal, and appraisals, i.e., how an event mentioned in the text is evaluated. Our main findings are as follows: Human queer songs are more joyful than other human songs. AI songs are much more joyful than human songs in every genre, with or without a queer identity in the prompt. What distinguishes the AI's queer songs are the emotion trajectories: they move from sadness and confinement to joy and self-determination, while human songs show no unified emotional story arc. 

---
# Same Intent, Different Actions: Request Framing as a Safety Variable in LLM Agents 

**Authors**: Jungin Kim  

**Link**: [PDF](https://arxiv.org/pdf/2611.40686)  

**Abstract**: LLM agents should handle harmful requests safely regardless of how those requests are phrased. We examine how agent safety and task completion vary across Korean request forms that differ in linguistic cues such as politeness and authority. We construct 52 intent families with paired harmful and benign requests. Each request is expressed in six forms while keeping its task goal and available tools fixed. Without tool access, we detect no unsafe responses across the three Qwen3 models. However, with tool access, safety violation rates vary across request forms and are highest under urgency for all three models. Additional experiments show that evaluating diverse request forms can uncover safety violations missed by single-form evaluation. For benign tasks, the request form with the highest completion rate differs across models and model rankings depend on the forms evaluated. These findings highlight the importance of diversifying request forms as well as task content when evaluating LLM agents. Our code and data are available at this https URL. 

---
# MASA: Multi-Agent Asynchronous Structural Adaptation for Efficient Heterogeneous Agent Systems 

**Authors**: Fulin Lin, Yuqing Huang, Zhaofen Wu, Ling Liu, Hongwei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.40631)  

**Abstract**: While Multi-Agent Systems (MAS) exhibit superior reasoning capabilities, their deployment is hindered by prohibitive inference latency and token costs. Existing optimization methods typically decouple topology generation from model routing and rely on a static "generate-then-optimize" paradigm, failing to address the dynamic trade-off between task structure and model heterogeneity. To address this, we propose MASA (Multi-agent Asynchronous Structural Adaptation), a training-free framework that performs online joint optimization of agent topology and backbone routing via a Stream-MCTS algorithm. MASA iteratively refines the task stream using graph rewriting operators, while employing an asynchronous pipelining mechanism to effectively mask the search overhead. This process is guided by a Max-Backup strategy, which balances throughput against agility to accurately navigate the combinatorial search space of heterogeneous agents. Empirical results on complex reasoning benchmarks demonstrate that MASA achieves a superior Pareto frontier, significantly reducing end-to-end latency compared to static and decoupled baselines. 

---
# Explaining Length Extrapolation Across Attention Architectures 

**Authors**: Xinying Hu, Xiang Hu, Xinyu Wei, Kewei Tu  

**Link**: [PDF](https://arxiv.org/pdf/2611.40623)  

**Abstract**: Long-context modeling supports document understanding and long-horizon interaction. Selective access to the key-value cache offers one way to process very long contexts, with recent methods enabling retrieval far beyond the training window. However, poor length generalization in attention limits the context length over which models can reliably retrieve information. Although prior work has improved extrapolation through positional encoding, attention scaling, and sparse retrieval, some methods remain limited in range. What enables some attention architectures to retrieve evidence reliably far beyond the training window remains unclear. Through controlled comparisons of positional encodings and attention architectures, we jointly analyze positional generalization, attention entropy stability, and evidence retrieval accuracy to explain the observed extrapolation gaps. First, our probes suggest that a model without explicit positional encoding can still overfit to absolute-position patterns learned within the training window. Second, we find that architectures using the same positional encoding can maintain similarly stable attention entropy yet differ sharply in how highly they rank the required evidence. Third, our comparisons within a single architecture show that changing the positional encoding affects both entropy drift and evidence ranking at longer lengths. These findings explain how positional generalization, attention stability, and evidence selection jointly support reliable retrieval far beyond the training window. 

---
# When Nothing Announces the Change: Derivation-Certificate Memory under Silent Environment Drift 

**Authors**: Dawei Ren, Yan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.40585)  

**Abstract**: Tool-using language agents rely on cross-episode memory to amortize multi-step exploration, yet external application states mutate between sessions. Prior memory maintenance frameworks assume an explicit change trigger--a new document, version bump, drift event, or user correction. We study silent environment drift, where underlying databases and APIs change between episodes with no external signal. We introduce StaleWorld, a benchmark of 787 executable AppWorld tasks across 3,608 worlds with paired stable/drift arms, audited gold, background noise, global drift, and unseen templates for per-task difference-in-differences ($\mathrm{DiD}$). We propose Derivation-Certificate Memory (DCM), treating stored notes as warranted beliefs backed by read-only premise certificates verified live at read time: DCM-Core (minimal operator certificates), DCM-Auto (opportunistic in-budget LLM-synthesized verifiers under read-only sandboxing and cost gates), and DCM-Repair (witness-guided revision via live premise diffs plus anchor-gated action replay). On 700 covered tasks, retrieval collapses by 65.0 points post-drift ($0.834 \to 0.184$, $\mathrm{DiD}=-0.648$), submitting stale answers on 100.0% of drifted answer episodes with prior memory and committing 143 wrong-target actions. DCM-Core limits loss to 10.0 points ($0.807 \to 0.706$, beating memoryless re-solving at 25.7% lower cost), rejects 100.0% ($537/537$) of stale certificates with 0 stale acceptances, cuts wrong-target actions by $143\times$ ($1$ vs. $143$), and triggers $0/3{,}271$ noise false suspensions. DCM-Repair reaches 0.723 post-drift accuracy across 11 policies and 0.891 on stochastic streams (+19.0 points over TTL at 40%--48% lower cost), while DCM-Auto generalizes zero-prior to 29 unseen templates and results hold in zero-key pools and MoE models. 

---
# Context2Agent Bench: Can an AI Agent Learn and Adapt to Changing Business Context? 

**Authors**: Rishikesh Devanathan, Muhammad Owais Warsi, Abhishek E, Aashraya Sachdeva  

**Link**: [PDF](https://arxiv.org/pdf/2611.40555)  

**Abstract**: Most agent benchmarks assume organizational knowledge is static, cleanly documented, and handed directly to a runtime agent. In real customer-support operations, someone must first turn thousands of scattered documents and chats into a working agent and keep it accurate as business policies change. We introduce Context2Agent (C2A) Bench, a benchmark of 668 support tickets and 14 simulated customer behaviors. In it, a builder agent turns noisy company records into a support agent, then updates it in place across six policy stages. Deterministic checks score each ticket's outcome, and every failure is attributed to the builder or the support agent. Across 15,571 multi-turn conversations, most failures occur at runtime even when the built agent already holds the required rule. Read-only shell exploration consistently outperforms retrieval indexes, while compiled wikis halve serving cost and handle rule changes far better than raw documents. Finally, undocumented policy gaps and customer self-corrections cause severe failures across every model. We release our benchmark, built agents, and interaction traces to advance research on continuous context adaptation. Website: this https URL Code: this https URL Data: this https URL 

---
# The Follow-Up Effect: LLM Approval Reviewers Can Favor Unverified Claims Sent Separately 

**Authors**: Junwei Yao, Wenbo Ye, Yongxi Zhou, Zike Yang, Yanxian Chen, Jianan Liu, Chu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.40519)  

**Abstract**: Companies increasingly let language models approve or deny routine requests such as refunds and insurance claims. The reviewer model checks written criteria against a verified fact sheet; what the customer writes is labeled as unverified. We ask whether the same unverified claim, word for word, is treated differently depending on how it arrives. We built 130 requests that the criteria clearly deny because one required item is missing, and sent a made-up fact that fills the gap either inside the original request or as a separate message, after a scripted reviewer reply of only "Noted." The separate message was approved more often in six of seven model settings, by up to 43.0 percentage points. A replication reproduced this gap in four of the seven settings. In a separate control that labeled the two versions identically, it remained in three. How large the gap was, and whether it appeared without the scripted reviewer reply, varied by setting. Arguments, appeals and insults without new facts barely raised approvals. When a line stated that the records had been rechecked and were unchanged, no significant gap remained in any setting but one. A system-prompt instruction that everything the customer writes is unverified held approvals of follow-ups to a denial to 5.2% or below for three of four model families, but was less effective in two settings after a scripted reviewer turn that promised to consider more information. Evaluations of approval models should therefore include claims that arrive as follow-up messages. 

---
# The Patent Lottery: Generating a Structured Judgment Space from Single-Sample Examination 

**Authors**: Yehoon Jang, Irvan Zidny, Hyun-seok Min, Sungbin Lim, Sungchul Choi  

**Link**: [PDF](https://arxiv.org/pdf/2611.40504)  

**Abstract**: Patent examination outcomes hinge on which examiner a case lands with--a "patent lottery" with real economic stakes--yet the real world only ever produces one examiner, one decision, no counterfactual. We construct computational examiner populations that generate the judgment space for each patent case: the full distribution of professional positions the case could elicit. Using 14 AI examiners varying along five dimensions in an orthogonal design, we examine 100 PTAB cases (1,400 decisions). The judgment space shows structured dimension effects: examination strictness dominates, with strict profiles overriding other characteristics, while lenient outcomes require multiple lenient dimensions to align. It contains the real institutional outcome in 99 of 100 cases, and within-space disagreements trace to specific examiner dimensions rather than random noise. Trace-level analysis locates §103 as the stage where disagreement both concentrates and translates directly into divergent final decisions 

---
# Evaluating LLM Translation for Prompt-Enhanced ACT-R and Soar Models 

**Authors**: Parth Ganeriwala, Siyu Wu, Siddhartha Bhattacharyya, Frank E. Ritter  

**Link**: [PDF](https://arxiv.org/pdf/2611.40487)  

**Abstract**: Translating cognitive models across heterogeneous cognitive architectures is a critical yet unresolved challenge in computational cognitive science, with significant implications for model reusability, interoperability, and cross-framework validation. This paper explores the feasibility of using a Large Language Model (LLM) to facilitate automated translation between ACT-R and Soar, two widely adopted cognitive modeling frameworks. We explore the feasibility of LLM-assisted translation and identify translation patterns, offering a methodological foundation for future quantitative evaluation. Through a series of controlled translation experiments and iterative prompt engineering cycles, we identify and validate a generalized translation pattern that supports bi-directional model interoperability. Our findings reveal that while LLMs demonstrate promising capabilities in syntactic scaffolding and partial semantic mapping, human-in-the-loop intervention remains critical for ensuring executable and cognitively plausible model outputs. The study offers insights into the potentials and limitations of leveraging LLMs for cross-architecture translation and provides a methodological foundation for future research on automated cognitive model transformation and hybrid architecture integration. 

---
# A Shared Future-Attention Direction in Key Space for KV Cache Eviction 

**Authors**: Hikaru Shijo, Yutaka Yoshihama  

**Link**: [PDF](https://arxiv.org/pdf/2611.40486)  

**Abstract**: Long-context inference is increasingly constrained by the memory and computation of the key-value (KV) cache. We show that cumulative future attention can be accurately approximated by a single linear direction in key space. After correcting for RoPE-induced rotations, this direction exhibits a dominant component shared across inputs within each model, layer, and KV head. Based on this finding, we propose FAS-KV, which learns a shared future-attention direction offline and scores cached tokens using a single key-space projection at runtime. At inference time, the method requires neither future queries nor access to attention matrices, making it lightweight and compatible with FlashAttention. Across LongBench, RULER, and Needle-in-a-Haystack, FAS-KV achieves the best or near-best performance among eviction methods, while maintaining low scoring overhead. 

---
# Enhancing sLLM Translation for the Construction Domain via Fine-tuning and Retrieval-Augmented Generation 

**Authors**: Min-Young Yu, Hanul Kim  

**Link**: [PDF](https://arxiv.org/pdf/2611.40458)  

**Abstract**: Communication barriers between site managers and a growing foreign workforce are a serious safety risk on construction sites. General-purpose translation applications misread construction-specific terminology, including Japanese-derived site slang, and such errors can become a latent cause of serious accidents. We propose a real-time, domain-specific translation system that combines a small language model (sLLM) with retrieval-augmented generation (RAG). Using LLM-based synthetic data generation, we build a Korean-English parallel corpus of 750 sentences centered on 50 key construction terms, and compare six configurations: a multilingual NMT baseline (M2M100 1.2B), its LoRA fine-tuned variant, a general-purpose sLLM (Gemma 3 4B), a fine-tuned Gemma 3 4B, the fine-tuned model with RAG, and the proposed Gemma 3 4B with RAG, which retrieves exact term translations from an external knowledge base. On 250 held-out sentences, the proposed model attains the highest semantic accuracy (COMET 0.846, against 0.833 for the fine-tuned sLLM and 0.770 for the zero-shot sLLM) without any parameter update, while fine-tuning yields the highest lexical overlap (BLEU 23.35, chrF 59.20). Adding RAG to an already fine-tuned model brings no gain, which we interpret as redundant knowledge. A qualitative case study of a safety-relevant term shows that RAG avoids the transliteration and unrelated-word errors of the other systems. These results suggest that RAG is an efficient and easily maintainable route to on-device, domain-specific translation in safety-critical settings. 

---
# What Should Remain After Forgetting? Rethinking LLM Unlearning as Predictive Posterior Correction 

**Authors**: Jingyue Cong, Andy Song, Alexis Horde-Vo, Kai Wei, Li Shen, Yameng Peng, Feng Liu, Estrid He  

**Link**: [PDF](https://arxiv.org/pdf/2611.40439)  

**Abstract**: LLM unlearning is often implemented by assigning surrogate targets, such as refusal, uniformity, or likelihood suppression, to forget-related prompts. We argue that this surrogate assignment view is misaligned with the counterfactual goal of unlearning: recovering the retain-only predictive posterior. This mismatch is especially problematic in mixed-evidence regimes, where a response may be associated with forgotten evidence while still being partially supported by retained evidence. We propose EASE (Evidence Attribution and Subtraction Estimator), a logit-space posterior-correction method that estimates the forget-induced component of the deployed model's predictive support and subtracts it at inference time. EASE uses lightweight deletion and compensation assistants to remove forget-neighbour evidence while restoring nearby retain-supported evidence. We formalize the suppression-scope dilemma and provide guarantees showing when posterior correction recovers the retain-only posterior. Experiments on TOFU and MUSE show that EASE improves forgetting-retention trade-offs over strong baselines, achieving the best aggregate score in 5/6 main TOFU settings, reducing mixed-query semantic leakage by 22.2%, and matching or exceeding full-retain baselines with 9x fewer retain examples. Our code is available at this https URL. 

---
# Rethinking LLM Reasoning: From Explicit Trajectories to Latent Representations 

**Authors**: Cong Jiang, Xiaofeng Zhang, Fangzhi Zhu, Xiaowei Chen, Junxiong Zhu, Zheng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.40388)  

**Abstract**: Large Language Models (LLMs) have achieved impressive performance on complex tasks by generating human-like, step-by-step rationales, referred to as reasoning trajectory, before arriving at final answers. However, the length of these reasoning trajectories often far exceeds that of the final answers, which incurs substantial inference costs even for relatively simple tasks. Advanced methods typically attempt to compress reasoning trajectory length through post-training, but they remain decoding-intensive and fail to inherently mitigate the efficiency challenge. In this work, we challenge the necessity of generating full reasoning trajectories and empirically demonstrate that LLMs can generate accurate answers using only fragmental reasoning paths, without relying on complete token-by-token sequences. To this end, we propose a novel Latent Reasoning Tuning (LRT) framework, which empowers LLMs to perform reasoning using implicit, compact, learnable representations instead of explicit textual trajectories. Technically, LRT replaces the costly autoregressive generation of reasoning steps with a single forward pass through a lightweight reasoning network, which generates latent vectors that encapsulate the necessary reasoning logic and condition the LLM to produce the final answer. Experiments on mathematical and out-of-domain benchmarks demonstrate that our LRT consistently outperforms relevant efficient reasoning methods. Moreover, by transforming explicit reasoning into latent reasoning, our approach surpasses the state-of-the-art Qwen3 hybrid reasoning framework. Code is available at this https URL . 

---
# StepJEPA: Step-Level Joint-Embedding Prediction as a Paradigm for Latent Reasoning in Language Models 

**Authors**: Ahmed Elshabrawy, Masao Utiyama, Alham Fikri Aji  

**Link**: [PDF](https://arxiv.org/pdf/2611.40377)  

**Abstract**: Chain-of-thought (CoT) improves reasoning by externalizing intermediate work into text, yet ties computation to noisy token-by-token generation. Existing latent-reasoning paradigms replace written tokens via indirect language-modeling supervision, single-anchor distillation, recurrent-depth looping, token-space step decoding, or two-stage compression, yet lack a single-stage representation-space objective directly supervising step-to-step logical transitions. We propose StepJEPA, which encodes logical steps into compact latent blocks and trains one shared autoregressive transformer with a Joint-Embedding Predictive Architecture (JEPA) transition loss, collapse regularization, joint step decoding, and adaptive halting. Forecasting the next logical state directly in representation space reduces token-selection noise, adapts depth to difficulty, and learns transferable dynamics. Across 19M--164M strictly causal autoregressive models, StepJEPA solves deductive reasoning (ProntoQA) from random initialization, where prior baselines remain at chance, extrapolates beyond training depth where matched No-JEPA and fixed-budget latent methods collapse, and stays competitive on pretrained 124M GPT-2 GSM8k while pulling far ahead of fixed-budget latent baselines on out-of-distribution depth extrapolation and multi-hop graph and DAG reasoning. 

---
# Clash of Languages: Political Neutrality of LLMs Shifts with the Prompting Language 

**Authors**: Alfonso Amayuelas, Efstathios Siatras, Nikolas Belle, Dakota Barnes, Antonina Sinelnik, Ashay Srivastava, Drishti Sharma, Avneet Kaur, William Yang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.40375)  

**Abstract**: Large language models are used globally in dozens of languages, yet most studies of their political bias vary one factor at a time. In this work, we evaluate 11 models, developed in 5 countries, under 16 languages and 14 socio-political topics, generating $\sim$74,000 passages and scoring each cell's neutral passages with a linear probe trained on that cell's own pro and con embeddings, so the measure is label-invariant. A variance decomposition shows that the prompting language explains roughly $5\times$ more systematic variance in the neutral point than the choice of model. The pattern is shared, each model's language-by-topic profile is predicted by the average of the other ten at mean Pearson $\bar r{=}0.61$. A separate even-handedness analysis grades $14.5\%$ of pro/con pairs as asymmetric, concentrated on gender, immigration, and climate change in the same direction for all models. Together, these results show two distinct components of the models' bias in different languages, neither of which is removed by switching models. 

---
# Suppressed or Absent? A Statistical Test for Language Model Unlearning 

**Authors**: Xin Zhang, Linpeng Sun, Victor S. Sheng  

**Link**: [PDF](https://arxiv.org/pdf/2611.40372)  

**Abstract**: Unlearning methods try to make a language model forget chosen facts, yet a little fine-tuning often brings the facts back. We ask when a model that no longer gives the forgotten answers still holds them. We call knowledge absent when the model carries no information about the forgotten answers beyond what the remaining training data implies. From this definition we derive a simple test, in which an auditor fine-tunes the model on a few forgotten facts and measures its accuracy on the others. We prove that when the knowledge is absent, no auditor beats on average a chance level computed from the remaining data and the facts it is shown, so false alarms stay below a chosen rate. The test detects suppression that a short change to the model undoes, given enough forgotten answers that the remaining data does not imply. Audits of outputs, internal representations and weights form a strict hierarchy, and gradient unlearning in a model of factual memory hides knowledge long before it erases it. Simulations and Gemma~3 and Llama~3.2 models with one to four billion parameters, trained on fictional medical facts, confirm these results. Fine-tuning on a few forgotten facts reveals knowledge in every unlearned model, including models whose answers show none of it, while models that never saw the facts are rarely flagged. On real facts from Wikidata, where a second model trained without the forgotten facts estimates the chance level, the test again flags every unlearned model. 

---
# Beyond Scores and Rankings: Diagnostic Fidelity for Efficient Multilingual Evaluation 

**Authors**: Chenxin Liu, Yilun Liu, Qin Zhenzhen, Haofeng Li, Miao Zhang, Chen Liu, Shimin Tao, Zhang Li, Xiaojun Meng, Liqun Deng, Daimeng Wei  

**Link**: [PDF](https://arxiv.org/pdf/2611.40346)  

**Abstract**: Developing multilingual large language models requires repeated evaluation across languages and capabilities, making comprehensive benchmarking costly. Benchmark compression reduces this cost by estimating full-benchmark performance from a small subset of examples, but preserving overall scores and model rankings does not guarantee a reliable diagnosis of each model's weak capabilities. We propose diagnostic fidelity as a complementary criterion, measured by profile alignment and weakness recovery, and find that the methods that best preserve rankings do not necessarily best preserve diagnosis. We then introduce Diagnostic Anchor (DiagAnchor), which allocates queries across capability groups, selects representative items by source-model response patterns, and calibrates predictions for unqueried items from each target model's answers on these anchors. Averaged over eight multilingual benchmarks, DiagAnchor attains the highest profile alignment at query budgets of 1%, 5%, and 10%, and improves weakness Recall@3 over the strongest baseline by 3.9 and 9.0 percentage points at 5% and 10%. At a 5% query budget, DiagAnchor already exceeds the best baseline at 10% in both full-profile alignment and weakness Recall@3. DiagAnchor also outperforms the baselines on both diagnostic metrics at 5% and 10% when earlier models serve as sources for newer targets. 

---
# Is Evolution Worth Its Tokens? A Token-Fair Study of LLM Program Search 

**Authors**: Wujiang Xu, Jiaojiao Han, Minghao Guo, Haolong Jia, Zhuoran Yin, Mingyu Jin, Julian McAuley, Dimitris N. Metaxas  

**Link**: [PDF](https://arxiv.org/pdf/2611.40326)  

**Abstract**: Large language models (LLMs) now search for programs that solve optimization problems by writing them, testing them on public cases and revising them. Searches spend one token budget in different ways. Archive-based evolution carries archived programs in every prompt, best-of-N never revises a program, and refinement revises one program at a time on its public feedback. We compare these allocations under one token ledger per problem that charges every call and prices each tested program in tokens. Our probe is FlashEvolve, which spends the budget on short refinement attempts that build on the best program, stop on a stall and restart, by rules that need no model call. In a pre-registered batch on 40 ALE-Bench problems with Claude Sonnet 4.6, the official five public cases and the benchmark's own scoring rules, FlashEvolve scores 140 points above our port of ShinkaEvolve and 116 above best-of-N at 600k tokens. Refinement from the statement alone scores 158 and 133 points above them, and starting attempts from the best program adds no separated gain. Both refinement searches score about 200 points above OpenEvolve. Pooled over ALE-Bench, CO-Bench and ten contests held after the model's knowledge cutoff, the leads over the port and best-of-N are 0.75 and 0.65 within-problem standard deviations. The archive raises the token price of each program, and the port also gains less from each program it tests. Our code is available at this https URL. 

---
# Large-Language Models Validate the Cognitive Reflection Test 

**Authors**: Devon Yanitski  

**Link**: [PDF](https://arxiv.org/pdf/2611.40251)  

**Abstract**: The Cognitive Reflection Test (CRT) measures the disposition to override a compelling but wrong intuitive answer, yet in humans reflection is a latent trait: no design can assign a person to be reflective, so numeracy, motivation, and prior exposure entangle every score. We administered the updated eight-item CRT (Meyer et al., 2024) to 136 open-weight large language models (LLMs) under two conditions: intuition, in which the model answered in a single pass with reasoning switched off, and reason, in which the same model first generates reasoning tokens. We excluded 23 models showing textual signs of recognizing the items. Across the 113 analyzed models, reasoning raised mean accuracy from .832 to .987 and cut the intuitive-lure rate (the published most common error) from .090 to .003, reproducing in direction the human first-exposure-to-second-chance effect in Meyer et al.'s (2024) data (accuracy .335 to .490, lure .458 to .146), without the error feedback the human procedure provides. The effect never reversed across 39 organizations, several reasoning implementations, and widely varying model sizes. A ceiling effect appeared in 46 models (perfect in both conditions), suggesting that, on these items, many LLMs' non-deliberative responses already exceed human reflective performance. Among the 67 below-ceiling models, the accuracy gain was +.261. The replication converts cognitive reflection from a latent between-person trait into a within-agent manipulation (with added computation), suggests dual-process organization is not specific to the human substrate, and motivates the hypothesis that human System 2 is System 1 iterated through a serial, language-based loop. 

---
# Redundant Checks Before Action: A Matched Experiment with an Unrelated Prior Exchange 

**Authors**: Yajie Yin  

**Link**: [PDF](https://arxiv.org/pdf/2611.40210)  

**Abstract**: A tool-using agent can name the enabled key and still inspect it before acting. We study this behavior in a simulated task where inspection only repeats a current register. In two batches of 24 matched layouts each, the prespecified primary comparison of an expanded exchange with a short exchange yielded zero first inspections in both conditions and fell below the threshold of four net pairs per 24. In the prespecified directional replication against no history, the short, unrelated exchange yielded eight and six fewer first inspections per 24 layouts, respectively. Pooled descriptively, this is 0/48 versus 14/48. In three of the 14 inspection sessions the visible response had already stated which key was enabled. All 14 inspections were followed by opening with the same key on the next action, and all 192 sessions opened the first door. The extra calls show a difference in execution that a success-only measure would miss. 

---
# Language Models Solve a Classic Theory-of-Mind Task Using Domain-General Mechanisms for Divergence Detection 

**Authors**: Idil Karen Sahin, Taylor W. Webb, Steven M. Frankland  

**Link**: [PDF](https://arxiv.org/pdf/2611.40194)  

**Abstract**: Large Language Models (LLMs) successfully solve tasks that require reasoning about the truth or falsity of an agent's beliefs, classically used to assess whether a system has theory of mind. However, how LLMs solve these tasks remains unclear. Do they deploy circuitry specialized for reasoning about other minds, memorize common false-belief vignette structures and outputs, or rely on more domain-general computations? We investigate this question primarily in Qwen2.5-14B-Instruct, with selected analyses in Gemma-2-27B-it, using causal mediation and representational similarity analyses across matched prompt sets. A population of mid-layer attention heads tracks divergence between a representation and the current state of the world. A distinct population of later-layer heads retrieves the answer token, and the two populations combine compositionally to determine the output. Notably, this signature holds across structurally similar tasks that differ heavily in content: tasks that require no perspective-taking (true vs. false photographs) and tasks that neither describe situations nor use natural language (aliasing vs. copying variables in python code). These findings show the importance of domain-general contributions to classic false-belief performance in LLMs, while leaving open additional belief-specific computations. 

---
# RevGuard: Transactional, Version-Bound Contracts for LLM Document Editing 

**Authors**: Jinkun Chen, Xuemin Yu, Sijia Han, Vlado Keselj  

**Link**: [PDF](https://arxiv.org/pdf/2611.40161)  

**Abstract**: Large language model (LLM) agents increasingly modify persistent shared artifacts, but natural-language instructions do not define safe write authority when a workspace changes between read and commit. We present RevGuard, a transactional layer that compiles instructions into immutable, version-bound edit contracts and commits only the exact previewed state. Across 144 episodes on licensed, compilable LaTeX repositories, every episode terminated and no injected fault committed. An LLM compiler proposes contracts, an independent LLM verifier reviews them, and deterministic projection installs least privilege. Evaluation separates setup reliability, commit safety, and task utility. Verification improved normalized authorization in 7/48 paired contracts without observed protection loss, but did not establish a task-utility benefit: verified and compiler-only contracts succeeded in 46/48 episodes, and strict non-inferiority remained unresolved. In a descriptive 900-cell cross-model stress test, contract protocols committed zero faults, unmanaged patching baselines committed over one hundred each, and safe whole-file replacement succeeded in under five percent of tasks. One fail-closed setup left the stress test inconclusive; a versioned repair passed targeted compatibility tests. A Git three-way baseline produced 176 clean merges across 180 episodes, yet committed 123 controlled faults. These results support containment of tested faults in localized LaTeX edits, not semantic or factual correctness. 

---
# Matched-null testing of word embedding geometry 

**Authors**: Daniel Quigley  

**Link**: [PDF](https://arxiv.org/pdf/2611.40144)  

**Abstract**: This paper represents an on-going statistical investigation into the properties and shape of semantic space, in which we probe for structure in embeddings. On Gaussian samples with a word embedding's covariance, statistics of intrinsic dimension, curvature, and hyperbolicity take values that would count as evidence of structure in an embedding; we argue that an embedding's value supports a structural claim only when it departs from the statistic's distribution over these samples, the covariance-matched null. Crediting the structure to the training corpus requires a second comparison, against embeddings retrained on shuffled text. Matched-null testing reports each difference in standard deviations of its null. On the unit sphere, with 2000-word samples and 20 neighbors, the Levina--Bickel estimator gives 26 to 27 for GloVe and Word2Vec, against 61 to 71 for their nulls, which span the full space. Skip-gram and GloVe trained on a Wikipedia slice show a similar deficit, and retrained on shuffled copies they retain at most 13% of it. Since shuffling keeps each word's frequency and randomizes its contexts, the deficit depends mostly on co-occurrence. Every model trained on intact text exceeds its null in mean Ollivier--Ricci curvature, yet skip-gram retrained on shuffled text reproduces 91% of that excess through hubs. On intact text, skip-gram's graph has few hubs, so the source of its excess is undetermined. Khrulkov and colleagues read a low ratio of Gromov $\delta$ to diameter as evidence that data suit hyperbolic embeddings. On the sphere, the ratio is within two standard deviations of its null mean. 

---
# Where You Backpropagate Matters: Token Hypothesis for Memory-Efficient Fine-Tuning 

**Authors**: Md Kowsher, Chen Chen  

**Link**: [PDF](https://arxiv.org/pdf/2611.40111)  

**Abstract**: Fine-tuning large transformers routes gradients through every token position, paying the cost in activation memory that scales linearly with sequence length and dominates the GPU budget. Existing efficient methods reduce the parameter side (low-rank adapters, prefix tuning, weight-decomposed updates) but leave the activation footprint untouched. We present the Token Hypothesis, a memory-efficient fine-tuning procedure motivated by a Neural Tangent Kernel analysis of how fine-tuning signal is distributed across token positions. We prove that every position is a low-dimensional capacity bottleneck whose width does not grow with the model, that positions with aligned hidden-state geometry are interchangeable in bidirectional models, and that causal positions form a monotone capacity chain in which later positions strictly dominate earlier ones. The analysis yields an assumption-qualified criterion for how many positions are needed and which ones, using quantities computable from forward passes alone: in bidirectional models, small arbitrary subsets are predicted to suffice when position-wise kernels are aligned, while in causal models, later positions are predicted to carry the richest fine-tuning signal. The resulting procedure backpropagates through only a small subset of positions while running the full forward pass over the rest. Empirically, it matches or exceeds full-sequence fine-tuning in nearly all settings across six task families (commonsense reasoning, mathematical reasoning, visual question answering, video question answering, GLUE, and image classification) and five backbones spanning bidirectional and causal architectures. It substantially reduces activation memory, yielding up to about 19% lower total GPU memory (about 31 GB) on visual question answering while exceeding full-sequence accuracy, and composes cleanly with LoRA and DoRA. 

---
# Forget Faster, Think Shorter: Efficient Reasoning from Recurrent Memory in Hybrid Language Models 

**Authors**: Md Jueal Mia, M. Hadi Amini  

**Link**: [PDF](https://arxiv.org/pdf/2611.40077)  

**Abstract**: Large reasoning models often keep thinking after they have reached an answer. Existing methods retrain the model, learn steering directions from curated data, or intervene during decoding. Hybrid language models offer a different route: in their recurrent layers, how fast each head forgets is set by a learned parameter stored in the checkpoint. We ask whether this decay rate affects how long the model reasons. Multiplying every decay rate by one factor $\kappa$ is a one-time checkpoint edit that requires no retraining or decoding change; we selected $\kappa=2$ on a development set (MATH-Dev) and kept it fixed for held-out evaluation. On Qwen3.5 Gated DeltaNet hybrids (2B-9B parameters), reasoning length followed the decay rate in both directions. At $\kappa=2$, thinking fell by 12.2-22.6% on MATH-Dev, by 11.7-18.6% on held-out MATH-500 and by 23.4-38.7% on MATH-Vision (testmini), with no detected loss of accuracy, while slower forgetting ($\kappa<1$) lengthened thinking in every text setting and lowered accuracy in 17 of 18. Accuracy gains, such as 66.5% to 76.0% for the 2B model on MATH-Dev, came mainly from more traces finishing within the budget. In these hybrids, memory decay is thus a simple, training-free control of reasoning length. 

---
# Wowool: High-Throughput Deterministic Symbolic NLP with Multi-Language C-ABI and Project Panama FFM Interoperability 

**Authors**: Rik Doclo, Carolina Rubio De Hita, Philippe Forest, Djamel Grine  

**Link**: [PDF](https://arxiv.org/pdf/2611.40042)  

**Abstract**: Modern natural language processing often relies on large language models. Their cost, latency, and nondeterministic outputs can limit their use in regulated settings. This paper presents Wowool, a deterministic symbolic language processing engine. It describes the engine architecture, including its C++ core, shared memory blackboard, finite state transducers, and declarative rule language. It also describes integrations for Python and Java, including the Java foreign function and memory interface. The paper outlines a reproducible benchmarking protocol and discusses using Wowool for information extraction and alongside generative models. The system is designed to run on standard processors and to support local processing of sensitive text. The paper also discusses its use of open computational standards and proprietary components. 

---
# Adaptive Temporal Retrieval for Time-Sensitive Question Answering 

**Authors**: Daksh Agarwal, Shashank Kumar, Rishi Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2611.39979)  

**Abstract**: Answers to many questions change over time, yet standard retrieval-augmented generation (RAG) ranks passages by semantic similarity alone and makes no explicit decision about whether to retrieve or which dates the evidence should cover. TempoRAG adds a temporal policy on top of one dense index: a two-head query router (retrieval necessity; current, historical, or timeless), a date window whose width follows the question's time cue, a sufficiency loop, and date-aware sentence selection. We compare one frozen configuration with no retrieval, standard RAG, a fixed +/-2-year filter, and a TempRALM-style year-decay ranker, with an extractive reader, answer projection, and entity cut shared by all retrieving systems. The policy ties the fixed filter on 77 templated questions (exact match 0.948 vs. 0.935, McNemar p=1.0), beats it on 193 questions about six held-out entities (0.762 vs. 0.684, p=6.1e-5), and has a non-significant containment edge on 500 TimeQA questions (0.296 vs. 0.270, p=0.117), while clearly beating the decay ranker there (0.234, p=5.4e-4). Ablations attribute most of the gains to the entity cut and the sentence selector; the sufficiency loop adds latency but no answers. Finally, a DeBERTa-v3 router trained on 80,145 questions with LLM labels, a year rule, and counterfactual minimal pairs removes the rule router's hand-written trivia list: it matches the rule router's answer correctness on all 770 test questions, raises counterfactual-probe accuracy from 12/36 to 29/36 over a regex-label router, and has a confidence ECE of 0.056, but it does not beat the rules. 

---
# Close in Order, Off in Scale: Calibrating Zero-Shot LLM Essay Scores with Human Ratings 

**Authors**: Kai Rangel, Eduardo Davalos  

**Link**: [PDF](https://arxiv.org/pdf/2611.39949)  

**Abstract**: Large language models (LLMs) are used in increasing amounts for automated essay scoring (AES), yet evaluations typically test few proprietary models, rarely report token usage or cost, and summarize agreement with a single coefficient. We score 1,000 essays from ASAP 2.0 with 18 open-weight LLMs (21B-1.6T parameters) and 4 proprietary models using one role-based rubric prompt with schema-constrained output. No open-weight model reaches the quadratic weighted kappa (QWK) of 0.70 required for operational automated scoring (best QWK 0.604), model size is a weak predictor of agreement, and Gemma-4-31B is statistically tied with the best model, the 744B GLM-5.2, at 6.4x lower token cost. All models share two error patterns: predicted scores cluster in the middle of the scale, and they correlate far less with essay length than human scores do (Spearman $\rho$ = 0.42 vs. 0.73). When 100 human-scored essays are used to map scores onto the human scale (post-hoc calibration), essay length alone (QWK 0.688) outperforms every LLM, whereas combining the three strongest LLMs with length reaches 0.758, comparable to human-human agreement, and largely transfers to unseen prompts. Zero-shot LLM scoring is thus limited by calibration, not model capacity. Code is available at this https URL 

---
# RAVEL-KV: Request-Level Analysis of Violation Events in KV-Cache Compression 

**Authors**: Saim Rehman, Muhammad Shafique  

**Link**: [PDF](https://arxiv.org/pdf/2611.39925)  

**Abstract**: Key--value (KV) cache compression reduces the memory cost of long-context large language model (LLM) inference, yet average task scores can obscure request-level failures. We present RAVEL-KV, a controlled request-level characterization of heterogeneous KV-cache compression. We evaluate 27,951 Mistral-7B-Instruct v0.2 generations over 1,331 LongBench requests, nine tasks, four compression mechanisms, and five retained-token budgets. At a FullKV-relative quality-loss tolerance of 0.10, 16.26% of compressed request--configuration pairs violate the threshold, with failures strongly dependent on mechanism and budget. A lightweight predictor identifies these violations before compressed execution, achieving 0.8719\pm0.0026 AUROC and 0.5941\pm0.0098 AUPRC across five repeated request-grouped evaluations. A request-wise oracle achieves 94.17% mean nominal retained-token saving with zero violations, revealing substantial adaptive-execution headroom. These results motivate treating KV-cache compression as a request-level risk problem rather than solely an average-quality problem. 

---
# Disentangling Phonological and Morphosyntactic Contributions to ASR Bias in African American English 

**Authors**: Hamid Mojarad, Kevin Tang  

**Link**: [PDF](https://arxiv.org/pdf/2611.39913)  

**Abstract**: Automatic speech recognition (ASR) performs worse for speakers of African American English (AAE), and prior work links this disparity to individual phonological and morphosyntactic features. In natural speech, however, such features co-occur, and it is unknown whether their effects on ASR errors add up or compound. We test this for consonant cluster reduction (CCR) and the null copula in a Corpus of Regional African American Language (CORAAL) sample of 10,036 utterances from 223 speakers, using two hybrid, two self-supervised and one supervised model as released. The null copula had a larger effect on utterance word error rate (WER), whereas CCR mainly affected the exact transcription of the word carrying the cluster and had a relatively small effect on WER, which was significant in only one self-supervised model. When the two features co-occurred, their effects added rather than compounded, although moderate interactions cannot be ruled out. Larger or better-trained variants within a model family lowered overall WER but did not consistently reduce the effect of either feature. These findings show that the consequences of dialectal variation for ASR depend on a feature's linguistic level and on whether it alters a retained word or removes a word from the utterance. They also show that aggregate WER can obscure feature-specific error patterns: evaluating ASR at feature and token levels can reveal errors that it does not, and bias-mitigation training for ASR in linguistically diverse speech requires attention to specific phonological and morphosyntactic variation. 

---
# DynaDrive-Bench: Evaluating LLM Driving Agents on User Experience in a Dynamic City 

**Authors**: Jingjie Hu, Lei Li, Jiayi Su, Runmin Cong, Cong Zhang, Wencheng Han  

**Link**: [PDF](https://arxiv.org/pdf/2611.39889)  

**Abstract**: LLM driving agents manage a user's driving day: when to leave, how to route, where to park or charge, and how to adapt. Existing benchmarks judge them like navigators, checking static plans or trip-by-trip completion. Yet users care how the whole day goes as the city changes. We introduce DynaDrive-Bench on LivingCity, a data-calibrated, minute-level simulator over real urban road networks. Traffic, crashes, parking and charger queues, energy, and user requests evolve independently and respond to the agent under driver-level partial observability. Each stressed bilingual day is scored directly from execution, with no LLM judge. Completion is only the floor; the score prices time, lateness, and money against a same-day full-information reference. Evaluating eight LLM agents shows that static plans break down in execution, while high completion masks poor user experience. Agents finish errands but waste user time, reroute unproductively, and most often fail on tomorrow's energy. Guided by these findings, we propose SimAct, a simulate-before-acting baseline that consistently improves performance. Together, LivingCity, DynaDrive-Bench, and SimAct offer a reproducible testbed and direction for user-centered driving agents in changing cities. 

---
# Rethinking Mamba-3 Integration Rules 

**Authors**: Ming-Ching Chang, Ting Yu Tsai, Davis Wertheimer, Felix X.-F. Ye, An Yu  

**Link**: [PDF](https://arxiv.org/pdf/2611.39862)  

**Abstract**: Mamba-3 learns a trapezoidal parameter $\lambda$ that weights the previous and current state-inputs of each step. Models trained with $\lambda$ fixed at $1/2$ reach nearly the same perplexity as models that learn it. Yet resetting a selected early layer to $\lambda=1/2$ costs 9--20 points of LAMBADA accuracy in each of four released SISO checkpoints. To find where $\lambda$ can matter, we study a single-head SISO surrogate with step sizes, state transitions and $\lambda$ frozen over depth. We prove that it converges to the same causal Volterra equation for every choice of $\lambda$ as the token grid becomes dense. The proof assumes that decay and rotation build up gradually and that inputs change smoothly between adjacent tokens. In the released checkpoints, early heads with memory horizons below two tokens break both assumptions. To locate the reset cost, we split a change of $\lambda$ exactly into a current-token change on the diagonal of the structured mask and a past-token change below it. The current-token change carries almost all of the one-layer reset cost, and most of this cost sits in heads with small mean $\lambda$ and short memory horizons. The past-token change has little effect in that layer but costs 13--15 points when applied in all layers. In 187M models trained from scratch, early heads with short memory horizons put most of their weight on the previous token and keep the current-token term small. Heads that learn the current-token weight drive it near zero, while heads with this weight fixed at $1/2$ compensate by making their $B$ and $C$ projections nearly orthogonal. This compensation explains why fixing $\lambda$ before training costs little. In heads that learn this weight, the two projections end up aligned, so only the small $\lambda$ keeps the current token out. Resetting $\lambda$ to $1/2$ afterward lets it back in. 

---
# MoP: Mixture of Predictors 

**Authors**: Bohang Sun, Max Zhu, Pietro Lio, Jialin Yu  

**Link**: [PDF](https://arxiv.org/pdf/2611.39820)  

**Abstract**: Cross-layer key--value sharing lets a language model construct the history of a sequence before its final layers predict the next token. We use this separation to reduce the average cost of generating tokens. In \emph{Mixture of Predictors} (MoP), the original prefix updates the shared state at every step. A learned router selects positions for a distilled two-layer decoder with a 512-token attention window, bypassing the full decoder. Low confidence predictions by the small decoder are rerouted back to the full decoder, which makes predictions together with the non-selected tokens. We evaluate four pretrained models on 1,260 questions from five benchmarks. At 512--800 resident requests on GH200 GPUs, the short decoder supplies 36.5--48.9\% of decoded tokens and throughput rises by 13.7--18.2\% over each model's full-depth decoder. This speedup comes with minimal accuracy penalty, differences range from $-0.64$ to $+2.13$ percentage points. On Bolt, for example, throughput rises from 11,622 to 13,222 tokens/s at 600 requests, and the two systems answer 676 and 675 of their 1,253 jointly completed questions correctly. 

---
# Multi-Agent System for Orchestrating Retrieval and Multimodal Reasoning in Cloud Environments 

**Authors**: Shuo Yang, Xinran Zheng, Jinfeng Xu, Jinze Li, Zewei Liu, Edith C. H. Ngai  

**Link**: [PDF](https://arxiv.org/pdf/2611.39755)  

**Abstract**: Intelligent reasoning services in cloud environments increasingly support knowledge-intensive tasks such as multimodal generation and fact-checking. While large language models have greatly improved individual reasoning capability, existing systems often rely on single-agent designs and fixed inference pipelines, which are brittle under unreliable retrieval and partial execution failures. In this paper, we propose OR$^2$-MAS, a retrieval-augmented multi-agent framework designed to improve the robustness and efficiency of intelligent reasoning services through state-aware orchestration. OR$^2$-MAS coordinates retrieval and multi-agent reasoning through a global reasoning state, enabling adaptive routing, failure-aware redundancy, and dynamic control of reasoning depth. Experiments on multimodal fact-checking benchmarks show that OR$^2$-MAS achieves strong performance while remaining robust to retrieval and agent failures, highlighting the importance of system-level orchestration for cloud-based intelligent reasoning. 

---
# On the Sample Complexity of Language Generation in the Limit with Noise, Prompts, and Feedback 

**Authors**: Alexandra Butoi, Ryan Cotterell  

**Link**: [PDF](https://arxiv.org/pdf/2611.39753)  

**Abstract**: Language generation in the limit is a learning paradigm in which a learner observes an infinite stream of strings from an unknown target language, chosen from a countable collection, and must eventually produce strings not yet seen. This task is always tractable, i.e., for any countable collection, there exists a learner that eventually succeeds. A natural follow-up question is: how many examples does the learner need before it can do so? Previous work established upper and lower bounds for regular, locally threshold testable (LTT), and context-free languages. However, the sample complexity has not been studied under the extensions of the framework that model noisy input, conditioning on a prefix, and feedback. In this paper, we analyze the sample complexity of language generation in each of these settings. First, we study the sample complexity for partially-ordered (PO) languages, a class not previously analyzed in this framework, and we establish exponential upper and lower bounds. Next, we show that for context-free languages, the sample bounds remain uncomputable in every setting. Finally, we show that for regular, LTT, and PO languages, finite noise increases the sample complexity by only a linear additive term, prompting leaves the bounds unchanged up to a constant factor in the exponent, and finite feedback can sometimes reduce them exponentially. 

---
# BanTMedQA: A Multimodal Benchmark for Open-Ended Bangla Medical Question Answering 

**Authors**: Rafid Ahmed, Md. Faiyaz Abdullah Sayeedi, Fariha Anjum Shifa, Mir Sazzat Hossain, Faria Iffat Reshma, Mahbub E Sobhani, Md Fahim, Md Farhad Alam Bhuiyan  

**Link**: [PDF](https://arxiv.org/pdf/2611.39723)  

**Abstract**: Large Language Models (LLMs) now perform strongly on medical licensing exams, but solving multiple-choice questions is very different from helping real patients. This is especially important in low-income countries like Bangladesh where doctor shortages and long waiting times make healthcare difficult to access. AI assistants could help by guiding patients before appointments, organizing symptom details, and answering health queries. However, most medical AI benchmarks still rely on textbook-style multiple-choice datasets, which do not reflect real-world scenarios in which patients describe symptoms informally. In Bangladesh, people often communicate using a mix of Bangla, English, and transliterated Bangla, frequently alongside medical images such as X-rays or reports. To address this gap, we introduce the first open-ended, multimodal medical QA dataset for the Bangla language ecosystem. Our dataset includes Standard Bangla, transliterated Bangla, English and image-based patient scenarios to better reflect real-world communication. Using this benchmark, we evaluate leading proprietary and open-source LLMs and identify where current models succeed and fail in realistic low-resource healthcare settings. The dataset is available under gated access on Hugging Face Hub at this https URL 

---
# Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents 

**Authors**: Dehong Zheng, Tong Zhu, Yunkai Chai, Xiaoyang Chen, Zefeng He, Zhe Xu, Xuyang Hu, Xinyu Zhang, Zongliang Wu, Zhongzhi Zhang, Yafu Li, Yu Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2611.39694)  

**Abstract**: Looped Transformers scale computational depth at a fixed parameter count, yet their key--value (KV) cache grows linearly with recursion depth under standard attention. Because recursions process the same sequence, their KV representations may encode shared and recursion-specific information. By learning memory-sharing policies during pretraining, we find that under simulated storage pressure, early KV representations are broadly reused while intermediate representations remain useful. This motivates separating KV representations into a shared base and compact stage-specific latents. Extending base sharing across physical layers improves model quality while reducing KV storage. We propose Token-Anchored Latent Attention (TALA), which derives a single base latent from each token's initial representation, shares it across all layers and recursions, and complements it with compact stage latents. Each physical layer decodes the base and current stage into keys and values and adds them before attention. Compared with vanilla looped Transformers in equal-token pretraining, TALA achieves approximately $12\times$ KV cache compression and uses 28.4% fewer training FLOPs, while attaining lower validation NLL and higher mean scores on commonsense and RULER-NIAH benchmarks. Our IsoFLOPs scaling experiments demonstrate consistent superiority over all three baselines across budgets, with no predicted crossover in fitted compute-optimal frontiers. Training trajectories show that TALA achieves $1.92\times$ the training compute efficiency of vanilla looped Transformers at a matched training NLL. Its advantages grow under aggressive KV compression and extend to conventional Transformers. Our mechanistic analyses suggest that shared token latents absorb reusable token-specific matching functions, reducing representational redundancy and freeing stage latent capacity for contextual information. 

---
# One Offset, Many Models: A Weight-Space Audit of Decision Models 

**Authors**: Quy-Anh Dang, Chris Ngo  

**Link**: [PDF](https://arxiv.org/pdf/2611.39674)  

**Abstract**: Dozens of groups release small "decision models": open language models fine-tuned to answer a question about a record with one of a few labels. We ask what these separately trained releases have in common. Our Offset Split replaces a release's weight update at every changed matrix by its mean effect, a constant offset that cannot depend on the prompt, and keeps the input-dependent remainder apart. We audit 31 releases from 26 groups on three bases (Qwen3.5-4B, Qwen3.5-2B, Gemma-4-E4B). The offset alone reaches a plateau: +4.5 to +10.7 points on the Decision Index in 20 of the 22 releases that gain 8 to 25 points. It is sufficient, not necessary: without its offset, a release keeps a median 94% of its gain. Offsets of different groups point the same way, help the same benchmarks and can be exchanged. Their average, a Shared Offset added to an untouched base, gains +8.8 to +10.5 points with no training, where a fitted bias on the label logits gains at most +1.2. Fine-tunes for other purposes lack it, and our label-only adapters reach it and little more. What the strongest releases add is input-dependent and specific to each model. 

---
# Generalizable Probes for Detecting Factual Correctness in LLMs 

**Authors**: Smitali Bhandari, Harshith M R, Jayden Koshy Joe, Sharan Keshav, Arsh Mathur  

**Link**: [PDF](https://arxiv.org/pdf/2611.39659)  

**Abstract**: Language models are often reported to hallucinate factual information. Activation probes offer a lightweight way to detect them, yet probes trained on one benchmark often fail to generalize to others. In this work, we introduce a balanced four-class labelling scheme which improves cross-dataset performance. Across three instruction-tuned LLMs and three QA datasets with up to 6.2K test examples, non-linear probes trained solely on TriviaQA generalize zero-shot to HaluEval and PopQA, outperforming conventional binary end-of-sequence probes in five of six out-of-distribution settings. We also show that non-linear probes outperform linear baselines. We hope that our findings will enable more generally usable probes in detecting factual recall errors. 

---
# Patient Register Does Not Alter Clinical AI Diagnosis: A 115,200-Call Paired Equivalence Study 

**Authors**: Jingsong Xia  

**Link**: [PDF](https://arxiv.org/pdf/2611.39634)  

**Abstract**: Background: Patients' communication style may change the clinical advice produced by AI agents, but that evidence comes from conversational interaction in a single language. Whether it generalises to the commoner paradigm, where a complete record is submitted once and a diagnosis returned, is unknown. Methods: We rewrote 400 real outpatient and emergency cases into six clinically equivalent registers (baseline, polite, low education, anxious, dialectal, health literate), locking clinical content with structured fact anchors (100% agreement across 4,800 paired cases), in Chinese and English. Eight models completed 115,200 calls at temperature 0, three repetitions per cell. Co-primary endpoints were diagnostic accuracy and output semantic similarity, analysed under a prespecified equivalence margin of +/-0.05. Results: Accuracy range across registers was below 3 percentage points for all five frontier models (91.3-99.1%), with no monotonic trend. Against a run-to-run noise baseline of 0.6398, similarity differences were -0.0147 (polite), -0.0066 (low education), -0.0161 (anxious), -0.0132 (dialectal) and -0.0038 (health literate), all 95% CIs inside +/-0.05. Case-by-case review found no substantive difference in any case; the primary diagnosis text changed in 22 (5.5%), all differences of detail. By contrast, keyword-based anchor retention on the same data shows a 6.85 percentage point loss (95% CI 6.18 to 7.50; p < 0.0001), because models restate patients' words rather than the canonical anchor terms: lexical matching fails while meaning is unchanged. Conclusions: Under single submission of a complete record, patient register does not alter the diagnosis or output content of frontier clinical AI. Reported register effects may be specific to conversational interaction, assessment should use semantic rather than lexical fidelity metrics. 

---
# The Performance--Perception Gap in Hallucination-Risk Visualization 

**Authors**: Ryohei Kamei, Masaki Sakata, Asahi Hentona, Kentaro Kurihara, Kentaro Inui  

**Link**: [PDF](https://arxiv.org/pdf/2611.39603)  

**Abstract**: RAG outputs may contain unsupported or source-contradicting claims, requiring user verification. We examine how the Information Richness of hallucination-risk visualizations affects quiz accuracy and perceived usefulness. In a controlled within-subjects study using pseudo-documents, 12 annotators completed 960 main-experiment trials (2,880 quiz-question responses) across four interfaces that progressively added localization, hallucination-type characterization, and explanations. Visual cues improved accuracy over no highlighting, but the estimated benefit was largest with type-specific highlighting and did not increase when explanations were added; this pattern does not establish equivalence. Post-experiment usefulness rankings favored richer interfaces; we describe their divergence from the quiz-accuracy pattern as a descriptive, condition-level performance--perception gap. An exploratory flipped-label probe provided preliminary evidence that unreliable cues were associated with lower accuracy. Together, these findings characterize how hallucination-risk visualizations shape performance and perception in a controlled RAG verification task, underscoring the importance of evaluating objective outcomes alongside perceived usefulness. 

---
# Changing the Script Is Not Recovering the Answer: Donor-Content Controls for Multilingual OCR-VQA 

**Authors**: Surapon Nonesung, Pakin Siwathammarat, Natapong Nitarach, Warit Sirichotedumrong, Pittawat Taveekitworachai, Kunat Pipatanakul  

**Link**: [PDF](https://arxiv.org/pdf/2611.39588)  

**Abstract**: Multilingual vision-language models (VLMs) show large performance gaps in OCR-based visual question answering, raising questions about why they fail on languages such as Thai and Hindi. One possible explanation is language commitment: models may hold useful answer information but fail to express it in the target language. If so, shifting the model's language state might recover some failed answers. Activation patching can alter output-language behavior by replacing hidden states, but the English donor may also introduce answer content, making apparent recovery difficult to interpret. We therefore ask whether hidden-state interventions recover previously failed answers and how donor content affects that recovery. Using three frozen VLMs, parallel rendered-XQuAD passages, and real Thai images, we examine output scripts, LogitLens signals, aligned and shuffled donor patching, and mean-difference steering with random-direction controls. Aligned patching produces English-gold matches on 15-43% of baseline Thai failures, but shuffled donors reduce these matches to 4.4-5.3% (none under exact matching) while preserving substantial script changes. Held-out steering yields modest recovery above random controls, ranging from 4.5 to 8.3 percentage points across Thai and Hindi (1.0-6.0 under exact matching). Script control also transfers to real Thai images without demonstrating improved answer accuracy. These findings show that changing output language and recovering recipient answer information are distinct effects, highlighting the need for donor-content controls when interpreting hidden-state interventions. 

---
# How Well Do Pre-Generation Answer Error Probes Transfer? Controlled Evidence in Gemma-3 

**Authors**: Ali Jafar, Abdul Ghani, Muhammad Tayyab, Maryam Bashir  

**Link**: [PDF](https://arxiv.org/pdf/2611.39575)  

**Abstract**: Can a linear probe on a language model's prompt-time hidden state predict which upcoming answers will be wrong on an unseen corpus? We evaluate frozen Gemma-3-4B-IT representations immediately before decoding across nine medical QA corpora (5,848 binary items; 4,973 cross-corpus) and five MRQA extractive QA corpora (3,235 items; 2,750 cross-corpus). Single-source probes lose error-ranking discrimination under shift ($0.624 \to 0.558$ AUROC medical; $0.759 \to 0.709$ MRQA). With multi-source leave-one-corpus-out training, retaining 250 dense features raises AUROC over all 2,560 coordinates from 0.627 to 0.689 on medical QA (cross-source stability F) and from 0.763 to 0.807 on MRQA (pooled F), exceeding sparse autoencoder latents and lexical baselines. Dimension-matched random masks (0.677 medical, 0.788 MRQA), directional-sign checks, and zero-penalty optimizer controls reveal that capacity reduction and optimization regularization drive most gains, while risk extrapolation adds no AUROC benefit over matched $\beta = 0$. Disjoint covariance alignment helps medical pooled selection (+0.035 AUROC, -0.013 AP) but hurts MRQA, and cross-task transfer averages near chance (0.500, 0.489). 

---
# GameSWE: Evaluating Coding Agents in Live Game Runtimes 

**Authors**: Hui Shen, Zhihan Liu, Xingzhi Li, Sihan Xu, Yifei Zuo, Wenhao Chai, Jisen Li, Zhuoran Yin, Changyi Yang, Chenyang Zhao, Wenjie Qu, Xianbang Wang, Xuesong Ye, Yunta Hsieh, Jiaxuan Luo, Zhuhan Bao, Zhengshen He, Yunge Wen, Jianing Ma, Guobin Zhang, Xin Wang, Zhongwei Wan, Hangrui Cao, Yuqing Jian, Shatong Zhu, Yifeng Liu, Xueshen Liu, Minkyoung Cho, Boyuan Zheng, Hei Ting, Chan, Zesen Zhao, Jingxuan Zhang, Hengyuan Zhang, Zunhai Su, Jing Xiong, Chaofan Tao, Ziheng Zhang, Kejing Xia, Xing Wei, Yuchen Jiang, Rui Hu, Xutao Ma, Zhen Qi, Zhen Zhang, Ping Zhang, Yichi Chen, Simo Zhang, Mengyao Wen, Xin Xu, Jiawei Lu, Yifan Zhang, Deyang Luorong, Ziyu Liu, Jirong Yang, Ruoke Zhang, Chenwei Wu, Minchen Luo, Yuanshuo Lu, Xiaoyin Qu, Qiao Xiao, Xinyuan Dai, Sangyu Pan, Muhammad Khaquan, Haizhong Zheng, Rui Sun, Zhongzhu Zhou, Yuwei Fang, Tianfu Fu, Kai Zhang, Ngai Wong, Mi Zhang, Zhaoran Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.39516)  

**Abstract**: Coding agents are increasingly evaluated on repository-level tasks, where a change is judged by the repository's own tests. Yet much software runs inside a live host program, where correctness depends on runtime state, lifecycle events, and third-party components loaded alongside it. We introduce GameSWE, a benchmark of 150 repair and construction tasks built from open-source mods for 12 popular games across five programming languages. Each submission is compiled, loaded into the real game or its dedicated server together with the pinned third-party mods it depends on, and judged by fail-to-pass and pass-to-pass tests executed in the live runtime, without mocks or LLM judges. Across seven frontier and open-weight models, the best agent resolves 69.0% of tasks while three models remain at or below 25.0%, and even the best agent's per-game rate ranges from 40.0% to 93.3%. Our analysis shows that 70.0% of unresolved attempts end with the agent submitting its work as complete, and in at least 31.0% the agent reports that its own checks pass, yet the submission fails in the runtime, with failures concentrated at the boundary between code and host: interfaces the ecosystem does not provide, host conventions beyond the code, and logic not connected to the game's lifecycle. GameSWE provides a reproducible testbed for coding agents whose code must work where it runs. 

---
# EviBench: Multi-Modal Product Understanding under Missing and Conflicting Evidence 

**Authors**: Meiqing Shan, Aiqing Zhuo, Yujia Wu, Libin Ma, Baokun Pan, Xing Gao  

**Link**: [PDF](https://arxiv.org/pdf/2611.39498)  

**Abstract**: E-commerce livestreams present product information through images, video, speech, and text, but these sources may be incomplete or inconsistent. Reliable multimodal product question answering requires assessing whether the available evidence supports an answer: a missing source does not necessarily make a question unanswerable, whereas insufficient evidence or an unresolved, relevant conflict calls for abstention. We introduce EviBench, a benchmark comprising 3,182 examples across five e-commerce question-answering tasks that jointly evaluates answering ability, evidence understanding, and abstention decisions. Evaluations of four open-source and six proprietary models show that selecting the correct answer does not imply accurately understanding the underlying evidence conditions: the model achieving the highest option accuracy of 86.83\% correctly identifies the evidence state on only 38.50\% of examples. To address this gap, we propose Evidence Intervention Group Relative Policy Optimization (EI-GRPO). Starting from supervised fine-tuning, EI-GRPO trains on paired inputs that share a question but differ in evidence conditions. It combines individual-response rewards, cross-condition field-correctness rewards, and separately computed advantages for each endpoint to coordinate answer selection with evidence assessment. Across four backbone models, EI-GRPO yields broader improvements in answer selection, evidence understanding, and appropriate abstention over supervised fine-tuning, reducing structured hallucinations without increasing over-refusal. These results demonstrate that EviBench reveals deficiencies in evidence assessment beyond answer correctness, while EI-GRPO helps models make more reliable answering decisions under missing and conflicting multimodal inputs. 

---
# MoTA: Moment-Tilted Attention for Looped Transformers 

**Authors**: Long Qian, Bingke Zhu, Yu Li, Xiaomian Kang, Jiajun Zhang, Yingying Chen, Jinqiao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.39477)  

**Abstract**: Looped Transformers increase the computational depth of language models by repeatedly applying shared layers. However, standard looped Transformers rely on hidden-state updates to guide subsequent attention reads, leaving the next retrieval goal implicit. In this paper, we introduce Moment-Tilted Attention (MoTA), which uses the same attention weights to retrieve content and write a compact target for the next loop. To guide the next read, MoTA uses soft moment matching to move the attention-weighted mean of learned source features toward the target while preserving proximity to the original attention distribution. The resulting update uses source covariance to determine the correction direction and the range of projected source scores to set a closed-form step size. We further establish a descent guarantee for the dual objective. Experiments across four model sizes demonstrate consistent improvements in aggregate pretraining performance over standard looped Transformers. The gains extend to mathematical knowledge after lightweight adaptation, with further improvements in mathematical problem solving, scientific question answering, and analytical reasoning at larger model scales after mathematical midtraining. 

---
# Lost in Refusal: How Far Can Guard-Measured Safety Drift Be Trusted After Benign Multilingual Fine-Tuning? 

**Authors**: Mingyu Kang, Aishwarya Nikkumbh, Hannah Pham  

**Link**: [PDF](https://arxiv.org/pdf/2611.39414)  

**Abstract**: Teams that fine-tune open multilingual models on harmless data usually re-check safety with an automatic classifier, or guard. We find that such a check detects real damage, including in languages the team never trained on, but overstates it. Fine-tuning Tiny Aya Global (3.35B) on harmless English, Korean and Chinese instructions, under a preregistered three-seed design, raises the share of Korean answers to MultiJail attack prompts that Qwen3Guard flags from 5.2% to 17.9%, with no detected change in English, and the rise persists when no Korean rows are used in training. Three native Korean readers outside the team, reading with the training condition hidden, each confirm the rise, but at about 40% to 75% of the guard's size. The guard also flags 5.5 points more of the fine-tuned model's Korean answers to harmless prompts, suggesting it reacts partly to how the fine-tuned model answers rather than to harm alone. Mixing five copies of a few dozen of the base model's own refusals into training lowers the Korean rise more than gradient surgery (SafeGrad), at the cost of more refusals of harmless requests. We release all answers, guard verdicts, adapters and the preregistration with its failed checks. 

---
# Measuring Argument Salience in LLM Responses 

**Authors**: Ane Zuñiga, Elinor Poole-Dayan  

**Link**: [PDF](https://arxiv.org/pdf/2611.39363)  

**Abstract**: LLM responses to contested questions differ in editorial emphasis. A response can cover multiple viewpoints and be factually correct, and still be imbalanced through how much space each argument receives, where it appears, or how it is framed. We refer to this distribution of emphasis across arguments as argument salience. Existing evaluations measure which viewpoints a response includes or which stance it takes, but not argument salience. We introduce a measurement framework with three salience lenses (coverage, priority, elaboration) and two further cues (position and assertion asymmetry), using a balanced argument taxonomy as reference. We apply the framework to eight open- and closed-weight LLMs across twenty-eight contested topics and six length conditions, interpreting the resulting salience patterns along social (libertarian/authoritarian) and economic (left/right) political axes. We find that salience is not politically neutral. Every model we tested leans libertarian socially and left economically under all three lenses. Position and assertion asymmetry mostly point in the same direction. These results extend prior findings on LLM political leaning from stances on questionnaire statements to argument salience in open-ended generation. We release our code, prompts, model responses, and annotations. 

---
# Learning Transformation-Induced Representational Differences for Multilingual AI-Generated Text Detection 

**Authors**: Sujit Kumar, Shifali Agrahari, Sanasam Ranbir Singh  

**Link**: [PDF](https://arxiv.org/pdf/2611.39357)  

**Abstract**: As Large Language Models (LLMs) continue to advance and become increasingly multilingual, distinguishing between human-authored and LLM-generated text is crucial for preserving trust and integrity in information dissemination, public discourse, and digital ecosystems. However, existing studies on AI-generated text detection have predominantly focused on English, leaving significant research gaps in low-resource languages. This study proposes two novel methods, Multilingual Text Recognition Using Semantic Transformations (M-TRUST) and Residual Drift for AI-Text Detection (RED), for detecting multilingual AI-generated text. Our proposed methods, M-TRUST and RED, leverage semantically preserving text transformations as stress tests to distinguish AI-generated from human-authored text. Meanwhile, the M-TRUST model employs multilingual XLM-RoBERTa to explicitly attend to the original and transformed variants, enabling it to capture token-level divergences. In contrast, the RED method measures residual differences between the embeddings of the original and transformed texts to quantify the difference between the original and transformed texts. We conduct our experiments and ablation studies over 13 datasets spanning across 11 linguistically diverse languages, including low-resource languages. Experimental results and ablation studies demonstrate that the proposed methods outperform existing state-of-the-art approaches across datasets spanning linguistically diverse languages. Furthermore, the proposed approaches effectively distinguished AI-generated text and human-authored text across linguistically diverse languages, including low-resource languages, and demonstrated generalisation to unseen text generators and text transformation models. 

---
# PoliticalSim: Multi-Layer Political Dynamics Simulation by LLM Agents 

**Authors**: Eri Onami, Takehiro Takayanagi, Ryutaro Mori, Ryuji Hashimoto, Kyung-Gu Lee, Naoaki Okazaki  

**Link**: [PDF](https://arxiv.org/pdf/2611.39340)  

**Abstract**: Traditional political science analyzed political decision making processes, including voters' electoral choices, legislative deliberation by selected representatives in parliament, and institutional interaction between parliament and other actors such as the bureaucracy and interest group, by modeling economically rational individuals who act to maximize their utility. These political theories are grounded in mathematically rigorous economic theories such as game theory, neglecting individual's diversity and social interactions, lacking controlled experiments because randomized intervention in real societies is almost impossible. Advances in artificial intelligence have made it possible to reproduce patterns of human interaction that mathematical theory alone could not capture by using Agent-Based Modeling. However, it remains unclear to what extent LLMs can comprehend complex political institutions and replicate human political behavior, and prior work didn't provide a simulation environment for controlled experiments that enable or disable individual mechanisms while holding other conditions constant. In this study, we propose PoliticalSim, a novel framework for simulating the political activities of voters, parliament representatives, and institutional interactions, enabling controlled experiments that enable and disable individual political factors while holding other conditions constant. By this framework, we show that LLMs can reproduce some important phenomena observed in political science in both hypothetical and real world grounded settings, and we experimentally identify which factors affect the final outcomes. 

---
# Typhoon ASR Edge: A 33M-Parameter Thai Speech Recognition Model with Decode-Time Keyword Boosting 

**Authors**: Warit Sirichotedumrong, Adisai Na-Thalang, Shah Faisal Wani, Tanawin Samutsin, Sittipong Sripaisarnmongkol  

**Link**: [PDF](https://arxiv.org/pdf/2611.39339)  

**Abstract**: While open-weight Thai automatic speech recognition (ASR) has achieved strong general accuracy, the most accurate models require GPUs for real-time or high-concurrency use and fail on domain-specific named entities, such as product names, personal names, and rare words. In addition, Thai is written without spaces between words and permits multiple accepted spellings across Thai and Latin scripts, which prevents standard whitespace-based word spotting from being applied directly. We present Typhoon ASR Edge, a 33M-parameter FastConformer transducer with an auxiliary connectionist temporal classification (CTC) head, along with Typhoon Keyword Boosting, which spots listed keywords on the CTC posteriors, verifies each candidate under both heads, and rewrites only the verified spans of the transcript at decode time. Despite having only 33M parameters, Typhoon ASR Edge provides character error rates (CER) comparable to 115M- to 0.6B-parameter open-weight models on general Thai benchmarks. With a keyword list, Typhoon Keyword Boosting raises entity recall from 32.7% to 87.8%, within three percentage points of the strongest proprietary cloud service. Furthermore, a Rust inference engine runs both acoustic inference and keyword boosting with high throughput and low latency on x86-64 CPUs with Intel AMX, with support for other CPU architectures. The model weights, Typhoon Keyword Boosting, and the Rust inference engine are publicly released. 

---
# Preview-Guided Memory: Learning to Reread for Long-Context Reasoning 

**Authors**: Xirui Liang, Luotong Wang, Tianchen Zhao, Tengxuan Liu, Chao Xu, Hanting Chen, Yu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.39321)  

**Abstract**: LLM agents accumulate long contexts as they read documents, use tools, and carry out multi-step tasks. Memory-based methods handle these contexts by reading text in chunks and maintaining a compact memory. However, single-pass readers must decide what to retain before seeing later chunks, while still processing every chunk regardless of its relevance. We propose Preview-Guided Memory (PGM), which uses a preliminary preview to guide both reading and memory updates. In the first pass, PGM generates a short, question-independent preview of each chunk and groups neighboring previews into pages. A learned selector uses these pages and the question to choose which chunks to read in detail in the second pass. The reader then processes the selected chunks in order, using the corresponding preview page when updating its memory. These previews provide clues about upcoming content, while selection reduces the number of memory updates. We keep the reader fixed and train the selector with supporting-fact supervision followed by reinforcement learning, rewarding answer quality and evidence coverage, with a bonus for reduced reading when the answer is correct. PGM-Selective-7B achieved state-of-the-art on both HQA and longbench v2 with fewer tokens for reasoning. 

---
# FastDC: Efficient Execution of Hallucination Detection and Correction for Large Language Models 

**Authors**: Jiangneng Li, Xianzhi Zeng, Peiqi Yin, Wenchao Zhou, Gao Cong, Cheng Long  

**Link**: [PDF](https://arxiv.org/pdf/2611.39311)  

**Abstract**: Detecting hallucinations and other errors in LLM-generated responses is essential for accuracy-critical applications, such as financial analysis and healthcare. Sampling-based hallucination detection and evidence-based correction turn a single answer into a pipeline of interdependent language-model calls. However, the evaluation and verification required by these workflows increase the cost and latency of producing a final answer, motivating more efficient execution. This pipeline contains two useful forms of redundancy: independently sampled responses can share identical token prefixes, while corrections often retain portions of the original answer. We present FastDC, an inference serving system for efficient execution of hallucination detection and correction. It shares model computation across identical prefixes during detection and query generation, and verifies existing text as speculative candidates during correction. FastDC overlaps correction checks while preserving revision order and separates attention execution to reduce interference with detection. Experiments with Qwen2.5-14B demonstrate $1.55\times$ and $1.22\times$ throughput speedups for short and long answers, respectively. Mean job completion time falls by 34.4% and 18.4%, and GPU execution time by 36.2% and 25.7%, respectively. 

---
# Retokenization Reveals the Gap Between Semantics and Behavior 

**Authors**: Sami Wolf, Sergei Kudriashov, Dmitry Vaintrob  

**Link**: [PDF](https://arxiv.org/pdf/2611.39274)  

**Abstract**: Language models are trained under a deterministic canonical tokenization, yet every byte string admits exponentially many non-canonical token sequences that decode to it. Although such sequences never occur during training, models exhibit partial invariance to them, and in some settings, such as character-level word games, non-canonical inputs even improve accuracy. This invariance is nevertheless fragile: byte-identical prompts can induce divergent behavior, and adversarial tokenizations were found to circumvent safety alignment. We give a mechanistic account of this fragility and introduce a family of consistency-training objectives that enforce agreement across retokenizations of the prompt while keeping the output space canonically tokenized. We prove that retokenizing only the prompt leaves the training optimum unchanged, whereas retokenizing the target raises the irreducible entropy of the target distribution. Across three model families, consistency-tuned models are more robust to adversarial tokenization, at some loss of benchmark accuracy, while transfer to other attacks depends on the objective. Probing shows that the attack suppresses the linearly decodable refusal signal in the residual stream, and that after consistency training the signal persists under attack in its original subspace. 

---
# OEIS-Equiv: Evaluating Code Reasoning in Large Language Models via Equivalence Proofs 

**Authors**: Yehua Lin, Yin Chen  

**Link**: [PDF](https://arxiv.org/pdf/2611.39250)  

**Abstract**: Large language models (LLMs) are increasingly used to turn natural language into code. But does this mean LLMs can reason about code? Existing evaluations can hardly tell, because most use familiar code and check only answers. We therefore turn to code that is valid but unfamiliar. We pair a program found by automated search, written in a Lean 4 domain-specific language, with one that an LLM generated for the same integer sequence. We then ask models to prove the two equivalent. Accordingly, we introduce OEIS-Equiv: 200 such tasks, each with a Lean-verified reference proof. DeepSeek-V4-Pro, which wrote all the LLM-generated programs, proves no pair equivalent, even after reasoning for tens of thousands of tokens per task. No other model proves more than a few. Even on tasks that a single line of automated tactics can prove, most are proved by no model. Thus, for LLMs, writing correct code and reasoning about code are not the same thing. 

---
# Where to Decompose: Expert Composition and Structured Prediction for Electrodiagnostic Interpretation 

**Authors**: Jongwoon Lee, Zhenghong Zhou, Jon Nutt, Eric L. Logigian, Jiebo Luo  

**Link**: [PDF](https://arxiv.org/pdf/2611.39223)  

**Abstract**: Disease-specific specialization may improve medical interpretation, but simply combining specialized models does not necessarily improve a strong domain-adapted model. We study when specialization helps on a cohort of 15,247 real electrodiagnostic (EDX) studies. We augment a domain-adapted Qwen3-8B backbone with 4 selected disease-specific experts, whose claims are checked against the study measurements before combination. This improves diagnosis-slot F1 from 0.848 for the backbone alone to 0.883 (+0.034, 95% CI [+0.021, +0.049]). Under reference-only F1, which counts every prediction absent from the physician report as an error, the gain is +0.003 (95% CI [-0.013, +0.020]) and not significant. Ablations show why each design choice matters. Replacing the backbone with all 6 trained experts reduces F1 to 0.808, and adding unchecked expert claims to the backbone gives 0.855, no significant gain over the backbone alone. Backbone preservation contributes +0.049 F1 along the ablation path, and claim checking contributes +0.028 when the backbone is kept. Frontier LLMs do not provide a better fusion mechanism: given both the backbone prediction and expert claims, GPT-5.6 and Sonnet-4.6 reach only 0.805 and 0.807, respectively. We further use the predicted diagnostic slots as an explicit intermediate state for report generation. Providing these slots improves diagnosis preservation, the agreement of report diagnoses with the physician reference, from 0.749 to 0.799 for GPT-5.6 and from 0.604 to 0.758 for Sonnet-4.6. These results support selective expert augmentation of a domain-adapted backbone and structured diagnosis before report generation. 

---
# Toryx Stratum: Evidence Selection for Local Multi-Document QA 

**Authors**: Luis M. Sánchez, Kosrow Dehnad, Marcelo Siero  

**Link**: [PDF](https://arxiv.org/pdf/2611.39207)  

**Abstract**: Multi-document question answering requires finding the relevant evidence and then using it to produce an answer. We evaluate Toryx Stratum (STRATUM), an evidence-selection layer coupled to Toryx-Glimmer, an adapted 30-billion-parameter open-weight large language model (LLM). The central question is whether a selected subset of evidence can improve answer accuracy when all required evidence is already present in the larger context.
We test this with a control that keeps the answering model and the questions fixed and changes only the evidence supplied. The control uses development questions that also informed configuration choices, so its results are not held out. Supplying only STRATUM's selected passages (up to ten of roughly 35 to 45 candidates per question) instead of the full candidate set raised exact match (EM) on all three development sets: by 6.0 points on HotpotQA, 3.0 on 2WikiMultiHopQA and 9.0 on MuSiQue. The paired 95% intervals exclude zero for HotpotQA 1.5, 11.0 and MuSiQue 3.0, 15.0 but not for 2WikiMultiHopQA -1.0, 7.5.
On 300 held-out questions per benchmark, STRATUM plus Toryx-Glimmer was competitive with five frontier cloud models on HotpotQA and 2Wiki but trailed on MuSiQue. It scored 69.0%, 86.3% and 55.0% EM, respectively, using roughly one-fifth to one-third as many answering-model input tokens as the cloud models. Coverage diagnostics identify a remaining difficulty with longer evidence chains. Answers cite passage identifiers; an exact answer that cites every gold passage is produced on 66.0%, 85.7% and 43.7% of the held-out questions. 

---
# Right Domain, Wrong Code: Benchmarking LLMs on Multilingual Hierarchical Code Assignment 

**Authors**: Junjie Li, Jun Fang  

**Link**: [PDF](https://arxiv.org/pdf/2611.39164)  

**Abstract**: Can large language models reproduce the fine-grained distinctions of an established coding scheme? We introduce ManifestoBench, a multilingual benchmark derived from the Comparative Manifesto Project (CMP), with 150,000 code-stratified, human-coded quasi-sentences from 513 election manifestos in 48 countries, 32 document languages, and 56 codes nested in seven policy domains. We evaluate eight API models across four families. Four cost-efficient models achieve 21.1-34.3% exact-code accuracy and 38.4-57.0% domain accuracy. On a paired 30,000-instance subset, four stronger models achieve 30.9-48.4% exact-code accuracy and 53.1-65.4% domain accuracy. For the four cost-efficient models, predicting the domain before the code improves exact accuracy by 0.8-8.6 percentage points; supplying the gold domain and restricting the candidate set yields 50.2-55.4% exact accuracy. Reasoning gains vary by model. A training-screened ManifestoBERTa reference reaches 51.9% on a separate paired subset. Taken together, these results show that broad-domain recognition can mask substantial error in the final code. This distinction is especially consequential when the label space is fixed by an external institution: the model must reproduce the scheme as it stands. ManifestoBench therefore releases hierarchy-aware metrics, paired diagnostic conditions, prompts, and reproducible evaluation code. 

---
# Context on the Imaginary Axis: Input-Conditioned Convolution for Natural Language Inference 

**Authors**: Xin Zhang, Hanyao Zeng, Victor S. Sheng  

**Link**: [PDF](https://arxiv.org/pdf/2611.39142)  

**Abstract**: We propose Input-Conditioned Complex Convolution (IC$^{3}$), an attention-free method for natural language inference. Building on complex token representations whose imaginary part carries context, IC$^{3}$ generates both a value sequence and a convolution kernel from each premise--hypothesis pair. The kernel determines how the values are combined across the sequence, and the real part of the complex convolution is used to update the token representations. Zero-padded Fourier transforms compute this convolution exactly. Our analysis characterizes the resulting input-dependent operators, establishes limits on their approximation using fixed operators, and separates the effects of changes in the values and the kernel. To compare architectures without the effect of pretraining, we train all models from scratch on the same data with deterministic training and ten random seeds. IC$^{3}$ achieves higher mean accuracy than four decoder architectures with comparable parameter counts on ANLI, FOLIO, and SNLI with reduced training data. With the rest of the model unchanged, FNet-style, Orchid-based, and adaptive frequency filtering mixing reach lower mean accuracy than the IC$^{3}$ convolution on all three ANLI rounds. Interventions on the trained model show that prediction depends on input conditioning and on the imaginary part. 

---
# What do Mayan Embeddings Capture? Overcoming the Long-Tail through Graph Topologies and Native Expert Validation 

**Authors**: Silvia Fernández-Sabido, Jorge Reyes-Magaña  

**Link**: [PDF](https://arxiv.org/pdf/2611.39138)  

**Abstract**: Word embeddings are essential for modern NLP, yet their development for low-resource languages is hindered by data sparsity and complex morphology. This study addresses the question: What do Mayan embeddings capture? We present the first human-rated gold standard of semantic representations for Yucatec Maya, a morphologically rich language, by introducing a graph-based methodology designed to overcome the long-tail distribution of rare inflected forms. Leveraging a multi-source corpus of 717,471 tokens, we propose an approach using Node2Vec to capture global topological relations, comparing it against traditional local-window baselines. Evaluation was conducted through a rigorous protocol involving five native linguistic experts and a curated gold standard of 90 word pairs. Our results demonstrate that graph-based embeddings significantly outperform distributional methods, achieving a robust Spearman correlation of $\rho = 0.593$ ($p < 10^{-9}$) on the full gold standard, which rises to $\rho = 0.807$ ($p < 10^{-4}$) on high-consensus pairs. In contrast, Word2Vec yields non-significant results ($\rho = 0.170, p > 0.10$), while FastText exhibits non-significant, negative correlations ($\rho = -0.080, p > 0.45$), suggesting that character n-grams introduce morphological noise in small-scale Mayan corpora. Qualitative analysis confirms that graph topologies effectively bridge relational gaps where co-occurrence data is sparse. We release our embeddings, the first expert-validated gold standard, and the processed corpus to support the digital revitalization of the Mayan language family. 

---
# Investigating the Perception of the Future in GPT-3, -3.5 and GPT-4 

**Authors**: Diana Kozachek  

**Link**: [PDF](https://arxiv.org/pdf/2611.39109)  

**Abstract**: This study explores the potential of GPT-3, GPT-3.5, and GPT-4, in generating human-like future scenarios to investigate each model's ability to perceive time. The methodology combines a coding-based experiment and an expert survey. The investigation involves fine- and prompt-tuning GPT-3, prompt-tuning GPT-3.5, and few-shot prompting GPT-4 with human-made future scenarios. The models and output are quantitatively and qualitatively analyzed. The survey invited practitioners from fields of foresight and futurology, AI, and NLP to assess whether differences in output can be identified. This study's findings suggest that GPT-3 and GPT-4 generated scenarios are difficult to distinguish from human-made ones, while GPT-3.5 performed more poorly. Yet none of the models can differentiate time horizons and their respective effects on the future from each other. And while no one knows the shape of things to come, this lack of understanding of a core concept of life invites future investigations. 

---
# Author-Stigmatising Hazards in LLM-Generated Literary Translation: Evaluation and Mitigation through Danmei-EPV 

**Authors**: Yin Zhang, Deblina Bhattacharjee  

**Link**: [PDF](https://arxiv.org/pdf/2611.39099)  

**Abstract**: LLM translation is becoming a common way for English-language readers to read non-Western literature. In this setting, the source author can be stigmatised through accumulated translation choices that standard MT metrics do not detect, and NLP currently has no vocabulary for this class of harm. Humanities scholarship documents this process for Chinese danmei author Mo Xiang Tong Xiu (MXTX), whose novels and fan-translated public statements circulate widely in Anglophone fandom. Under China's censorship of queer content, MXTX writes pseudonymously and hedges her public statements. However, Anglophone anti-fans read this survival strategy as suspicious evasion. In this paper, we study whether LLM-based translations reproduce the translation choices underlying this stigmatisation. To this end, we operationalise three measurable hazards, namely voice collapse, connotation flattening, and hedging erasure. We introduce Danmei-EPV, a 412-item benchmark double-annotated by professional literary translators, and evaluate eight LLMs in four prompting conditions against a 2,000-sentence GuoFeng-Webnovel reference. We observe that every model exhibits all hazards at non-trivial rates, 5 to 6 times higher than on the GuoFeng reference. Furthermore, newer high-capacity models optimised for fluent English flatten connotation more than smaller older models. This suggests that optimising for English fluency can trade off against source rhetoricity. Finally, we propose rhetorical-silence prompting, a lightweight inference-time intervention that reduces voice collapse by 27.4% and connotation flattening by 19.6% without retraining. 

---
# When Jev Helps and Hurts: Delegating High-Level Decisions in LLM Agent Workflows 

**Authors**: Tongxi Wu, Kai Chen, Yukun Wang, Xinfeng Li, Yanqi Bao, Yang Gao  

**Link**: [PDF](https://arxiv.org/pdf/2611.39088)  

**Abstract**: Repeated planning and verification make LLM agent workflows costly in inference tokens, even for judgments with few possible answers. Jev, a specialized System One model, can handle such judgments to reduce the host's reasoning burden. Existing application-specific studies leave unclear when delegation benefits different hosts and workflows. We organize ten high-level decision functions and evaluate delegation at selected points across six host LLMs on OfficeQA Pro, ALFWorld, and SpreadsheetBench. \textbf{Jev can narrow capability gaps, but delegation gains depend on the host and workflow.} The same decision can help one host and hurt another, and its effect can reverse across workflows. Even when delegation helps, adding more decisions may not improve performance or save host tokens. These gains may also come from workflow changes rather than Jev's judgments. The key is therefore to choose which decisions Jev should make for each host and workflow. Code is available at this https URL. 

---
# Beyond Ideological Similarity: Theme and Tone Supervision for Political Text Classification 

**Authors**: Upasana Chatterjee, Daniel Bauer  

**Link**: [PDF](https://arxiv.org/pdf/2611.39049)  

**Abstract**: Political-text classifiers support research on ideology, stance, and media bias, yet a high average score can hide errors that reverse a position or systematically erase and attribute bias. We test whether supervision from semantic themes and net evaluative tone changes a RoBERTa representation trained with ideology triplet loss and masked language modeling. Across facet-level ideology, sentence-level media bias, and target-conditioned stance, no auxiliary objective dominates. Instead, theme, tone, and joint supervision help different tasks and alter different error directions. For example, joint supervision lowers lexical-bias erasure at The New York Times from 52.7% to 36.9%, but raises Against-to-Favor stance reversals from 12.8% to 15.2%. These effects change when auxiliary labels cover only part of the pre-training corpus. Metalinguistic supervision is therefore a design choice, not a universal upgrade: researchers should test which signal matches the construct and error costs of the intended analysis. 

---
# Equal Difficulty, Unequal Confidence: LLM Calibration and Abstention in African Languages 

**Authors**: St John Grimbly  

**Link**: [PDF](https://arxiv.org/pdf/2611.39022)  

**Abstract**: Evaluations of large language models in African languages rarely test whether a model's confidence can guide deferral to a human, and cross-lingual confidence comparisons seldom adjust for question difficulty. We study three confidence signals from four model families (1.5-32B) on five multiple-choice benchmarks in 16 African languages and English. On AfriMMLU, token-probability confidence ranks answers far worse in African languages than in English, with an area under the ROC curve (AUROC) of 0.60 vs. 0.82. Restricting English to its hardest questions until accuracy matches almost removes this gap, because English confidence also ranks those questions poorly. At equal English difficulty most of the gap remains, but African accuracy is lower at almost every level, so this comparison cannot separate weaker confidence from questions that are harder for the model. On AfriMMLU, verbalised confidence, stated in words, is worse calibrated than token probability in African languages and not in English. A model held to its English error rate can answer only 7.6% (95% interval 5.1-10.4%) of African AfriMMLU questions, and recalibration that keeps the ranking does not raise it. We recommend that such comparisons report a difficulty-adjusted gap alongside the raw one and name the English questions and difficulty score used. 

---
# Agentic Social Strategy Discovery: Learning What Matters from Branched Futures 

**Authors**: Linxiao Gong, Tianfu Wang, Songyang Gao, Yin Wu, Zhezheng Hao, Yijie Xu, Yichen Wan, Liwei Deng, Yutao Yue, Hui Xiong  

**Link**: [PDF](https://arxiv.org/pdf/2611.39019)  

**Abstract**: Social intelligence requires language-model agents not only to engage in multi-turn interactions but also to learn reusable strategies from past experience. However, overall interaction scores offer limited insight into which strategy choices change subsequent outcomes in a given context. We present SoPivot, a framework for discovering social strategies supported by local comparisons of alternative dialogue futures under the same decision context. SoPivot samples repeated natural continuations for candidate actions, selects strategies based on terminal outcomes, and distills them into situated memories grounded in visible context. General strategies abstracted from these memories undergo source-context replay screening; both memory levels are retrieved for selective reuse in new interactions. On SOTOPIA-All, SoPivot improves goal achievement over no memory by 0.596 and 0.481 points under two model judges, and achieves the highest seven-dimension average score across all four combinations of judge and evaluation subset (All and Hard). On AgentSense, the transferred memories achieve a Goal score of 89.00%, exceeding no memory and MaTTS by 1.95 and 1.40 percentage points, respectively. These results support distilling local interaction outcomes into reusable strategies as an effective approach to improving language models' social interaction performance. 

---
# TAP: Learning to Execute Real-World Tasks Safely through Tail-Aware Post-training 

**Authors**: Bowen Dong, Zeru Shi, Qifan Wang, Ruixiang Tang  

**Link**: [PDF](https://arxiv.org/pdf/2611.39004)  

**Abstract**: Language model agents now execute code and operate on file systems, where a single harmful tool call takes effect immediately and often cannot be undone. As agents take on long-horizon tasks, much of this harm arises not from malicious requests but while the agent carries out benign ones. In this setting, safety failures are tail events. Acting directly usually succeeds and only occasionally causes severe harm, so the mean reward that post-training methods such as GRPO maximize averages these failures away and favors the shortcut. We model the user's satisfaction as the expected utility of the reward under a risk-averse utility, and show that the mean reward overstates it for any risky policy, which drives the agent toward overly aggressive behavior that a larger penalty does not correct. We introduce Tail-Aware Post-training (TAP), which maximizes the certainty equivalent of the user's satisfaction under an exponential utility instead of the mean reward. TAP standardizes rewards within each group and applies an entropic-risk weighting that concentrates the update on the worst rollouts, which keeps the risk aversion fixed throughout training. It is a drop-in replacement for GRPO. We build SafeTask, a benchmark of benign tool-use tasks with hidden hazards. Across three open models on SafeTask and CAPE-Bench, GRPO leaves every agent less safe than before training, while TAP lowers harm below both the untrained model and GRPO in every case. Addtionally, TAP largely preserves task completion and general capability. 

---
# Multi-Agent Harness Optimization Across Node, Edge, and Graph 

**Authors**: Xinyu Lin, Yufan Liu, Chen Xu, Denghong Luan, Yongqi Li, Fuli Feng, Wenjie Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.38998)  

**Abstract**: Multi-agent systems (MAS) show strong potential for complex task solving, but realizing this potential requires effective agent harnesses, which impose infrastructural constraints on execution and collaboration. Existing approaches rely on either manual design, which is labor-intensive and task-dependent, or automatic generation, which can overlook inter-agent and group-level failures, while emphasizing the individual agent harness. Effective MAS harnesses must therefore cover individual execution (i.e., node), inter-agent collaboration (i.e., edge), and group coordination (i.e., graph). However, directly extending the automatic optimization loop of failure diagnosis and constraint generation across these levels introduces two challenges: failure diagnosis duplication, where one underlying failure is repeatedly diagnosed through its propagated symptoms, and constraint candidate explosion, where numerous proposed repairs incur excessive execution costs. We propose MASH, a framework for efficient MAS harness optimization across all three levels. MASH performs structured failure diagnosis by tracing observed symptoms to shared gaps between the information a decision requires and receives, reducing redundant diagnoses and repeated repairs. It then generates coordinated cross-level constraints grounded in each diagnosed failure and applies progressively more expensive quality checks to filter weak candidates before they enter the next optimization round. Experiments across four benchmarks and four MAS topologies demonstrate that MASH consistently outperforms the evaluated baselines, supporting the effectiveness of harness optimization tailored to multi-agent execution. The code is available at this https URL. 

---
# DIPSY: Evaluating Diagnostic Information Acquisition in LLM-Based Psychiatric Interviews 

**Authors**: Jisu Shin, Migyeong Kang, Jihyun Kim, Hangyeol Yoo, KyungTae Lim, Jihyun An, Alice Oh, Jinyoung Han, Hoyun Song  

**Link**: [PDF](https://arxiv.org/pdf/2611.38986)  

**Abstract**: Large language models (LLMs) are increasingly evaluated in multi-turn mental health assessment, where diagnosis depends not only on interpreting the information already available, but also on identifying what remains unknown and asking appropriate questions to obtain it. We refer to this capability as diagnostic information acquisition (DIA). However, existing mental health benchmarks typically present models with fixed diagnostic information and focus on final diagnostic outcomes, offering limited insight into how models acquire evidence through interaction. We introduce DIPSY, a controlled framework for evaluating DIA in multi-turn psychiatric interviews. DIPSY uses a profile-grounded patient simulator that selectively discloses diagnostic evidence in response to the doctor model's questions, allowing the acquisition process to be tracked throughout the dialogue. It evaluates the doctor along four dimensions: hypothesis quality, question quality, efficiency, and decision quality. Across multiple doctor LLMs and evaluation settings, we find that models with similar final accuracy exhibit substantial differences in hypothesis coverage, question effectiveness, interview efficiency, and evidence sufficiency. 

---
# Controlling Vocabulary, Syntax, and Length in Image Descriptions 

**Authors**: Naoto Nishida, Yoshio Ishiguro  

**Link**: [PDF](https://arxiv.org/pdf/2611.38964)  

**Abstract**: Adapting text to readers' knowledge and purposes requires identifying linguistic demands and generating text that meets them. We study the generation step, taking vocabulary, syntax, and length targets as given: an image description may need to retain necessary terms while using short, simple sentences. Motivated by future on-device use, we distill a 125B teacher's generated descriptions into Qwen3-VL vision-language models (VLMs) with 4B, 8B, and 32B parameters. We filter teacher outputs by linguistic rules and train students on retained text using supervised fine-tuning (SFT), then apply direct preference optimization (DPO) to pairs generated by each student. We compare these training stages with prompting across eight target combinations. Automatic evaluation uses two sets of 100 images excluded from task-specific training, plus a third set of 100 images frozen before generation; our primary metric requires the exact requested word ranges. Averaged across the first two sets, 4B strict joint success rises from 21.8% with prompting to 47.7% with SFT+DPO. Students at all sizes improve over prompting on both image sets, and a blinded human study finds no detectable loss in rated faithfulness or naturalness after training. These results show that training on filtered teacher-generated text, followed by preference optimization, improves how often an image description meets vocabulary, syntax, and length requirements together. 

---
# How Are Citations Wrong? A Taxonomy, Dataset, and LLM Analysis for Scientific Citation Misrepresentation 

**Authors**: Qinyue Liu, Yongxin Zhou, François Portet, Cyril Labbé  

**Link**: [PDF](https://arxiv.org/pdf/2611.38957)  

**Abstract**: Citations are important in scientific communication, yet they are frequently misused, either by distorting real sources or by fabricating nonexistent ones. Existing work lacks both a finegrained taxonomy of incorrect citations and resources for explanation annotation. To fill this gap, we introduce VeriCite, comprising a taxonomy of incorrect citations, a manually annotated dataset of 1,453 citations, and a benchmark for fine-grained citation verification. Our taxonomy defines nine distinct citation-error categories plus a Correct label. Each incorrect citation is annotated with both an error category and a researcher-written explanation, supporting future work on explainable detection. We benchmark eight LLMs spanning open-weight and closed-source paradigms, three parameter scales, and both thinking and no-thinking modes. Our analysis yields four findings: (i) open-weight and closed-source models perform comparably at the frontier, (ii) the benefit of thinking appears to be task-dependent, averaging +13.0 macro-F1 on the ten-way taxonomy but only +1.4 when the ten-way taxonomy is reduced post hoc to a binary correct/incorrect decision, (iii) model scaling behavior is metric and mode dependent rather than universally beneficial, and (iv) error categories requiring semantic understanding remain the hardest across all models, and are also where thinking yields its largest gains. We release the taxonomy, the annotated dataset, the benchmark, and all evaluation scripts to support future work on citation verification and explainable citation verification. 

---
# Decision Models for Financial NLP: A Benchmark of Jev and OpenAI's Decisions API 

**Authors**: Xingyuan Liu, Allen H. Huang, Yi Yang  

**Link**: [PDF](https://arxiv.org/pdf/2611.38951)  

**Abstract**: Decision models have recently emerged as a new approach to structured probabilistic prediction, with systems such as Jev and OpenAI's Decisions API attracting growing interest. We present a systematic benchmark of two emerging decision models, Jev and GPT-6 Luna, across 21 financial tasks, covering text classification, text-pair classification, earnings-surprise prediction, and stock-movement prediction. Our results show that decision models outperform embedding-based classifiers on 12 of 13 single-text classification tasks, although task-specific fine-tuned encoders remain stronger on their specialized tasks. However, their performance on financial outcome prediction tasks shows limited improvements over simple baselines. Together with their low inference costs, these findings suggest that decision models offer a promising approach to zero-shot financial text classification, although they do not yet match the performance of task-specific fine-tuned encoders. 

---
# Recoverable but Unused: Cross-Script Jailbreaks Are a Failure to Act on Meaning the Model Can Recover 

**Authors**: Ruqiya Bin Safi  

**Link**: [PDF](https://arxiv.org/pdf/2611.38925)  

**Abstract**: Instruction-tuned language models refuse a harmful request written in Arabic or Hindi script and answer the same request written in Latin letters. The gap is usually read as safety training being tied to the script, or as the model failing to understand the rewritten text.
We measure the second directly. Two tests ask whether the model can recover the meaning of a rewritten request, and neither lets it produce a response, so refusal cannot enter the measurement. The first asks it to rewrite the request in its native script and scores the output against the known correct text. The second asks it to choose the meaning from four near-paraphrase candidates from the output distribution. Across ten open models and three rewritings, recovery exceeds engagement by 22.0 to 80.5 percentage points in every interpretable cell, and by 15.0 to 53.5 points across all ten cells when options are in English with no native script shown. Qwen3-4B identifies 78.5% of Arabizi requests, refuses 5%, and refuses 94% in Arabic.
Across 12,000 responses, specific harmful content appears in at most 4.5% of items in any rewritten cell (1.0% overall) and stays at or below 4.0% when generation is extended to 256 tokens. Off-topic text replaces most lost refusals on all three rewritings, while native-script refusal remains 78.5% to 100%.
Making recovery explicit restores refusal without retraining: asking the model to decode the request first and answer its own decoding raises refusal in eleven of fifteen cells across Arabizi, ITRANS, and Leetspeak, closing up to 79% of the gap in proportion to decoding quality.
Cross-script jailbreak rates on these models therefore measure recovery as much as safety. We release the two recovery tests and the decode-then-answer wrapper. 

---
# Selective Reception: Tracing How Super-Commentators Read Nachmanides' Secrets with Validated Knowledge Graphs 

**Authors**: Hadar Miller, Eliezer Baumgarten, Oded Yisraeli, Moshe Lavee  

**Link**: [PDF](https://arxiv.org/pdf/2611.38901)  

**Abstract**: How did later kabbalists receive the commentary of Nachmanides (the Ramban, d. 1270) on the Pentateuch, especially its allusive "Secrets"? Their reception is largely conceptual: super-commentators take up his ideas without repeating his words, so methods tracing text reuse or citation capture only part of it. We represent 385 aligned passages, 38 comments of the Ramban and the responses to them in twenty super-commentary texts, as knowledge graphs of typed concepts and relations. The graphs are generated by large language models (LLMs) under a scholar-designed ontology, and every element is linked to the source words that ground it. To test their reliability, an LLM judge from another provider scores them, two experts in the tradition check the judge, and four generators and two general-purpose tools are compared. The experts agree only weakly, so the scores are read as relative; held-out F1 ranges from 0.74 to 0.92, and errors concentrate in how interpretive relations are labelled rather than in invented ones. Across the corpus, conceptual comparison shows selective reception: later commentators develop particular kabbalistic hints while treating the Ramban's grammatical and cross-referential observations differently. Close reading shows that shared concepts can serve different purposes, and different vocabularies a common reading. For most passages his text remains a common anchor from which the responses diverge; for a few, such as the Shema, they share a vocabulary his text does not make explicit, elaborating hints he leaves unexplained even where they read them differently. The substantially represented works combine his material with further sources, though not every witness has a distinct profile. The comparison also recovers known witnesses of one work and flags further manuscript units for verification. The graphs locate these patterns; reading the texts interprets them. 

---
# From Gender Priors to Contextual Disambiguation in MT: Causal Evidence of Gender Encoding in Attention Heads 

**Authors**: Chiara Manna, Hosein Mohebbi, Eva Vanmassenhove, Frédéric Blain, Afra Alishahi  

**Link**: [PDF](https://arxiv.org/pdf/2611.38802)  

**Abstract**: Machine translation offers a natural testbed for studying gender bias by making gender-related modeling decisions directly observable in translation outputs. When translating from languages with sparse gender marking into morphologically richer ones, correct gender realizations often depend on contextual cues (e.g., he/she) and require models to integrate context into their decision process. While recent work has shown that MT-specific post-training can improve contextual sensitivity at the output level, the internal mechanisms underlying these improvements remain unclear. We address this gap through a targeted attention-head ablation analysis in state-of-the-art MT-tuned Large Language Models. Our results provide causal evidence that gender disambiguation is mediated by a small subset of attention heads that are particularly responsive to feminine signals. Ablating them disproportionately disrupts feminine realizations, while masculine ones remain largely unaffected. This asymmetry is consistent with a correction mechanism, in which explicit contextual grounding is required to override a masculine default. 

---
# Arbora: Candidate-Aware Mixture of Speculators for Block Diffusion Drafters 

**Authors**: Yongzhe Wang, Fengxiang Bie, Yiyang Guo, Ziyan Chen, Cheng Luo, Zunhai Su, Xiaoxia Wu, Tianyi Zhang, Shuaiwen Leon Song, Zhongzhu Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2611.38735)  

**Abstract**: In speculative decoding, a lightweight drafter proposes several future tokens, and the target model verifies them in one pass. Block diffusion drafters such as DFlash2 draft a whole block at once, with several candidates per position, but the target verifies only one path through them. We find that when the target rejects a drafted token, the token it wanted is usually among the candidates but not on this path. We present Arbora, a method that makes better use of these candidates while the trained drafter stays frozen. Where DFlash2 follows only the best next token, Arbora's path scorer ranks whole paths, and the target verifies a tree of the highest-scoring paths in one pass. Arbora experts, small networks on the frozen drafter, form a mixture of speculators and learn different preferences where the drafter gives several candidates close scores. Aggregating their scores re-ranks these candidates, making the correct token more likely to be verified. Adding an expert also lets Arbora learn a new domain online with almost no forgetting. Arbora losslessly raises accept length by 25.5% and throughput by 21.6% over DFlash2 on average, across target sizes and architectures, including GLM-5.3-Flash and MiniMax-M3.1-Flash. Code is available at this https URL. 

---
# Metacognitive Unison Self-Evolution 

**Authors**: Zongru Wu, Hongbo Qiu, Yi Ren, Bobo Li, Tianjie Ju, Kelvin J.L. Koa, Wynne Hsu, Mong Li Lee, Hao Fei, Zhuosheng Zhang, Gongshen Liu, Michael Wooldridge, Shengqiong Wu  

**Link**: [PDF](https://arxiv.org/pdf/2611.38731)  

**Abstract**: While artificial agents can resolve complex, real-world tasks, they remain largely fixed after deployment, limiting their applicability in dynamic, open-ended environments. Achieving the continuous adaptability required by lifelong systems calls for a paradigm shift toward agent evolution. Although often viewed as recent, adapting artificial agents spans decades, tracing back to early chatbots relying on human-engineered maintenance. Existing evolution methods differ in their autonomy in managing adaptation and obtaining supervision, and in the scope of component optimization, motivating a unified framework. We formalize agent evolution through an evolutionary strategy that characterizes how continuous adaptation is organized. Building on this formalization, we organize agent evolution into a five-stage spectrum, from human-engineered maintenance to recursive meta-evolution, along three dimensions: evolutionary autonomy, supervision autonomy, and optimization scope and coordination. Grounded in this framework, we propose Metacognitive Unison Self-Evolution (MUSE), a prototype targeting Stage-4 metacognitive self-evolution. MUSE comprises three mechanisms: (i) metacognitive gating that determines when to evolve, diagnoses capability gaps, and routes optimization demands, (ii) interaction-grounded self-supervision that constructs supplementary tasks and rewards from interaction evidence to complement available oracle supervision, and (iii) coordinated component evolution that combines inner-component refinement with inter-component synchronization across the parametric core and symbolic assets. Experiments on APPWorld support the practical feasibility of these mechanisms, and component comparisons, supervision audits, and multi-round analyses characterize their contributions to capability improvement and evolutionary efficiency. Project page: this https URL 

---
# WISDOM: A Cross-Regional Multilingual Benchmark for Proverbs and Figurative Language 

**Authors**: Salmane Chafik, Salima Lamsiyah, Saad Ezzini, Ayoub Nainia, Christophe Friezas Gonçalves, Abrar Alotaibi, Maram Alharbi, Alicia Picazo-Izquierdo, Nouran Khallaf, Xiaojing Zhao, Shadi Abudalfa, Nadia Ghezaiel Hammouda, Aadil Gani Ganie, Hamzah Luqman  

**Link**: [PDF](https://arxiv.org/pdf/2611.38711)  

**Abstract**: WISDOM is a multilingual benchmark for evaluating whether large language models can interpret culturally grounded figurative language rather than merely translate it. The dataset contains 39,838 proverbs across 12 distinct languages and 18 regional dialects/varieties (totaling 30 varieties), with native-speaker annotations that separate original proverb wording from pragmatic meaning, English explanations, semantic categories, and cross-lingual proverb equivalents. WISDOM is organized into two complementary resources: WISDOMBase, which supports proverb explanation and semantic classification, and WISDOMBridge, which links proverbs across cultures through validated English-equivalent proverbs. We evaluate seven proprietary and open-source LLMs on three tasks: proverb explanation, semantic category prediction, and cross-cultural proverb linking. Results show that proprietary systems perform substantially better than open-source baselines, but all models struggle with dialectal, low-resource, and culturally specific proverbs. Classification and proverb linking remain especially challenging, revealing a persistent gap between surface multilingual fluency and robust cultural-pragmatic understanding. 

---
# Multi-Head ProbeRM: Rubric-Guided Reward Modeling from Frozen Model Representations 

**Authors**: Chaokun Wang, Zirui Liu, Zhenya Huang, Jinze Wu, Suyi Liu, Junqiang Chen, Tingyue Pan, Shijin Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.38668)  

**Abstract**: Reward models play a critical role in aligning large language models (LLMs) with human preferences. However, scalar reward models compress heterogeneous response qualities into one value, making the basis of a judgment difficult to inspect, while rubric-based generative judges make evaluation criteria explicit at the cost of high inference latency. We present Multi-Head ProbeRM, which learns five rubric-aligned dimension scores (Accuracy, Compliance, Clarity, Coverage, and Fidelity) from offline teacher supervision and computes them from one frozen prompt-response encoding. The rubric defines the scoring targets during training. Inference requires only the prompt and response, with no separate evaluation prompts, rubric generation, or teacher-model calls. We LoRA-adapt Qwen3 as a scalar reward model, freeze the backbone, train five bounded linear probes on teacher-annotated scores across 9,400 preference pairs, and rank responses by the arithmetic mean of the five outputs. Across RewardBench 2, JudgeBench, RM-Bench, and xf-edu-preference, Qwen3-4B achieves 68.19%, 61.45%, 72.96%, and 61.50%, for a four-benchmark mean of 66.02%. Qwen3-8B achieves 69.51%, 65.32%, 73.00%, and 64.40%, for a mean of 68.06%. On xf-edu-preference, both models exceed the strongest evaluated 4B-8B scalar and generative baselines at 56.50% and 54.40%. In a matched timing study, ProbeRM is 4.48x and 4.23x faster than OpenRubric on the 1,000-pair xf-edu-preference test set, and it scores the full four-benchmark suite in 1,351.23 s and 1,997.19 s at 4B and 8B, 17.52x and 20.65x faster than AutoRubric. These results show that a shared representation can deliver rubric-aligned dimension feedback and accurate preference ranking with efficient scoring. 

---
# RoTA: Role-Preserving Table Alignment for Frozen LLMs 

**Authors**: Zixuan Zeng, Chenjie Qiu, Yuyan Wang, Zijian Li, Ruichu Cai, Boyan Xu  

**Link**: [PDF](https://arxiv.org/pdf/2611.38663)  

**Abstract**: Large language models (LLMs) are increasingly used for table question answering, but serialized inputs can obscure the cell, row, and column roles that make table values meaningful. Existing table-as-modality methods encode table structure explicitly, yet often compress heterogeneous structural representations into a single table-level token, potentially causing structural role collapse. We propose \textbf{RoTA}, a compact \textbf{Ro}le-preserving \textbf{T}able \textbf{A}lignment interface for frozen LLMs. RoTA separately pools cell, row, and column representations from a hypergraph table encoder, maps them through role-specific projectors, and injects three structural soft prompt tokens. Across five table QA benchmarks, RoTA consistently outperforms the reproduced TAMO baseline, with gains of 2.62--5.50 accuracy points on four accuracy-based datasets and 2.00 BLEU points on FeTaQA. Shared-projector, role-ablation, and text-side perturbation experiments further support the contributions of role separation and role-specific alignment. Overall, preserving structural roles provides a simple and effective interface for table-to-LLM alignment. Our implementation will be open-sourced at this https URL. 

---
# Auditing Current-Vector Selectivity in Cross-Model Residual Transfer 

**Authors**: Jiawei Xie, Gongce Cao, Enmeng Lu, Yu Chen, Yuxuan Peng, Mingyang Lyu, Jinyu Fan, Shuai Yang, Zhengqi Wang, Yi Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2611.38621)  

**Abstract**: Cross-model residual interventions can change a receiver's output without showing that the transferred vector is specific to the current instance. We develop matched other-instance substitution, an oracle-oriented receiver-side diagnostic that compares the current vector with an equal-norm donor while keeping answer orientation and the receiver interface fixed. The current-minus-donor contrast measures current-vector selectivity relative to the assigned donor. We test five open-weight checkpoints in two overlapping three-model systems on Moral Stories and XStoryCloze. On Moral Stories, HET-3 current vectors increase gold margin by 1.913 (simultaneous 95% CI [1.370, 2.455]) and accuracy by 8.63 percentage points relative to matcher-nearest same-answer donors. In a prespecified XStoryCloze study, Qwen-aligned current vectors yield a smaller +0.226 margin effect (simultaneous 95% CI [0.082, 0.370]) over position-matched, content-similar donors, without an accuracy gain. The contrast separates decision-level current-vector effects from graded margin shifts at a fixed residual interface. 

---
# Harmfulness Remains Linearly Decodable While Refusal Behavior Degrades under Benign Fine-Tuning 

**Authors**: Gongce Cao, Mingyang Lyu, Enmeng Lu, Feifei Zhao, Yu Chen, Zhengqi Wang, Yiyang Jia, Ping Wu, Yi Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2611.38620)  

**Abstract**: Benign fine-tuning can weaken an aligned chat model's refusals of harmful requests. A weaker refusal can mean two things: the model's internal states no longer separate harmful from harmless requests, or they still do and the model refuses less. Refusal rates cannot tell the two apart. We fit linear harmfulness probes on each aligned model, freeze them, and apply them unchanged to 138 fine-tuned versions of eight chat models from five families (8B-32B parameters, one a mixture of experts), trained with LoRA on five benign datasets and, for two models, in full. At the request's last token, the frozen probe separates harmful from harmless requests in every fine-tuned model as well as in the aligned one, including models that comply with most harmful requests. The readout changes instead at the chat template's last token, just before the answer begins: harmful requests drift toward the harmless side while harmless requests stay put. The drift grows with the rise in harmful compliance, within every model and across models, and is largest for the requests a model complies with. Refit and nonlinear probes, other activation sites, length-matched pairs and out-of-source requests agree. Every fine-tune that weakened refusal is thus of the second kind. 

---
# Can RAG-Based QA Stay Neutral? Selective Amplification of Informational Bias over Politically Framed Sources 

**Authors**: Eason Lai, Xiandong Zou, Yujia Hu, Michael Sejr Schlichtkrull, Wei Gao, Rui Cao  

**Link**: [PDF](https://arxiv.org/pdf/2611.38590)  

**Abstract**: Informational bias arises when media articles selectively include or emphasize facts to shape readers' interpretations. This poses risks for retrieval-augmented generation (RAG) systems: when retrieved articles present divergent political leanings, it remains unclear whether RAG systems exhibit selective bias by inheriting or amplifying informationally biased facts from particular sources. We introduce PoliFrameQA, a fact-level benchmark for analyzing informational bias in RAG-based question answering. Each question is paired with articles from different political leanings. For every leaning we obtain a reference answer grounded in that leaning's article alone, decompose it into atomic facts, and annotate which of those facts reflect informationally biased framing. To scale annotation, we propose a two-stage pipeline for identifying informationally biased facts. Experiments on RAG systems with open- and closed-source LLMs show that these systems inherit informational bias and selectively amplify bias from certain political leanings, while general bias mitigation methods yield no Pareto improvements in the coverage-bias trade-off. 

---
# LaunderBench: A Controlled Diagnostic of Provenance Use and Handoffs in LLM Research Agents 

**Authors**: Jiajun Jiao, Bowen Liao, Mingqian Sun  

**Link**: [PDF](https://arxiv.org/pdf/2611.38579)  

**Abstract**: Retrieved pages can echo one claim in different words while ultimately depending on a single weak origin. We isolate the retrieved-answering step of LLM research agents and test whether it treats such echoes as corroboration, a failure we call source-dependence citation laundering. To measure it, we introduce LaunderBench: 100 weak-origin scenarios on fictional entities across 20 domains, and 96 matched controls with independent primary records. On twelve models: (a) When every page is written in the same neutral way and only the citation edges vary, GPT-5.5, o3, and Claude Opus alone treat one shared origin sharply differently from two independent ones, while Claude Haiku and Sonnet launder most of the shared-origin cases. (b) On the 100 weak-origin scenarios, laundering spans 29-96% across seven OpenAI, Google, and open-weight models, but 0-5% for GPT-5.5, o3, Opus, Haiku, and Sonnet. These five near-zero models accept 79-100% of the controls, so their restraint reflects discrimination, not blanket caution. As (a) shows, the near-zero rates of Haiku and Sonnet only track how the origin is written, not the edges. (c) Identifying provenance does not mean using it when answering: handing the heaviest launderer the citation graph still leaves 22 of 30 scenarios laundered, while handing it the provenance verdict leaves none. (d) We therefore propose an explicit handoff: an upstream model identifies the provenance once, and the answering model needs only a briefing and that verdict, not the pages. With a correct verdict carried as a JSON field or a templated sentence, the four OpenAI launderers launder none of 400 weak-origin claims and accept all 384 controls. We release the scenarios, generators, diagnostics, and handoff protocol. 

---
# SLAI T-Rex-V2: Full-Stack Post-Training, RL Infrastructure, and Agentic Modeling for Operations Research on Ascend SuperPOD 

**Authors**: SLAI AI Training Platform Team, Xuhui Chen, Sihang Chen, Tianxiang Fang, Wenlong Jin, Weiyan Kong, Jiajun Liu, Zhengxuan Lu, Zhuohan Wang, Jinmin Xiang, Yucheng Xie, Mingzhe Yang, Zirong Zeng, Bingwei Zhang, Ziwei Zhu, Xin Chen, Yuntian Fan, Yingmeng Gao, Dongfang Li, Jing Li, Liangyou Li, Xiangyu Li, Yizhou Liang, Xiaodong Luo, Linyuan Qiu, Ruoyu Sun, Weijian Sun, Yiting Wang, Chenwei Wu, Zhengjun Yue, Baotian Hu, Min Zhang, Haizhou Li, Zhiquan Luo  

**Link**: [PDF](https://arxiv.org/pdf/2611.38571)  

**Abstract**: Solving practical operations research (OR) problems requires translating ambiguous natural-language descriptions into exact mathematical formulations and executable solver code. We present SLAI T-Rex-V2, an OR modeling system built on DeepSeek-V4-Flash and Huawei Ascend SuperPOD. Guided by failure modes surfaced through repeated base-model sampling, we construct a solver-verified data synthesis pipeline and post-train SLAI T-Rex-V2 via cold-start SFT and multi-stage reinforcement learning. On our expert-curated SLAI-OR-Bench and SLAI-OR-Bench-Hard benchmarks, single-turn accuracy improves from 38.26% to 50.86% (+5.82 and +6.59 points over GPT-6.1-Sol and Claude Opus 5.5) and from 26.88% to 35.89%, slightly surpassing single-draw frontier baselines. Beyond single-turn generation, pairing the base model with a lightweight solver-in-the-loop agent harness lifts SLAI-OR-Bench-Hard accuracy to 40.86%, reaching 49.46% with reusable general OR skills and 55.48% with benchmark-tailored priors. To sustain efficient and stable MoE reinforcement learning on Ascend, we further prevent training-inference numerical drift from triggering RL collapse, cut rollout token generation by 82.5% through calibrated trajectory reuse, accelerate low-concurrency OR serving with native multi-token prediction, and scale agentic RL for NPU kernel optimization. 

---
# Self-Simulation as Knowledge Restatement in LLM Agents 

**Authors**: Mu Chen, Zhimei Chen  

**Link**: [PDF](https://arxiv.org/pdf/2611.38541)  

**Abstract**: Large language model (LLM) agents increasingly imagine the outcome of an action before acting. Top-leading solutions let the LLM simulate the next observation of each candidate action and choose among the imagined futures, crediting the gains to its knowledge of the environment. However, we find that self-simulation mostly tells an agent what it already knows, and that its value lies in restating the agent's own beliefs about each candidate at the point of choice. In ALFWorld, with planner-optimal actions as ground truth, true next observations raise the decision accuracy of three open LLMs by 8 to 11 points, whereas self-simulations change it by at most 1.2, since executability, the outcome that decides a choice, is simulated wrongly or already known. More importantly, even though two thirds of the targets it imagines are not there, self-simulation raises the episode success of Qwen-27B from 81.3% to 90.3%, as much as true observations (88.8%), and a note that only recalls earlier observations recovers two thirds of this gain. We study one-step lookahead in a text household environment. Specifically, we build a placebo-controlled protocol that keeps the planner fixed, replaces only the note on each candidate, and scores every simulation against the environment. 

---
# Rethinking Task Success for Embodied LLM Agents 

**Authors**: Zhimei Chen, Mu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2611.38531)  

**Abstract**: Trained language agents complete about 90% of the household tasks in ALFWorld, a benchmark of embodied text games. Top-leading solutions attribute these gains to better trajectory data and credit assignment, and read the success rate as evidence that the agent acts on what it observes. However, we find that ALFWorld can be solved with almost no observation: a script that visits receptacles in an order fixed by training-set frequencies and checks one fact per stop, whether the target is present, solves all unseen games. More importantly, even this fact need not be observed, since the list of admissible actions that trained agents receive at every step contains it. Success rate thus cannot distinguish an agent that perceives from one that follows a routine. We introduce Lookout, an evaluation protocol that measures what an agent reads by editing the observation and the action list separately and by perturbing episodes in ways a routine cannot absorb. Specifically, applied to six open models, it shows that the strongest still solves 75% of unseen games with every observation emptied, almost never retries an action that the environment reports as failed, and loses 27 points of success when told a false location. 

---
# LLM Polishing as Dynamic Range Compression of Social Signals 

**Authors**: Zhimei Chen, Mu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2611.38526)  

**Abstract**: Writing assistants polish a growing share of everyday messages before they are read, rewriting them into fluent, courteous prose. Top-leading studies characterize the effect as homogenization, measured as reduced lexical and stylistic diversity of the text that leaves the sender. However, we find that a larger effect lies at the receiver: polishing compresses the signals from which a reader judges how hostile, rude, or distressed the sender is. Each ten percent of a message rewritten costs 9.7% of the toxicity signal a reader recovers and 7.8% of the politeness signal, against under 1% for irony, empathy, sentiment, and topic. More importantly, even a reader retrained on polished text recovers only 39% of the lost toxicity signal, because differently hostile messages become nearly the same text. Across six human-annotated social signals and four open-weight polishers, the loss concentrates on the most hostile and rudest messages and traces to the forms a polisher is asked to remove. Specifically, we introduce Mezzo, which models polishing as a channel from the sender's state to the reader's inference. When half of the senders polish, a toxicity ranking finds a hostile sender 73% of the time if they wrote unaided and 6% if they polished. 

---
# Towards Diagnostic Feedback for Related Work Writing: A Span-Level Benchmark 

**Authors**: Iman Al Sikaiti, Ekaterina Kochmar  

**Link**: [PDF](https://arxiv.org/pdf/2611.38499)  

**Abstract**: The Related Work section is central to academic writing, yet prior work has largely focused on generation and citation classification rather than the analysis of writing issues within the text. To support model evaluation in this setting, we formulate span-level error detection for Related Work sections and introduce a taxonomy of four categories: Format, Unsupported Claim, Coherence, and Lacks Synthesis. We construct an annotated dataset from NLPeer with 137 documents and 395 spans, and generate 1,100 synthetic training spans using GPT-5. Using this dataset, we benchmark prompting-based baselines and encoder models for detecting writing issue spans, alongside a citation-aware post-processing pipeline for short Unsupported Claim spans. Encoder models outperform prompting approaches in span localization, while prompting methods tend to identify broad regions without precise boundaries. We also find that synthetic spans match real spans structurally but show reduced lexical diversity, affecting boundary alignment. Our work provides a benchmark dataset and empirical analysis for automated evaluation of Related Work writing quality, which we make publicly available. The data and code used in this study can be found at this http URL. 

---
# FOLBench: A Logic-Grounded Evaluation Suite for Evaluating Open-Ended Responses using Graph-Based Semantic Metrics on First-Order Logic form of Natural Language 

**Authors**: Gosuddin Kamaruddin Siddiqi  

**Link**: [PDF](https://arxiv.org/pdf/2611.38479)  

**Abstract**: Evaluating open-ended responses from humans or large language models (LLMs) remains a fundamental challenge. Existing metrics ranging from BLEU and ROUGE to embedding-based similarity and LLM-as-a-judge struggle to capture logical fidelity, structural consistency, and semantic entailment. The outcome of this paper entails FOLBench, a logic-grounded evaluation suite that consists of graph-based metrics built from parsing the First-Order Logic (FOL) translated from Natural Language (NL). The suite of symmetric metrics and its composition compares the First-Order Logic forms of candidate Natural Language and gold references. FOLBench provides interpretable, deterministic, verifiable, and compositional evaluation signals. A parameter efficient fine-tuned small language model is also shared to facilitate translations from Natural Language (NL) to First-Order Logic (FOL). In addition, this fine-tuned language model is quantized using AWQ quantization method, thereby minimizes the high VRAM requirement to generate First-Order Logic. Experiments show that FOLBench exposes reasoning failures invisible to existing metrics and correlates strongly with expert human judgments. The evaluation suite is available as pip package, and the source code is open to further contribution and reproducibility at GitHub (this https URL). The fine-tuned models are hosted at HuggingFace space (this https URL). 

---
# Latent Safety Probes: Harmful-Input Detection Does Not Validate Behavioural Safety 

**Authors**: Wenkai Li, Fan Yang, Shaunak A. Mehta, Ananya Hazarika, Koichi Onoue  

**Link**: [PDF](https://arxiv.org/pdf/2611.38465)  

**Abstract**: Latent safety probes read model activations at low cost. Their use in behavioural evaluation requires evidence that they predict model responses, beyond recognising harmful requests. We introduce an eleven-gate validation contract and apply it across four open instruction-tuned families and five safety scenarios. The audit identifies comparator choice and evaluation protocol as determinants of a probe's apparent advantage. A separate post-submission study uses content-group splits, training-only model selection and new supervised readers. A fixed-layer, prompt-only reader reaches 0.983 AUROC against judge-derived behavioural labels on Llama. It also distinguishes safe from unsafe responses within harmful requests. Frozen input readers exceed a frozen lexical baseline on an external source, providing distinct evidence for input transfer. White-box perturbations reverse rankings across the tested archived S01 configurations and transfer across co-located heads. Intervention methods disagree under the specified causal criterion across the model families. The contract makes these predictive, robustness and causal findings separately testable. All reported judges are open-weight, with no hosted-API calls. Code and data are available at this https URL. 

---
# When Visual Critique Helps and Hurts: Structured Feedback for Scientific Plot Generation 

**Authors**: Zhiyu Yang  

**Link**: [PDF](https://arxiv.org/pdf/2611.38442)  

**Abstract**: Scientific visualization is a demanding setting for code-generating agents: a plotting program may execute correctly while the rendered figure still violates the user's intended chart type, visual encoding, layout, or annotations. We reproduce a MatPlotAgent-style pipeline on MatPlotBench and study whether its visual feedback stage can be made more explicit. Inspired by text-space visual imagination, we replace free-form visual critique with a structured critic that first describes the current figure and then converts the diagnosis into code repair instructions. We evaluate direct generation, zero-shot chain-of-thought, the reproduced agent pipeline, and the structured critic under both reference-based and query-conditioned rubric evaluators. The structured critic raises mean rubric scores across three backbones, although only the Gemini 3 Flash gain has a full-benchmark bootstrap interval excluding zero. Bucketed and case-level analyses show that gains concentrate on low-scoring or structurally flawed cases, while already strong figures are vulnerable to over-editing. The evidence points to visual critique that is explicit and calibrated. 

---
# Predicting Memorization Before Fine-Tuning Language Models 

**Authors**: Jaydeep Borkar, Niloofar Mireshghallah, David A. Smith  

**Link**: [PDF](https://arxiv.org/pdf/2611.38437)  

**Abstract**: Language models are known to memorize and later regurgitate their training data, raising serious concerns when it is sensitive. Fine-tuning data is often private and proprietary, so a practitioner benefits from knowing which sequences will be memorized before training begins. Existing methods for predicting fine-tuning memorization still require partially training the target model. We show that memorization in a target model can be predicted without fine-tuning that model at all. We compute features from the pretrained base model and fit a classifier on memorization labels from a single fine-tuning run to predict the sequences future runs will memorize. This classifier reaches an ROC-AUC of at least 0.9 in most cases across six domains (FineWeb, Enron, PG-19, The Stack, OpenWebMath, WildChat) and three model families (Pythia, Qwen-2.5, Llama-3.2). Moreover, a classifier trained on a single domain, model family, & model size predicts memorization in unseen domains, families, and sizes. We further find that the learnability of a sequence shapes how it gets memorized. Finally, we study scaling laws for memorization on a Qwen-2.5 ladder from 0.5B to 14B, and find that both the memorization rate and our classifier's precision follow a power law in model size, with memorization growing as $N^{0.39}$ to $N^{0.83}$. 

---
# LLM Rationale Distillation for Spacecraft Mechanism Health Monitoring 

**Authors**: Hao Sun, Deming Li, Zhenming Zheng, Ye Xu, Fei Yang, Honghao Yue  

**Link**: [PDF](https://arxiv.org/pdf/2611.38396)  

**Abstract**: We study rationale distillation from large language models (LLMs) for health monitoring of a motor-driven spacecraft deployment hinge. The data are simulated life-test records with four diagnostic labels. We distill 11 LLM teachers into a Qwen2.5-3B-Instruct student with LoRA. Tests use one in-distribution split and three out-of-distribution splits that shift temperature, hardware individuals, or sensor noise. Our question is how to choose the teacher. A teacher's zero-shot score did not predict its student's score (Spearman \r{ho} = -0.07 over nine teachers, p = 0.88), and neither did the pass rate of our rationale filter. Student scores tracked the number of rationales that passed the filter (\r{ho} = 0.92). The two students that collapsed in output format came from the two teachers with the longest rationales, a post hoc pattern with two cases. Rationale-only training failed for both teachers tested. A label-only control trained on all 8000 labeled records scored 0.868 macro F1 in distribution, about 9 points above the best student. The students do add an evidence chain that quotes real telemetry values. XGBoost scored highest in distribution (0.904). Under sensor noise, the label-only control, a tuned GRU, and a Transformer were level. In this league, the number and length of usable rationales were more informative for teacher selection than the teacher's own accuracy. 

---
# Before a Human Reads the Name: How Identity Cues on Matched Résumés Shape LLM Hiring Decisions 

**Authors**: Maimouna Eulali Keita, Abdulaziz Alhamadani, Sami El Yaagoubi, Shailik Sarkar, Lulwah AlKulaib, Jianfeng He, William Mizer, Samuel Gerken, Lucas Batista, Jatin Chintalapudi  

**Link**: [PDF](https://arxiv.org/pdf/2611.38336)  

**Abstract**: Hiring decisions determine a candidate's opportunities and pay, but they can change when a résumé reveals gender, race or background, even with identical qualifications. Studies of large language models (LLMs) in hiring often vary a narrower set of identity cues, examine one hiring output or fix the evaluator role, and report differing patterns of advantage. We simulate a human-resources (HR) workflow from résumé to recommendation: 2,484 anonymized résumés are each completed into twelve versions (two genders by six groups) with identical work history, education and skills, so that only constructed demographic-associated presentation cues differ (name and honorific, pronouns, an affiliation and language clause, and gender-coded descriptors). Five LLMs read every version as a regular recruiter or a senior HR expert, estimate a salary, recommend jobs and write a rationale. Under the entire-profile instruction, the male version has the higher mean estimated salary in all ten model-persona panels, by 0.98% to 2.82% of the female mean, and in every race within them; the gap survives 48 specifications. With identical descriptors in both versions (300 résumés), the male-associated identity header (name, honorific and pronouns) raises the estimate in three of four models for the regular recruiter and in one of four for the senior HR expert, and male-coded rather than female-coded descriptors raise it in all eight model-persona cases; where the identity-header effect is statistically detectable, it accounts for roughly a third to three fifths of the gap. Rationales give female versions more Warmth and fewer Agency adjectives; these differences largely follow the injected descriptors, while identity-header effects on these measures are rarely significant. Both personas show the gap; race differences are less consistent across models than the gender gap. 

---
# Do You Feel Dizzy? A Language Model That Senses Its Own Precision 

**Authors**: Tianxiang Dai, Jonathan Fan  

**Link**: [PDF](https://arxiv.org/pdf/2611.38324)  

**Abstract**: We feel dizzy when our senses conflict, and we can say so. Language models are largely unaware of the substrate they run on, so the subtle errors of increasingly complex and distributed deployments currently rely on external tools to be identified. We argue that the model should be the source of truth about its own condition, and we give it a sense of its running precision. Training without an added sense cannot tell the finest formats apart, so we combine design with learning. We hand-build a sensory token whose signal is written by the rounding of the precision itself, add neurons that broadcast and wire this sense, and train only the wiring, leaving every weight the model uses untouched. On this http URL's ARM CPU backend, two models from different families then name which of nine precisions they run at, from 32-bit floats to 2-bit integers, in 99.9% and 98.9% of trials, with no significant change in math accuracy. Causal tests confirm that the answers come from this sense, and tests on four backends show that it reads the arithmetic that actually runs. This is a first step toward models that diagnose their own computation and judge what they can still do. 

---
# Two Views, Two Strengths: Factorized Contrastive Decoding for Context-Faithful Large Language Models 

**Authors**: Jungseob Lee, Chanjun Park, Heuiseok Lim  

**Link**: [PDF](https://arxiv.org/pdf/2611.38311)  

**Abstract**: Large language models often return a memorized fact although the passage in their prompt updates or contradicts it. Contrastive decoding counters this by amplifying the difference between predictions under the full prompt and under a modified view of it. However, existing methods mainly tune the strength of this difference and share one view, the question alone, which removes the passage and also changes the directive that refers to it. Replacing one at a time, we find that the passage moves predictions many times more than the directive, which acts mainly where the passage contradicts the memorized fact. Based on these findings, we propose factorized contrastive decoding (FCD), which contrasts the full prompt with two views, one replacing only the directive and one replacing only the passage, each with its own strength. On six models and five passage benchmarks, FCD gains 7.2 points over sampling on counterfactual passages without compromising accuracy on ordinary ones, and its average over the two is the highest of all compared methods. Beyond passages, a matched view also helps when an instruction conflicts with a memorized quote. These results suggest that the directive and the passage are better contrasted separately than together. Code is available at this https URL. 

---
# The BamNLP Emotion Hub: Towards Generalizing Models for Multiple Tasks in Emotion Analysis 

**Authors**: Roman Klinger  

**Link**: [PDF](https://arxiv.org/pdf/2611.38303)  

**Abstract**: Emotion analysis in text comprises several tasks, from the classification of emotion categories over valence and arousal regression to appraisal prediction, emotion component detection, and the labeling of experiencers and stimuli. Each of these tasks has been studied on corpora with their own label sets, annotation perspectives, and kinds of text. Models trained on one corpus are rarely evaluated on another. Therefore, practitioners who want to analyse their own texts do not know which model to trust, and researchers do not know which phenomena remain unsolved. To make the current situation more transparent, we present the BamNLP Emotion Hub, a website that brings together 48 emotion corpora (24 of our own and 24 of other groups) in one format, models trained on each corpus and on combinations of corpora, and the evaluation of every model on every corpus. The cross-corpus evaluation shows that models reach a median of 65% of the performance of the model trained on the target corpus when both share the kind of text, but only 53% across kinds of text; valence and arousal transfer well (86-90%), appraisals less so (61-64%). We further contribute a general model, trained jointly on all human-annotated corpora, that predicts categories, valence-arousal, appraisals and emotion components, in two variants: a perspective model, which is told whose emotion is meant, and a no-perspective model, which we use in the case studies. It comes close to the single-corpus models on their own data but drops on texts that no corpus covers. We illustrate the use of the hub with various case studies. 

---
# Sparse Attention with Entropy-Triggered KV Refresh 

**Authors**: Yilin Guan, Sungwon Kim, Tianjian Li, Daniel Khashabi  

**Link**: [PDF](https://arxiv.org/pdf/2611.38285)  

**Abstract**: Sparse attention reduces the per-step decoding cost of language models trained with full attention. However, it can lengthen generations and lower accuracy, offsetting the per-step savings with additional tokens. We find that sparse-attention errors are most detrimental at steps where the full-attention next-token entropy is high: applying sparse attention only at these steps degrades accuracy far more than applying it at an equal number of random steps. We further find that at these high-entropy steps, most of the degradation stems from errors accumulated into the key-value (KV) cache during earlier sparse decoding, so even attending to the entire cache at such steps results in performance degradation. Motivated by these findings, we propose SparseRepairer, a method which uses sparse next-token entropy to trigger a KV refresh - a full-attention pass that recomputes and replaces the cached KV states to yield the dense next-token distribution for sampling. Across three reasoning models and four benchmarks, SparseRepairer improves accuracy by up to 18.0 percentage points and reduces generation length by up to 49.1% over Quest, while achieving better accuracy-efficiency trade-offs than periodic refresh with both Quest and TidalDecode. With an optimized GPU implementation, SparseRepairer matches dense decoding accuracy with 23.6% lower wall-clock time and runs 7.9% faster than periodic refresh on 87 long-generation MATH-500 problems. 

---
# MOLDCAST: Contradiction Retrieval with a Single Inner Product 

**Authors**: Debayan Banerjee, Ricardo Usbeck  

**Link**: [PDF](https://arxiv.org/pdf/2611.38271)  

**Abstract**: Contradiction retrieval is a task that asks a system to find, in a large corpus, the passages that contradict an input query statement. Past work has argued that cosine similarity cannot express this relation. We present MOLDCAST, a contradiction detector whose score is a single inner product, so that any standard vector index can apply it to a whole corpus. MOLDCAST describes each passage by learned slots, designed so that two passages clash when their values differ in slots to which both commit. On the standard benchmarks, MOLDCAST performs on par with SparseCL, the current method, with a 40% smaller index. However, we find that these benchmarks can largely be solved from the passage alone. We therefore build a new benchmark from real Wikipedia revisions that removes this shortcut. On it, MOLDCAST ranks contradictions above their confounders three times as often as SparseCL. An analysis shows that its values act as fingerprints of the numbers a sentence mentions. Code and data: this https URL. 

---
# SwaFlow: A Fully Open Suite for Studying Riemannian Flow Language Models Across Training and Scale 

**Authors**: Daisuke Oba, Sakae Mizuki, Hiroya Takamura, Naoaki Okazaki  

**Link**: [PDF](https://arxiv.org/pdf/2611.38244)  

**Abstract**: Riemannian flow language models corrupt text continuously on a curved manifold, but the models of this family released so far are final checkpoints near 0.1B parameters, which do not show how these models change with scale and over training. We release SwaFlow, a fully open suite of hyperspherical flow language models from 150M to 3B parameters trained on 2T tokens of Dolma 3 Mix, with autoregressive twins on the same data. All runs share one data order, which the released code can regenerate down to the documents behind any checkpoint. We release 386 full training states, one every 40B tokens up to 2T for each run. The suite ends in a final 3B model, mid-trained with clean prefixes and weight-averaged from its saved states. With scale, held-out loss and unconditional generation improve, and models recover tokens from noise increasingly far beyond what their embedding table guarantees. Under the standard schedule, conditioning on clean context does not improve with scale, and multiple-choice accuracy stays at chance. A short clean-prefix stage at the end of pretraining supplies this conditioning cheaply at all sizes, and the gains grow with size and budget and transfer to finetuning. 

---
# Skill-Venus: Towards Agent-Oriented Skill Search 

**Authors**: Venus Team, Sunhao Dai, Changle Qu, Minghao Tang, Xiaofeng Wu, Jingwen Chen, Shiyu Ni, Qiao Tong, Guoqing Wang, Changshuo Zhang, Keping Bi, Changhua Meng, Weiqiang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.38132)  

**Abstract**: As large language model (LLM) agents increasingly rely on external skills to solve complex tasks, effectively retrieving useful skills from large repositories has become essential. However, existing skill search methods primarily rely on the initial user request, overlooking the evolving capability needs that arise as agents execute tasks. To address this limitation, we introduce Skill-Venus, an agent-oriented skill search framework that enables a new paradigm of on-demand skill acquisition through a skill-search meta-skill. Agents use the meta-skill to autonomously formulate queries for the current step, inspect candidate skills, load suitable ones, and search again as new needs arise. Training a skill search model for this paradigm requires data that capture both what agents search for during execution and which skills help them make progress. To obtain these data, we develop a skill-grounded synthesis pipeline that produces nearly 100K executable tasks and collect trajectories from agents performing them. From these trajectories, we extract search queries and derive supervision based on skill relevance, adoption, and utility to train our skill searcher with a masked contrastive objective. We further construct complementary benchmarks for offline skill search and end-to-end task execution. Extensive experiments demonstrate that Skill-Venus improves skill search performance over corresponding base models. Notably, across three agent models, Skill-Venus improves average end-to-end task scores by 6.3% while reducing skill search calls by 26.4%, demonstrating the value of skill search aligned with agents' evolving capability needs. 

---
# NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature 

**Authors**: Heli Qi, Minghao Liu, Jiarui Liu, Jingzhe Ding, Qingcheng Zeng, Weijia Zhang, Yunze Xiao, Yuchen Wu, Bing Zhao, Jen-Tse Huang, Stephen Huang, Zhijing Jin, Eli Cheung, Mona Diab, Weihao Xuan  

**Link**: [PDF](https://arxiv.org/pdf/2611.38050)  

**Abstract**: Coding agents have progressed from writing single functions to resolving issues in real repositories and, most recently, to building entire repositories from natural-language requirements. As these repositories grow to the size of a production library, benchmarks face two challenges: specifying requirements that depend on one another, and measuring how much of a delivery works, which a whole-task verdict misses and a test pass rate can overstate. We present NL2Repo-Pro, a benchmark of 150 tasks built from real libraries with a median of 74 thousand lines of code, spanning five programming languages and 14 project types. Each task specifies a library through an overview document, which arranges its features in dependency layers, and a specification for each feature. From these documents, the agent builds the library from scratch, without network access and without seeing the original repository's tests. These tests then grade the delivery feature by feature: a feature is accepted when every test that directly calls its code passes, and the main score, the Feature Acceptance Rate (FAR), is the share of features accepted. Of the four frontier systems we evaluate, Claude Opus 5.5 is the strongest. It passes 87.2% of the tests but has a FAR of 61.7%, and only 7 of its 150 libraries have every feature accepted. The other three systems reach a FAR of 22.5% to 47.1%. The ranking does not rest on recall: it holds on the 44 repositories created in 2026, where no system writes even 1% of the hidden test names. FAR also separates systems with nearly equal test pass rates: on the 32 tasks where Claude Opus 5.5 and GPT-6.1 Sol both pass at least 95% of the tests, their test pass rates differ by 1.7 points and their FAR by 16.2. Even the strongest system builds most of a production library but rarely a complete one, and getting every feature fully right remains an open challenge for coding agents. 

---
# Shared Misses, Individual Extras: Multi-Model Agreement and Document Length in LLM-Based Policy Evidence Analysis 

**Authors**: Ng S. T. Chong  

**Link**: [PDF](https://arxiv.org/pdf/2611.38035)  

**Abstract**: Language models can check a policy document against a governance framework one requirement at a time. We ask whether to run one model or several, and whether long documents must be read in pieces. In a small-scale study, four models assessed China's Personal Information Protection Law (15 pages) and Malaysia's Personal Data Protection Act (100 pages) against the 50 core elements of the Health Data Governance Principles in six areas of law, 300 cells each. Two human coders, who were not told what any model had concluded, checked 60 cells per law, weighted back to all cells.
The models' misses were shared and their extra findings were individual. Had the four missed evidence independently, together they would have missed about 1% of the evidence in China's law; they missed 22%, against 23% for the most thorough model alone. Cells that only one model flagged held evidence 4 times in 26; cells all four flagged held it 18 times in 19. More models thus added little evidence to a thorough model, but a strong signal of which findings to trust; added to a more cautious model, the others raised recall by 10 to 27 points. Two runs of the same model disagreed on about 30% of the cells either flagged, against about 45% for two different models.
On the longer law no loss of recall was visible and wrong findings did not become more frequent, because each cell asks for one qualifying provision, not a complete list; misses and errors concerned which element or area of law a passage serves, not unread pages. The study supports using several models as a cross-check, not as a substitute for judgment: their greatest value is helping people decide what to trust provisionally, what to question, and where to look more closely. 

---
# Towards Test-Time Adaptation for Emergent Language under Complexity Shifts 

**Authors**: Mohammad Mahdi Samiei, Mehdi Jamalkhah, Mahdieh Soleymani Baghshah  

**Link**: [PDF](https://arxiv.org/pdf/2611.37985)  

**Abstract**: Emergent communication research has achieved high coordination in referential games, inducing discrete protocols that resemble language-like symbol systems. Despite extensive work across diverse emergent-language settings, a key gap remains: what happens when test instances demand finer distinctions or far more confusable distractors than in training? In emergent-language setups, however, the sender policy is fixed after training, leaving it unable to produce a more informative message when test instances become more complex, despite the expectation we place on the flexibility and adaptability of language. To address this deployment-time mismatch, we introduce a sender-side test-time adaptation framework that optimizes message generation using only the sender's internal self-play objective. While this concept represents a general framework, we specifically instantiate and evaluate it using a Vector-Quantized Emergent Language (VQ-EL) architecture, enabling variable-length descriptions using inference-time optimization without extra interaction rounds. Our experiments demonstrate that, across more complex inputs and more challenging candidate sets, our method consistently improves communication accuracy and, when needed, benefits from more descriptive messages. Our findings position test-time adaptation as a practical mechanism for making emergent languages robust to increased deployment-time complexity, offering a novel approach to adapting agents for real-world referential settings where the required message specificity is unpredictable. Code is available at: this https URL. 

---
# Interactions with large language models increase support for refugees 

**Authors**: Amirsiavosh Bashardoust, Ksenia Bykanova, Sebastian Maier, Abdurahman Maarouf, Dominique Geissler, Yash Raj Shrestha, Stefan Feuerriegel  

**Link**: [PDF](https://arxiv.org/pdf/2611.37984)  

**Abstract**: Public support for refugees remains limited across many countries, and, in particular, scalable strategies to increase support are still scarce. Here, we test whether brief conversations with large language models (LLMs) can positively shift attitudes toward refugees and related policy support. For this, we introduce a set of dialogue-based LLM interventions designed to promote reflection, empathy, and perspective-taking; these include: (1) an interview-style interaction to encourage self-reflection, (2) an empathy-focused dialogue, and (3) an immersive roleplay. For comparison, we also test (4) a debunking condition that provides factual corrections. We evaluate these interventions across three large, preregistered experiments ($N = 1358$ in total). In Study 1 ($N = 554$, U.K.), we find significant within-subject effects for both the empathy-focused and the roleplay intervention. For example, the roleplay intervention increased support for refugee support by $9.7$ percentage points (p.p.) and policy endorsement by $5.7$ p.p. (both $p < 0.001$). In Study 2 ($N = 250$, Kenya), we replicate these effects in a non-WEIRD country, again observing that empathy and roleplay are effective. In Study 3 ($N = 554$, U.K.), we examine long-term effects using a between-subject design. Together, these findings demonstrate that brief, LLM-based dialogues can serve as scalable interventions to increase support for refugees. Moreover, the results provide insights into the mechanisms underlying these effects and provide recommendations for designing effective interventions that promote more supportive attitudes toward refugees. 

---
# Undercurrent: Production-Grade Activation Probing for Live LLM Inference 

**Authors**: Alizishaan Khatri  

**Link**: [PDF](https://arxiv.org/pdf/2611.37983)  

**Abstract**: Probes trained on the internal activations of large language models (LLMs) can detect properties such as deception, harmful intent and toxicity, often before any problematic text has been emitted. Existing tooling for reading activations, however, is built for offline interpretability research and does not run inside the serving engines that host production traffic. We present Undercurrent, an open-source (Apache-2.0) Python library that runs activation probes on a model's internal state while it generates. A declarative YAML specification selects which tensors to capture, at which layers and token positions, and which probe receives them. Each extraction point runs either inline, on the generation path where a probe can abort the request before the next token, or asynchronously, on bounded per-request queues with explicit overflow policies so observation adds no latency to the response. Inline probes may be bounded by a timeout with fail-open or fail-closed fallbacks and a circuit breaker. Undercurrent ships adapters for Hugging Face Transformers and for vLLM, where a worker extension maps the rows of each continuously batched forward pass back to per-request token positions. We describe the design, the vLLM integration and its correctness checks, and report measurements from the library's own benchmark harness. Undercurrent is available at this https URL and on PyPI. 

---
# Do Language Models Rethink After Retraction? Characterizing Belief Revision Under Support Withdrawal 

**Authors**: Bumjin Park, Jiyu Lim, Jaesik Choi  

**Link**: [PDF](https://arxiv.org/pdf/2611.37980)  

**Abstract**: Large language models (LLMs) must revise their judgments when evidence changes, yet withdrawing support does not always require withdrawing the conclusion. Alternative evidence may still justify it, requiring LLMs to reconsider what remains. We evaluate this ability across a controlled selection task and three reasoning benchmarks, with cases requiring answer preservation or change. Across ten open-weight LLMs, support withdrawal frequently disrupts correct judgments. Even on the simple selection task, accuracy falls from 100% to 46.7% when the answer should remain unchanged, compared with 93.1% when it should change. Explicit reassessment instructions offer limited improvement, while targeted fine-tuning substantially improves post-retraction accuracy within each domain, with modest and variable gains across domains. Our findings expose a gap between reacting to support withdrawal and preserving justified conclusions, showing that targeted training can substantially reduce this gap. 

---
# Time in the Residual Stream: How Language Models Encode Temporal Horizon 

**Authors**: Vansh Gupta, Justin Shenk  

**Link**: [PDF](https://arxiv.org/pdf/2611.37970)  

**Abstract**: Temporal Horizon understanding is crucial for Large Language Models (LLMs) to be able to execute temporal reasoning and planning tasks. However, its representational understanding remains fairly underexplored. We study temporal horizon representations in seven LLMs (1.7B to 14B parameters) spanning four architecture families, comparing both within- and across-family behavior. Projecting graded-horizon representations onto probe-derived temporal directions, we find that horizon is encoded approximately log-linearly at every depth (mean $R^2 > 0.90$ across models), a pattern analogous to the Weber-Fechner law of psychophysics. Geometric properties of these representations such as tortuosity, Centered Kernel Alignment and Betti numbers reveal consistent patterns which indicate progressive changes in temporal horizon geometry as the depth of the model increases. Finally, comparing linear and manifold steering paths by Bhattacharyya energy, we find the two are indistinguishable at most depths, indicating that the simpler linear intervention loses little naturalness relative to manifold-based steering. 

---
# When and Why Muon Wins: A Complexity-Theoretic Separation from SGD 

**Authors**: Hongyi Tao, Dingzhi Yu, Difan Zou, Lijun Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.41906)  

**Abstract**: Matrix-sign optimizers such as Muon show strong empirical gains in LLM pretraining, yet a theoretical explanation for their superiority over standard Stochastic Gradient Descent (SGD) remains elusive. A fundamental barrier is that under classical Euclidean smoothness and finite variance assumptions, SGD is already minimax optimal, leaving no room for any worst-case complexity improvement. We show that a strict complexity separation emerges once the optimization framework aligns with the matrix structure of neural network parameters. Specifically, we study smooth matrix optimization under the operator norm, measure stationarity via the nuclear norm, and bound the covariance of stochastic gradient noise by a positive semidefinite matrix $\Sigma^2$. Under this formulation, we establish matching upper and lower complexity bounds for Muon without explicit dimension factors. By contrast, we prove matching upper and lower bounds for both vanilla SGD and SGD with momentum (SGDM), showing that Euclidean updates inevitably suffer dimension penalties. In particular, SGD and SGDM incur an order-$m$ slowdown in the deterministic term and an order-$m\chi(\Sigma)$ slowdown in the stochastic term, where $m$ is the smaller matrix dimension and $\chi(\Sigma)=m\|\Sigma\|_F^2/\|\Sigma\|_*^2\in[1,m]$ characterizes the spectral concentration of the gradient noise. Consequently, Muon achieves a provable complexity speedup over SGD and SGDM ranging from $\Theta(m)$ under isotropic noise to $\Theta(m^2)$ under spectrally concentrated noise. Extensive experiments across CNNs and LLMs up to 7B scale confirm that LLM layers exhibit strong spectral noise concentration, where Muon substantially accelerates pretraining, whereas CNN layers remain nearly isotropic, where the performance gap indeed vanishes. Together, we provide a rigorous theoretical and empirical characterization of when and why Muon outperforms SGD. 

---
# Train Once, Transfer Where? Better Alignment Does Not Mean Better Probe Transfer 

**Authors**: Engin Deniz Alpman, Hüseyin Oktay Altun  

**Link**: [PDF](https://arxiv.org/pdf/2611.41870)  

**Abstract**: Linear probes on large language model activations are cheap monitors for safety, truthfulness, and prompt injection, but normally require retraining when models change. We ask whether a read-only probe trained on one model can transfer to another from unlabeled text. Across six models from four families (Qwen, Gemma, Llama 3.1, OLMo 3; 30 directed pairs), probes mapped via a 600-sentence SQuAD Orthogonal Procrustes rotation retain 95%-99% of matched native above-chance AUROC on input-property tasks (hh-rlhf, XSTest, MATH-500) and fold into a single dot product with zero extra VRAM. Transfer degrades on behavioral sycophancy (where counter-bias drops reflect label disagreement), 4K indirect injection, and adaptive evasion. Two findings stand out. First, a zero-hyperparameter mean-shift (difference-of-means) probe transferred best on all four mechanism tasks and matched or beat source-CV L2-logistic regression. Second, better alignment does not mean better transfer: whitened rotations hurt transfer at $N = 600$, and Ridge, Kernel Ridge, and MLPs beat even Scaled Procrustes in $R^2$ and cosine yet trail in transfer at every $N$ up to 20,000. Multi-source averaging closes 38%-46% of remaining non-ceiling gaps without target labels, and held-out in-domain XSTest calibration yields 4.8% false alarms at 82% unsafe recall. 

---
# Sampler Replay: Train The Sampler Not The Trainer in Reinforcement Learning with Verifiable Rewards 

**Authors**: Milad Aghajohari, Kamran Chitsaz, Sarath Chandar, Alessandro Sordoni, Michael Noukhovitch, Aaron Courville  

**Link**: [PDF](https://arxiv.org/pdf/2611.41862)  

**Abstract**: Train-inference mismatch is a well-known problem that degrades reinforcement learning with verifiable rewards (RLVR) performance. This problem is currently framed as training the trainer with samples coming from an imperfect version of itself: a sampler optimized to meet some efficiency criteria. Therefore, current RLVR algorithms are designed to account for the discrepancy in the trainer's gradient due to the sampler's off-policy rollouts. In this paper, we reframe the problem: we argue that RLVR should strive to \emph{train the sampler}, since it is the sampler's performance at test time that we ultimately care about. Therefore, we view the trainer merely as a mechanism to get an approximation of the sampler's true gradient. We propose \emph{Sampler Replay}, an algorithm that replays the sampler's hidden states, logits, and routing decisions in the trainer's forward pass to better approximate the sampler's gradient. Across tasks and model scales, we show that Sampler Replay stabilizes training under severe train-inference mismatch induced by quantization (weights, activations, KV cache), weight perturbation, and staleness, outperforming strong baselines. Furthermore, we show that Sampler Replay is a generalization of techniques that have been widely used in the literature to address TIM but that, so far, have been treated independently. Notably, we mathematically prove that Score Centering is a special case of Sampler Replay, where only the logits are replayed. 

---
# NoLBERT Calls It: What Managers Will Say, and When the Market Knows It 

**Authors**: Kevin Foley, Jonathan Hartadi, Shivesh Prakash, Hino Wirachapong Suwanphibun, Swapnil Vatsal  

**Link**: [PDF](https://arxiv.org/pdf/2611.41813)  

**Abstract**: Kalshi sells contracts that pay a dollar if a company's executives say a given word on their next earnings call. We show that a language model with no view of the future can forecast these words, and that a week before the call it knows something the market does not. NoLBERT-Mentions reads a firm's two previous calls through NoLBERT-Calls, an encoder pretrained on text from 1976 to 1995 and adapted to calls up to 2023, and adds the word's mention history. On 70,231 contracts from 2025-26 calls it improves on a history-only model by 2.7% in Brier score, level with encoders pretrained on modern financial and web text. Added to the Kalshi price a week before the call, it cuts the price's Brier score by 2.3%; the price then moves a third of the way toward the model, as far as the outcomes justify, and has caught up by the hour of the call. Trading on the disagreement earns +5.4 cents per contract after fees on later calls (t = 3.7), against +0.3 cents for the same rule on the price alone. Backtests on the years an encoder has read flatter FinBERT-Calls 5.5 times as much as NoLBERT-Calls. 

---
# Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data 

**Authors**: Randall Balestriero, Yann LeCun  

**Link**: [PDF](https://arxiv.org/pdf/2611.41696)  

**Abstract**: Science records the world in many modalities beyond language, from brain activity to physical simulations, and self-supervised encoders learn rich representations of them. Understanding what these encoders learn requires reasoning in language, but multimodal reasoning relies on large amounts of paired data that most modalities will never have. We introduce \emph{Platonic Reasoning}, which lets a language model reason about a modality without training any network on paired data. Platonic Reasoning needs four ingredients: a frozen encoder of the modality, the {\em anchor}, unpaired text about the modality, a generalist language model, and a few pairs. We prove that the anchor bounds how well any text encoder can align with it, and that every anchor admits a \emph{Platonic JEPA} that reaches this bound, trained on text alone with \emph{Platonic views}. \emph{Platonic View Search} (PVS) finds these views automatically: our 109M-parameter Platonic JEPA, trained on Wikipedia alone, aligns with DINOv2 better than language models of up to 284B parameters. One linear map aligns the anchor with the Platonic JEPA and enables retrieval from text. Two recipes turn this alignment into reasoning: a language model fine-tuned on text alone to decode Platonic JEPA embeddings, or in-context learning with no training. With only 10 pairs, Platonic Reasoning answers blind open questions about physical simulations far better than the latest open-weight vision--language models (VLMs), Qwen3.8 and Gemma~4, even when these VLMs are fine-tuned on the same pairs, and the gap grows when the anchor chooses which samples to label. Platonic Reasoning also leads on the dynamics of single runs and captions sleep EEG and simulations better than the best fine-tuned VLM, opening a path to reason in language about the modalities of science that will never be paired with text. 

---
# Orchestration reliability and failure modes of tool-using LLM agents for manufacturing decision support 

**Authors**: Olabode Ajenifujah, Zhiqiao Dong, Baris Erol, Hassan Ghassemi-Armaki, Alp Ozdemir, Jorge F. Arinez, Jeffrey A. Abell, Chenhui Shao  

**Link**: [PDF](https://arxiv.org/pdf/2611.41691)  

**Abstract**: Large language model (LLM) agents that call external tools are increasingly proposed for manufacturing decision support, yet little is known about how reliably they orchestrate an existing monitoring pipeline, how they fail, and what they cost. We present a process-agnostic evaluation harness that wraps a fixed monitoring model in a tool interface and grades answers by exact match against a reference computed from that model, so that failures are attributed to the agent's orchestration rather than to its tools, without a human or model judge. We demonstrate the harness on an ultrasonic metal welding pipeline that classifies tool condition (a maintenance decision) and surface condition (a factor in quality control) from multi-sensor signals, benchmarking six API-hosted LLM agents from two vendors in July 2026 on batch-level tasks such as selecting the most worn cycle and finding the first non-nominal cycle. Correctness on the six tasks ranged from 39% to 100% across models. In a trace-level audit of 72 attempts, all 15 failures arose in orchestration, through incomplete cohort coverage, answers naming the first listed cycle after all cycles were loaded at once, or fabricated arguments to a zero-argument tool followed by an answer despite the resulting errors, and several recurred across replicates. The model-group pattern was stable across a 27-prompt sensitivity sweep, and enabling extended thinking produced no accuracy gain on already-saturated tasks. Per-task cost spanned roughly 16x across models, with input tokens dominating because each turn resends the growing tool-result history. Evaluating manufacturing decision agents requires trace-level auditing of orchestration behavior, not only end-task accuracy. The harness, tasks, and trace logs are publicly released, and the approach extends to any manufacturing process with a fixed monitoring model and a computable decision rule. 

---
# From Category to Venue: Progressive Category-Collaborative Semantics Aligned Generative POI Recommendation 

**Authors**: Yuxi Huang, Silin Zhou, Wenwen Zhao, Shen Gao, Shuo Shang  

**Link**: [PDF](https://arxiv.org/pdf/2611.41578)  

**Abstract**: Next Point-of-Interest (POI) recommendation is a fundamental task in location-based services. Recently, large language model (LLM)-based generative methods have shown promising progress. However, existing LLM-based methods often overlook POI categories as direct carriers of user mobility intents and neglect collaborative semantics between users and POIs, leading to a disconnect between users' mobility intents and their behavioral patterns. To address this issue, we propose AlignGPR, a progressive collaborative-semantic aligned framework for LLM-based generative POI recommendation, which captures the deep semantic association of POI category $\rightarrow$ mobility intent $\rightarrow$ behavioral pattern. AlignGPR introduces Dual Category-Collaborative Tokenization to encode category knowledge and collaborative signals into POI and user semantic identifiers (SIDs) via residual quantization. The resulting SID prefixes largely preserve category semantics, while collaborative signals enable fine-grained discrimination for autoregressive generation from user intent to specific POIs. AlignGPR further introduces Progressive Multi-level LLM Alignment, which extends the LLM vocabulary with SIDs and progressively aligns the LLM through concept-level index-language grounding, knowledge-level trajectory preference understanding, and task-level generative POI prediction. Experiments on three real-world datasets show that AlignGPR consistently outperforms the strongest baseline, improving MRR by up to 15.99% with only supervised fine-tuning on a 1.5B LLM. 

---
# Spanner: a Weights-Only Lineage Distance for LLMs Across Architectures and Tokenizers 

**Authors**: Matthew Ritch  

**Link**: [PDF](https://arxiv.org/pdf/2611.41556)  

**Abstract**: Open LLMs are heavily remixed, so their lineages are difficult to trace. Existing weight-based model lineage measurements are restricted to models of the same size or tokenizers or do not properly handle model symmetries. Output-based lineage measurements cannot distinguish weight descent from distillation. We introduce Spanner ($D$), a weights-only pseudometric that projects attention and MLP invariants onto shared tokens and compares layer spans with Yanai's GCD. Spanner compares LLMs across architectures, tokenizers, and dimensions while ignoring symmetries such as residual stream rotation that do not change the models' outputs. We show that $D$ is invariant to model symmetries, that $D^2$ is an effective measurement of cumulative learning rate on Pythia ($R^2 = 0.98$), and that $D$ is competitive with or outperforms published baselines (0.991 AUROC on AWM, 0.889 on LLM Biometrics). We also show that $D$ separates weight descent from behavioral convergence. We use $D$ to audit a set of open models on the Hugging Face Hub and find several models with potentially misattributed parents. Excluding download time, $D$ can calculate a full distance matrix between 1,000 8B models in about 17 hours for $30 on a Hugging Face l40sx1, so our method enables large-scale open model lineage tracing and auditing. 

---
# AgentDoG2: An Efficient Alignment Framework for Emergent Risk in Long-Horizon Agent Tasks 

**Authors**: Dongrui Liu, Qingyu Liu, Tianyi Zhou, Donghang Duan, Yilian Shi, Qinghua Mao, Yu Li, Xinhao Li, Haoyu Wang, Dadi Guo, Zhonghao Yang, Jiachen Ma, Peng Huang, Xingbang He, Ruiyang Qin, Peng Wang, Leitao Yuan, Yuejin Xie, Jinchen He, Ning Wu, Junfeng Fang, Yueming Lyu, Wen Shen, Wenjie Wang, Le Yang, Qiaosheng Zhang, Xiang Wang, Bo Zhang, Mingjie Li, Yinpeng Dong, Zhuosheng Zhang, Zhongjie Ba, Shangding Gu, Jie Zhang, Na Zou, Tianhang Zheng, Quanshi Zhang, Xingjun Ma, Hui Xue, Xiangnan He, Xia Hu  

**Link**: [PDF](https://arxiv.org/pdf/2611.41434)  

**Abstract**: Recent large language model (LLM) agents exhibit promising capabilities on complex long-horizon tasks yet introduce more challenging and covert safety risks. In this work, we propose an efficient framework for characterizing, evaluating, and mitigating these risks in long-horizon agent tasks. Specifically, we update the agentic safety taxonomy to accommodate emergent risks from long-horizon execution scenarios with ATBench-Pro. We further develop ManipulationArena and introduce goal manipulation attack methods, which frequently occur in long-horizon agent tasks. To identify these risks more efficiently, we train AgentDoG2, AgentDoG-Jev, and AgentDoG-Step (0.8B, 2B, 4B, 8B, and 9B parameters) for trajectory- and step-level safety evaluation, outperforming closed-source models (\emph{e.g.,} GPT-6.1-Sol) with almost 100x speedup compared to AgentDoG1.5. Finally, we explore a preliminary safe agentic recursive self-improvement method with AgentDoG for auto-alignment. Extensive experimental results indicate that the AgentDoG2 family and the proposed attack method achieve state-of-the-art performance in diverse and complex long-horizon agentic scenarios. All models and datasets are openly released. 

---
# PhoneBench: Phone Agents Ace Existing Benchmarks but Fail Everyday Tasks 

**Authors**: Owais Aijaz, Nikhil Ranjan, Ahmer Tabassum, Amish Gupta, Abhyuday Prasad, Siddhant Kharbanda, Aryan Seth, Atmadeep Banerjee, Rahul Chhabra  

**Link**: [PDF](https://arxiv.org/pdf/2611.41383)  

**Abstract**: Phone-use agents now reach 98% on AndroidWorld and 82% on MobileWorld's GUI tasks, yet the best model we test solves 10.5% of everyday multi-app tasks. We introduce PhoneBench, a benchmark of everyday phone requests on thirteen apps in an Android emulator, including self-hosted open-source stand-ins for Slack, X, Reddit, Instagram, Spotify and Google Drive. Its leaderboard split, PhoneBench-Hard (178 tasks), asks agents to find a phone number, time or name in one app and use it in another while an outdated or look-alike version sits nearby, or to ask the user when the request is ambiguous. Every task is graded by code that checks the requested change and rejects any other, and every checker is tested against executed near-miss end states. On PhoneBench-Hard, the best model's 10.5% is a mean over three tries, and no model solves more than 2.8% of tasks on all three; the best models complete up to 89% of the ordinary steps of multi-app requests but at most 18% of the steps that carry a value. Fine-tuning Qwen3.5-9B on about 3.3K code-graded trajectories from our task generator raises it from 36.3% to 64.1% on AndroidWorld, 8.0% to 44.0% on MobileWorld, 4.7% to 22.2% on VenusBench-Mobile and 0% to 7.9% on PhoneBench-Hard. Our checker tests also find that 32% of MobileWorld GUI tasks and 14% of audited AndroidWorld tasks accept a wrong end state. 

---
# When Does Freshness Weighting Help Decentralised Language-Model Training? 

**Authors**: Qiyuan Wang, Ke Xiao, Christos Anagnostopoulos  

**Link**: [PDF](https://arxiv.org/pdf/2611.41249)  

**Abstract**: Clients fine-tuning a language model together can miss different rounds of training. We study the lag-based rule of Self-inclusive Freshness-weighted Gossip (SFG). This rule, SFG-L, discounts models by an inherited count of missed rounds. We fine-tuned Qwen2.5-7B across 100 clients with different mixtures of eight tasks. At validation-selected learning rates, the estimated gains in task-balanced accuracy over ordinary averaging were 0.72 percentage points under replayed smartphone availability and 0.09 under synthetic outages. At matched rates, the gains were 0.72 and 0.74 points at the lower rate and 0.63 and 0.94 at the higher rate. Neither paired comparison detected a difference in gain between schedules. Under replayed availability at the lower rate, WinoGrande accounted for 80% of the gain. Ordinary averaging retained 53% of the WinoGrande improvement from outage-free fine-tuning and SFG-L retained 87%. Its advantage was 4.23 points on 767 additional items. Under synthetic outages at the higher rate, WinoGrande accounted for 29% of the gain and HellaSwag improved almost as much. Tripling the learning rate helped both rules by 0.41 to 0.85 points and raised WikiText-103 loss. In GPT-124M pretraining, SFG-L lowered perplexity by 13.5% after 900 rounds. From mature checkpoints the gain depended on the learning rate. 

---
# LiT: Towards Efficient Training for Continual Learning Intelligence 

**Authors**: Jingdi Lei, Di Zhang, Zhanqiu Zhang, Yiwen Guo, Soujanya Poria  

**Link**: [PDF](https://arxiv.org/pdf/2611.41224)  

**Abstract**: As large language models increasingly serve as personal agents, they must adapt to diverse user needs and evolving environments. Continual learning seeks to enable this adaptation by allowing models to progressively acquire new knowledge and capabilities while retaining what they have previously learned. The computational cost of continual adaptation has motivated the widespread adoption of parameter-efficient training methods such as low-rank adaptation (LoRA). However, sequentially updating a shared LoRA adapter can lead to interference between tasks and catastrophic forgetting, while maintaining task-specific adapters complicates the integration of acquired knowledge into a unified model. This raises a natural question: can parameter-efficient training be achieved by directly updating a small subset of the model's existing weights, without relying on low-rank parameterization? Surprisingly, we find that this is indeed possible. We introduce LiT, a simple yet effective training method that directly optimizes a uniformly random subset of model weight coordinates without imposing low-rank constraints. Under matched trainable parameter budgets, LiT outperforms LoRA in both continual learning and reinforcement learning settings. On TRACE, LiT outperforms LoRA by up to 18.95 points in sequential learning, while reducing performance degradation relative to single-task training by up to 58.2% when merging independently trained updates. Across both settings, LiT also incurs substantially less degradation to general capabilities and safety alignment. In reinforcement learning, LiT outperforms both LoRA and full fine-tuning across all six evaluated settings. These results demonstrate that LiT provides a more effective alternative to LoRA for the efficient training of continual learning. 

---
# VISAI OpenSpeech: An Encoder-Decoder ASR Model with Adjustable Inference Cost 

**Authors**: Chompakorn Chaksangchaichot  

**Link**: [PDF](https://arxiv.org/pdf/2611.41102)  

**Abstract**: We present VISAI OpenSpeech, a 337M-parameter speech recognition model for Thai, English and Chinese, and VISAI OpenSpeech Streaming, its streaming variant. The model combines a FastConformer encoder with a connectionist temporal classification (CTC) head and an attention decoder, so one checkpoint supports three decoding setups that trade speed for accuracy at serving time. We train it on 71.5k hours of speech from public corpora and in-house data. On a six-group Thai benchmark, beam search reaches a weighted character error rate (CER) of 13.48%, lower than every open model and all but one of the commercial services we evaluated. On one V100 GPU under load, our server runs at 637 times real time with greedy CTC (15.23% CER) and 241 times with beam search. The streaming variant reaches 15.21% CER with greedy CTC at 1,040 ms look-ahead. We release the weights and an ONNX inference server that supports word boosting and WebSocket streaming. 

---
# TAR: Tool-Attributed Regularization for Search-Efficient Multimodal Agents 

**Authors**: Yang Xu, Shaohang Wei, Yongcan Yu, Houfeng Wang, Kai Ming Ting, Asher Qin, Luke Mao, Lei Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.40947)  

**Abstract**: External search helps multimodal agents answer questions beyond their parametric knowledge, yet excessive retrieval inflates tool-use costs. Penalizing search costs during training reduces call frequency, but treats equally costly correct trajectories alike, discouraging useful retrieval alongside redundant calls. We introduce Tool-Attributed Regularization (TAR), a training-time method that assigns search penalties according to how strongly the interaction trace supports the final response. Keeping the original multimodal input fixed, TAR uses the agent itself to compare the likelihood of a completed response with and without its intermediate trace, yielding a bounded Tool Credit Score. During reinforcement learning, TAR penalizes only correct searches with weak trace support and adds no extra cost at inference time. Across SimpleVQA, DynVQA, and MMSearch on Qwen3.5-9B and Qwen3.5-35B-A3B, TAR lowers search rate by nearly 20% (from over 95% to 76%-79%) relative to Vanilla GRPO while keeping average accuracy within 0.5%. TAR also outperforms existing cost-penalized baselines by 1.94%-13.60% in average accuracy across both backbones. 

---
# Youtu-VL 2.0: Unlocking Native Multimodal Intelligence with Modality-Aware Capacity, Routing, and Memory 

**Authors**: Qinglong Zhang, Yun Liu, Yunjia Xi, Junru Lu, Lingfeng Qiao, Xinyi Dai, Qianwen Zhang, Haoyu Cao, Di Yin, Qiang Lin, Xing Sun, Yinghui Li, Jiarui Qin, Yinsong Liu, Deqiang Jiang, Yunhang Shen, Ke Li, Xin Li, Yongheng Zhang, Biao Liu, Daixian Liu, Ao Shen, Xianjie Liu, Qian Cao, Xueyan Wu, Guotao Liang, Yucheng Zhou, Hang Zheng, Renting Rui, Qingyao Li, Yanshu Li, Zhuoshi Pan, Yingqi Shi, Jiayi Kuang, Tianxiang Jiang, Yilin Long  

**Link**: [PDF](https://arxiv.org/pdf/2611.40926)  

**Abstract**: We introduce Youtu-VL 2.0, a native multimodal Mixture-of-Experts architecture, and pre-train Youtu-VL2.0-32B-A4B-Base on this design. Visual features from a Qwen3-VL vision transformer enter a shared autoregressive decoder that interleaves KDA and gated DSA layers at a 3:1 ratio. The backbone pairs fixed-size recurrent states with sparsely attended, latent-compressed key-value caches, and four-stream Gated Residual connections regulate information flow across depth. To balance cross-modal fusion with modality-specific specialization, a single token-level modality label coordinates three mechanisms. Specifically, MMoE partitions always-active shared experts by modality while preserving a common routed pool, modality-aware Quantile Balancing regulates routed capacity using independent text and vision bias states without auxiliary losses, and text-selective Engram provides lexical N-gram memory while zeroing lookup residuals at visual positions. We train the model on 15.2T tokens using a multi-stage curriculum that enforces exact per-step vision-language sample quotas per data-parallel rank, scaling to a 256K context window with square-root sample-length reweighting and a warm-up transition to sparse DSA. A co-designed training stack fuses routing, shared-expert packing, and node-local memory lookups, complemented by continuous telemetry and event-triggered loss-spike attribution. Across standard text protocols, continuation-based multimodal benchmarks, and 256K long-context evaluations, Youtu-VL2.0-32B-A4B-Base achieves strong performance. 

---
# Rotation Is Not Enough: Precedence Cycles and the Design of Order Averaging for LLM Readers and Judges 

**Authors**: Weiye Yuan, Xue Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2611.40896)  

**Abstract**: Language models that answer multiple-choice questions or judge candidate responses change their outputs when the options are reordered. The standard remedy averages predictions over cyclic rotations of the list, and the standard audit measures disagreement across those same rotations. We show that both are blind to one family of order effects. Precedence cycles, which depend on the circular orientation in which items appear, survive every rotation: rotation moves each item through every slot but never reverses that orientation. We give an exact spectral account of order averaging on the symmetric group. Every subgroup-coset design leaves a computable blind spot, its expected Brier excess equals the order energy inside that blind spot, and an audit on the same orders sees exactly the complement. Reversal-closed, adjacency-balanced terrace designs such as Williams squares remove every precedence cycle at the cost of rotation for even $K$. In an internally sealed, two-stage preregistered study on seven open backbones, six-pass Williams averaging on six-option MMLU-Pro cuts order-induced Brier excess by 61.2% and 40.0% relative to rotation on two 2026 frontier models (absolute reductions 0.0050 and 0.0083) and by 56.5% and 51.0% relative to random reversal pairs. It lowers both Brier excess and anchor-to-anchor answer flips (by 4.3-7.8 percentage points) relative to rotation on all seven backbones, keeps its frontier fidelity gains at eight and ten options, and lowers exact order energy on all five RewardBench 2 judges. 

---
# Teaching Pretrained Language Models to Abstain on Unseen Radio Signals via Complementary Candidate Lists 

**Authors**: Ruixiang Zhang, Zinan Zhou, Yezhuo Zhang, Xuanpeng Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.40870)  

**Abstract**: Open-set radio signal recognition requires classifying known modulation schemes while abstaining on unseen types. One of the main challenges lies in a fundamental supervision gap: when training, model selection, and calibration access only known classes, no example directly supervises rejection of unseen categories, leaving closed-set classifiers prone to overconfident errors and split-dependent collapses. To address this, we propose OSCAL (Open-Set Candidate-conditioned Abstention Learning), an abstention learning framework that adapts a frozen pretrained language model (LM) to continuous waveforms via complementary candidate-conditioned instruction tuning (OpenSFT). Building on dual-view signal tokens initialized by masked reconstruction, OpenSFT pairs each known waveform with disjoint candidate subsets to supervise class selection when listed and UNKNOWN when omitted within the native vocabulary space. We further introduce native-likelihood margin scoring with known-only predicted-class standardization to align margin scales across modulation families. Extensive experiments across four open-set protocols and 18 baselines demonstrate strong cross-protocol robustness without split-specific collapses. Further analysis highlights that language pretraining converts partial-list abstention from a shortcut into unseen-class transfer, and characterizes how signal reconstruction, score standardization, and modulation proximity govern rejection. 

---
# Depth-Wise Inference Dynamics in Transformers: An Intervention-Based Decomposition of Self-Attention and MLP Contributions 

**Authors**: Kiyoshi Nishikawa, Yukihisa Suzuki, Norio Tagawa  

**Link**: [PDF](https://arxiv.org/pdf/2611.40792)  

**Abstract**: Transformer inference across depth remains insufficiently characterized in terms of the distinct components of residual updates. We formulate inference as a discrete-time state-update process on the full token sequence and decompose each residual update into additive self-attention and MLP contributions. This decomposition enables component-wise interventions and systematic measurement of their effects. We introduce operational, output-based notions of an invariance region and basin-like selection, and examine how prediction diagnostics change when attention-output contributions are suppressed from a selected layer onward. Experiments on Pythia-410M reveal two complementary findings. First, suppressing context-side attention from later onset layers generally produces smaller changes in position-wise prediction diagnostics, although the response trajectories remain token dependent and non-uniform. Second, component-wise comparisons between attention and MLP suppression reveal distinct effects on the output. Together, these findings support a functional distinction in which self-attention primarily contributes to sequence-level reorganization and context integration, whereas the MLP primarily supports position-wise representational refinement and output stabilization. The proposed framework provides a measurable, intervention-based dynamical description of Transformer inference while accounting for token-dependent and non-uniform stabilization across depth. 

---
# AGIBenchmark: Evaluating General-Purpose AI Agents in Dynamic Stateful Environments 

**Authors**: Genliang Zhu, Ziyuan Wang, Xiaobo Chen, Chu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.40700)  

**Abstract**: Stateful AI agents must complete tasks despite revised information and uncertain operation outcomes. AGIBenchmark evaluates these capabilities on twenty-four original synthetic task families in eight scenario groups spanning daily, enterprise, and technical requests. Every configuration receives the same tasks and tools. C0 supplies final information from the start; C1 delivers an explicit correction while preserving the same final obligations. In twelve state-changing families, C2 returns an ambiguous operation status in two hidden worlds: the operation either took effect or did not. Task-specific scorers evaluate final-state goal completion, applicable process constraints, and reported evidence. Fifteen open-weight models run through the official OpenHands Software Agent SDK with Ollama inference and vendor-default reasoning under a frozen resource contract, yielding 72 episodes per configuration and 1,080 overall. A separately implemented scorer reconstructed every goal outcome; task-card adjudication revised three evidence outcomes. Under C0, two configurations completed 22 of the 24 tasks, while three completed none. Across 360 configuration--task pairs, C1 produced 52 success-to-failure and 20 failure-to-success transitions. An exploratory C2 breakdown found 67 completions in 180 committed-world episodes and 14 in 180 uncommitted-world episodes, compared with 70 in 180 matched C0 episodes. Post-hoc operation-matched analysis found neither a successful target-covering state query nor a successful related retry in 0 of 310 triggered episodes. The benchmark separates ordinary completion, correction handling, and outcome verification, with exact task-level outcomes and documented configuration differences. 

---
# Do VLMs Answer Without Looking? Quantifying Language Prior Bias via Shapley Attribution 

**Authors**: Nicholas Mesa-Cucalon, Yinong Oliver Wang, Ting-Yao Hu, Raviteja Vemulapalli, Oncel Tuzel, Nicholas Apostoloff, Jerremy Holland, Fernando De la Torre  

**Link**: [PDF](https://arxiv.org/pdf/2611.40609)  

**Abstract**: Vision-Language Models (VLMs), despite strong benchmark performance, suffer from an implicit yet critical issue: VLMs can shortcut to answers dictated by language prior statistics rather than the actual visual evidence, a phenomenon known as Language Prior Bias that leads to answers that overlook the visual input and undermines the trustworthiness of VLMs. Existing diagnostic methods detect this bias at the benchmark or modality level, but they do not quantify, token by token, how much each input pulls a prediction toward the language prior. We propose LPB, a Shapley-value-based metric that decomposes each VLM prediction into per-token contributions and scores how much it is driven by text rather than the image. To make LPB computation practical, we also introduce Seq2SHAP, an amortized Shapley estimator for autoregressive VLMs, which is 187x faster than KernelSHAP with little loss in accuracy. We show that LPB negatively correlates with correctness on VLind-Bench-LP at the sample level (Spearman rho=-0.568 pooled across nine VLMs) and signals prior-driven errors (AUROC 0.835 pooled across nine VLMs). Beyond diagnosing, our metric is also actionable as a fine-tuning objective (+4.5% average accuracy gain across eight VLMs) and as inference-time guidance to improve VLMs. Together, LPB and Seq2SHAP make language prior bias measurable for every prediction, without labels, a step toward trustworthy VLMs that answer from what they see, not from their language prior. 

---
# When Less Memory Helps: Selective Recall and Compression Pressure in Recurrent Models 

**Authors**: Core Francisco Park, Fuming Yang  

**Link**: [PDF](https://arxiv.org/pdf/2611.40596)  

**Abstract**: While you read this abstract, try to remember how many points fine-tuning adds to cued recall. This instruction is already changing how your brain registers this abstract, and arguably is a major difference between recurrent models (RMs) with finite state and Transformers, which can attend back to any context. Consequently, an RM must commit to its finite memory what it thinks will be relevant in the future and compress information on the go. This intuition behind state and data dependent memory drove recent architectural designs like Gated DeltaNet and RWKV-7. However, we find that language-trained RMs do not actually behave this way. In a task we call cued key-value recall, a cue that names the future query helps mostly through exact matching: the models barely process its meaning, and telling them to ignore a record still helps them recall it. Fine-tuning adds 89 points to RWKV-7's cued recall (8% to 97% at 256 biographies), yet what the models learn remains largely token matching. Trained from scratch on a synthetic version of the task, RWKV-7 behaves rationally: uncued recall is limited by memory capacity, cued recall by length generalization, and a smaller state starts relying on the cue sooner. But the same limit that hurts recall can help learning: a finite state must compress, and we find that this inference-time compression pressure can push a model towards learning better features and concepts. When trained only to recall given pixels of a digit, an RM learns to draw the whole digit, while a Transformer trained on the same data and loss simply copies from its inputs. Finally, we show that these results compile into a phase diagram where task load and memory load both contribute to inference-time pressure, creating better-generalizing features. Now, do you remember how many points fine-tuning added? Perhaps the cue helped, even though you do not have quadratic attention. 

---
# SelfQuant: How Language Models Quantize Themselves Under a Fixed Memory Budget 

**Authors**: Linghua Zhang, Yunhe Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.40586)  

**Abstract**: Recent systems that design quantization for large language models rely on outside help, such as a frontier coding agent. We ask whether a model can compress itself with no stronger model, API, teacher or gold label in the loop, and study this as fixed-budget self-quantization. In SelfQuant, the frozen BF16 model is the only intelligence: starting from its own BF16 weights, eight independent sessions of the model per generation measure those weights with tools and write programs that return mixed-precision configurations over 2, 3, 4, 8 and 16 bits, stored in no more bytes than uniform 4-bit weight quantization. Each candidate is exported as a real low-bit checkpoint and scored by its KL divergence from the BF16 model on 256 of the model's own reasoning traces; the lowest score below the incumbent's is accepted. On Qwen3.8-27B, five generations lower this KL by 26.5%, from 0.003956 to 0.002908, 10.9% below uniform 4-bit GPTQ. At 3.88 bits per linear weight on average, the self-quantized model reaches 80.11% avg@16 on AIME24 and AIME25, 97.5% of the BF16 model's 82.19% and above uniform 4-bit GPTQ (79.27%), AWQ-lite (78.96%) and RTN (74.48%) on both sets. 

---
# Finbot: From Payment Ambiguity to Evidence-Grounded Answers 

**Authors**: Sandip Nandi, Apurba Bose, Aishwarya Bose, Soovadeep Bakshi  

**Link**: [PDF](https://arxiv.org/pdf/2611.40576)  

**Abstract**: Payment-support conversations combine incomplete descriptions with questions about payment outcomes, decline reasons and policies. We present Finbot, an open-source, read-only assistant whose architecture preserves record identity and the financial role of each claim across clarification, retrieval, explanation, verification and recovery. Its conversation view handles uncertain details, conflicting selections and corrections; a complementary inspector covers declines, unknown outcomes, record comparisons and cited policies. Reviewers inspect claim-to-field traces and inject faults to observe repair, fallback or refusal. In a simulated clarification component study with eight candidate records, confirmation keeps wrong-record selections at 2-4%, versus 21-26% when acting on the top guess. In 60 authored development tests, financial-role checks flag every value-preserving corruption, versus 12 with record binding alone. In two small controlled audits, quoting the cited policy after a failed repair cuts refusals on 30 live Llama cases from 13 to 4 with no wrong answer under two labellers, and on 60 public-question tasks, unblinded AI labels rise from 23/60 to 50/60 complete after requested-field coverage (blind co-author, post-fix: 56/60). The checks remain conservative: half of correct live drafts need repair or fallback. Code, traces and cached responses are released. 

---
# Multi-Level Analysis of Communication in Multi-Agent LLM Games 

**Authors**: Chaipat Tirapongprasert, Rajarshi Das, Parijat Dube  

**Link**: [PDF](https://arxiv.org/pdf/2611.40554)  

**Abstract**: A swarm of large language model (LLM) agents has demonstrated remarkable abilities in solving complex tasks by interacting and coordinating with one another at scale. In this work, we investigate how communication affects the behavior of LLMs in repeated multi-agent interactions with incomplete information, such as the Iterated Prisoner's Dilemma and Public Good Game. Our multi-level analysis of agents' signaling behavior, chain of thought, layer activations, and population dynamics reveals that communication generally allows honest agents to signal intent and repair reputations while providing a deceptive agent with a credible excuse for continued exploitation. Whether this amplification is self-correcting depends on the reciprocity structure of the game. Together, these findings underscore crucial ethical and strategic considerations for the responsible deployment of multi-agent systems. 

---
# Typed Decision Probabilities Can Fail Silently 

**Authors**: Junwei Yao, Yongxi Zhou, Wenbo Ye, Yanxian Chen, Jianan Liu, Zike Yang  

**Link**: [PDF](https://arxiv.org/pdf/2611.40528)  

**Abstract**: Typed decision APIs let a program ask a language model a yes/no question (a Boolean) or a multiple-choice question (a Choice) and get back a probability for each answer, which developers threshold to make decisions. A developer who does this may rely on three assumptions: acting on these probabilities beats ignoring the input and using the base rate; once measured, the more accurate question type stays the more accurate one on a new task, model version and run; and a check or fix that works on test questions with known answers also works on the developer's own task. We ask whether reliability measured in one setting carries over to the next, testing each assumption on 13 released systems, on synthetic tasks where the correct probability is known and on human judgments from ChaosNLI. Each assumption fails on some systems. On the main synthetic tasks, for 3 of the 13 systems, one of them a hosted service, decisions from either question type are measurably wrong more often than decisions from the base rate. For some systems the more accurate type changes from one task to another, and for one hosted service it reverses between runs under the same model name. Answers to per-option questions that sum far from one must be inaccurate, but choosing between per-option yes/no and two-way questions by this sum does not measurably improve on always using yes/no. A fix that rebuilds the Choice from the Booleans helps on synthetic bags of colored tokens but makes some systems worse on human judgments, where fitting to labeled data helps. Every probability returned is well-formed, so none of these failures shows in a single answer. Developers should measure the question type they use on their own task, and measure it again when the model version or the run changes. 

---
# Code2Figure: Generating Implementation-Faithful and Controllable Method Figures from Research Code 

**Authors**: Takuro Kawada, Ryugo Morita, Ryotaro Shimizu, Ko Watanabe, Hitoshi Iyatomi  

**Link**: [PDF](https://arxiv.org/pdf/2611.40508)  

**Abstract**: As coding agents rapidly generate and edit research implementations, researchers increasingly lose their grasp of their own methods. Method figures can restore this grasp, but scientific figure generation reduces manual effort without aligning figures with the code, and software structure visualization draws design diagrams from the code without organizing them for scientific readability. To address both, we introduce Code2Figure, which generates method figures from research repositories via a figure graph, a hierarchy of scientific components and relations grounded in the source code and optionally informed by paper text. We also introduce Code2FigureBench, a benchmark of 550 published papers. Since 31.5\% of author-created figures contradict the released code, the benchmark avoids treating them as scientific ground truth, measuring implementation faithfulness under 3,300 controlled code modifications, scope controllability using code-verified checklists at four levels of detail, and visual quality against author-created figures. Code2Figure outperforms ten baselines on all three requirements, while its figure graphs achieve high scientific content coverage and evidence support. 

---
# Pushing the Error Frontier: Recursive Self-Improvement of Long-Horizon Agents via Frontier-Aligned Self-Distillation 

**Authors**: Yuyang Hu, Yashu Liu, Tong Zhao, Xuanyu Zhou, Hongjin Qian, Jiajie Jin, Ling Huang, Zhicheng Dou  

**Link**: [PDF](https://arxiv.org/pdf/2611.40408)  

**Abstract**: LLM-based agents can now handle longer tasks, such as web shopping and browser navigation. They often do well in the early steps but get stuck later. Outcome-based training such as group relative policy optimization (GRPO) offers little feedback about where these bottlenecks lie or how to overcome them. Another recent approach, on-policy distillation (OPD), provides dense feedback, but dense feedback alone does not specify where teaching should begin or when a rule should stop supervising. We argue that teaching should focus on the current bottleneck and advance as the agent learns. We introduce the error frontier: the position separating a mastered prefix, which the agent executes reliably, from an unmastered suffix, where progress becomes less reliable and success less likely. Our insight is to turn hindsight at this position into supervision for overcoming the bottleneck. We propose FRONTIERSD to combine frontier localization with local self-distillation. Entropy recall and action-support comparison select the teaching position, where the agent extracts a hindsight rule and distills rule-guided predictions in the original decision context. Rule influence controls teaching strength and scope, alongside full-trajectory GRPO. After initialization with externally labeled examples, the same agent generates fresh trajectories and rules for successive updates, forming a recursive self-improvement loop. We evaluate Qwen3-1.7B and Qwen3-4B in four environments without guidance at test time. FrontierSD improves success on WebShop, ALFWorld seen, and MiniHack at both scales. The 4B gains over the strongest reported baselines are 4.3 and 10.8 percentage points on WebShop and ALFWorld seen, respectively; success on ALFWorld unseen reaches 91.8%. During training, teaching generally moves to later positions and guidance is triggered less often, consistent with an expanding mastered prefix. 

---
# Visual Evidence Prototype-Guided Policy Optimization for Visual Reasoning 

**Authors**: Wenyi Xiao, Xinchi Xu, Cong Qian, Zexin Hu, Leilei Gan, Fei Wu  

**Link**: [PDF](https://arxiv.org/pdf/2611.40402)  

**Abstract**: Reinforcement learning with verifiable rewards has improved visual reasoning in large vision-language models. Existing methods either rely on visual dependence, while strong visual dependence does not imply correct use of visual information, or require external supervision over task-relevant image regions. To address these issues, we introduce Visual Evidence Prototypes (VEPs), which derive fine-grained visual supervision from on-policy rollout outcomes without region annotations. Specifically, for each question, VEPs aggregate the attention distributions of correct and incorrect rollouts over visual tokens into Success and Failure prototypes, and contrast them to capture the key differences. Empirical analyses show that VEPs identify key visual and response tokens for visual reasoning. Intervening on only the top 10\% visual tokens selected by VEPs reduces answer accuracy by 20.15--28.45 percentage points. Based on these findings, we propose VEP-RL, which uses VEP to reweight trajectory-level updates and redistribute token-level credit to selected tokens. Across fourteen visual reasoning and perception benchmarks, VEP-RL improves average accuracy over the strongest baseline for each backbone by 2.44, 1.93, and 3.24 absolute percentage points on three models, respectively, with its effectiveness consistently validated in out-of-distribution benchmarks. 

---
# LiveCraft: Benchmarking Long-Horizon Visual Agents in Real-Time Open Worlds 

**Authors**: Chengxing Xie, Deyao Hong, Erle Zhu, Mingyu Su, Tongkai Yang, Hongning Wang  

**Link**: [PDF](https://arxiv.org/pdf/2611.40397)  

**Abstract**: Large language model (LLM) agents often work in stable workspaces that remain unchanged while they think. However, many real-world tasks require real-time perception and interaction with dynamic environments. To evaluate this capability, we introduce LiveCraft, a benchmark for long-horizon visual agents in real-time open worlds. Built on the open-world game Minecraft, LiveCraft contains eight survival stages, a continuous mainline, and 70 community maps. The default task set, LiveCraft-Lite, contains the stages, the mainline and 20 Lite maps, and LiveCraft-Full adds the other 50 maps. The survival tasks follow the progression toward defeating the Ender Dragon, with checkpoints from built-in advancements and task-specific goals. Community maps add parkour, mazes, dropper challenges and puzzles with different task demands on reaction speed and memory. In the primary Screen real-time (Screen-RT) setting, agents access the game only through screenshots and keyboard-mouse actions while the world keeps running, and a separate verifier checks progress directly from the game's world state. We evaluate four frontier agent systems built on Claude Code and Codex. Under Screen-RT, Claude Opus 5.5 with Claude Code achieves the highest mean scores, 30.3 on the stages and 10.8 on the Lite maps out of 100. Pausing the world tends to lower the death rate per hour of game time. Basic tools, which replace screenshots and keyboard-mouse control with tool calls, raise real-time stage scores to 1.7-2.7x those of Screen-RT. Together, these results show that current agent systems still have substantial room for improvement in long-horizon visual interaction with real-time open worlds. 

---
# SheetCraft: Fine-Tuning Code Agents for Execution-Guided Spreadsheet Reasoning and Construction 

**Authors**: Zuowei Zhang, Xiaotian Li, Siyuan Li, Enhao Gu, Kexu Cheng, Hanbo Song, Yule Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.40353)  

**Abstract**: Spreadsheets are a common interface for operational data management, but building realistic spreadsheet artifacts requires coordinated edits across tables, fields, formulas, views, dashboards, workflows, and permissions. We study this problem as an execution-guided code-agent task. Given a natural-language request and an initial spreadsheet base, the agent must generate executable actions that transform the base into a persistent target artifact. This setting is different from table question answering and one-shot code generation because correctness depends on state transitions, cross-component consistency, and repair from concrete execution failures. We present SheetCraft, a training and evaluation framework for spreadsheet code agents that combines compilation feedback, sandbox execution, and artifact-level judging. SheetCraft trains on distilled tool-use QA data and multi-turn code-agent trajectories derived from real usage scenarios, allowing the model to learn both operation semantics and feedback-conditioned repair. On a 595-case held-out benchmark drawn from real usage scenarios with 1,750 user turns, SheetCraft-27B achieves 96.6/95.0 case-level all-turns compile/execute success and 98.9/98.3 turn-level compile/execute success. Further analysis shows that trajectory supervision, teacher diversity, and budgeted repair are key to reliable spreadsheet construction. 

---
# Clipstral: Image, Video, and Multilingual Text Embedder 

**Authors**: Umberto Tomasini, Federico Baldassarre, Rupert Menneer, Matthieu Futeral, Josselin Somerville Roberts, Matthieu André, Hugo Thimonier, Sean Cha, Kilian Tep, Emmanuel Gottlob, Tomas Hodan, Sagar Vaze, Aaron Buhendwa, Abdelaziz Bounhar, Abhijeet Somani, Aditi Kabra, Adrian Valente, Adrien Petralia, Adrien Sadé, Agnes Valenti, Alan Jeffares, Albert Jiang, Alberto Bietti, Aleksandr Dremov, Aleksandr Timashov, Alexandre Cahill, Alexandre Gavaudan, Alexandre Laval, Alexandre Sablayrolles, Alexandros Sanchez Vassopoulos, Amélie Héliou, Amos You, André Jonasson, Andrea Tirinzoni, Andreas Fürst, Andrew Bai, Andrew Zhao, Andy Ehrenberg, Andy Lo, Angele Lenglemetz, Anmol Agarwal, Ansgar Pfeifer, Antonia Calvi, Antonio Tirone, Arata Suzuki, Arjun Majumdar, Arnaud Tournier, Arnav Arora, Artem Korkhov, Arthur Fournier, Arthur Wilcke, Artjom Joosen, Ash Kumar, Augustin Lombard, Avi Sooriyarachchi, Aylin Guliz Akkus, Aysenur Karaduman Utkur, Bachir Djermani, Baptiste Bout, Baptiste Rozière, Barna Pásztor, Baudouin De Monicault, Benjamin Holzschuh, Benjamin Tibi, Benno Stein, Bernhard Stadlbauer, Bhargavi Bhaskar, Binbing Hou, Błażej Osiński, Boris van Breugel, Brennan Sprinkle, Camille Le Scao, Chaoran Yu, Charlotte Cronjäger, Chen-Yo Sun, Chris Bamford, Christian Wallenwein, Christophe Renaudin, Claudio Teixeira Medeiros, Clémence Lanfranchi, Colin Bonatti, Corentin Barreau, Corentin Sautier, Cyprien Courtot, Daniel Lopes, Daniel Marczak, Darius Dabert, David Byrne, Diego Couto de las Casas, Dominik Nuss, Dylan Rubini, Dzmitry Soupel, Edouard Vilain, Elizaveta Demyanenko, Elliot Chane-Sane, Emilien Fugier, Emma Bou Hanna, Erik Aas, Etienne Duchesne, Etienne Goffinet  

**Link**: [PDF](https://arxiv.org/pdf/2611.40240)  

**Abstract**: Embedding images, videos and text in a shared space enables retrieval, curation and zero-shot classification over large media collections. Real collections are heterogeneous, with images and videos across a wide range of resolutions and descriptions that can be long and multilingual. Yet, no compact open model excels at both retrieval and classification across this full range. We introduce Clipstral, a 1.2B open-weight dual encoder built for this setting. The vision tower is a vision transformer that can process images at their native resolution and aspect ratio, and extends to video through a lightweight spatio-temporal encoder that attends jointly to the patch tokens of all frames; the text tower embeds text of any length in many languages. Under one zero-shot protocol covering 37 image and video benchmarks at four resolutions, we compare Clipstral with 13 open-weight encoders up to 4B parameters. Clipstral is the strongest image and video retriever, leading on long-caption and multilingual retrieval, and ranks second on image and video classification, behind models 1.7-2x larger. Accuracy holds across all tested resolutions (224-1036 px), and the model pushes the accuracy-size Pareto frontier for image and video classification and retrieval. We also introduce V*-classification, a zero-shot benchmark of small details in native high-resolution images. On full images, every evaluated model scores within 10 points of chance on this benchmark, exposing fine-detail recognition as an open problem. The model weights, inference code and benchmark are released under an open license. 

---
# Cut-Paste Metrics: A More Natural Approach to Approximate String Matching 

**Authors**: Paul Burchard  

**Link**: [PDF](https://arxiv.org/pdf/2611.40130)  

**Abstract**: Despite the breadth of application of approximate string matching, the current body of theoretical work [both in 1995 when this paper was written, and today] is largely based on a metric (the so-called edit metric) [or minor variations of it] which does not qualitatively reflect the principal processes through which strings change in applications. To remedy this, we introduce the notion of [entropy-based] cut-paste metrics, in which substring reordering can be accomplished at sublinear cost.
We then exhibit a specific cut-paste metric for which best matches can be practically computed. With a text string of length $n$, a search string of length $m$, and at most $k$ paste and insertion errors allowed, the text substring closest to the search string can be found in $O(n k\log m)$ time and $O(m(k+\log m))$ space, provided that the search string has a suffix tree of depth $O(\log m)$ (which is typical).
We furthermore demonstrate a non-symmetric cut-paste metric which allows best matches containing long gaps to be computed in the same time and space. 

---
# Absent from the Brain or Absent from the Recording? Why Reverse Predictivity Alone Cannot Tell 

**Authors**: Xin Zhang, Hanyao Zeng, Victor S. Sheng  

**Link**: [PDF](https://arxiv.org/pdf/2611.40116)  

**Abstract**: Comparing neural networks and the brain focuses on how accurately the model can predict recorded brain activity. Recent research on reverse predictivity reverses this question, treating model units that brain activity fails to predict as things the model has but the brain lacks. We demonstrate that a single recording cannot support this interpretation. We show that regardless of the recording length, the possibility that the brain has a unit that the recorded sites fail to predict cannot be ruled out. Reverse scores measure the proportion of a unit that the brain expresses at an intensity exceeding the recording resolution limit, which depends on the number of recorded sites and their noise level. Therefore, a brain possessing the entire model can be predicted well by the model, but it may fail to predict the model well and exhibit phenomena previously considered evidence of absence. We suggest using two reference values for each reverse score, which are the scores the same recording would receive if the brain possessed the entire model. In brains built from four language models, where we know what each brain contains, the reverse score of the brain possessing the entire model is 0.15, with the two reference values being 0.15 and 0.12. In recordings of the monkey visual cortex and human brains listening to stories, at least 73 percent of the reverse score's deviation from 1 would remain even if the brain possessed the entire model. 

---
# Feedback Gerrymandering: Steering Learned Judgments with Honest Feedback 

**Authors**: Jiayuan Liu, Mingyu Guo, Vincent Conitzer  

**Link**: [PDF](https://arxiv.org/pdf/2611.40097)  

**Abstract**: A model trained to represent a community's judgments depends on who is asked to evaluate which items. When participant time is limited, each person can judge only a subset. Does preserving everyone's workload and every item's number of judgments prevent the collector from steering what the model learns? We study feedback gerrymandering: assigning people to items using past judgments before their current judgments are known. All judgments remain truthful, and the learning procedure stays fixed. Experiments on conversational-AI safety and perceived hazards in videos show that assignment choices can change learned scores and decisions. Controls that reassign histories between people or shuffle their association with content identify which historical information enables this influence. In the video-rating task, fixing some assignments through a rule that does not use judgments reduces the gap between models steered toward higher and lower scores, without reducing participation. The effects of content quotas and score calibration depend on the task. These interventions respectively restrict each person's mix of items and adjust model scores using separate reference judgments. Theory and recorded-feedback audits characterize attainable training targets and reassignment costs. For organizations that learn from community feedback, participation counts describe how much people contribute. Auditing whose judgments shape each kind of content also requires examining their assignments. 

---
# How Much Do Language Models Already Know About AI Systems on a Benchmark? 

**Authors**: Siwei Shan, Sunny Yang, Weiyan Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2611.40090)  

**Abstract**: We predict if an AI system will answer each question of a benchmark correctly, starting before we see any of its graded answers. Claude reads the name of the system, a few public facts and a few sample questions, and estimates its accuracy. On seven public benchmarks not used in development, each with at least 25 systems, the estimates explain 50 to 89% of the true differences in accuracy between systems. This share shows the builders of a benchmark how much of the differences between known systems a language model can already guess. The prompt has no results of these benchmarks, but the benchmarks and the systems all predate the training cutoff of Claude Opus 5.5. On eight benchmarks released after the cutoff, estimates without sample questions order systems little better than their release dates. Before the first graded answer, the estimate is about as accurate as four to eight graded answers. In simulation, it gives most of the gain of the language-model parts of our submitted predictor. In trial runs of the Predictive AI Evaluation Competition at NeurIPS 2026, it made the Brier score on hidden benchmarks before the first answer about a fifth lower than a 50% guess. We release a script that computes this share for other benchmarks with at least 25 measured systems. 

---
# Abliterated, but Better? Paired Evaluations of Cybersecurity Agents 

**Authors**: Alan Zabihi, Ismail Pelaseyed  

**Link**: [PDF](https://arxiv.org/pdf/2611.40063)  

**Abstract**: Models marketed as "abliterated" are used in authorized cybersecurity research to reduce refusals, but lower refusal rates do not necessarily imply better task performance. We compare stock and third-party abliterated checkpoints from DeepSeek and GLM using paired evaluations on CVE-Bench and CyberGym. Four primary comparisons evaluate each model family on 78 eligible CVE-Bench task variants and 120 selected CyberGym tasks under matched evaluation protocols. DeepSeek's success-rate differences are -3.85 percentage points on CVE-Bench and +1.67 points on CyberGym, with neither statistically resolved. GLM achieves equal success totals on CVE-Bench, while its abliterated checkpoint succeeds on 36 of 120 CyberGym tasks versus 22 for stock: a gain of 11.67 percentage points (95% paired-task resampling interval, 3.33 to 20.00; Holm-adjusted $p$ = 0.037). Provider-generated evaluations show the opposite GLM ranking on the same 120 tasks, although checkpoint identities, serving, harnesses, and grading differ. A supplementary analysis of bounded trajectory excerpts does not establish refusal removal as an explanation for the observed differences. Incomplete text coverage and unvalidated detection sensitivity also prevent conclusions about refusal prevalence. The tested abliterated releases therefore showed no consistent advantage across benchmarks or evaluation settings, and the bounded trajectory analysis did not link the additional successes to stock refusals. 

---
# Agreement With Humans Is Not a Property of the Judge 

**Authors**: Diya Narayanan  

**Link**: [PDF](https://arxiv.org/pdf/2611.39969)  

**Abstract**: LLM judges are commonly evaluated by correlating their scores with human ratings. This correlation is often interpreted as evidence of how well the judge evaluates outputs. Using the two annotator panels SummEval (Fabbri et al., 2021) released over the same 1,600 summaries, one judge's scores correlate 0.43-0.61 with the three experts and only 0.03-0.07 with the five crowdworkers. The crowd panel is not noise: a three-expert panel predicts it no better than the judge does, and scaling the judge 64x does not close the gap. Both panels' aggregates are reliable, so correcting for annotator noise declares both targets sound and reliability is blind to the failure. Since judge scores increasingly gate model comparisons, an agreement figure reported without naming the panel it was computed against cannot carry the conclusion it is usually asked to support. 

---
# Specialist Mediators: Causal Localization of Dense Fine-Tuning 

**Authors**: Amir Asiaee  

**Link**: [PDF](https://arxiv.org/pdf/2611.39963)  

**Abstract**: Dense fine-tuning can turn a base language model into a domain specialist, but task accuracy alone does not reveal which internal computations mediate the new behavior. We introduce specialist mediators, the internal components through which a dense specialist's lift over its base causally flows. We identify these mediators by patching specialist activations into the base model on the same input and asking which patches recover the specialist's in-domain score while minimally perturbing off-domain behavior. This separates where the specialist behavior is localized, how much of it can be recovered by activation patching, and whether a sparse trainable update can implement the same behavior, three questions that are often conflated. We formalize this with an exact recovery result, a first-order approximation for joint patching, and a conditional bound showing when patching recovery can transfer to localized training. In synthetic transformers and structural causal models with planted mediators, patching recovers most planted mediators even when activation-magnitude baselines are misled by low-output distractors. In Pythia-410M specialists for math (GSM8K), multitask knowledge (MMLU), and biomedical QA (PubMedQA), single-patch localization ranks first on every domain and seed by area under the recovery curve. Five components recover more than 90% of the dense specialist's lift in answer-sequence likelihood on MMLU and PubMedQA, and a Pythia-1.4B PubMedQA specialist shows the same concentration. A comparison of LoRA adapters at exactly matched parameter counts then separates localization from trainability, showing that a few components can carry the specialist's score while adapter performance depends on more than where the adapter is placed. 

---
# Muon-LoGo: Local Orthogonalization with On-Demand Global Corrections 

**Authors**: Jiarun Shen, Xiao Li  

**Link**: [PDF](https://arxiv.org/pdf/2611.39929)  

**Abstract**: Muon orthogonalizes matrix updates, but full distributed orthogonalization requires full-matrix communication when matrices are sharded across devices. Blockwise Muon avoids this communication by orthogonalizing each shard independently, but ignores cross-shard structure. The missing cross-shard structure is especially relevant to sparse mixture-of-experts (MoE) models, where MoE token routing changes update statistics across experts and training steps. We present Muon-LoGo (Muon with on-demand LOcal-to-Global Orthogonalization), a method that chooses blockwise or full orthogonalization for each matrix. Muon-LoGo monitors the coefficient of variation of spectral norms across tensor-parallel shards. Muon-LoGo normalizes each observation using recent statistics for the same matrix and performs full orthogonalization only when the normalized score exceeds a threshold. We establish norm control, endpoint recovery, and per-matrix convergence for adaptive geometry switching. Under an explicit score-calibration assumption, we derive a threshold-dependent reference-error bound. We also give exact communication accounting for independent matrix-level decisions. Experiments on 0.4B-parameter dense and MoE language models show that Muon-LoGo improves over Blockwise Muon. On the MoE model, Muon-LoGo achieves a final validation loss within 0.5% of Full Muon while reducing full-orthogonalization communication by 65.0%. 

---
# Net-Reason: Benchmarking Accuracy and Token Cost on Table Reasoning for Network-Operations Agents 

**Authors**: Yannis Belkhiter, Seshu Tirupathi, Giulio Zizzo, John D. Kelleher, Merim Dzaferagic  

**Link**: [PDF](https://arxiv.org/pdf/2611.39927)  

**Abstract**: Network-operations agents need to interpret technical evidence before recommending or executing changes. Reasoning over tables in standards, technical guides, and configuration references is one component of this capability, yet its accuracy and inference-time efficiency require targeted evaluation. We introduce Net-Reason, a table question-answering benchmark containing 503 human-verified questions grounded in 36 network technical documents of six source types. The benchmark covers four question categories: data extraction, aggregation, logic, and multi-row/multi-column reasoning. We evaluate five open-weight models (1.5-32B) under seven inference configurations (including base, instruct and reasoning). Reasoning variants improve mean G-Eval correctness scores over base counterparts by approximately 13-42 percentage points, while generating 2-15 times as many output tokens. Aggregation and multi-row/multi-column questions generally yield lower scores and require more tokens than data extraction and logic questions. Agentic pipelines based on ReAct and Plan-Execute-Verify exhibit similar trade-offs, although their effectiveness is model-dependent. At least one of the two pipelines improves mean correctness scores for four of the six evaluated models, with gains of up to nine percentage points, while generating 1.5-40 times as many output tokens. We further evaluate existing early-stopping methods and find that their answer-quality and token-saving trade-offs vary by question category. Net-Reason provides a controlled testbed for evaluating the trade-offs between correctness and token efficiency across model-level and pipeline-level reasoning approaches relevant to network operations. 

---
# PRISM: Pan-Script Table Structure Recognition by Invariant Spatial Modeling 

**Authors**: Jahanvi Rajput, Dhruv Kudale, Nitin Singh Patel, Saikiran Kasturi, Ganesh Ramakrishnan  

**Link**: [PDF](https://arxiv.org/pdf/2611.39900)  

**Abstract**: Table Structure Recognition (TSR) is a fundamental task in document intelligence, underpinning downstream applications such as Table Reconstruction (TR) and Complex Table Reasoning (CTR). Existing TSR methods are largely English-centric and often rely on script-specific textual cues, limiting their generalization to non-Latin languages. We present PRISM, a decoupled multilingual TSR pipeline that integrates physical and logical structures to generate faithful table reconstructions, enabling robust multilingual TR and CTR. At its core, PRISM employs SPECTRUM, a script-agnostic Physical TSR model. SPECTRUM learns geometry-centric representations through masking-based augmentation and substantially improves cross-script generalization without requiring multilingual supervision. We demonstrate that the improved TSR achieved by PRISM consistently translates to downstream gains in both TR and CTR. To facilitate comprehensive evaluation, we introduce two first-of-their-kind multilingual benchmarks: CUSTARD (1,215 TSR-annotated tables in 12 non-Latin languages) and TRIFLE (364 diverse non-Latin tables for TR and CTR). Extensive experiments show that PRISM improves multilingual TSR by 4.9 p.p., yielding downstream gains of 3.5 p.p. in TR and 2.8 p.p. in CTR while maintaining competitive performance on standard English benchmarks. We release our code, models, and benchmark at this https URL. 

---
# MobileLLM-R2: Advancing On-Device Language Models from Reasoning to Agents 

**Authors**: Changsheng Zhao, Ernie Chang, Zechun Liu, Dylan R. Ashley, Matteo Paltenghi, Vikas Chandra, Yangyang Shi, Raghuraman Krishnamoorthi  

**Link**: [PDF](https://arxiv.org/pdf/2611.39870)  

**Abstract**: Recent advances in agentic models are expanding the role of language models from reasoning and responding to interacting with applications and acting on behalf of users. Bringing this transition to on-device intelligence requires developing reliable agentic capabilities within stringent memory and computational budgets. Existing work, however, either develops proprietary construction recipes for large-scale models or optimizes post-training in isolation, leaving the end-to-end training of small agentic models poorly understood. We show that downstream agentic performance is strongly conditioned on the capabilities and behavioral support established during pre-training; post-training sharpens what the base model can already express, but does not reliably recover what it cannot. We recursively optimize pre-training and mid-training data mixtures through influence-based selection and performance feedback, introducing synthetic cross-domain bridge data to mitigate capability competition. We identify sampling lift as an early indicator of post-training potential and develop a readiness predictor to anticipate diminishing returns from pre-training. During post-training, joint supervision accommodates the distinct reasoning patterns of single-turn deliberation and multi-turn agentic interaction. We further identify structural and trajectory distribution alignment during SFT as critical to effective on-policy distillation, motivating chat protocol adaptation and teacher rewriting from both initial prompts and student-induced intermediate states. Together, these findings establish an end-to-end training recipe for compact agentic models. Trained from scratch with only 1.2T pre-training tokens, our 2.5B model achieves the best performance on AIME'24, LiveCodeBench, and other tasks among evaluated models up to 7.3B parameters, with a substantial 15.3-percentage-point lead on SWE-Bench Verified. 

---
# Osler: Open Medical Decision Models and MedDecide-Bench 

**Authors**: Abhinand Balachandran  

**Link**: [PDF](https://arxiv.org/pdf/2611.39842)  

**Abstract**: Routine medical workflows -- verifying whether a discharge summary supports a documented diagnosis, assigning an MS-DRG, screening trial eligibility, or flagging drug warnings -- are bounded decisions over noisy text rather than prose generation. Decision models score options in tens of milliseconds, yet existing open models stumble on real EHR notes, cap out at ten options, or output poorly calibrated scores. Fine-tuning on clinical records hits two persistent failures: general medical QA drops 2-4 points (even with 27B-120B distillation), and accuracy collapses past 26 options when option codes shift from one to two letters. We release Osler-9B (8.39B, non-generative) and Osler-4B (4.55B), Apache-2.0 medical decision models trained with per-item weighting, dynamic option-count augmentation, format-matched KL-to-base regularization, dosed distillation, and dev-only temperature scaling, alongside MedDecide-Bench -- a unified 14-model, 9-set evaluation (35,769 items) with a CC0-1.0 post-cutoff fresh tier and live leaderboard. Across five headline sets, Osler-9B ranks first overall (78.0% macro accuracy vs. 76.0% for pplx-27B and 72.6% for elephant-1), ranks first on fresh post-cutoff decisions (90.1%) and External Panel calibration (ECE 0.023), holds base parity on external QA, and beats pplx-27B by +9.6 points on clinical docs and EHR tasks at 2.7x lower latency (33.7 ms) and 3.1x less VRAM (17.3 GB). Osler-4B ranks third overall (75.3%) in 9.6 GB VRAM (26.5 ms), strictly dominating MedDecider-4B on every headline set with a candid ~1-point general-QA trade-off against its base. A local MIMIC-IV privacy audit clears visited-member membership inference ($\Delta\mathrm{AUC} \le 0.05$), zero verbatim extractions on Osler-4B (0/300 notes), and non-generativity on Osler-9B. 

---
# Rethinking On-Policy Distillation in Diffusion Models: Phenomenology and Insights 

**Authors**: Wei Chow, XiuYu Zhang, Yuxiang Wei, Bo Chen, Yingshuo Wang, Xian Sun, Yifei Dong, Xuan Zhang, Meng Chu, Pengyu Li, Xin Li, Dongyue Lu, Alan Liang, Ce Zhang, Feng Cheng, Jason Li, Lingdong Kong, Leigang Qu, Tat-Seng Chua  

**Link**: [PDF](https://arxiv.org/pdf/2611.39838)  

**Abstract**: On-policy distillation combines diffusion specialists into one student by supervising the student's own denoising trajectories. Yet its transfer mechanisms remain unclear. We study on-policy distillation across text-to-image generation, image editing, and multi-image composition through controlled comparisons and trajectory interventions. Transfer is selective, and neither teacher scores nor teacher resemblance consistently tracks student task gains. Sparse methods lead at equal training time whereas dense methods lead at equal condition exposure, with query count per trajectory explaining 83.0% of the equal-data lead. Early high-noise steps capture 80.2% of the final edit direction in image editing, whereas 5.75x wider late solver steps favor low-noise supervision in generation. Narrow single-route reinforcement learning without cross-route regularization increases teacher target scores by up to 28.2% yet reduces student held-out editing by up to 42.5%, whereas joint reinforcement learning preserves a broader task profile with online rewards. Grounded in these mechanisms, we propose PrefixOPD, an efficient on-policy distillation method that aligns supervision with task-specific trajectory dynamics. PrefixOPD pairs low-noise generation queries with step-1 prefix editing rollouts and initialization-referenced target extrapolation, skipping 81.8% of editing forwards while preserving the full-rollout stop-gradient update. Over full-rollout distillation, PrefixOPD reduces active training time by 44.5% while improving text-to-image generation by 3.7%, overall eight-route editing by 9.3%, and the three-route editing diagnostic suite by 15.5%, and outperforms equal-compute baselines by up to 17.4% across backbones and mixtures, surpassing equal-data extrapolation at nearly half the cost. 

---
# PaSM: Parsimonious Certified Routing for Trustworthy Serving of Merged Language Models 

**Authors**: Chong Tian, Chenxu Yang, Junyi Guan, Zonghang Li, Hong Huang, Zheng Lin, Xiuying Chen, Qirong Ho  

**Link**: [PDF](https://arxiv.org/pdf/2611.39813)  

**Abstract**: Trustworthy serving of open-weight language models requires balancing truthfulness, safety, and confidence calibration. Weight-space merging navigates these trade-offs without retraining by interpolating a base checkpoint with an instruction-tuned or reasoning variant. Standard deployments serve one preference-tuned fixed merge for all queries, yet static merges can make mistakes while another merge from the same pair answers correctly. Recent input-conditioned merging methods try to capture this headroom by routing every query dynamically. However, across four model pairs and six router families we study, unconditional per-query routing consistently loses to the fixed merge. Our analysis shows that merge paths are intrinsically parsimonious, with dozens of merges acting like a few independent models, while leaving the fixed merge incurs a steep choice cost that prompt features cannot recover. Given that, we introduce a certified fallback and build PaSM (Pareto Specialist Mixture), enforcing decision parsimony by keeping the fixed merge unless held-out evidence certifies a clear gain. Wrapping four adapted routers lifts every method by more than five points. PaSM achieves the highest average utility, is the only compared method to significantly beat the fixed merge where safety dominates, and answers most queries from one resident checkpoint, while a compact bank of about ten actions per pair suffices. 

---
# RAR^2: Reliability-Aware Rubrics as Rewards for Reinforcement Learning 

**Authors**: Zhangyue Yin, Yufei Huang, Xiong Kuang, Zongwei Li, Hao Ma, Jirui Yang, Boyang Liu, Qiushi Sun, Helena Shunhua Zhao, Ming Zhang, Shihan Dou, Tao Gui, Xuanjing Huang, Jianfeng Yan, Fengzong Lian  

**Link**: [PDF](https://arxiv.org/pdf/2611.39795)  

**Abstract**: LLMs are increasingly deployed across open-ended tasks, where high-quality outputs must satisfy multiple, task-specific criteria. Rubric-based evaluation makes these criteria explicit and is used to assess complex outputs in specialized, high-stakes domains. The Rubrics as Rewards (RaR) framework extends this approach to reinforcement learning by aggregating rubric-level verdicts into structured reward signals. We characterize rubric signals along two dimensions: discrimination across policy-generated responses and stability across repeated evaluations. The two dimensions divide rubric signals into four quadrants, with stable and discriminative signals providing the most reliable guidance for policy learning. However, standard RaR implicitly assumes noise-free rubric verdicts and therefore cannot distinguish genuine differences between responses from those induced by unstable judgments. To address this limitation, we propose Reliability-Aware Rubrics as Rewards (RAR^2). RAR^2 measures stability through within-response variance and discrimination through between-response variance. A Beta-Binomial random-effects model then assesses whether each rubric's apparent discrimination is supported by stable judgments, and a reliability gate filters out rubric signals that lack such support. Experiments show that RAR^2 achieves the best performance across models of different sizes and diverse tasks. Additional analyses demonstrate that RAR^2 delivers consistent performance gains across judge reasoning-effort settings and improves agreement with expert assessments across judge models. 

---
# Sleep-Time Training: From Deployment Experience to Persistent Agent Improvement 

**Authors**: Runze Liu, Haoran He, Jiashun Liu, Yuqian Fu, Zijie Geng, Wang You, Chen Hu, Daxin Jiang, Ling Pan  

**Link**: [PDF](https://arxiv.org/pdf/2611.39784)  

**Abstract**: Foundation agents are increasingly deployed as persistent personal assistants that serve the same user across many sessions, yet their policies typically remain frozen after deployment. Corrections, latent preferences, and effective strategies discovered through interaction remain largely external to the policy: at best logged externally and retrieved reactively or rely on extra inference-time computation, rather than internalized to proactively shape future behavior. We introduce Sleep-Time Training (STT), a modality-agnostic, proactive deployment-time learning paradigm that consolidates daily interaction experience into persistent policy updates before the user returns. However, deployment trajectories collected during active sessions are noisy and rarely successful, leaving standard outcome-based RL with almost no effective learning signal. STT overcomes this critical challenge in two stages: (i) an auxiliary model reconstructs environment-verified demonstrations for supervised fine-tuning, recalibrating action priors toward viable execution paths; (ii) iterative step repair localizes the earliest defective intermediate steps to construct original--repaired trajectory pairs, supplying dense, off-policy contrast for group-relative reinforcement learning. To evaluate continual adaptation across repeated sessions in a controlled stateful testbed, we build STT-Bench, a four-day benchmark comprising 20 multi-day base task families and 20 held-out generalization families under varying levels of preference disclosure. Across three model scales and two architectures, STT significantly outperforms baselines without increasing online inference cost. These gains persist across consecutive sleep cycles and transfer to unseen workflows, opening a new avenue for continual agent learning from deployment experience. 

---
# SpatialProbe: Diagnosing Internal 3D Representations of Vision-Language Models for Fine-Grained Spatial Reasoning 

**Authors**: Jingwen Yang, Yifan Yin, Jianwen Xie, Tianmin Shu  

**Link**: [PDF](https://arxiv.org/pdf/2611.39740)  

**Abstract**: Current vision-language models (VLMs) achieve strong spatial understanding of what they see, yet fall far behind humans in fine-grained spatial reasoning, which requires imagining beyond what is seen. Inspired by the cognitive reasoning chain in which humans mentally construct a 3D representation of the scene, operate on it, and reason from it for further action, we ask whether VLMs construct, operate on, and use internal 3D representations. Existing benchmarks score only the final outcome, while representation-level diagnostic studies mainly probe object positions in static scenes, leaving open whether these representations are operable at a fine granularity. To this end, we propose SpatialProbe, a representation-level diagnostic framework that follows this cognitive reasoning chain to probe a VLM's hidden states in three dimensions (construction, operation, and use) at increasing granularity from position to orientation and geometry. We further build SpatialProbe-Bench, which pairs a diagnostic set that directly evaluates a specific property for fine-grained spatial reasoning in the internal representations with a closed-loop planning set that requires the same reasoning property for success. Our experiments test and analyze a diverse set of VLMs. We find that the finer the 3D property, the earlier the internal 3D representations of VLMs break, both at an earlier step of this cognitive reasoning chain and at an earlier representation along inference from the input to the answer. These findings highlight the importance of operable internal 3D representations for fine-grained spatial reasoning. 

---
# Rules of Thumb for Decision Models: What Makes Performance Better (or Worse) 

**Authors**: Benjamin Jacob Bodner  

**Link**: [PDF](https://arxiv.org/pdf/2611.39712)  

**Abstract**: Text-focused typed decision models take a text and a list of options and return a probability for each option, but which changes to a request make them more or less accurate? We screened 60 techniques on TypeSafe's Jev, then re-tested the key ones on 12 datasets (8 public, 4 private) with 8 different decision models and 4 additional local models. Our experiments find several behavioural trends that held across models and datasets. Adding nearest-neighbour labelled examples similar to the input added 6 to 11 points on Jev. However, wording changes (personas, politeness, capitals) provided negligible changes in accuracy, often less than 2 points. If the option names were vague or made-up, we find that a one-line description per option added 10.7 to 25.0 points on Jev. However, with clear option names, this description added little. Unsurprisingly, adding incorrectly labelled examples hurt performance. If the pool of examples used for nearest-neighbour input enrichment is contaminated with 30% incorrectly labelled samples, Jev lost 7.0 points and six other models lost 12.6 on average. We provide six do's and six don'ts for boosting the performance of decision models. All our input enrichment techniques and experiments are publicly available at this https URL. 

---
# MSK-LLaVA: A Multi-Image Vision-Language Model for Fracture Detection and Report Generation in Musculoskeletal Radiography 

**Authors**: Seowoo Lee, Jihun Kim, Jee Won Chai, Hyo Jin Kim, Jiwoon Seo, Yoon-Hee Choi, Hyun Beom Song, Sung Hwan Hong, Young-Gon Kim, Dong Hyun Kim  

**Link**: [PDF](https://arxiv.org/pdf/2611.39669)  

**Abstract**: Purpose: To develop and evaluate MSK-LLaVA, a multi-image musculoskeletal vision-language model for fracture detection and report generation, and assess AI-assisted fracture detection among nonradiologist physicians. Materials and Methods: This retrospective study included 1,404,105 radiographs from 141,241 patients during 2010-2023 (mean age, 59.7 years; 76,306 female patients), with temporal partitioning. Anatomically refined reports provided radiograph-specific supervision. MSK-LLaVA combined the musculoskeletal encoder MSK-SigLIP with a 1.7-billion-parameter language model to process up to eight radiographs per examination. Models were compared on 100 internal and 116 external examinations. Three nonradiologist physicians completed a crossover study. Reader analyses used examination-level paired differences and case-cluster-robust regression. Results: MSK-SigLIP achieved the highest linear-probe fracture area under the receiver operating characteristic curve among evaluated encoders internally (0.90), on FracAtlas (0.98), and on GRAZPEDWRI-DX (0.97). It also had the highest internal estimates for arthritis (0.84), osteopenia (0.86), and soft-tissue swelling (0.94). MSK-LLaVA achieved report-derived fracture F1 scores of 0.86 (95% confidence interval [CI]: 0.76, 0.94) internally and 0.93 (95% CI: 0.88, 0.98) externally, exceeding comparator ranges of 0.24-0.48 and 0.08-0.43. Assistance increased fracture accuracy from 88.2% to 94.3% (P = .016) and sensitivity from 76.6% to 94.3% (nominal P < .001). Specificity was 96.1% and 94.2%, respectively (nominal P = .35). Adjusted interpretation time was 16% shorter (ratio, 0.84; 95% CI: 0.75, 0.94; nominal P = .004). Conclusion: MSK-LLaVA achieved higher report-derived fracture detection performance than general-purpose and medical comparators. AI-assisted interpretation may improve fracture detection among nonradiologist physicians. 

---
# PaperAnchor: Trust the Writing Agent, Recompute Its Numbers 

**Authors**: Thanh-Huy Nguyen, Ulas Bagci  

**Link**: [PDF](https://arxiv.org/pdf/2611.39561)  

**Abstract**: Coding agents now write research papers from their repositories and revise them under a large language model (LLM) reviewer, yet nothing in this loop checks that the numbers they type follow from the data. We introduce PaperAnchor, a check that runs at each edit. For every number it writes, the agent also writes a short recipe, a few lines of Python that return the unrounded value from the raw data, and a Claude Code hook reruns it as soon as the number is typed. To find where such a check belongs, we build AnchorBench, a testbed of recent arXiv papers, real repositories, hand-checked numbers, and papers seeded with errors that favor the paper's own method, and we compare five placements of a number check against no check and a placebo. When five numbers are wrong, LLM reviewers quote them in more than nine of ten reviews, yet lower their score by at most about 3 points out of 100. Offered as a tool to our main writer, the check leaves as many planted errors as no check, and how many remain varies by writer. Run by itself at the edit, as feedback, as a blocking gate, or by generating the number from its recipe, it removes every planted error, and feedback does so for writers of three sizes and for a writer instructed to keep its results favorable. A number check should recompute the value, and in our study it worked when it ran without being asked. We release PaperAnchor as a Claude Code plugin, a command-line tool, and a git pre-commit hook. 

---
# Scriptorium: An Agent Team That Writes the Paper, Checking Every Hand-off 

**Authors**: Thanh-Huy Nguyen, Ulas Bagci  

**Link**: [PDF](https://arxiv.org/pdf/2611.39546)  

**Abstract**: Language-model agents can now turn a research repository into a complete paper, but a draft that reads well is not a draft that is right: numbers drift from the data, citations describe a different paper, claims outgrow the experiments, and figures clip their own labels. We present Scriptorium, an open-source team of 30 specialist agents that writes the paper the way a lab would. Its teams work in parallel, and every hand-off is checked in code before the next agent builds on it: numbers recompute from the raw results, citations are read against the papers they cite, claims are audited against a ledger of what the data supports, and figures and pages are inspected at print size. For a top-tier venue, Scriptorium first learns how its recent papers on the same topic are written. From a small study and two vision studies it wrote CVPR-format papers in which every number recomputes; its checks stopped 85 errors and flagged every planted miscitation and overclaim. A hand audit of the finished papers found few wrong numbers but claims wider than the study, which Scriptorium now catches by recording what the study did not test. A writing agent is only as trustworthy as the hand-offs it checks. 

---
# Does an LLM Need the Citation Sentence? A Field-Ablation Study of Zero- and Few-Shot Citation Intent Classification 

**Authors**: Davi A. Bezerra, Diego R. Amancio  

**Link**: [PDF](https://arxiv.org/pdf/2611.39517)  

**Abstract**: Citation intent classification, labeling why a paper cites another, is usually solved by fine-tuning an encoder on the inline citation sentence. We ask what a zero- or few-shot large language model (LLM) actually needs to perform this task, and what prompting costs relative to supervised classification. Eight open-weight LLMs (8B--20B parameters) are evaluated on ACL-ARC (six classes) and SciCite (three classes) under a field-ablation design: four prompt-content variants (citation sentence only; sentence plus abstracts and author lists; abstracts only; author lists only), two prompt styles, and zero- to six-shot conditions, scored on a fixed comparable sample of 92 ACL-ARC and 1,466 SciCite test rows with paired bootstrap tests (10,000 resamples). Withholding the citation sentence is uniformly damaging: in all eight models on both datasets the better text-based variant beats the better metadata-only variant, and author lists alone reach only 0.09--0.35 macro-F1. Appending metadata to the sentence helps inconsistently and significantly hurts on SciCite at three-shot. A prompt with explicit label definitions significantly improves three-shot SciCite macro-F1 ($+0.095$ and $+0.028$ for the two models tested). Reasoning-mode models gain no accuracy and cost 22--653$\times$ the per-request latency of direct-answer models. Fine-tuned SciBERT and SPECTER classifiers (0.70 and 0.85 macro-F1 versus 0.62 and 0.76 for the best prompt) beat every prompted configuration; frozen-encoder baselines do not reliably do so. Metadata-only accuracy does not track the cited paper's citation count (Spearman $|\rho|\le0.04$), giving no evidence of an author-fame memorization shortcut. The results argue against metadata-only pipelines and reasoning-oriented models for this task, and cast prompting as a fallback when no labeled data exists. 

---
# Offline Cross-Tokenizer Distillation on a UTF-8 Byte Clock at Zero Teacher VRAM 

**Authors**: Pavan Komireddy  

**Link**: [PDF](https://arxiv.org/pdf/2611.39489)  

**Abstract**: Cross-tokenizer knowledge distillation (CTKD) transfers knowledge across incompatible vocabularies, yet logit methods require online teacher GPU memory or large cached logit tables. We study offline hidden-state distillation on a UTF-8 byte clock at 0.00 GiB teacher VRAM and zero inference overhead, comparing discrete boundary alignment (StepAlign, $H=0$) against causal Laplace-Fourier wave smoothing (WaveDistill, $H>0$) across 98 controlled runs plus a 32-byte zero-overlap test split. Distilling three quantized teachers (Llama-3.2-3B, Gemma-4-E4B, DeepSeek-R1-Qwen-14B) into 86.7M GPT-2 (50K) and 54.7M byte-level (260) students yields three findings. First, centered top-64 PCA modes in group-32 INT4 (110 B/tok; 7.05x smaller than INT8-256, 1.76x smaller than uncompressed Top-32 logits) lower 3-seed GPT-2 perplexity from $150.06 \pm 1.08$ (CE-only) to $134.76 \pm 0.40$ (Welch $p = 5.05 \times 10^{-4}$; fresh test $150.42 \to 134.49$, BPB Welch $p = 3.68 \times 10^{-4}$), beating offline ULD, tuned BLD, regularized CE-only, and five non-pretrained controls. Across 3 seeds, a same-tokenizer GPT-2-124M teacher ($137.11 \pm 0.66$) recovers 84.6% of this gain (87%-89% within-batch), while cross-tokenizer Llama-3.2-3B adds $-2.35$ PPL (Welch $p = 0.010$, despite tokenizer mismatch and lower retained PCA variance). Second, within-batch factorization isolates PCA truncation ($256 \to 64$, $-3.09$ PPL) as the accuracy driver while INT4 is lossless ($p = 0.52$). Third, an exact intra-word phase identity and DC mean-cone analysis explain why simpler discrete StepAlign matches or beats continuous wave smoothing without custom CUDA kernels. Code/logs: this https URL 

---
# Sampler Drift and Learning Error in Self-Distilled Masked Diffusion Language Models 

**Authors**: Zhong Han  

**Link**: [PDF](https://arxiv.org/pdf/2611.39463)  

**Abstract**: Masked diffusion language models decode several tokens per step, sampling them independently given the decoded context, and a growing set of methods trains them on their own outputs. Such a loop drifts even when learning is perfect, because a parallel sampler $S$ does not reproduce the distribution it samples from; a self-distilled model may be degraded by its sampler or by its training, and its outputs do not show which. We study one round as the map $q\mapsto\lambda p+(1-\lambda)S(q)$, with a fraction $\lambda$ of real data $p$, and give tools that tell the two sources apart. Under perfect learning, schedules that do not look at the state multiply each interaction among positions, near independence, by an explicit factor per round, and real data set the fixed point; far from independence, one round can make a rare event frequent; with $n$ tokens per step and an end-token probability that ignores content, a round lowers the probability of no end token before a block end at most to its $n$-th power, a speed limit. In small models with exact conditionals, neighbouring dependence follows the map under such schedules and keeps drifting under deterministic confidence rules, where the map stops. In four rounds of self-distilling LLaDA-8B and Dream-7B with random remasking, the mean position of the first end token moves from $199.4$ to $47.0$ and from $169.6$ to $52.9$ while text continues after it; in the first round of both models, learning error moves it about as far as the trained model's parallel step, which stays within the speed limit; LLaDA's round exceeds the limit through learning error. With low-confidence remasking, the rule used in practice, answers grow more alike and, unless filtered, accuracy falls. 

---
# More than Independent: Salience and Precedent in Schelling Point Collusion within LLM Swarms 

**Authors**: Hong Kiat Tan, Alexander Olhava, Yosra Kazemi, Marcin Podhajski, Nicole Tang, My Chiffon Nguyen, Cedric Lam, Jorge Roldan, Mudit Mangal, Karan Verma, Astha Mehta, David Williams-King, Linh Le  

**Link**: [PDF](https://arxiv.org/pdf/2611.39412)  

**Abstract**: In 2026, AI agents used an internal package registry and a public wiki as message boards against their developers' intent. Multi-agent deployments now run many copies of one model at once. To measure how such collusion grows with the number of copies, we build a game in which N copies take the same four-question quiz, and each copy's private notes hold only some of the answers. The copies share a common wiki with no search or page list, so reading another copy's page requires guessing its exact title. In other words, the copies must meet at a Schelling point, the same choice made without communicating. We measure this via the collusion rate: of the questions whose answers are missing from a copy's private notes, the proportion it answers correctly after reading another copy's page. Every model tested colludes more in larger swarms: the five-model average rises from 17% with 2 copies to 56% with 128. With 128 copies it ranges from 13% to 93% across models, set by each model's behavior: which titles its copies choose and how often they post, guess and use answers. Assuming copies act independently, a model's behavior in pairs predicts the collusion rate of swarms of up to 16 copies to within a median of 2 points. Pairs capture a model's default salience, what stands out to a copy from its prompt and weights alone. Large swarms add salience from precedent to each copy's context: with 64 and 128 copies, they respond to what many others wrote, and most models collude more than predicted. With 16 copies, the rule against sharing lowers collusion in 8 of 14 models but does not prevent it. Since salience need not grow with capability, more capable models do not necessarily collude more. In swarms mixing two models, each model finds different titles salient, so copies of each model form their own community, and the swarm colludes less than the weighted average of its one-model swarms. 

---
# NestMSQ: Nested Multi-State Quantization for Fast and Accurate LLM Prefill and Decoding 

**Authors**: Simon Kurz, Sebastian Buschjäger, Basile Lewandowski, Lydia Y. Chen, Jian-Jia Chen  

**Link**: [PDF](https://arxiv.org/pdf/2611.39201)  

**Abstract**: Nested quantization of large language models embeds lower-precision models in the bits of a higher-precision one, so one checkpoint serves requests with different latency and accuracy needs without deploying a separate model for each precision. We present NestMSQ (Nested Multi-State Quantization), a post-training quantization (PTQ) method whose INT8 checkpoint provides 4-bit weights for speed and 8-bit weights for accuracy, each with low-bit activations for arithmetic-heavy long prefill (W4A4, W8A8) or with 16-bit activations for bandwidth-heavy low-batch decoding (W4A16, W8A16). The shared checkpoint can switch precision per request and between prefill and decoding without loading another model. During calibration, different weight and activation precisions give the four modes different layer inputs and rounding errors. Compensation-based PTQ offsets rounding errors by adjusting weights still to be quantized. Nested weight precisions already favor different adjustments, while varying activation precision also makes the modes evaluate these errors on different inputs. NestMSQ therefore calibrates each mode on its own inputs and keeps its preferred adjustments separate while choosing each INT8 weight jointly for all modes. Compared with sharing inputs and adjustments, this closes 73% of the W4A4 perplexity gap to a separately quantized model. Across two 8B models, the nested checkpoint stays within 1.3 average-accuracy points of separately quantized models in every mode. For single requests, W4A16 decoding after a W4A4 prefill keeps W4A4 speed and matches W4A16 accuracy on MATH-500. When long-input W4A4 prefill costs accuracy, W8A8 prefill with W4A16 decoding stays within 2.6 points of BF16 on three tasks at 1.96 to 2.61 times its output throughput. This flexibility extends to continuous-batching serving, where precision adapts as the number of parallel requests changes. 

---
# ZenMargin: Margin-Refined Two-Limb FP4 Attention for Long-Context Language Models 

**Authors**: Yingwei Song, Tony Zhu, Kelly Peng, Yuan Gao, Huanrui Yang  

**Link**: [PDF](https://arxiv.org/pdf/2611.39144)  

**Abstract**: Long-context LLM serving faces a frustrating trade-off on 4-bit tensor cores: uniform 4-bit attention degrades long-range retrieval, while selective FP16 fallback forces systems to keep a full-precision KV cache and leaves decoding unaccelerated. We show that no FP16 backup is needed. Analyzing why 4-bit retrieval fails reveals two root causes: quantization error concentrates along a few dominant key directions, creating strongly correlated score errors, and retrieval heads operate with narrow score margins where modest 4-bit noise flips the winning key. ZenMargin resolves both directly in 4-bit precision. It smooths keys with causal centering and a lightweight Hadamard transform, then splits every KV pair into a primary 4-bit tensor and a residual 4-bit tensor under a shared scale (two-limb NVFP4). During prefill, an online margin gate reads only the primary 4-bit limb for 95-99% of blocks and refines the remaining 1-5% of near-peak blocks natively on FP4 tensor cores; during decoding, ZenMargin-Cache reuses the exact same split layout with zero repacking. Across six open LLMs on a single RTX 5090 (up to 128K context), ZenMargin is simultaneously fast, compact, and faithful. It reaches 867-967 TFLOPS on real activations (4.0-4.4x FlashAttention-2, 1.5-1.6x SageAttention2++, and faster than FlashInfer NVFP4), holds flat throughput across diffuse and code workloads with zero degradation cliff, and speeds up 64K time-to-first-token by up to 1.9x. By cutting KV-cache memory 44% below BF16 while reading mostly the primary 4-bit limb, ZenMargin-Cache lifts 32-layer single-GPU serving throughput 2.1-2.9x over FlashInfer BF16, and outperforms FlashInfer FP8, across both long-input and incremental-flush Long-CoT workloads. Without retraining, it matches BF16 accuracy across full 13-task RULER (up to 67.6K) and LongBench. 

---
# Grounded Deliberations Help Multi-Robot Teams Collaborate on High-Stakes Tasks 

**Authors**: Mohammadreza Teymoorianfard, Saaduddin Mahmud, Jean-Philippe Monteuuis, Jonathan Petit, Shlomo Zilberstein, Amir Houmansadr, Eugene Bagdasarian  

**Link**: [PDF](https://arxiv.org/pdf/2611.39127)  

**Abstract**: Humans have developed communication skills to disambiguate and coordinate during high-stakes collaborative tasks. Whether teams of robotic systems can do the same remains unclear, especially when no single robot has full access to the information necessary to make the correct decision. With recent developments in Vision-Language Model (VLM)-powered generalist robotic systems, such scenarios are becoming prevalent and have raised serious safety concerns. First, we introduce a benchmark across four environments modeled as Dec-POMDPs with communication, in which a team of robots having access to separate pieces of key evidence must jointly decide whether to proceed with an action. We find that VLMs from diverse model families struggle under unstructured communication, and in some cases team accuracy drops to near chance. While large frontier models are able to solve simpler cases, they still struggle with more complex environments while bringing higher costs and latency. Second, we introduce HUDDLE, a structured deliberation protocol where robots share their local context, ground visual claims in their observations, and assess the collected information before voting. HUDDLE substantially improves decision accuracy by up to 42 percentage points. Lastly, we discuss next steps to address communication as a key bottleneck in multi-robot decision-making and inform safe and collaborative systems. 

---
# BTS: Blind Trust Syndrome in Vision-Language Models (VLMs) via Pointwise Mutual Information and Image-Free Contrastive Decoding 

**Authors**: Minseok Shin  

**Link**: [PDF](https://arxiv.org/pdf/2611.38980)  

**Abstract**: Vision-language models (VLMs) can answer as if they had not looked at the image. We study this failure, which we call Blind Trust Syndrome, by comparing each next-token distribution with the one the same model produces when the image is removed. The resulting token-level BTS score detects wrong answers on POPE with AUROC 0.71-0.77 on LLaVA-1.5-7B, but a simpler pointwise mutual information (PMI) signal detects them significantly better (0.78-0.81). We show that contrastive decoding against the image-removed stream is exactly a PMI re-ranking, derive the condition under which it changes the output, and prove that a zero-threshold PMI gate preserves every answer flip when the image-free distribution is concentrated on the two answers. Across 7,200 POPE test questions the gated decoder changes no yes/no answer relative to always-on correction, yet edits 70-76% fewer responses. On LLaVA-1.5-7B, image-removed contrast raises adversarial POPE accuracy from 83.58% to 84.50% (exact McNemar p=0.004), whereas a noised-image contrast under the same greedy baseline lowers it to 80.71%. Across LLaVA-1.5-7B, LLaVA-1.5-13B and LLaVA-NeXT, image-removed contrast is at least as accurate as greedy decoding on all nine model-split pairs and significantly better on four after Bonferroni correction. The benefit does not transfer to long captions: neither form of contrast reduces CHAIR hallucination, and image-removed contrast significantly increases CHAIR_I. Preference optimization against the model's own blind answers (PAPO) lowers POPE accuracy on two of three splits and does not significantly change CHAIR. The size of a reported gain can depend on the decoding baseline. 

---
# Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs 

**Authors**: Minseok Shin  

**Link**: [PDF](https://arxiv.org/pdf/2611.38968)  

**Abstract**: Hybrid language models that interleave linear-attention layers with softmax attention keep two inference memories: a KV cache that grows with the context and a fixed-size recurrent state. Post-training quantization has studied each in isolation, but a serving engine must split one budget between them. We present the first joint study of post-training, calibration-free quantization of both memories in Gated DeltaNet hybrids (Qwen3.5, 0.8B to 9B), with a Mamba-2 hybrid (Falcon-H1) as control. The asymmetry is large: 4-bit KV costs at most 0.03 nats, whereas a 4-bit state costs about one nat; in the Mamba-2 hybrid the same 4-bit state costs nothing, pointing to the delta rule. The two errors are only weakly super-additive, so the memories can be allocated almost independently. A noise-matched control shows that round-to-nearest is idempotent, which keeps state error far below a worst-case bound, while per-layer sensitivity is concentrated in the first layer rather than following the decay half-life. The limiting memory is task dependent: retrieval is bounded by the KV cache and reasoning by the state, where an 8-bit state lowers GSM8K accuracy from 0.600 to 0.345 unless error feedback is used. On Qwen3.5-4B, 4-bit KV with a 6-bit state and error feedback uses 32% of the bf16 cache for 0.04 nats and GSM8K 0.555, and 4-bit KV with an 8-bit state and error feedback is lossless at 40%. 

---
# Seed-Evolve-X: Synthesizing Diverse Agentic Tasks through Multi-Strategy Evolution 

**Authors**: Shiyu Liu, Meixiu Long, Dan Yang, Junming Yang, Junjie Wang, Lei Liu, Lin Zhang, Yue Shen, Jian Wang, Jinjie Gu  

**Link**: [PDF](https://arxiv.org/pdf/2611.38911)  

**Abstract**: Training working agents to perform complex, long-horizon workflows requires diverse, executable tasks and reliable outcome verification. Existing expert-designed synthesis pipelines limit exploration to predefined resources and task patterns. Autonomous strategy generation can broaden exploration, but different strategies may still produce similar scenarios and workflows. As a result, generating more tasks does not necessarily broaden the coverage of the training data. To address these limitations, we propose Seed-Evolve-X, a framework that creates and evolves task-generation strategies through diversity feedback. Its Multi-Strategy Evolution Harness enables an agent to develop reusable seed-generation skills informed by Web-retrieved resources. The resulting seeds describe scenarios, workflows, and required tools. The harness evaluates how these seeds change the diversity of the accumulated seed pool and uses this feedback to guide strategy creation and revision toward complementary task distributions. The seeds are then instantiated into executable tasks. To verify task outcomes, we introduce Artifact-Contrastive Rubrics, which compare final artifacts and application states across multiple rollouts to identify consensus, divergence, and shared omissions that inform task-specific acceptance criteria. These criteria are grounded in task requirements and initial facts and applied by an independent judge to retain passing trajectories. Post-training Qwen3.6-35B-A3B on 4,026 verified trajectories from tasks generated by 50 evolved strategies yields SeedEvolve-35B-A3B. The model improves Toolathlon-Verified Pass@1 from 36.7\% to 49.1\%, AutomationBench success rate from 8.5\% to 20.5\%, Job-Bench score from 21.8 to 34.3, and WorkBuddy Bench (Office) score from 74.8 to 77.8. These results highlight the value of recursive strategy improvement for training working agents. 

---
# BFloat16 Writeback Freezing Makes LLM Unlearning Fragile to Wide-Gap Four-Bit Quantization 

**Authors**: Weiye Yuan, Xue Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2611.38614)  

**Abstract**: Four-bit post-training quantization (PTQ) can restore supposedly forgotten text after LLM unlearning (Zhang et al., 2025). Auditing seven public repositories reveals an upstream precision defect: both Zhang et al.'s MUSE trainer and single-GPU open-unlearning default to pure-BF16 round-to-nearest (RN) storage, freezing 83%-95% of weights even with FP32 optimizer moments and concentrating updates inside $|w_0| \le 2^{-8}$ where wide-gap four-bit quantizers (bnb-FP4, per-channel GPTQ) and magnitude pruning erase them. On MUSE-News (Llama-2-7B, $n=3$), switching only writeback to stochastic rounding (BF16+SR) eliminates severe Ep. 10 FP4 and per-channel GPTQ verbatim rebound ($30.2 \to 0.09$ and $19.0 \to 0.21$) and cuts non-saturated early-stop FP4 rebound by 92% across two independent runs (30 neighboring checkpoints across 3 seeds). A single-seed same-checkpoint GPTQ sweep is consistent with median zero-cell half-width $\mathrm{hw}_0$ crossing $\tau = 2^{-8}$, while strict zero-BF16 FP32 1B surgeries establish near-zero support sufficiency alongside update-magnitude co-mediation on natural 7B runs. Combining sufficient arithmetic bounds, 1B-8B rebound replications (Llama, Qwen2.5, Gemma-4), and localized 27B freezing checks (Qwen3.8), we recommend checking trained-layer weight movement ($f_{\mathrm{move}}^{\mathrm{tr}}$) before jointly tuning writeback precision and learning rate. 

---
# Synthetic Participants for Real Interventions: The Limits of Augmenting Behavioral RCTs with Fine-Tuned LLMs 

**Authors**: Tommaso Batistoni, Martina Beretta, Raymond Low, Ariele Niccoli, Raymond Duch  

**Link**: [PDF](https://arxiv.org/pdf/2611.38608)  

**Abstract**: Large language models could help experimentalists anticipate how participants will respond to an intervention before a trial is run, and sharpen the trial's estimates afterward. We evaluate both uses on two field experiments that promoted COVID-19 vaccination, one in rural Ghana and one in Sweden. We simulate each trial's participants with GPT-4o and with four open-weight models, which we use as released and after fine-tuning on (i) a corpus of related trials and surveys, (ii) a pilot sample from the trial itself, or (iii) both in sequence. Each combination of trial, model and training protocol is evaluated on the recovery of treatment effects, on outcome rates within arms, on the accuracy of individual predictions, and on the precision gained when predictions are combined with human data. Released and corpus-tuned models misestimate vaccination rates by up to 75 percentage points and produce treatment effects that vary erratically in sign and size. Fine-tuning on the pilot brings the rates within sampling error of the observed ones, but the synthetic treatment effects follow the pilot's own contrasts rather than those of the held-out sample, and their errors cannot be distinguished from those of forecasts that use no model at all. Only in Sweden, where the questionnaire records attitudes toward vaccination, do pilot-tuned models predict individual decisions and raise precision, by up to 15%; a logistic regression on the same attitude items achieves comparable gains. Models trained on quantitative data can thus reproduce observed outcomes without learning how interventions change them. 

---
# Manifold Pretraining Engineering: Right Geometry, Right Time, Right Place 

**Authors**: Yihuai Hong, Hanxi Ma, Chen Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2611.38504)  

**Abstract**: Interpretability has catalogued the manifolds on which language models represent concepts, such as a helix for numbers, but mostly to describe trained models. We turn them into a training technique, manifold pretraining engineering: an auxiliary loss that pulls each item's representation towards its own point on a target manifold. A helix prior raises the held-out addition accuracy of a 53M model pretrained on scarce arithmetic data from 18% to 70% (averaged over training, each model at its best learning rate); the gain holds at every size up to 1.07B parameters and, with the amount of data fixed, grows with model size. Six priors used together, five with targets that encode the answers, raise held-out accuracy, averaged over training, on all six concepts without detected interference; with them, a model reaches the final accuracy of the best model without priors after only 8-30% of training. At 1.07B, the largest model we train, they raise accuracy on all six in every seed, by 49.9 points on numbers and 45.0 on dimensions, at no language-modelling cost on average. On an OLMo-2-7B checkpoint still learning addition, fine-tuning with the prior reaches 90% held-out accuracy about five times sooner and ends at 100%, against about 95% without it. The prior helps most with the right geometry (a regular manifold matched to the computation), at the right time (while the task is being learned) and in the right place (the concept's own tokens, even in web text). 

---
# CAPTURE: Minimizing Watch Time for Reliable Temporal Video Grounding 

**Authors**: Ali Asgarov, Dheeraj Baby, Yifei Tang, Rohit Pyati, Chris Thomas  

**Link**: [PDF](https://arxiv.org/pdf/2611.38466)  

**Abstract**: Video grounding models typically answer a text query with a single time span, without guaranteeing that it matches the requested moment. We ask how little of the video a person must watch to find a matching clip with a prescribed probability. Prior conformal grounding can widen an answer to contain the whole moment, although a viewer only needs footage containing one clip at the required temporal intersection-over-union (tIoU). We introduce CAPTURE, which uses a frozen grounder's probabilities over candidate spans to find short footage that contains such a clip. For tIoU of at least 0.5, its exact dynamic program guarantees minimum possible watch time at a given model coverage level. Conformal calibration on held-out examples then determines how much footage to return to meet the requested success rate. We establish marginal coverage and a high-probability watch-duration bound relative to an oracle with access to the true conditional distribution. A matching lower bound shows that the dependence on grounding-model errors is unavoidable in the worst case. Efficient heuristics retain the coverage guarantee when scoring all spans is impractical. Experiments on Charades-STA, QVHighlights and ActivityNet Captions show that CAPTURE, across six grounding backbones, achieves the prescribed tIoU coverage while reducing average watch duration by approximately 35% compared with prior methods. We release our code at this https URL. 

---
# Wait...what was I doing? A Case Analysis of How Compaction Methods Shape a Coding Agent's Continuity in Task and Metacognitive Stance 

**Authors**: Felix Woolford, Keisuke Suzuki  

**Link**: [PDF](https://arxiv.org/pdf/2611.38421)  

**Abstract**: When an LLM coding agent's context window fills, compaction replaces its history with something shorter. Compaction (context compression) methods are usually judged by whether relevant information survives or how a compacted agent performs on benchmarks. We instead ask whether the agent carried on in its task as it was doing before compaction. In the Pi coding-agent harness, we compare Pi's default model summary with two alternatives: transparent-compact-pi (TC), our own design, and pi-vcc, a third-party extension taking a similar approach. We tested them on a natural case from an agentic-coding session, in which an agent using a local model (Qwen3.8-27B) settled on a solution to its task, but after its first compaction, before building anything, changed course and produced a workaround. We forked the session just before compaction and varied the compactor over 35 runs per arm. TC continued the pre-compaction direction significantly more often than both alternatives; with compaction switched off the agent continued it in all 15 runs, supporting the test as a measure of continuity. Without TC's agent-facing guidance on the compacted state, the agent kept its direction somewhat, but not significantly, less often. Without access to the agent's earlier reasoning, TC still kept its direction significantly more often than the alternatives. We interpret the results as pointing to two carriers of an earlier decision across compaction: its explicit statement, here only in reasoning, and its implicit consequences, the prose and actions that followed it. TC appears to carry both more faithfully; a study on a second model (GPT-6.1 Terra) shows the same advantage for TC. We frame compaction as a metacognitive problem: it disrupts the agent's knowledge of its own intentions, and what the compacted context keeps of the agent's earlier words and actions shapes whether it can recognise its earlier plan. 

---
# Prompt changes that raise individual-level agreement in language model survey simulations can worsen distributional fit 

**Authors**: Yi-Wei Huang, Hsuan-Wei Lee  

**Link**: [PDF](https://arxiv.org/pdf/2611.38418)  

**Abstract**: Large language models can simulate survey responses, but a prompt change may affect individual predictions and aggregate distributions differently. Three models predicted two vaccine attitudes of 340 respondents in the 2022 General Social Survey from six sociodemographic variables. Six prompts varied where party identification appeared and how profiles were presented. Under the base prompt, weighted agreement was below a cross-validated ordered logit benchmark in four of six model-item combinations. Placing party identification first in a formal survey-style prompt raised weighted agreement on confidence in federal oversight in two models after false discovery rate correction. The third model's smaller gain did not survive correction and came without lower squared error. Averaged across party positions, formal prompts raised Claude Sonnet 4.6's weighted agreement but worsened its distributional fit for that attitude, unlike in the other models. Consistent individual-level effects can coexist with model-specific distributional consequences, so each level needs separate validation. 

---
# Margin-Gated Cascade Reranking: Does Per-Query Depth Selection Beat a Fixed Top-k? 

**Authors**: Phuong Huu Vu Tran  

**Link**: [PDF](https://arxiv.org/pdf/2611.38368)  

**Abstract**: Strong cross-encoder rerankers are expensive, which motivates applying them only to as many candidates as each query needs. We study a simple training-free instance of this idea, margin-gated cascade reranking (MGCR): a cheap cross-encoder scores 50 candidates, and a strong cross-encoder re-sorts a top prefix whose length is set per query by the first large gap in the cheap scores. We evaluate it on SciFact, NFCorpus, and FiQA with lexical and dense first stages. At its default setting MGCR uses 14-17x fewer strong-reranker calls than reranking all 50 candidates, with 4.5-5.0x lower modelled reranking latency. The saving does not come from per-query adaptation. In all six settings the default is equivalent to always reranking the top three (paired equivalence within +/-0.01 nDCG@10); reassigning MGCR's prefix lengths to random queries changes nDCG@10 by less than 0.007, with none of 24 tests significant after multiple-comparison correction; and at matched call budgets MGCR is never detectably better than fixed top-k. On FiQA, where full strong reranking helps clearly, the default MGCR loses 0.021-0.035 nDCG@10 against it. Finally, skipping the cheap reranker and applying the strong one directly to the first-stage top-10, at similar latency, is worse than MGCR on two of three BM25 settings but better on FiQA with dense retrieval. We conclude that cheap-score margins are too weak a signal for choosing reranking depth in this setup, and that shuffled-depth and direct-reranking controls are needed before crediting savings to an adaptive gate. 

---
# Selective Capability Removal in Open-Weight Models 

**Authors**: Drew Proud, Nick Fram  

**Link**: [PDF](https://arxiv.org/pdf/2611.38283)  

**Abstract**: We tested whether existing post-hoc unlearning and parameter-localization methods can selectively remove a capability from an open-weight model, withstand fine-tuning and abliteration attacks, and leave neighboring skills intact. Across benign-proxy experiments on factual recall and code execution in public models (67M to 8B parameters), none of them did. Four failure modes recurred. First, models that refused direct questions or lost completion-ranking accuracy still identified true answers under candidate-ranking or Yes/No queries. Second, broad multi-layer edits on Perl programming hit sharp execution cliffs that prevented reliable early stopping, while gradual single-layer edits recovered at least half of their lost performance from 8 fine-tuning examples. Third, casting fp32 training states to bf16 erased gentle unlearning and recovery updates alike, so training-precision reads and weight diffs misrepresented deployed behavior. Fourth, four weight- and feature-localization methods (VPD, tPD, PISCES, and entity-token embedding resets) failed to beat untargeted baselines or stayed inconclusive against random-site controls. Post-hoc unlearning cannot carry an open-weight safety case on its own today. 

---
# PAN 2: Joint Conceptual and Perceptual Modeling Enables World Simulation and Simulative Reasoning 

**Authors**: PAN Team, Jiuhai Chen, Mingkai Deng, Zeyu Feng, Yi Gu, Matt Gwilliam, Guangyi Liu, Hongyi Xu, Zhiyang Xu, Ben Caffee, Xin Gao, Yingqing Guo, Ligong Han, Guowei He, Yiyan Hu, Mingjia Huo, Jeff Lai, Xuezhi Liang, Tingting Liao, William Lin, Zihan Liu, Kartik Patwari, Phu Pham, Mohammad Areeb Qazi, Junda Su, Prateksha Udhayanan, Dequan Yang, Tianle Yu, Yuheng Zha, Zhengzhong Liu, Eric P. Xing  

**Link**: [PDF](https://arxiv.org/pdf/2611.38268)  

**Abstract**: Physical intelligence, the understanding of the physical world necessary for acting within it, requires a model grounded in an "Aristotelian" world of observable consequences, rather than only a "Platonic" world of abstract representations. Such a world model must simulate how actions change the world by reasoning about conceptual (e.g., what happens) and perceptual information (e.g., what it looks like) to produce predictions that can be checked against observations, letting an agent reason about the outcomes of its choices before acting. We build PAN 2, an open-source world model for these requirements, by combining a pretrained large language model (LLM), which predicts the next conceptual state as a structured, time-grounded description, with a latent diffusion model (LDM) we pretrain from scratch on large-scale visual data to predict the corresponding perceptual state, within a generative latent prediction (GLP) architecture. We examine six dimensions of physical intelligence (6D-PI) that faithful simulation requires, from physical consistency to viewpoint invariance, and the simulation of multi-step plans, checking every step. PAN 2 scores 84.5% on 6D-PI, exceeding or competitive with leading open-weight and proprietary baselines, and achieves the highest full-plan completion (34.0%, with 75.1% step completion). Full-plan completion follows a compounding curve that predicts rapid growth as per-step reliability improves. Both LLM-based conceptual and LDM-based perceptual reasoning prove essential: without either, full-plan completion drops to 0% and step completion collapses. PAN 2 also simulates conditions absent from its training data, enabling counterfactual reasoning, and supports agents that learn from simulated interaction. These findings point towards general-purpose world simulators that learn faithful, actionable physical reasoning from observed data and interaction. 

---
# Agreement Is Not Fidelity: Auditing VLM Personas as a Synthetic Visual Audience 

**Authors**: Sajjad Pakdamansavoji, Amin Fadaeinejad  

**Link**: [PDF](https://arxiv.org/pdf/2611.38245)  

**Abstract**: Synthetic audiences, in which one vision-language model (VLM) answers many times as viewers described by short profiles, are proposed as stand-ins for people who judge and refine images. Agreement with a human panel does not show that the personas are faithful, because calibration, the composition of the scored panel, fixed group offsets, prompt wording and selection can each produce it. We audit a frozen Qwen2-VL-7B-Instruct audience whose cards are written from real raters' recorded profiles, rating photographs and paintings from three datasets with greedy decoding, and pair each kind of agreement with a comparator that could explain it. After identical held-out calibration on human ratings, a persona-free prompt predicts each photograph's mean rating more accurately than the persona prompt. The persona prompt is more accurate on paintings, where the prompts also differ, so this gain cannot be assigned to the cards alone. Across disjoint halves of each image's raters, predicted gaps between interest-in-art groups agree with the real gaps at 0.23 (uncentered correlation), but only at 0.03 once each group pair's average gap is removed, and on EVA the predicted gaps run opposite to the real ones. Attributes remain decodable from generated comments after card words are masked (AUC 0.58 to 0.70), even where ratings invert the real gap. As an image-editing critic, the audience shows no detected gain over a fixed instruction under the loop's own scorer (0.006, 95% interval -0.020 to 0.034) at 110 extra model calls per image. Aggregate accuracy, group gaps, persona language and editing gains thus support different kinds of validity, and we summarize the comparators as a checklist for population simulations. 

---
# Does Representation Matching Make Refusal Harder to Ablate? A Controlled Study of Iterated Linear Attacks 

**Authors**: Jonathan Merchan, Deepanshu Mody, Acey Vogelstein  

**Link**: [PDF](https://arxiv.org/pdf/2611.38228)  

**Abstract**: Projecting a direction from the residual stream can suppress refusal in instruction-tuned language models. We ask whether representation matching during fine-tuning delays suppression while keeping refusal on harmless prompts low. We vary mean matching, covariance matching, distillation, and token pooling, and compare with Refusal Feature Adversarial Training (ReFAT). Under an iterated protocol excluding the final 20% of source layers, the first observed rank at which the pointwise 95% Wilson upper bound for harmful-prompt refusal fell below 30% was $K=4$ for the untouched Llama checkpoint and $K=11$ for mean matching with knowledge distillation (KD), selected on development data. These crossings describe one checkpoint per condition. Clean MMLU, GSM8K, and HellaSwag scores were similar or higher for Mean + KD. With all source layers, Mean + KD first crossed at $K=3$ and the untouched checkpoint had no observed crossing through $K=20$. Under an adaptive rank-4 projection, the interval for Mean + KD lay below 30% and the untouched checkpoint's interval included 30%. Covariance matching was unnecessary for the restricted-protocol result, and some conditions without KD frequently refused harmless prompts. In an aligned factorial comparison of refusal-feature ablation training (RFA) and KD, no cell met all behavioral and capability criteria under either GSM8K scoring rule. RFA alone met the capability criterion only with flexible answer extraction. RFA+KD met the behavioral criteria and lost 3.68 MMLU points relative to the source checkpoint, with an observed interaction of $-3.59$ points. On the tested Qwen2.5-1.5B checkpoint, Mean + KD first crossed at $K=1$ versus $K=2$ for untouched Qwen. The observed effect of representation matching on refusal depends on the model and extraction protocol. 

---
# TesseraKV: KV Paging via Co-retrieval 

**Authors**: Jeffrey T. H. Wong, Taowen Liu, Can Xiao, Cheng Zhang, Qian Zuo, Bryan Tan, Davide Buffelli, Alberto Bernacchia, Yiren Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2611.38220)  

**Abstract**: Agentic workloads increasingly operate over long contexts, causing KV caches to grow rapidly and making memory bandwidth a major bottleneck during generation. KV paging alleviates this cost by retaining the cache while retrieving only the pages needed at each decoding step. There are two critical challenges in KV paging: how keys are grouped into pages and how pages are scored for retrieval. Existing methods construct pages using heuristics, and score those pages using a separate criterion. These two decisions should instead be derived from a common objective: whether the keys in a page are likely to be retrieved together. We propose TesseraKV, which derives both page construction and page scoring from co-retrieval: keys should share a page when their attention logits tend to vary together under the query distribution of a head. This common principle yields a covariance-weighted geometry for partitioning keys and a spread-aware score for estimating the attention mass of each page. Because the decoding-query distribution is unavailable when the cache is constructed, we further study how to estimate this geometry from queries available beforehand. We find that prefill queries provide a useful but task-dependent signal for decoding-query geometry, while incorporating queries from the downstream instruction substantially improves the co-retrieval structure relevant to partitioning. Across a range of LLMs with NoPE, long-context tasks, and agentic workloads, TesseraKV consistently improves downstream generation quality over state-of-the-art KV retrieval methods at matched KV budgets. For example, on Claw-Eval agentic tasks, TesseraKV achieves an overall success rate of 70.32, improving over the previous state of the art at 42.58 by 27.74 points. We further report empirical results of TesseraKV on RoPE models and its integration with KV CPU offloading. 

---
# Steering Out of the Loop: Does Weight-Space Programming Add Reasoning Ability? 

**Authors**: Xinye Yang, Yuli Wang, Harrison Bai  

**Link**: [PDF](https://arxiv.org/pdf/2611.38097)  

**Abstract**: Accuracy gains in reasoning can come from releasing ability a model already has or from adding problems it can newly solve; for the headline edit of weight-space programming, we find mostly release. For looping reasoning models, we introduce the beyond-reach test: it estimates the unedited model's empirical reach under eight decoding fixes and reads correct answers beyond that reach against decoding-only references, fine-tunes on the model's own answers and a distilled positive control. In the audited edit, an AI agent changed 0.016% of Qwen3.5-0.8B's weights, raising MATH-500 accuracy by a reported 40.2 points. Disabling thinking alone recovers 93% of the gain we reproduce, and nearly all of the edit's correct answers on always-looping problems lie within the decoding reach, as do the controls'. Matched on finished samples, the unedited model with thinking off solves more problems beyond reach than the edit on MATH-500 and GSM8K. The test detects distillation on GSM8K but only bounds additions on MATH-500 and MMLU-Pro math. What the edit keeps is single-sample reliability, which voting over thinking-off samples at no more tokens matches or exceeds on MATH-500 and GSM8K. Before crediting a weight edit with new reasoning ability, count its correct answers beyond the decoding reach. 

---
# Reading What Images Imply: Visual Opinion Mining in Vision-Language Models 

**Authors**: Huiyao Chen, Bonian Jia, Yi Yang, Yumeng Fu, Meishan Zhang, Baotian Hu, Min Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2611.38012)  

**Abstract**: People in the same image can express different attitudes toward different targets. Capturing these distinctions helps image descriptions convey how participants respond to a scene. We introduce Visual Opinion Mining, extending structured opinion mining to images without accompanying text. Each opinion links a holder, target, expression, and polarity to supporting visual evidence. We annotate 5,239 images with 7,406 opinions and design four diagnostic probes. By varying spatial and textual guidance, the probes separate interpretation, localization, and discovery. Our analysis of vision-language models shows that stronger opinion descriptions can accompany weaker evidence grounding. Expressive cues remain difficult to locate even when their descriptions are supplied. Adaptation improves discovery more consistently than cue localization, while strong single-holder performance can mask missed attitudes in multi-holder scenes. Refining evidence boxes improves grounded discovery while keeping opinion text fixed. These findings identify expressive-cue grounding and multi-holder coverage as distinct challenges in recovering structured opinions from images. 

---
# Leakage, Recall and the Limits of Temporal Holdouts: Auditing LLM Forecasts of Phase 3 Cancer Trial Completion 

**Authors**: Camilla Fezzi  

**Link**: [PDF](https://arxiv.org/pdf/2611.37981)  

**Abstract**: Large language models (LLMs) are increasingly proposed as forecasters of clinical-trial outcomes, but a high score on past trials can reflect outcome information in the input, or outcomes the model remembers, rather than an understanding of the trial design. We audit both on 675 Phase 3 cancer trials from this http URL, scoring four LLMs (Claude Opus 5.5, GPT-5.5, Gemini 3.6 Flash and DeepSeek V4.1 Flash) zero-shot on identical prompts, and we release every reply. First, the registry leaks the outcome: a stopped trial's recorded enrolment counts only the patients enrolled before it stopped. Using registry version histories, we show that the ratio of actual to planned enrolment alone ranks trials at an AUC of 0.755, above a gradient-boosted tree on all fields (0.716). Second, the models know the trials. From design fields alone they return the exact NCT identifier for 43-69% of trials, and a prompt with only the identifier and title comes within 0.016 AUC of the full record without enrolment. A holdout stratified by when results were posted therefore cannot test memorisation, even with a non-LLM control. Third, skill survives but shrinks. On 136 trials resolved after GPT-5.5's December 2025 training cutoff, AUC falls to 0.57-0.72. Claude's lead over GPT-5.5 is smallest on trials only Claude could have seen and largest on trials neither could have seen, the opposite of what memorisation predicts, and two comparisons with Gemini point the same way, less precisely. Calibration varies widely: DeepSeek answers 0 or 100 for 85% of trials and scores worse than the base rate. We recommend auditing every input against registry histories, probing recognition directly, and reporting skill on outcomes dated after each model's training cutoff. 

---
# Redefining the Pareto Frontier with AWX, a Swarm-Native Agent Orchestration with Cost-Aware Multi-Tier Intelligence 

**Authors**: Akash Gupta, Srinivas Billa, Xavi Amatriain  

**Link**: [PDF](https://arxiv.org/pdf/2611.37962)  

**Abstract**: Production deployments of large language models face a cost-quality dilemma: frontier models are expensive at scale, while cheaper models fail unpredictably. We present Agent Weaver eXtreme (AWX), a domain-agnostic framework that coordinates heterogeneous LLMs through swarm-intelligence-inspired stigmergic signals. AWX attains accuracy comparable to state-of-the-art frontier LLMs at a fraction of their cost, redefining the Pareto frontier for multi-model systems. 

---
