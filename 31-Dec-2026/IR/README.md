# FrontierScholar: Mapping Scientific Progress to Navigate Research Frontiers 

**Authors**: Angqing Jiang, Jianlyu Chen, Changxiong Liu, Peisheng Jin, Mengyi Hu, Jingjing Yang, Rui Tang, Junwei Lan, Longzhang Liu, Yufei Ye, Zhihao Sun, Haoyi Zhao, Ziyu He, Enhong Chen, Defu Lian  

**Link**: [PDF](https://arxiv.org/pdf/2612.48820)  

**Abstract**: Scientific discovery depends on high-quality ideation targeting open knowledge gaps. Yet as literature expands, conventional search over unstructured collections narrows exploration, especially for AI research agents that must repeatedly synthesize fragmented sources within finite context windows. Here we introduce FrontierScholar, a hierarchical literature wiki that shifts agents from paper-centric retrieval to knowledge-centric exploration. Offline, it distills papers into structured pages, organizes them into a multi-level research tree, and synthesizes cross-paper progress and open gaps. Online, agents navigate this hierarchy through a lightweight interface, moving from broad domains to specific research lines and underlying papers. Compared with web search and specialized baselines, FrontierScholar improves paper-search recall, report citation coverage, and the novelty of proposed ideas. Human-validated re-evaluation shows that search benchmarks omit valid papers and that hierarchical navigation recovers relevant literature missed by existing retrieval methods while maintaining high precision. FrontierScholar thus provides a stronger foundation for autonomous scientific discovery. 

---
# Rethinking Visual Document Retrieval with Agentic Search using Learned Sparse Representations 

**Authors**: Tz-Huan Hsu, Jimmy Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.48794)  

**Abstract**: Visual document retrieval is dominated by dense retrievers that map textual queries and page images into a shared embedding space for semantic matching. While learned sparse retrievers may offer greater search efficiency and require less storage than their dense counterparts, a substantial gap in one-shot retrieval effectiveness remains. Motivated by prior findings that more capable agents can narrow the effectiveness gap between lexical and dense retrieval in textual agentic search, we ask: Is learned sparse retrieval with inverted indexes sufficient for agentic search over visual documents? We extend Piika, a BM25-based search agent for text, to retrieve page images from an inverted index of learned sparse representations and to crop them for fine-grained inspection. We show that Piika with GPT-6.1-Terra and V-SPLADE-Efficient is competitive with strong one-shot dense baselines on ViDoRe v1 and surpasses them on the more challenging ViDoRe v2 and out-of-distribution query sets. Piika achieves its largest gains over one-shot V-SPLADE-Efficient on sets containing non-English queries, where the effectiveness gap between sparse and dense retrieval is widest. Overall, our results suggest that learned sparse retrieval with inverted indexes is sufficient for effective agentic search over visual documents. 

---
# From Pretrained LLMs to Industrial Generative Retrieval: Adaptation, Personalization, and Efficiency 

**Authors**: Zida Liang, Shuhang Chen, Wencai Ye, Chaoyi Wang, Wenbin Luo, Wenjin Wu, Peng Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.48404)  

**Abstract**: Pretrained large language models (LLMs) offer new opportunities for industrial generative retrieval by generating semantic identifiers (SIDs) directly from user context. However, adapting them to production systems presents three challenges: acquiring domain knowledge and recommendation capabilities while preserving general-purpose abilities, effectively leveraging long textual user profiles under limited input budgets, and supporting high-throughput candidate generation.
To address these challenges, we propose KAD, a unified LLM-based framework for industrial generative retrieval. First, WideTuning expands pretrained feed-forward networks with trainable channels to provide additional adaptation capacity. Combined with multi-task continued pretraining and retrieval supervised fine-tuning, it supports SID grounding, domain knowledge acquisition, and personalized retrieval while aiming to limit degradation of pretrained capabilities. Second, we compress long global user profiles into a small set of soft tokens and introduce InterGate, a lightweight interaction-driven gating mechanism that dynamically weights each soft token through intermediate-layer residual fusion. Third, GRBeam enables efficient wide-beam SID generation for hybrid-attention LLMs by exploiting stateless suffix replay to reduce decoding-state memory overhead.
An online A/B test on Kuaishou shows that KAD increases revenue by 2.23% in e-commerce advertising scenarios. KAD is now deployed across these scenarios on the Kuaishou App, serving over 400 million users daily. Project page: this https URL. 

---
# CMR: Content-Anchored Selective Memory Retrieval for Long-Sequence Recommendation 

**Authors**: Pinbo Wang, Zhijie Lai, Yimei Zhang, Ruiji Xu, Linan Zhu, Zhi Liu, Guojiang Shen, Xiangjie Kong, Xiao Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.48366)  

**Abstract**: Long interaction histories are cheap to store and expensive to read. A user's record may hold thousands of entries, most of which bear on none of the next clicks, and every identifier in it is tied to the catalog that issued it. We study next-item prediction under a limited readout budget. The reader must read cheaply, keeping only B earlier entries in memory, and the rule it learns for reading them must carry over to a new catalog, where only the offline keys are rebuilt. No current recommender meets both demands, so gains from longer histories stay unattributable and retrieval does not survive a catalog change.
We propose Content-Anchored Selective Memory Retrieval (CMR), a method for sequential recommendation that organizes the readout over a fixed budget as a controlled comparison and anchors the most selective readout on content keys that are frozen and built offline from interaction data. The controlled comparison makes the gain attributable to reading or to selection, the frozen keys make a catalog change cost only their rebuilding, and the content anchoring keeps the readout stable where learned identifier keys degenerate. On the Amazon Books and Yelp18 check-in datasets, CMR outperforms all baselines, and the code is available at this https URL. 

---
# Replacing Serial Denoising with Parallel Mixtures for Generative Recommendation 

**Authors**: Siran Chen, Songming Zhang, Yunqi Mi, Yuxiao Luo, Beibei Kong, Lei Cheng, Chengxiang Zhuo, Zang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.48268)  

**Abstract**: The dominant generative recommenders rely on serial decoding. They either emit discrete semantic identifiers (SIDs) autoregressively or recover them via multi-step denoising. Discrete diffusion improves generation consistency under bidirectional context. Yet inference remains sequential, requiring repeated backbone evaluations and incurring growing computational costs as the number of denoising steps or beam width increases. To address this, we propose SwiftDiff, a one-pass diffusion framework that shifts the modeling of cross-position dependence from serial denoising depth to parallel width. At its core, Joint User-Conditioned Mixture Prediction (JUMP) models the joint SID distribution through a user-conditioned mixture of parallel branches sharing a single backbone evaluation. FlashJUMP enables efficient full-catalog scoring through fused GPU operators, while History-Aware Tilting (HAT) further refines the distribution toward preferences learned from historical behavior. On six Amazon benchmarks, SwiftDiff achieves superior accuracy at orders-of-magnitude lower latency. Moreover, JUMP generalizes well as a plug-and-play decoder, accelerating three diffusion backbones by 23-140$\times$ without accuracy loss. 

---
# Choosing Pseudonym Scope for Text Deduplication 

**Authors**: Chang Xu, Junyuan Tan  

**Link**: [PDF](https://arxiv.org/pdf/2612.47996)  

**Abstract**: Different pseudonyms for the same name can hide shared wording across copies of a court judgment. We test matching on 1,268 judgments and 400 constructed copies. All releases use document-specific pseudonyms. At a similarity cutoff of 0.70, original text recovered 364 copies and document-specific pseudonyms recovered 17. When copies inherited identifier annotations from their originals, shared pseudonyms recovered 364 copies and left five judgments without a retained record. Lowering the cutoff for document-specific pseudonyms restored recovery to 364. At equal recovery, original-text matching left 29 fewer judgments without a retained record (11 versus 40). Match before document-specific replacement if originals are available. With pseudonymized text alone, report judgment loss alongside copy recovery. 

---
# Query Expansion with Knowledge Graphs via Activation Steering in Dense Retrievers 

**Authors**: Seungwon Ha, Mujeen Sung, Donghee Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.47634)  

**Abstract**: Query expansion helps retrieval by adding external knowledge to the query. Knowledge graphs (KGs) offer such knowledge as individual facts. However, expansion knowledge is often appended to the query. The appended text can dilute the original query and cause query drift, a shift away from the original intent. Gains are therefore unstable, and performance degrades on many queries. Existing KG-based query expansion methods share this problem: they condense the retrieved facts into a single passage that is appended to the query or interpolated with its embedding, and they either disturb the query or bring only small gains. We propose KG-Steer, a novel training-free method that uses activation steering to add KG knowledge to the query inside the retriever instead of in its input. For each query, KG-Steer groups retrieved triples into knowledge units and asks a large language model to score how useful each unit is for retrieval. KG-Steer then builds one steering vector per unit and adds the score-weighted sum of the vectors to the retriever's hidden representation of the query. On four benchmarks with four dense retrievers, KG-Steer achieves the best retrieval score in 12 of 16 settings and the best robustness index, which compares the numbers of improved and degraded queries, in 12. Appending the same knowledge as text is less effective in most settings, which shows that how the knowledge is added matters, not only what is added. 

---
# Reason2Vec: Dense Retrievers Can Teach Themselves with LLM Reasoning 

**Authors**: Abdelrahman Abdallah, Mohammed Ali, Amit Agarwal, Hitesh Laxmichand Patel, Muhammad Abdul-Mageed, Adam Jatowt  

**Link**: [PDF](https://arxiv.org/pdf/2612.47471)  

**Abstract**: Retrievers for reasoning-intensive search get their strongest results by calling a large language model (LLM) for every query, either to write out the reasoning behind the query or to search as an agent. We study whether a dense retriever can instead learn this reasoning during training, so that the original query suffices at test time. We propose Reason2Vec, which treats the LLM-written reasoning texts that already accompany training queries as privileged information: the retriever reads a query's reasoning text token by token to rank candidate documents, and its own single vector of the original query is trained to reproduce that ranking. With the original queries, Reason2Vec reaches 44.5 nDCG@10 on BRIGHT, 6.2 points above the best published retriever that uses no LLM at test time, and it also leads on TEMPO and BRIGHT-Pro. It matches the same recipe trained without privileged reasoning even when that recipe reads GPT-4's reasoning at test time. Used as the search tool of an open-weight agent, Reason2Vec scores 5.0 points above NVIDIA's agentic retrieval pipeline with the same LLM. 

---
# Learning What to Keep: Online Semantic Retention for Long-Horizon LLM Contexts 

**Authors**: William Watson, Nicole Cho  

**Link**: [PDF](https://arxiv.org/pdf/2612.48925)  

**Abstract**: Long-horizon LLM agents continually accumulate interaction history, but active context is finite: to continue operating, agents must decide what information to retain as context is compacted, before knowing what future tasks will need. We study this decision as bounded online semantic retention, in which each arriving memory must be rejected or admitted by evicting an incumbent under a fixed budget B. We introduce SAVOR, a Slate-Aware Valuation for Online Retention policy that jointly scores all B+1 potential removals. After a conversation trajectory ends, one-step hindsight judges each removal by how many future tasks the remaining memory can still support, yielding pairwise supervision while keeping inference causal. Across LoCoMo, PersonaMem-v2, and PerLTQA, the best fixed heuristic changes with the stream, and no fixed rule is reliable across all three. Trained jointly, SAVOR closes 37.8%, 39.3%, and 59.4% of the random-to-oracle gap on test trajectories, respectively, outperforming the best heuristic by 19.3, 1.6, and 23.2 points and the best Gemini rater by 14.1, 2.9, and 79.6 points. SAVOR gatekeeps when most arrivals are noise and curates when nearly every memory is evidence, while deciding in 8-12 ms on CPU. 

---
# Reproducing Three Knowledge Tracing Models 

**Authors**: Haiwei Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.48888)  

**Abstract**: Offline AUC is informative only if a model cannot see the answer that it is asked to predict. We rerun three recent knowledge tracing (KT) models from released code, KeenKT, FINER and DenoiseKT, with sparseKT and AT-DKT as anchors from IR venues, and trace three routes by which an answer reaches its own prediction. Network: two paths in KeenKT read the current and later answers. Retrained with both closed, KeenKT loses its lead over AKT on ASSISTments 2015 (9.32 points published, 19.92 in our runs, -0.64 after the repair) and on ASSISTments 2009; the maintainers have since closed both paths. Lookup: FINER's precomputed lookup depends on the current answer. On its bundled data, FINER falls from 8.44 points above DKT to 0.19 below when retrained without this dependence, and its own case table shows the matching pattern on five of six datasets. Sibling rows: on EdNet, scoring every concept row instead of each question once raises AUC by 26.61-28.31 points, mostly because the rows repeat the answer. Directions reproduce more often than scores: 13 of 16 published gains match in direction, and five of eight score checks lie within one point (post hoc), one of them within two seed SDs. No paper states its protocol fully enough for an exact comparison. The three gains that changed sign under our tuning, DenoiseKT's on NIPS34, were published as at most 0.13 points. A prefix audit of untrained networks finds the network paths but not the cached lookup. We give one check per route, for KT and for recommenders with cached features. 

---
# Simeron Recall pairs dual-plane retrieval with encrypted and one-bit memory 

**Authors**: Konstantinos Sarantinos, Gregory Sarantinos  

**Link**: [PDF](https://arxiv.org/pdf/2612.48768)  

**Abstract**: Language models keep their weights fixed after pretraining and cannot absorb new documents on their own. Continued fine-tuning and weight editing risk overwriting earlier skills and leave traces after deletion, and standard retrieval systems store readable text beside large dense indexes and external rerankers. Here we separate query routing and native reranking from payload storage to test how much performance comes from neural weights and how much comes from the surrounding index. Simeron Recall pairs Haar-rotated spherical codes, keyed lexical Bloom filters and frozen-model reranking with two interchangeable stores, an authenticated compressed vault and a phase-locked binary weight bank. Within linear weight superposition, Bussgang sign quantization lets wider binary weights outperform higher-precision banks at every fixed byte budget. Evaluated on SQuAD, Wikipedia, six official BEIR benchmarks, long-context retrieval and a million stored facts, the two backends expose a sharp storage boundary. Replacing the binary bank with the compressed vault preserves retrieval and question-answering accuracy in a much smaller file, while outperforming weighted SQLite full-text stores on four open embedders in both accuracy and same-CPU server latency with zero plaintext leaks. Prompt-bucketed reranking runs faster than gigabyte cross-encoders on compiled GPUs, though generic relevance prompts hurt counter-argument retrieval on ArguAna. Default bucketed writes and CPU scans remain slower than unencrypted single-row updates and larger graph indexes, and reranking dips slightly on an older seven-billion model. 

---
# RoboDB: Retrieval-Augmented Robot In-Context Learning from Internet Demonstrations 

**Authors**: Wenqi Jiang, Qi Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.48582)  

**Abstract**: Frontier models such as GPT-6 Astra and Claude Opus 5.6 have shown strong robotics capabilities, controlling real robots directly without robot-specific training. While they already perform well on simple tasks, recent work shows that on more complex tasks they benefit from in-context learning with demonstrations of the same task, collected beforehand on the same robot in the same scene. In this paper, we show that robots can instead benefit from experience retrieved from internet-scale robot data, an approach we call Robot RAG. Specifically, we build RoboDB, a database that cleans and indexes robot episodes from more than 11K datasets on Hugging Face. At execution time, a robot-use agent (RUA) queries RoboDB with its task instruction and a photo of its scene, and selects the useful ones among the retrieved episodes, which were recorded on other robots. It then reasons about how this experience carries over to its own scene before it acts. On several real-world tasks with an SO-101 arm, demonstrations retrieved from the internet significantly improve task success, from 47% to 67%, and raise the mean progress score from 70 to 84. 

---
# SparseMem: LLM-Free Sparse Retrieval for Long-Term Conversational Agent Memory 

**Authors**: Zhizhuo Yin, Yuyang Wang, Pan Hui  

**Link**: [PDF](https://arxiv.org/pdf/2612.47959)  

**Abstract**: Long-term memory for conversational agents can be formulated as retrieval under a budget, which selects evidence for a question from an extensive history. However, evidence is not always semantically similar to the question, so retrieval requires both semantic and structural information, including long-range relations between topically related turns and local relations between neighboring turns. Existing methods generally extract high-quality structural information with large language models (LLMs) at high cost, whereas efficient alternatives based on dense similarity or keywords miss much indirect evidence. To address this problem, we propose SparseMem, which builds semantic and structural memory from shared learned sparse representations without LLM calls. It encodes each turn as sparsely weighted semantic units that support semantic matching and expose structure: shared units capture long-range relations, while complementary units in neighboring turns capture local relations. Associative retrieval and local contextual matching exploit these relations to recover indirect evidence, which is organized within the budget. Experiments demonstrate that SparseMem outperforms state-of-the-art memory methods on LoCoMo and BEAM 100K, with average relative gains of 9.4\% in evidence recall and 5.3\% in answer quality. It also performs comparably to them on LongMemEval. Meanwhile, it builds memory 150 to 3,600 times faster than LLM-based methods. 

---
# ATLAS - Actionable Topic Learning At Scale: Distilling LLM Expertise into Actionable Insights 

**Authors**: Jay Desai, Srinivasan H. Sengamedu  

**Link**: [PDF](https://arxiv.org/pdf/2612.47363)  

**Abstract**: Practitioners across domains - healthcare, legal, finance, customer analytics - need topic models matched to their vocabulary and granularity, yet unsupervised methods produce generic labels while labeling every document with an LLM is expensive and non-deterministic. We present ATLAS, a system that combines unsupervised clustering with iterative LLM-guided refinement and distills the result into a compact, reusable T5 classifier. Three LLM-based components improve label quality through active learning, raising LLM-judged label accuracy (agreement with the labeling LLM, Claude 3.7 Sonnet) by +17.7 percentage points over the initial unsupervised baseline (Mid-level resolution; 14 experiment configurations on 3 datasets, 1K-100K documents). Two judges from other model families, rating held-out documents before and after refinement, find a pooled gain of about 10 points where the loop ran, but not in every run. Inference is 71-213x cheaper than per-document LLM labeling (5M-document figures are projections) and deterministic for a fixed model. At its finest resolution ATLAS finds nearly 10x more topics than TnT-LLM (77 vs 8 per dataset-scale configuration) at comparable per-topic actionability and coherence; its higher Topic Actionability Score (6.17 vs 5.38, p<0.001) comes from granularity, which matters for analysts who need specific issues rather than broad categories. The system processes 500K well-structured documents in under an hour with sub-linear scaling; noisy short-text domains require longer but still converge at sufficient scale. Domain-customization features are supported but not evaluated. 

---
