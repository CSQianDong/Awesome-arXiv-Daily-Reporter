# MESH: Towards Efficient and Accurate Multi-Hop Retrieval of Enterprise Information for Confidential AI Systems 

**Authors**: Yusen Fan, Bharadwaj Veeravalli, Bharath Ramesh  

**Link**: [PDF](https://arxiv.org/pdf/2612.05915)  

**Abstract**: Enterprise AI applications often require connecting information that is distributed across multiple confidential documents to third-party AI systems. To mitigate privacy and security risks, we advocate trusted execution environments (TEEs) for protecting this knowledge during Agentic AI processing, but TEEs come with memory constraints and higher latency for retrieval and inference. To this end, we present MESH (Multi-hop Evidence Search over Hierarchies), a semantic retrieval framework for accurate and efficient confidential multi-hop question answering. MESH compiles source documents into linked knowledge pages that retain source references and record how new facts relate to earlier ones. It then summarizes overlapping groups of directly linked pages into navigation summaries, which are indexed with hybrid lexical methods. During inference, the retrieval agent tracks unresolved evidence requirements and uses them to steer bounded iterative search. Each answer claim must resolve to text the agent actually read, and summaries are used only for navigation. We also propose a deployment design in which retrieval runs inside an Intel TDX confidential virtual machine and inference runs on an NVIDIA H100 in confidential-computing mode, with storage keys released only after attestation. On standard benchmarks, such as HotpotQA and 2WikiMultiHopQA, MESH achieves the highest F1 on HotpotQA (0.798) and the highest supporting-page recall on 2WikiMultiHopQA (0.950). It remains competitive with state-of-the-art methods for answer accuracy while reducing average answering time by 31--35\% and retrieval steps by 14--30\%, an important component of resource-constrained TEE-based AI systems. 

---
# HAFAR: Hallucination-Aware Filtering and Augmentation Refinement for LLM-Augmented Recommender Systems 

**Authors**: Faisal Baber, Dmitry I. Ignatov, Majid Sohrabi  

**Link**: [PDF](https://arxiv.org/pdf/2612.05834)  

**Abstract**: Large language models (LLMs) are increasingly used to generate synthetic user profiles that become training edges for recommender systems, yet the preference claims in these profiles are rarely checked against the user's own behaviour. We propose HAFAR (Hallucination-Aware Filtering and Augmentation Refinement), a pre-training filter that audits each LLM-generated claim against the user's own interaction history before any synthetic edge enters the training graph. HAFAR combines a four-category claim taxonomy (Supported, Contradicted, Unverifiable, Label-Unstable) built on an explicit evidence function, a per-user H-score, and a three-gate filter on user reliability, claim support, and cross-seed stability. On MovieLens-1M, naive augmentation raises Average Recommendation Popularity (ARP) by 62.1 units and lowers Long-Tail Coverage (LTC) by 0.025 (p < 0.001 for ARP), while normalised discounted cumulative gain (NDCG@10) rises by 0.009, so an accuracy-only comparison would select the harmful configuration. HAFAR removes 91.3% of the ARP increase, restores LTC to the no-augmentation level, and leaves NDCG@10 not significantly different from it (p = 0.45). On Amazon-Books, naive augmentation raises ARP by 17.7 units and lowers NDCG@10; the filtered condition reduces ARP below the baseline, but it also changes the item-selection rule and the training length, so we do not attribute that gain to filtering alone. In a three-period retraining simulation, the ARP excess of naive augmentation persists in every period on Amazon-Books and is confined to the first period on MovieLens-1M. The filter acts on the training data and needs no change to the recommender, although we evaluate LightGCN only. 

---
# Bit-Aware Scaling Laws for Memory-Bounded Dense Retrieval 

**Authors**: Shu Zhou, Yufei Song, Jinman Leng, Xin Wang, Tao Fan, Hao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05551)  

**Abstract**: Dense retrieval systems encode files into fixed-dimensional embeddings, making retrieval effective but expensive at web scale. Recent scaling-law work has shown that retrieval quality improves predictably with embedding dimension, yet deployed retrieval systems are constrained not by dimension alone but by the number of bytes used to store and search each vector. This paper develops a bit-aware scaling framework for memory-bounded dense retrieval. We jointly model embedding dimension, quantization precision, model size, corpus size, and index budget, and ask whether a system should spend a fixed memory budget on more dimensions or more precision. Across model families, quantization schemes, and retrieval settings, we find that retrieval loss is best explained by a decomposition into effective representation capacity and an irreducible low-bit distortion floor. This decomposition predicts when high-dimensional low-precision embeddings outperform low-dimensional high-precision embeddings, when aggressive quantization saturates, and how optimal configurations shift under out-of-domain evaluation and larger corpora. Our analysis shows that the native hidden size of an encoder is rarely the memory-optimal representation size and characterizes how memory-optimal choices vary with model size, embedding dimension, precision, corpus scale, and domain shift. 

---
# Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning 

**Authors**: Qunhui Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.05414)  

**Abstract**: Multi-hop retrieval-augmented generation confronts a sharp cost-accuracy dilemma: flat retrieval misses cross-document bridges, OpenIE Graph-RAG invokes tens of thousands of indexing LLM calls, parent-boosted containment trees monopolize single documents, and standard cross-encoders demote unstated second-hop passages. We present Ontology-RAG, a generic retrieval architecture built purely on Entitir's executable OntologyWorld and receiver-typed Outline VirtualSet algebra. With zero offline LLM calls, raw repositories compile into a normalized 12-definition subject-document ontology whose sentence-scoped SubjectMention incidences raise complete gold-chain connectivity to 88.1%, 69.1%, and 88.9% on MuSiQue, 2WikiMultiHopQA, and HotpotQA. Over this single ontology, Ontology-RAG exposes two modes: Light Mode evaluates one fixed VirtualSet expression across every corpus with zero query LLM calls via residual-gated bipartite propagation and lazy edge-sentence provenance in this http URL; Heavy Mode performs multi-round receiver-typed VirtualSet traversal with pre-execution Generic Constraints Projection (GCP) self-type (~this) inference and member-guided repair. Across 3,000 Wikipedia queries, Light Mode reaches 86.48% macro Recall@5 (+12.64 pp EM / +13.98 F1 in same-reader QA) and Heavy Mode reaches 94.81% Recall@5 (74.36 F1, 1,000 queries); on 2,255 MultiHop-RAG news queries, Light Mode transfers zero-shot at 78.45% Hits@4 (leading Inference at 83.33%) while ontology-free Entitir Hybrid+Rerank+Div. leads explicit-clause queries at 80.71%. 

---
# Beyond Late Fusion: Reciprocal Critique and Revocable Decoding for Multimodal Generative Recommendation 

**Authors**: Ji Dai, Zhuang Zhuang, Rongfeng Guo, Jie Chen, Quan Fang, Fei Pan  

**Link**: [PDF](https://arxiv.org/pdf/2612.04884)  

**Abstract**: Several multimodal generative recommenders are trained with cross-conditioned objectives for textual and visual semantic identifier (SID) prediction, yet standard inference generates modality-specific candidates and fuses completed lists without critiquing individual decisions. On SynGR, nearly half of native Top-10 misses lie outside the union of four width-20 direct and reciprocal beams, beyond fixed-set reranking. We introduce RECAP (Reciprocal Evidence Critique with Actionable Prefix Repair), a 6.1M-parameter supervised correction plug-in for frozen backbones with compatible reciprocal interfaces. It localizes the first likely divergence, abstains without a credible legal alternative, and otherwise revokes and repairs the dependent suffix under refreshed evidence. Repaired proposals are rescored by the native model and compete for inclusion in the original fixed-width beam before unchanged fusion. Across MQL4GRec, MACRec, and SynGR on three Amazon categories, reciprocal critique improves localization over self critique in all nine settings. RECAP yields 4.4%-5.7% relative NDCG@10 gains while retaining over 98.9% of native Top-10 hits. On SynGR, measured-cost comparisons favor it over wider native search within its latency budget, process-guided search, and a more expensive train-matched reranker. 

---
# CURE: Coupled User-Grouped Reinforcement Learning for Cross-Domain Recommendation with Non-Overlapping Users 

**Authors**: Hyeongjun Yun, Taesan Kim, Dongjoon Hong, Junui Hong, Jihoon Oh, Kijung Park, MinCheol Cho, Kihyuk Song, Jaegul Choo, Chung Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.04785)  

**Abstract**: Cross-Domain Recommendation is essential for enabling cross-sell in multi-service platforms; however, limited user overlap and strict cross-service data-sharing constraints often result in little to no ground-truth supervision for cross-domain learning. To bridge this gap, we propose an LLM-based framework for cross-domain recommendation in the non-overlapping user scenario. First, we propose an agentic pipeline that constructs cross-domain pseudo supervision, which is unavailable in the non-overlapping user scenario, by leveraging a user's source-domain history to generate a target-domain item recommendation. Using this dataset, we further propose Coupled User-GRouped REinforcement Learning (CURE), which induces coupling between in- and cross-domain gradient updates via user-level joint normalization, thereby calibrating synthetic cross-domain updates against reliable in-domain signals. We provide a theoretical analysis showing that user-level coupling stabilizes policy updates under imperfect pseudo supervision and improves cross-domain generalization. Experiments on Amazon Reviews and MovieLens show consistent gains over baselines in cross-domain recommendation, while also improving in-domain performance. An online A/B test demonstrates a statistically significant 56% lift in click-through rate over existing ML methods. We released our data and code to support reproducibility: this https URL. 

---
# Directed Upstream Learning: Steering Auxiliary Models for Frozen Recommenders 

**Authors**: Weiqing He, Yassine Abbahaddou, Siyuan Gao, Kun Han, Jiaxiang Li, Xiangjun Fan, Fuchun Peng, Bojian Hou, Yi Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04678)  

**Abstract**: Mature recommendation systems rely on serving-critical rankers that are costly or risky to retrain. We study the reverse of the usual adaptation problem: the downstream ranker stays frozen, while an independently developed upstream is adapted to complement it through a lightweight additive interface. Fine-tuning the upstream on the recommendation objective is the natural solution, but we find that it over-specializes the upstream into a ranker-specific correction, erasing decodable semantics, distorting representation geometry, and yielding unstable gains. Directed Upstream Learning (DUL) instead uses recommendation supervision as the direction of adaptation, while a semantic anchor keeps the upstream's own task solvable and a geometric anchor limits drift from the pretrained geometry. Across four frozen downstream architectures and thirteen datasets spanning 2K to 2M users, DUL improves the downstream-only baseline in all 52 settings and outperforms direct fine-tuning in 45, while better preserving decodability and pretrained structure. It generalizes across image encoders and a behavior-graph upstream, and transfers to unseen content targets, other frozen downstreams, and additive composition. 

---
# The Illusion of Test-Time Reasoning in Multimodal Retrieval 

**Authors**: Jianrui Zhang, Anirudh Sundara Rajan, Brandon Han, Soochahn Lee, Sukanta Ganguly, Yong Jae Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.04601)  

**Abstract**: Reasoning embedders generate a chain of thought before producing a multimodal embedding, and report gains on benchmarks such as MMEB-V2 and RMIR at a large training and inference cost. We ask where these gains come from, and whether they are truly significant. Across five open reasoning embedders and all MMEB-V2 tasks, we compare each checkpoint with and without its own reasoning. The gains are small and concentrated in Video and Moment Retrieval, and a training-free mean-centering of the embeddings removes a large part of them: they are statistically significant for only three of the five models before centering and for two after. Centering helps most on video and on tasks outside the models' training data, where a shared offset in the embeddings favors frequent candidates over the correct ones. We find that removing the reasoning trace costs little, showing how models read their reasoning but do not strictly need it. Feeding the embedders short text in place of reasoning, on the other hand, consistently outperforms their own reasoning at a fraction of the inference cost. Our analysis shows why: the embedding token relies on the input rather than on the trace, and the trace matters mainly through the information it carries about the answer. The benefit seems to lie mostly in how these models are trained instead of their test-time reasoning traces. 

---
# Good Papers: Telling Which Research Papers Are Worth Reading 

**Authors**: Zhenyu Lei, Shangbin Feng, Zhaoxuan Tan, Binchi Zhang, Zihan Chen, Ruocheng Guo, Heng Wang, Chenyang Qiu, Song Wang, Yushun Dong, Yue Zhao, Jundong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.04552)  

**Abstract**: Machine learning now produces thousands of papers a month, yet the signals researchers use to choose what to read are slow (citations), coarse (accept-or-reject decisions) or driven by promotion (upvotes and social media). We present Good Papers, an open-source website that answers one question for each new paper: is it worth reading? Each paper receives a 0-100% score and a plain label from two complementary sources. An AI panel of 20 reviewer personas, each answering one narrow question with a calibrated threshold, rates every paper the moment it appears and serves as a prior. Readers then take over by voting "Worth reading" or "Not for me", with safeguards against self-promotion, bloc voting and herding: conflict-of-interest filtering, reputation weights, bridging-based aggregation and voting before the score is revealed. A multi-agent discussion, in which personas with opposing verdicts debate each paper, explains every score. The live system rates trending preprints daily and covers all accepted papers at NeurIPS 2026; an early analysis shows that the panel's judgments are nearly independent of popularity. The site is at this https URL, and the code at this https URL. 

---
# Efficient Business-Controllable Autoregressive Re-ranking for Industrial Recommendation 

**Authors**: Lele Chang, Chongwu Ruan, Kailun Zheng, Weiwei Zhang, Mingchen Cai, Jian Dong, Guanxing Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04447)  

**Abstract**: Generative re-ranking conditions each decision on previously selected items, enabling context-aware list modeling. Industrial deployment faces two barriers: business controls require explicit candidate-level scores, and scoring hundreds of candidates at every round makes projection and attention a latency bottleneck.
We propose a business-controllable, mask-driven discriminative auto-regressive (AR) re-ranking framework. It preserves explicit scores and represents business coefficients and online controls as model inputs. Dynamic attention and feasibility masks encode AR dependencies and business-compatible candidate selection. Multi-round prediction, rule execution, and selection run in a unified static serving graph, enabling graph-level optimization. Cross-round caching reuses round-invariant projections. For deeper layers, the Off-Diagonal Transformer (ODT) mitigates Self-Loop Dominance by removing candidate-side key-value projections and attention self-loops. It focuses attention on candidate-context interactions while preserving point-wise information through residual pathways, reducing per-round KV-projection and attention complexities from $O(ND^2)$ and $O(N(N+L)D)$ to $O(D^2)$ and $O(NLD)$, where $N$, $L$, and $D$ are candidate count, list length, and hidden size.
On Shopee's Product Detail Page, the framework improves CTR/CVR GAUC by 0.53/0.79 percentage points, with TensorFlow graph execution latency below 7.5 ms on an NVIDIA L40S GPU. Online A/B tests across six regions show Order gains of 2.58%-4.66% and GMV gains of 2.38%-5.80%. It is fully deployed across all PDP regions and in Daily Discover in Indonesia, Shopee's largest market, with rollout to other regions planned. 

---
# REMAIN: Remembering Past the Context in Streaming Egocentric Video 

**Authors**: An-Kai Chen, Yi-Chun Chang, Cheng-Han Chiang, Chi-Wei Lee, Wingwa Fu, Po-Chih Kuo, Shang-Hong Lai  

**Link**: [PDF](https://arxiv.org/pdf/2612.05562)  

**Abstract**: Streaming video understanding faces a fundamental trade-off between memory efficiency and long-horizon retention. Existing streaming models discard or compress distant history, losing context from hours earlier, whereas long-video memory systems preserve it by captioning every clip with a generative model regardless of query demand. We introduce REMAIN, which pairs a local streaming window with a caption-free long-term memory. Instead of captions, REMAIN indexes past clips by two complementary keys, speech and frames, and reads the retrieved clips with the current window in one model call. By bypassing dense captioning during ingestion, REMAIN writes memory continuously at low cost while remaining ready to answer a query at any moment. On TeleEgo's multi-hour egocentric streams, REMAIN preserves accuracy on queries whose evidence lies within the window, and improves accuracy by 9.1 points once the evidence falls outside it. On EgoLifeQA's week-long stream, with every setting carried over from TeleEgo, it improves accuracy over the window alone by 7.2 points. With speech recognition as a front end shared by every method, writing the memory takes 84 to 94% less GPU time than captioning every clip. These findings demonstrate that, given transcribed speech, multi-hour egocentric streams can be indexed cheaply and interpreted strictly on demand. Code and the evaluation protocol will be released. 

---
# EchoMem: Evaluating Implicit Associations in Long-Term Conversational Assistants 

**Authors**: Ruofan Hu, Weijie Chen, Rongsheng Zhang, Yidan Lin, Shengyang Xu, Tangjie Lv, Tao Jin, Zhou Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.05380)  

**Abstract**: Memory systems help conversational assistants personalize responses using past interactions. However, the connection between a past memory and the current request is often unstated. This unstated connection is known as an implicit association. Existing benchmarks cover a limited range of implicit association types. They also provide limited evaluation across the memory pipeline. To address these gaps, we introduce EchoMem, a benchmark of 1,309 instances with conversation histories up to 193K tokens. Drawing on regulatory focus theory, EchoMem organizes implicit associations into constraint-oriented (C) and optimization-oriented (O) categories across nine subtypes. Each instance pairs a current request with a target memory and a bridging relation that explains why the memory should inform the response. For evaluation, instance-specific rubrics score end-to-end responses, while stage-wise metrics assess memory retention, delivery, and utilization. We evaluate 11 systems spanning four memory architecture families. On average, systems retain 98.1% of eligible target memories in the store but achieve an effective delivery rate of only 52.4%. Even after full delivery, memories are not always effectively utilized, with C associations achieving higher utilization than O associations. Our code and benchmark are available at this https URL. 

---
# How soon AI crawlers fetch new pages: a paired comparison with Googlebot 

**Authors**: Jens E. d'Hondt, Joe Walsh  

**Link**: [PDF](https://arxiv.org/pdf/2612.05157)  

**Abstract**: A new page on a website, such as a product or an article, can enter an AI system's own index or training corpus only after the system's crawler has fetched it. How AI crawlers find and choose pages is undocumented, and the only published measurement of how soon they fetch new pages covers a single website. In this work, we measure whether and when eight AI crawlers and two search crawlers fetch a site's new pages, using a Kaplan-Meier analysis of the time to first fetch, paired with smartphone Googlebot on the same pages, on 2,677 Prerender customer accounts from February 2025 to September 2026. Within 30 days, the AI search crawlers reach 28 to 47% of the new pages on the median site and the training crawlers 31 to 65%, against 80 to 97% for Googlebot on the same pages, and the user-triggered fetcher ChatGPT-User reaches 22%. Most of what a crawler reaches, it reaches on the first day; by day 180 it adds 12 to 17 points, but the gap to Googlebot remains. The gap is not specific to new pages: each crawler reaches a site's established pages about as often as its new ones, it favors the pages Googlebot fetches most, and its reach does not grow on the same sites over 20 months. A bootstrap and a sign test over accounts find every gap significant. We conclude that AI crawlers fetch a smaller share of each site, chosen by importance, rather than reaching new pages late. Therefore, a page that is not among a site's most-fetched pages may stay out of an AI system's own index for months, while Google has it within days. 

---
# A Game-Integrated On-Device Gaming Assistant 

**Authors**: Dominik Jeurissen, Ji-Eun Lee, Ram Rangan, Duygu Çakmak  

**Link**: [PDF](https://arxiv.org/pdf/2612.04595)  

**Abstract**: Strategy games layer many complex, interconnected mechanics, resulting in steep learning curves for new players. Traditional onboarding approaches can alleviate some of these learning barriers, but they are often static and expensive to maintain as the game evolves. Recent third-party game assistants aim to provide more dynamic assistance. However, they often rely on expensive vision models and tend to depend on community sources of unverified accuracy. To address these limitations, we propose an on-device game assistant that reads game state directly from the engine, draws on developer-authored documentation, and runs locally to keep query cost low. We present an agentic architecture in which a small on-device LLM iteratively plans, queries, and refines its response using two tools: a hybrid retrieval pipeline over preprocessed game data and a game state retrieval tool for querying dynamic game data. We discuss how we implemented the architecture for the turn-based portion of Total War: Pharaoh. We evaluate the resulting agent on 336 questions covering static game knowledge, game-state reasoning, multi-turn conversations, and out-of-scope guardrails and show that our full system outperforms ablations across most categories. 

---
