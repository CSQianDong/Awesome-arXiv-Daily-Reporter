# What is "Good" for IR-for-Good? A Critical Analysis of the Values and Norms in Societally-Motivated IR Research 

**Authors**: Bhaskar Mitra, Maria Heuss  

**Link**: [PDF](https://arxiv.org/pdf/2612.27032)  

**Abstract**: Information retrieval (IR) research is shaped by the normative values, political ideologies, and sociotechnical imaginaries of its research community. In this work, we systemically analyze the accepted papers at the ECIR 2026 IR-for-Good Track to elicit and understand what the IR-for-Good community values and relevant community norms. Our analysis reveal that the IR-for-Good community value a large set of desirable system behaviours and social outcomes. However, we also find that this work is largely depoliticized and conducted through technocentric lenses by researchers who are most commonly affiliated with well-funded institutions in the Global North. 

---
# Alambic: Open Medical Rerankers 

**Authors**: Guillaume Béguec, Antoine de Parthenay, Elsa Doyen, Mathys Rattiname-Delaffon, Sylvain Barthelemy  

**Link**: [PDF](https://arxiv.org/pdf/2612.26959)  

**Abstract**: Retrieval-augmented generation for clinicians and biomedical researchers stands or falls on reranking, yet the best biomedical rerankers are language models of 4 to 8 billion parameters that need a GPU, out of reach for hospitals and small teams that must keep patient data on site. We present Alambic, three open biomedical rerankers of 68 M, 120 M and 310 M parameters that run on a CPU. Each one outperforms every open reranker of its size class on four benchmarks of biomedical, clinical and reasoning-intensive retrieval. The 68 M model scores above every open reranker up to 568 M parameters; the 120 M model outscores rerankers five to twelve times larger (43.6 against 41.5 for Qwen3-Reranker-0.6B on the HAKARI medical leaderboard); and the 310 M model retains 93 % of the quality of its 4 B teacher with thirteen times fewer parameters, and matches it on clinical-trial retrieval. The models are distilled from Qwen3-Reranker-4B on 257 k training lists. The gains come from synthetic contrastive queries rather than more question-answer pairs, from a tuned training recipe, and from a stronger 8 B teacher used only on the 35 % of queries that require reasoning. We also measure when a second teacher helps. Across 903 pairs of open rerankers, the gain of an ensemble is predicted by the performance gap and the score correlation of its two members (R^2 = 0.80-0.89); for students, the stronger of our two teachers alone is at least as good as any combination, and a weak second teacher is harmful. The comparison covers 27 open rerankers under one decontaminated protocol. Thanks to early exits, the two larger models are also 22 to 39 % faster than the Ettin rerankers of their class, and all three stay within 0.03 nDCG@10 of them outside the biomedical domain. We release the weights under the Apache 2.0 licence: high-quality biomedical retrieval can now run on site, on standard hardware. 

---
# WebSearchActions: Harnessing Site Search Endpoints for Agentic and Federated Search 

**Authors**: Michael Dinzinger, Saber Zerhoudi, Michael Granitzer  

**Link**: [PDF](https://arxiv.org/pdf/2612.26861)  

**Abstract**: LLM agents increasingly search on their own while they solve a task, which is known as agentic search. They usually query one general web search engine, although many websites run their own search, which reaches pages that the general engine misses. We propose to use these site search engines for federated search over the open web and to find them through SearchAction markup from this http URL, with which a website declares a URL template for its own search. To the best of our knowledge, we are the first to use this markup as a source of search endpoints for federated search. As a first step, we build WebSearchActions from the latest Web Data Commons release (2024), a registry of 7,941,993 declared endpoints on 6,713,767 domains, and we test and describe with an LLM a core of 130,484 sites with a working endpoint. Web search misses much of their content: on average, 64% of a site's own top-10 search results are missing from Brave web search restricted to that site. We also release a benchmark for site selection, the federated-search task of choosing the right site for an information need, with 586 queries and validated LLM relevance labels. On it, an LLM reranker reaches an nDCG@10 of 0.669, while the word-matching baseline BM25 reaches only 0.276. 

---
# Stochastic Generalised Second-Price Auctions 

**Authors**: Olivier Jeunen, Eric Koepke, Benjamin Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.26479)  

**Abstract**: Sponsored advertisements in marketplaces are typically allocated deterministically through a Generalised Second-Price auction, ranking ads by the expected welfare they will entail. This creates a feedback loop in logged data: exposure is confounded with the allocated slot, near-miss candidates remain unobserved, and counterfactuals for new ranking models lack support in auction logs. Randomisation can make these effects identifiable, but in a priced allocation it is paid for in welfare and potential revenue. Our work studies score perturbations that concentrate exploration on near-ties, minimising opportunity cost. We show that multiplying each score by Fréchet noise leaves the ranking distribution invariant to the monetary scale of an auction, induces a Plackett--Luce policy with tractable item--position propensities, and admits a per-realisation critical price that leaves the incentives of value-maximising advertisers unchanged. Replaying 100M production auctions under four exploration strategies, we estimate that perturbation costs a few thousandths of a percent of revenue at reallocation rates for which $\epsilon$-greedy already forgoes more than a percent, whilst scale-invariant randomisation keeps reserve-price incidence close to the deterministic baseline. 

---
# Where Taste Meets Intent: Relevance-Gated Personalization for Apple Music Search 

**Authors**: Vishalaksh Aggarwal, Suriya Venkatesan, Jagan Varadarajan, Nick Tucey, Santosh Shankar  

**Link**: [PDF](https://arxiv.org/pdf/2612.26242)  

**Abstract**: Music search queries are often ambiguous: "red" could be a song, an album, or an artist, depending on the user's intent. We present a relevance-gated personalization mechanism for Apple Music search. A lightweight user embedding, mean-pooled from the item embeddings in each user's history, requires no separate user tower or additional training. A relevance-gated score combines user features with the base ranker and prevents filter bubbles. The personalization term pairs a discovery signal (taste similarity) with a historical-match signal (play-count affinity), and the mechanism degrades gracefully when no history is available. Online A/B testing on the US storefront yields +0.26% overall conversion and +0.56% on affected sessions, and the mechanism now runs worldwide. 

---
# RecFormer: Unified Feature Interaction and Sequence Modeling from Co-Scaling to Industrial Serving 

**Authors**: Tingyu Jiang, Yuan Le, Jianyang Zhai, Yang Feng, Xiongwen Yang, Chunwen Pan, Xin Xiong, Bin Hu, Kai Fu, Yunxing Xin, Chenhao Qiu, Tianxing Bu, Chengrui Zhang, Ling Chen, Zikai Xu, Zidong Gao, Chen Cai, Yufan Bai, Wei Wei, Xinyu Lv, Jianan Wang, Zexuan Cheng, Yuan Wang, Yue Liu, Xiangyu Zhang, Luxin Zhang, Anan Liu, Jiulong You, Jun Zhang, Lifeng Wang, Zhaoren Wu, Jie Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.26106)  

**Abstract**: Industrial ranking models increasingly unify feature interaction and sequence modeling to scale dense capacity and sequence length. Yet most existing unified backbones struggle to handle heterogeneous fields and multi-domain histories while balancing efficiency with bidirectional information flow, often incurring high complexity or behavioral noise. We propose RecFormer, a unified Encoder--Decoder architecture designed for dense--sequence co-scaling and industrial serving. A Domain-Aware SeqEncoder (DASE) applies domain-specific attention to each behavior domain without candidate conditioning for efficient encoding, while a Target-Aware SeqEncoder (TASE) updates compact Seq Memory Tokens condensed from long histories with candidate feedback. A SeqDecoder then reads both encoded sequences and Seq Memory Tokens into heterogeneous non-sequential tokens for scalable feature interaction. We co-design this architecture with training and serving optimizations such as ragged operators, agentic kernel fusion, user-shared precomputation, and mixed-precision inference. Experiments on public benchmarks and an industrial advertising dataset show that RecFormer outperforms prior baselines and scales steadily with dense capacity and sequence length. In production, multi-channel distillation transfers knowledge from an 11.5B offline teacher to a 3.5BA1.9B student with 12K sequences for online serving. Deployed to full traffic in Weixin Video Accounts Ads pCVR without increasing serving cost, RecFormer-1.1B achieves a +2.16% GMV lift over MixFormer-1.1B, and scaling further to RecFormer-3.5BA1.9B adds another +3.12% GMV lift with higher serving throughput. 

---
# Beyond the Top-K: Iterative Retrieval Refinement Lets a Weak Retriever Identify Products 

**Authors**: Siqi Du, Zhiyuan Peng, Yuwen Zhang, Wen Shi, Guanchu Wu, Bing Xue  

**Link**: [PDF](https://arxiv.org/pdf/2612.26040)  

**Abstract**: Identifying which catalog product appears in a real-world photo is often approached by retrieving the K most similar catalog items and asking a vision-language model (VLM) to pick one, so accuracy cannot exceed the retriever's recall@K. We propose Iterative Retrieval Refinement (IRR), a training-free loop in which the VLM's decisions set the scope of the next retrieval. Following a label hierarchy of the catalog from coarse to fine, each iteration retrieves within the current scope, the VLM chooses among the labels of the retrieved items, and the full catalog of the kept labels becomes the next scope, until the VLM picks the product. Each iteration keeps every option within a log-probability margin of the most likely one, with the margins chosen jointly on calibration data. With an off-the-shelf 8B VLM and a CLIP retriever, IRR raises accuracy over single-pass selection from 28.8% to 55.7% on Amazon customer photos and from 40.1% to 50.7% on RP2K shelf images. This exceeds both the top-15 coverage that bounds any single-pass selector and the accuracy of a single-pass 32B selector. The gain is a recall gain: on Amazon with CLIP, the final list of at most 15 candidates contains the correct product more often than the global top 50 (74.7% vs. 51.8%), and neither a longer list, query expansion, a retriever-chosen group, nor a larger selector matches its accuracy. A decomposition into recovery on the queries the retriever misses and loss on those it covers shows why: IRR loses at most 8.5 points on covered queries, so its break-even coverage (77--91%), at which IRR and single-pass selection would be equally accurate, lies above the coverage of all four settings (34--75%); the gain is largest far below it (+26.8 points at 34% coverage) and smallest near it (+2.7 points at 75%). 

---
# Disagree to Deploy: Discordance Retrieval for Sparse Evaluation of LLMs 

**Authors**: Yanchao Li, Jiaqing Xie, Yusu Zhang, Yi Ban, Ben Gao, xin chen, Bo Chen, Tianfan Fu, Zhongyu Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.25779)  

**Abstract**: Evaluating every new LLM on every benchmark is costly. Sparse evaluation instead estimates a model's full score from a few answers, learning from public leaderboard records of past models. These estimates lean towards past models and underestimate strong new models in particular. We trace this bias to retrieving the scores of similar past models, and show theoretically and empirically that retrieving their corrections, or discordance, reduces it. We propose DiscoRD (Discordance Retrieval for Deployment), a framework that reads these records as an evaluation memory and learns how far to trust the discordance of similar past models. Across the Open LLM Leaderboard, WILD, DataDecide and AlpacaEval benchmark collections, DiscoRD is more accurate than the baselines in nearly all settings and ranks strong models more reliably. Trusting discordance also improves some other published methods. We also find that combining methods that choose their own questions costs several times the reported budget, while DiscoRD is more accurate at equal cost. These results show that public leaderboards can serve as an evaluation memory, where discordance helps sparse evaluation recognise models that move beyond the past. Code is available at this https URL. 

---
# CaVE: Comparable-Value Mixture-of-Experts for Ranking Heterogeneous Conversions 

**Authors**: Keerthi Gopalakrishnan, Aysenur Inan, Abhinav Prakash, Yokila Arora, Sushant Kumar, Kannan Achan  

**Link**: [PDF](https://arxiv.org/pdf/2612.25649)  

**Abstract**: A promotional slot often has to pick one action among unlike conversions: signing up for a subscription or credit product (binary), taking a delivery or completing transactions (counts), or redeeming cash rewards (continuous dollars). These labels do not share a relevance scale, and they are not worth the same. Standard learning-to-rank assumes they do, so richer label spaces produce more dispersed pairwise label differences and a shared optimizer can allocate capacity by label resolution rather than user affinity. Scalar per-type reweighting cannot compress that within-type dispersion. We formalize this as heterogeneous entity ranking and present CaVE, a comparable-value mixture-of-experts that makes expected-value ranking well-defined across types. CaVE maps each raw label to a common conversion event so per-type probabilities are comparable, pairs them with an externally estimated causal value term, and routes a shared expert pool with a type-conditioned gate so representations do not collapse. Two heads on the same representation give a controllable value-coverage choice. CaVE-M keeps value out of training, ranks by p*V at scoring, attains the highest value-weighted NDCG (0.762) and expected-value capture (0.870), and can retarget without retraining, but concentrates (coverage 0.332). CaVE-V folds value into training; it trades a little value quality (vNDCG 0.691) for broader coverage (0.622) and is what we deploy. In a large-scale online A/B test against a conversion-optimized production ranker, CaVE-V lifted 30-day customer lifetime revenue by 0.48%. High-value conversions rose, the low-value binary type fell, and click-through per user rose 16%, without collapsing onto a single type. 

---
# Generative Contextual Ranking: Request-Level Global Optimization of Recommendation Slates 

**Authors**: Lawrence Liu, Wenjie Hu, Renjie Jiang, Bin Kuang, Xuezhu Tian, Li Yu, Bin Ren, Maggie Wu, Songbin Liu, Peng Wu, Linna Du, Tianqi Lu, Ziliang Zhao, Xuhang He, Yuting Zhang, Rui Li, Qunshu Zhang, Ji Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.25623)  

**Abstract**: Modern recommender systems typically score user-item pairs independently, even though users consume recommendations as ordered slates. This mismatch prevents rankers from modeling how an item's utility depends on earlier recommendations and can place redundant content close together, reducing diversity and degrading user experience. To solve this problem, we propose Generative Contextual Ranking (GCR), which replaces independent scoring with autoregressive, request-level slate construction. At each step, GCR selects an item conditioned on the user's history and the items already placed, capturing inter-item effects such as topical redundancy, complementarity and position dependence. GCR is a lightweight architectural change that can be inserted at any ranking stage without a full-stack rewrite. Its principal cost is the serving overhead of autoregressive decoding, which we offset with a set of serving optimizations that improve throughput by approximately 10x. Experiments on a large-scale short-form video platform and on a public benchmark demonstrate GCR can improve offline prediction quality and deliver statistically significant online gains. 

---
# Sentence Filtering for Adaptive Retrieval-Augmented Generation in Multi-Hop Question Answering 

**Authors**: Omala Koralage, Damiano Spina  

**Link**: [PDF](https://arxiv.org/pdf/2612.25581)  

**Abstract**: Adaptive Retrieval-Augmented Generation (RAG) systems such as Self-aware Knowledge Retrieval (SeaKR) typically retrieve passages iteratively based on the Large Language Model (LLM)'s internal uncertainty, but use the full retrieved passages as external context without filtering irrelevant content which can reduce answer generation quality. In this work, we examine how sentence-level filtering methods applied to retrieved passages affect answer generation in uncertainty-based adaptive RAG for multi-hop question answering. We compare two filtering approaches: within-passage sentence filtering (WPSF), which filters sentences within each retrieved passage independently and passes all filtered passages to the LLM, and cross-passage sentence filtering (CPSF), which selects the most relevant sentences globally across all retrieved passages and passes a single fused passage to the LLM. Preliminary results on the HotpotQA and 2WikiMultiHopQA multi-hop question answering datasets show that WPSF is significantly more effective than CPSF, yet neither differs significantly from the unfiltered baseline (SeaKR). A qualitative analysis indicates that the results depend largely on how filtering is integrated into SeaKR: the filtered text is not kept for later reasoning steps, which leads to repeated searches and early stops, and CPSF, by selecting a fixed number of sentences across all passages, can leave out the sentence needed for the answer. 

---
# Analogical Reasoning Between Concept Lattices for Safety-Critical Knowledge Transfer 

**Authors**: Nikhil Vijay Naik, Yvonne M. Fonken, Peggy Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.25564)  

**Abstract**: Maintenance and certification processes for cyber-physical systems have relied on knowledge encoded in natural language standards and operating procedures. However, transferring this knowledge across domains remains informal and error-prone, particularly when involving safety-critical refinement constraints.
To address this challenge, we present an analogical reasoning method that leverages large language models to parse natural language text into structured concept lattices that encode refinement relations among concepts. Given source and target domains modeled as concept lattices, we design an algorithm to map analogous subregions in the lattices. Starting from concept (node)-level correspondences, identified using embedding-based semantic similarity, our algorithm finds matching regions using a novel quantitative score that jointly captures semantic and structural similarity. Our algorithm is designed to enforce refinement consistency while permitting user-tunable weighting of semantic and structural information for greater interpretability. We evaluate our approach on an example and a case study mapping an airborne software assurance process to a functional safety certification process for automotive software. 

---
# We Told It Not to Trust Itself, and It Did Anyway: Models Follow What Is Served Over What Is Written 

**Authors**: Minji Park, Seunghyun Yoon, Hyuk Lim  

**Link**: [PDF](https://arxiv.org/pdf/2612.25252)  

**Abstract**: A coding assistant saves notes in a memory file, both what the user told it and what it concluded, and rereads them later. A simple way to keep the user's word first is to mark the user's notes and tell the model in writing that they come first. If the user moved a deadline to Friday but an older assistant note says Thursday, that rule tells the model to answer Friday. We test whether models follow such a `written' rule. We build record lists from Wikipedia edit histories, treat the newest values as the user's records, and add one conflicting record holding the model's own value. Across seven open models, labelling every record barely changes accuracy, and the priority instruction leaves many errors. The model follows what is `served'. Even with the label and instruction in place, models often answer from a conflicting record dated newest, and giving it the oldest date instead raises accuracy on every model. On a second record set, where the current value is printed in no record and has to be computed from two others, models copy the outdated value that is printed, and taking out only that printed value makes the same models compute the answer on most of the documents they had copied. Deleting the conflicting record raises accuracy by up to .58 over the unlabelled list in which that record is dated newest, without training, and training with a special marker tends to reach the same accuracy. A rule that a memory system needs to hold should be applied to the records it serves. 

---
# Wikis That Disagree: Pluralism as a Representation Primitive for Deliberative Knowledge Systems 

**Authors**: Yousef Attia, Jarosław A. Chudziak  

**Link**: [PDF](https://arxiv.org/pdf/2612.25242)  

**Abstract**: Cooperative information systems increasingly rely on LLM-curated shared knowledge bases: schema-constrained archives that accumulate structured evidence across queries rather than re-deriving it from scratch on every call. In pluralistic domains, where stakeholders share the same evidence but reach materially different conclusions, such systems face a structural problem: consolidating per-stakeholder positions into a single shared record destroys the attribution that distinguishes one position from another, and no retrieval or reasoning layer can reconstruct attribution that was discarded at curation time. The question is whether encoding pluralism as a schema constraint on every record in the shared knowledge base changes what a system can faithfully report, compared to encoding it as routing logic that handles only anticipated query types. We present Mushawara and instantiate the design in Islamic jurisprudence, a domain with four living Sunni schools of law and a millennium of catalogued, attributed disagreements, whose LLM-curated wiki mandates parallel per-school tracks on every page, populated by a four-stage ingest pipeline and queried by a five-agent deliberative multi-agent system. On a 30-item attribution-faithfulness probe, Mushawara produces cited, school-attributed answers for 73.3% of queries (95% CI [54%-88%]) versus 0% for both a raw-LLM and a RAG baseline drawing on the same underlying evidence. Where the wiki holds a relevant page, every answer is correct and attributed; where it does not, the system falls to chance, cleanly isolating corpus coverage as the binding constraint. Any cooperative information system in a domain where stakeholders share evidence but draw materially different conclusions benefits from per-stakeholder tracks in the shared knowledge base rather than routing logic constrained to anticipated query types. 

---
# EnterpriseSaga: A Billion-Token Benchmark for Evidence Retrieval and Reasoning over Evolving Enterprise Knowledge 

**Authors**: Yang Qiao, Xuchao Zhang, Liang Zhao, Bowen Zhu, Hasibul Haque  

**Link**: [PDF](https://arxiv.org/pdf/2612.25235)  

**Abstract**: Enterprise question answering requires connecting evidence across systems while distinguishing activities that share participants, terminology, and business context. We introduce EnterpriseSaga, a billion-token benchmark for evidence retrieval and reasoning built around a synthetic B2B SaaS company. It contains 966 questions spanning 18 months and 12 enterprise systems, with 1.213 billion tokens in the exported serialization. Our Coarse-to-Fine Enterprise Simulation Framework develops projects and recurring operations within a shared company history and generates artifacts grounded in their activities. To represent the repetition and overlap of real company operations in finer detail, question-conditioned augmentation enriches local business contexts with artifacts of comparable activities. Across seven evaluated systems, reranking and iterative search improve answer quality, although full-corpus performance remains substantially below the gold-evidence reference. System rankings reverse between multi-hop and synthesis questions, revealing different strengths in relational search and information coverage. Scale experiments show lower performance as the company background expands, with questions and annotated supporting files held fixed. Additional analyses examine evidence use, computational costs, reader--judge sensitivity, and question and annotation quality through human assessment. The benchmark website and leaderboard are available at this https URL. 

---
# Retrieval Strategies Matter: A Systematic Evaluation of LLM-Based Customs Tariff Classification 

**Authors**: Wei Ming Neo, Harsh Rao Dhanyamraju, Wei Guang Lee, Jasmine Quek Xiao Hui, Gangzhe Chen, Wang Mo, Aaron Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.25182)  

**Abstract**: Large language models offer a promising approach to customs tariff classification, but reliable fine-grained classification requires access to large and evolving tariff nomenclatures. While retrieval can provide this information at inference time, it remains unclear how retrieval strategy affects classification performance relative to the capability of the underlying model. We systematically evaluate four retrieval strategies across eight LLMs and 900 classification tasks spanning the 10-digit HTSUS and EU TARIC nomenclatures. We find that retrieval strategy is a major determinant of performance: effective retrieval narrows gaps between model tiers, and weaker models with appropriate retrieval can outperform stronger models with less effective retrieval. Hierarchical guidance particularly benefits weaker models, whereas stronger models perform comparably with simpler, more efficient heading-level retrieval. Retrieval from the applicable nomenclature also substantially reduces invalid-code generation compared with parametric inference and open-web search. As an exploratory extension, augmenting hierarchical retrieval with web search provides complementary classification information but can reduce nomenclature adherence for some models. Overall, tariff classification performance depends not only on model capability, but critically on how tariff information is retrieved and presented. 

---
# Retrieval Usefulness as an Automatic Preference Signal for Small RAG Models 

**Authors**: Yuxu Ge  

**Link**: [PDF](https://arxiv.org/pdf/2612.25176)  

**Abstract**: Can retrieval usefulness provide an automatic preference signal for small retrieval-augmented generation (RAG) models without human preference annotation? We generate synthetic questions and references from unlabelled passages, compare answers generated with and without retrieval, and use post-hoc exact-match and token-F1 scores to construct Direct Preference Optimization (DPO) pairs. Neither candidate sees the synthetic reference during generation. The final mixed-source pool contains 111,096 deduplicated pairs from SQuAD, TriviaQA and HotpotQA evidence. On a fixed 2,000-question SQuAD evaluation, DPO increases RAG F1 from 0.2347 to 0.3359 for Qwen2.5-1.5B and from 0.1535 to 0.2578 for Llama-3.2-1B. Randomising preference directions removes the lexical gain. However, the automated semantic-correctness difference is only +0.60 percentage points, with a 95% interval of [-0.79, +2.04]; an origin-blinded author comparison also finds no detectable semantic advantage. A semantic audit finds reversed directions in about 60% of decidable retrieval-hurts cases in the audit samples. Correcting 375 high-confidence errors yields no detectable downstream benefit, while controlled direction-noise experiments show F1 degradation from 10% corruption and collapse under full inversion. These results establish lexical and short-answer format alignment across two small-model families, but do not establish the outcome signal as a sufficient proxy for semantic correctness or faithful evidence use. 

---
# Knowing How to Respond: Response-Strategy Alignment and LLM-as-a-Judge Reliability 

**Authors**: David van Kuijk, Albert Gatt, Pinar Yolum  

**Link**: [PDF](https://arxiv.org/pdf/2612.26537)  

**Abstract**: Conversational assistants continually decide what to say as well as how to respond: whether to answer directly, ask for clarification, gather missing information, offer a conditional answer, or decline. Choosing appropriately among these strategies is important, particularly when requests are ambiguous or incomplete. Yet we know little about whether assistants adapt their response strategy to what a user needs. Auditing this behaviour at scale often depends on LLM judges, so it is equally important to understand whether they can reliably recognise and evaluate such strategies. Using 536 Chatbot Arena conversations annotated by multiple LLM judges, 112 of them also rated by humans, we examine whether assistants choose response strategies appropriate to the clarity and completeness of users' requests, and whether LLM judges provide a reliable basis for auditing those choices. We find substantial limitations in LLM-based evaluation. Even on conversations filtered for agreement among LLM judges, human respondents agree only unreliably on response types ($\alpha$ = 0.16-0.29). More importantly, LLM judges and humans apply non-directness differently, even when given the same definition: humans label 46.8% of responses as non-direct, whereas individual judges label only 5-8%. Most of this disagreement concerns conditional responses, which LLM judges almost always label as direct. Assistants also frequently answer directly when non-direct strategies are recommended. LLM annotations suggest that this mismatch is concentrated among under-specified queries, but human annotations do not support that conclusion. For such queries, non-direct responses are associated with higher reply quality, with no comparable advantage for well-specified requests. These findings highlight both the importance of choosing appropriate response strategies and the limitations of LLM judges for auditing those choices. 

---
# Hierarchical Encoders Outperform Large Language Models on Speaker and Role Attribution in Court Judgments 

**Authors**: Ashraya Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.26491)  

**Abstract**: Standard chunk-based legal RAG indexes court judgments without separating who is speaking from what legal role each sentence performs. Scoring all 2,581,578 digitized Indian court and tribunal judgments (247.18M sentences across 12 forums) reveals that 55.89% of judicial sentences are not spoken in the deciding court's own voice, consisting instead of counsel submissions (18.63%), quoted precedents (12.87%), headers (8.07%), lower-court orders (7.13%), exhibits (6.13%), and statutory extracts (3.05%), while 28.65% reside in long judgments exceeding 250 sentences. We introduce Cassie-Juris-400M, a 395M-parameter hierarchical tagger combining an 8,192-token domain-adapted ModernBERT-large encoder, a 2-layer document Transformer, dual Linear-Chain CRFs (6 Roles, 7 Speakers, 4 Parties) with an asymmetric Argument-to-Court leakage penalty, and a zero-parameter Verbatim-Paraphrase Discourse Guard (VP-Guard). Across a 200-judgment blind multi-forum benchmark (31,993 sentences across 8 court and tribunal categories, $\kappa = 0.9542$), Cassie-Juris-400M outperforms frontier LLMs on India's empirical 2.58M-case distribution (87.30% Role-6 and 88.15% Core-4 F1 vs. 85.15% and 83.38% for Claude Sonnet 5.5) and on unweighted Core-4 F1 (84.41% vs. 83.28% Claude Sonnet 5.5, 82.33% Gemini 3.5 Flash, and 82.30% Gemini 3.8 Flash), with 0.97% outcome leakage, 60-262x higher throughput (1,916 sentences/s), and under USD 50 total corpus compute. 

---
# From general benchmarks to domain-specific retrieval: evaluating Bilge-embedding-1B and competing models on Turkish financial legislation 

**Authors**: Mehmet Murat Huyut  

**Link**: [PDF](https://arxiv.org/pdf/2612.25729)  

**Abstract**: We introduce TR-FinReg, a retrieval benchmark for Turkish financial legislation. TR-FinReg contains 1305 generated questions and 5795 articles from 173 legal instruments. We compare ten embedding models and BM25 to test whether rankings on a general Turkish benchmark carry over to this domain. Qwen3-Embedding-8B scored 87.6 on article-level nDCG@10 (0-100), BM25 scored 82.7 and Bilge-embedding-1B scored 77.2. Qwen led Bilge by 10.4 points (95% instrument-clustered interval 8.6 to 12.2), reversing their order on a developer-reported general benchmark. Bilge ranked first in a separate heading-to-body task. For document retrieval, taking the maximum article score improved Recall@1 for all ten embedding models. Reranking narrowed the range of first-stage scores from 12.5 to 4.9 points on 500 questions. In an exploratory analysis of 723 questions with uniquely aligned supporting text, 64-word windows more often overlapped the source article within a 1024-word budget, whereas whole articles more often supplied the complete supporting text for all 11 systems. For Qwen3-Embedding-8B, complete coverage rose from 88.5% to 93.5%. The preferred indexing unit therefore depends on what the evaluation requires a retrieved passage to contain. 

---
# TimeFolder: An Adaptive Compression Framework for Time-Oriented Data Visualization 

**Authors**: Ut Gong, Tan Tang, Weichen Sun, Shuhan Liu, Yang Liu, Yingcai Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.25249)  

**Abstract**: Visualizing ultra-long time-oriented data presents challenges such as overplotting and obscured patterns, while traditional compression techniques often fail to preserve critical visual details. To address these challenges, we introduce TimeFolder, a general-purpose data compression framework grounded in the Minimum Description Length (MDL) principle. TimeFolder treats compression as a visual communication task, minimizing visual information loss while adapting to different visualization contexts. To demonstrate its general applicability, we define four Visual Information (VI) functions, each tailored to a specific visualization goal, showing how TimeFolder customizes compression based on analytical needs. We evaluate the framework through two real-world case studies, airport scheduling and temperature trend analysis, comparing its performance against standard techniques such as PAA and RNNA. Quantitative and qualitative results demonstrate that TimeFolder consistently preserves essential visual patterns while improving interpretability and maintaining compression efficiency. This work advances visualization-aware compression as an approach to making complex temporal data more accessible and meaningful across diverse domains. 

---
# SALT: Salience-Aware Lexical Trie for Long-Context Compression 

**Authors**: Oteo Mamo, Hyunjin Yi, Joydhriti Choudhury, Shangqian Gao, Weikuan Yu  

**Link**: [PDF](https://arxiv.org/pdf/2607.17486)  

**Abstract**: As large language models (LLMs) process increasingly longer prompts, computation and KV-cache memory costs have emerged as major bottlenecks in inference systems. Existing input-level prompt compression methods address this, but rank each sentence by a scalar relevance score, treating the document as an unstructured pool of words and sentences. Under tight budgets, this causes theme collapse, where the dominant theme(s) of a document consumes the budget, discarding less-frequent yet task-relevant themes. Preserving thematic coverage instead requires allocating the budget across recurring themes rather than scoring sentences in isolation. To this end, we propose SALT, a model-agnostic extractive framework that organizes per-sentence keywords into a trie ordered by sentence frequency (SF), a lightweight, reusable proxy for document thematic structure. This trie-based organization smooths memory allocation and prevents dominant themes from monopolizing the budget. Multi-anchor retrieval activates trie nodes labeled by query keywords at any depth, and the trie persists across dialogue turns, supporting multi-turn use without re-encoding the document. By preserving document themes, SALT reduces the prefill computation and memory cost of long-context prompts while remaining composable with KV-cache methods that target decoding-time latency and memory. 

---
