# Quantize, Repair, Check: How Far LLM Embedders and Rerankers Can Go Below 16 Bits 

**Authors**: Lorenz Wendlinger, Wissal Messikh, Michael Dinzinger, Florian Wahl  

**Link**: [PDF](https://arxiv.org/pdf/2612.39298)  

**Abstract**: Quantizing a generative language model's weights to 4 bits reduces memory to a third at little cost in accuracy. Retrieval pipelines now run LLM rerankers and embedders alongside the generator and may quantize them the same way. For sixteen such models, we ask how far they can be quantized while staying within +/-0.01 nDCG@10 of 16 bits, what repairs the loss beyond that point, and whether it can be predicted without relevance judgments. On deeply judged TREC DL pools, how far differs by model: from Q8_0 to Q3_K_M, for a median file 61% smaller. The common Q4_K_M already costs both Qwen3 rerankers 0.013, which shallow benchmarks miss. this http URL's importance matrix (imatrix), computed from MS MARCO text, is a free repair that removes up to nine tenths of the Q3_K_M loss; with a small low-rank adapter where needed, twelve models hold at Q3_K_M (median saving over all sixteen: 66%). Without judgments, the overlap of a quantized model's top 10 with its own 16-bit run predicts whether a level fails (AUC 0.93), also for unseen models, formats, engines and repairs (AUC 0.96, 89% right); on a new collection, its threshold must match the number of judged queries and the list depth. 

---
# From Static Compression to Query-Adaptive Representation for Efficient Visual Document Retrieval 

**Authors**: Ao Zhou, Zechen Sun, Zhiwei Jiang, Zifeng Cheng, Haoru Chen, Qing Gu  

**Link**: [PDF](https://arxiv.org/pdf/2612.39255)  

**Abstract**: Visual document retrieval aims to efficiently identify fine-grained query-relevant evidence from long and visually rich documents. Multi-vector retrieval models are effective at localizing such evidence through fine-grained late interaction, but storing and matching hundreds of vectors per page incurs substantial memory and computation costs. Existing compression methods reduce this overhead through pruning or merging, yet the resulting page representations are typically fixed during offline indexing and reused for all future queries. This creates a fundamental mismatch between query-agnostic compression and query-dependent retrieval, since different queries may rely on different semantic aspects of the same page. We propose \textbf{Query-Conditioned Reconstruction (QCR)}, a training-free framework that preserves compact reconstructable variation during indexing and instantiates query-specific page representations at retrieval time. QCR augments static compressed representatives with low-rank residual memory, selectively activates groups with high query-relevant reconstruction potential, and reconstructs query-conditioned vectors without accessing the original full multi-vector representation. A budgeted MaxSim-coverage objective further selects a compact set of complementary vectors for late interaction. Experiments across multiple retrieval encoders and benchmarks show that QCR better preserves Full-Index retrieval quality under aggressive compression, while improving evidence retrieval and downstream long-document question answering. Our code can be obtained from this https URL 

---
# Causal Hypergraph Memory for Self-Evolving Multimodal Multilingual Agentic RAG 

**Authors**: Tendai Mukande, Blessed Ziyambe, Ruvimbo Maud Munetsi, Noel O'Connor  

**Link**: [PDF](https://arxiv.org/pdf/2612.39079)  

**Abstract**: Multimodal multilingual Retrieval-Augmented Generation (MMRAG) seeks to retrieve relevant information across diverse modalities and languages. Most existing approaches rely on pairwise similarity and static memories, limiting their ability to capture higher-order relationships and adapt to evolving knowledge, especially for low-resource languages. To address these issues, we propose RMMMCHM, a causal hypergraph memory framework for self-evolving multimodal MMRAG. RM$^3$CHM captures higher-order relationships across entities, modalities, and languages. Experimental evaluation shows that RMMMCHM improves retrieval and generation performance compared to state-of-the-art baselines. 

---
# DocLayout-MM-RAG Bench: A Provenance-Linked Benchmark for Document-Structure Representation, Supporting-Evidence Retrieval, and Answer Generation 

**Authors**: Andrew Brown, Christopher Baker, Karen Rafferty, Barry Devereux  

**Link**: [PDF](https://arxiv.org/pdf/2612.38955)  

**Abstract**: Purpose: We present DocLayout-MM-RAG Bench, a provenance-linked benchmark for evaluating retrieval-augmented generation (RAG) over visually structured documents across document-structure representation, supporting-evidence retrieval, and answer generation. Methods: The benchmark contains 80 reports and 1,559 evidence-linked question-answer instances. Six layout systems are evaluated against a human-refined reference representation, retrieval is assessed across lexical, dense, structure-aware, multimodal, and page-image approaches, and selected retrieval outputs are evaluated under controlled generation conditions alongside no-evidence and reference-support settings. Results: Page-macro BBox-F1@0.50 reaches 86.0% on Annual Reports and 89.3% on Professional Services Reports, whereas element-type classification and structural-depth recovery show greater variation across conditions. Supporting-evidence retrieval varies with retrieval-unit construction and contextual extent. LLM-as-a-judge accuracy increases from 22.19% without document evidence to 74.86-87.24% with retrieved evidence and 92.82% under the reference-support oracle. Conclusion: Persistent element-level provenance provides a common element-level evidential reference for diagnosing representation, retrieval, and generation failures in document RAG while allowing systems to use different internal representations and retrieval units. 

---
# EviCompose: Budget-Constrained Evidence Composition for Weak-Signal Risk Discovery over Long-Span, Cross-Session Histories 

**Authors**: Xin Chen, Zhongliang Zhou, Weipeng Zhang, Jiaxian Chen, Sheng Wang, Jun Xu, Donghui Wen, Zhifan Hong, Lu Chen, Kecheng Huang, Yuan Liu, Rui Mao  

**Link**: [PDF](https://arxiv.org/pdf/2612.38643)  

**Abstract**: Large language models (LLMs) have greatly advanced signal discovery from large-scale text, enabling the detection of high-stakes risks on citizen service platforms. These signals are weak as their evidence is faint, scattered and easily overlooked, yet missing them can have severe consequences. Realizing weak signal discovery remains challenging. First, these platforms accumulate long-span, cross-session histories (LCHs), where the data are massive but risk evidence is extremely sparse: in our real-world dataset, a requester may return only after months and only 0.27% of 745,488 source segments are confirmed risk evidence. Second, unlike major LLM providers, public-service organizations cannot scale model size and must operate under a limited token budget. Keeping more evidence leaves less room for the context needed to interpret it. Third, risk signals are often implicit. Each conversation may look benign alone, and risk emerges only when cues from distant sessions are read together with their local context, which further intensifies this competition. We formulate LCH context construction as a budget-constrained evidence composition problem with two coupled decisions: which segments to retain as evidence anchors and how much local context to preserve around each. We propose EviCompose, an informativeness-aware framework that uses learnable evidence queries to aggregate related segments across an LCH into latent evidence components. Experiments on a real-world dataset with 23,697 requesters show that EviCompose achieves the highest AUPRC with the least token usage compared to state-of-the-art selection and compression approaches. 

---
# When Does Symbolic Structure Help Retrieval from Meeting Archives? Comparing Evidence Gathering and Precedent Search 

**Authors**: Takumi Yamaguchi, Kazuki Takasan, Daisuke Hashimoto  

**Link**: [PDF](https://arxiv.org/pdf/2612.38552)  

**Abstract**: Advances in large language models (LLMs) and retrieval-augmented generation (RAG) have made grounded question answering widely practical. In enterprise settings, a natural application is supporting decision-making over meeting archives. Such archives face two distinct retrieval needs: gathering broad evidence across meetings, and finding historical precedents from a current situation and task alone. Unstructured summaries blend context, actions, and outcomes into one vector, whereas open entity-relation graphs add extraction and LLM cost without fixed type boundaries. We study a Schema-Fixed, Content-Open neuro-symbolic episodic memory that structures episodes into utterance-grounded Situation ($S$), Task ($T$), Action ($A$), and Result ($R$) types, forming the STAR schema, and extracts STAR-typed concept tags separately from $S$ and $T$ at write time. Across two within-series dense-retrieval benchmarks on 55 International Computer Science Institute (ICSI) meetings totaling 1,145 episodes, structuring reveals a task- and budget-dependent trade-off. For broad evidence gathering, unstructured summaries achieved the highest criterion recall under dense retrieval at the largest retrieval budget we tested, whereas BM25 and hybrid search showed no such advantage. In an exploratory precedent-retrieval study, combining episode text with concept tags from STAR's $S$ and $T$ fields achieved the highest Recall@1 in our main comparison. STAR $S,T$ tags also substantially beat untyped summary tags, and swapping $S,T$ alignments reduced Recall@1. These results suggest typed schemas best serve queries targeting specific episode parts, while unstructured text remains a strong default for broad dense evidence gathering. Finally, we share an enterprise use case and preliminary expert evaluation on real organizational decision-support data. 

---
# Adaptive Calibration for Reliable Recommendations 

**Authors**: Nitin Bisht, Huan Huo, Xiuwen Gong, Guandong Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.38501)  

**Abstract**: Modern recommender systems are typically trained offline and deployed with parameters held fixed between periodic refreshes, yet user behavior can evolve substantially during deployment. This can cause ranking utility to degrade over time and makes it difficult to provide formal guarantees about recommendation quality. We propose CARE, an adaptive calibration framework that wraps an arbitrary backbone recommender and outputs variable-size recommendation sets with finite-sample performance guarantees over interaction streams. CARE combines (i) a loss-based monitoring module that localizes behavioral changes and triggers threshold recalibration, and (ii) an online aggregation rule that promotes compact recommendation sets by dynamically reweighting candidate set predictors. We provide theoretical results establishing finite-sample guarantees for utility-based risk control and bounds on the expected set size relative to the best constituent predictor. Experiments across multiple datasets and backbone models demonstrate that CARE improves robustness and maintains compact recommendation sets while preserving the desired statistical guarantees. 

---
# Do Recommender Systems Serve Users with Accessibility Needs? Introducing the AccessRec Benchmark 

**Authors**: Van Quoc Chuong Nguyen, Tong Chen, Hung Vinh Tran, Shazia Sadiq, Jie Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.38365)  

**Abstract**: Recommender systems (RSs) are the algorithmic backbone for various personalization applications, and location-based services are no exception. Although a core task in such services is recommending points of interest like hotels and restaurants that users will visit, discussions are scarce on comparing recommendation quality between two user groups: users with accessibility needs and general users without them. Users with accessibility needs often have specialized demands when visiting a venue, yet their minority status severely challenges data-driven RSs to capture these needs. Current fairness studies in RSs typically define user groups by demographic attributes or statistics (e.g., age, gender, or interaction frequency), leaving a data gap for accessibility needs because this information is never recorded in existing datasets. To fill this gap and facilitate accessibility-oriented fairness research, we curate AccessRec from two platforms, Yelp and TripAdvisor, spanning 3 regions and comprising 130,161 users. Through the analysis of nearly one million reviews, three human annotators jointly identify 5,522 users who self-disclose accessibility needs based on textual evidence. Employing AccessRec, we evaluate 17 recommenders from various paradigms. Despite having more interactions on average, users with accessibility needs consistently receive lower accuracy than the general group. We investigate this disparity through interaction patterns and learned representations, evaluate 5 plug-in debiasing methods, and find a lack of consistent solutions for balancing intra-group utility and inter-group parity across all settings. These findings highlight the urgency of accessibility-aware RSs, positioning AccessRec as a foundational resource for advancing research on historically overlooked users with accessibility needs. AccessRec is available at this https URL. 

---
# Overview of the NTCIR-19 R2C2 (RAG Responses: Confident and Correct?) Task 

**Authors**: Sijie Tao, Hanpei Fang, Atsuya Ishikawa, Nuo Chen, Ziliang Zhao, Yujia Zhou, Young-In Song, Tetsuya Sakai  

**Link**: [PDF](https://arxiv.org/pdf/2612.38304)  

**Abstract**: This paper provides an overview of the NTCIR-19 R2C2 (RAG Responses: Confident and Correct) task, a new pilot task that evaluates the confidence scores of responses returned by RAG (Retrieval-Augmented Generation) systems. The task hosted two subtasks: PR (Passage Retrieval) and AC (Answering with Confidence). Eight teams participated in the task; the results represent efforts from seven countries. 

---
# PAIR: A Private Agentic Ideation Recommender 

**Authors**: Rafet Sifa  

**Link**: [PDF](https://arxiv.org/pdf/2612.38177)  

**Abstract**: Researchers face numerous choices as to which direction to pursue once a study is completed. Among these, the choice of the next research question plays an important role in turning a paper into a new contribution. However, while hosted large language models (LLMs) nowadays readily propose such directions, deriving them without exposing unpublished intermediate ideas still poses challenges to research groups. Addressing this challenge, we present PAIR, a Private Agentic Ideation Recommender that keeps novelty-bearing intermediate ideas on a single local workstation. We discuss the steps from a single prompt to PAIR and describe its finite-state design, in which local language models generate, critique, revise and ground candidate ideas, a leakage gate admits only their masked abstractions to an optional masked consultation and a local pairwise tournament selects the recommendation. Blind pairwise evaluations by three LLM judges on 59 papers from two domains reveal that PAIR recommended research directions of higher judged overall merit than a generic single-prompt approach, a best-of-four sampling approach and an unmasked cloud workflow on the same paper text. The hosted model consulted by PAIR never received a candidate idea but only masked abstractions approved by the leakage gate, whereas in the unmasked cloud workflow it generated, critiqued and synthesized every idea and exchanged about five times as many tokens, most of them for the public paper text. 

---
# Mapper-Based Chunking for Retrieval-Augmented Generation: A Topological Approach to Text Segmentation 

**Authors**: Yilber Díaz Morera, Julián Bojaca Mejía, Fernando Díaz Morera, Emiliano Rodríguez Arango  

**Link**: [PDF](https://arxiv.org/pdf/2612.37936)  

**Abstract**: This work evaluates the Mapper algorithm from Topological Data Analysis (TDA) as a text segmentation strategy for Retrieval-Augmented Generation (RAG) over Spanish-language documents that lack explicit structure. Fixed-size chunking, the predominant technique in frameworks such as LangChain, is agnostic to semantic content. We built retrieval units from the Mapper graph of sentence embeddings produced by the open-source multilingual-e5-large model, using three strategies ($M_1$, $M_2$, $M_4$), and compared them with fixed-size and semantic baselines on a corpus of 1733 sentences and 320 test queries, after calibrating every method on a separate set of queries. Retrieval was compared at equal token budgets. Mapper did not outperform the best fixed-size baseline: $M_1$ was close to one-sentence chunks under small budgets and fell behind three-sentence chunks under large ones, and expanding retrieval along the Mapper graph added no signal beyond direct similarity of e5 embeddings. On segmentation, $M_1$ and $M_2$ produced chunks with higher internal coherence than random contiguous blocks, and all Mapper strategies placed cuts at points of lower similarity between adjacent sentences than random cuts, but they did not reproduce the reference boundaries between answers. We also found that Mapper's parameters must be calibrated to the embedding model: the usual clustering threshold disabled clustering under e5. These results characterize what topological segmentation captures and where it falls short, rather than establishing a retrieval advantage. 

---
# PARSE: Efficient SPARQL-based Question Answering over Knowledge Graphs with Graph-Grounded Query Refinement 

**Authors**: Sungjun Cho, Shib Dasgupta, Bandish Parikh, Jitenkumar Rana, Jeff Svajlenko, Rashmi Gangadharaiah  

**Link**: [PDF](https://arxiv.org/pdf/2612.37903)  

**Abstract**: Prevailing Knowledge Graph Question Answering (KGQA) methods adopt a triple-walking paradigm in which an LLM reads serialized neighbourhoods of the knowledge graph (KG) and decides where to explore next, expanding the explored subgraph over successive inference calls until it can answer. Inference cost therefore compounds with every hop, and because the answer is generated by the LLM, nothing prevents it from asserting connections that do not exist in the graph. We present PARSE (Prompt, Annotate, and Repair with Structural Evaluation), a SPARQL-based KGQA framework that replaces multi-call traversal with a single declarative query. The LLM drafts a SPARQL query from schema-grounded context; a deterministic annotator checks each triple pattern against the KG, flags the lines that fail, and retrieves alternatives that exist in the graph; and the LLM repairs the flagged lines until nothing is flagged or a fixed budget is exhausted. Because answers are the results of executing the query rather than text generated by the LLM, every answer PARSE returns is grounded in the KG by construction, while capturing the question's intent remains the LLM's responsibility. Across five Freebase and Wikidata benchmarks, PARSE outperforms Think-on-Graph with the same backbone LLMs by up to +27.8 Hit@1, while requiring $\times$3.9--6.4 fewer LLM calls and $\times$3.2--10.6 less wall-clock time. Moreover, 7B-scale models fine-tuned for PARSE outperform Think-on-Graph with a frontier-scale backbone on three of four Freebase benchmarks, suggesting that the interface between the LLM and the KG matters as much as model scale for both accuracy and grounding. 

---
# Multimodal Retrieval-Augmented Generation for Brazilian Regulatory Documents: A Case Study with Multi-Hop, Table and Image Questions 

**Authors**: Thiago B. Pereira, Maria Laura P. V. Lima, Frederico L. Strey, Elaine C. R. de Oliveira, Frederico G. A. Comério, Hilário T. A. de Oliveira, Thiago M. Paixão  

**Link**: [PDF](https://arxiv.org/pdf/2612.37853)  

**Abstract**: Retrieval-augmented generation (RAG) is a natural approach for chatbots that answer questions about public regulations. Normative collections, however, constitute a particularly challenging domain because they usually combine running text with tables and figures, and their answers often depend on relations among acts spread across several documents. This paper investigates RAG for the regulatory documents of a Brazilian federal agency. We propose a pipeline that combines typed chunks with contextual descriptions, hybrid dense and sparse retrieval suited to the identifiers of normative acts, and an optional knowledge graph in which acronyms and full names of entities are unified. To evaluate the proposed pipeline, we developed a methodology to generate questions according to different user profiles and built a benchmark of 200 questions in Brazilian Portuguese, including multi-hop and multi-intent questions and questions that depend on tables and images. The proposed pipeline and RAG-Anything significantly outperformed four additional baselines in all metrics judged by an LLM, with the largest gaps on questions that depend on tables and on hard questions. Evidence from the knowledge graph did not significantly improve either pipeline. 

---
# RevLLM: Training LLMs as Judges for Web-Scale Search Relevance 

**Authors**: Zhaoqiong Huang, Shenyang Huang, Xiaodi Sun, Izzie Lau, Arpita Das, Thomas Reeves, Michelle Chang, Dongrong Xu, Xiaolong Huang, Siyue Huang, Zhaotai Pan, Shijie Zhou, Ming Li, Anbang Hu, Ethan C. Chau, Jingwen Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.37843)  

**Abstract**: Accurately estimating query-document relevance is fundamental to delivering high-quality search experiences. In this work, we systematically investigate how to build reliable LLM-based relevance judges for web-scale search, addressing key industrial challenges such as noisy supervision, heterogeneous content, uneven data coverage, stringent inference latency requirements, and the high cost of human annotation. We introduce RevLLM, an LLM-based relevance judge trained via a two-stage curriculum learning process that progresses from large-scale LLM-generated supervision to challenging human-annotated samples guided by established relevance judgment guidelines. We further study prompt design and training strategies, and provide practical insights into building and deploying LLM-based judges at industrial scale. Extensive experiments and in-production analyses show that RevLLM consistently improves relevance accuracy, stability, and discriminative power, achieving significant gains over widely used baselines, including encoder-based models, frontier APIs, and vanilla SFT LLMs. 

---
# The Hidden Cost of Telling a Retrieval-Augmented Model Its Own Answer 

**Authors**: Talal Ashraf Butt, Muhammad Iqbal  

**Link**: [PDF](https://arxiv.org/pdf/2612.39682)  

**Abstract**: Retrieval-augmented models can be steered to a wrong answer by poisoned passages. Recent defences resist this by drawing on what the model knows without retrieval, most simply by stating its closed-book answer in the prompt. That answer helps only on questions the model knows. Elsewhere it is the model's own error, and it can pull the model away from correct passages. None of the defence evaluations we found splits clean-passage accuracy by what the model knows, and an average over all questions dilutes this loss. We class each question as known or unknown from three closed-book samples, and we test a minimal form of this defence on ten open-weight models from 1B to 70B parameters. With every passage poisoned, the defence rescues known questions and raises their accuracy by up to 0.43 on nine models. With every passage correct, it harms unknown questions and lowers their accuracy by up to 0.16 on seven models. This loss remains significant on four of them after a Bonferroni correction. Averaged over all questions, it appears as only 0.02 to 0.11 on the seven models. On the two models where both were varied, the stated answer carries both effects more than the label naming its source does. The corruption rate at which the defence breaks even can be measured on the model itself. On two models, the rate measured on one question set predicts whether the defence pays on another in 161 of 177 cases, against 149 for a fixed threshold. Taken from the other model, the rate does no better than that threshold. Whether the defence pays therefore depends on the deployed model, its share of unknown questions and how heavily its corpus is poisoned. Evaluations should report accuracy on known and unknown questions separately. 

---
# Defending Digital Democracy: Mitigating Redundancy Attacks in Voting Advice Applications 

**Authors**: Damien Berriaud, Liv Weiss, Frederic Berdoz, Roger Wattenhofer  

**Link**: [PDF](https://arxiv.org/pdf/2612.39555)  

**Abstract**: Voting Advice Applications (VAAs) match voters with candidates based on policy preferences, but their default recommendation algorithms weight all survey questions equally. Malicious actors can exploit this vulnerability by injecting redundant or correlated questions to artificially amplify specific policy dimensions and skew recommendations. We propose an automated defense that assigns non-uniform weights to survey questions in the standard distance-based recommendation algorithm. These weights are derived from the clone-robust weighting (CRW) axiomatic framework, which operates on an embedding of questions in a metric space and reduces the influence of redundant or strategically injected questions. We instantiate the framework with off-the-shelf sentence embeddings and evaluate it on SmartVote data from the 2023 Swiss National Council elections, selecting the embedding model and radius on the canton of Zurich and testing on Bern, with a distinct electorate and candidate pool. With E5-Instruct, CRW improves robustness to synthetic clones in 98.9\% of question--attack pairs, mitigating 17--47\% of the induced distortion, and offsets 40--63\% (low-effort) and 20--30\% (high-effort) of artificial party-visibility gains under targeted attacks, while leaving recommendations on the unmanipulated questionnaire nearly unchanged. These results support CRW as an automated first-line defense, and open the door to instantiations based on response-pattern similarity---an arguably broader notion of redundancy. 

---
# Evaluating Domain-Specific Language Models for Medical Report-Trial Linkage on a Large Expert-Curated Dataset: A Case Study on Schizophrenia Trials 

**Authors**: Joshua Oehms, Alessandro Rodolico, Juraj Vladika, Alexandre Mercier, Irene Bighelli, Johannes Schneider-Thoma, Farhad Shokraneh, Stefan Leucht, Florian Matthes  

**Link**: [PDF](https://arxiv.org/pdf/2612.39258)  

**Abstract**: In evidence-based medicine, published reports on clinical trials are often never linked to their corresponding trial, a gap that undermines the systematic reviews and meta-analyses built on this evidence. Because no suitable benchmark existed to study this problem, we constructed one from a Cochrane-originating schizophrenia study-based register, spanning 23,696 reports and 16,125 trials, and use it to evaluate state-of-the-art general-purpose and biomedical embedding models under a realistic, noisy, partially multilingual retrieval setting. Additionally, we show that contrastive fine-tuning alone already substantially improves report-trial linkage performance, raising R@1 from 78.8 for the largest domain-specific model evaluated (7B parameters) to 84.8 with a model 60 times smaller. This fine-tuned model also outperforms OpenAI's much larger general-purpose text-embedding-3-large model. Training on human-annotated medical concepts further improves the model's ability to extract those concepts, with limited benefit for the linkage task itself. 

---
# When Combining Sources Improves Estimation but Hurts Retrieval 

**Authors**: Anuar Aimoldin, Ayana Mussabayeva, Yankai Chen, Nurdaulet Akhanov, Xue Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.39071)  

**Abstract**: Combining a few relevant examples with an independent source can improve our estimate of what to look for yet leave us with fewer relevant results. We study few-shot retrieval in a high-dimensional Gaussian model. In the large-pool limit, we show when competition from irrelevant records creates two thresholds in the fraction returned. Below the first, the examples alone maximize precision, while the weight best for estimation helps only above the second. In between, that weight hurts retrieval, yet a smaller one beats both inputs. The precision-optimal source weight never decreases as the list grows. We observe estimation gains carrying over to image retrieval and trace precision losses to competition in text and EEG retrieval. In EEG-based image retrieval, adding a detector trained on two categories to 16 examples from one improves estimation. All 28 held-out participants show the predicted reversal relative to the examples alone. Mean precision falls 6.8 percentage points in the top five and rises 5.0 in the top fifty. Removing the competing category turns the loss into a gain. Removing as many background images does not. 

---
# The Style-Authorship Trade-off: Stopping Contrastive Content-Robust Authorship learning before style degrades 

**Authors**: Javier Huertas-Tato, Adrián Girón, Pablo Miralles-González, Alejandro Martín  

**Link**: [PDF](https://arxiv.org/pdf/2612.38836)  

**Abstract**: While contrastive authorship learning teaches effective style representations, there is a misalignment between style and authorship. Prior work frequently points out that models wrongly correlate authorship with topic preference but few look at a degrading style direction. Authorship embeddings have plenty applications in fields such as education, forensics and humanities; thus computational understanding of their numerical representation holds strong significance to the academic community. We propose a content-decoupled training objective discovering that this same authorship-aligned objective makes embeddings both content-robust and partly style-invariant. As an answer we propose STARGate, which paired with the content-robust objective, shows exactly the style erosion effect and aims to stop at peak style performance. We experiment on held-out authors from a massive 14-body training set, as well as the STEB benchmark. Our results demonstrate leading authorship-task AUC on held-out authors (.943 against .877 for STAR) and content-conflict AUC (.863 against .742), 52.45 Operational STEB while maintaining competitive Definitional at 48.76. 

---
# Revision-Adaptive Patent Classification: Assigning Newly Introduced IPC Symbols without Task-Specific Retraining 

**Authors**: I-Lin Ho, Tsai-Kuo Tu, Yu-Hua Chiang, Chih-Hsien Chou  

**Link**: [PDF](https://arxiv.org/pdf/2612.38698)  

**Abstract**: Revision of the International Patent Classification (IPC) introduces symbols that fixed-label classifiers cannot directly emit and that memory-based large language models (LLMs) may not reliably identify. We evaluate revision-adaptive classification without task-specific retraining or target-labelled demonstrations. The approach combines two independent memory-based main-group proposals with navigation of the current IPC hierarchy, expands eligible descendants of selected main groups, and assesses cumulative technical scope through core selection and dual-LLM verification. In a paired evaluation of 320 patents (258 positives and 62 source-scope controls), exact query-symbol recovery for subdivision revisions increased from 1.78% (4/225) to 41.33% (93/225), a difference of 39.56 percentage points (95% cluster-bootstrap confidence interval, 31.75-47.58). Cross-group recovery increased from 0% to 60.61%. The expanded candidate space covered 239/258 positive query symbols (92.64%) while averaging 675 of 79,350 eligible entries (99.15% reduction). Hierarchical navigation uniquely covered 29 positive cases, 21 of which yielded final hits. Of 145 final misses, 121 (83.45%) were lost between candidate expansion and consolidated core selection. Control reference disagreement increased from 4.84% to 51.61%, and inference costs rose. All final scheme-adaptive outputs were eligible current-scheme entries and belonged to their original candidate sets; semantic correctness of additional assignments remains unverified. These results support revision-aware candidate generation for patent classification assistance while identifying selective core assignment and independent expert validation as priorities. 

---
# Right Paper, Wrong Answer: Evidence Use and Computational Intelligence in Scientific Question Answering 

**Authors**: Vanessander De Matos Muinge, Ufuk Tanrıverdi, Maula Ahmad Syakur  

**Link**: [PDF](https://arxiv.org/pdf/2612.38531)  

**Abstract**: Retrieval-augmented systems often find the right scientific paper and still answer wrongly. The IEEE CIS Technical Challenge requires every team to use the same model, Olmo-3.1-32B-Instruct. In our entry, the needed fact was already in the prompt for most wrong answers, so we treated the task as a problem of evidence use, not evidence search. Our submitted system fuses keyword and semantic search, trusts a named paper only when the search results confirm it, keeps passages in page order and uses the challenge's short starter prompt. It scored 64.76 on the public test and reached the top 20 in the final ranking. We also tested computational intelligence (CI) methods on the same problem: fuzzy aggregation, selection by self-certainty and a Choquet integral, a genetic algorithm, and low-rank adaptation (LoRA). None gave a confirmed gain, and each failed on an assumption that we could measure. The council's decider changed its choice when the answers were reordered, confidence rewarded fluent copying of wrong evidence, retrieval had little room to improve, and the adapters copied the form of their training answers. For each method, we report its assumption and how we checked it. 

---
# PUCS MinHash: Product-Union Consistent Sampling for Product Jaccard Similarity Estimation 

**Authors**: Raja Sunkara, Alima Subedi, Sankalpa Pokharel, Sai Yashwanth Rohith Sathinapalli, Oluwadamilola Durowoju, Satish Puri  

**Link**: [PDF](https://arxiv.org/pdf/2612.38366)  

**Abstract**: Jaccard similarity underpins large-scale similarity search, and MinHash is its canonical locality-sensitive hashing (LSH) family. For real-valued vectors, existing MinHash methods target the weighted Jaccard similarity ($J_{wt}$), which uses element-wise minimum and maximum. We study a different measure, the Product Jaccard index ($J_{prod}$), which replaces the minimum with a product and the maximum with a probabilistic sum. $J_{prod}$ arises wherever fractional values behave as independent occurrence probabilities: it is the ratio of the expected intersection to the expected union of independently sampled realizations, the expected overlap of rasterized shapes placed at random within grid cells, and the coefficient underlying the soft Jaccard objective used in image segmentation. Yet no MinHash scheme estimates $J_{prod}$: standard weighted MinHash converges to $J_{wt}$, not $J_{prod}$. We introduce Product-Union Consistent Sampling (PUCS), the first MinHash-style sketch for $J_{prod}$. PUCS models each vector element as an independent Poisson race whose arrivals are thinned by the element's magnitude, so that two objects collide exactly when their earliest retained arrival coincides. We prove that PUCS satisfies the exact collision identity $\Pr[h(A)=h(B)] = J_{prod}(A,B)$ for all distinct $A, B \in [0,1]^d$, while identical inputs always collide. PUCS recovers classical MinHash on binary inputs, and we show that $1 - J_{prod}$ satisfies the triangle inequality. Across geospatial polygon vectors and cheminformatics fingerprints, PUCS yields low-error estimates of $J_{prod}$. For geospatial vectors, it attains a target accuracy at shorter signature lengths than existing weighted MinHash baselines. Integrated into a filter-and-refine LSH system, PUCS enables accurate, scalable approximate nearest-neighbor search, with higher recall than FAISS-LSH on shape-similarity queries. 

---
# Composed Document Image Retrieval via Edit-Localized Patch Prediction 

**Authors**: Samyak Rawlekar, Yuanwei Wu, Zhiyuan Ruan, Paribesh Regmi, Pallav Patel, Hongcheng Wang, Narendra Ahuja  

**Link**: [PDF](https://arxiv.org/pdf/2612.38339)  

**Abstract**: Composed image retrieval (CIR) uses a reference image and a short modification text to retrieve a target image. Existing CIR benchmarks pair separately collected images of natural scenes or fashion products, with text describing their differences. We study composed document image retrieval, where the target is a edited version of the reference, with page elements added, removed, replaced, moved, or restyled. We introduce CDocIR, the first benchmark for this setting, with 22,925 triplets, each containing a reference image, modification text, and a target image, built from public documents across five classes. For evaluation, the galleries include same-source distractors with different edits, requiring methods to distinguish versions of the same document. On CDocIR, the reference image alone is a strong baseline, while text alone performs poorly but improves retrieval when paired with the reference. Benchmarking existing CIR methods and multimodal large language models (MLLMs) shows that methods combining the image and text into a single query embedding struggle to distinguish edited document versions. Building on these findings, we propose EditPointer, a baseline which uses the text to predict how each reference patch feature should change. An edit gate gives greater weight to patches with larger predicted changes, and relative-edit matching favors candidate patches that match the predicted features more closely than the original ones. With a frozen CLIP encoder and 1.84M trainable parameters, EditPointer achieves 60.1 R@1, exceeding the strongest trained CIR method and zero-shot MLLMs by 4.8 and 7.1 points, respectively. The gate also supports sparse scoring and post-hoc delta-consistency reranking, which reaches 62.3 R@1 with hubness correction. 

---
# Robust Causal Predict-Then-Optimize: Linking Short-Term and Long-Term Metrics in E-Commerce for Cost-Aware Impression Allocation 

**Authors**: Keerthi Gopalakrishnan, Yiming Che, Parisa Kaghazgaran, Yokila Arora, Sushant Kumar, Kannan Achan  

**Link**: [PDF](https://arxiv.org/pdf/2612.38114)  

**Abstract**: E-commerce platforms allocate scarce impressions across member benefits and campaigns using short-term engagement signals, yet the business cares about long-term outcomes such as gross merchandise value (GMV) and retention. Optimizing the short-term proxy directly, or plugging correlational predictions of the long-term metric into an optimizer, systematically misallocates spend. We propose Robust Causal Predict-Then-Optimize (RC-PTO), a framework that (i) treats short-term usage as a continuous causal dose on a causal chain from impressions to usage to long-term value and estimates segment-level average dose-response functions with a cross-fitted doubly robust estimator; (ii) discretizes the dose space so that non-concave, saturating, and even harmful (fatiguing) responses enter a multiple-choice knapsack linear program whose relaxation is exact for randomized traffic-splitting policies; and (iii) propagates causal uncertainty through a hierarchical, correlation-preserving scenario generator into a mean-CVaR objective that remains a linear program and admits a distributionally robust interpretation. We prove a sparsity bound on fractional allocations, an estimation-to-regret bound that explains why local linearization fails, and a dual characterization that turns the allocation into a serving-time arbitration score. On a semi-synthetic benchmark with 8 benefits x 4 member segments, confounded logs, and structural deployment uncertainty, causal PTO raises realized long-term GMV uplift by 54% over engagement maximization and by 39% over correlational PTO. The robust layer keeps the expected uplift (83.6% vs. 83.5% of the oracle) while improving the lower tail (CVaR at 5%: +5%; shortfall probability: -64%), with larger gains under tight budgets (CVaR at 10%: +17% to +34%). Extensive ablations isolate the contribution of each component. 

---
# A Parsing Benchmark's Scorer Is a Measuring Instrument: OmniParseBench 

**Authors**: Hunter Heidenreich, Vikas Paruchuri, Paul Scemama  

**Link**: [PDF](https://arxiv.org/pdf/2612.37952)  

**Abstract**: Public document-parsing benchmarks disagree: two of them order a pair of parsers the same way 58% of the time on average, and they differ in how they score outputs. Edit distance can charge more for rewriting a correct table from HTML to Markdown than for a wrong price, model judges change between versions, and reference answers contain errors as large as the gaps between systems. We treat the scorer as a measuring instrument whose behavior should be specified and tested. OmniParseBench (OPB v1.1) grades parsers with 57,697 pass/fail tests on 4,532 pages in 100 languages, across text, tables and layout; each test checks one claim under a declared matching rule and records where its answer came from. The scorer contains no model: content that renders alike reads alike, and numbers are never edited. Metamorphic relations, checked on generated inputs and on a sample of the released tests, cover rewrites the scorer must ignore and errors it must catch. Among the 54 systems with a headline score, 13 of 53 gaps between adjacent systems are statistically resolved (Holm-corrected). 

---
