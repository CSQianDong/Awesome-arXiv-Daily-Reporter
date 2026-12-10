# When English Says Only "You": Script and Social Register in LLM Generation 

**Authors**: Madhu Sudhan Rao Beesetty, Surbhi Sharma, Deepa Batlahalli Shivanna  

**Link**: [PDF](https://arxiv.org/pdf/2612.15419)  

**Abstract**: Does requesting Latin-script romanization change the address register an LLM chooses when translating English "you"? We test eight models from five vendors on seven languages, with 242 message frames in three social contexts. Under the tested prompts, judges label romanized output as more familiar in every language; the instruction's friend cue may contribute. Judge-derived sensitivity does not detectably decrease in Telugu or Kannada (Telugu is exploratory), and increases in Hindi under both LLM judges. The predicted ordering by romanized volume reverses under the primary judge only. Urdu moves like Hindi; Russian loses sensitivity, mostly through one or two models. Bengali and Japanese estimates depend on judge coding. Hypotheses were preregistered; analysis deviations are disclosed. All effects are judge-derived. Partial post-review human analyses do not replace submitted results: Telugu agreement is below the registered gate, pooled judge-human kappa gaps exceed 0.10 at point estimate for Hindi and Telugu (each informative pooled interval includes 0.10; Kannada's are zero-width), and paired human-label delta is not estimable. 

---
# MAPP: Cross-Lingual Transfer through Representation Alignment with Performance-Gap Probing 

**Authors**: Ruoxi Liu, Philipp Koehn  

**Link**: [PDF](https://arxiv.org/pdf/2612.15402)  

**Abstract**: Cross-lingual representation alignment aims to improve large language model (LLM) performance in low-resource languages by encoding semantically equivalent inputs similarly across languages. This approach is motivated by the observed correlation between performance gaps relative to English and differences in middle-layer representations. Common alignment objectives, such as distance-based and contrastive losses, reward complete match between the representations of parallel sentences without explicitly distinguishing task-relevant differences from language identity. In a controlled steering experiment where we decompose cross-lingual representation differences into language and performance components, we find that steering along the full representation difference not only erodes output-language identity, but also yields smaller performance gains compared to steering along the estimated performance component. In practice, obtaining such a language agnostic alignment signal through decomposition is difficult, and often relies on the assumption that language-specific information can be separated from task-relevant content by a fixed linear transformation. We instead ask if we can *learn* the alignment signal directly through *probing*. We propose MAPP (Multilingual Alignment through Performance-gap Probing), which trains nonlinear probes on multilingual parallel middle-layer representations using machine translation performance gaps as supervision, then uses their scores in new domains to guide LLM alignment. Across three tasks, MAPP yields larger performance gains than the distance-based and contrastive alignment baselines while preserving output-language identity. 

---
# Learning to Share, Not to Reason: What Recursive Collective Intelligence Teaches LLM Agent Groups 

**Authors**: Di Zhu, Zihan Chen, Lei Nico Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.15369)  

**Abstract**: Recursive collective intelligence (RCI) is the collective counterpart of recursive self-improvement: a group of large language model (LLM) agents is trained on its own verified discussions, generation after generation, and its accuracy on tasks with distributed information rises without answer labels. We ask what such a multi-agent system learns. We rebuild the RCI chain of He et al. (2026) with a 4B model and low-rank adapters on one consumer GPU, run four generations in two independent lineages, and write group accuracy as a sum over the number of private facts available to an agent. The distribution of available facts measures sharing, accuracy at a given number of facts measures reasoning, and 7,326 runs let us measure both. (1) Sharing improves in every generation: the share of runs with every private fact stated rises from 0 to about 0.86, while accuracy reaches 0.80 after one generation and gains only 0.03 in the next three. (2) Reasoning does not move: on HiddenBench an agent with every fact available is right 0.84 to 0.89 of the time in every generation, and one curve per lineage reproduces the accuracy of all eight trained models within 0.03. With that curve fixed, accuracy under RCI is bounded by 0.86 to 0.87, below the 0.92 of one agent given every fact. (3) One generation of RCI is worth two extra copies of every fact, and a model of transmission and integration predicts accuracy at each level of redundancy: training makes facts arrive, and an arrived fact is used about four times in five. (4) Recursion needs the group's latest output: continuing on the untrained model's output loses sharing and costs 0.10 to 0.14 in accuracy at the third generation. On hidden-profile tasks, RCI removes a communication failure and leaves the reasoning of the members where it was: the recursion compounds the behaviour that its check rewards, and the base model's reasoning caps accuracy. 

---
# HyperLean: Learning to Extract and Compose from Multi-Corpus Lean 4 Proof Hypergraphs 

**Authors**: Lin Yao  

**Link**: [PDF](https://arxiv.org/pdf/2612.15368)  

**Abstract**: Newly open-sourced research-level Lean 4 formalizations from Google DeepMind, OpenAI, Anthropic, and Teorth move neural theorem proving beyond self-contained competition problems, yet raw repositories remain unstratified, partially tainted by unfinished proofs, and flattened into isolated files. We introduce HyperLean, a unified multi-corpus Lean 4 AND-OR proof hypergraph, stratified dataset index, and hypergraph-guided training framework spanning 72 repository builds (17.24M declarations and 164.3M proof-premise records). We construct frozen whole-paper splits (train, val, test, and live-audited open_conjectures) with full provenance, domain, hop-depth, difficulty, and uniform sorry/axiom taint tags, releasing both a strictly leak-free training graph and a complete research graph. Over this hypergraph, we study controlled topological dependency-cone supervised fine-tuning on Qwen3-8B under a four-stage canonical Lean 4 kernel and declaration-signature verification gate, demonstrating substantial multi-hop composition gains over flat supervision without degrading bare no-premise proving, alongside a leak-free interactive hypergraph tool interface for active lemma extraction. 

---
# Can a Language Model Lose Its Global Workspace Without Changing Its Behavior? 

**Authors**: Xin Zhang, Na Wang, Victor S. Sheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.15303)  

**Abstract**: Recent research revealed signs of a global workspace within Claude. Global workspace theory says this is where information enters consciousness. In humans, it judges consciousness from brain activity, and experiments test these judgments using reports. Imagine part of the brain changes, but the reports do not. Once the judgment flips, it treats two people indistinguishable under any test differently. A theory that never detects this change simply repeats the report. A testable theory must detect this change without flipping its judgment. Hoel (2025) argues no theory can do this in language models, using theoretical substitutes like lookup tables. We test it with practical modifications because mild quantization and pruning alter the model's internals but barely its behavior. By convention, modifications changing behavior no more than 4-bit quantization are considered behavior-preserving. We categorize each judgment by whether they flip it or change its score beyond measurement error. Of 36 open models, only three exhibited enough of Claude's signs to qualify as having a workspace. These were Gemma base models. We modified eleven models. No behavior-preserving change flipped the workspace judgment, although larger changes could. In all ten models with behavior-preserving modifications, the scores still changed beyond measurement error, which testability requires. 

---
# Pac{ì}MT: Advancing Machine Translation for Underserved Eastern Lombard 

**Authors**: Edoardo Signoroni, Pavel Rychlý  

**Link**: [PDF](https://arxiv.org/pdf/2612.15190)  

**Abstract**: Eastern Lombard has almost no parallel data and no translation system of its own, and current LLMs do not write it reliably. We build Pac{ì}MT, the first Italian-to-Eastern Lombard machine translation models, from few, readily available data from dictionaries, sayings, a Gospel translation, and 27k untranslated sentences. We compare eight LLMs with seven prompting strategies, and four model types trained on gold data, on our own back-translations, and on translations by the best LLM. Our own back-translation gives most of the gain from authentic text; LLM translations into Lombard add the rest. Two students, ByT5 (60.2 chrF++) and a 23M-parameter character model (58.4), outperform the LLM setup that created their data (57.3), and the character model outperforms a fine-tuned NLLB 27 times its size; the best LLM setup, with examples from the benchmark, reaches 65.0. Two native speakers rank the systems as chrF++ does and cannot distinguish ByT5 from the LLM given benchmark examples. Finally, for the three features we examine, the forms the systems write follow the description given to the LLM, and the students keep them. We release the relevant code, models, and data. 

---
# CoSTA: Conversation State-Aware Routing for Multi-Turn Assistants 

**Authors**: Bhavyaa Goyal, Kartik Basavaraj Angadi, Wiktor Sobanski, Sourav Verma, Hooman Sedghamiz, Knarig Arabshian, Sadegh Mohammadi  

**Link**: [PDF](https://arxiv.org/pdf/2612.15189)  

**Abstract**: Language-model routing must match model capabilities to task demands that may be unclear from the latest user message in multi-turn conversations. We introduce CoSTA (Conversation State-aware Tier Assignment), which uses a fine-tuned open-weight router to select one of four ordered model tiers before the assistant generates its response. Inputs include the current user message, summaries of earlier turns and tool activity, previously used tool names, and conversation turn count. We label 8,047 enterprise-assistant turns using five language-model judge majority vote and fine-tune 15 open-weight models with Low-Rank Adaptation (LoRA) separately on the latest message alone and on conversation context. In single-run comparisons, conversation context yields higher tier-label accuracy than latest-message-only input for 13 of 15 models. For broader evaluation, we develop a 6,000-example synthetic benchmark generated by an LLM using real enterprise examples to reflect task patterns and complexity, labeled by five-judge majority vote and open-sourced together with three models fine-tuned on it. To assess routing errors and cost jointly, we introduce the bounded, price-scale-invariant Cost-Adjusted Routing Score (CARS). In offline replay against two deployed routers, CoSTA using raw previous-turn input exceeds the untuned production router's tier-label accuracy by 16.7 percentage points, with higher CARS and lower estimated cost. 

---
# vMF-CLIP: Learning Hyperspherical Concentrations through Feature Norms 

**Authors**: Shota Sato, Hajime Kiyama, Tosho Hirasawa, Mamoru Komachi  

**Link**: [PDF](https://arxiv.org/pdf/2612.15175)  

**Abstract**: Contrastive Language-Image Pre-training (CLIP) compares L2-normalized features, discarding their pre-normalized norms from cross-modal matching. These discarded norms, however, may still be informative; we observe that retrieval failures anchored by low-norm images tend to drift toward weakly related captions, whereas those anchored by high-norm images still describe similar scenes. As a modeling choice, we read this norm as a concentration and propose vMF-CLIP, which represents each embedding as a von Mises-Fisher distribution: its mean direction preserves the semantic content, and its norm is learned into a concentration channel that sets the distribution's sharpness. The two distributions of an image-text pair are then compared through a probability product kernel, which incorporates both direction and concentration into contrastive learning. Our closed-form analysis suggests a chain from the reused norms to retrieval behavior: the norms determine a pair-specific local score sensitivity that acts as an effective inverse temperature; a higher query-side sensitivity sharpens the retrieval distribution; and a sharper distribution is expected to retrieve more reliably. Experiments first show that, under its probability product kernel score, vMF-CLIP improves retrieval over standard CLIP. We then find that the behavior of trained models is consistent with each link of the theoretical chain. Finally, we show that the learned concentrations provide a low-cost signal for ranking retrieved pairs by reliability. 

---
# A Survey on Representing Linguistic Style: Challenges and Opportunities 

**Authors**: Anna Wegmann, Cristina Aggazzotti, Rafael Rivera Soto, Dong Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.15124)  

**Abstract**: Although representation learning has transformed semantic modeling in NLP, representations of linguistic style remain underexplored--partly due to conflicting definitions of style within and beyond NLP or unclear immediate advantages of separate style representations. In this survey, we provide an overview of style conceptualizations in NLP and (socio-)linguistics and suggest a definition of style for practitioners. Guided by this definition, we then review methods for creating and evaluating predefined and neural style representations. We conclude by discussing how style representations can make crucial contributions to the modern NLP pipeline (e.g., in dataset curation or evaluation) and to the application of NLP methods in other fields. We curate relevant datasets, models, and tools on our companion webpage at this https URL. Throughout, we provide practical guidance, identify open research questions with concrete recommendations for addressing them and issue calls to action on critical gaps in current work. 

---
# Graph-Based Evidence Retrieval and System 1 Decisions for Insurance Question Answering in Persian and English 

**Authors**: Mohammad Reza Rasouli Sadr, Maryam Abdolali  

**Link**: [PDF](https://arxiv.org/pdf/2612.15075)  

**Abstract**: Insurance question answering often requires combining coverage clauses, exclusions, and benefit tables. Building on prior work on cross-references in legal retrieval, we construct two evidence graphs for Iranian regulations and Singaporean policy wordings and develop a 400-question benchmark, with 200 questions per corpus. We compare four retrieval-augmented generation pipelines. The baseline (P1) retrieves ten standalone passages. Graph expansion (P2) follows reviewed links from five retrieved passages to related provisions and tables. P3 adds confidence-gated branch routing, selecting a router for each corpus after comparing five System 1 models on both Persian and English questions. P4 uses a System 1 model to rerank ten expanded evidence units and retains four intact. We report Primary Passage Recall (PPR), Complete Evidence Recall (CER), and Answer Accuracy (Acc.). Graph expansion improved Complete Evidence Recall by 28.5 and 28 percentage points in Persian and English, respectively, despite a decrease in Primary Passage Recall. These improvements were accompanied by substantial gains in answer accuracy, highlighting the importance of retrieving complementary evidence rather than isolated relevant passages. Human-written open-answer questions, the hardest group under the baseline, gained an average of 36 percentage points in Persian and 48 in English across the two answer models evaluated per corpus. Routing reduced total model-call cost relative to expansion alone. Reranking shortened prompts and improved Acc. for the selected English answerer, with Persian Acc. holding steady, but the additional ranking call increased total cost. The four-way comparison shows where each intervention mattered most: expansion improved answer quality, routing lowered cost, and reranking traded higher cost for a further gain in English Acc. 

---
# ROPE: Relational Orchestration of Parallel Evidence for Multi-Hop RAG 

**Authors**: Hangqi Ren, Zhaobo Zhang, Guowei Li, Yulong Han, Yunlong Hou, Hao Ya, Donggang Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.15038)  

**Abstract**: Knowledge-graph-augmented RAG (KG-RAG) connects information across documents through entity--relation graphs, providing a natural mechanism for recovering evidence chains in multi-hop QA. However, existing KG-RAG methods tend to use relations at individual stages rather than throughout the retrieval process. During ranking, relation signals are often reduced to node or document scores and no longer guide evidence assembly across hops. Without such guidance, evidence can be highly relevant or graph-connected but still fail to follow the question's relation structure, producing an incomplete or incorrect chain. To address this, we present Relation-Driven Throughout, a design principle that makes relations the organizing structure of multi-hop retrieval, and implement it as ROPE. ROPE preserves and anchors corpus relations in a sentence-level implicit graph. It compiles the question into dependency-aware relation queries, retrieves candidate sentences for them in parallel, and uses controlled assembly to form compact evidence groups. Across HotpotQA, 2WikiMultihopQA, and MuSiQue, ROPE achieves 4.7% higher average accuracy than the strongest baseline under a common encoder and answer model. It also improves evidence density and complete-chain coverage under a fixed budget while maintaining low online latency and token consumption. Ablations confirm the contribution of relation-driven design at each evaluated stage. 

---
# CompassRAG: Navigating Multi-Turn GraphRAG with Dynamic Evidence Memory and Retrieval 

**Authors**: Yucan Guo, Saiping Guan, Miao Su, Long Bai, Zhongni Hou, Yufei Zhang, Xiaolong Jin, Jiafeng Guo, Xueqi Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.14996)  

**Abstract**: Graph Retrieval-Augmented Generation (GraphRAG) facilitates multi-hop reasoning by exploiting relational structures among entities and passages. Recent advances in agentic RAG highlight the benefits of iterative retrieval and reasoning, motivating the extension of GraphRAG to multi-turn settings. However, existing multi-turn GraphRAG methods face two limitations: evidence from earlier turns is often left implicit in the reasoning context, and graph retrieval adapts weakly to evolving evidence needs across turns. To address these limitations, we introduce CompassRAG, a multi-turn GraphRAG framework with dynamic evidence memory and retrieval. CompassRAG maintains a Dynamic Evidence Graph (DEG) that records answer-relevant facts as source-linked triples, providing an explicit and traceable working memory across turns. For retrieval, it constructs a query-aware relation graph over the corpus, conditioning edge weights on the current query and leveraging the DEG to guide subsequent evidence acquisition. Experiments on three multi-hop question answering benchmarks demonstrate that CompassRAG consistently outperforms existing baselines. Further analysis shows that dynamic evidence memory compresses retrieval history without compromising reasoning, while dynamic retrieval improves evidence acquisition. 

---
# When Does Joint Training Help Arabic Sarcasm, Sentiment, and Stance Detection? 

**Authors**: Ali Abusaleh, Alexander Mehler  

**Link**: [PDF](https://arxiv.org/pdf/2612.14974)  

**Abstract**: Arabic sarcasm, sentiment, and stance detection draw on the same dialects and data sources and have strongly correlated labels, making them natural candidates for joint training. We compare joint training with single-task controls with the same recipe on a frozen MARBERT-v2 with task-specific LoRA adapters. We cross two factors: how much trainable capacity the tasks share, from isolated adapters to a fully shared encoder, and how much stance training data is available, from 100% down to 5%. The testbed beats published baselines on 4 of 7 benchmarks. With full data, no level of sharing helps. With isolated task adapters, joint training hurts at 5% of stance data, on test and development data. With shared capacity and scarce stance data, it gains 1-2 points on test, which development data confirm in only one setting. The full-data result and the gains largely survive per-task checkpoint selection, a matched training budget, and repeated runs. Neither encoder strength nor label co-occurrence explains why so little transfers; probing shows that single- and multi-task models adapt the same upper layers in much the same way. Joint training of these tasks is thus worth trying only for a data-poor task, and only with shared capacity. 

---
# Steering by Osmosis: Implicit LLM Behavior Steering through Context 

**Authors**: Zhanzhi Lou, Xijia Lou, Yilei Jiang, Qian Wang, Hui Chen, Bryan Hooi, See-Kiong Ng  

**Link**: [PDF](https://arxiv.org/pdf/2612.14954)  

**Abstract**: Recent work shows that training data can affect the behavior of a large language model (LLM) beyond their explicit content. We study whether seemingly unrelated in-context examples from general-purpose data can similarly steer an LLM toward a target behavioral trait. To test this, we build contexts by greedily adding request-response examples that shift model activations along a trait's persona vector, accounting for interactions with those already chosen. Across four models and four traits (hallucination, evil, sycophancy, and humor), these contexts, typically 5-10 examples each, induce strong behavioral shifts. Our contexts outperform random, semantic-retrieval, and per-example scoring baselines in 15 of 16 settings, exceeding the strongest baseline by 25.5 points on average (0-100). Yet they show low semantic similarity to the trait and are not flagged as behavior steering instructions by an LLM judge. Analysis suggests that their effect arises from non-additive interactions that amplify subtle cues across examples. Moreover, these contexts can transfer across model families and to models up to 235B parameters. Our findings suggest that reading a context alone may not reveal how it affects a model, and that the gap between what data say and what models learn extends beyond training. Code is available at this https URL. 

---
# Automated Arabic Employment Contract Compliance Review under the Saudi Labor Law: The AraEmpCont Dataset and a Comparison of Fine-Tuning, RAG, and Hybrid LLM Approaches 

**Authors**: Lulwah Al-Harigy, Hana Al-Nuaim  

**Link**: [PDF](https://arxiv.org/pdf/2612.14920)  

**Abstract**: Many organizations lack affordable legal expertise to review employment contracts for compliance, and manual review is slow and error-prone. To our knowledge, no prior work has addressed automated compliance checking of Arabic employment contracts under the Saudi Labor Law, and no dataset exists for this purpose. We introduce AraEmpCont, the first publicly released LLM-generated (GPT-4.1) dataset for clause-level compliance checking of Arabic employment contracts, comprising 627 clauses for fine-tuning and 227 expert-validated clauses for evaluation (93.6% reviewer agreement on 250 candidate clauses). The proposed system combines Large Language Models (LLMs) with Retrieval-Augmented Generation (RAG) over a FAISS index of the Saudi Labor Law, grounding each verdict in cited articles. Four approaches (Baseline, Fine-tuned, RAG, and Hybrid) were evaluated across eighteen model configurations using six metrics: Factual Correctness, Answer Accuracy, Semantic Similarity, Exact Match, Answer Relevancy, and BLEU. The Hybrid approach, combining a fine-tuned GPT-4.1 or GPT-4.1-mini model with RAG and self-critique validation, performed best, reaching 98.4% semantic similarity, 78.7% factual correctness, and 72.6% answer accuracy, and reviewing a contract in 40-45 seconds at $0.12-$0.22, compared with 0.5-2 hours at $266-$533 per hour for senior lawyers. RAG improved answer accuracy by 9.4-85.6% and factual correctness by 11.3-74.3% across configurations. These results demonstrate the feasibility of AI-assisted Arabic legal compliance review as a scalable, cost-effective decision-support tool. 

---
# Leaving a Trait With TraitMark: Semantic Post-Hoc Text Watermarking 

**Authors**: Janek Bevendorff, Alexandra Kublikova, Henry Plutz, Benno Stein  

**Link**: [PDF](https://arxiv.org/pdf/2612.14891)  

**Abstract**: Large language models have increased the need to mark AI-generated text to combat disinformation and other abuses. Watermarking generated text, however, solves only part of the problem, since not all language models are watermarked and watermarks are easy to remove. A better solution to the problem is to mark genuine human text instead. However, that requires embedding a watermark into existing text post hoc. Many suitable text watermarks were proposed before the advent of large language models. Yet, few post-hoc watermarks that use state-of-the-art language technology exist, and generation-time watermarks, while adaptable, are ill-suited to the task. This paper proposes TraitMark, a new training-free and robust semantic post-hoc watermark that combines high detection rates with high text quality and can be detected using a theoretically grounded null hypothesis. 

---
# Sparse Vocabulary-Grounded Representations for Lexical Semantics 

**Authors**: Jader Martins Camboim de Sá, Jooyoung Lee, Marcos Da Silveira, Cedric Pruski  

**Link**: [PDF](https://arxiv.org/pdf/2612.14889)  

**Abstract**: Contextualized encoders are the standard tool for deciding whether two usages of a word share a sense, but they answer in a latent space: we learn \emph{that} two usages differ, never \emph{in what terms}. We present \textbf{LexSPLADE}, a lexical adaptation of learned sparse retrieval that represents a marked word in context as a sparse, non-negative activation over the model's own vocabulary. Across four backbones and three seeds, LexSPLADE reaches $97.6$ average precision on English MCL-WiC and $95.5$ on held-out cross-lemma pairs. 

---
# Alfa 1: Efficient Pretraining of a Small Bilingual Spanish/English Model 

**Authors**: Álvar-Ginés Legaz-Aparicio  

**Link**: [PDF](https://arxiv.org/pdf/2612.14880)  

**Abstract**: We present Alfa 1, a ~520M-parameter language model trained from scratch (own tokenizer, corpus and recipe, no pre-existing weights) with Spanish as the main language of the corpus and a Llama/Qwen-style architecture (RoPE, RMSNorm, SwiGLU, GQA). To the best of our knowledge, it is the first general-purpose model below one billion parameters, with a modern architecture and an Instruct variant, trained from scratch with Spanish as its main language. The report is written for readers who want to train their own model: each design decision (size, tokenizer, corpus mixture, progressive context window, WSD schedule) is justified by its principle and supporting data, and the defects found are documented. Training follows three stages: warmup, a WSD stable phase, and a final annealing phase in which the learning rate decays while the mixture is enriched with higher-quality sources, code, mathematical reasoning and general knowledge. The budget is 80B tokens (65B main pretraining, 15B annealing) with a final context of 8,192 tokens. The evaluation combines standard benchmarks, an in-house Spanish benchmark and an analysis of free-form generation, where Alfa 1 obtains the highest Spanish score among the evaluated models of its scale (6/10 versus 5 for Qwen2.5-0.5B and 3 for Qwen3-0.6B), second only to Salamandra-2B, a model four times larger. Alfa 1 Instruct is also evaluated on IFEval-es, MT-Bench and Spanish Bench against a control: the Qwen2.5-0.5B base fine-tuned with the same corpus and recipe. Instruction following barely changes with the base model, while reading comprehension improves with the larger pretraining budget; with a single control, this separation is indicative only. Training ran on a single consumer GPU; the model fits on embedded boards such as the Raspberry Pi and is meant as a base for autonomous systems and collaborative robotics that interpret instructions in Spanish. 

---
# What and How: A Content-Style Dual-View Framework for Machine-Revised Text Detection 

**Authors**: Zhe Luo, Di Wu, Xuezheng Liu, Chunyu Guo, Guocong Quan  

**Link**: [PDF](https://arxiv.org/pdf/2612.14875)  

**Abstract**: The widespread adoption of large language models (LLM) has led to a proliferation of machine-revised text-such as polished, expanded, or rewritten text-across diverse domains, posing serious threats to information integrity and credibility. In response, a variety of detection methods have been developed to differentiate between human-written text (HWT) and machine-revised text (MRT). However, most existing methods predominantly rely on likelihood- or distribution-based statistical features to capture LLM fingerprints, resulting in detectors that are overly sensitive to surface vocabulary preferences and fluency patterns. Consequently, these models often degrade substantially under distribution shifts, particularly when transferred to new domains or tasks. To address this issue, we design a novel Content-Style Dual-view Framework (CSDF) that jointly leverages Content ("what is written") and Style ("how it is written"), enabling more accurate detection across diverse domains and tasks. The two views are naturally complementary: the content view extracts semantic features from the representation space, while the style view captures generation preferences from the distribution space. Specifically, (1) in the content view, we propose Hierarchical Content Modeling (HCM) and Content Preference Perception (CPP) to capture multi-granularity content features and characterize differences between HWT and MRT; (2) in the style view, we introduce Style Preference Learning (SPL) to capture style patterns from both HWT and MRT, which are then combined with content features to enable robust detection. We conduct experiments across four domains, eight model families, and four types of machine-operated texts. Using only 500 sample pairs and less than 10 minutes of training, CSDF achieves an average absolute improvement of 17.93 percentage points on texts modified by mainstream closed-source models. 

---
# Beyond the Cookie Theft: Topic Modelling for Stimulus-Agnostic CIU Derivation in Picture Description Tasks 

**Authors**: Fritz Peters, Madhurananda Pahar, Dorota Braun, Caitlin Illingworth, Daniel Blackburn, Heidi Christensen  

**Link**: [PDF](https://arxiv.org/pdf/2612.14867)  

**Abstract**: Early detection of dementia is constrained by limited healthcare resources. Speech analysis from picture description tasks offers a non-invasive, scalable tool for detecting cognitive decline. However, the widely used Cookie Theft stimulus is limited by cultural bias and its reliance on manually curated Content Information Units (CIUs), which are labour-intensive to compile for new pictures. We therefore propose a stimulus-agnostic approach that derives candidate CIUs from a large corpus of normative data using topic modelling. The resulting models are used to extract CIU sequences and construct graphs representing the spatio-semantic structure of participants' descriptions. We show that the resulting graph features reproduce the diagnostic group differences obtained with an established CIU list for the Cookie Theft picture, and generalise to an alternative, more complex stimulus. These results support a stimulus-agnostic method for analysing picture description tasks, facilitating the use of more inclusive stimuli. 

---
# Linguistic Competence as Knowledge of Paradigms: Pattern-Structured Evaluation of LLMs 

**Authors**: Chunyang Jiang, Paola Merlo  

**Link**: [PDF](https://arxiv.org/pdf/2612.14835)  

**Abstract**: Evaluation of linguistic competence in large language models often relies on binary acceptability judgments over minimal pairs, a single-bit piece of information that compresses behaviour and hides structure. We extend intrinsic evaluation with paradigm-based, pattern-structured tasks. Across 67 phenomena, pattern-based tasks separate models in 88% of cases, where minimal-pair accuracy saturates. An analysis of the error profiles shows multi-facetted, phenomenon-specific mixtures of failures and distinguishes models by how they fail, not only by how often. Also, few-shot learning produces uneven improvements across pattern categories and evaluation protocol. Our findings indicate that assessing linguistic competence in large language models cannot be summarised by a single judgment, even if referring to a single linguistic phenomenon, but is more richly described by a profile across pattern structure, error type, and task-solving protocols. 

---
# Towards Training Compact Encoders on Large Language Model Annotated Labels to Check Disclosures in Financial Reports 

**Authors**: Max Hahnbück, Tobias Deußer, Cong Zhao, Christian Bauckhage, Rafet Sifa  

**Link**: [PDF](https://arxiv.org/pdf/2612.14819)  

**Abstract**: When auditors review the notes to a German annual financial statement, they check each statutory disclosure duty of the Commercial Code (HGB) against the text of the report. We describe a pipeline that uses large language models (LLMs) offline, to write the list of duties and to label which report elements satisfy which duty, and then trains a compact sentence encoder that does the matching at inference time without any LLM calls. From the third book of the HGB we derive a 646-item checklist through LLM generation, validation and cross-model review. GPT-4.1 then labels 23,225 elements from 65,221 parsed Bundesanzeiger paragraphs and tables against the 101 notes-related duties, separating complete (strong) from partial (weak) matches. On this data we compare ten multilingual encoders under a common protocol. Untuned encoders do worse than a constant prediction of the five most frequent duties. TSDAE pretraining with a GPT-2 decoder raises every encoder above that baseline, and supervised contrastive training with two or three retrieved hard negatives brings Sensitivity@5 to 0.98--0.99. Synthetic paragraphs generated from the duty combinations seen in real data trail real data by 0.053 on average when weak labels are included, but by only 0.015 when training and evaluation use strong labels 

---
# Direct Mixture Optimization: Your Looped Language Model is Secretly a Finite Mixture Model 

**Authors**: Ziqi Wei, Kexin Huang, Leheng Sheng, Junkang Wu, Jiancan Wu, Xiang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14712)  

**Abstract**: Looped language models offer a natural way to allocate computation across tokens: one token can exit after a few recurrent steps while another continues looping. A learned exit head implicitly defines a distribution over depths, and each depth provides its own next-token distribution; together, they define the model's next-token distribution as a finite mixture. However, the commonly used expected-CE objectives under the exit distribution can be misaligned with this mixture's negative log-likelihood. We introduce Direct Mixture Optimization (DMO), which directly minimizes this mixture's negative log-likelihood. Across 80M-parameter models trained on WikiText-103 and 135M-parameter models trained on FineWeb-Edu, DMO alone improves language-modeling and downstream benchmark performance over expected-CE training with and without exit-distribution entropy regularization. DMO-trained models also exhibit more adaptive depth allocation and sometimes look ahead: after a correct next-token prediction at exit, additional loops can shift their top prediction to the second future token. Finally, we accelerate adaptive decoding through asynchronous exact KV cache completion, preserving the sampling distribution. With exit-depth KV cache reuse, models trained with DMO retain high fidelity to their generations with exact KV caches across both architectures, whereas this robustness is not consistently observed under entropy-regularized expected CE. 

---
# Vectaix C1: Compact Bilingual Chemistry Reasoning, Calibrated Verification, and Budget-Optimal Multi-Model Fusion 

**Authors**: Shuai Wu, Zhijun Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14710)  

**Abstract**: We introduce Vectaix C1, an open-weight family of compact English and Chinese chemistry reasoning models and calibrated verifiers spanning 0.75B to 8.95B parameters: Vectaix C1 Pro (8.95B), Vectaix C1 (4.21B), Vectaix C1 Lite (0.75B), the calibrated verifier Vectaix C1 Decision (4.21B), and the 1.01B from-scratch Dense Llama control Vectaix C1 Exp. Guarded by bilingual Aho-Corasick contamination auditing, Vectaix C1 executes a four-stage full-parameter pipeline: 337.98M-token Chemistry Continued Pretraining with 12% bilingual STEM replay, ChatML Hybrid-Thinking SFT on 18,008 bilingual chemistry and olympiad problems, hard-mined verifiable GRPO across 21 deterministic quantitative chemistry generators, and post-hoc temperature-calibrated verification reaching T* = 3.4327, ECE = 0.0251, AUROC = 0.9531, and ABSTAIN F1 = 1.0000.
Specialization compresses reasoning traces by 4.3x to 4.7x down to 324-352 mean tokens with under 0.5% truncation, enabling a five-member local committee on OpenMined ScreamingFace 0.1.19 to run in 1.47x the token budget of a single verbose 9B base call with zero extra VRAM via virtual route aliases. Across all 2,785 items of official inspect-chembench with zero failures, Vectaix C1 Fusion Adjudicator reaches 0.5867 (+10.88 pp over Qwen3.5-9B nothink, p = 1.79e-28; +48.80 pp over ChemDFM-v1.5-8B) and 69.14% on open-ended numeric items (+13.99 pp, p = 2.04e-6; oracle 0.7350). On external out-of-distribution MMLU-Pro Chemistry (1,132 ten-option items), Vectaix C1 Fusion Vote achieves 0.7420 (+7.07 pp over Pro-Solo, p = 1.66e-13; +8.30 pp over Qwen3.5-9B nothink, p = 6.00e-10; oracle 0.8772). Formulating test-time orchestration as a strictly causal two-stage MILP solved with Gurobi 14.0.0 under five-fold out-of-fold validation yields up to 2.9x compute speedup, -38.7% training-free OOD compute reduction, and 94.88% selective accuracy at 50% coverage (AURC = 0.0874). 

---
# Scaling Trajectory Evolution for Long-Horizon Search Agents 

**Authors**: Jiajie Jin, Shihong Yi, Zhuohui Sheng, Binze Hu, Yujia Chen, Xinyu Yang, Guanting Dong, Yuyang Hu, Xiaoxi Li, Senjie Jin, Tao Gui, Qi Zhang, Yutao Zhu, Zhicheng Dou  

**Link**: [PDF](https://arxiv.org/pdf/2612.14636)  

**Abstract**: Large language models increasingly act as long-horizon search agents that gather evidence and coordinate tool use over many interaction turns. Training these agents relies on high-quality interaction trajectories, commonly synthesized through rejection sampling fine-tuning (RFT). Standard RFT generates and filters complete rollouts independently, repeatedly acquiring overlapping information without reusing intermediate progress to explore alternative decisions. We propose Graph-based Rejection Sampling Fine-Tuning (G-RFT), a framework that uses cross-trajectory experience to guide selective continuation. G-RFT extracts facts from tool observations and aligns semantically equivalent information in a cross-trajectory information graph while preserving each trajectory's complete interaction history. It then uses advantage-weighted action entropy to prioritize continuation points where subsequent actions differ in both semantics and observed returns. These returns account for answer correctness and the acquisition of relevant information beyond the retained prefix. From each selected point, G-RFT retains the parent prefix, generates a new suffix, and updates the graph to guide further exploration. Even trajectories with incorrect final answers contribute evidence for later selection. Synthesis uses a frozen generator without access to token probabilities, and filtered demonstrations are used for supervised fine-tuning. Across five search benchmarks, G-RFT raises average scores over RFT from 25.38 to 27.42 on Qwen3-8B and from 36.06 to 38.65 on Qwen3-14B, also outperforming RFT+ with LLM-based trajectory selection. At comparable synthesis cost, G-RFT produces approximately 1.9 times as many correct new trajectories as independent sampling. Further scaling analyses show continued gains in downstream performance and trajectory quality as the synthesis budget increases. 

---
# Multi-Granular Tree Memory: Preserving Temporal Locality for Long-Term Conversational Agents 

**Authors**: Qixuan Sun, Yue Que, Bowei He, Li Yifei, Wenchang Situ, Dihang Yang, Qinglong Yang, Jin Guo, Chen Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.14626)  

**Abstract**: Long-term memory is essential for agents operating across extended interactions. Recent systems increasingly implement this capability through elaborate architectures, including graphs, hierarchies, operating-system abstractions, and multi-agent controllers. However, many still construct memory by extracting atomic records from individual turns or overlapping windows and reconnecting them afterward. This atomize-then-reconnect workflow creates two problems. First, reliable extraction often requires surrounding dialogue, so the same context is repeatedly supplied across generative writes, increasing construction cost. Second, separately writing facts extracted from the same local event within a complex memory architecture can scatter atomic evidence across different memories, discarding natural temporal locality without ensuring accurate reconnection. To jointly address both problems, we introduce Multi-Granular Tree Memory (MGTM), a simple two-level architecture built around temporal locality. MGTM partitions the interaction stream into disjoint adjacent write units. Each unit is processed once to produce a parent summary and its atomic child facts. At query time, a summary hit contributes all child facts to the candidate pool, while dense and BM25 retrieval supplies cross-unit evidence. This design reduces write cost while exploiting temporal locality. Across three benchmarks spanning textual and visual memory, MGTM achieves leading LLM-judge scores using at most 22.3% of the write-stage generative tokens of many comparably accurate memory baselines, showing that efficient long-term memory need not require complex global structures. 

---
# Content-Stratified Evaluation of Adapted Neural-Codec TTS for Health Communication in Low Resource Languages 

**Authors**: AbdulQahhar Abimbola Okenla, Thanni Adewuyi, Jeremiah Moyondafoluwa Adepoju, Sandra Chioma Oko-Oba, Azeemat Bayero, Lily Aimas-Love, Ekene Achebe, Abiodun Adereni  

**Link**: [PDF](https://arxiv.org/pdf/2612.14602)  

**Abstract**: We evaluate adapted OuteTTS and Qwen3-TTS for health communication in Hausa, Yoruba, Igbo, and Nigerian Pidgin. The study combines 525 blinded four-outcome pair judgments with 327 individual reviews of 200 content-stratified outputs. OuteTTS led decisive preferences in every language, yet Yoruba listeners judged 35/100 pairs both bad despite choosing OuteTTS in 64/65 decisive comparisons. The stress test identified message concerns in 20/32 date/number outputs and 6/8 clinic-record outputs; reviewer notes documented omissions and unclear clinical terms. Matched Nigerian Pidgin reviews favored OuteTTS naturalness by 0.74 points, while Igbo medical-term ratings favored Qwen3-TTS (3.73 versus 3.18). An exploratory 100-pair recognition check found lower exact recovery for Igbo OuteTTS, with its non-exact responses recorded as uncertainty by one listener. The findings locate content-specific strengths and failures of these adapted systems and show why pair acceptability and targeted fidelity deserve separate reporting. 

---
# Exact Request Reuse for Regression Testing in Retrieval-Augmented Generation 

**Authors**: Umesh Tharuka Malaviarachchi  

**Link**: [PDF](https://arxiv.org/pdf/2612.14597)  

**Abstract**: A document update can make a previously correct answer obsolete even when a retrieval-augmented generation (RAG) system sends the generator exactly the same request. We evaluate a retesting procedure that rebuilds the post-update request, reuses the previous output when the full request matches, and scores every output against its current reference. For a deterministic decoder, this procedure reproduces the outputs and regression decisions of a full rerun. A replay of six Go, pandas, and CPython release transitions saved 81 of 172 post-update generations (47.1%) and recovered all 11 archived regressions. A fresh, uncached evaluation on 64 HoH questions and two generators found 12 exact matches among 128 four-passage requests (9.4%). Reuse preserved all 29 observed regressions. Reducing the HoH context to one passage raised eligibility to 66 of 128 requests. The change lowered Qwen accuracy by 7.81 percentage points and raised SmolLM2 accuracy by 25.00 points. Exact reuse can therefore reduce the generation cost of a full retest, with savings that depend on the workload and the retrieval configuration. 

---
# ReDefiNER: Rule-Defined Named Entity Recognition 

**Authors**: Cibe Hariharan Kumaresan, Sethuraman T A  

**Link**: [PDF](https://arxiv.org/pdf/2612.14592)  

**Abstract**: In real-world entity extraction, the entity types, the span boundaries and the way overlapping types are resolved differ from one application to another, and they keep changing as the requirements change. In this work, we present ReDefiNER, a 0.8B-parameter non-generative model which extracts and labels exact character spans as per a plain-English rulebook consisting of entity types with one-line descriptions, numbered rules, precedence rules and exclusions. A Qwen3.5-0.8B backbone encodes the rulebook once, with a marker after the section of each type, and its states are reused for all subsequent texts. Each input text is given twice, so that under causal attention the second copy has seen the complete text; a span head scores all spans of up to 16 tokens in this copy, and a label head matches every span with the marker states. The rulebook can be edited at inference time without changing the weights, though how well a rule is followed depends on the rule. With GoLLIE's guidelines converted into rulebooks, ReDefiNER obtains an unweighted mean F1 of 59.8 over GoLLIE's 13 NER datasets, as against 58.1 reported for GoLLIE 34B. Since the test scores of the seven CrossNER and MIT sets were used while selecting the released checkpoint, we also report the other six sets separately, where ReDefiNER gets 48.0 as against 55.7. With rulebooks revised on development data, the 13-set mean goes up to 67.9 with the same weights. Rules which go against common entity-type associations, for example "only revenue amounts, not every amount", often failed in our experiments. The weights, code and all rulebooks used in this paper are released under Apache-2.0. 

---
# ALEX: Adaptive Legal RAG via Complexity-Aware Routing and Coherence-Driven Evidence Optimization 

**Authors**: Shiyuan Liu, Ao Sun, Beibei Hu, Xiaoyang Wang, Ying Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14550)  

**Abstract**: Legal retrieval-augmented generation (RAG) has become an effective paradigm for answering domain-grounded legal questions. However, existing legal RAG systems remain limited in two aspects: (i) reasoning follows a query-agnostic workflow, which results in mismatched reasoning depth and degrades the accuracy--efficiency trade-off; and (ii) retrieval selects top-k passages by query--passage relevance without enforcing set-level coherence, so incoherent evidence can overwhelm and mislead downstream legal reasoning. To address these limitations, we propose ALEX, an Adaptive Legal EXecutor framework that unifies complexity-aware workflow routing with coherence-driven evidence optimization. ALEX includes (1) a complexity classifier that assigns questions to three complexity levels via multi-metric assessment and confidence-driven pseudo-labeling, (2) a dynamic routing mechanism that directs queries to specialized reasoning workflows based on predicted complexity, and (3) a coherence-driven evidence optimization module that evaluates set-level quality beyond relevance and transforms fragmented evidence into a structured reasoning chain via targeted supplementation and pruning. On two legal RAG benchmarks, ALEX outperforms the best baseline by 8.95 and 5.49 percentage points in accuracy and by 8.97 and 7.67 percentage points in weighted F1, respectively. 

---
# AfricanHealth Lingual: A 546-Hour Parallel Scripted Maternal and Child Health Speech Corpus for Four Nigerian Languages 

**Authors**: Thanni Adewuyi, Lily Aimas-Love, Samuel Omolaiye, Abdulquddus Ajibade, Oluwasegun Oguntuase, Eniola Benson, Ruth Ijeoma, Ifeoma Nwabueze, Oluwafunke Akinbuwa, Oluwamayowa Owoo, Sandra Oko-oba, Ekene Achebe, Sylvia Essessien, Jeremiah Adepoju, AbdulQahhar Okenla, Chibike Aniagor, Nicholas Bature, Princess Emmanuella Anyanwu, Abiodun Adereni  

**Link**: [PDF](https://arxiv.org/pdf/2612.14539)  

**Abstract**: We introduce AfricanHealth Lingual, a parallel scripted speech corpus for maternal health, child health, and vaccination communication in four Nigerian languages: Yoruba, Hausa, Igbo, and Nigerian Pidgin. The corpus comprises 200,000 utterances totaling 546.59 hours of 16 kHz mono speech from 233 speakers, balanced at 50,000 utterances per language (~4.36 million whitespace-delimited tokens). De-identified English healthcare texts from clinical question banks, maternal-health guidelines, medical literature, electronic medical records, and chatbot conversations were clinically reviewed by 13 contracted female physicians and an internal physician team over ten working days (140,085 candidates; 106,637 approved prompts). All four language teams followed a unified four-stage platform workflow (native translation, translation validation, speech recording, and recording validation), preserving native orthography and diacritic tone marks while linking every recording to its English prompt. Deterministic audio auditing and parallel-first selection yield 49,980 four-language recording groups spanning 48,545 distinct English sentences. We establish matched-size speaker-disjoint ASR benchmarks by fine-tuning Whisper-small (244M) and XLS-R-300M (300M) separately per language under identical splits and diacritic-preserving NFC scoring. Full-test WER ranges from 10.75% to 13.98% on Yoruba, Hausa, and Nigerian Pidgin, and 40.27% to 40.68% on Igbo (CER 3.75%-13.34%). Across all four languages, XLS-R achieves 11.2%-24.2% lower CER and 13-32x faster greedy decoding than Whisper, whereas Whisper attains lower WER on Yoruba and Nigerian Pidgin. Restricting evaluation to strictly unseen scripts shifts WER by less than 0.9 percentage points across all eight models. 

---
# FINCH 2.0: Knowing When Not to Answer in Conversational Financial Text-to-SQL 

**Authors**: Avinash Kumar Singh, Shikhar Dave. Bhaskarjit Sarmah, Stefano Pasquali  

**Link**: [PDF](https://arxiv.org/pdf/2612.14463)  

**Abstract**: Large language models perform well on single-turn text-to-SQL but degrade on multi-turn, ambiguous, or analytically complex questions. Existing benchmarks test these capabilities separately, and none combines a per-turn decision to answer, ask for clarification, or refuse with compound queries and adversarial variants of the same turns. We address this gap in finance. A seeded planner fixes each conversation's structure over 43 protocols in six series before an LLM writes any text, yielding FINCH 2.0: 16 databases in 7 financial verticals, with 469 tables, 3,674 columns, 13,024 conversations, and 176,860 turns, of which 158,118 are answerable question-SQL pairs. Automated checks validate every turn, and seven domain experts rate 86.0% of 1,287 sampled turns fully correct (95.7% in the test split). On a 2,400-conversation test split, three open-weight models refuse unanswerable questions reliably (recall 89.5-95.3%) but ask on only 34.9-57.7% of turns that need clarification; all fall below the 94.0% Action Accuracy of always answering; on turns a text-only classifier misjudges, ASK recall drops to 20.1-48.8%. SQL quality falls from 0.53-0.57 on easy queries to 0.28-0.33 on hard ones. 

---
# CTC-Based Token-to-Frame Knowledge Distillation for End-to-End Speech Translation 

**Authors**: Jianan Chen, Chenhui Chu, Tatsuya Kawahara  

**Link**: [PDF](https://arxiv.org/pdf/2612.14442)  

**Abstract**: End-to-End Speech Translation (ST) relies on speech encoders to capture semantic information for target-language generation. Although pre-trained speech encoders provide strong acoustic representations, they often contain less semantic knowledge than text encoders trained on large-scale text data. Knowledge Distillation (KD) from text encoders offers a promising approach to transfer such knowledge to speech encoders. However, existing methods mainly rely on the sequence-level representations and discard token-level semantic features due to the lack of fine-grained alignment between speech frames and text tokens. In this work, we propose a CTC-based token-to-frame cross-modal KD framework for ST. We use alignment probabilities derived from Connectionist Temporal Classification (CTC) to align text tokens with speech frames. We then introduce a frame-level KD objective for fine-grained semantic knowledge transfer and further combine it with the conventional sequence-level objective. Experiments on Libri-Trans, CoVoST2, and MuST-C show better performance than conventional sequence-level KD. 

---
# ProofKV: Compiling Complete Evidence Chains into Reusable KV Memory for Structured-Evidence QA 

**Authors**: Xingjian Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14415)  

**Abstract**: KV-cache eviction and prompt compression decide what a long-context model keeps by scoring tokens, chunks, or heads one at a time. Multi-hop questions break that assumption: the answer needs every link of an evidence chain. On MuSiQue, SnapKV keeps 90.5% of gold-evidence tokens across its caches yet answers at 14.3 F1: no cache holds a complete chain. ProofKV reads a document once into a reusable evidence index, composes evidence chains for each question with a small scorer, and prefills the decoder only over the chains that fit a KV-byte budget. On a held-out MuSiQue test (n=500), 46.0% of questions keep a complete gold chain at 512 tokens, against 27.0% when the same scorer ranks spans independently. On five structured-evidence QA tasks with two decoders and exact 128/256/512-token caps, ProofKV is the best compact method in every cell: +13.32 F1 over same-scorer independent ranking and +19.33 over LLMLingua-2 at identical token counts; the gains hold on a 14B decoder. Removing one link at equal bytes costs 10.6-15.6 F1 across MuSiQue, HotpotQA, and 2WikiMultiHopQA. Reusing the index across queries makes end-to-end serving 1.16-1.84x faster than full context. 

---
# Depiction Is Not Understanding: Diagnostic Evaluation of Idiom Image Generation with the IRIS Framework 

**Authors**: Zhuochen Liu, Sarmistha Das, Yao Wang, Kaipeng Li, Jiankang Chen, Sriparna Saha, Hai-Tao Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14410)  

**Abstract**: Images generated for unfamiliar idioms may depict their literal content while providing little evidence for recovering the intended figurative meaning. This creates a measurement-target mismatch: generic image--text metrics may reward literal correspondence without evaluating intended-meaning recovery. We introduce IRIS (Idiom Recovery through Interpretable Semantic Evaluation), an interpretable framework that separates figurative evidence from literal depiction, gates literal evidence by text-only decomposability, and incorporates evaluative-polarity compatibility. Its primary scalar, $D_{\mathrm{fig}}$, summarizes performance when one score is needed. We also construct MIRAGE, a multilingual resource of English, Japanese, and Chinese idioms and images from six text-to-image generators. Using a frozen Qwen3.5-4B evaluator, we assess IRIS in two score-blind English studies. In a definition-provided rating study, $D_{\mathrm{fig}}$ achieves Kendall's $\tau_b=.493$ with human ratings of figurative evidence, versus $.383$ for the best-performing generic metric. In a definition-withheld five-choice study, IRIS attains the highest agreement with signed confidence-weighted meaning recovery among all automatic comparators. Applying the same frozen evaluator to MIRAGE yields diagnostic profiles across generators and prompting conditions. IRIS grounds automatic idiom-image evaluation in explicit human measurement targets, supporting transparent assessment of systems that communicate figurative meaning in applications such as language learning and cross-cultural communication. 

---
# Can Language Models Learn When to Draw Scalar Implicatures? 

**Authors**: Yuhe Hu, Haoran Liu, Junwei He, Jiaming Li, Yipeng Yu, Zhuoxuan Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14399)  

**Abstract**: Recent work trains language models to draw pragmatic inferences, such as reading "some" as "not all", and reports that they draw them more often. We test whether training also teaches models when such an inference is not warranted. We study scalar implicature, whose interpretation depends on the speaker's knowledge, and build a contrast set in which the utterance stays fixed and only the speaker's knowledge changes. We fine-tune four models (Qwen3 1.7B, 4B and 8B and OLMo-2 7B) under up to six training conditions, including counterfactual rationales and minimal pairs with matched controls, and test them on transfer sets that remove the surface cues of the training data. We find that balanced and counterfactual training make every model selective on held-out scenarios, but this selectivity does not generalize reliably when access cues change. When the access description mentions a second set of objects, mean selectivity falls below 30% in every condition, and when access is described without numbers, the rate of unwarranted inferences ranges from 0 to 89% across random seeds of the same condition. At 4B, models trained on minimal pairs are 100% selective on held-out items when the item's own pair is in view but 30 +/- 25% when the same items appear alone. Rationale effects vary across models and are unstable across runs. Near-ceiling held-out selectivity coexists with 13% mean selectivity on the second-set transfer. Evaluating pragmatic training therefore needs cue-removing transfer sets and seed-level reporting. 

---
# AuthorityKV: Preventing Authority Reversals in KV-Cache Compression 

**Authors**: Xingjian Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14376)  

**Abstract**: KV-cache compression keeps the prompt tokens a scorer finds most recent or most salient and evicts the rest. But a prompt is not a flat list of tokens: system and developer instructions must override conflicting text from users, tools, and retrieved documents. We show that compression can silently break this order. In a compression-induced authority reversal, a model that follows the governing instruction with its full cache follows the conflicting, lower-authority instruction once the cache is compressed. Across three instruction-tuned models, three widely used compressors reverse 2,055 of 7,200 decisions that the uncompressed models get right. AuthorityKV is a training-free rule that plugs into any score-based compressor at an unchanged budget: protected spans are kept first, demoted spans are evicted first, and the original scorer ranks everything in between. With only the chat roles and source provenance an orchestrator already holds, it removes 91% of the reversals; with a sentence-level injection detector and no annotation, 97%; with annotated span boundaries, all of them. The same rule raises system-prompt compliance on System-IFEval and stops injected instructions on LongBench while keeping the answer in the cache. Results hold on a 14B model and under two tie-breaking rules. 

---
# Emotion Activation Steering Across Languages: Shared Geometry, Coherence, Transfer and Side Effects 

**Authors**: Md Mubtasim Ahasan, Akm Moshiur Rahman Mazumder, Sami Rashid, Syed Mohaiminul Hoque, A K M Mahbubur Rahman, Amin Ahsan Ali  

**Link**: [PDF](https://arxiv.org/pdf/2612.14333)  

**Abstract**: Large language models represent emotions as linear directions that identify emotions in text and steer generation. Steering activations along these directions controls the emotional tone of model responses, but has been tested mainly in English. Emotion representations are shared across languages, yet whether this shared structure enables cross-lingual steering remains untested, particularly for low-resource languages. We investigate this question across five open-weight models, extracting vectors for 20 emotions from stories written natively in English, Spanish, Chinese, Hindi, Bangla and Swahili. Emotion steering transfers across all tested language pairs without changing the output language: non-native vectors achieve 61-131% of the native steering effect, with English vectors matching or outperforming native vectors on Bangla, Hindi and Swahili text. This transfer accompanies a shared emotion geometry that tracks steering behaviour beyond general semantic alignment. The low-resource languages Bangla and Swahili nevertheless exhibit weaker directional coherence, and Bangla text responds less to steering, a limitation that cross-lingual transfer alone does not overcome. Fine-tuning a model on Bangla emotional stories strengthens both coherence and steering, whereas matched fine-tuning without emotional content does not. At the steering strengths used, emotion vectors preserve knowledge, answer quality and sycophancy, cost little beyond a random push of the same size, and keep refusal intact when combined with a small refusal component. Emotion steering thus transfers across languages, and its strength depends on how well each language is represented. 

---
# Easy to Reconstruct, Hard to Generate: Measuring the Writability of Speech Generation Targets 

**Authors**: Jie Jin, Ziyin Ma, Min Yin, Jinyu Chen, Haigang Song, Zhaoyi Zhang, Shude Yang, Yu Yao  

**Link**: [PDF](https://arxiv.org/pdf/2612.14317)  

**Abstract**: Speech generators are usually built on representations chosen for how faithfully they reconstruct audio: acoustic codec tokens or semantic speech tokens. We argue for a second criterion: how close a generator trained under a fixed budget gets to the representation's own reconstruction reference, which we call writability. We train the same 350M autoregressive talker, with the same data, architecture, steps and audio exposure, to write ten targets. With reconstruction references within 0.4 CER points, the writability gap on long Chinese and English replies is +0.4-0.8 points for the audio encoder space of a speech LLM (before or after its projector), +1.9 for semantic S3 tokens at a matching frame rate, and +2.9 for codec tokens, across two training seeds. Discreteness accounts for a large part of the codec's gap: regressing the continuous latent of the same codec, rendered by the same decoder, lowers it to +0.9-1.2, though independent recognisers still place it behind the encoder spaces. Continuity is not sufficient either: off-the-shelf Whisper features are as hard as semantic tokens (+2.2), whereas two encoders initialised from the same Whisper model and then trained inside audio LLMs, Qwen2-Audio and Kimi-Audio, are as easy to write as ours (+0.4 and +0.8). Fine-tuning Whisper on in-domain transcription roughly halves its gap whether it is read by its own decoder (+1.0) or by an LLM (+0.7); the difference between readers is within run-to-run variation. On short read sentences only the token targets stay clearly behind, and in a listening test the codec path is rated least natural. We then describe a full-duplex system that speaks in a speech LLM's own audio-input embedding: a 350M talker writes it (2.6% CER), a streaming decoder renders it with a prompted voice, the same frozen LLM reads its own output without re-encoding audio, and first audio arrives in 0.24 s on one H100. 

---
# Larynx segmentation in mid-sagittal speech production real-time MRI 

**Authors**: Yubin Zhang, Xuan Shi, Kevin Huang, Prakash Kumar, Kevin Lee, Louis Goldstein, Krishna Nayak, Shrikanth Narayanan  

**Link**: [PDF](https://arxiv.org/pdf/2612.14291)  

**Abstract**: The spatiotemporal dynamics and coordination of laryngeal movements remain incompletely characterized. This study introduces a larynx segmentation and analysis pipeline for mid-sagittal speech production real-time MRI using Mask2Former, combining supervised learning with semi-supervised refinement. Our results suggest sufficient segmentation performance with 33-79 annotations per participant (25-60% of 794 training samples / 6 participants) using a 5% marginal gain threshold. Additional annotations beyond this yield diminishing returns. Semi-supervised learning achieves modest improvements but sometimes degrades performance and cannot reach the fully supervised upper bound. Results from a sample phonetic study on Mandarin tones demonstrate the capability of mid-sagittal speech production real-time MRI to capture spatiotemporal laryngeal dynamics, including both intrinsic and extrinsic pitch control and laryngeal constriction mechanisms. The proposed pipeline opens new avenues for studying laryngeal behaviors in linguistic contrasts such as voicing, tone, and phonation types using real-time MRI. Code repository: this https URL. 

---
# AtFree: Evidence Selection Before Prefill for Long-Context LLM Inference 

**Authors**: Quan Li, Qimei Cui, Xinchen Lyu, Guoshun Nan, Xiaofeng Tao, Xinchen Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14279)  

**Abstract**: Long-context large language models (LLMs) are increasingly used to interact with large document collections, including reports, research papers, and retrieved documents. Yet before generating the first token, a decoder-only LLM must process the full prompt during prefill, making long inputs slow and costly. Existing input-side selectors often score long-context chunks independently despite sparse and dispersed evidence, while key--value (KV) cache pruning operates on target-model states that become available only after the corresponding tokens have been processed. We introduce AtFree, an attention-free input-side selector: it removes low-utility context before prefill without using target-model attention signals, hidden states, or KV-cache contents. The unmodified LLM then processes the retained context with native attention. AtFree first forms a high-recall chunk pool and then composes complementary spans under the remaining budget using a state-dependent ranker trained on evidence-derived oracle preferences. Its offline-trained rankers can be deployed efficiently on CPU servers and reused across model families. Under the shared quality-constrained sweep and a fixed target-model context limit, AtFree is empirically feasible under a 95\% score-retention criterion relative to Full Prompt in all 17 backbone--dataset pairs and records the largest observed end-to-end time-to-first-token (TTFT) speedup in 15. A disjoint Qwen3-8B calibration/evaluation split reproduces the same task-level pattern, and controlled ablations favor the complete composition policy over Stage 1-only and maximal marginal relevance (MMR)-based selection. Cross-task results suggest that achievable compression depends on evidence locality as well as context length, motivating policies that adapt to each input's evidence structure. 

---
# BadCarrier: Exploiting GraphRAG Retrieval Interfaces for Prompt Injection 

**Authors**: Xinlong Xu, Leiming Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.14246)  

**Abstract**: Graph Retrieval-Augmented Generation (GraphRAG) can expose source text that was not itself ranked for query relevance. Prior attacks on conventional RAG target passage retrieval or answer generation, while attacks on GraphRAG typically target graph knowledge or reasoning. By formalizing GraphRAG retrieval as query-to-graph mapping, graph propagation, and graph-to-text projection, we identify a structural prompt-delivery vulnerability: the graph object that earns retrieval relevance need not be the text exposed to the large language model (LLM). The vulnerability allows query-aligned entries extracted from a routing block to gain graph access and propagate relevance, while projection returns their shared prompt-bearing document to the answer generator. To exploit this vulnerability, we design BadCarrier, a query-aware black-box document-injection attack that co-locates a query-aligned routing block and a prompt block in one document. Across Microsoft GraphRAG, HippoRAG 2, and PropRAG on HotpotQA and 2WikiMultiHopQA, BadCarrier elicits a harmless marker from GPT-4o-mini in 52.1-92.9% of answers, exceeding the strongest baseline by 3.8-45.8 percentage points. Against the graph-aware baseline, it gains 47.9-68.0 points while using 79.1-79.8% fewer words. Controlled ablations link graph entry, relevance transfer, and prompt exposure to distinct retrieval interfaces. 

---
# From Coupling to Adaptation: Proxy Guided Test-Time Decoding for Masked Diffusion Language Models 

**Authors**: Devichand Budagam, Chaitanya Manem, Pratik Prabhanjan Brahma, Emad Barsoum, Bishal Santra, Manish Gupta, Pawan Goyal  

**Link**: [PDF](https://arxiv.org/pdf/2612.14222)  

**Abstract**: Masked Diffusion Language Models (MDLMs) generate text by unmasking several tokens per step, so their output quality depends on the unmasking scheduler, which decides which positions to reveal at each step. Schedulers are usually evaluated in isolation, hiding how they interact with models, tasks, and step budgets. Across 6 schedulers, 3 MDLMs, 4 tasks, and 3 budgets, we find that scheduler rankings are unstable: a scheduler that is best in one configuration can be near-worst in another. To explain this, we decompose generation error into a prediction error, from how the model fills the revealed positions, and a selection error, from which positions are revealed together, and introduce observable proxies for each. On a synthetic grammar with exact errors, the proxies recover the true scheduler ranking, and on real tasks they track evaluation scores. History-matched interventions show that model--scheduler interactions act mainly through position selection: when the scheduler lets the model choose positions, models differ more in what they select than in how they predict, and score differences follow how much their selections overlap. Finally, since the proxies are observable early in decoding, they can guide decoding at test time: choosing a scheduler per input after a few steps recovers 69--85\% of the best scheduler's gain over a random choice while saving 58--64\% of the compute of running every scheduler, and choosing among sampled trajectories exceeds deterministic decoding by up to 6.8 points where sampling is cheap. 

---
# Preserving Task Principles in Recursive Self-Play 

**Authors**: Runsheng Yu, Shuxin Zhuang, Zhuoyang Song, Yanchen Deng, Tao Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.14114)  

**Abstract**: Task-generating recursive self-play enables language models to improve through iterative task generation and learning. However, its learning objective primarily focuses on performance over evolving curricula, without explicitly accounting for continued adherence to the principles governing valid reasoning and behavior. Models can improve overall task performance while becoming less reliable at following task principles they previously followed, a phenomenon we call principle forgetting. We operationalize adherence to these principles as Constraint Fidelity, covering Protocol, Grounding, and Representation. We propose Retention-Guided Self-Play (RGSP), a framework in which a Questioner generates reference tasks, a verification step validates candidate task-response pairs, and only tasks solvable by the current Solver are admitted into a dynamically refreshed reference bank. RGSP combines reference negative log-likelihood (NLL) with gradient projection to constrain learning updates that conflict with retained references. We evaluate RGSP on API-Bank, ZebraLogic, MATH, and DeepMath using Qwen and Gemma models. Results show improvements over Skill Self-Play across the evaluated domains. RGSP gains 4.61 percentage points on Qwen API-Bank and improves call-stage protocol adherence on BFCL. These findings highlight the importance of accounting for principle adherence alongside capability acquisition in recursive self-improvement. 

---
# Instruction Distillation for Startup Pitch Ranking: LLMs as a Scalable First-Pass Filter 

**Authors**: Mikhail L. Arbuzov, Lee Mosbacker  

**Link**: [PDF](https://arxiv.org/pdf/2612.14092)  

**Abstract**: Expert committees are the bottleneck of early-stage venture screening, and a large language model (LLM) can relieve them as a first-pass filter only if it judges pitches as the committee does. Nobody can tell it how. Even where a rubric is written down, experts judge by criteria and scales of their own, which they hold implicitly. We show that an LLM can distill these implicit criteria and scales from the committee's raw reviews, and that a small sample is enough. The LLM reads the reviews beside the pitches they judge and writes down the criteria the reviews share and what each score means, with no expert asked to state either; we call this instruction distillation. At one venture fund, an LLM distilled the reviews of just thirty-five one-minute pitches into four criteria on a single page. Two LLMs instructed with that page ranked the same pitches in line with the committee: their agreement at the top of the list scored 0.92 out of 1, where a random order scores 0.63. The fund then put the page into production, where an LLM reading pitches ahead of the experts held back nearly half of the 110 it read. A filter this simple costs a few cents per pitch, and with it the same experts can screen almost twice as many startups. 

---
# Mapping Retailer Assortments onto Aid Categories: Multilingual Product Categorisation on the CPU for Cash and Voucher Assistance 

**Authors**: Mark Nowak  

**Link**: [PDF](https://arxiv.org/pdf/2612.14018)  

**Abstract**: Restricted cash and voucher assistance delivered through retailers requires every item of each retailer's assortment to be mapped onto the programme's goods categories, repeatedly, at tens of thousands of items per retailer. Titles are multilingual and noisy, category lists differ between programmes, no labelled data exist in the target lists, and deployment is limited to CPU servers. We present catsort, a 118-million-parameter multilingual bi-encoder that scores titles against centred prototypes of textual category cards with a hubness correction, so a new catalogue needs one encoding pass and no retraining. It was trained on one million titles in 126 languages, labelled for GS1 GPC, UNSPSC, ISO 18245 merchant category codes and the Google Product Taxonomy by open-weight language-model judges. On 2,002-item gold sets it reaches accuracy@1 of 0.37, 0.34 and 0.34 for GPC, UNSPSC and MCC, and 0.32 on merchant Google labels; accuracy@5 is 0.50 to 0.64, and the quarter of answers with the largest margin reaches 0.53 to 0.68. Hubness correction raised zero-shot accuracy from 0.150 to 0.221, hard negatives gained nine times what 4.7 times more machine-translated data gained, filtering suspect labels hurt while correcting them helped, and rerankers lost 5.5 to 6.6 points under label noise. The 118 MB INT8 model runs at 60 to 120 titles per second per CPU core; we show how dynamic quantisation makes embeddings depend on batch composition and processor architecture, and how to contain both. Labels and gold sets come from language models; accuracy on an aid goods taxonomy is not yet measured. 

---
# Improving the Improver: Does Recursive Harness Improvement Emerge in Web Search Agents? 

**Authors**: Yi Lu, Jinglan Yang, Yuyi Ao  

**Link**: [PDF](https://arxiv.org/pdf/2612.14010)  

**Abstract**: Recent advances in automatic harness optimization have enabled agents to improve not only their task-solving harnesses but also the mechanisms that improve them. However, whether autonomous evolution can achieve Recursive Harness Improvement (RHI), where each generation becomes a better harness improver than its predecessor, remains unclear. We investigate this question in web search agents. We develop an autonomous creator-executor co-evolution framework in which both roles share a fixed base model, and introduce a generation-wise evaluation protocol that measures each creator's harness-improving capability under identical conditions. Experiments across three web search benchmarks and three base models show that evolved creators can surpass the initial creator, but their gains fluctuate across generations rather than accumulating, a difference that first-versus-last comparisons overlook. Co-evolution yields executors that retrieve evidence more precisely than fixed-creator optimization, yet whether continued creator evolution helps is task-dependent, and executor gains do not accelerate. Trajectory analysis further shows that effective creators build compact, measurement-centred harnesses but attribute edits only within individual rounds. These findings suggest that autonomous evolution of web search agents remains far from reliably achieving RHI. 

---
# Who Said That? Identity and Intent in Coding-Agent Handoffs 

**Authors**: Shayell Aharon Salomon, Noam Israel  

**Link**: [PDF](https://arxiv.org/pdf/2612.13980)  

**Abstract**: The critical moment in a coding-agent handoff comes after delivery: when the receiving agent decides what a message means and acts on it. Two background agents in our traces shared the name Alice. The second tried to message the first, received its own message, and reported that the first had replied. The send succeeded; the exchange it described never happened. We examined 12 Claude Code cases, following each message from the moment it was delivered to how agents interpreted it, what actions were approved, and what ultimately happened. In one case, a lead mistook a smoke-test completion report for a reply to a different question. In another, a command ran in an older session's workspace, but the reply did not say where it ran. A Manual lead spawned an Auto teammate that completed a write without a user approval prompt. In another case, a teammate in Plan mode wrote to a file and later refused further edits. Other handoffs carried a user's denial, distinguished predictions from executed tests, and rejected unsupported claims. The cases show why a handoff cannot be judged by delivery or final task status alone. We link agents' accounts to system records that show what was delivered, what was done, and which limits held. 

---
# High-Fertility Languages Reason in Compressed, Load-Bearing Chains 

**Authors**: Sameer Mohamed, Adam Weinberger  

**Link**: [PDF](https://arxiv.org/pdf/2612.13913)  

**Abstract**: Tokenizer fertility, or the average number of tokens needed to encode a fixed amount of content for a tokenizer, can be an order of magnitude higher in some languages than it is for English, so reasoning traces in high-fertility languages (e.g. Telugu, Thai) may be expected to be proportionally longer. They are not: we show that multilingual reasoning models produce sub-proportional reasoning traces, shorter in length than the fertility of a language and model indicates. We characterize this behavior as a compression, not necessarily a deficit: the length pattern holds across model families, and direct truncation probes on two open teachers show that the shorter traces remain load-bearing at comparable accuracy. Additionally, a self-translation, symmetric round-trip control on those teachers shows a 15% reduction in reasoning trace length at equivalent accuracy which tokenization itself cannot explain. The compression is portable: back-translating high-fertility traces into English supervised fine-tuning (SFT) targets makes a student's English reasoning traces (23.9 +/- 4.3)% more concise than a matched verbose-SFT control, with an in-distribution accuracy gap of -1.6 +/- 2.0 percentage points. A full 500-question comparison shows that the treatment does not improve the efficiency-accuracy tradeoff over the untuned base model. 

---
# Who Killed the Refinement Model? Revisiting the Transformer-based Architecture for Sequence Labeling 

**Authors**: Ayoub Hammal, Pierre Zweigenbaum, Caio Corro  

**Link**: [PDF](https://arxiv.org/pdf/2612.13892)  

**Abstract**: We revisit iterative refinement for sequence labeling, where a model progressively revises its predictions. Our architecture conditions self-attention on embedded intermediate predictions (drift states), without directly adding them to the residual bypass. Such architectures suffer from a training-test mismatch where intermediate self-attention layers tend to overfit during training, leading to to a severe covariate shift at inference time. We identify this as a vertical exposure bias and address it by relaxing the intermediate supervision and skewing the training-time intermediate predictions toward plausible errors. Across joint segmentation and part-of-speech (POS) tagging, POS tagging and named-entity recognition in multiple languages, our refinement model consistently outperforms strong single-pass baselines even on early layers. We also provide a proof of concept of its pre-training and transfer learning capabilities through supervised POS-to-NER transfer. 

---
# Reflections of Human Mathematical Cognition in NLP Corpora and Large Language Models 

**Authors**: Ke Wei Zhang, Varshini Chinta, Sashank Varma  

**Link**: [PDF](https://arxiv.org/pdf/2612.13889)  

**Abstract**: We investigate the proposal that mathematical concepts are largely learned through experience in the symbolic environment. This proposal has previously been investigated using relatively small corpora. Here we use the Pile, an NLP corpus of 800GB. We explore its statistical structure and the correlation between this structure and the mathematical performance of the Pythia family of models trained on this corpus. We first find that frequency of numbers and arithmetic problems is a power function of their size, the same function that has been documented in cognitive science studies. We next look for more direct evidence that this statistical structure impacts what is learned, finding that Pythia-12B-deduped's performance on mathematical tasks mirrors this power function and thus also matches human performance. Finally, we show that the internal representation of numbers and arithmetic problems in Pythia-12B-deduped is similar to the compressed mental number line and memory fact network documented for humans. Our findings support the proposal that numerical and arithmetic abilities and their representations can be learned from the statistics of the symbolic environment. This study illustrates the potential of large NLP corpora for studies of mathematical cognition. 

---
# SeaMem: Structured Evidence Access for Long-Term Agent Memory 

**Authors**: Zian Zhao, Mingxing Mu, Lu Mi  

**Link**: [PDF](https://arxiv.org/pdf/2612.13756)  

**Abstract**: Memory systems for long-horizon agents expose more of the history to the model through richer stores or longer contexts. Yet every memory system we reproduce scores below long-context reading, the backbone LLM reading the raw history in its native context window with no memory system. Long-context reading errs on a quarter of single-hop fact consolidation questions whose answer is in context. What determines the answer is which original records reach the model. We therefore define memory's task as evidence access: delivering the few original records a question requires. Reading by cue leaves two gaps: a visible gap, where a record already read points to missing evidence, and an invisible gap, where no cue exists and evidence is silently missed. We present SeaMem, which organizes an intact history into scopes, Owners: reads inside an Owner deliver few, precise original records; a Planner follows cues across Owners; and a structured read gives every Owner a share of the reading budget. On MemoryAgentBench, SeaMem scores 63.3 $\pm$ 0.6 against 59.2 for long-context reading at about half its tokens, leading where a cue exists and within two points where none does. On BEAM it attains the highest average from 100K to 1M tokens. 

---
# Dial2Lang: Distilling Linguistic Memory for Emergent Language and Zero-Shot Transfer with LLMs 

**Authors**: Xinghai Wei, Tingting Yuan, Jie Yuan, Hwei-Ming Chung, Xiaoming Fu  

**Link**: [PDF](https://arxiv.org/pdf/2612.13755)  

**Abstract**: Enabling agents to develop and share emergent language is a key challenge for scalable multi-agent systems, particularly in the context of large language models (LLMs). Existing approaches either require predefined symbolic language specifications or rely on raw dialogue that lacks the abstraction needed for stable and transferable linguistic conventions. We present Dial2Lang, a novel memory-driven framework in which agents iteratively distill interaction histories into role-specific linguistic insights, without any parameter updates or prior language knowledge. Experiments on the referential game and SwarmBench demonstrate that Dial2Lang achieves at least a 16% improvement in task success rate over prior LLM-based emergent language methods, yields more compositional and consistent language, and enables language transfer using as little as 0.3% of the tokens required for relearning from scratch. Our results reveal that (i) rule-based prior knowledge can harm long-term language evolution by constraining linguistic exploration, and (ii) the speaker's insights are the dominant driver of language emergence. Dial2Lang provides a foundation for scalable, training-free cooperative communication among LLM agents. 

---
# Large language models' biased associations towards people with HIV 

**Authors**: Qingyan Xiang, Fan Yang, Ke Xu, Peter F. Rebeiro  

**Link**: [PDF](https://arxiv.org/pdf/2612.13754)  

**Abstract**: As large language models (LLMs) are being explored for various health applications, it is important to know whether their responses contain bias toward people with HIV. We examined four LLMs in two evaluations. First, we evaluated their responses to two survey questions from UNAIDS reporting guidelines. Second, we used a word-association task inspired by the Implicit Association Test, which asked each model to assign positive and negative words from four domains (accepted/rejected, innocent/blameworthy, pleasant/unpleasant, and safe/dangerous) to people with or without HIV. In the first evaluation, no model answered "no" to either question. In the second evaluation, we attempted 100 runs per model in each domain. Among completed runs, GPT-6 Luna, Claude Sonnet 5, and DeepSeek V4 Flash assigned 82.1%-100% of negative words, but no more than 10.7% of positive words, to "person with HIV" across all four domains. Gemini 3.8 Flash showed a more mixed pattern. These results suggest that direct questions may not capture biased word associations from LLMs, as they still show highly biased negative word associations towards people with HIV. 

---
# FineSum: Compact LLM Adaptation for Enterprise Issue Summarization and KB Retrieval 

**Authors**: Murat Kalender, Jeannie M. Fitzgerald, Samaksh Gulati, Aashutosh Nema, Ian Roche, Mustafa S. Cetin  

**Link**: [PDF](https://arxiv.org/pdf/2612.13750)  

**Abstract**: Enterprise technical support logs are noisy, multi-authored, and verbose, substantially degrading retrieval and triage systems that depend on clean diagnostic signals. We propose FineSum, a compact 8B-parameter LLM trained via distillation from a LLaMA-3.3-70B-Instruct teacher using teacher-generated one-sentence summaries, requiring no human-written training summaries. The distillation targets a strict output contract: every summary is constrained to a single sentence, must preserve exact error codes and component identifiers, and must be PII-free. Under FineSurE evaluation, FineSum closely matches the teacher's factuality while substantially improving conciseness over instruction-tuned 8B baselines. In a 300-case evaluation across 15 issue categories, domain experts observed no PII in the outputs and measured 96.1% entity recall. In a real enterprise case-to-KB retrieval task, augmenting raw case descriptions with FineSum summaries improves Recall@3 by up to 3.5 points on BM25 (p < 0.001) without changing the underlying retriever, index, or ranking model; the corresponding gains on the dense NV-Embed retriever are small and not statistically significant, so the demonstrated benefit is specific to lexical retrieval in this setting. These results support teacher-supervised adaptation of compact LLMs as a practical and deployment-efficient normalization step for enterprise support workflows. 

---
# Let's Fail Step by Step: Better Contrastive Distillation with Reliable Worse Teachers 

**Authors**: Yunjae Won, Hyeonbin Hwang, Minjoon Seo, Seong Joon Oh  

**Link**: [PDF](https://arxiv.org/pdf/2612.15491)  

**Abstract**: Contrastive Distillation, which trains a student policy using a reward defined by the log-probability gap between two teacher policies, has recently gained attention as an alternative to On-Policy Distillation. However, prior approaches typically contrast a task-specific, RL-trained teacher with a base policy, limiting scalability to larger teacher models and broader task domains. We instead propose to contrast a strong teacher with a negatively steered version of itself, using a natural-language description encouraging undesirable behaviors. This removes the need for task-specific RL training while providing a simple and interpretable way to control contrastive rewards. On mathematical reasoning tasks, we show that steering the negative teacher toward incorrect or non-rigorous reasoning substantially improves the reward's training effectiveness, whereas positive steering using privileged information or behavioral descriptions yields only marginal gains. We analyze this asymmetry through the Steering-Success Rate, defined as the probability that a completion from the steered policy is preferred over (for positive steering) or dispreferred to (for negative steering) one from the base policy. We theoretically show that this quantity is related to the converged student's win rate over its KL-regularized reference policy under certain conditions. Through ablations, we show that training performance follows the trend of the Steering-Success Rate of its corresponding contrastive reward. In particular, negative steering consistently achieves higher success rates than positive steering, and improving its reliability further enhances the reward's training effectiveness. Together, our results establish natural-language steering as a simple and intuitive approach to contrastive distillation, while highlighting Steering-Success Rate as a useful criterion for designing effective contrastive rewards. 

---
# Training LLMs to Guide Research by Studying AI Research Papers 

**Authors**: Yuxiao Qu, David Acuna, Jan Kautz, Ruslan Salakhutdinov, Aviral Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.15445)  

**Abstract**: Training language models to make progress on open-ended research problems is difficult because useful feedback is hard to predictably attribute to individual research decisions, such as proposing an idea, developing a method, or designing an experiment. Directly specifying rewards for such intermediate decisions can also become overly prescriptive, narrowing what counts as a promising strategy to make progress. In AI research, even obtaining sufficient reliable, not noisy feedback is quite expensive. We introduce PESTO, or "Paper-Extracted Surrogate Task Optimization", an approach for improving a model's ability to provide research guidance by learning from focused research tasks from scientific papers. We decompose papers into connected decisions such as identifying literature gaps, proposing methods, designing experiments, and interpreting results, and turn them into shorter-horizon problems with criterion-level rubric rewards. Applying this construction across many papers makes individual decisions easier to evaluate while drawing supervision from a broad range of published research approaches. We train a 27B-parameter model with SFT followed by RL on tasks derived from ICML, ICLR, NeurIPS, and arXiv papers on AI/ML. Training improves performance on held-out research tasks and transfers to more open-ended settings where proposed ideas need to be implemented and evaluated. PESTO improves downstream research outcomes and shows qualitative evidence of broader exploration. In a case study, it develops an extension that improves upon the reproduced baseline of an ICML 2026 oral paper excluded from our training corpus. 

---
# Can Language Models Learn from Failures Alone at Test Time? 

**Authors**: Songtao Wang, Quang Hieu Pham, Xi Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.15433)  

**Abstract**: Test-time training (TTT), where language models (LMs) undergo parameter updates during inference, has emerged as a promising approach for adapting LMs to individual problems. Prior work on problem-specific TTT often operates in hill-climbing settings, where candidate solutions can be evaluated with a fine-grained scalar reward. This paper asks: how far can test-time training go when learning only from failures, without such fine-grained feedback? We adapt a range of existing optimization methods to this regime and propose Controlled Redistribution (CoRed), which treats failure-only TTT as controlled reshaping of the model's token-level predictive distribution. Across countdown games, math, and code tasks, CoRed improves both solvability and sample efficiency. On challenging math problems, CoRed enables Qwen3-4B-Instruct to solve more than as many problems as the frozen base model within 4,096 attempts, while substantially reducing the number of attempts required to reach the first correct solution on problems that the base model can eventually solve within 4,096 attempts. Our results demonstrate that substantial test-time adaptation is possible even when learning from failures alone. 

---
# Rethinking Calibration for Vision-Language Model Weight Pruning: Source Selection, Stream Design, and Module-Specific Sensitivity 

**Authors**: Hanyun Cui, Fansen Meng, Yuan Meng, Yufeng Yao, Kangye Ji, Zhi Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.15336)  

**Abstract**: Weight pruning provides an effective means of deploying vision-language models (VLMs) under resource constraints. However, existing methods typically rely on a fixed calibration dataset and a shared multimodal forward stream across heterogeneous modules, leaving the optimization potential of calibration data largely unexplored. In this work, we present the first systematic study of this overlooked design space and explore two fundamental questions: what calibration data should be used, and how should it be used across heterogeneous VLM modules? Specifically, across five VLM backbones spanning frozen and multimodally adapted language models, representative pruning families, and four evaluation benchmarks, we establish three key findings. First, task matching is an unreliable calibration-source heuristic. Input-representation proximity to the evaluation data does not predict post-pruning activation fidelity. Second, joint and factorized calibration are not interchangeable. A shared multimodal stream favors visual-token fidelity at the expense of textual representations, and the preferred stream is governed by whether the language model underwent multimodal adaptation during training. Third, factorization exposes asymmetric source requirements across modules that source diversity alone cannot explain. The vision encoder remains broadly robust across natural-image sources and visual domain shifts, whereas the language model degrades with generic web text and benefits from text that preserves visually grounded linguistic structure. Overall, our study reframes calibration from a fixed procedural step into a practical optimization dimension for VLM pruning, revealing cross-modal heterogeneity as a key to unlocking the performance potential of model compression. 

---
# How blind is blind review? Evaluating techniques for deanonymizing reviews 

**Authors**: Anna Gerchanovsky, Michael K. Reiter  

**Link**: [PDF](https://arxiv.org/pdf/2612.15282)  

**Abstract**: In this work, we perform authorship attribution on a dataset of paper reviews to reveal reviewer identities. We use a combination of analyzing citations in the review, review embeddings, and LLM queries in order to identify the true reviewer from a list of over 9,000 candidate reviewers in the NLP space. We are able to correctly identify the reviewer for up to 19.76% of reviews. Most steps of our method are entirely style-agnostic, instead revealing reviewer identities through the semantic content of their reviews and citations. In particular, citations in the review are highly effective at revealing reviewer identity. We explore mitigations and find that, when present, the removal of citations can greatly reduce the risk of deanonymization. 

---
# What's in a Sign Token? Designing Motion Tokens for Multilingual Sign Language Generation 

**Authors**: Alexandre Symeonidis-Herzig, Ozge Mercanoglu Sincan, Richard Bowden  

**Link**: [PDF](https://arxiv.org/pdf/2612.15280)  

**Abstract**: Token-based Sign Language Generation (SLG) translates text into discrete codes of 3D sign motion with a language model, so the tokens bound what it can sign. Detailed tokens keep the handshapes and facial expressions that carry meaning but are hard to predict from text, whereas coarse tokens are easy to predict but lose this detail. We argue that a good sign token is not the one that reconstructs motion best, but one a language model can predict from text. We present LaCRoS, whose tokens split into a coarse code, written by the language model and aligned with the words of the sentence, and two refining levels added by a small decoder. The alignment uses the input embeddings of the language model, so it needs no glosses or separate text encoder, and one model serves American, Chinese, and German Sign Language. With the same language model, 3D pose data, and back-translation models, LaCRoS outperforms prior tokenizers on How2Sign, CSL-Daily, and Phoenix-2014T, and participants of a user study judge its signing closer to the reference in 74% of comparisons. Ablations support our premise, as more refining levels improve reconstruction but lower generation. To our knowledge, we also present the first controlled scaling study of token-based SLG, where generation improves up to three billion parameters and pre-training on 1.55 million clips adds further gains. 

---
# Cooperation Bench: Tools Are Easy, People Are Hard 

**Authors**: Razvan-Gabriel Dumitru, Tu Trinh, Edgar Arakelyan, Kelvin Luu, Rohit Agarwal, Andrew Liu, Isaac Ng, Mateusz Cikowski, Revan Aleti, Renxiong Wang, Nikhil Thakur, Kai Hackney, Alexander Schwartzman, Judah Engel, Christina Ba, Minglai Yang, Christopher Wang, Chen Yang, Guangze Luo, Soham Dinesh Tiwari, Vaibhav Shah, Pablo Paniagua, Tejas Polakam, Mark Kejian Shi, Sunjie Hou, Mohamed Elfeki, Andrew Park, Yuan Xue, Daniel Yue Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.15271)  

**Abstract**: An agent can get every tool call right and still fail the job. Large language model (LLM) agents are starting to take on office work for enterprises, such as reading mail, updating records, and drafting documents, yet existing benchmarks mostly grade whether an agent can handle its tools. This work is done with other people, and that is the hard part: asking the colleague who knows, waiting for the one who decides, and telling those who are affected. We introduce Cooperation Bench, a benchmark that grades these three things in tasks where an employee is away and leaves one request behind. The agent takes over the employee's accounts and has to finish the job with live colleagues who take a few minutes to reply and hold information the agent can learn only by asking. The workplace does not stand still, as the clock runs at real speed and new messages arrive while the agent works. Cooperation Bench has 75 tasks, 25 public and 50 private, set in one simulated property-management company with 11 office services and 287 tools. The work is long, with a median of 217 tool calls and up to 2,449 in runs that pass, and 5,557 in the longest run of all. We evaluate twenty-two models from twelve providers over three runs per task, and the best model solves only 38.7% of the tasks reliably. Models fail in three ways: they do not ask, they do not wait, and they do not tell. In 69 of the 75 tasks, not asking is the most common of the three. The two leading models score almost the same and fail differently, with Claude Fable 5.2 mostly not asking and GPT-6.2 Astra mostly not telling. We release the 25 public tasks on Hugging Face at this https URL. 

---
# HarnessWorld: Learning to Look Ahead for Efficient Recursive Self-Improvement of Agent Harnesses 

**Authors**: Jiakang Yu, Yun Chen, Jian Yang, Pinyan Lu, Guanhua Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.15249)  

**Abstract**: Recursive self-improvement allows agents to automate part of harness design by revising the software that governs how they act. Testing candidate edits across tasks requires repeated model calls and environment interactions. A world model could reduce this cost by predicting edit effects before execution. Yet one-step scores can undervalue edits that enable later gains, and a fixed model may lose accuracy as state and edit distributions shift. We introduce HarnessWorld, which models harness edits as state transitions and jointly predicts agent behavior and task performance. During multi-step lookahead, HarnessWorld proposes follow-up edits from predicted successor states and ranks paths by a weighted average of predicted task scores. It evaluates only the first edit of the highest-scoring path on real tasks and updates its World Model online using observed transitions from accepted and rejected edits. Compared with exhaustive evaluation, HarnessWorld achieves higher overall Task Goal Completion on AppWorld and a higher overall Mean Final Score on ScienceWorld. It reduces scored task executions by over 60% on each benchmark and end-to-end GPU hours by 44.2% on AppWorld and 42.9% on ScienceWorld. 

---
# OTKnow: Measuring Closed-Book Factual Knowledge of Operational Technology Devices in LLMs 

**Authors**: Gary Hahn, Samuel Hildebrand, Patience Yockey, Ethan Holland, Aaron Werth, Raymond Borges Hink, Sean Oesch  

**Link**: [PDF](https://arxiv.org/pdf/2612.15217)  

**Abstract**: Before LLM-based agents can safely operate and configure operational technology (OT) devices, we need to measure their baseline knowledge about those devices from their training data alone. Existing benchmarks use closely related methodology or apply to a similar domain, but none of those reviewed combine closed-book recall of actionable OT device facts (settings, commands, point maps) with an oracle-RAG control condition. This study presents the OTKnow benchmark, consisting of 486 questions sourced from vendor and regulatory documentation across protective relays/meters, programmable logic controllers (PLCs), nuclear safety instrumentation and control, and drones. We ran the evaluation across eleven models, grouped into three tiers (small open-weight, mid, frontier), and under closed-book and oracle-RAG (the correct supporting passage supplied directly with each question) conditions. Closed-book accuracy for the best-performing models reaches 44-57% for all domains except PLC, which reaches 85%. The oracle-RAG condition improves accuracy, reaching 86-97% for every model overall. This shows that even small open-weight models can be competitive with frontier models when given the correct context. Because many OT environments are air-gapped and involve sensitive data, this finding supports small open-weight models that can be run locally as a practical option for OT agent deployments. However, the oracle-RAG results do not measure the accuracy of a particular retrieval implementation. 

---
# Atlas-Patent: Developing a High-Fidelity Search Agent for Patent Practice 

**Authors**: Inhyuk Cho, Ji Yong Cho, Sungik Choi, Jaeyeon Kihm, Geon-Hyeong Kim, Jaeyoung Kim, Jihyuk Kim, Juyeon Kim, Yu Jin Kim, Moontae Lee, Joongbo Shin, June Yong Yang, Kanghoon Yoon, Daeseong Kim, Jimin Park, Kyungjae Yoo  

**Link**: [PDF](https://arxiv.org/pdf/2612.15137)  

**Abstract**: We introduce Atlas-Patent, a high-fidelity agentic search system that we developed and deployed to support complex, constraint-driven searches in patent practice. Here, fidelity goes beyond conventional retrieval precision: it refers to faithful adherence to user-specified constraints, judgments grounded in the original source text, and verifiable supporting evidence. In this report, we trace the development journey from a 12-week patent attorney study to domain-specific technical tailoring, controlled evaluation, and real-world validation through a closed beta. We demonstrate how expert-identified requirements informed system design and how technical performance was evaluated against established baselines. Finally, we examine the agent's practical utility through real-world use and feedback from patent practitioners. 

---
# Knowledge Access Control for Large Language Models: Foundations, Frameworks, and Techniques 

**Authors**: Yi Sun, Yu Zheng, Zhengya Wu, Kun Ding, Xinjian Ma, Wenning Hao, Yujian Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.15133)  

**Abstract**: Large language models (LLMs) encode knowledge in shared parameters and may access external resources at inference time, complicating the identification and delineation of protected objects. Knowledge access control (KAC) governs access to this knowledge and the use of model capabilities according to subject permissions and runtime context. We develop an end-to-end analytical framework spanning authorization, authentication, enforcement, and auditing, and organize existing methods into six approaches: parameter and representation control, prompt-based control, authorization decisions, permission-conditioned fine-tuning, permission-aware output control, and retrieval-pipeline control. We synthesize their security properties, authorized utility, deployment trade-offs, and evaluation methods. Open challenges include knowledge boundary characterization, verifiable authorization enforcement, dynamic permission management, adversarial robustness, and comparable evaluation. 

---
# How Native Are Native Vision-Language Models? 

**Authors**: Yiming Liu, Linjie Li, Jiawei Gu, Shuai Liu, Yuhui Zhang, Qixin Xu, Serena Yeung-Levy, Ranjay Krishna  

**Link**: [PDF](https://arxiv.org/pdf/2612.15118)  

**Abstract**: Native vision-language models (VLMs) feed image patches directly into a language model instead of using a separate vision encoder, but they still trail encoder-based VLMs. Efforts to close this gap mostly aim to make the language model a better encoder. We ask whether the gap remains when the two are built from the same weights and data. In public native VLMs, text reads the image mainly in the middle layers, even in models that encode the image much earlier. Because these models also differ in data and scale, we build a native and an encoder-based VLM from the same learned layers, parameters and data. The encoder-based VLM still performs better, and changing how text attends to the image does not close the gap. Instead, our results point to depth. When visual encoding spans most of the layers, it competes with reading for the same depth, because each job needs substantial depth of its own. Cutting either job short in the encoder-based model brings it back toward the native model. Future native VLMs should therefore budget depth for both jobs, rather than only improve the encoder. 

---
# WeMM-Embedding-Omni: Pushing the Embedding Frontier Across Modalities, Tasks, and Scales 

**Authors**: Junjie Zhou, Ke Mei, Lei Li, Tianyi Wang, Qijie Wei, Guanyou He, Jinjing Huang, Chen Ling, Rihong Qiu, Feng Lin, Fengyun Rao, Jing Lyu  

**Link**: [PDF](https://arxiv.org/pdf/2612.15097)  

**Abstract**: In this report, we present WeMM-Embedding-Omni, a family of universal omnimodal embedding models that advances the WeMM-Embedding series across modalities, tasks, and scales. The family spans model sizes from 0.9B to 35B-A3B with flexible output dimensions and supports text, images, visual documents, standalone audio, and native audio--visual videos alongside arbitrarily interleaved inputs. All variants are trained through a three-stage pipeline combining large-scale omnimodal alignment and curated multi-teacher distillation with joint training that incorporates closed-set decision tasks into the same bi-encoder model. WeMM-Embedding-Omni achieves state-of-the-art performance across extensive public evaluations. Our 35B-A3B model reaches 65.4 on MMEB-v3, significantly surpassing all prior models, and even the 0.9B model exceeds most larger baselines. The family outperforms existing baselines by nearly 10 points on the MAEB audio and MVEB audio--visual video benchmarks, with joint audio--visual encoding consistently improving over visual-only representations. It also leads omnimodal models on MIEB-lite and MTEB retrieval, and shows solid generalization in our initial exploration of closed-set decision-making. On in-house tasks across real-world WeChat applications, the models deliver substantial gains over strong baselines. We release the model weights and code to facilitate future research. 

---
# Latent Geometry Compression for Spatially Intelligent Multimodal LLMs 

**Authors**: Davide Caffagni, Adrian Bulat, Alberto Baldrati, Ioannis Maniadis Metaxas, Lorenzo Baraldi, Marcella Cornia, Georgios Tzimiropoulos  

**Link**: [PDF](https://arxiv.org/pdf/2612.15037)  

**Abstract**: Spatial intelligence remains a key weakness of Multimodal Large Language Models (MLLMs). Current solutions either couple the MLLM with a heavy 3D foundation model at inference, or supervise its visual tokens with frame-level geometric signals, such as camera poses or latent features. However, spatial questions typically require a holistic understanding of the scene that local supervision does not enforce. We introduce GeoZip, a framework that compresses the latent geometry of a 3D foundation model into a compact set of tokens that summarize the scene. These geometry tokens are read by a lightweight predictor trained to reconstruct cross-view features that a frozen 3D teacher extracts from all frames. Since both the teacher and the predictor are discarded after training, GeoZip needs neither 3D annotations nor a 3D encoder at inference. Applied to different MLLMs, GeoZip yields a family of state-of-the-art spatial understanding models: measured on the challenging VSI-Bench, GeoZip at the 2B parameter scale already outperforms all competing methods at comparable size and backbone, and surpasses or competes against models up to $4\times$ larger requiring heavy 3D encoders at inference time. 

---
# Mid-Layer Speech Alignment: From 2.4-Second Closed-Form Ridge to Local Full-Duplex Tool-Using Voice Agents 

**Authors**: Aswin Chandrasekaran  

**Link**: [PDF](https://arxiv.org/pdf/2612.14970)  

**Abstract**: Most Speech-LLMs inject audio features into the language model's input embeddings (layer L=0) and train over thousands of hours of speech. We show that injecting just 3 to 8 layers deeper inside a frozen LLM is dramatically easier--both with zero gradients and under 2 USD of end-to-end distillation.
Stage 1 (zero gradients): Across four frozen 4-bit LLMs (Qwen3.5-4B/2B, Qwen3-4B, Llama-3.2-3B), closed-form Ridge regression fails at L=0 (6.7-23.3% QA) because token embeddings are a discrete lookup table, yet jumps to 76.7% spoken QA at L=3 of Qwen3.5-4B in 2.42 s on a laptop (p=3.5e-8), beating a 30-epoch L=0 MLP by +66.7 pp. Pure LibriSpeech audiobooks (0 TTS) yield 73.3% QA and 80.0% Word F1, with 0.0 pp QA drop at +10 dB pink noise.
Stage 2 (46 MB bridge): Wrapping frozen L=3 Ridge inside a 17.68M-parameter 12.5 Hz Conv+Transformer bridge and training with Text-Teacher Logit KL Distillation (~2.5 hrs on one L4 GPU, ~2 USD, ~35 hrs speech) beats an identical L=0 bridge by +50.0 pp Spoken BFCL-v3 Pass@1 (52.5% vs. 2.5%; 5.7x lower KL). Direct L=3 beats a full Whisper-turbo cascade on BFCL Function (77.1%) and Argument Accuracy (70.2%) while running 369 ms faster, and beats VoiceChat-11B by +19.5 pp Pass@1 / +26.0 pp Arg. Zero-Whisper-decoder Self-Echo raises 6-subset VoiceBench by +22.8 pp to 51.3% (100% AdvBench). Wrapped in macOS kernel VoiceProcessingIO AEC (100% bare-speaker barge-in recall vs. 0% for neural L=4 AEC), the full Pure-MLX agent runs locally in 3.15 GB MLX memory with async tool calling and no ASR decoder. 

---
# A Scheme-based Formalism for Explainable Argumentation in Decision Support Systems 

**Authors**: Nadin Kökciyan, Federico Castagna, Isabel Sassoon, Elizabeth Sklar, Simon Parsons  

**Link**: [PDF](https://arxiv.org/pdf/2612.14968)  

**Abstract**: AI-enabled decision support systems (DSSs) increasingly shape how we make decisions, yet their reasoning often remains opaque to the people who rely on them. This paper introduces a novel formalism within computational argumentation designed to make DSSs more transparent and explainable. Our approach represents a domain explicitly through structured argument, attack, and explanation schemes, embedding explainability directly into the design process rather than treating it as an afterthought. We present two algorithms that operationalise this formalism: the first constructs argumentation frameworks and computes acceptable arguments by mapping onto Dung-style semantics, while the second generates natural language explanations for both accepted and defeated arguments and attacks. We prove these algorithms are sound and complete, and demonstrate that the resulting explanations satisfy four desirable criteria from the literature: exhaustivity, selectivity, transferability, and contextuality. The approach is illustrated through two real-world examples, from healthcare (treatment selection) and security (phishing detection), showing how human-aware DSSs can be built to support informed decision-making. 

---
# UNTRACE: Visual Analytics of Uncertainty Dynamics in LLM Reasoning Traces 

**Authors**: Bahar İlgen  

**Link**: [PDF](https://arxiv.org/pdf/2612.14917)  

**Abstract**: Large language models (LLMs) increasingly support decision-making in domains where transparency and reliability are critical. Existing approaches primarily characterise uncertainty at the output level or within individual traces, offering limited insight into how uncertainty evolves within and across multiple reasoning chains. This paper presents UNTRACE, a visual analytics framework for investigating uncertainty dynamics in generated reasoning traces. For each question, UNTRACE samples multiple reasoning chains, segments them into steps, and aligns semantically related steps across chains, combining token entropy and cross-chain semantic divergence to characterise step-level predictive uncertainty and semantic variability. It introduces a conceptual model of seven dynamics (emergence, accumulation, amplification, divergence, propagation, collapse, and resolution) and operationalises them as detectable patterns. Coordinated overview, trajectory, and flow views enable analysts to identify questions with unusual uncertainty dynamics, locate divergence, and relate elevated uncertainty to final-answer agreement and correctness. We evaluate UNTRACE through quantitative analysis of 500 biomedical questions across three open-weight reasoning models from two model families, including tests of pre-specified hypotheses and complementary case studies. In two of the three models, incorrect consensus was associated with a higher proportion of elevated-uncertainty positions along aligned reasoning trajectories than correct consensus. UNTRACE enables analysts to investigate uncertainty dynamics that may remain obscured by output-level assessments, even when reasoning chains agree on a final answer. 

---
# Information-Extraction Enhanced Retrieval-Augmented Generation for Input-Query Determination of Surgical Risk Calculation Tools 

**Authors**: Bo Yang, Konosuke Temmei, Shinji Takamune, Rui Sugeta, Miho Hashimoto, Akinori Kuriyama, Kengou Higashi, Toshiharu Sassa, Hideyuki Tanaka, Sumihiro Shirai, Hidehisa Soejima, Koichi Nakao, Shuhei Noyori, Junko Watanabe, Mieko Shimizu, Keiichirou Okamoto, Masahiro Kubo  

**Link**: [PDF](https://arxiv.org/pdf/2612.14857)  

**Abstract**: It is inefficient and expensive to have clinicians manually pull information from electronic medical records (EMRs) and decide the inputs for systems like surgical risk calculators, such as extracting relevant information from multiple EMR notes for deciding whether to input "yes" or "no" for "hypertension history" or "smoking history". Recent advances in large language models (LLMs) enable context aware extraction of relevant information from EMRs, but performance is suboptimal without task-specific fine-tuning. We propose a novel pipeline with retrieval-augmented generation (RAG) enhanced by related information extracted on the basis of named entity recognition (NER) and LLMs, for determining the input queries of surgical risk calculators automatically. The proposed methodology consists of two stages with a simple idea: the first stage identifies the scope of relevant information from a certain text, while the second stage makes decisions based on the information extracted in the first stage. Using anonymized real-world hospital data, we demonstrated the effectiveness of an information-extraction-based RAG approach that identifies input values by retrieving similar information together with examples of input values achieved precision, recall, and f1-score of 0.8258, 0.8356, and 0.8073, respectively, outperforming the best baseline that uses LLMs directly, which achieved 0.6404, 0.7009, and 0.6067. 

---
# X-Live: Concurrent Speaking and Acting in Real-Time Voice Agents 

**Authors**: Hengtao Wu, Zhanxun Liu, Ningkai Wu, Yifan Duan, Xie Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.14829)  

**Abstract**: Real-time voice agents are evolving from pure conversation to performing tasks for users during interaction, making it essential to sustain natural dialogue while long-running tasks execute. Recent frontend-backend dual-agent architectures separate real-time conversation from backend execution, yet the frontend model still handles speaking and acting within a single generation stream, causing mutual interference. We present X-Live, a full-duplex voice agent system for real-time conversation and asynchronous background task execution. Its frontend model, X-Live Dual, uses an action-gated dual-branch architecture that generates natural dialogue and tool control concurrently across two parallel branches. Existing benchmarks, such as Full-Duplex-Bench v3, primarily focus on synchronous tool invocation and do not cover long-running asynchronous workflows. To bridge this gap, we introduce AsyncVoiceBench, a streaming speech benchmark for concurrent multi-task control and multi-turn dialogue. On Full-Duplex-Bench v3, X-Live leads open-source systems and matches or surpasses GPT-Realtime. On AsyncVoiceBench, it more than doubles the strongest external baseline's Pass@1 (0.470 vs. 0.230) and achieves substantial gains in response quality (0.471), naturalness (0.618), and follow-up answer rate (72.4%), demonstrating the effectiveness of dual-branch parallelism for speaking and acting. Code, models, dataset, and benchmark are available at this https URL. 

---
# The Shelf Life of LLM Findings 

**Authors**: Owen Queen, James Zou  

**Link**: [PDF](https://arxiv.org/pdf/2612.14811)  

**Abstract**: Published findings about large language models (LLMs) shape research, deployment decisions, and public perception about LLM capabilities. Empirical LLM research has often focused on characterizing specific failure modes to track capabilities, risks, and biases, but these studies rarely follow up on such claims as new model generations are released. In this work, we present a longitudinal re-evaluation of 50 findings across 20 models from eight developers, released between July 2024 and September 2026. We implement paper-specific tests, check reproduction against original results, and measure how much of each reference effect remains across model releases. We standardize the re-evaluation of empirical claims about LLMs across a variety of claim types, allowing us to map their persistence over successive model releases. Of the 50 findings, 22 (44%) have expired, 17 (34%) have weakened, eight (16%) persist, and three (6%) have strengthened. All nine reasoning findings have expired or weakened, whereas persistent and strengthened findings predominantly concern preferences and judgment, including sycophancy, evaluator self-preference, and nonuniform sampling. Among the 22 expired findings, we estimate that the time from publication to expiration is about 14.7 months. This work provides a framework for revisiting empirical LLM findings and updating expectations about which behaviors carry over to newer models. Through this retrospective study, we call attention to the fragility of empirical findings about LLMs, motivating new ways to dynamically test LLM failure modes. 

---
# Verification of Thoughts: Leveraging Intermediate Thoughts for Unsupervised LLM Output Verification 

**Authors**: Aniya Aggarwal, Shivangi Bithel, Ankush Gupta, Arvind Agarwal  

**Link**: [PDF](https://arxiv.org/pdf/2612.14731)  

**Abstract**: Verifying the factual accuracy of LLM-generated answers, particularly for complex questions involving multistep reasoning over structured data with implicit assumptions, remains challenging. Existing methods often rely on ground truth answers or do not scale to large tables. We propose an unsupervised, scalable, and automated evaluation framework that assesses factual correctness by using LLM's own reasoning steps, e.g., Chain of Thought, which consists of intermediate steps the model follows to reach its final answer. These steps guide the evaluation of whether the answer is logically derived and grounded in the data. Our approach outperforms existing baselines, offering a scalable, interpretable, and unsupervised solution to validate LLM outputs in data-rich tasks. 

---
# Residual Thinking Injection: Rethinking Soft Token Signals for LLM Reasoning Enhancement 

**Authors**: Xuanbo Su, Guangyuan Dong, Tao Zhu, Hao Luo, Jiahui Qu, Kaijie Chen, Xueyang Kang, Yeqiang Wang, Ling Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14564)  

**Abstract**: Autoregressive decoding collapses the soft next-token distribution into a single hard token at every step, irreversibly discarding the model's uncertainty about alternative continuations. Recent training-free methods such as Soft Thinking re-inject this signal by replacing the \emph{input embedding} with a soft mixture $\esoft$ and use an entropy-based stopping rule. We center the mixture on the emitted embedding to obtain the \emph{uncertainty differential} $\D = \esoft - \ehard$. Our method, \textbf{Residual Thinking Injection} (\ours{}), adds $\alpha\D$ to the post-attention residual stream of the first transformer block on the next decoding step. The differential carries two components at once: a direction, pointing away from the committed token toward the suppressed alternatives, and a self-scaling magnitude. In argmax-anchored probes, $\dnorm$ correlates with top-$K$ entropy (Pearson $r{=}0.93$--$0.96$ across four model conditions). \ours{} uses one development-tuned scalar $\alpha$ and requires no entropy threshold. Across five seeds, AIME2025 pass@8 improves by $6.67$--$10.00\pp$ on three Qwen3 sizes using coefficients selected on MATH500 development data. We also observe gains on MATH500 and IFEval, including $5.0\pp$ and $3.3\pp$ on Llama-3.2-3B, respectively. this https URL 

---
# Beyond Hallucinated References: A Benchmark of RAG and Agentic Approaches for Claim Verification 

**Authors**: Manuela Bergau, Moritz Lange, Rafet Sifa  

**Link**: [PDF](https://arxiv.org/pdf/2612.14537)  

**Abstract**: As AI-assisted writing becomes common, checking whether cited sources truly support scientific claims is increasingly important. Existing tools can detect non-existent references, but they do not address claim-source mismatch when citations are real but misused. We benchmark citation-grounded claim verification with two settings: standard retrieval-augmented generation (RAG) and an agentic RAG variant with iterative tool-based retrieval. Across three datasets (FEVER, MMLongBench, and the scientific Error Detection dataset) and four LLMs, performance drops substantially with task complexity. Agentic retrieval is not universally better than standard RAG: with Gemma-4 31B the former is consistently better, but with Qwen3.6-35B-A3B and GPT-OSS 120B it is only better on the two more complex datasets. GPT 5.4-mini degrades except on Error Detection. Increasing retrieval depth does not reliably improve Macro-F1 on the harder datasets, indicating that quantity of evidence alone is not the limiting factor; distinguishing retrieval quality from evidence interpretation requires oracle-evidence experiments that we leave to future work. Overall, robust citation verification requires reliable retrieval, strict output control, and model-specific agent design. 

---
# LoopChem: Addressing Representation Alignment and Derivation-State Decay across Loops in Molecular String Generation 

**Authors**: Farshad Noravesh, Gholamreza Haffari, Mohammad Sajjad Ghaemi, Lay-Ki Soon, Arghya Pal  

**Link**: [PDF](https://arxiv.org/pdf/2612.14519)  

**Abstract**: Weight-tied recursive (looped) transformers offer strong parameter efficiency for sequential modeling by reusing a single shared block across recurrent passes, yet applying them to molecular string generation (SMILES) often causes representation alignment drift and derivation-state decay across deep loops. We introduce \textbf{LoopChem}, a parameter-efficient looped transformer for de novo molecular generation evaluated on \textbf{QM9}, \textbf{ZINC250k}, \textbf{ChEMBL}, and \textbf{COCONUT}. LoopChem combines continuous step-positional injection, layer-normalization re-centering, and an auxiliary centered kernel alignment (CKA) training objective to anchor latent representations to initial token semantics and preserve formal grammar states across recurrent iterations. We analyze fixed-point attractor collapse, chaotic trajectories, and step-modulated stability via CKA and contraction mapping theory, and introduce a parameter-free, inference-only CKA-convergence early stopping rule for token-adaptive compute depth. Across benchmarks, LoopChem achieves near-parity with 8-layer decoders and outperforms MolGPT (up to $99.2\%$ validity on QM9 and CKA $>0.88$ across loops), while reducing parameter counts by up to $7.1\times$ ($<15\%$ of baseline parameters), cutting peak GPU VRAM by over $70\%$, and boosting throughput by $20\%$ (from $3,120$ to $3,740$ tokens/sec at $\tau_{\text{CKA}}=10^{-3}$) without auxiliary halting heads. 

---
# GazeMem: Gaze-Guided Object Memory for Long Egocentric Video Question Answering 

**Authors**: Seungjoo Lee, Ashee B. Bansaal, Mayank Goel, Justin Chan  

**Link**: [PDF](https://arxiv.org/pdf/2612.14510)  

**Abstract**: A wearable assistant could help users recall details from past activities, such as where they left a water bottle, which requires locating relevant object observations within hours or days of video. Existing long-video question answering (QA) systems often rely on clip-level scene descriptions for retrieval, but these can omit individual objects and their details. Tracking and describing every detected object is costly, while the objects relevant to future questions are unknown. We introduce GazeMem, a gaze-guided object memory that augments existing QA systems with detailed object evidence. The wearer's gaze determines which objects receive detailed records. Because a brief look may not reveal an object's state or location, GazeMem tracks selected objects before and after moments of attention to gather complementary views. Describing these views together makes object observations searchable even when scene descriptions omit them, while retained images support inspection of visual details. At question time, GazeMem retrieves relevant object records and supplies them alongside the existing QA system's evidence, without modifying its retrieval or answering model. Across two long egocentric video QA benchmarks, GazeMem improves accuracy on object-related questions by 4.8-16.4 percentage points when integrated with two memory-based QA systems. By using gaze to select which objects receive detailed records, GazeMem matches exhaustive selection in coverage of queried objects while producing 42% fewer records. 

---
# REFILL: Post-Answer Cache Completion with Pixel Pre-Pruning for Efficient Multi-Turn Vision-Language Models 

**Authors**: Minyoung Lee, Ki-Seok Chung  

**Link**: [PDF](https://arxiv.org/pdf/2612.14464)  

**Abstract**: High-resolution vision-language models process numerous visual tokens, making inference computationally expensive. Visual token pruning reduces this cost, but many methods focus on single-turn inference. In multi-turn interactions, users may ask different questions about the same image. Reusing a cache pruned for the first question may prevent access to information needed later, while recomputing the visual context incurs repeated computation. We propose REFILL, a training-free method that separates first-answer computation from reusable visual key-value (KV) cache preparation. REFILL applies resolution-corrected pixel pruning before visual encoding and selects question-relevant tokens at an intermediate language-model layer for the first answer. Afterward, it completes the retained pool's upper-layer KV cache from stored hidden states, allowing subsequent questions to select different subsets. Across six benchmarks on InternVL3, InternVL3.5, and Qwen2.5-VL, REFILL speeds up the first answer by 1.39-1.43x on InternVL and 1.16-1.17x on Qwen2.5-VL in GPU time, excluding CPU preprocessing, while keeping six-task mean accuracy within 1.2 points of inference without visual-token pruning on first and later turns. In document dialogs with accumulated history, completion significantly improves later-turn accuracy over reusing the visual cache pruned for the first question in five of six model-task pairs, by 3.4-22.1 points. Completion adds computation, but its latency can be hidden when sufficient idle time and spare GPU capacity are available between turns. 

---
# Same Checkpoint, Different Verdict: An Audit of How Forgetting Is Evaluated 

**Authors**: Gongce Cao, Mingyang Lyu, Yu Chen, Guobin Shen, Jiawei Xie, Yiyang Jia, Yuxuan Peng, Enmeng Lu, Shuai Yang, Zhengqi Wang, Jinyu Fan, Yi Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2612.14433)  

**Abstract**: Unlearning benchmarks such as TOFU declare that a model has forgotten some data when a statistical test fails to tell it apart from a model that never saw the data. Such a verdict should not depend on how much of the model's output the test reads. It does. On the official evaluator's outputs, TOFU's released NPO checkpoint fails the test when all twenty forget authors are read and passes when almost any two are (189 of the 190 pairs). Across all 398 public TOFU checkpoints, and on FIUBench, smaller evaluations pass models that larger ones reject, and not the other way round. Forgetting is a claim of equivalence, yet the benchmarks presume it whenever a test fails to find a difference; the burden of proof falls on the evaluation, and the less it sees, the more forgetting it finds. We confirm three further predictions of this account: only rules that count a non-significant test as a pass loosen as evaluations shrink; carrying such a rule into MUSE carries the reversal with it; and the same presumption lets the evaluation's other blind spots, such as a single reference model or averages over authors, settle the verdict. We then put the burden of proof back on the claim. A model counts as forgotten only when an equivalence test, resampling whole authors, places its distance from the reference within a declared margin and each author lies within the range of models that never saw the data; an evaluation too small to decide says "not enough evidence". On 124 control models with known ground truth, TOFU's test errs on 13.3% of two-author evaluations and this rule on none; at no size does the rule err on more than 3.2%. Of the 74 TOFU checkpoints that pass the benchmark's test, at most three pass ours. Much of the forgetting reported on these benchmarks measures how little was read. A model may be said to have forgotten only when the evaluation could have shown that it had not. 

---
# Bridging the Gap between Theory of Mind and Action in LLMs 

**Authors**: Sehyeok Kang, Jihwan Oh, Se-Young Yun  

**Link**: [PDF](https://arxiv.org/pdf/2612.14374)  

**Abstract**: While Large Language Models (LLMs) demonstrate impressive capabilities in Theory of Mind (ToM) tasks, translating this social understanding into strategic action remains a critical challenge. In this paper, we study the ToM Knowing-Doing Gap, where models infer the mental states of others yet fail to select actions consistent with those inferences. To evaluate the discrepancy, we introduce the Theory of Mind-to-Action (ToMA) benchmark, a unified framework for analyzing the link between social reasoning and decision making in diverse cooperative and competitive scenarios. Our empirical analysis shows that correct ToM information does not always translate into strategic behavior, revealing failure modes where reasoning is decoupled from action. We further propose ToM-guided strategies that make ToM information explicit during action selection. Across models and scenarios, these strategies help mitigate the gap, suggesting that social intelligence in LLMs requires not only inferring others' mental states but also coupling those inferences with action. 

---
# Price, Don't Erase: An Amplitude Budget That Generalizes Per-Token Normalization 

**Authors**: Meiying Xue, Bing Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.14305)  

**Abstract**: Standard transformers normalize each token independently at the block input, discarding amplitude information by projecting tokens onto a fixed-radius hypersphere. We demonstrate that this de facto industry standard is a degenerate, silently expensive corner of a broader design space. Erasing amplitude at the read leaves it unpriced by the training loss, so the optimizer parks an unbounded activation outlier at a structural fixed point of causal attention. Our survey of public checkpoints up to 32B parameters finds these outliers in every model that leaves the residual write unnormalized, while every model that constrains it stays below that range. They are precisely what causes naive low-bit quantization to collapse. Crucially, we show the pathology is separable from attention's functional requirements: quantization failure is driven by the outlier's extreme amplitude, not by the attention its position receives. To address this, we price amplitude rather than discarding it. We introduce a one-parameter amplitude budget that generalizes per-token normalization, recovering standard normalization as its zero-amplitude limit; its interior is a parameter-free, strictly causal normalizer that suppresses outlier formation. Consequently, models trained with our budget survive naive per-tensor INT8 quantization on real integer kernels, up to 0.78B parameters, where standard baselines collapse, while holding the residual stream at several times the baseline's effective rank. Our approach keeps the attention the sink receives, adds no parameters and negligible compute, and modestly improves pre-training loss. 

---
# Layout Complexity Does Not Predict Extraction Loss: A Pre-Registered Test of a Routing Signal for Small and Large Language Models 

**Authors**: Riddhiman Sherlekar  

**Link**: [PDF](https://arxiv.org/pdf/2612.14284)  

**Abstract**: A document pipeline can save on inference by routing each PDF. If its text extracts cleanly, plain text extraction and a small language model (SLM) can handle it; if not, it goes to OCR, a vision-language model (VLM) or a larger model. The routing signal has to be computed before inference and cost little next to the inference it saves. A natural choice is how structurally complex a document looks. We test whether that signal predicts whether cheap text extraction will lose content. We build a five-tier rubric on which annotators judge, from the visible layout alone, how hard a document will be for automated extraction, and double-annotate 90 born-digital PDFs from five document families (weighted Cohen's kappa = 0.56 on a first independent pass). MSRI (Multimodal Structural Richness Index), a closed-form layout score computed with pdfplumber in a median 0.8 s per document on a CPU, reaches leave-one-out kappa = 0.38, statistically tied with XGBoost (0.33) and a raw layout-box count (0.37); a 3B zero-shot VLM scores 0.06 and runs about 280 times slower on a 139-page filing. In a pre-registered experiment we then measure how much text pdfplumber loses against a Docling reference checked on 30 sampled pages. Neither MSRI nor the human ratings predict it. Spearman's rho with 4-gram sequence loss is -0.22 for MSRI (95% CI -0.43 to -0.003; the upper bound reaches zero after a disclosed markup correction) and -0.06 for the human tiers. SEC 10-K filings, rated among the most complex, lose 2.5% to 7.4% of their word sequence; arXiv papers lose a median of 51%, mostly because on 32 of 47 the extractor drops the spaces between words, a failure found at every complexity tier. Since text lost at extraction never reaches the model, we argue that a router should choose the extraction path from a direct quality signal before it chooses between small and large language models. 

---
# FreeGround: Unifying 3D Free-Space and Object Grounding with Gaussian Mixture Models 

**Authors**: Omar Alama, Rajesh Padgilwar, Anthony Tan, Omid Alizadeh, Sebastian Scherer, Luca Carlone  

**Link**: [PDF](https://arxiv.org/pdf/2612.14271)  

**Abstract**: Grounding natural language in 3D space is a key enabler for embodied intelligence, augmented reality, and other computer vision applications. Yet 3D grounding methods mostly focus on objects, and fail to ground free space and surfaces (e.g., "the space behind the sofa"), which are crucial for search, cleaning, and object placement tasks. The few methods for free-space grounding predict points in a single image, thus failing to reason beyond occlusions. We present FreeGround, a multi-modal large language model that unifies grounding of free space, surfaces, and objects in 3D from multi-view images, by predicting a 3D Gaussian mixture density over the scene. To train FreeGround, we build a scalable data generation pipeline over annotated 3D scans and create a dataset of 3.2M question-density pairs. In extensive experiments, we show that FreeGround provides a unified solution for 3D free-space grounding, object grounding, and 2D pointing. On 3D free-space grounding, FreeGround outperforms strong agentic methods by +22%. It also reaches 63.5 Acc@0.25 on ScanRefer without object proposals, a new state of the art among RGB-only methods. 

---
# Variance-Aware Sequence Policy Optimization 

**Authors**: Fangxun Shu, Yue Liao, Lei Zhang, Yongjie Ye, Haiyang Guo, Gengyuan Liu, Liang Xiao, Shuicheng Yan, Julian McAuley, Chao Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.14253)  

**Abstract**: Eliciting complex visual reasoning capabilities in VLMs via Reinforcement Learning is uniquely challenging due to the extreme heterogeneity of multimodal prompts. Existing policy optimization algorithms such as DAPO and GSPO fundamentally rely on static mechanisms to constrain policy updates. We identify this as a critical \textit{Static Dilemma}: applying the exact same clipping range across all prompts completely ignores the drastic variations in task difficulty. Consequently, this rigid boundary truncates valuable exploration on complex tasks, while failing to suppress noisy updates on simpler ones. To address this, we propose Variance-Aware Sequence Policy Optimization (VA-SPO), a dynamic RL framework that replaces rigid constraints with a variance-aware, asymmetric clipping mechanism. Utilizing Policy Ratio Variance ($\sigma_r$) as a real-time confidence monitor, VA-SPO dynamically expands the upper clipping bound for positive advantages to secure rare, correct reasoning paths during high-variance exploration. Conversely, it strictly compresses the lower bound for negative advantages to rigidly filter out incorrect reasoning. Extensive experiments on Qwen3-VL models (2B and 8B) across challenging benchmarks (MathVision, MathVista, DynaMath, and WeMath) demonstrate that VA-SPO significantly outperforms standard static baselines, including DAPO and GSPO, establishing a new algorithmic paradigm for visual reasoning. Our code is publicly available at this https URL 

---
# How Many Failures Make a Problem Hard? Sampling-Aware Filter-by-Failure Benchmark Construction 

**Authors**: Abhishek Anand  

**Link**: [PDF](https://arxiv.org/pdf/2612.14233)  

**Abstract**: A common way to build a hard benchmark is to keep only problems a reference model fails. When the model samples its answers, one failure is weak evidence: on four open-weight models and up to 2,400 integer-key math problems, at 4k-8k token budgets where most failures are truncations, the reference model's accuracy on the kept set with fresh attempts, which we call the residual accuracy, is still 15-24% on mixed pools (34% for one model on MATH-500 alone), and four failed attempts leave 4-5% (10%). Filtering below the evaluation token budget raises it: after one failed attempt at 4k tokens, the two thinking models score 41-45% at 8k. After $n$ failed attempts the residual accuracy is the discrete hazard of the pass@$k$ curve, so it can be estimated by a ratio of unbiased pass@$k$ estimates or a zero-inflated Beta-binomial (ZIBB) fit; on fresh attempts from a new seed (three models) the formula-free estimates are within 0.006 of the measured values, though lower at most $n$ for two of them. With matched settings, four to five failed attempts reach 5% on our mixed pools at the main token budgets as point estimates (four to eight if the upper end of a nominal 95% interval must be at most 5%); at 32k tokens (16k for one; two seeds each) the point estimates are six to seven, a rule rise clear for one of three models. The rules cover only the reference model and the pools they were estimated on. The effect persists with thinking disabled and for a 32B model (both at 4k), at temperature 1.0 and at 16k-32k tokens, where it is clearly larger after one failure for two of three models. Smaller targets depend on problems with small but nonzero solve rates, which 8-16 attempts cannot resolve; with 128 attempts on the rarely solved problems, partly model-based hybrid estimates of the 1% rule have nominal 95% intervals (coverage unchecked) that include the ZIBB's extrapolation. 

---
# What Does a Frozen Encoder Cost? A Paired, In-Domain Test of Language Adaptation on Child Head-Camera Video 

**Authors**: Yue Yu, Jingqi Liu, Yun Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14144)  

**Abstract**: Comparisons that place child-trained vision encoders far behind web-trained ones at word learning keep the encoder frozen. We measure what freezing costs. On BabyView head-camera video, we adapt a child-trained encoder with LoRA on the utterance-frame pairs that two VLM judges mark as referential, and compare it with a frozen control: the same pipeline with the encoder frozen, read out with the best of four frozen readouts. Both arms are scored on SAMEHOME, whose foils all come from the target child's own videos: with foils from other children, a scorer that sees only the home of each image reaches 41.3% at 25% chance. On these in-domain items, whose targets the same judges proposed, adaptation gains +7.1 points on new videos from the recording days of training children and +6.6 on 14 new children (registered tests, five seeds). The gain remains under a retrained readout and in an encoder pretrained without any test data. On the 500 targets that two annotators confirmed, the gain is +3.8 [-0.6, 8.2]. Under a trained word readout, adaptation does not close the gap: a web-trained encoder gains from the same adaptation and, even frozen, leads the adapted child-trained one. With class-mean prototypes, which need no readout training, the frozen child-trained encoder is level with or ahead of the frozen web-trained one. Accuracy on object photographs does not change detectably. An adaptation gain in this setting should be measured against a frozen control of the same pipeline, with foils from the target's own home. 

---
# KVBytePack: Diagnosing Byte-Level Prompt-Cache Breaks and Modeling Byte-Exact KV-Cache Compression 

**Authors**: Yu Mao  

**Link**: [PDF](https://arxiv.org/pdf/2612.14019)  

**Abstract**: Multi-turn AI agent loops repeatedly send large static system instructions, tool schemas, and conversation prefixes across turns. Minor serialization changes -- such as jsonb key reordering, per-request timestamps or UUIDs at byte zero, shifting sliding windows, lone content-block array flips, or omitted Anthropic cache_control breakpoints -- silently drop prompt-cache hit rates from 75-90% to 0% without raising errors. We present KVBytePack (v0.5.0), a zero-dependency Python SDK, CLI, local dev proxy, and CI action that pinpoints the exact byte offset where multi-turn prompts diverge and applies deterministic fixes before requests reach the model. Together with our built-in 10-turn agent demo, synthetic multi-turn reproductions of six open-source GitHub issues cover all seven taxonomy break codes: kvbytepack fix automatically resolves five issues (lifting hit rates from 0.00%-66.14% to 75.81%-86.88% with zero remaining breaks), while kvbytepack audit flags unfixable sliding-window trimming on the sixth (73.29% observed vs. 79.28% manual chunked compaction ceiling). KVBytePack also includes an optional byte-exact KV-tensor codec (KVZ1) and a serial offload ROI model grounded in paired CPU encode+decode benchmarks: byte-plane splitting with channel transposition lifts median Zstandard-1 compression across 50 Qwen BF16 cells from $1.29\times$ to $1.60\times$ ($1.71\times$ best-of-suite), while 96 Qwen2.5-0.5B BF16 records establish break-even thresholds against bare raw Zstd-1 of 0.054 GB/s (128 tokens) and 0.100 GB/s (512 tokens) when complete-record CPU framing is counted. 

---
# Decoupled Dual-Consumer Manifold Distillation: Accelerating Frozen Hierarchical Speech Models 

**Authors**: Yixuan Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.13983)  

**Abstract**: Serial residual vector quantization (RVQ) decoding takes 65% of static-KV CUDA graph latency in Qwen3-Omni-30B-A3B, 82% in Sesame CSM-1B, and up to 89% under fused vLLM-Omni Talker decoding. Naive truncation breaks closed-loop generation; single-space resynthesis and isotropic L2 bridges degrade at shallow depths. Jacobian analysis identifies two causes: consumers respond on low-rank slices (1.9-36.4x effective-rank compression) with 33%-93% disjoint subspaces, while 90%-98% of dropped variance is unpredictable ($R^2 < 0.10$), shrinking L2 norms to 0.33x. We introduce DCMD-Bridge, pairing two stateless single-frame heads with optional frozen linear anchors trained via end-to-end nonlinear distillation through each frozen consumer. With pretrained weights frozen, each truncated frame compiles into a single full-frame static CUDA graph. On Qwen3-Omni, K=4 accelerates standalone graphs 1.9x and fused vLLM-Omni Talker decoding 2.1x-2.8x with near-native automated quality on bilingual (4.20 vs. 4.27 UTMOS; 3.8% vs. 3.3% word/character error rate, ERR) and zero-shot multimodal speech (4.18 vs. 4.25 UTMOS; 0.8% ERR). On 32-codebook CSM-1B across 31 unseen speakers, K=8/4 reach 2.5x/3.3x speedups, outperforming tuned L2 MLPs by up to +1.93 UTMOS; omitting only the backbone anchor (Asym-Skip) cuts bridge weights, eliminates runaways (100% EOS), reaches 3.74/3.52 UTMOS (3.76 native; 2.25%/1.72% WER), and transfers zero-shot to expressive bilingual prosody and 3-turn conversations. 

---
# A Systematic Study of Dysarthric Speech Recognition across Etiologies and Severity Levels 

**Authors**: Elias Naske, Ling Sun, Ben Glidden, Shuju Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.13859)  

**Abstract**: Automatic speech recognition (ASR) has achieved remarkable accuracy on typical speech. However, performance degrades substantially for speakers with motor speech disorders. This performance gap directly limits the assistive and downstream applications where ASR is needed most. In this work, we present a systematic study of ASR for dysarthric speech using the Speech Accessibility Project dataset, which contains speech from five etiologies: amyotrophic lateral sclerosis (ALS), cerebral palsy, Down syndrome, Parkinson's disease, and stroke. We evaluate two architectures, Token-and-Duration Transducers (TDT) and RNN-Transducers (RNNT), under both low-rank adaptation and full fine-tuning, augmented with multi-task learning over etiology and predicted severity labels to capture different populations alongside speech intelligibility and naturalness. Our best system achieves a word error rate (WER) of 15.54%, representing a 31.8% relative reduction from the 22.78% pre-trained baseline. Beyond benchmark performance, we conduct a detailed error analysis across disorder etiologies and severity levels, examining WER with and without disfluencies, frequent confusion pairs, insertion and deletion errors, as well as performance degradation on typical speech. These analyses provide diagnostic insight into how different approaches generalize across speaker populations, illuminating practical directions for future work on accessible ASR. 

---
# The Kate Chopin experiment: comparing generative AI and human creative writing fictional narrative processes 

**Authors**: Paul Williams, Carlos Gómez-Rodríguez  

**Link**: [PDF](https://arxiv.org/pdf/2612.13802)  

**Abstract**: This project aims to understand the underlying process by which humans and Large Language Models (LLMs) undertake complex creative writing tasks. Using a series of semi-structured interviews with ten human writers who write a specific story, and an analysis of how four generative AI LLMs `create' the same story, this project seeks to explore similarities and differences in how humans research and produce creative works, and how AI LLMs generate simulacra of creative works, in order to further understand how human creative processes and AI generative production operate. The results show that there are fundamental differences in AI and human creative writing processes, and that anthropomorphic linguistic agency is falsely attributed to LLMs. Human creative processes are varied and eclectic, sometimes illogical and non-linear, but humans could use some of the techniques used by LLMs as labor-saving shortcuts to what is sometimes a laborious and time-consuming procedure. 

---
# Async Attention 

**Authors**: Jonas Knupp, Sohir Maskey, Philipp Scholl, Kristian Kersting  

**Link**: [PDF](https://arxiv.org/pdf/2612.13771)  

**Abstract**: Long-context LLM decoding is slow and memory-intensive since layers wait for attention to read a growing KV cache that fills scarce GPU memory. We introduce asynchronous attention (async attention), which delays the use of attention outputs to later steps, taking attention off the critical path. During decode, async attention can run in parallel with subsequent layers, be batched across adjacent tokens to share KV-cache reads, or run as sparse attention/retrieval on CPU over an offloaded KV cache / vector database, hiding its latency while keeping GPU memory usage constant. Prefill and sequence-parallel training are not sped up. We run controlled ablations at a scale of ~12B-parameter MoEs and ~3.5T training tokens. Average accuracy drops by 0.3 percentage points. In exchange, across context lengths of 128k-10M, async attention reduces the attention decode latency by 1.9-4.9x (dense on GPU), 3.3-7.5x (sparse on GPU), and at least 52-124x (sparse on CPU). 

---
# DBCooker: A Database Kernel-Specialized Coding Agent Harness 

**Authors**: Wei Zhou, Xuanhe Zhou, Qikang He, Guoliang Li, Bingsheng He, Chao Peng, Yun Lin, Fan Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.13739)  

**Abstract**: Database kernels continuously incorporate new built-in functions to support diverse applications. Synthesizing these native functions is highly complex, as it requires identifying multiple internal units, placing them in the correct source files, and reusing specific internal references. Although recent advancement in LLM-based coding agent frameworks (harnesses) exhibit superior capability, they are typically general-purpose and struggle with the massive and highly coupled database kernel repositories. To address this, we demonstrate DBCooker, a database kernel-specialized coding agent harness. DBCooker offers three core functionalities: (1) Kernel Dependency Inspector, which enables users to inspect internal units and cross-file references via hybrid declaration collection, distinctive unit identification, and cross-unit reference analysis; (2) Interactive Synthesis Planner, which constructs high-level implementation plans through progressive code synthesis and three-stage code validation, allowing developers to verify and refine plans before execution; and (3) Progressive Debugging Workspace, which integrates with database-specific pipelines to provide efficient feedback and adaptive repair, powered by techniques such as operation-as-tool abstraction and memory-augmented orchestration. Conference attendees will experience how DBCooker seamlessly transforms high-level SQL function requests into validated, kernel-ready code for mainstream databases (e.g., SQLite, PostgreSQL, DuckDB). Please refer to source code available at: this https URL 

---
# EdgeEnergyBench Technical Report: Power-Trace Alignment and Energy-Efficiency Analysis for Heterogeneous Mobile SoCs 

**Authors**: Huan Yang, Yudong Zhao, Kangqi Wei, Yu Mao, Deyu Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.13725)  

**Abstract**: On-device AI is increasingly deployed on battery and thermal-constrained mobile systems, making energy efficiency a first order concern. Existing benchmarks report latency, throughput, or aggregate energy, but they offer limited support for explaining why one framework-backend-device deployment consumes less energy than another. We present EdgeEnergyBench, an explainable energy benchmark for on-device AI, together with EEProfiler, a measurement tool for external power-system trace alignment and accelerator-side Performance Monitoring Counter (PMC)/kernel collection on heterogeneous mobile SoCs. This benchmark-plus-tool combination standardizes deployment-level comparison across representative vision, audio, and LLM workloads while providing the low-level evidence needed for diagnosis. Across three mobile/edge platforms and mainstream inference frameworks, we show that deployment energy cost is highly configuration-specific: mature accelerator paths can offer large reductions,but backend maturity, kernel coverage, quantization choices,and DVFS policy strongly shape the final operating this http URL synchronized traces then serve as demonstrations of explainability, exposing stage-dependent LLM quantization and DVFS behavior as well as kernel hotspots that can guide compiler and runtime optimization. 

---
# Effective Dimension of Natural Language Representations 

**Authors**: Fatemeh Lalegani, Robert Mann, Eric De Giuli  

**Link**: [PDF](https://arxiv.org/pdf/2612.05597)  

**Abstract**: Word embeddings represent the rich structure of human language in high-dimensional vector spaces, although not all dimensions may contribute independent information. Here, we develop an embedding-based probabilistic context-free grammar (PCFG), inspired by the random language model (RLM), to identify the effective dimension of word-embedding spaces. We first validate the approach on synthetic data with a planted effective dimension and show that the model recovers the imposed dimensional structure with good accuracy. We then apply the framework to GloVe embeddings, using their geometry to construct the latent and surface components of the grammar. Inspired by the observables used in the RLM to characterize its phase transition, we examine how these observables change with increasing embedding dimension and identify the onset of their saturation. We define this saturation scale as an effective dimension, beyond which additional dimensions produce only limited changes. Our approach connects the geometry of word embeddings with the statistical structure of a generative grammar and provides a means of distinguishing informative dimensions from additional dimensions that contribute little new information. 

---
