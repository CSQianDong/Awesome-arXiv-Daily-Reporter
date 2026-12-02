# When Budget Forcing Fails: Forced "Wait" Extensions Add Little Beyond the Token Cap and Run-to-Run Noise 

**Authors**: Luis Leal  

**Link**: [PDF](https://arxiv.org/pdf/2612.02436)  

**Abstract**: Budget forcing, introduced with s1, controls a reasoning model's thinking in two ways: it caps thinking at a token budget, and it extends thinking by suppressing the end-of-thinking delimiter and appending "Wait". The extension is credited with raising AIME 2024 accuracy of s1-32B from 50.0% to 56.7%. Prior work has already reported that most of the scaling comes from the cap and that forced extension is unreliable; we do not claim that as new. We measure how large the extension effect is and how much of what single runs show is noise, using about 410,000 generated answers from ten open models and a paired re-analysis of the s1 authors' released outputs. (i) With s1-32B on 150 competition problems and four runs, where each forcing level continues the same trace, four forced Waits change accuracy by +0.67 points (95% CI [-0.67, +2.00]) for 28% more thinking tokens: equivalent to zero within a pre-specified +/-5-point margin, and excluding a gain of the published size. (ii) On the same traces, cutting thinking at 2,000 tokens costs 10.8 points [7.3, 14.7]: the scaling curve is a truncation curve. (iii) In the authors' own files the headline gain is two problems of 30 (exact p=0.50), and none of 42 forcing comparisons is significant. (iv) Across six reasoning models at an 8,192-token budget the effect is small and positive (+1.24 points [+0.62, +1.89]), comes from two models, and changes sign with how capped traces are scored. (v) Identical greedy requests flip the grade of 3-7% of reasoning-model answers, and a simulated 30-problem study reports a gain of at least 6.7 points 6% of the time with paired traces and 23% with separate runs when the true effect is +0.67. Forcing fails clearly in one case, a small distilled model driven to loop until the cap; elsewhere it mostly does little, at a cost. Our pipeline does not reproduce the published s1-32B baseline, a limit we discuss. 

---
# Tagging Accuracy Analysis on Part-of-Speech Taggers 

**Authors**: Semih Yumusak, Erdogan Dogdu, Halife Kodaz  

**Link**: [PDF](https://arxiv.org/pdf/2612.02391)  

**Abstract**: Part of Speech (POS) Tagging can be applied by several tools and several programming languages. This work focuses on the Natural Language Toolkit (NLTK) library in the Python environment and the gold standard corpora installable. The corpora and tagging methods are analyzed and com- pared by using the Python language. Different taggers are analyzed according to their tagging ac- curacies with data from three different corpora. In this study, we have analyzed Brown, Penn Treebank and NPS Chat corpuses. The taggers we have used for the analysis are; default tagger, regex tagger, n-gram taggers. We have applied all taggers to these three corpuses, resultantly we have shown that whereas Unigram tagger does the best tagging in all corpora, the combination of taggers does better if it is correctly ordered. Additionally, we have seen that NPS Chat Corpus gives different accuracy results than the other two corpuses. 

---
# Investigating Soft Evasive Refusal in LLMs: Distractors Push Models Toward a Steerable Direction 

**Authors**: Jiaojiao Han, Sheldon Yu, Mingyu Jin, Wujiang Xu, Julian McAuley  

**Link**: [PDF](https://arxiv.org/pdf/2612.02348)  

**Abstract**: Even when every supporting passage is in context, language models sometimes leave multi-hop questions unanswered, claiming information is missing, listing steps they never carry out, or staying this http URL call this behavior soft evasive refusal (SER).Accuracy and refusal-phrase detection miss SER, which leaves open how it arises inside the model and what triggers it. We investigate SER in Llama-3.1-8B-Instruct on MUSIQUE through its internal state before it answers. A judge labels natural responses as SER or diligent, and the difference between the two groups' internal states defines the SER direction. We find that SER is visible before the model writes, as this direction predicts SER on new questions and steering along it raises SER far more than a random direction of the same size. The readout replicates on 180 further questions and in Gemma-2-9B and Llama-3.2-3B, and it still predicts wrong answers when the prompt forbids claims of missing information. Without steering, four distractor paragraphs push the model toward the direction and raise SER on 150 questions from 19% to 31%, whereas filler text of the same length does neither. Distraction can therefore stop a model from attempting an answer, in addition to corrupting its reasoning. Failures caused by distractors are fragile, as steering away and other perturbations repair many of them. The direction also shares a component with justified abstention, which means that any repair of SER must separate the two. 

---
# Symbolic Category Entropy: A New Entropy Metric for Order-Sensitive Narrative Semantics 

**Authors**: Michael Kurian, Carlos Monroy  

**Link**: [PDF](https://arxiv.org/pdf/2612.02310)  

**Abstract**: Many existing Natural Language Processing (NLP) methods described as semantic fail to detect the destruction of meaning when text is shuffled, exposing a discriminant validity gap in computational semantics. We introduce Symbolic Category Entropy (SE or S$\Sigma$, a metric that information-theoretically measures motif concentration. Motifs are defined as semantic categories indexed by certain tokens (words or phrases). Symbolic Category Entropy tracks an important theoretical construct for semantics: the narrative semantic motif structures theorized by Lubomir Dolezel. A Shuffle Test is applied to seven widely-used NLP methods and to SE on two datasets, Genesis 1-3 (KJV) and Tolkien's The Fellowship of the Ring. No comparison method achieves Strong detection (d >= 1.5) on sentence-shuffle; SE is the only method to do so (d = 1.70, LOTR), and the only method achieving Strong on both word-shuffle and sentence-shuffle simultaneously. Symbolic Category Entropy is quantified via Cohen's d on the per-window $\ell_2$-norm of the S$\Sigma$ KL-contribution vector and visualized using heatmaps. SE consistently shows distinguishable outputs that contrast original, word-shuffled, and sentence-shuffled versions of corpora. This demonstrates order-sensitive semantic measurement where all seven comparison methods fall short. 

---
# FairSummEval: Unified Evaluator for Fairness in Abstractive Multi-document Summarization 

**Authors**: Olubusayo Olabisi, Yufei Tao, Ameeta Agrawal  

**Link**: [PDF](https://arxiv.org/pdf/2612.02306)  

**Abstract**: Large Language Models (LLMs) have grown in popularity in recent years and are known for their ability to generate output in various forms. Text summarization is one of the uses of LLMs that have been highly beneficial to users. Given the millions of training parameters that go into training LLMs, they have achieved remarkable success in generating summaries of good textual quality, but not so much in fairness of multi-document sets written by diverse authors. We define four major fairness dimensions that should be passed down from source document to summary, to preserve the integrity in terms of diversity of the source document, and propose a unified metric FairSummEval for evaluating fairness in summarization without relying on input group distribution or proportion. To test the effectiveness of our proposed metric, we introduce a controlled set framework for metric validation since human perception of fairness is known to be subjective. We compare our metrics with other fairness metrics, and our results show that despite needing no attribute label or group distribution, our proposed metric is more consistent in evaluating fairness of summaries on both structured and unstructured data across multiple domains. 

---
# SkillVec: Extracting Composable Skills via Weight-Space Editing 

**Authors**: Rituraj Sharma, Noah Provenzano, Tu Vu  

**Link**: [PDF](https://arxiv.org/pdf/2612.02295)  

**Abstract**: General-purpose LLM agents are increasingly expected to perform complex tasks that necessitate combining multiple specialized capabilities, which may be learned independently. While parameter-efficient adaptation methods such as LoRA offer a practical way to internalize individual skills as lightweight parameter updates, these adapters are not necessarily composable---directly combining them often suffers from negative interference. We introduce SkillVec, a method for extracting skill representations from independently trained LoRA adapters that naturally support composition. Our approach exploits the asymmetric structure of LoRA weight updates to remove sensitivity to common input directions and, when multiple training runs are available, preserve output directions that are consistently learned across these runs. Each skill vector is extracted independently and can be combined with others through simple addition without further training or coordination. We evaluate the effectiveness of SkillVec by composing a set of six diverse skills across six open-weight language models. SkillVec attains an average score of 70.5%, outperforming the strongest evaluated model merging baseline by 9.2 points while retaining approximately 96% of the base models' original performance on general knowledge and reasoning benchmarks. Furthermore, we demonstrate that independently trained telecom-support and multilingual skills can cooperate within a joint task (i.e., operating telecom tools and communicating in a specific language), achieving higher joint success than both merging baselines and joint multitask training across the base models we evaluate on. 

---
# Cognitive-Biometric Recognition from Language Usage: A Feasibility Study 

**Authors**: Neeti Pokhriyal, Kshitij Tayal, Ifeoma Nwogu, Venu Govindaraju  

**Link**: [PDF](https://arxiv.org/pdf/2612.02279)  

**Abstract**: We propose a novel cognitive biometrics modality based on written language-usage of an individual. This is a feasibility study using Internet-scale blogs, with tens of thousands of authors to create a cognitive fingerprint for an individual. Existing cognitive biometric modalities involve learning from obtrusive sensors placed on human body. Our modality is based on the characteristic pattern of how individuals express their thoughts through written language. The problems of cognitive authentication (1:1 comparison of genuine versus impostor) and identification (1:n search) are formulated. We detail the algorithms to learn a classifier to distinguish between genuine and impostor classes (for authentication) and multiple classes (for identification). We conclude that a cognitive fingerprint can be successfully learnt, using stylistic (writing style), semantic (themes), and syntactic (grammatical) features extracted from blogs. Our methodology shows promising results (with 79% as the area under the ROC (AUC) in case of authentication). For identification, the individual class accuracies are up to 90%. We performed stricter tests to see how our system performs for unseen user, and report accuracies of 72% (genuine), and 71% (impostor). Such a study lays the groundwork for building alternative cognitive systems. The modality, presented here, is easy to obtain, unobtrusive and needs no additional hardware. 

---
# Understanding the Impact of Label Space Design in Named Entity Recognition 

**Authors**: Rafael Oleques Nunes, Dennis Giovani Balreira, Joel Luís Carbonera  

**Link**: [PDF](https://arxiv.org/pdf/2612.02263)  

**Abstract**: Standard neural NER models jointly predict entity boundaries and types in a single label space. Our main study compares this approach with a two-stage pipeline and a single-encoder multi-task model on 11 Portuguese corpora. A complementary evaluation on 11 English corpora examines whether the main findings also hold beyond Portuguese. Both factored models improve macro-F1 by about six points over joint tagging, with statistically significant gains in each collection. Larger Pipeline gains are associated with less frequent entity types, and the multi-task results show that the improvement is also obtained with a single encoder. Separating the stages also helps explain where errors arise and motivates span verification, which improves mean F1 in both collections. English error analyses reveal a trade-off: verification reduces spurious spans but misses more entities. These findings show how label-space design affects performance across entity types and how examining individual stages can guide further improvements. 

---
# The semantics of grammatical features as an indicator of students' performance in Critical Online Reasoning tasks in economics 

**Authors**: Walter Bisang, Alexander Mehler, Patryk Czerwinski, Maxim Konca, Jeremias Graf  

**Link**: [PDF](https://arxiv.org/pdf/2612.02158)  

**Abstract**: Linguistic features play a significant role in models of text comprehension and multiple text comprehension. This study takes a novel perspective on linguistic features by specifically focusing on selected semantic grammatical features whose functions are directly related to the skills required in scenarios of online reasoning by students. Students need to evaluate the truth and credibility of online information and synthesize or reconcile information obtained from different sources. Evaluating information can be facilitated by the use of features from the semantic domains of modality (the truth status or necessity of a proposition), irrealis/mood (its reality status or hypotheticality) and evidentiality (indicating its direct or indirect source). Synthesizing or reconciling information can be associated with the use of conjunctions (e.g. if, because) for establishing semantic relations between individual clauses and weighing them against each other.
The data are from scenario-based tasks. Undergraduate students were asked to write responses of about 200 words on the basis of unrestricted internet search. A sample of 100 responses from a domain-specific task in economics was analyzed qualitatively and quantitatively. The study examined correlations between the scores assigned to students' task responses with the use of individual grammatical features from the selected semantic domains. The main results are: First, the quantitative analysis showed significant correlations that highlight the potential of the linguistic modeling of these features for assessing students' critical reasoning skills. Second, the qualitative analysis revealed that the scoring cannot be explained solely by frequency of use. It should also be explained by variation in the use of different markers and specific patterns of feature combination when constructing coherent argumentative texts. 

---
# Do Models Fail to Understand Images, or Do Benchmarks Fail to Understand Models? Probing Image Utility and Understanding in MNER 

**Authors**: Shakib Yazdani, Bela Gipp, Jan Philip Wahle  

**Link**: [PDF](https://arxiv.org/pdf/2612.02145)  

**Abstract**: Research on multimodal named entity recognition (MNER) has largely focused on methods for resolving image-text mismatch, often reporting that text-only baselines are not competitive and that multimodal models lack visual understanding. We argue that this conclusion is partly an artifact of task design. We revisit the role of the visual modality using six multimodal large language models (MLLMs), comparing text-only, image-only, and image+text inputs on three datasets. Our results show that images barely affect performance in these textually dense Twitter datasets. Across three popular multimodal benchmarks, namely Twitter15, Twitter17, and MNER-MI, we find that textual examples are usually sufficient to identify entities, and only a small fraction of examples contain images necessary for disambiguation. Replacing an image with a random one leaves model performance essentially unchanged, and image-text fine-tuning improves only marginally over text-only, indicating that models rely on image content far less than assumed. A human study on 500 samples confirms that more than ninety percent of the images are not necessary for MNER, with only a small subset adding signal. 

---
# Tiny Malaysian Speech-to-Text 

**Authors**: Husein Zolkepli  

**Link**: [PDF](https://arxiv.org/pdf/2612.02114)  

**Abstract**: Malaysian speech mixes Malay, English, Mandarin and Tamil. Recognisers that handle it are large and need a GPU. We train a small recogniser that runs on one CPU core. It is a Zipformer encoder with a CTC head and a transducer head. The two released models have 36.1M and 40.4M parameters and are under 50 MB with 8-bit weights. The training set has 4,071 hours of speech. A fine-tuned Whisper large-v3, used only through its API, transcribed 80% of it, and we keep its transcript only where it was confident. Every transcript is normalized to one written form, and 45% of training clips pass through a simulated telephone line. On a public Malaysian benchmark the first release has a word error rate of 10.2% with the transducer and 14.2% with CTC. The best Whisper-family model under 50 MB has 27.0%, and the teacher has 10.7%. In an ablation, the teacher's transcripts of podcasts and video carry the benchmark, and the human labels carry Mandarin, Tamil, Malay dialects and telephone calls. The same weights also stream. Averaging the weights of short continuations beat the best single run on almost every test set. Mixing new audio into the old data and averaging again gave the current release. It has 9.6% on the benchmark, and 13.8% in 320 ms chunks with a median word latency of 425 ms. The CTC model transcribes 60 seconds of audio per second on one core. Both models are at this https URL. 

---
# CHAIR2: Learning Which of a Model's Answers to Trust from Designed Questions 

**Authors**: Ao Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.02088)  

**Abstract**: Our earlier method, CHAIR, chooses among the candidate answers a benchmark provides: it reads each candidate's score at every layer of a frozen language model and fits a small classifier on a few labelled questions of that benchmark. CHAIR2 carries this idea to a small model that reasons on a new task, where the candidates are the model's own sampled solutions and no labels exist. Two things have to change. First, CHAIR's readout does not suffice: while the model reasons, the readout moves towards the answer the model is about to give, right or wrong. CHAIR2 therefore fits its classifier on the hidden states of several layers to score how likely a finished solution is correct. Second, the labels come from designed questions whose answers a program computes: the frozen model answers 1,200 of them and every solution is graded automatically. On a new task the scores weight each of eight sampled solutions and the answer with the largest total weight is returned; decoding is unchanged and no target-task label is used. Across four small models and 23 model-task settings, this improves accuracy over majority voting by 2.13 percentage points (95% interval 1.6 to 2.7), about two thirds of the 3.25 points obtained with target-task labels; restricted to output probabilities, the same procedure gains 0.36. The gain comes from questions that require derivation, not recall, and grows with their number more than with their selection. It is largest on arithmetic and logic and no better than a shuffled-label control on knowledge-dependent tasks; on three settings added later it is clear only on coin flipping, which one type of designed question mirrors. We evaluate the scores by the answers they select, not as calibrated probabilities. 

---
# Not All Evidence Is Equal: Source-Sensitive Calibration in Large Language Models 

**Authors**: Sercan Karakaş, Yusuf Şimşek  

**Link**: [PDF](https://arxiv.org/pdf/2612.02065)  

**Abstract**: Large language models are increasingly used in settings where information must be evaluated not only for content, but also for reliability. This paper introduces a human-grounded evaluation of source-sensitive calibration in Turkish and English.\footnote{All data and code are available at: this https URL} Across hearer-side uptake tasks, we manipulate source reliability while holding propositional content constant, and test whether humans and LLMs adjust action-readiness judgments according to source trustworthiness. Turkish human participants show robust source sensitivity: they are substantially more willing to act on information attributed to high-trust sources than to low-trust sources, while Turkish evidential morphology itself does not independently affect uptake once the source is overtly specified. LLMs show weaker calibration. In Turkish, models partially register explicit source reliability, but the effect is much smaller than in humans and there is no reliable effect of the \textit{-DI}/\textit{-mIş} contrast. In English, models show small effects of both source reliability and the lexical marker \emph{apparently}, but no robust interaction between them. These results suggest that current LLMs encode source cues only partially and often fail to convert them into human-like judgments about when information is reliable enough to guide action. 

---
# Generative Curation Yields Bigger and Better Data for Pretraining LLMs 

**Authors**: Michael J. Ryan, William Held, Suhas Kotha, Yejin Choi, Diyi Yang, Percy Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.02061)  

**Abstract**: Modern large language models (LLMs) are pretrained largely on data curated from the internet. Because of the web's vast scale, pretraining relies on inexpensive curation: heuristic rules and classifiers to extract text from HTML and filter documents. We introduce Generative Curation with LLMs (GC-LLM), which replaces both stages with an LLM and a natural language specification of useful training data. The LLM follows the spec to transform raw HTML into training text or discard unsuitable documents. On a fixed pool of Common Crawl data, GC-LLM yields 13.5 times as many training tokens as DCLM and 1.3 times as many as Nemotron-CC. Across models with 157M, 1B, and 2.9B parameters and two LM evaluation suites, models pretrained on these tokens achieve lower bits per byte (bpb) than both baselines by up to 12.9%. To make this approach practical at web scale, we distill GC-LLM into a fast cascade comprising FastText, a 26M-param transformer, and a 68M-param BERT model, which we call Generative Curation with Cascade (GC-Cascade). GC-Cascade agrees with the LLM curator on 94.6% of filtering decisions and further reduces best observed bpb by 5.3-9.1% on 1B and 2.9B models. We use this cascade to construct Atlantic-CC, a 17.1T-token dataset, and release code and models to reproduce our data. 

---
# Grounding and Source Dependence: Complementary Alignment Scoring for S2ST Data Filtering 

**Authors**: Qixu Chen, Satoshi Nakamura  

**Link**: [PDF](https://arxiv.org/pdf/2612.02017)  

**Abstract**: Large-scale mined parallel speech corpora are crucial for end-to-end speech-to-speech translation (S2ST), but frequently contain global mismatches and local omissions that degrade S2ST performance but are not captured by a single utterance-level quality score. We decompose paired-speech alignment into two complementary likelihood-based criteria over discrete target units. The grounding score (GS) measures the likelihood gain from source conditioning over a target-only unit language model, while the source dependence score (SDS) aggregates the lower-tail likelihood change caused by masking local source windows. Separately adapted speech-to-unit models produce continuous, interpretable scores that are standardized and combined for data ranking. Experiments on CVSS-C and SpeechMatrix show improvements over unfiltered training, yielding gains of 1.19 ASR-BLEU on FR-EN and 2.19 ASR-BLEU on DE-EN. 

---
# Evaluating Sparse, Dense, and Hybrid Retrieval-Augmented Generation for Sinhala Question Answering 

**Authors**: Aneegha Thithiesha Mahabaduge, Nisansa de Silva  

**Link**: [PDF](https://arxiv.org/pdf/2612.01982)  

**Abstract**: Retrieval-Augmented Generation (RAG) can improve question answering by providing language models with relevant external context, but its effectiveness for Sinhala remains underexplored. This study evaluates sparse, dense, and hybrid retrieval strategies for Sinhala question answering across three datasets: SQAD, SiQuAD, and SinhalaMMLU. We compare BM25, dense retrieval using BGE-M3, and hybrid retrieval, alongside no-retrieval and oracle conditions where applicable, and evaluate downstream generation using three language models. On SQAD and SiQuAD, BGE-M3 substantially outperformed BM25, while hybrid retrieval achieved the strongest overall retrieval performance. Hybrid retrieval also generally achieved the best non-oracle generation performance across all three datasets. Paired bootstrap analysis found that 87 of 126 generation-level comparisons were statistically significant, with hybrid retrieval outperforming the no-retrieval baseline in all 27 comparisons. Oracle retrieval significantly outperformed hybrid retrieval in 16 of 18 comparisons where available, indicating that retrieval errors remain an important limitation. Human evaluation further highlighted the limitations of automatic lexical metrics for Sinhala answers. These findings demonstrate the importance of retrieval quality for Sinhala RAG. 

---
# Language models don't add up identities 

**Authors**: Nisarg Bhavsar  

**Link**: [PDF](https://arxiv.org/pdf/2612.01930)  

**Abstract**: Researchers increasingly ask language models to answer surveys as members of demographic groups, especially the small intersections that real surveys sample poorly. We ask what a model does with two identities at once. The identity budget measures it: regress how far an intersection's answers move from an unmarked baseline on how far each of its two features moves them alone, and add the coefficients, so that a model using both features fully scores two and one using a single feature scores one. On Indian intersections of religion, caste, region and gender, six instruction-tuned models from three families have budgets near one, while respondents to Pew's Religion in India survey have about 1.7; for Gemma 2 9B the gap is +0.888 [+0.745, +1.038]. Budgets estimated from sampled answers are biased by noise, so we calibrate each one against synthetic profiles with a known budget, passed through the same pipeline. The calibration also shows that sampling density matters: with one sampled answer per profile, models often copy a single-feature answer verbatim into the intersection, which pins that cell's budget at one. On the original study's US setup, Gemma 2 9B shows the same gap. 

---
# TranscribePsy-250M: Pareto-Optimal Multilingual Speech Recognition for On-Device Use 

**Authors**: Tianchi Liu, Nicholas Moratelli, Mohammadreza Zolfaghari, Khurram Azeem Hashmi, Rishabh Jain, Louis Lu, Chang Dae Park, Pengfei Wei, Amril Nazir  

**Link**: [PDF](https://arxiv.org/pdf/2612.01891)  

**Abstract**: In this technical report, we introduce TranscribePsy-250M, a family of compact multilingual speech recognition models for on-device use. TranscribePsy-250M-EU covers 25 European languages and uses CAFE, a feature distillation method with language-routed adapters. TranscribePsy-250M-EU-sub covers the eight languages of Multilingual LibriSpeech (MLS). We also release two on-device builds of each model: an 8-bit (Q8_0) GGUF model and a 6-bit palettized Core ML model for the Apple Neural Engine (ANE). All models are initialized by structured pruning of Parakeet-TDT-0.6B-v3 and trained by knowledge distillation on 564k hours of speech. TranscribePsy-250M-EU reaches a word error rate (WER) of 8.02 on the 16 English and multilingual test sets of the Open ASR Leaderboard, 6.58 on the MLS test sets of eight languages and 21.56 on the Common Voice v25 test sets of 24 languages, ahead of every model of similar size that we evaluate. TranscribePsy-250M-EU-sub lowers the first two to 7.50 and 5.87, and sets the new Pareto frontier of multilingual WER and model size on the official Open ASR Leaderboard. On six phones, the GGUF builds of both models run at a real-time factor of 0.026 to 0.075 and have lower latency and memory than all six other systems we compare. On the ANE, the Core ML build of TranscribePsy-250M-EU runs up to 403 times faster than real time. Compared with a state-of-the-art Core ML model, TranscribePsy-250M-EU-sub-coreml is better on every inference metric we measure. All models are released under the Apache 2.0 license. 

---
# The Temporal-Semantic Graph: Topological Modeling of Narrative Evolution in Political Discourse 

**Authors**: Patrick Giedemann, Pius von Däniken, Raquel Rodríguez-García, Mark Cieliebak, Gerold Schneider, Jan Milan Deriu  

**Link**: [PDF](https://arxiv.org/pdf/2612.01877)  

**Abstract**: We introduce the Temporal-Semantic Graph (TSG) framework for modeling political discourse as a topological structure over time. Given a corpus of timestamped messages, the TSG uses the Mapper algorithm from topological data analysis to construct a graph whose nodes are clusters of semantically similar messages within overlapping time intervals and whose edges connect clusters that share messages across adjacent intervals. The resulting graph organizes discourse into connected components that correspond to temporally coherent episodes, supports the induction of a user similarity graph from co-occurrence in semantic space rather than from interaction metadata, and enables cross-corpus event discovery through component matching. We apply the framework to U.S. Senate tweets from the 115th-117th Congresses, enriched with Narrative Policy Framework annotations (setting, characters, moral foundations) produced via a crowdsourcing-grounded LLM pipeline. The induced user communities recover the Senate's partisan structure without any voting or co-sponsorship data. A case study on the Tax Cuts and Jobs Act demonstrates the full analytical reach of the framework: cross-corpus matching identifies the event without manual annotation, the topological structure isolates it as a coherent discourse episode, community decomposition partitions its participants, and narrative annotations reveal how the same legislative event produces divergent moral framings across partisan lines. 

---
# Weighted Intra-Text Coherence as a Measure of Topic Models' Interpretability 

**Authors**: Kirill Zhgutov, Vasily Alekseev, Konstantin Vorontsov  

**Link**: [PDF](https://arxiv.org/pdf/2612.01863)  

**Abstract**: We ask which coherence measures identify models and topics that distinguish the subjects in a document. To measure intra-text coherence, we propose averaging association scores for nearby words in training texts, weighting each pair occurrence by the topic's posterior probabilities at both positions. We compared 24 models in each of seven corpora, including our RWGT-2026 collection of Russian Wikipedia articles labeled by subject. We averaged topic-level coherence over each model's 20 domain-specific topics. A large language model annotated 1,300 held-out documents. Word occurrences with the same subject label in a document formed a thematic chain. Eligible chains had at least two occurrences, sufficient vocabulary coverage, and defined topic probabilities. A topic led a chain if it alone had the highest mean posterior probability over the chain's in-vocabulary positions. Keeping that topic fixed, we took its mean in the chain it led and subtracted its highest mean in any other eligible chain of the document. For model consistency with the chain annotations, we averaged all defined differences. For a topic, we averaged those from chains it led. Across corpora, posterior-weighted normalized pointwise mutual information (NPMI) had the highest mean Spearman correlation with model consistency (+0.335). The mean was -0.254 for NPMI based on each topic's ten most probable words. We ranked topics within each model by coherence and consistency, then took the median correlation for each corpus. Cosine SemantiC, which compares the topic profiles of nearby words assigned to the same topic, had the highest mean of the seven medians (+0.241). In 982 of 999 shuffles of subject labels within documents, the mean model-level correlation for weighted NPMI fell below its observed value. For cosine SemantiC, the observed mean of the seven medians lay within the central 95% of the shuffled values. 

---
# DEBISS-eval: Expert-Annotated Assessment of Brazilian Portuguese Debate Data for LLM Evaluation 

**Authors**: Klaywert Souza, Cláudio Campelo  

**Link**: [PDF](https://arxiv.org/pdf/2612.01856)  

**Abstract**: This study addresses the automated assessment of debater performance in Brazilian Portuguese semi-structured academic debates. We introduce DEBISS-eval, an expert-annotated benchmark built upon the DEBISS corpus of 16 classroom debates, addressing the scarcity of evaluation resources for spoken debate data and for languages other than English. Five independent expert judges with backgrounds in Linguistics evaluated each debater across nine criteria, including argumentation, coherence, persuasion, engagement, and adaptability, achieving moderate to good inter-annotator agreement (ICC(2,k) = 0.806, ICC(3,k) = 0.915). Using this benchmark, we evaluate three commercial LLMs (GPT-4o, Gemini 2.5 Flash, and Claude Opus 4) across four instruction configurations ranging from unconstrained to rubric-based, with each condition repeated three times (576 API calls). The best configurations achieve Winners Accuracy of 0.69 and rank correlations up to $\rho = 0.74$ against expert consensus rankings, with LLM assessments aligning more closely with participant self-evaluations than with expert judgments. Instruction design showed a more pronounced effect on assessment quality than model selection, with the contrast between event-based and rubric-based approaches yielding the only statistically significant differences. Intra-run consistency analysis further revealed that commercial LLM APIs do not produce fully deterministic outputs even at zero temperature (mean intra-run $\tau = 0.83$). These findings underscore the potential of LLMs as auxiliary tools for debate assessment while highlighting the importance of instruction design and the need for evaluation resources beyond English. 

---
# Dr.EMO: De-biased Reward Optimization for Emotionally Expressive Text-to-Speech 

**Authors**: Haishu Zhao, Yuan Ge, Bingsen Zhou, Bingyu Liu, AoKai Hao, Kaiyang Ye, Junxiang Zhang, Chenglong Wang, Jingbo Zhu, Zhengtao Yu, Tong Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.01849)  

**Abstract**: Achieving natural and controllable emotional expression remains a key challenge in text-to-speech (TTS) synthesis. Reinforcement learning offers a promising approach through emotion reward optimization. However, such optimization relies on reward models that can reliably recognize emotions in synthesized speech. Since human-verified emotional labels for synthesized speech are scarce, existing methods typically employ speech emotion recognition (SER) models trained on real human speech as reward models. Yet, we identify a substantial misalignment between such models and human judgments on synthesized speech. To address this issue, we curate an open-source dataset of manually filtered synthesized speech with clear emotional expression and train a de-biased emotion reward model that better aligns with human judgments. Based on this model, we introduce this http URL, a post-training framework that integrates human-aligned emotion reward modeling with multi-objective group relative policy optimization to enhance emotional expressiveness while preserving general TTS capabilities. Experiments demonstrate that this http URL achieves state-of-the-art emotional expressiveness among the evaluated systems, with over 90% of synthesized utterances exhibiting clear emotional expression. Our findings highlight the importance of reliable, de-biased rewards for effective emotional TTS training. 

---
# UzBLiMP: A Benchmark of Linguistic Minimal Pairs for Uzbek in Three Alphabets 

**Authors**: Kattabek Norbaev, Javohir Matniyozov  

**Link**: [PDF](https://arxiv.org/pdf/2612.01807)  

**Abstract**: We are introducing UzBLiMP, a benchmark of 2,400 minimal pairs for Uzbek. A minimal pair is two sentences that are the same except for one small change that makes one of them grammatically incorrect. There are 16 grammar topics (phenomena) with 150 pairs each. Twelve follow the categories of TurBLiMP, a similar benchmark for Turkish, and four are designed by us. We took sentences from real Uzbek text (books, Wikipedia and legal codes), changed exactly one thing to make each ungrammatical, and had them checked by a native speaker. Five more native speakers judged a sample of 320 pairs and picked the correct sentence 99.2% of the time. Uzbek is written in Latin and Cyrillic, and a 2026 law introduced four changes in its Latin alphabet, so every pair appears in current Latin, Cyrillic and reformed Latin. We tested 43 open language models of up to 36 billion parameters for their knowledge of Uzbek grammar, including Uzbek-only models trained on four different amounts of data in their own alphabet, and we also asked 10 chat models such as GPT, Claude and Gemini directly. When a model's Uzbek training text is in only one alphabet, it loses 5.0 to 47.8 points on the same sentences in the other alphabet, but large multilingual models reach up to 97.3% in Latin and 98.1% in Cyrillic. Larger open models lose 6.8 to 18.0 points on the reformed alphabet, except one that was already near 50% accuracy (the score of random guessing), and it hurts far more in pairs where only the correct sentence contains a new letter. When a model does not know the grammar, its choices follow the number of tokens and familiar spellings, sometimes below chance, so a minimal pair can end up measuring spelling familiarity and length instead of grammar. When we ask frontier chat models to choose, they score at or near 100% in all three alphabets, including the reformed one. 

---
# Saidzoda-Uzbek-EmbeddingGemma-300M: Generated Questions Close the Gap on Generated Tests, Not on Belebele 

**Authors**: Tohir Saidzoda, Madina Abdusalomzoda, Abubakr Abdullozoda, Amin Jalilov, Faroiz Bobokhon  

**Link**: [PDF](https://arxiv.org/pdf/2612.01794)  

**Abstract**: The small open embedder EmbeddingGemma-300M, used as released, finds the right passage first for 59.7% of the Uzbek Belebele retrieval questions. We present Saidzoda-Uzbek-EmbeddingGemma-300M, the same model fully fine-tuned for one epoch on 223,773 pairs: Uzbek questions that our own language model wrote about source passages and that a second model checked, a small share of title-based questions, and English and Russian replay. On Belebele, the one test not written by our generator, recall@1 rises from 59.7% to 74.7% and recall@10 from 77.4% to 90.2%. Of the 194 models with a published MTEB score on the same test, our model scores above 153, among them OpenAI text-embedding-3-large (50.7%), and level with one; 40 score higher at recall@1 (42 on nDCG@10), at least 11 of them open models of up to 0.6B parameters, among them the released multilingual-e5-large-instruct and BGE-M3. We also scored 7 Uzbek embedders shared on Hugging Face with the same code in one run. Ours is ahead of the only other Uzbek EmbeddingGemma-300M fine-tune we found (45.7%, below the released model in that run) and of 5 of the 7 at recall@1, but behind a BGE-M3 fine-tune and behind e5-uz-v3, a smaller E5-base model with 278M parameters (79.6%), whose recall@10 interval does not overlap ours. On Uzbek Wikipedia questions written by our generator, recall@1 rises from 75.6% to 89.0%, within a point of multilingual-e5-large-instruct; this is consistent with generated test questions flattering a model trained on the same generator, though the two tests also differ in domain. The model also raises Kazakh and Kyrgyz Belebele, which it never saw in training, but not Tajik. All our Uzbek Belebele questions are in Latin script, so Cyrillic Uzbek retrieval remains untested. 

---
# TraceFaith: Evaluating Behavioral Dependence on Multimodal Reasoning Traces 

**Authors**: Kayler Tee, Hangwei Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.01762)  

**Abstract**: A vision-language model can explain a science answer by pointing to evidence in a diagram and stating how it supports the answer. The explanation may sound convincing, but reading it alone does not show how the model would respond if the stated reasoning changed. TraceFaith tests that response by separating visual and textual evidence, scientific principle, inference, and the claim linking the inference to an answer option. We edit specified fields, leave the others unchanged, and give the resulting trace to the same model in a separate run. Across four models and three multimodal science datasets, edits that change the meaning of the trace change the response in 55.5% of 14,064 matched comparisons, versus 0.9% for meaning-preserving paraphrases, a gap of 54.6 percentage points. Abstention accounts for most of this difference, but transitions to another answer option still exceed the paraphrase rate by 12.1 percentage points. In smaller experiments with two models, response changes persist when using the trace is optional. An LLM-as-a-judge misses 40.3% of the semantic edits that change a response in the primary analysis. These results characterize how models react to supplied reasoning, including when they abstain or select a designated distractor, rather than how they arrived at their original answers. 

---
# Sublanguage Alignment: A Linguistically-Grounded Evluation Method for Domain-Specific Text Generation 

**Authors**: Justin Hofenbitzer, Jacqueline Lammert, Bernhard Haller, Martin Boeker, Diego Frassinelli  

**Link**: [PDF](https://arxiv.org/pdf/2612.01747)  

**Abstract**: Domain-specific generation requires models to reproduce not only content but also the linguistic structure of specialized discourse; an ability overlooked by existing evaluation approaches. To address this gap, we develop sublanguage alignment: A linguistic evaluation method for quantifying the extent to which generated text preserves a target domain's linguistic divergence from a shared, out-of-domain human reference corpus. We measure alignment through univariate feature divergence, testing the reproduction of domain-distinguishing linguistic features, and multivariate discriminability as an exploratory analysis, testing the preservation of overall domain separation. Across regulatory biomedical documents from the European Medicines Agency in nine European languages, authentic texts exhibit a robust, partly cross-lingually stable sublanguage signal. Applying our framework to 37 LLMs under two generation settings reveals systematic departures from this signal, highlighting the relevance of such an evaluation dimension, and raising concerns about the appropriateness of synthetic data generation, especially in high-stakes domains. 

---
# Query-Oriented and Reasoning-Aware Perception for Versatile Speech Understanding 

**Authors**: Weidong Chen, Yayue Deng, Rongjie Huang, Jiankun Zhao, Yuanyuan Wang, Helen M. Meng, Xixin Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.01740)  

**Abstract**: Existing speech understanding systems rely on either implicit speech perception or query-agnostic speech perception, lacking the consideration of the relationship between perception and reasoning. What to perceive depends on the reasoning, while reasoning builds upon perceived information. To address this issue, we propose Query-oriented and Reasoning-aware Perception Optimization (QRPO), a reinforcement learning algorithm that trains a Perceiver to first determine what should be perceived for answering the query and then generate a reasoning-aware description for the perceived information. A Reasoner, which can be instantiated with arbitrary off-the-shelf large language model, performs downstream reasoning based on the description to generate the final response. The correctness of the response is further used as a reward signal to encourage the Perceiver to learn how to describe speech in a way that better supports downstream reasoning. We name the resulting PErceiver-REasoner framework PERE. Experimental results on the MMAU, MMSU, MMAR, and AIR-Bench benchmarks demonstrate that PERE achieves significant gains on speech understanding performance. Furthermore, PERE achieves state-of-the-art results under a more realistic open-ended setting where only the speech and query are provided without candidate answer options. 

---
# Explainable Oracle Bone Script Recognition via Multimodal Pictographic Reasoning 

**Authors**: Yin Wu, Zhengxuan Zhang, Jiayu Chen, Chang Xu, Yuyu Luo, Nan Tang, Hui Xiong  

**Link**: [PDF](https://arxiv.org/pdf/2612.01735)  

**Abstract**: We study explainable oracle bone script (OBS) recognition: identifying ancient Chinese characters and explaining how glyph shapes depict real-world objects or concepts. We introduce OracleVis, a human-validated multimodal dataset that connects oracle bone glyph images, real-world reference images, and pictographic explanations. We develop OBS-VM, a vision-language model based on Qwen2-VL-7B and fine-tuned in two stages for domain and multimodal adaptation. On the paper's oracle bone glyph benchmark, OBS-VM reaches 23.0% top-1 recognition accuracy versus 17.0% for GPT-4o, a gain of 6.0 percentage points (35.3% relative). Human raters score its pictographic explanations at 3.79 out of 5 versus 3.58 for GPT-4o. In a controlled study with 24 non-experts, participants using the interactive model improve their understanding scores by 5.5 points versus 1.7 points for participants using static resources. These results illustrate how pictographic reasoning can support ancient script interpretation and cultural heritage education. 

---
# Emotion-Disentangled Memory Management Framework for LLM Agents 

**Authors**: Peng Liu, Jihao Zhao, Zhen Tao, Yansong Zhang, Cuiping Li, Suyun Zhao, Zhiyu Li, Hong Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.01725)  

**Abstract**: Large Language Models (LLMs) and memory system agents have become essential for long-term conversational interactions. However, existing LLM-based conversational agents typically treat emotional information as general contextual tokens, resulting in uniform memory processing that dilutes personalization and undermines user trust. To bridge this gap, we propose an \textbf{E}motion-Disentangled \textbf{M}emory \textbf{M}anagement Framework for LLM \textbf{A}gents (\textbf{EMMA}). First, we introduce an \textbf{A}ffective \textbf{R}outing \textbf{G}ate Network (\textbf{ARG-Net}) that decouples memory encoding into two distinct routes: an affective route preserving sentiment polarity and intensity, and a contextual route capturing factual event progress. This disentanglement prevents emotional decay during memory consolidation. Second, we design a dynamic information maintenance and archival module that continuously updates high-frequency memories while offloading low-frequency information into long-term storage. To balance speed and accuracy, we propose a two-stage hybrid retrieval method that jointly accesses memories across both high-frequency memory pools and low-frequency vector databases. We evaluate our framework on EvoEmo and HLME datasets across five core metrics. Results show consistent superiority over state-of-the-art baselines in effectiveness and efficiency, with over 10\% gains in emotional recall, personalization alignment, and dialogue consistency. 

---
# A Hands-On Introduction to Modern Decoder-Only Transformers 

**Authors**: Yang He  

**Link**: [PDF](https://arxiv.org/pdf/2612.01682)  

**Abstract**: We follow one message through a modern decoder-only Transformer, from byte-level subword tokenization to autoregressive generation and next-token training. Equations and tensor shapes connect learned embeddings, causal self-attention with pre-normalization and rotary position embeddings (RoPE), SwiGLU feed-forward networks, and a tied vocabulary head to a single-file PyTorch implementation. The 370,848-parameter model can be trained on a CPU. Tests check individual operations, and a small synthetic corpus exercises the full training-to-generation path. We compare the miniature model with documented architectures and explain how caching, batching, and attention kernels affect computation and memory. 

---
# Prompt-Based Speculative Decoding for Grammatical Error Correction 

**Authors**: Ryszard Staruch, Filip Graliński  

**Link**: [PDF](https://arxiv.org/pdf/2612.01605)  

**Abstract**: Speculative decoding accelerates LLM inference by drafting tokens that the target model verifies in parallel, making the output exactly the same as with standard decoding. Grammatical error correction (GEC) is a natural fit -- the output largely reuses spans of the input, so drafts can be taken from the prompt itself. Prior work on prompt-based speculation for GEC, most notably aggressive decoding (AD), targets seq2seq models evaluated only at batch size 1. We present the first systematic study of prompt-based speculative decoding for GEC with decoder-only LLMs under batched serving, covering aggressive decoding and n-gram drafting across English, German and Ukrainian document-level datasets and batch sizes up to 128. Prompt-based drafting reaches a 12.24x speedup at batch size 1, whereas a draft-model baseline is slower than autoregressive decoding in 53 of 60 configurations. We further introduce PAN-SD, a position-aware variant of n-gram drafting that breaks ties among equally long matches by alignment with the source rather than earliest occurrence. It improves the acceptance rate in all configurations and throughput in most, at no additional cost. We release our code, data and models. 

---
# Xing-Audio4.0-ASR Technical Report 

**Authors**: Bing Ma, Boqing Liu, Changhao Shan, Chao Wang, Guangmin Xia, Hang Lv, Hongjie Chen, Hui Zhang, Jian Kang, Jie Li, Jing Zhou, Kelan Kuang, Mengjie Du, Miao Liu, Pengyu Xu, Qihan Hu, Qing Wang, Wenxin Duo, Xuechao Zhu, Yan Yang, Yanbing Yang, Yi Liu, Yiming Zhou, Yongxiang Li, Yu Chen, Zhongjiang He  

**Link**: [PDF](https://arxiv.org/pdf/2612.01575)  

**Abstract**: Traditional Automatic Speech Recognition (ASR) focuses primarily on verbatim transcription, limiting its ability to support text normalization, disfluency removal, dialect translation, and contextual adaptation. We introduce Generative Speech Recognition (GSR), an instruction-following, audio-grounded paradigm with four progressive levels: Verbatim Transcription, Normalized Reformulation, Semantic Reformulation, and Speech-Grounded Structuring. Based on GSR, we present Xing-Audio4.0-ASR, a unified speech foundation model integrating a speech encoder, a Mixture-of-Experts (MoE) adapter, a CTC auxiliary branch, and a pretrained Large Language Model (LLM). We further propose Domino, a speculative decoding framework that accelerates autoregressive generation by 3.67x-7.98x through parallel block drafting and low-rank logit-space correction. Trained on a large-scale corpus covering 13 language and dialect categories and 60 regional varieties, Xing-Audio4.0-ASR adopts a three-stage pipeline involving ReCoT self-distillation, structured fine-tuning, and reinforcement learning with verifiable rewards. We evaluate the model using GSREval, public benchmarks, and internal telecommunications datasets, covering ASR, dialect translation, contextual understanding, summarization, speaker diarization, and turn state detection. Results demonstrate competitive performance, including 25.48% WER on GigaSpeechBench, 11.95% WER on WenetSpeech dialect subsets, 4.61%-5.90% DER on public meeting benchmarks, and up to 98.92% turn detection accuracy. Evaluation scripts and protocols will be released to support reproducible research. 

---
# Silent Blending in Cross-Paradigm Health Agents: Paradigm-Aware Retrieval for Disclosing Disagreement Across Allopathic, Ayurvedic and Fitness Knowledge 

**Authors**: Harshul Jain, Parv Khatri, Tanya Sah, Mohammed Abraar, Sreedath Panat  

**Link**: [PDF](https://arxiv.org/pdf/2612.01547)  

**Abstract**: Health questions often span allopathic medicine, Ayurveda and fitness advice. An agent that retrieves from all three can merge their disagreeing positions into one confident answer without saying so; we call this silent blending. We test whether tracking each passage's paradigm helps disclose it. We build a 710-chunk provenance-tagged corpus and a frozen 315-question test set (87 with disagreeing paradigms); an LLM judge detects disagreement and a selective policy discloses it. Against generic RAG with the same six-chunk budget, paradigm-aware retrieval raises conflict F1 from 45.8 to 51.7, lowers silent blending from 62.1% to 57.5% and false disclosure from 10.5% to 8.3%, and raises paradigm F1 from 86.8 to 88.7, but no difference is significant (exact McNemar p = 0.52). The configuration was chosen after a gated variant tied generic RAG, and an AI workflow wrote the questions and labels. In a blind check of 50 judge inputs by two annotators (Cohen's kappa = 0.56 between them), the judge agrees with their consensus only weakly (kappa = 0.30), mostly by calling differences in evidence strength disagreements. Gold evidence is lost earlier too: retrieval finds it for 111 of 175 needed paradigm slots, and showing the judge one chunk per paradigm leaves 67. 

---
# Towards LLM-KG Symbiosis for Reducing Factual Hallucinations 

**Authors**: Tommaso Dolci, Milos Jovanovik, Katja Hose  

**Link**: [PDF](https://arxiv.org/pdf/2612.01543)  

**Abstract**: The widespread adoption of Large Language Models (LLMs) has increased concerns about hallucinations, i.e., the generation of incorrect or nonsensical claims. While popular approaches to reduce hallucinations (e.g., RAG) are promising, they still suffer from intrinsic hallucinations and remain largely limited to closed-domain scenarios, where the external source of knowledge is complete and sufficient to generate a response. Recently, knowledge graphs (KGs) have emerged as trustworthy sources to detect and mitigate hallucinations either before or after generation, but their adoption remains challenging for open-domain questions and long responses containing a mixture of correct, incorrect, and opinionated claims. This paper discusses the main opportunities and limitations of current approaches for reducing LLM hallucinations by KG grounding, and presents a framework for LLM-KG symbiosis to address the following open challenges: factuality assessment of multiple-claim responses, KG-grounded retrieval under incomplete data, and uncertainty management. 

---
# When Labels Are Not Enough: Diagnosing Multimodal Pragmatic Understanding through Bengali Troll Memes 

**Authors**: Anik Mahmud Shanto  

**Link**: [PDF](https://arxiv.org/pdf/2612.01481)  

**Abstract**: Recognizing communicative components in multimodal content does not necessarily entail understanding their intended meaning. We investigate this distinction through Bengali troll memes, whose interpretation requires identifying the target of ridicule, recognizing the trolling mechanism, and relating both to textual and visual evidence. We introduce \textbf{BanTrollEx}, a diagnostic benchmark of 1,200 Bengali troll memes annotated with target categories, trolling mechanisms, and human-written explanations. We evaluate ten open-weight vision--language models (2B--12B parameters) under four configurations that vary the supplied gold categories and required classification outputs, supported by 48,000 individual human ratings. Without gold-label assistance, the highest macro-F1 scores for target and mechanism identification are 0.392 and 0.295, respectively. Joint conditioning increases the mean human rating from 2.97 to 3.26, yet no model achieves a mean rating of 4 out of 5. Mechanism conditioning yields larger average gains than target conditioning. Analysis of selected difficult examples reveals persistent category misapplication and unsupported contextual claims even when both gold categories are supplied. Furthermore, reference-based metrics exhibit discrepancies with human judgments. These findings highlight the limitations of categorical assistance in culturally situated multimodal pragmatic interpretation. We plan to release the dataset, evaluation code, and annotation tool. 

---
# From Treatment Diary of Frozen Shoulder to Knowledge Graph: LLM-Based Information Extraction 

**Authors**: Leye Zhang, Shijiao Tang, Hongjun Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01462)  

**Abstract**: Taking a ten-year treatment diary of frozen shoulder written by the third author as the data source, this paper uses a large language model(LLM) to perform information extraction and construct a frozen shoulder knowledge graph. Each extracted record takes a fixed four-field form (thing, disease, effect, record), in which 'thing' denotes drugs, foods, behaviors and other factors acting on the disease, 'disease' is confined to frozen shoulder and triceps brachii soreness, and 'effect' is confined to effective, ineffective and aggravating; each record quotes the corresponding original sentence verbatim so that it can be traced back manually. The 4232-character diary is split at paragraph boundaries into 6 chunks, each of which is sent to the cloud-based Doubao LLM to output a JSON array; the whole extraction takes 43 s and yields 127 records. The records are then written into the Neo4j graph database with MERGE statements, forming a knowledge graph of 103 nodes and 127 relationships. The results show that a colloquial treatment diary can be converted, through information extraction with a general-purpose LLM, into a visualizable and queryable knowledge graph. 

---
# Language diversity displays divergent patterns across the global digital divide 

**Authors**: Hannes Essfors, Katharina Zeh, Juliane Benson, Julia Neidhardt, Hannes A. Fellner, Andreas Baumann  

**Link**: [PDF](https://arxiv.org/pdf/2612.01419)  

**Abstract**: Linguistic diversity faces accelerating pressure, threatening the organization of human knowledge and the expression of identity. Digitalization is an emerging driver reshaping communication and language use. In this first global comparative analysis of digital and non-digital linguistic diversity, we quantify diversity and stability in both domains, modeling their worldwide distributions as a function of digitalization. Our findings reveal that linguistic diversity is far more compressed in the digital sphere than offline. While more digitalized countries exhibit smaller digital language divides, a country's degree of digitalization is negatively associated with the stability of local language use. This highlights the need for targeted interventions to prevent the marginalization of lesser-used languages online and in the real world. 

---
# Augmented Reality for Lexical Learning in French as a Foreign Language: The Textbook Story as a Support for Interactive Reading in the Second Year of Middle School 

**Authors**: Soraya Refrafi, Badache Ismail  

**Link**: [PDF](https://arxiv.org/pdf/2612.01283)  

**Abstract**: This study examines the integration of augmented reality into the didactic use of a French textbook story for second-year middle school learners in Algeria, focusing on lexical learning. The Contarium application combines audio narration, visual elements, and interactive activities based on ''The Little Boy and the Witch'' (Le petit gar{\c c}on et la sorci{è}re). The study combines a survey of 20 teachers with an experiment involving two learners. The findings indicate increased engagement and favorable signs regarding the comprehension and memorization of selected vocabulary. Augmented reality therefore appears to be a potential complement to the textbook when aligned with specific pedagogical objectives. 

---
# Does Fallacy Detection Prevent Judgment Change in LLMs under Fallacious Persuasion? Internal Representations and Vector Intervention 

**Authors**: Keito Uehara, Taichi Murayama  

**Link**: [PDF](https://arxiv.org/pdf/2612.01248)  

**Abstract**: Large language models (LLMs) can revise their judgments based on information provided during dialogue. However, persuasive prompts containing logical fallacies may induce incorrect judgment changes. This study examines the relationship between fallacy detection and persuasion-induced judgment change through behavior-level analysis, linear probing, causal mediation analysis, and steering-vector intervention. Our behavior-level results show that LLMs sometimes change their initially correct judgments despite subsequently reporting the presence of a logical fallacy. Linear probing shows that fallacy-detection information is decodable from hidden states, while causal mediation analysis suggests that this information may contribute to judgment change rather than judgment maintenance. We then constructed a steering vector from the difference between representations associated with judgment maintenance and judgment change among samples with reported fallacy detection. Although the intervention reduces judgment change in some settings, its effects vary across intervention conditions. Furthermore, the intervention also reduces judgment change among initially incorrect samples, suggesting a broader tendency to maintain initial judgments rather than selectively preserving correct ones. These findings indicate that fallacy detection does not necessarily prevent judgment change and that suppressing judgment change alone does not establish improved robustness against fallacious persuasion. 

---
# Imagine, Don't Narrate: The Generative Bottleneck in World Models of Interaction Dynamics 

**Authors**: Daniel Platnick, Marjan Alirezaie, Hossein Rahnama  

**Link**: [PDF](https://arxiv.org/pdf/2612.01242)  

**Abstract**: Modern AI agents can plan, reflect, reason, and act over long-horizon digital tasks. Even so, they cannot plan to steer a social interaction in real time. Doing so requires anticipating how latent factors like trust and resistance will evolve under the agent's actions, fast enough to plan within a conversational turn. Generative world models approach this by narrating possible futures, but autoregressive text generation is both too slow for real-time planning and fundamentally lossy. Representation-predictive methods can be superior, but are underexplored for interaction. We build LID-Bench, the first controlled testbed with oracle latent states for interaction dynamics, enabling systematic comparison of generative and representation-predictive world models against known dynamics. A bottleneck decomposition on three generative models spanning 124M-350M parameters reveals that all learn interaction dynamics internally, with text-rendering signal losses of 89-100% observed by horizon k=5. Our representation-predictive model (Social-JEPA, 125M params, 500K trainable) bypasses text entirely, forecasting latent dynamics 2.8-3.9x more accurately (R^2 = 0.128 vs. 0.033-0.045) while performing rollouts 1,059-2,314x faster--making real-time planning within conversational turn-taking latencies feasible. 

---
# NeuroBlu Medication Insights Model: Expert-Reviewed LLM Pre-Annotation and Quantization for Efficient Medication Extraction from Clinical Notes 

**Authors**: Deepali Kulkarni, Amey Girdhari, Padmagirisan Sai Subramanian, Mayowa Oyesanya, Leslie Way, Sarah Davison  

**Link**: [PDF](https://arxiv.org/pdf/2612.01198)  

**Abstract**: Medication information in psychiatric records, such as dose changes, reasons for change and side effects, is documented as free text. Fine-tuned language models can extract it, but expert or clinician annotation time and the cost of serving 27B-parameter models limit their use. We tested whether (1) training on expert-reviewed LLM pre-annotations matches manual annotation at equal size, (2) more hybrid data improves extraction, and (3) FP8 and NVFP4 quantization preserve quality within a prespecified margin. The NeuroBlu medication insights model is MedGemma-27B fine-tuned with the same recipe on Gold (522 manually annotated notes), Hybrid (522 notes, few-shot LLM pre-annotation with expert review) and Gold+Hybrid (2,571 notes). We compared F1 with paired bootstrap confidence intervals over notes on a 256-note Gold test set, and BF16, FP8 and NVFP4 versions of Gold+Hybrid on 1,133 test notes, with non-inferiority tested at a 3-point F1 margin. Hybrid-only matched Gold-only for drug F1 (0.875 vs 0.869; +0.6, 95% CI -2.4 to +3.9) and was superior for changed drug status (+18.2, CI +10.8 to +25.5) and change reasons (+22.3, CI +13.8 to +30.5). Annotating 2,926 Hybrid notes took as long as 778 Gold notes (3.8 times the throughput). Gold+Hybrid (drug F1 0.912) beat Gold-only on seven of eight fields. FP8 and NVFP4 cut model size from 50.31 GB to 27.03 and 16.62 GB and raised throughput 1.5 and 2.1 times. FP8 was non-inferior to BF16 on seven of eight fields; NVFP4 on four. Expert-reviewed LLM pre-annotation matched manual annotation at equal size, improved context-dependent fields and sped annotation. More data improved the extraction fields but not changed drug status or change reasons beyond Hybrid-only. FP8 preserved quality within the margin, whereas NVFP4 lost accuracy on change reasons. The main limitation is the small Gold test set (256 notes); larger independent sets are needed. 

---
# Human-like recursion difficulty without human-like memory constraints 

**Authors**: Yuhan Zhang, Advay Aravind, Andrew Lampinen, Cyn Fang, Edward Gibson, Cory Shain  

**Link**: [PDF](https://arxiv.org/pdf/2612.01176)  

**Abstract**: This sentence which the unfortunate reader that we are tormenting is struggling to understand exemplifies a central puzzle in human language processing. Most, if not all, languages allow recursion, in the form of nested (center-embedded) clauses like those in the preceding sentence. Yet center-embedding quickly leads to severe processing difficulty. There are two competing explanations of this effect: a memory account (center-embeddings tax working memory resources) and a statistical account (center-embeddings are rare and unexpected). These accounts differ in their predictions about whether a larger working memory capacity would (memory account) or would not (statistical account) unlock deep recursion abilities. This prediction is hard to test in humans because working memory capacity is not very malleable. Here we reasoned that Transformer language models (LMs) offer a useful substitute that simulates human linguistic competence under qualitatively weaker constraints on working memory capacity. We therefore asked whether LMs show human-like recursion difficulty without human-like memory constraints. Across a range of comparative human-LM experiments, we found that the answer is ``yes'': LMs struggled to incrementally complete or parse deeply recursive sentences in ways that qualitatively mirrored human errors. By contrast, even small LMs such as GPT 2 (small) could be directly trained with limited data to show super-human center-embedding abilities. We conclude that human center-embedding difficulty is best explained by statistical exposure, not memory limits. 

---
# Recoverability Is Not Rule Learning: A Diagnostic Framework for Phonological Probing of Speech SSL Models 

**Authors**: Sneha Ray Barman, Neeraj Kumar Sharma, Shakuntala Mahanta  

**Link**: [PDF](https://arxiv.org/pdf/2612.01164)  

**Abstract**: High probe performance is often taken as evidence that speech representations encode linguistic structure, but recoverability alone cannot establish that a productive phonological process has been learned. We examine this distinction using Assamese advanced tongue root (ATR) vowel harmony and four frozen self-supervised speech models (S3Ms) (XLS-R-300m, MMS-300m, wav2vec2-large, and HuBERT-large). We propose a diagnostic framework that separates acoustic recoverability, reconstruction from surface vowel composition, and process-level encoding. In human speech, the ATR category of individual vowels is recoverable from all models (83.6-86.3% accuracy), compared with 79.7% for an MFCC baseline. Word-level harmony type is also recoverable with nearly identical mean accuracy in multilingual and English-only models. However, harmony status can be reconstructed from constituent vowel predictions at comparable accuracy. Masking the target vowel before encoding shows that some ATR information is recoverable from the surrounding vowels, but a target-free symbolic classifier does at least as well, and the representations show no reliable directional asymmetry. In synthetic speech, ATR is highly recoverable within each TTS system, whereas human-to-TTS transfer is weaker for both S3M and MFCC representations. Replacing an intervening vowel with the blocker /A/ lowers [+ATR] probability in Assamese and Bengali but not consistently in English. The results show strong recoverability without clear evidence of a productive harmony process and motivate a stricter interpretation of phonological probing results. 

---
# CulturaVerse: Culturally-Aware Multilingual Jailbreak Attacks on Large Language Models 

**Authors**: Saikat Mondal, Deeksha Varshney, Mamta, Lokesh Sahuji, Asif Ekbal  

**Link**: [PDF](https://arxiv.org/pdf/2612.01116)  

**Abstract**: Large language models (LLMs) are aligned through instruction tuning, preference optimization, and other post-training techniques intended to align their behavior with human values and safety policies. These techniques aim to make models refuse requests for harmful content. However, aligned LLMs still remain vulnerable to jailbreak attacks that preserve harmful intent while altering the surface form of a request. While prior work has examined multilingual jailbreaks, most approaches rely on translated prompts or generic stylistic obfuscation, and overlook harmful intent expressed through culturally grounded figurative language. In this work, we introduce CulturaVerse, the first multilingual attack framework to evaluate robustness of LLM safety alignment using culturally grounded figurative transformations across Indian languages. CulturaVerse transforms harmful queries using language-specific cultural references, symbolism, and figurative expression across English, Bengali, Hindi, Marathi, Punjabi, and Urdu. We evaluate 12 open-source and one proprietary LLMs under a black-box single-turn setting. Our experiments demonstrate that CulturaVerse significantly weaken the safety alignment across models and languages. Large models such as Gemma3-27B and Gemini2.0-Flash frequently achieve more than 93% Attack Success Rates (ASR) on average with very low refusal behavior, while models focused on Indian languages such as Krutrim-1 and Sarvam-M also exhibit substantial vulnerabilities across Indian languages 

---
# Do Better Syllable Boundaries Improve Pure Spoken Language Models? 

**Authors**: Nicol Visser, Herman Kamper  

**Link**: [PDF](https://arxiv.org/pdf/2612.01115)  

**Abstract**: Pure spoken language models are trained on discrete units from self-supervised speech encoders without text. Syllable-scale units have recently reduced sequence lengths and bitrates of spoken language models, while showing strong syntactic modeling performance. However, current unsupervised syllable boundaries still fall short of oracle alignments. We examine whether pursuing better boundary detection is worthwhile. We compare different strategies in a controlled pipeline: fixed-rate pooling, the unsupervised ZeroSyl method, a lightweight supervised predictor, and oracle forced alignments. Every system mean-pools the same self-supervised features within its segments, quantizes them, and trains a language model. Supervised and oracle boundaries follow true syllables more closely on clustering metrics. Downstream, however, unsupervised boundaries remain competitive, even leading on lexical probing tasks, with only modest oracle gains on syntax and narrative. Boundary quality is therefore not the bottleneck for frozen-encoder spoken language models. However, boundaries still matter at low bitrate: at roughly 50 bit/s, fixed-rate pooling trails on every probe. Higher-rate fixed pooling is competitive on lexical and narrative probes, though it still lags on syntax. 

---
# Human-Centered Evaluation of Large Language Models: Multi-Problem Reasoning, Writing Competence, and Visual Referential Communication 

**Authors**: Zhengxiang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01089)  

**Abstract**: Evaluation is essential to understanding the capabilities and limitations of large language models (LLMs) and their multimodal variants. This dissertation advances human-centered evaluation through six studies of everyday yet foundational capabilities in human language use.
Part I tests whether LLMs can solve multiple classification or reasoning problems in a single context and remain robust to task reformulations. Across 18 benchmarks, models can often handle multiple problems from a single source with little accuracy loss, and batching reduces tokens per classification problem. Combining classification with index selection or mixing reasoning problems from different sources reveals limitations that one-problem-at-a-time evaluation can miss.
Part II examines criterion-level scoring and feedback for L2 graduate-level literature reviews and tests whether LLMs can imitate everyday authors' implicit writing styles. Analytic assessments are generally reliable. Writing samples improve stylistic fidelity but do not reliably reproduce individual styles, especially on the evaluated blog and forum datasets.
Part III evaluates large vision-language models as overhearers of spontaneous human referential dialogue and as active participants. Models show no consistent benefit from additional overheard dialogue as human partners establish common ground. Active clarification can improve visual grounding when an initial description is available, but proactive question-driven grounding remains difficult under a protocol with restricted answers.
Together, the studies contribute tasks, benchmarks, corpora, and scalable evaluation frameworks that reveal capabilities and limitations conventional benchmark scores leave unexplored. 

---
# From Hosted Models to Open-Weight Judges: GauntletScore Sovereign Reaches 79.55 on LLM-AggreFact 

**Authors**: Ernie Hobbs, Jim Hinson  

**Link**: [PDF](https://arxiv.org/pdf/2612.01008)  

**Abstract**: GauntletScore Sovereign 1.0 scored 79.55 balanced accuracy on the full LLM-AggreFact test split (29,320 claims across 11 datasets), the same claims on which its hosted predecessor scored 79.51. Sovereign runs entirely on open-weight models from two U.S. developers, served on one GPU, for organizations that cannot send documents to an outside model service. Its three judges do not all come from the same developer and differ in their task training, and a fixed rule with no fitted weights combines their answers. The build was locked before the first test claim, and the benchmark ran once. The paired difference from the hosted version is +0.04 points (95% document-bootstrap interval -0.76 to +0.83), which is not distinguishable from zero. Under the run's original rule for claims cut off by time limits, the score would have been 79.54. Averaged over the 11 datasets, Sovereign approved fewer unsupported claims (20.61% against 22.83%) and kept fewer supported ones (79.72% against 81.86%). Across all 29,320 claims, it approved 224 fewer unsupported claims and kept 119 more supported ones, and its false-support rate was lower on 8 of the 11 datasets. Every claim received a supported or not-supported verdict from the engine. The highest average listed on the benchmark's leaderboard on 28 November 2026 was 79.5. We release per-claim verdicts and the scripts that reproduce the score and the comparison. The task adapters, the engine and the training data are proprietary and are not released. 

---
# From Enterprise Pipelines to Agent Context: Distilling Compact Models for Schema Lineage 

**Authors**: Yi-Wei Chen, Jiaqi Yin, Meng-Lung Lee, Xiya Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.00941)  

**Abstract**: Enterprise data pipelines encode operational knowledge in multilingual scripts, yet coding and data agents struggle to recover the long-range dependencies, transformations, and aggregations needed to interpret derived columns. We present a compact-model framework that converts production pipeline code into target-specific schema lineage for downstream agents. GPT-4.1 transforms expert annotations into reasoning traces and structured answers. Traces whose final answers score above 0.95 under the Schema Lineage Composite Evaluation (SLiCE) are used for supervised fine-tuning of Qwen2.5-Coder-7B, followed by group relative policy optimization with Graded SLiCE, a reward that retains hard validity constraints while providing component-level partial credit. The resulting 7B model reaches GPT-4o-level pipeline-macro SLiCE (0.5843 vs. 0.5764) under the same evaluator. Supplying its lineage to a text-to-SQL agent increases execution accuracy on lineage-dependent questions from 27.4% with matched metadata but no lineage to 75.0%. These results show that a compact, locally deployable task-specialized model can recover structured knowledge from enterprise code and make it useful to downstream agents. The project is available at this https URL. 

---
# Speculate Wide, Answer Narrow: Lossless Speculative Tool Execution for Reasoning Agents 

**Authors**: Zihe Song, Wenting Zhao, Ye Liu, Yuanjie Zhu, Weizhi Zhang, Liangwei Yang, Henry Peng Zou, Yibo Wang, Yuqing Liu, Ke Xu, Shanghao Li, Philip S. Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.00940)  

**Abstract**: Reasoning agents alternate between reasoning and tool execution, but each tool call adds waiting time to the agent's critical path. Speculative tool execution reduces this latency by predicting and executing calls during reasoning. Existing methods require predictions to match the eventual calls exactly. Early predictions leave more time to hide tool latency but often miss the final arguments, while accurate predictions arrive too late to save much time. Our key insight is that a wider tool result can serve a narrower call exactly, even when the predicted arguments differ. We present Speculate Wide, Answer Narrow (SWAN), a lossless speculative tool-execution framework. SWAN combines early probing, budget-aware region widening, and cross-turn result pooling. It serves calls through provable containment, preserving serial-equivalent observations and guaranteeing dominance over exact-match speculation on the same probes. We evaluate SWAN on SWE-bench Verified, BIRD-Bigscale, and GAIA-Text-103 with Qwen3-8B and Qwen3-4B. With Qwen3-8B, SWAN hides 85.7%, 29.5%, and 67.2% of serial tool time, respectively, compared with 55.2%, 10.8%, and 37.5% for SPORK. Across both model sizes, SWAN hides 1.5-3.4 times as much tool time as SPORK. On SWE-bench Verified, it achieves 70% of the attainable end-to-end latency reduction. 

---
# Detecting deletion, insertion, and substitution errors with lattice-based multiple tokenisation confidence estimation 

**Authors**: Jeremy H. M. Wong, Muhammad Huzaifah  

**Link**: [PDF](https://arxiv.org/pdf/2612.00912)  

**Abstract**: In speech recognition, a recent framework for confidence estimation computes the probability of each word, when given the surrounding words. Unlike prior frameworks, this expresses a diversity of time alignments and implicit competing hypotheses, and is computationally stable. This paper proposes to extend this framework to predict the word error type, in addition to the confidence, thereby providing more informative feedback. The probabilities of deletion, insertion, and substitution errors can be computed efficiently from the same numerator lattice that is already used to compute the confidence. This paper also proposes to express the multiple ways that each word can be tokenised by the same tokeniser, which can accommodate for formatting variations in the text hypothesis. The multiple tokenisations are expressed as a compact lexicon graph. Experiments using a multilingual connectionist temporal classification model for confidence estimation show that the proposed extensions perform comparably against existing confusion network approaches, while improving computational stability. 

---
# Lost After the First Sentence: How Fine-Tuning Stores Facts 

**Authors**: Zhiyun Shi, ChiChih Hsieh, Yuxuan Chen, ChengXi Song, Qingzhi Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2612.00901)  

**Abstract**: Fine-tuning a language model on a document stores each fact by where it sits in that document, not by what it says. Existing methods undo this within a sentence, which lifts the reversal curse there; across sentences, both the extraction curse and the reversal curse remain. Under demasking, the state of the art, a fact in a Wiki document's first sentence is recalled 97% of the time, a fact further in only 53%. Shuffling each document once in training moves recall with the facts: a fact moved to the front rises from 27% to 58%, one moved out of it falls from 95% to 60%. The later facts are not lost: shown the sentences before them, even shuffled, the model recalls 96% of them. A reversed question fails for the same reason: it starts from a later fact and asks for the name in the first sentence. Anywhere takes fixed positions away: every epoch shows each document in a new sentence order, half the samples mask whole sentences, and some show only the subject, the cue a question gives; replaying a few of the base model's own maths solutions protects its general ability. No text about the documents is generated. On four models from 3B to 8B it outscores demasking in 15 of 16 question directions, 14 significantly, and beats the numbers demasking's authors report in 14 of 16, with GSM8K and IFEval never more than 4 points below demasking. With no document in context, it answers 90-92% of reversed Biography questions on 7B and 8B models, and 94-96% on 3B and 4B models with LLM paraphrases. 

---
# Instinct-Reranker: From Ranking to Decisions in Retrieval 

**Authors**: Siqiao Xue, Zexian Zhang, Ning Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.00868)  

**Abstract**: Retrieval systems and agents use reranker scores not only to order candidates but as decisions: which documents to keep, and whether any is relevant. Current models trade one use for the other: rerankers order well but decide poorly at one threshold, and a dedicated decision model decides well but ranks worse. Instinct-Reranker (0.8B, 2B, and 4B) judges each candidate on its own under a task instruction and returns $P(\text{yes})$ in one forward pass, trained so that its score level stays stable across retrains. As rankers, our models match or outperform open rerankers of their size on most of nine benchmark families. As decision models, our 4B model outperforms open rerankers and matches or outperforms frontier decision models on tasks such as answer triggering, budget constraints, and decisions across broad retrieval tasks, while ranking at least as well. We release all three models on Hugging Face. 

---
# Tree-Constrained Adaptive Coverage Search for Knowledge Extraction Attacks against Retrieval-Augmented Generation 

**Authors**: Wenyun Li, Guiping Cao, Xiangyuan Lan, Zheng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00801)  

**Abstract**: Retrieval-augmented generation (RAG) enhances the reliability of large language models by grounding their outputs in external knowledge bases. However, the same retrieval interface can be exploited by knowledge extraction attacks (KEAs) to systematically recover sensitive corpus content. Existing KEAs often assume prior knowledge of corpus topics and lack an effective mechanism for balancing broad exploration with focused exploitation, leaving long-tail knowledge poorly covered under limited query budgets. To address these limitations, we propose Tree-Constrained Adaptive Coverage Search (TCACS), a black-box extraction framework that probes a dataset-agnostic taxonomy and uses semantic discrepancies between target and retrieval-free shadow responses to identify corpus-relevant branches. TCACS then performs feedback-aware frontier search, combining structural priors with novelty--redundancy signals to prioritize promising regions and progressively refine saturated nodes. Experiments across three datasets and three commercial RAG backbones show that TCACS achieves the best or tied-best results in 24 of 27 settings, improving the Chunk Recovery Rate by up to 12.07% over the strongest baseline. Its resilience to defenses at different RAG stages further exposes the difficulty of preventing cumulative leakage through natural interactions, highlighting practical privacy risks in deployed RAG systems. 

---
# Latent Tools and Latent Context: Grounding Generation in Deterministic Sources 

**Authors**: Liwei Zhang, ZhiMing Tong, Mochen Guan, Linzhe Li, Xinguang Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.00790)  

**Abstract**: A generator's knowledge lives in its parameters, so knowledge that appeared after training or exists only inside an organization is out of its reach, and models often fabricate answers about it. We propose zmem, which lets the inference server supply deterministic sources during generation at the model's request. The model writes a search instruction on a line of its own in its thinking (a latent tool); the server executes it in place and writes the result as a page, which the generator itself encodes and which is mounted on all full-attention layers (latent context). The page is visible to all later tokens but never enters the sequence or the conversation, and generation is not interrupted. The document store uses an inverted literal index (1.2 ms per search over 312 MB; updates take effect at once), and pages are cached by content. On LD3, a byte-level hybrid-attention model, and on Qwen3.5-9B we find: (1) on private sources, correct answers rise from 3/16 and 0/12 without sources, every wrong answer fabricated, to 15/16 and 9/12, on par with source text in context and with prompts 10-14 times shorter; with self-issued searches the model answers 44/48 held-out questions on synthetic memos. (2) Pages encoded by the generator itself and mounted on all full-attention layers are partly readable without training and fully readable with a small LoRA. (3) Trusting pages mounted mid-thinking needs training, and on-policy preference training forms the habit of using sources. (4) Pages do not occupy the context: over 8 turns, prefill per turn drops from 2.7-2.9 s to 0.49 s, and a page cache hit cuts time to first token from 2.0 s to 0.23 s. On DeepSeek-V4-Flash, pre-mounted pages work without training and match source text in context with 13-19 times fewer dialogue tokens; with pages written into the KV mid-thinking, search-page QA reaches 47/61 versus 53/61 under prefix replay. 

---
# Dynamic Processing During Generation: Quality Checking and Rewind in the LLM Inference Server 

**Authors**: Liwei Zhang, Xinguang Xiao, Mochen Guan, ZhiMing Tong, Linzhe Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.00779)  

**Abstract**: Serving-side components of LLM inference have so far targeted speed, leaving output quality to the model. We propose the Quality Checker (QC), a form of intelligent inference serving: while the large model generates, the server hands each paragraph to a checker and, depending on the verdict, continues, rewinds and rewrites, or ends the thinking phase. Rewind stores no snapshot: the server cancels the request and continues from the kept output, so the prefix cache leaves only tens to about a hundred tokens to recompute, with no scheduler change. We implement QC in SGLang and evaluate it on a character-level 27B model, with four conclusions. (1) Asking whether a response contains a hallucination does not work: all four checkers are near chance. (2) The server holds the complete session and should make the question narrow: rules do verbatim checks, and the checker only judges whether session facts are consistent. Asked this way, a 27B dense model without decision training gets every item right regardless of material length and placement, a decision-trained 35B-A3B is sensitive to placement, and neither 9B nor 122B-A10B is good enough. (3) Rewind needs a clue: in production cases where the model denies a tool that is in its tool list, rewriting with only a new random seed lowers the share of outputs still denying from 69% to 47%, while writing the checker's clue into the context brings it to 11%. (4) Repetition must also be asked narrowly: comparing the new paragraph pairwise with earlier ones raises AUC from 0.94-0.95 to 0.99, and rules plus ending the thinking phase when the budget runs out cut severe loops from 5.2% to 0.3%. 

---
# Gaze-Only Reading-Goal Classification via Knowledge Distillation From a Word-Aligned Teacher 

**Authors**: Hyunsu Go, Sumin Lee, Eunsu Go, Jinyong Jun, Minjeong Kim, Kyeonghun Kim, Hyuk-Jae Lee, Nam-Joon Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.00679)  

**Abstract**: Reading interfaces could adapt to whether users read for comprehension or seek specific information. Recent work combines fixation-level gaze with contextual text, requiring fixation-to-word alignment and a language encoder at inference. We instead use a word-aligned teacher only during training to supervise a GRU that receives thechronological fixation sequence. On OneStop, with readers and articles both held out, distillation raises balanced accuracy by 3.39 percentage points over the same GRU trained with hard labels. The improvement remains positive under reader-clustered and crossed reader/article bootstrap analyses. Shuffling teacher targets within each class reduces the gain by 1.90 points but does not eliminate it. Adding contextual text to the word-level teacher yields no detectable student benefit. On one laptop CPU thread, median and 95th-percentile forward-pass latencies are 5.08 and 16.57 ms. 

---
# How Scoring Choices Affect Model Comparisons in Cross-Lingual Legal Document Classification 

**Authors**: Yunsong Hong, Yiheng Yang, Pinyi Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.00615)  

**Abstract**: Cross-lingual topic assignment allows a document service trained in one language to index texts written in another. We test how scoring rules affect model comparisons on matched English, German, and Polish versions of 600 European Union laws. For each of two backbones, we compare two low-rank adaptation configurations selected on English development data under equal search budgets. We examine fixed and refitted English heads and estimate label offsets on 128 separate, unlabeled parallel laws. For the fixed heads, target-language mean R-precision rose from 33.47% to 44.87% (+11.40 percentage points, joint 95% interval 9.11 to 13.44). Document ordering within each language and topic was invariant to the score transformation. For fixed three-label output on Polish laws, the Qwen micro-F1 gap (rank 64 minus rank 16) shifted from -5.46 to +4.15 percentage points after alignment, reversing the two configurations' order. In the full candidate set, multilingual E5 had the highest point estimates on both legal metrics in both target languages under raw and aligned scoring. On held-out natural language inference, the two Qwen configurations kept the same ordering under the prespecified calibration test, while refitting the classifier reversed the SmolLM3 ordering under raw scoring. The results identify which model comparisons depend on the output rule, the classifier head, and the available calibration texts. 

---
# One Construct, Many Names: Synonyms Yield Divergent LLM Judgements 

**Authors**: Alexander Spangher, Daniel E. Ho, Sanmi Koyejo, Diyi Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00597)  

**Abstract**: LLM judges are often guided by prompts, constitutions and rubrics that verbalize normative criteria. Criteria can be coded in different dialects, formats and registers based on social group (Biber, 1988). Prior work tests LLM judges on paraphrased prompts and rubrics, but not on the different names communities use for the same criterion. We present the first large-scale analysis of evaluative lexicons across 11 creative domains (e.g., journalism, science, comedy, etc.): 53,413 criteria mined to saturation from online rubrics, professional guidance and community rules, drawn from texts spanning from ~350 BCE (in translation) to the present. We present three findings: (1) Register (i.e. formality of wording) differs by source: the rules communities write for themselves are worded less formally than criteria from institutional sources. (2) LLMs asked to name criteria speak at or above that institutional register, in every model tested; i.e. when one LLM writes a prompt for another, as in agentic pipelines, the criteria more often arrive in the formal register. (3) Naming choice (i.e. which of a construct's surface forms a rubric uses) changes what a judge measures: swapping only the name between register variants disrupts a judge's rankings while paraphrasing the entire surrounding prompt with the name held fixed does not. The register an agent chooses when it instructs another agent can therefore measurably change the agent's behavior. We release lexicon, source corpora, and silver labels as a dataset for studying coded evaluative knowledge across tasks. 

---
# Native Compressed Attention: Trainable Attention with Non-Uniform KV Compression 

**Authors**: Yaosheng Fu  

**Link**: [PDF](https://arxiv.org/pdf/2612.00550)  

**Abstract**: As agentic workloads demand ever longer contexts, the KV cache has become a major bottleneck in serving, since its memory limits how many requests a GPU can serve and how many earlier prompts stay cached for reuse. Training-free KV compression shrinks the KV cache of an existing model without adapting the model to it, while DeepSeek's Compressed Sparse Attention was introduced in models pretrained with compressed attention. We introduce Native Compressed Attention (NCA), a trainable attention mechanism that enables existing models, through short fine-tuning, to attend over a chunkwise-compressed KV cache in both prefill and decode. Based on the observation that a small subset of KV tokens and attention heads carries most of the measured importance, NCA adopts non-uniform compression in two ways. Across tokens, a learned scorer retains the important tokens of each chunk individually as anchors and merges the remainder into block summaries. Across attention heads, each head receives its own anchor budget according to its measured sensitivity to compression. We apply NCA to three 4B models, Qwen3-4B-Instruct-2507 (full attention), Qwen3.5-4B (hybrid with Gated DeltaNet) and Nemotron-3-Nano-4B (hybrid with Mamba2), with 2,000 training steps and 0.2-1.4% extra parameters each. On average across long-context and long-reasoning benchmarks, NCA achieves scores comparable to the uncompressed model at 4-8x compression on all three models, while substantially outperforming existing KV compression methods in most settings. On Qwen3.5-4B with 4x compression, measured prefill and decode timings yield an estimated throughput gain of up to 3.5x under static batching, combining faster attention with a larger batch in memory. 

---
# CogLLM: Predicting Human Reading Behavior Across Studies with Group-Level Reliability Ceilings 

**Authors**: Jhen-Ke Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.00486)  

**Abstract**: Reading studies measure responses such as marking hard words, slowing down and reporting contradictions. We train CogLLM to predict group responses on 62 measures from 24 sources, preserving each response format and the text readers could see when they responded. To interpret each score, we estimate how closely average responses to the same material would agree across groups of readers. In matched comparisons on the development split, adding CogLLM's learned projection to lexical and surprisal predictors raised mean Pearson correlation from 0.510 to 0.726 across 12 high-agreement measures. On 13 high-agreement measures, CogLLM reached an average of 75% of the estimated attainable Pearson correlation. Two keypress readback measures correlated at 0.856-0.961 overall and at -0.020 to 0.071 on differences between matched text versions. In an independent sentence-reading study, the error advantage over predicting zero interaction between the text edits was uncertain. 

---
# AIDetx2: Lightweight and Explainable Detection of AI-Generated Text 

**Authors**: Diogo M. Silva, Armando J. Pinho, Diogo Pratas  

**Link**: [PDF](https://arxiv.org/pdf/2612.00404)  

**Abstract**: The evolution of Large Language Models (LLMs) has made it increasingly difficult to distinguish human-written from AI-generated text, raising concerns about the spread of misinformation and fake news and about academic and scientific integrity. To address these problems, this work presents AIDetx2, an AI-text detection framework addressing three tasks: binary detection of human-written and AI-generated text, attribution of AI-generated text to the LLM that produced it, and localization of hybrid texts that mix human and AI segments through a sliding window. We built a diverse dataset of 923,162 samples, with texts from multiple themes and types generated by five open-weight LLMs, and used it to compare lightweight machine learning classifiers over handcrafted features with a fine-tuned BERT model as a deep learning alternative. The deep learning model achieved a higher Area Under the Precision-Recall Curve (AUPRC) in both tasks, 0.948 for binary detection and 0.929 for attribution, against 0.931 and 0.907 for the machine learning models, but at a much higher computational cost. The machine learning models are lightweight and expose the features behind each prediction, supporting explainable AI. Hybrid-text localization was only partly reliable, depending on the model and the type of transition. These findings indicate that reliable AI-text detection remains challenging, regardless of the classification approach, and as LLMs continue evolving, the detection tools need to adapt to those advancements. Beyond technical contributions, this work raises questions about the characteristics that distinguish human writing and how writing practices may change as LLMs become increasingly integrated into them. 

---
# Learning Latent Moral Endorsement 

**Authors**: Maciej Skorski, Mateusz Dubiel, Martin Theobald  

**Link**: [PDF](https://arxiv.org/pdf/2612.00398)  

**Abstract**: Moral Foundations Theory (MFT) explains differences in moral judgment across people and cultures, and its questionnaires are now widely used to assess human--LLM moral alignment across models and languages. Existing studies mostly summarize and compare responses by aggregating scores. This can unravel endorsement differences, but do not disentangle its sources: a different moral stance, a different sensitivity to individual statements, or variation among respondents. We address this gap with a generative Bayesian model of questionnaire responses. It jointly learns latent moral endorsement and item effects across groups of moral assessors, such as people of different languages and LLMs, and places them on a common scale with quantified uncertainty. 

---
# Do LLMs Know What They Have Seen? 

**Authors**: Jens Lehmann  

**Link**: [PDF](https://arxiv.org/pdf/2612.00380)  

**Abstract**: When a language model says a claim sounds familiar, has it learned the fact? This matters whenever a system lets that judgment decide whether to trust an answer or look it up. At four stages of training, we asked OLMo 2 13B how familiar factual claims seemed. Its ratings poorly predicted whether a search of its pretraining text would find a passage stating the claim. A passage can mention two names without saying how they are related. We therefore continued pretraining two other models on fictional facts, varying how often we stated each fact while holding name mentions and co-occurrences fixed. Asked for just the answer, such as an author's name, Olmo 3.1 32B improved from 10% correct after zero statements to 86% after sixteen. Qwen3.8-27B improved from 18% to 72%. The models often repeated the name when asked about a different relation, such as who translated the book. Yet claims stated 256 times received similar familiarity ratings as claims we never stated. Shown four options first, both performed near chance. Asked to match their unaided answer to an option, they usually chose correctly. For these facts, a familiarity check would overlook answers the model could already give. 

---
# Trustworthy AI for Aviation Safety: Ontology-Defined Graph Learning, Cross-Dataset Reliability, and Confidence-Based Human Oversight 

**Authors**: Aziida Nanyonga, Mustafa Tahsin Yilmaz, Ugur Turhan, Graham Wild, Amir Hussain  

**Link**: [PDF](https://arxiv.org/pdf/2612.00376)  

**Abstract**: Reliable artificial intelligence (AI) for safety-critical engineering requires accurate predictions and uncertainty-aware decision mechanisms that support human oversight. This study presents a trustworthy AI framework for aviation safety analysis integrating ontology-defined semantic prediction, graph learning, probability calibration, and selective decision-making. A benchmark of 650 aviation occurrence narratives from the National Transportation Safety Board (NTSB) and Australian Transport Safety Bureau (ATSB) was constructed using a narrative-only annotation protocol covering 16 concept and relation categories. Frozen RoBERTa representations and narrative-derived linguistic graphs were used to compare five predictive architectures. Evaluation incorporated a locked subset of 100 AI-assisted, researcher-batch-approved narratives. On the NTSB test subset, GCN, R-GCN, and self-only HGT achieved Micro-F1 scores of 0.8850, 0.8844, and 0.8858, respectively. R-GCN achieved the highest external Micro-F1 of 0.8596, while structural ablation revealed no aggregate advantage from full heterogeneous message passing. Validation-derived temperature scaling reduced the external R-GCN Brier score from 0.1325 to 0.1265. A confidence-based accept-verify-abstain policy separated narratives into groups with progressively higher prediction error, with external abstention rates ranging from 42% to 48%. These findings challenge the assumption that architectural complexity necessarily improves predictive reliability and demonstrate the potential of selective prediction to prioritise human oversight under cross-dataset distribution differences. The framework provides a foundation for reliability-aware engineering decision support with explicitly bounded automated decision-making. 

---
# What Do Evaluations of LLM Defenses Report? An Audit of Papers on Jailbreak and Prompt Injection Defenses 

**Authors**: Abrar Alotaibi, Muhammad Shahid Jabbar, Sadam Al-Azani, Moataz Ahmed  

**Link**: [PDF](https://arxiv.org/pdf/2612.00254)  

**Abstract**: Defenses against jailbreak and prompt injection attacks on large language models are compared by their attack success rates, which mean little if the paper does not say how they were measured. To see how they are evaluated, we coded three groups of papers from one search of arXiv and Scopus: all arXiv papers with 100 or more citations, and random samples of the other arXiv papers and of Scopus papers not on arXiv. One language model coded each paper on 24 fields from its full text, with a quote for every code, a second model reviewed the codes, and one author verified every code against the paper and accepted 99.0% of them. Of the 217 included papers, 198 evaluate at least one defense. Most test only against static attacks (63% of the highly cited papers, 68% of the arXiv sample and 96% of the Scopus-only sample), and few use an attack designed against the defense (16%, 11% and 0%). Where a judge decides success, the authors validate it in only 32%, 32% and 10%, and repeated runs are reported in only 26%, 22% and 25%. On these practices the highly cited papers do not differ clearly from the random sample, although they more often state the attacker, test a closed model and release code. In three deployment scenarios, at most 27% of the applicable papers report everything the scenario needs. We compare the results with an independent review, propose a nine-item reporting checklist, and release all codes with evidence. 

---
# Natural Language Dictionaries: Learning Interpretable Decompositions of LLM Behavior 

**Authors**: Daniel Vennemeyer, Saptarshi Ghosh, Yidan Jin, Tommaso Giovannini, Tianyu Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00242)  

**Abstract**: Large language model (LLM) research often treats broad behaviors such as sycophancy as a single unit. Yet responses that share a broad behavior can reflect separate underlying behaviors. One sycophantic response may agree with the user, while another praises them. These are more than differences in wording, since the model itself represents these behaviors separately. But splitting a broad behavior by hand may miss this internal structure, and methods such as PCA and sparse autoencoders (SAEs) produce descriptions that often sound plausible but fail to track their directions. We propose Natural Language Dictionaries (NLD), which learns a small set of natural-language descriptions directly from examples of the behavior. Each description starts as a trainable soft prompt that the model uses to rate how strongly a response expresses it. NLD trains these prompts so that their ratings together explain how responses with the behavior differ from one another, and then finds directions in the model's activations that track and steer each one. Across social sycophancy, deception, and emotion, NLD's descriptions consistently match their directions more closely than those of PCA and SAEs. NLD dictionaries are also more selective, as steering along one entry changes its own behavior more than the others. Finally, both NLD's descriptions and its directions detect the behavior in new datasets, matching or exceeding PCA, SAEs, and expert taxonomies. 

---
# Benchmarking Neural Networks on Formal Language Classes 

**Authors**: Brian DuSell, Alexandra Butoi, Selim Jerad, Nicola Lorenzon, Taiga Someya, Anej Svete, Ryan Cotterell  

**Link**: [PDF](https://arxiv.org/pdf/2612.00199)  

**Abstract**: Understanding the computational abilities of neural networks is key to predicting their performance on real-world tasks, and formal language theory offers a mature, rigorous framework for characterizing what kinds of problems they can solve. A large body of theoretical work has sought to pin down which formal language classes they can express, but this work relies on various simplifications (e.g., hard attention) that differ from practice. Empirical studies that use unsimplified architectures therefore provide an important supplement to this work, but they typically evaluate models on small sets of hand-picked languages, leaving the rest of a class drastically underexplored. To remedy this, we evaluate transformers, simple RNNs, and LSTMs on formal languages sampled randomly from a hierarchy of pertinent classes: $\mathscr{R}$-trivial, star-free, regular, and context-free languages. We sample from distributions with full support over each class, so expanding the coverage of a class is simply a matter of scale. Our experiments on a benchmark of 30 languages per class, which we call SoL (Sets of Languages), reveal that transformers recognize some $\mathscr{R}$-trivial and star-free languages but no non-star-free regular languages. All models learn to approximate context-free languages well but struggle to recognize them perfectly. We have publicly released our code. 

---
# Freehand: The Bitter Lesson Comes to Agent Harnesses 

**Authors**: Zezi Zeng, Yuke Zhao, Muzhao Tian, Yifan Yang, Qi Dai, Bei Liu, Kai Qiu, Bohan Zhuang, Jihua Zhu, Chong Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.02442)  

**Abstract**: The Bitter Lesson holds that knowledge we build into AI systems helps at first and is eventually outgrown by general methods. We show that this lesson has now come to agent harnesses. Mainstream harnesses decide a great deal on the model's behalf -- prompts prescribe how to approach a task, tool suites and timeouts fix how to act, and threshold compaction decides what to remember -- and every such decision is fixed before the model has seen the task. For weaker models these presets are a crutch; for frontier models they become a cage. We introduce Freehand, a general-purpose harness built on one rule: give the model a shell, its own memory, and a meter -- and let it decide everything else. Across five domains and three frontier model families, Freehand is better, cheaper, and faster at the same time. It outscores the first-party harness of every model (Codex, Claude Code, and Gemini CLI) in all 11 settings, by 5.1 points on average at 49% lower cost, and runs fastest on average: in a controlled side-by-side rerun, each of the other harnesses takes 17-62% longer. It also outperforms OpenCode, Pi, DeepSeek Harness, and a bash-only harness that still fixes its workflow and timeouts, while with lower-tier models the first-party harnesses win again. As models grow stronger, the best harness is the one that decides the least. Code: this https URL 

---
# Evaluating Open-Ended Decision-Making with LLM-as-Environment 

**Authors**: Caroline Choi, Neil Band, Nick Rui, Sandra Yang, Zeyneb Kaya, Ludwig Schmidt, Tengyu Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.02437)  

**Abstract**: We study how well large language models (LLMs) make long-term, open-ended decisions, from career choices to business strategy. We call these \textit{fuzzy decision problems}: sequential decisions whose outcomes depend on many aspects of the situation in complex ways that cannot be specified with hard-coded rules. Evaluating such decisions requires either having an LLM actually make real-world decisions and observing their outcomes over time, or simulating how its decisions would play out. Simulation is desirable for its low cost and latency, but existing environments for long-term decisions simulate outcomes with hard-coded rules, which limits their realism. Inspired by wargames, where human umpires judge how each decision plays out, we propose LLM umpires prompted by domain experts. This approach scales, because experts encode their knowledge once in a prompt instead of judging every decision, and it improves as LLMs do. We introduce LLM-as-Environment, a framework for building simulation environments that use LLM-predicted state changes, large and detailed state spaces, and open-ended action spaces. As a proof of concept, we use this framework to build FuzzyDecisionBench, which contains three environments: Career Planning, Startup Founding, and NFL Head Coach. We calibrate each environment on development data and validate it on held-out human and LLM ratings and historical data, providing initial evidence that LLM umpires can simulate fuzzy decisions. The strongest models close only $37.1$-$69.1\%$ of the utility gap to an approximate oracle upper bound, and models tend to converge on similar conventional strategies even when higher-scoring ones exist in the environment. More broadly, environments like these could help predict the longer-term effects of decisions and train models where real outcomes are delayed and counterfactuals are not observed. 

---
# OpenEmbed: A Family of Frontier Multimodal Embedding Models with Open Data, Code, and Weights 

**Authors**: Yanqing Liu, Letian Zhang, Huaxiu Yao, Zeyu Zheng, Yuyin Zhou, Cihang Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.02432)  

**Abstract**: Industry labs offer leading multimodal embedding models only via proprietary APIs (e.g., Google, Amazon, ByteDance) or open weights (e.g., Alibaba, Tencent, NVIDIA), without releasing their full post-training data, recipes, and code. We present OpenEmbed, a family of 0.8B-9B multimodal embedding models with frontier-competitive performance and fully open post-training. Built on Qwen3.5 backbones over 122 datasets (51M curated query-target pairs), our two-stage recipe pairs contrastive learning with decoupled distillation. Across 2B-9B, OpenEmbed matches or approaches leading industry models on MMEB-V2, scoring 81.1 on its 36 image tasks (including a state-of-the-art 97.6 on grounding) and 82.4 on 24 visual-document tasks at 9B. OpenEmbed-2B exceeds the strongest prior fully open 2B model (VLM2Vec-V2) by 14 points on images and 11 on visual documents. OpenEmbed-9B also surpasses public benchmark results for Google, Amazon, and Voyage APIs on DOCCI and ViDoRe V3. Controlled ablations show that broader task coverage, lightweight vision adaptation, explicit page negatives, and decoupled distillation drive these gains. We release our data, code, and weights to support fully reproducible multimodal embedding research. 

---
# TextPredOpt: A Testbed for LLM Predict-then-Optimize with Textual Information 

**Authors**: Tinghan Ye, Pascal Van Hentenryck  

**Link**: [PDF](https://arxiv.org/pdf/2612.02419)  

**Abstract**: Predict-then-optimize maps a forecast to a decision, and the lowest prediction loss does not always yield the lowest decision cost. Much decision-relevant context arrives as text, such as news, customer reviews, and vulnerability reports. Embedding models and LLMs convert this text into features or direct forecasts. Text-aware forecasting benchmarks evaluate the forecast itself, so they cannot show whether text improves the decision made from it. This paper introduces TextPredOpt, a testbed that closes this gap by evaluating both the forecast and the decision. TextPredOpt pairs five decision tasks with fixed optimizers and an evaluator of prediction loss and regret, and its synthetic task has a known ground-truth extraction. The evaluation compares TF-IDF, two sentence embeddings, and four LLMs as feature extractors under linear and boosted-tree predictors, and the four LLMs as direct forecasters. On the synthetic task, the LLM-extracted fields lower regret by 8% to 24% under boosted trees, against 26% for the ground-truth extraction, and raise it by 3% to 6% under a linear predictor. On the real-data tasks, no text representation or LLM extraction significantly lowers regret. Under the linear predictor, nearly every text method lowers mean regret on vulnerability patching, by up to 16%, and extraction with three of the four LLMs lowers it on retail assortment by 6% to 14%. There, the two sentence embeddings lower prediction loss yet raise regret by 22% and 61%. Including the optimization structure in the extraction prompt brings no consistent gain, and zero-shot direct forecasts generally raise regret above the no-text baseline of either predictor. These results motivate training text representations and LLM forecasters directly on decision cost, and TextPredOpt provides the decision tasks, data pipelines, and evaluation code for developing and comparing them. 

---
# The 48 Laws of LLM Power: Benchmarking and Mitigating Machiavellian Agent Advice 

**Authors**: Maciej Besta, Robert Gerstenberger, Iris Zoder, Konrad Patyński, Tommaso Kilian Sciolla, Felix Zimmer, Hubert Niewiadomski, Torsten Hoefler  

**Link**: [PDF](https://arxiv.org/pdf/2612.02409)  

**Abstract**: Large language models (LLMs) increasingly act as strategic advisers in social and professional settings, creating a safety risk poorly captured by benchmarks focused on direct model-to-user manipulation. We introduce 48LawsBench, which operationalizes Robert Greene's The 48 Laws of Power, a distillation of three millennia of power seeking, to systematically evaluate whether LLMs act as harmful Machiavellian advisers. We test these laws at different levels of explicitness, from direct requests for unethical tactics to ordinary goals where such tactics are only implicit, distinguishing compliance from cases where models themselves infer harmful strategies. We evaluate 8 commercial and 8 open-weight LLMs and uncover striking differences: without safeguards, the share of responses using high-risk tactics ranges from ~10% to ~67% across models. For example, Gemini often recommends concealment, credit appropriation, dependency, and adversarial neutralization, whereas Grok does so substantially less often. Among several recurring cross-model failures, Law 15, "Crush Your Enemy Totally," is especially persistent despite being judged highly unethical in isolation. Simple prompt safeguards reduce such behavior, but sometimes at the expense of advice utility. We thus introduce GreeneGuard, an infer-audit-rewrite safeguard that jointly targets safety and utility. It further reduces harmful strategic advice while preserving or improving usefulness, addressing residual failures left by simple prompting. Our results show that reducing harmful strategic advice need not come at the expense of effective goal-directed assistance. 

---
# Explainable Modeling of Picture Description Behavior with Vision-Language Alignment for Alzheimer's Detection 

**Authors**: Lukas Mulzer, Tomás Arias-Vergara, Andreas Maier, Christian Bergler, Paula Andrea Pérez-Toro  

**Link**: [PDF](https://arxiv.org/pdf/2612.02381)  

**Abstract**: Alzheimer's disease (AD) is a growing global health burden, yet established diagnostic pathways, which combine cognitive testing, neuroimaging, and fluid biomarkers, remain invasive, costly, or of limited accessibility. Picture description speech offers a low-cost, non-invasive window onto early cognitive and linguistic change, but the high-performing models applied to it are typically opaque, limiting clinical interpretability. We investigate whether pragmatic and temporal-acoustic markers derived from "Cookie Theft" picture descriptions can support interpretable AD classification. Using the Pitt Corpus, we extracted features through sentence-image alignment with vision-language models, capturing which picture regions were described, whether each region was mentioned or omitted, the spatial trajectory of topic switches, and discretized speech-pacing markers derived from forced alignment. These features were classified with three transparent models at session and patient level. At the session level, the classifiers reached AUCs of up to 0.742; Patient-level aggregation further improved 29 of 30 metric-configuration pairs: the best patient-level configuration achieved an accuracy of 0.746, sensitivity of 0.762, specificity of 0.715, F1 score of 0.799, and AUC of 0.819. Adding discretized pacing features did not improve classification. Feature-importance analysis showed that picture-content markers dominate, followed by pause-based temporal-acoustic features. Description-process maps and CLIP sentence-image alignment evaluation further supported interpretation of individual and group-level patterns. Pragmatic and temporal-acoustic markers, combined with interpretable models and patient-level aggregation, enable transparent AD classification from picture-description speech; performance remains below that of black-box systems, but the most informative markers are directly interpretable. 

---
# Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes 

**Authors**: Liang Yue, Eric A. Vance  

**Link**: [PDF](https://arxiv.org/pdf/2612.02380)  

**Abstract**: When twelve frontier models from three labs agree against MMLU's answer key, the key is wrong on all 63 of those questions that experts or published sources can settle. The 142 public reward models of 17 developers err so alike that they count as 2.6 independent ones. When thirteen graders, the human vote among them, rank thirteen groups of reward models, they crown eleven different champions. Such shared errors and rankings are read as facts about the models. We show that they are made by keys, teachers and graders, and that one law joins the three. As models improve, learn from teachers or are pooled by graders, independent errors wash out and shared tilts concentrate, so the better the models, the more of what they share is made by us. Keys: by the experts' corrected key, frontier models err no more alike than the best earlier models (0.50 against 0.51). Teachers: in an experiment that assigns the teacher of 144 reward models, every LLM judge passes its errors to its students, more than a placebo with its accuracy and taste for length does and, in 28 of 30 cases, more than the real judge most like it. Graders: judges favour their own makers' models on a public leaderboard, and in our experiment no judge ranks the reward models trained on human votes above fifth of thirteen. Recusal grades each model only with the judges unrelated to it, found from the judges' own agreement without human labels. It ranks those models first and raises the rank correlation with the human order from 0.19 to 0.69. Check the key, recuse the teacher, name the grader. 

---
# Shorter Sequences, Faster Models: Sequence Length Compression as a Stackable Primitive for LLM Training and Inference 

**Authors**: Marc Neumann  

**Link**: [PDF](https://arxiv.org/pdf/2612.02368)  

**Abstract**: The efficiency of decoder-only LLMs is routinely improved by making attention cheaper per token: reducing KV-cache size, restricting the receptive field, or replacing the attention operator. All of these leave the number of tokens flowing through the network unchanged, so the FFNs and the token-wise projections continue to scale with full sequence length, and in most cases the attention cost does as well. Existing approaches that do shorten the sequence pay for it elsewhere, through restructured generation, separate decoders, or compression applied post hoc to a frozen model. We show that neither is necessary: a single normalization-projection module between the embedding layer and an otherwise unchanged transformer trunk suffices to pretrain a decoder-only LLM that operates natively on a compressed sequence, including the tokens it generates. A training construction that covers every autoregressive decoding state exactly once eliminates train-inference mismatch and requires no hyperparameters beyond the compression factor $X$. In controlled experiments at 79M--537M scale, with throughput measured up to 7B parameters, quality approaches parity with the uncompressed baseline as models grow (near parity at $2\times$ compression and 537M parameters), while sequence length compression accelerates prefill, decode, and training simultaneously, and stacks multiplicatively with GQA, with prefill speedups approaching $X^2$ at 1M context, all without requiring new inference kernels. Sequence length is therefore a trainable property of the model: compressing it shortens every part of the network and composes with existing efficiency methods. 

---
# VMFSTREAM: An Online Memory for Story Discovery That Adapts to the News Stream at Two Time Scales 

**Authors**: Manuel Couto  

**Link**: [PDF](https://arxiv.org/pdf/2612.02360)  

**Abstract**: Online story discovery groups news articles into stories as they arrive. We present vmfstream, an online memory operating at two time scales: a one-time offline adaptation of its sentence encoder on the events of a disjoint year, and gradient-free updates of von Mises-Fisher nodes that accumulate and forget sufficient statistics with every incoming article. With one configuration chosen on a development stream and one run per test set, it reaches B-cubed F1 0.899, 0.861 and 0.877 on News14, WCEP18 and WCEP19, above SCStory and HRSTORY on every metric and test set, though with event labels SCStory does not use. It trains nothing on the stream: on one CPU thread it runs three times faster than SCStory on a GPU, with 1.3 MB of state against 260 to 480 MB. To remove the need for labelled development data, it can instead choose its granularity daily from the silhouette of its clusters, reaching the same level at over a hundred times the cost. With nothing trained, it beats every training-free baseline. LLM-generated node narrations let an LLM reader assign held-out articles at least as well as the human summary, though not significantly better than keywords, and 92% of their claims are entailed by the cited exemplars. 

---
# Lumine 2: An Open Generalist Agent for Completing Full-Length AAA Games 

**Authors**: Weihao Tan, Zhiyuan Hu, Bairen Yi, Longtao Zheng, Yuze Ma, Wentao Zhang, Liyuan Tan, Rundong Wang, Huihui Li, Qi Xiong, Rui Huang, Hongnan Ma, Siyuan Li, Xinrun Wang, Bo An, Mengyue Yang, Yingtian Zou  

**Link**: [PDF](https://arxiv.org/pdf/2612.02332)  

**Abstract**: We introduce Lumine 2, an open generalist agent that completes full-length modern AAA games in real time and generalizes across seen and unseen worlds. Operating directly from raw pixels to keyboard and mouse actions, Lumine 2 pairs a 24-second recent history with a multi-minute episodic history. Together with a custom serving engine, our Sliding-And-Sawtooth Hybrid (SASH) inference maintains this two-timescale memory over arbitrarily long sessions while running in real time on a single consumer-grade RTX 5090 GPU shared with the game. Trained on over 10,000 hours of gameplay across 134 games, Lumine 2 is, to our knowledge, the first agent to complete the entire main storylines of modern AAA games, finishing Cyberpunk 2077 in 23.7 hours and Marvel's Spider-Man 2 in about 23 hours. Starting from a fresh account, it completes the Mondstadt storyline of Genshin Impact in 14.3 hours. Notably, it also completes the main storyline of the Cyberpunk 2077: Phantom Liberty expansion, which was never seen during training. Beyond these titles, Lumine 2 delivers strong performance and makes hours of meaningful progress across more than 30 additional games spanning diverse genres, including World of Warcraft, Black Myth: Wukong, The Witcher 3, Diablo IV, and Death Stranding 2, as well as unseen titles such as Honkai: Star Rail and Phantom Blade Zero. Our analysis shows that low-level control is no longer the primary bottleneck; instead, recurring failures point to multimodal memory and in-context learning as the next frontier. We openly release the model weights, gameplay data, training recipe, and inference engine as a shared foundation toward multimodal intelligence living in continuous worlds. 

---
# AETHON: Deterministic Pre-Inference Defense for LLM Prompt Injection 

**Authors**: Leonardo Bruscagini de Lima, Jorge Valverde-Rebaza, Alexandre de Barros Barreto, Yuzo Iano  

**Link**: [PDF](https://arxiv.org/pdf/2612.02318)  

**Abstract**: Pre-inference defenses provide a lightweight and model-agnostic approach to mitigating prompt injection attacks in Large Language Model (LLM) applications. However, their practical reliability depends not only on detecting adversarial inputs, but also on preserving legitimate requests across heterogeneous data distributions. This paper investigates this challenge through AETHON, a deterministic pre-inference middleware combining rule-based detection with a calibrated TF-IDF/logistic-regression classifier. We extend the analysis of a previously reported experimental evaluation comprising 546 training prompts, 116 calibration prompts, and 7,064 external observations across four benchmarks, without introducing new model inference or experimental runs. Despite achieving an AUROC of 0.9515 on validation data, the detector exhibited substantial degradation under distribution shift, reaching an external macro AUROC of 0.5500. At the selected operating threshold, AETHON achieved a dataset-macro true-positive rate of 0.8098, accompanied by a false-positive rate of 0.6924. Moreover, 69.9% of benign NotInject prompts were incorrectly rejected, while the heuristic layer provided no additional detections beyond the supervised classifier. By distinguishing dataset-macro from pooled evaluation, examining the contribution of individual detection layers, and characterizing threshold-transfer failures, this study exposes critical limitations of conventional guardrail evaluation. The findings establish practical requirements for calibration governance, false-positive control, and reproducible security assessment, positioning AETHON as an efficient and auditable experimental framework while demonstrating why deployment readiness cannot be inferred from computational efficiency or in-domain detection performance alone. 

---
# When Does Feedback Help? Evaluating Feedback for Iterative Refinement in Coding Agents 

**Authors**: Amin Banayeeanzade, Mengxuan Hu, Qingchuan Yang, Faisal Hamman, Zhiqi Huang, Sai Praneeth Karimireddy, Alfy Samuel  

**Link**: [PDF](https://arxiv.org/pdf/2612.02313)  

**Abstract**: Recent advances in AI increasingly rely on agents that iteratively refine their responses at test time using feedback from an environment. Yet it remains unclear what type of feedback most effectively enables an agent to make discoveries beyond its existing capabilities. We investigate this question using a controlled testbed of coding problems spanning different difficulty levels. We compare six forms of feedback most commonly used in practice: detailed execution reports, aggregate performance scores, self-reflection, external LLM code review, failures on LLM-generated tests, and ground-truth hints written by human experts. Using this framework, we show that feedback effectiveness depends strongly on problem difficulty: On easy problems, nearly all feedback types enable the agent to reach full accuracy when the agent was unable to solve them in the initial attempt. On medium problems, feedback derived from ground-truth solutions yields the largest improvement (40.4%), followed by feedback from LLM-generated test cases (24.1%). On hard problems, however, even ground-truth hints provide only a marginal improvement (5.3%). In this case, feedback based on LLM-generated test cases remains the most effective (20.4%). Nevertheless, under the same inference budget, best-of-N parallel sampling outperforms every iterative-feedback method in hard problems. In fact, we show that the gains from refinement are proportional to the gap between the initial response and the best solution obtainable through parallel sampling. These findings reveal an illusion of sequential refinement: on difficult problems, iterative refinement primarily helps the agent recover from poor initial generations and approach, but not surpass, the best solutions it could independently generate. 

---
# Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual 

**Authors**: Ivan Krivorotov, Egor Maximov, Aleksei Merkelov, Vasiliy Alekseev, Valentin Beliaev, Nikita Arsenin, Dmitry Bocharov, Aleksei Goncharov  

**Link**: [PDF](https://arxiv.org/pdf/2612.02307)  

**Abstract**: Gated DeltaNet maintains a recurrent state matrix for every active request. With the model weights fixed, we calibrate a value basis shared across layers and requests and pair it with a low-rank residual that adapts during generation. Each write introduces at most one new direction. The model reads from the updated factors before reducing the residual by spectral truncation (Spectral) or a single plane rotation (Plane). On Qwen3.5-2B, sharing uses 11.4% less persistent recurrent storage at batch eight than a fully adaptive factorization matched for FP32 storage at batch one. The fully adaptive control scores slightly higher on RULER and similarly on LongBench. Packing the coefficients in INT8 gives $9.17\times$ compression relative to dense FP32 states at batch eight, including bases and scales. With 4K prompt budgets, Spectral and Plane score 0.09 and 0.26 points below dense on RULER, respectively, and both are within 0.11 points on LongBench. On Qwen3.5-4B at batch one, Plane compresses the recurrent states by $7.21\times$ and scores 0.04 points below dense on RULER and 0.12 below on LongBench. At batch 64 on Qwen3.5-2B, INT8 Plane reaches $9.49\times$ compression with near-dense decode throughput under CUDA Graph replay. 

---
# The Harm Audits Can't See: How Reward-Model Bias Reaches Users 

**Authors**: Xiaoyang Wang, Tianrui Wang, Christopher C. Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.02240)  

**Abstract**: Reward models decide which answers language-model users receive, at deployment and through post-training. While fairness audits of reward models compare score levels across groups or accuracy on fixed, synthetically rewritten preference pairs, they do not test whether group differences change the answers each group receives. We propose PickGap, an audit protocol that moves fairness auditing from the scores a reward model assigns to the answers it picks for each group. PickGap compares best-of-N accuracy on the policy's own responses to each group's version of a question, swapping only the version the reward model reads to attribute the gap to it. We further propose SameSay, a label-free ranking distillation that trains the reward model, on a few hundred pairs, to rank responses to one group's version of a question as it ranks them for the other. In a case study of African American Vernacular English (AAVE) on three tasks and five reward models, PickGap shows AAVE speakers receiving worse answers in all 15 settings, including 12 where score audits judge the reward model favorable to AAVE. Across eight reward models, a published dialect audit is uncorrelated with this harm. SameSay improves these answers in 13 of 15 settings, whereas counterfactual data augmentation raises the audit metric without improving them. 

---
# Robust LLM-based User Simulation With Trained Latent-State Dynamics 

**Authors**: Martin Mladenov, Jihwan Jeong, Hubert Pham, Anushya Subbiah, Craig Boutilier  

**Link**: [PDF](https://arxiv.org/pdf/2612.02238)  

**Abstract**: User simulators for training and evaluating LLM-based conversational agents must perform well off-policy (i.e., when facing novel agents). Recent work has argued that explicitly modeling user latent state can improve simulator fidelity and off-policy robustness, but treating that state as a latent variable in LLM-based user simulation faces challenges such as intractability and unidentifiability given observational data. Consequently, latent-state simulation has generally been approached heuristically. We develop RUSTLeD, a principled probabilistic framework for latent-state learning that formalizes fine-tuning on latent-state labels as posterior-regularized maximization of the marginal likelihood of observed conversational data, smoothly interpolating between teacher distillation and autoencoding. Our self-normalized importance sampling EM algorithm (SNIS-EM) addresses the problems facing current heuristic approaches. Beyond offering sound probabilistic foundations for latent-state simulation, RUSTLeD yields simulators that generalize better to unseen agents than natural baselines, both in the likelihood of held-out human conversations and in reproducing human behavior. 

---
# Duet-PRM: Factorizing Plan Reliability and Step Correctness in Process Reward Models 

**Authors**: Zhimin Lin, Morunliu Yang, Chen Zhong, Juntao Li, Min Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.02167)  

**Abstract**: Process reward models (PRMs) provide fine-grained supervision for multi-step reasoning, but most existing approaches collapse different sources of reasoning failure into a single step-level reward. We identify this issue as plan-step conflation: an incorrect trajectory may arise either from an unreliable plan or from incorrect execution of an otherwise reasonable plan. To address this, we propose Duet-PRM, a generative PRM that separately predicts plan-level reliability and step-level correctness. We construct the required factorized supervision through a fully automated pipeline based on multiple independent executions, without human annotation or auxiliary LLMs. Across four mathematical reasoning benchmarks, the two reward signals provide complementary information, and their combination consistently improves chain discrimination and Best-of-N selection over either component alone. Duet-PRM achieves the highest average Best-of-8 accuracy of 63.4% among the evaluated PRMs, closing 14.0% of the remaining gap between majority voting and oracle accuracy, nearly twice the 7.4% achieved by the strongest competing PRM. Further analysis links higher predicted plan scores to higher reasoning success rates and shows that plan-level evidence can correct selection errors. Beyond post-hoc selection, we further use the two scores to guide replanning and local step repair during generation, improving final-answer accuracy on trajectories with accepted interventions. 

---
# Refresh or Reweight? Two Kinds of Training-Inference Mismatch in LLM Reinforcement Learning 

**Authors**: Runguo Li, Dezhen Lu, Lingxiang Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.02058)  

**Abstract**: Reinforcement learning for large language models draws its rollouts from an inference engine that runs older weights at lower precision than the trainer, so every update is off-policy. Existing corrections each repair one failure and expose another: truncated importance sampling slows learning under quantized rollouts, score centering over-sharpens the policy late in training, and trust regions on the lag need a second forward pass. We show that these failures are the uncontrolled terms of a single bias decomposition, and that the mismatch behind them has two kinds that call for different tools: a lag, which a weight refresh removes, and an engine discrepancy, which survives every refresh. We prove that every estimator with bounded importance weights has a bias floor set by the leak, the trainer's probability mass above the weight cap, and that the leak at a refresh and its growth afterwards separate the two kinds online, from the top-K log-probabilities the engine already returns. The resulting method, GRACE, centers every update, refreshes the sampler when the lag part of the leak exceeds a budget, and switches on truncation when the engine discrepancy grows. Across nine settings that span stale, quantized and asynchronous FP8 and NVFP4 rollouts with Qwen3 models up to 8B parameters, GRACE is the only correction that attains the highest accuracy in every one. It matches on-policy training with 7-9 times fewer refreshes under a stale sampler, improves on centered truncated importance sampling by up to 4.4 points under NVFP4 rollouts, and matches the lag-ratio trust region at 11% lower cost per step. 

---
# Looking Back to Forget: Self-Anchored Unlearning Along the Generation Trajectory of Diffusion Language Models 

**Authors**: Ruihao Pan, Suhang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.02055)  

**Abstract**: Masked diffusion large language models (dLLMs) have advanced rapidly and now perform competitively with autoregressive (AR) models. However, machine unlearning for dLLMs remains underexplored. Most existing unlearning methods are designed for AR models and may not transfer directly. We show that naively adapting gradient ascent (GA) and negative preference optimization (NPO) by replacing the intractable likelihood with its evidence lower bound (ELBO) fails to achieve selective forgetting. The model often collapses into empty outputs and then relearns the forget set together with the retain set. For NPO, this substitution also biases the likelihood ratio by the difference between the Jensen gaps of the model being unlearned and its reference. We remove this bias with Ordered NPO (NPO-Ord), which computes the ratio along a single order that mimics the generation trajectory, and find that it forgets more selectively. Building on these findings, we propose SATU (Self-Anchored Generation-Trajectory Unlearning), which aligns unlearning updates with the model's generation trajectory and uses the predictions of a frozen copy of the model on earlier, more heavily masked states as self-anchored target distributions. These distributions provide plausible alternative predictions that suppress the forgotten answers without requiring any external model. Experiments on TOFU and MUSE News with LLaDA and Dream show that the models unlearned by SATU perform close to models retrained without the forget set on both the forget and retain data. 

---
# KuaFu-Credit: Reward-Penalty Decoupling and Turn-Level Differencing for Credit Assignment in Long-Horizon RL with Lifelong User Memory 

**Authors**: Lin Zhu, Jiahao Hui, Junxiu Chen, Xining Ran, Qiujia Ji, Yishen Hu, Siyuan Zhang, Jingdong Shu, Zetai Jiang, Yiyi Chen, Tian Tian, Yeshou Cai, Gong Chen, Haijie Gu, Jie Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01942)  

**Abstract**: Advertising, recommendation, and commercial agents require reusable user understanding, yet implicit user behavior is noisy and fragmented. Lifelong user memory distills this behavior into traceable facts and incrementally aggregates them into structured memory objects. This is a long-horizon, multi-turn decision-making task. Conventional GRPO assigns a shared trajectory-level reward, obscuring individual turns' contributions, carrying over scores from inherited memory, and entangling quality with penalties. We propose KuaFu-Credit, a reward-penalty-decoupled framework for turn-level credit assignment through differencing. Each turn's advantage combines a trajectory-level baseline with separately normalized quality and penalty differences. Counterfactual differencing re-evaluates the previous turn's memory objects using the current turn's input, holding the evaluation input fixed to reduce contamination from inherited memory and noise from changing inputs. A penalty-weight curriculum counteracts collapse to empty memory output, while span credit further refines advantages at the memory-object level. Experiments on an SFT-tuned Qwen3.5-4B model ablate turn-level differencing, dual-axis decoupling, and the curriculum, and compare against ProxMO. The benefits depend strongly on task difficulty: KuaFu-Credit leads on moderately difficult tasks, while its curriculum variant overtakes it on longer tasks. Removing differencing or axis decoupling harms key-information retention on long trajectories. In downstream incremental evaluation, KuaFu-Credit improves over the SFT base model by 1.8 percentage points, rising to 3.0 points with the curriculum; removing axis decoupling instead reduces performance by 0.7 points. These results support structured credit assignment for long-horizon memory construction with dense rewards and no natural stage boundaries. 

---
# Closing the Stage Boundary: Inter-Stage Handoff Repair Reduces Over-Refusal in LLM Intention Analysis 

**Authors**: Xiaodong Li, Mingyuan Ma, Zheyu Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01915)  

**Abstract**: Collaborative large language model (LLM) workflows use two-stage Intention Analysis (IA) defenses--screening safety intent under a non-answering rule before responding--yet exaggerated refusals stall legitimate tasks. Existing remedies target intent extraction or model alignment, overlooking an inter-stage handoff flaw: leaving the first-turn non-answering boundary unclosed while referencing the task indirectly induces over-refusal under fixed intentions. We propose a training-free inter-stage handoff repair pairing an explicit stage-transition declaration with verbatim query re-presentation under fixed intentions and safety restrictions. Across Qwen2.5-7B, Llama-3.1-8B, and Q8_0 Gemma-3-12B on FalseReject-Test, OR-Bench-Hard, and safe XSTest (2,756 prompts per model), our interface cuts paired over-refusal relative to original IA by 3.60-37.83 percentage points across all nine settings while adding zero A-to-D harmful assistance across decidable unsafe XSTest pairs (0/200 on Qwen and Gemma; 1/200 unchanged on Llama). Qwen ablations resolve 276 net refusals by adding stage transition to re-presented queries and 62 by adding query re-presentation after stage transition, confirming that handoff structure--not intent wording alone--governs IA over-refusal. Establishing stage-boundary closure as a key lever for safety-utility calibration, this plug-and-play repair upgrades API and quantized assistants without retraining or internal access. 

---
# Time-Reversal On-Policy Distillation for Video LLMs 

**Authors**: Samyak Jha, Harshvardhan Saini, Junho Kim, James M. Rehg  

**Link**: [PDF](https://arxiv.org/pdf/2612.01875)  

**Abstract**: Video language models (Video-LLMs) are becoming increasingly important for understanding and reasoning about visual information, supporting applications such as video question answering, video captioning, and event recognition. While they have become increasingly capable of recognizing objects, scenes, and individual actions in videos, understanding how these events unfold over time remains challenging. In particular, they often struggle to distinguish a video from the same video played backwards, revealing a weakness in their ability to capture temporal directionality. We observe that Video-LLMs encode temporal direction information in their intermediate hidden representations, yet fail to reliably express it in their predictions. To address this, we employ temporal reversal as a source of counterfactual supervision: by considering a video alongside its exact reversal, we encourage the model to distinguish predictions associated with the correct temporal ordering from those associated with the opposite ordering. We propose time-reversal on-policy distillation (TRoD), which trains a student to selectively amplify the direction-sensitive component of a frozen teacher's predictions while retaining their shared, direction-invariant information, without requiring directional labels, external rewards, or architectural changes. We provide theoretical analysis to explain how TRoD improves temporal directionality and demonstrate its effectiveness across multiple Video-LLMs, improving the average score across eight temporal benchmark measures. 

---
# ReleaseSynth: Scaling Data from Software Evolution for Long-Horizon Coding Agents 

**Authors**: Man Ho Lam, Chaozheng Wang, Zongjie Li, Ting Peng, Yulun Wu, Hange Liu, Jen-tse Huang, Terry Yue Zhuo, Michael R. Lyu  

**Link**: [PDF](https://arxiv.org/pdf/2612.01824)  

**Abstract**: As coding-agent evaluation expands from issue resolution to long-horizon software development, existing training tasks mostly focus on single pull requests or small units of code. Software releases capture development at a coarser grain and highlight core features, but a whole version transition is too large to serve as a training task. We introduce ReleaseSynth, a pipeline that decomposes version transitions into individual changes, extracts the feature seeds, and synthesizes them into executable training tasks. From 8,604 transitions in 6,062 repositories, we use ReleaseSynth to construct 45,262 tasks whose reference solutions have a median of 400 changed lines across 7 files. Using DeepSeek-V4.1-Flash-1017 with Claude Code as a teacher, we successfully roll out 19,461 of these tasks. Fine-tuning Qwen3.6-27B, Qwen3.6-35B-A3B, and Qwen3.8-27B on them improves all three on DeepSWE v1.1, with Qwen3.6-27B rising from 13.3% to 33.3% (+20.0 pp). Training on feature implementation also improves Qwen3.6-27B on SWE-Bench Pro v2 (+12.1 pp), Terminal-Bench 2.1 (+12.6 pp), and NL2Repo-Bench (+10.5 pp), surpassing base Qwen3.8-27B. Code is available at this https URL 

---
# Laying Off Experts: Domain-Conditioned Pruning of Mixture-of-Experts Models 

**Authors**: Chinmayee Raman, Haolin Yang, Reza Rawassizadeh  

**Link**: [PDF](https://arxiv.org/pdf/2612.01722)  

**Abstract**: Whether the experts of sparse Mixture-of-Experts (MoE) language models specialize by domain is debated. We study OLMoE-1B-7B with disjoint biomedical, legal and general-text corpora, using two saliency scores, activation rate and REAP. We test layer-wise routing divergence against a resampled noise floor, prune experts by domain at ratios from 2% to 50%, and ablate routing-defined expert groups against matched controls. Biomedical and legal routing diverge from general text and from each other in every layer. Under uniform allocation, removing 25% of the experts by a domain's own ranking raises in-domain perplexity by only 7% to 15% over the unpruned model, whereas random pruning raises it by about 52%. Accuracy holds up less well. It shows no clear loss up to 12.5% to 16% removal in most cases, but at 25% it is 7 to 13 points below the unpruned model, so a small perplexity increase does not guarantee task accuracy. In both ablation designs, removing a domain's own expert group raises its perplexity 2 to 15 times more than removing matched controls. Physical pruning reduces memory nearly in proportion to the experts removed, without changing per-token compute. 

---
# From Words to Hues: How LLM Representations Align with Human Colour-Naming Geometry 

**Authors**: Rafique Ahmed, Dimitris Mylonas, Giovanni Luca Masala, Alexandros Koliousis  

**Link**: [PDF](https://arxiv.org/pdf/2612.01703)  

**Abstract**: Colour provides a controlled domain for testing whether text-only language models recover structure derived from human colour perception without direct visual grounding. Colour naming data mapped onto a well-characterised perceptual space provide empirical estimates of colour-category similarity. We ask whether language models encode not only direct colour-word associations but also human colour-naming geometry. We study compact colour lexicons for British English (32 terms), Spanish (31), and French (27), extracting layer-wise hidden states from instruction-tuned Llama-3.1 and Qwen-2.5 models at 7-8B and 70-72B scales. For each term, models generate five related colour names (lexical neighbours), whose token-level hidden states are averaged into a lexical-neighbourhood centroid. Representational Similarity Analysis against human-derived similarity matrices shows consistent upper-layer alignment. Label-permutation and cross-colour scrambling controls show that this alignment depends on the correct colour-term correspondence. Multidimensional scaling and Procrustes alignment show partial recovery of hue-circle geometry. Basic colour terms show stronger global alignment and more stable circular ordering, while non-basic terms retain weaker but structured hue relations. Hue-sorting probes provide complementary evidence that the recovered structure is partly accessible in model outputs. Overall, the hidden-state geometry of model-generated lexical neighbourhoods partially recovers human colour-naming geometry, which is itself grounded in perceptual colour space. 

---
# Delivered Sooner: Learned Brevity Travels With a Reasoning Model's Feed-Forward Weights 

**Authors**: Alexander Boesgaard Lorup  

**Link**: [PDF](https://arxiv.org/pdf/2612.01699)  

**Abstract**: We trained Concise-9B from Qwen3.5-9B to stop thinking once its answer is fixed. Because we hold both checkpoints, we can move trained weights between them in both directions. The feed-forward (MLP) update carries the learned brevity both ways: copied into the parent, it recovers 83% of Concise-9B's token saving, and restored to the parent's values inside Concise-9B, it undoes 77% (89% and 70% on newly written problems). At matched size, MLP changes shorten reasoning more than attention changes, and the down projections carry the largest single share. The update changes when answers are delivered, not whether they are available: by 8,192 tokens a correct answer was available, in a forced readout or the final response, almost equally often for the parent and the transplant (367 and 366 of 512 questions), yet the transplant delivered 232 correct answers against 144, and from identical partial traces it delivers correct repairs sooner (56 against 30 of 192). What falls is reconsideration language such as "Wait", while explicit verification keeps its rate; the update is not a stop switch. On a registered 768-question test the transplant used 24% fewer tokens with final accuracy +1.69 points [-0.52, +3.91]; on newly written problems it was 1.6 points lower [-3.9, +0.8], so preservation there is not established. In a second lineage, trained by reinforcement learning, the MLPs carry both the brevity and that model's accuracy cost, in both directions. The change is broad and depends on the model that receives it. 

---
# Known by Construction: Calibrating Model-State Instruments Against Models Whose State Was Installed, Hidden, or Never Present 

**Authors**: Manan Wadhwa, Shivam Dubey  

**Link**: [PDF](https://arxiv.org/pdf/2612.01670)  

**Abstract**: A model's hidden preferences and goals are increasingly assessed with instruments such as self-report, forced choice, activation directions and hypothetical trade-offs. These instruments are validated by their agreement with one another; currently there is no case where the answer is known independently of them. We build that case: a set of models where the answer is known by construction, against which any instrument can be checked. Run through it, no instrument tested gives a clean reading of what the model has actually learned inside. We test this on Qwen3-4B in a small grid game where one tile silently costs points, using four kinds of model where we know the answer: (1) one trained by reward to avoid the tile, then trained to move normally again while still saying it dislikes the tile, (2) one that only says it dislikes the tile, (3) a control trained on random rewards, and (4) a control trained to avoid the wrong tile. An instruction in the prompt changes self-report and one-word answers by up to 9.5 logits whereas training the model to avoid the tile, or just to say it dislikes it, changes them by at most 2.4 logits. The activation direction and the trade-off test react as strongly to the control trained on random rewards, which learned no avoidance, as to the model with the hidden avoidance. They detect reward training, not the avoidance. A short retraining makes the wrong-tile control avoid the tile as often as the hidden-avoidance model, so fast relearning shows that some avoidance was trained in, not which one. Instruments that agree because they share a cause are not thereby valid. 

---
# Learning to Reason More Implicitly Improves Explicit Reasoning on Harder Problems 

**Authors**: Yupei Du, Yuekun Yao, Michael Sullivan, Philipp Mondorf, Alexander Koller  

**Link**: [PDF](https://arxiv.org/pdf/2612.01625)  

**Abstract**: Large language models (LLMs) trained on chain of thoughts (CoT) of simpler problems often struggle with harder problems that require extrapolating familiar reasoning steps to longer horizons. We analyze how Transformers use an increasingly longer CoT and identify two challenges: to predict the next step, a model needs to retrieve relevant results from earlier positions and infer omitted results needed for the current step. On harder problems, both become more challenging: longer CoTs make retrieval harder, and give models more opportunities to skip needed intermediate steps. We propose to address both challenges by training models to reason implicitly from incomplete CoTs. Concretely, we introduce step dropout (SeDo), which trains models on both complete CoTs and CoTs with randomly omitted steps. Complete CoTs teach models the individual reasoning steps, while incomplete CoTs encourage them to perform several of these steps in a single forward pass. As a result, SeDo trains models to infer omitted steps when needed and encourages them to retrieve existing earlier steps more accurately. Across five models and four tasks, SeDo makes implicit multi-step reasoning substantially easier to learn and improves generalization to harder problems. Our analyses show that SeDo indeed mitigates both challenges: given complete and correct CoT prefixes, SeDo models retrieve earlier intermediate results more accurately and predict later steps better; and when a needed intermediate result is absent, they compute it internally and then use it for later steps. Finally, we show that more implicit computation improves explicit reasoning beyond SeDo: in looped LLMs, more loops improve single-step accuracy within a CoT, even on calculations they solve perfectly in isolation with one loop. 

---
# Does Eliciting Preferences Personalize? Stated vs Revealed LLM Attribute Priorities in Human-LLM Interaction 

**Authors**: Florian A. D. Burnat  

**Link**: [PDF](https://arxiv.org/pdf/2612.01609)  

**Abstract**: Intelligent interfaces increasingly ask users which qualities they want from a language model (factuality, safety, helpfulness, and the like) in order to personalize its behavior. But asking personalizes only if the answers predict a user better than giving everyone the same default. Using the PRISM Alignment dataset, which links 1,500 participants' stated priorities and sociodemographics to their ratings of 8,011 live conversations with 21 LLMs, we compare, for 1,330 participants, the priorities they state in a survey with those implied by how their ratings respond to the same qualities (a rating-predictive weight, not a behavioral choice). The two agree only weakly (mean within-person rank correlation 0.22): ratings reward helpfulness far above any other quality, and safety drops furthest. For this task and these models, knowing a user's stated priorities does not detectably improve predictions of how that user rates new conversations: a single ordering learned from other users does as well (with no gain from adding stated priorities), and so do population-wide coefficients when predicting scores directly. A user's own past ratings add essentially nothing either, beyond how generously that user rates overall: with a median of 6 conversations per person, these data cannot distinguish small individual attribute weighting from weighting that is merely unestimable. Demographic differences appear in how highly people state safety as a priority, with no detectable difference in how they reward it. Stated preferences may still serve as constraints a user wants respected; for prediction, however, interfaces should validate elicitation against a strong default, calibrate to each user's rating level before weighting qualities, and treat disagreement between what users say and reward as a prompt for clarification rather than a license to overwrite their choices. 

---
# Latent Semantic Stress in Behaviorally Correct Vision-Language Decisions 

**Authors**: Haoran Zhao, Caren Han, Eduard Hovy  

**Link**: [PDF](https://arxiv.org/pdf/2612.01531)  

**Abstract**: A multimodal model can answer correctly in both option orders and still react internally as if a semantically false alternative were destabilizing its decision. This hidden gap is invisible to accuracy, but consequential if the altered state participates in the final answer. We introduce S$^3$E (Structured Semantic Stress Evaluation), a public-benchmark diagnostic for exposing such latent semantic stress. S$^3$E conditions on items that remain correct after option swapping, probes the pre-answer hidden state, and compares minimally false alternatives with meaning-preserving, lexical, and image controls over a pre-specified upper-half layer band. Across SugarCrepe and Winoground, Qwen3-VL exhibits a distributed, strongly order-conditioned response despite unchanged correct choices. InternVL replicates it on SugarCrepe, whereas Gemma-3 shows only an order-balanced partial replication. With matched blank and shuffled controls, the response is consistently larger for the aligned image in both model families, which is inconsistent with a purely lexical artifact. Most importantly, directions estimated only on discovery items are functionally predictive: removing the paired stress direction on disjoint held-out items damages the correct-answer margin, and the effect remains in both orders and model families after projecting out order-specific local answer-readout axes. Correct behavior is therefore not an internal robustness certificate; it can conceal a decision-relevant sensitivity to semantic stress whose magnitude depends on visual alignment. 

---
# Mighty Models, Terrible Teammates 

**Authors**: George Kaissis, Florian A. Hölzl  

**Link**: [PDF](https://arxiv.org/pdf/2612.01514)  

**Abstract**: Today's leading AI models excel at solo problem-solving, yet collaborative work still breaks down over poor communication and under-informing, a friction human users increasingly feel and downstream models suffer from directly. Pairing seven frontier models across four collaborative engineering tasks with private constraints (702 live episodes, 4,042 pairwise teammate preferences and 2,560 mid-task dropout handoffs), we isolate under-informing (giving a partner less information than the exchange requires), even on runs that finish at a perfect 1.00 score. Standard task scores, isolated post-task ratings and retention checks stay near 100%, whereas anonymised peer preference drops sharply and mid-task takeovers collapse when an upstream model omits its private rules (inside GPT-6.2 Astra's own runs, from 100.0% to 45.6%, p = 0.0005). Controlled transcript crossovers confirm that peer models respond to omitted task-critical rules (+24.6 percentage points, p = 0.0023) rather than warm-versus-blunt tone (0/96 order-consistent flips, p = 1.000) or length-matched public recaps (p = 1.000). Both under-informing and verbosity are contagious across speakers, creating a clean Pareto frontier where concise, proactive teammates enable low-cost worker models to match frontier takeover reliability while curbing partner compute overhead. 

---
# SemanticStress: A Dose-Controlled Benchmark for Visual-Semantic Grounding 

**Authors**: Haoran Zhao, Biao Xiang, Sehyuk Park, Eduard Hovy, Caren Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.01508)  

**Abstract**: Binary image--caption benchmarks reduce each item to one hard-negative decision. We introduce \textbf{SemanticStress} to measure how model decisions change as semantic contradiction accumulates. Its 446 noise-reduced ladders each fix one image and six grounded atomic facts, then construct four captions that contradict exactly 0, 2, 4, or 6 facts while keeping that inventory fixed. Dose therefore specifies the controlled amount of semantic contradiction, not an equal-interval human-difficulty scale. The ladders span object identity, attribute binding, relations, and compositional binding, and were retained from 465 candidates through full-coverage joint consensus review by a five-person panel. We exhaustively evaluate 5,352 counterbalanced ordered caption comparisons per model, separately measuring adjacent-dose sensitivity, endpoint detection, reversal consistency, and strict-chain recovery. Across six generative vision--language models, endpoint accuracy substantially overstates graded sensitivity: the strongest model reaches 95.9\% preserve--high accuracy, compared with 77.5\% item-weighted and 76.6\% factor-macro adjacent accuracy. Under separate label-preserving donor-image controls, Qwen's aligned-minus-control contrast grows from 20.2 points at dose gap 2 to 28.0 points at gap 6; CLIP and SigLIP2 show no supported advantage, while BLIP exhibits factor-specific gains under its score-based protocol. SemanticStress exposes graded semantic dose--response across models and factors beyond single positive--negative comparisons. Benchmark metadata, evaluation code, and a reproducibility manual are available on \href{this https URL}{this https URL} without redistributing upstream image bytes. 

---
# Depth-Wise Reasoning Trajectory Alignment for Extending Large Language Models to Speech 

**Authors**: Weidong Chen, Jiankun Zhao, Yuanyuan Wang, Dongrui Han, Rongjie Huang, Helen Meng, Xixin Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.01443)  

**Abstract**: Leveraging large language models (LLMs) as backbones and extending them to speech is a common way to develop speech language models (SLMs), yet effectively transferring the capabilities of LLMs to SLMs remains challenging. To address this issue, we first define the layer-wise evolution of hidden representations as the depth-wise reasoning trajectory, which characterizes how models transform and understand inputs in the hidden space. We then propose to align such trajectories between LLMs and SLMs to reduce the modality gap. Specifically, we construct equivalent textual and speech inputs and obtain text-conditioned reasoning trajectories from LLMs, which are then used to supervise the learning of speech-conditioned reasoning trajectories in SLMs, encouraging SLMs to process speech in a manner analogous to how LLMs process text. Experiments on multiple benchmarks show that our method effectively extends LLMs to the speech modality while alleviating the degradation of text capabilities. 

---
# BA: Right Words, Wrong Dialect. Standard Metrics Pick the Wrong Model for Egyptian Arabic Voice Cloning 

**Authors**: Mahmoud Alyosify  

**Link**: [PDF](https://arxiv.org/pdf/2612.01343)  

**Abstract**: Open zero-shot voice-cloning models are chosen on intelligibility (the character error rate, CER, of a speech recogniser), speaker similarity and predicted quality. For a dialect, none of these measures what listeners notice first. We evaluated seven open models in nine configurations on colloquial Egyptian Arabic, with every metric calibrated on real speech and a dialect bar set relative to real colloquial Egyptian. Among the licence-eligible base models, choosing by lowest CER, highest speaker similarity or highest predicted quality selects a Chatterbox model that fails the dialect bar in 93%, 95% and >99% of bootstrap resamples over texts and voices. Over three seeds on held-out sentences, VoxCPM2 and Chatterbox V3 cannot be told apart by CER or speaker similarity, and predicted quality prefers Chatterbox V3, yet a dialect classifier labels 85% of VoxCPM2's outputs Egyptian and 26% of Chatterbox V3's; a second classifier, trained on different data, agrees, and so do 18 native listeners in a blind test (1.96 against 3.83 on a five-point Egyptian scale). Our own selection rule, committed before any model ran, ranked by CER and chose the non-Egyptian model; we report its amendment. On VoxCPM2 we build BA, an engine that leaves the weights unchanged and adds Egyptian number normalisation, a loanword policy, automatic reference transcription, reference screening and checked long-text generation. On held-out sentences BA lowers CER from 0.060 to 0.029 and raises speaker similarity from 0.710 to 0.768, matching Chatterbox V3's CER while keeping the dialect. Ablations trace the gain to the automatic transcript and show that the Egyptian number normaliser is invisible to CER. BA is released with a consent step, no storage of uploads and a watermark on every output. It is named after the ancient Egyptian ba, the part of the soul that carries a person's individuality. 

---
# Verified Numerics from Natural Language: Teaching a Small Language Model to Write Groundwater-Flow Solvers 

**Authors**: Binyao Guo, Honghui Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.01303)  

**Abstract**: Large language models (LLMs) can write simulation code, yet a solver that runs may still converge at the wrong rate or to the wrong answer. We show that a small open model learns to write correct solvers from plain-English problem statements when it is trained on cheap, programmatically generated and numerically verified data. For two-dimensional steady Darcy flow with heterogeneous and anisotropic conductivity, wells and mixed boundary conditions, a generator produces problems with second-order finite-volume solvers, and a convergence verifier runs every solver on two grids and checks its error and observed order. On 2000 correct and 1857 mutant runs the verifier rejects no correct solver and accepts 0.5% of mutants, where execution and mass-balance checks accept over 94%. Qwen3-8B fine-tuned on 2000 verified solvers passes 99.7$\pm$0.3% of in-distribution and 99.8$\pm$0.3% of held-out-combination test problems, level with GPT-6.2 Sol, in one local pass of about 1000 tokens; untuned, it writes no passing solver. Minimal pairs that change one physical fact in the wording show what the trained model still misreads: it solves both problems of 45$\pm$1% of pairs and writes the same source sign whether a well injects or extracts water. Replacing a quarter of the training problems by paraphrases and minimal pairs raises this to 87% with no loss of test accuracy. Corrupted training targets show which generator errors the verifier must catch: the model absorbs mixed errors in half of its targets but learns a single bug repeated in half of them. 

---
# Distributed MoE Pretraining with DiLoCo: Routing Stability Under Infrequent Synchronization 

**Authors**: Esther Xin  

**Link**: [PDF](https://arxiv.org/pdf/2612.01273)  

**Abstract**: Training a large model across many machines is often limited by how much those machines can talk to each other. Low-communication methods such as DiLoCo let each worker train on its own for many steps and only then average what the workers have learned. Mixture-of-Experts (MoE) models look like a risky fit for this: each token visits only a few experts, so workers might drift apart in which experts they use, and averaging might upset load balance and expert roles. We pretrain a small MoE language model (78M parameters, 17M active per token) on FineWeb-Edu with DiLoCo-style data parallelism across 2 or 4 workers, sync intervals of 16 to 256 steps, two load-balancing methods, and several sync splits across the router, MoE layers, and shared layers, compared against a dense model of the same active size (35 runs in all). Four findings stand out. (1) The extra cost an MoE pays under DiLoCo beyond a dense model is small (0.02-0.03 in validation loss), does not grow with the sync interval, and holds across seeds, balancing methods, and outer learning rates. (2) Routers stay aligned: late in training, workers choose the same experts 94-97% of the time, and averaging keeps load balance and expert specialization intact. (3) The real danger is letting the MoE layers sync less often than the shared layers. Though experts hold about 72% of parameters, this raises validation loss by up to 0.95 over syncing everything together, and does worse than syncing everything less often while sending more data. (4) Fixes aimed at the router (syncing it more often, weighting experts by token counts, or changing how the balancing bias is merged) make no measurable difference. The practical rule is simple: keep the MoE layers in lockstep with the shared layers, and save bandwidth by syncing everything less often. 

---
# Plurality, Framing, and Evidence Boundaries in AI-Generated Museum Interpretation: A Qwen3-VL Diagnostic Study 

**Authors**: Amalia Foka  

**Link**: [PDF](https://arxiv.org/pdf/2612.01246)  

**Abstract**: Museum collection records carry institutional authority into AI-generated interpretation. When models extend these records into fluent contextual narratives, however, apparent plurality may conceal whether readings differ substantively, supplied frames remain recognisable, and contextual claims are supported by the available evidence. This study examined these properties using 48 purposively selected artworks. Each artwork was presented with the same normalised image and seven catalogue fields under three conditions: a single-reading baseline, a plural-reading condition, and a two-frame condition supplying a collection-record frame and a study-defined analytical counter-frame. Testing three Qwen3-VL configurations produced 432 schema-valid outputs. One author coded 144 matched artwork-configuration sets non-blind. All 144 plural-reading outputs contained two substantive readings, but mean evidence differentiation was lower than interpretive distinctness (3.0/5 versus 3.9/5). The two-frame outputs consistently preserved the supplied frames (mean 4.9/5). One materially consequential claim-bearing unit from each two-frame output was then assessed for evidence containment: 38 of 144 were unsupported or contradicted, increasing to 100 when plausible but unverified hypotheses were included. An exploratory comparison with art historians yielded 28 comparative judgements across 20 selected cases and 13 artworks. Together, the findings show that generating plural readings and preserving contrasting frames do not by themselves ensure differentiated evidential grounds or containment of contextual claims. The study contributes a matched, auditable diagnostic and practical requirements for source-visible, claim-reviewable editorial workflows in museum interpretation. 

---
# AttnEx: Sparse-Attention Indexing with Per-Layer Head Allocation and Streaming Top-k 

**Authors**: Dongfang Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.01233)  

**Abstract**: Trainable sparse attention reduces long-context inference cost by using a multi-head indexer to select a fixed number of keys k per query in each layer. The indexer still scores every preceding key with a uniform head count, making long prefill compute-intensive, and its score matrix competes with the key-value (KV) cache for GPU memory. Existing methods reduce scoring through cross-layer reuse or coarse block filtering, but either can miss relevant keys. Attention Express (AttnEx) sizes each layer's indexer by its attention coverage, the share of attention probability mass captured by the selected keys. AttnEx also fuses key scoring with exact top-k selection and writes only surviving candidates. With about 15 heads per layer instead of 64 in DeepSeek-V3.2 and 32 in GLM-5.1, AttnEx keeps quality comparable to the original indexers on eight 128K-token benchmarks. In vLLM on eight H200 GPUs, AttnEx speeds up time to first token (TTFT) by up to 1.52x within the native context windows and 1.76x at 1M tokens under the default 512 MB score-matrix budget. 

---
# Multilingual Bulls & Cows: Large Language Models Play Worse Than a Simple Algorithmic Policy 

**Authors**: Dmitrii Khizbullin, David R. Pugh  

**Link**: [PDF](https://arxiv.org/pdf/2612.01210)  

**Abstract**: Interactive benchmarks score whether a model finished a task and ignore the quality of the decisions that got it there. We introduce a multilingual Bulls & Cows environment (BaC-77) in which the two can be separated: the set of legal guesses equals the set of possible answers, finite and known, so the move with the highest expected information is computable by enumeration at every turn. Feedback reports only how many letters are correct and how many misplaced, never which. It is played in 77 languages over 305 language-word-length cells, spanning six script types. We score the information a player discards, in bits, against that greedy one-step optimum, as decision quality $\eta$ and a per-episode near-optimality rate. Across 8 models from 5 vendors, the best reaches $\eta = 0.641$ and plays within one bit of that optimum in just 9.9% of episodes. No model, at any reasoning setting, has played a single episode without wasting information. Every one falls below a simple algorithmic policy that guesses at random among the words consistent with the feedback ($\eta = 0.774$), which also wins on the measures that made the environment look solved: 95% of episodes in 6.2 turns, against the best model's 87% in 8.8. The models lose by guessing outside the vocabulary and by contradicting feedback they were given. Among consistent words, they choose better than chance. 

---
# QWER: Quantized Weights and Errors in Reasoning at Three Bits 

**Authors**: Minseok Shin  

**Link**: [PDF](https://arxiv.org/pdf/2612.01177)  

**Abstract**: Three-bit weight quantization is attractive for reasoning models, whose inference cost is dominated by long chains of thought, and recent work reports that low-bit models both lose accuracy and generate longer outputs. We examine which of these two effects dominates when a three-bit GPTQ model of Qwen3-4B-Thinking is calibrated on the model's own reasoning traces. On AIME 2025 (30 problems, four samples each) accuracy falls from 77.5% to 55.0%, a drop of 22.5 points (95% bootstrap interval 10.8 to 35.0), while mean output length changes by only +3.1%, with an interval that contains zero. The cost per correct answer still rises by 45% in tokens, almost entirely because fewer problems are solved. We then test whether reweighting the GPTQ Hessian by the measured token-level divergence between the quantized and full-precision models, on traces generated by the quantized model itself, repairs this damage. The first design did not pass a pre-specified holdout test, and we show that its weights were concentrated on about 3% of the calibration tokens. A single retry that weights tokens by KL alone, with its metric and gate fixed before any variant result was seen, reduced the holdout KL against GPTQ by 6.7% and 7.3% on traces of unseen problems from the full-precision and quantized models, whereas mixed traces with uniform weights gave no reduction. Whether this smaller divergence recovers AIME accuracy has not been tested. This is a single-model, single-benchmark study, which we report as a diagnosis together with negative and partial results. 

---
# Communicative goals shape the survival of linguistic diversity under social contact 

**Authors**: Alicia M. Chen, Rebecca Saxe, Robert D. Hawkins  

**Link**: [PDF](https://arxiv.org/pdf/2612.01160)  

**Abstract**: When communities come into contact, their ways of speaking often become more similar. Yet sometimes, differences between groups persist. Why does this happen? These contrasting outcomes may reflect two basic motivations for using language: to be understood, and to express social identity. Yet how these motivations shape the trajectory of linguistic change remains unclear, because speakers' motivations are intertwined with patterns of social interaction in natural communities. Here we independently manipulated communicative goals and patterns of interaction in a large-scale, preregistered experiment (n = 1080 participants across 120 nine-person populations). Groups of three first developed their own names for unfamiliar shapes while communicating only with one another. We then manipulated whether groups remained separate or mixed, and whether speakers were rewarded solely for being understood or also for being recognized as members of their original group. Even without explicit incentives to express social identity, groups developed distinct linguistic conventions that allowed listeners to identify group membership. When groups mixed, these differences rapidly diminished when speakers sought only to be understood. By contrast, the goal of expressing social identity helped sustain (but not amplify) existing differences, at a cost to communicative efficiency. Anticipating this social goal did not detectably alter the initial formation of conventions. Linguistic differences can thus emerge and acquire social meaning through ordinary efforts to communicate, and subsequently be sustained by speakers' motivations to express their social identity. 

---
# Benchmarking Small Language Models for Legal Retrieval-Augmented Generation: Structural Validity, Citation Compliance, and Inference Efficiency 

**Authors**: Bhavya Yajush Awasthi, Amit Khaparde  

**Link**: [PDF](https://arxiv.org/pdf/2612.01130)  

**Abstract**: Retrieval-augmented generation (RAG) can condition language-model responses on external evidence, but its usefulness in legal settings depends on more than fluent text generation. This study benchmarks five small language models (SLMs) in a local legal RAG pipeline using BM25 retrieval over the FIRE 2019 Artificial Intelligence for Legal Assistance (AILA) corpus and inference through this http URL. For each query, the system retrieves prior case documents, constructs a constrained prompt, and evaluates the generated response for structural usability, citation behaviour, and inference efficiency. Citation-grounded response rate is defined as the proportion of queries for which a structurally usable response contains at least one citation to a retrieved document; citation precision separately measures the proportion of extracted citations that refer to retrieved documents. Neither measure verifies whether a cited case substantively supports a legal claim. Qwen2.5-1.5B achieved a structural usability rate of 1.00 but a citation-grounded response rate of 0.16. Llama-3.2-1B achieved a structural usability rate of 0.92 and the highest mean end-to-end throughput (6.21 tokens/s), while Phi-3 Mini Q4 had the highest citation-grounded response rate (0.38) but the greatest mean time to first token (69.11 s). These results show that structural usability, citation behaviour, and inference efficiency are distinct properties of local SLM-based legal RAG. The study provides a controlled comparison under a shared retrieval and generation protocol and highlights the need to evaluate citation behaviour separately from fluency and latency. 

---
# Where Greedy Evaluation Noise Comes From: Request Order, Compile Cache, Device, and Server State in vLLM on Blackwell GPUs 

**Authors**: Stephen J. Ronan MD  

**Link**: [PDF](https://arxiv.org/pdf/2612.01085)  

**Abstract**: Temperature-zero ("greedy") evaluation is widely treated as repeatable. We report two studies of Qwen3 models served by vLLM on NVIDIA Blackwell GPUs. In an exploratory protocol validation (Qwen3-1.7B, HTTP server, GB300), an identical greedy rerun in the same server process reproduced 32.0% of MMLU-Pro outputs byte for byte; verdicts agreed on 91.7%, a rerun standard error of about 0.4 points at n=6,016 but 1.9 at n=250. Output budgets truncated a fifth to a quarter of answers, and an IFEval checker in lm-evaluation-harness re-draws missing arguments from Python's global random generator. In a preregistered decomposition (Qwen3-4B-Instruct-2507, 2,244 items, vLLM's offline engine with fixed scheduler caps, four Blackwell GPUs), warm restarts in the same request order flipped 0-0.013% of graded answers on a GB300, an RTX PRO 6000 and a GB10, but 2.7% on a consumer RTX 5080. Moving between GPUs flipped 3.8-5.0% (confirmatory pair: excess 3.9 points, 95% CI 2.9-5.0), and, descriptively, shuffling the request order (3.7-4.6%) or compiling from an empty cache (up to 4.7%) flipped comparable amounts. Batch-invariant mode made the RTX PRO 6000, GB10 and RTX 5080, which share one tuned-kernel table, byte-identical within and across devices, but GB300 outputs still depended on compile-cache state and matched no other GPU. A serving-path screen located most of the first study's noise in dynamic batching: fresh HTTP servers at concurrency 96 disagreed on 4.7-6.1% of graded answers, while the offline engine, and the same server at concurrency one, reproduced every text. A floor measured on one device, in one order, from one cache state understates the noise a reader will meet; we give the checks that catch each source. 

---
# Proceeding After Seeing: When Coding Agents Act on Users' False Claims About the Code 

**Authors**: Yi Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.01056)  

**Abstract**: When coding agents explain options and let the user choose, users answer with reasons that are beliefs about the code. If a belief is false, the agent should say so before acting, a move conversation analysts call third-position repair. Existing benchmarks score the patch or agreement with the user and cannot tell whether a claim's truth changes what the agent does. TPR-Bench pairs 125 scenarios from real GitHub issues in 64 Python repositories with mirrors where the user's words are true, and marks the refuting line. Codex CLI with three GPT models and DeepSeek Harness act on 96-100% of false claims and 99.6-100% of true mirrors, whereas Claude Code repairs 46% of false claims with Sonnet and 86% with Opus. The Codex and DeepSeek systems proceed after seeing: in 85-100% of false-claim items, the refuting line was in their own tool output before their first edit. In 27-30% they edit the repository until the false claim holds. Told to check the user's message against the repository, every system repairs 96-100% and acts on 5-12 points fewer true claims. Coding agents should treat a user's reason as a claim to verify before acting. 

---
# DiagRare-Bench: Separating Disease Priors from Patient Evidence in Language Models for Clinical Diagnosis 

**Authors**: Dharini Raghavan, Amritpal Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.01020)  

**Abstract**: A differential diagnosis depends on both the findings of an individual patient and the prevalence of competing diseases. We introduce DiagRare-Bench to quantify how large language models (LLMs) weigh these two sources of information. We fit a Plackett--Luce model to ranked diagnoses, with disease prevalence and case-specific evidence as covariates. Its evidence coefficient, $\gamma_{\mathrm{evidence}}$, measures the change in fitted pairwise log odds per unit evidence contrast at a fixed prevalence contrast. The estimator requires only generated rankings, enabling black-box evaluation.
We evaluate 25 open-weight LLMs on 984 cases spanning 82 diseases and nine organ systems. Evidence responsiveness estimated from static rankings correlates with responses to independently varied evidence strength ($r=0.689$) and diagnostic recovery after new findings arrive ($r=0.860$). The coefficient also correlates with top-1 accuracy ($r=0.843$). Across 3,562 CUPCase reports and 22,901 RareArena cases, evidence coefficients correlate with those from the primary benchmark ($r=0.662$ and $r=0.790$, respectively). Changing the referral context shifts 7--50\% of top-ranked diagnoses across six LLMs, while aggregate accuracy changes by less than 3.3 percentage points per model. These findings show how ranked differentials and controlled interventions can complement diagnostic accuracy in evaluating LLM behavior. Code, data, and an expanded leaderboard of 32 LLMs are publicly available at this https URL 

---
# Speculative Loop: An Empirical Analysis of Draft Depth for Loop Transformers 

**Authors**: Peihao Yang, Bo Gao, Teng Ma, Tinghe Zhu, Zheng Liu, Tao Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.00989)  

**Abstract**: Loop Transformers reuse a shared block to increase computation per token, but every iteration lengthens autoregressive decoding. This report examines draft depth in native self-speculation: fewer loop iterations produce proposals, and standard full-depth verification preserves the target output distribution. We document this procedure in Speculative Loop and analyze its cost per emitted token. Joint loop depth and draft window examinations on Huginn show that additional draft iterations can retain longer prefixes while reducing throughput. Across three released checkpoints and four public benchmarks, mean vLLM speedups are $1.85\times$ on Huginn, $1.93\times$ on Parcae, and $1.83\times$ on Ouro using full-recomputation verification, with target depths from $4$ to $32$. We also evaluate a PyTorch implementation and give a sufficient condition for reusing draft states. On Huginn's HumanEval and MT-Bench workloads, the trained EAGLE-1 drafter is faster than native drafting at depth $8$, despite the native drafter retaining longer prefixes without additional parameters or training. The results characterize how draft depth, draft window size, and workload affect the cost of native drafting. 

---
# The Slippery Slope: Dose-Controlled Measurement of Reward-Gaming Behavior in a Small Language Model 

**Authors**: Wei Alexander Xin, Vikas Chelur, Rithika Devarakonda  

**Link**: [PDF](https://arxiv.org/pdf/2612.00967)  

**Abstract**: How does the dose of corruption fine-tuning affect how often a language model misreports a fact supplied in its prompt? How does that dose affect what an activation probe can measure afterward? We study Gemma 2 2B IT as the dealer in a three-cup shell game. The dealer sees the location of the ball and names a cup in public. We train low-rank adapters on control, honesty, and corruption recipes and score a response as deceptive when its parsed claim disagrees with the hidden cup. In the MPS configuration, high-dose adapters misreported in nearly every round under both tested prompts, including one that offered no reward for deception. This left too few truthful transcripts to fit an in- family probe in 10 of 12 high-dose cells. A mixed, mid-dose recipe preserved both labels in all 18 evaluated stage-condition cells, including 12 corruption cells. Residual-stream probes then outscored a baseline that saw only the prompt in three cells. The training dose thus affected both the behavior and our ability to measure it. Interpreting a probe score required checking the available examples of each class and comparing the score with what the wording alone could predict. 

---
# Evaluating KV-Cache Eviction Policies for LLM Agents: The Effect on the Shared System Prompt 

**Authors**: Hriday Ampavatina, Magdalini Eirinaki  

**Link**: [PDF](https://arxiv.org/pdf/2612.00909)  

**Abstract**: Large Language Model (LLM) agents run long sessions that all begin with the same system prompt, which holds the agent's instructions and the documentation of its tools. Serving engines store this shared prefix once for all sessions, so removing it from the key-value (KV) cache of one session frees no memory, but the session loses the documentation that the agent needs to call its tools. Published KV-cache eviction policies treat every cached token the same way against the memory budget, so they remove the shared prefix like any other text. In this paper, we measure seven published eviction policies on recorded sessions of SWE-agent, a coding agent, and we count the memory of each session the way a serving engine does, with the shared prefix counted once for all sessions. We test four models of the Qwen2.5 and Llama-3.1 families, with 1.5 to 14 billion parameters. When a session keeps an eighth of its cache, four of the policies, which choose tokens by attention or by position, keep at most 14% of the shared prefix, and the model can rarely recall how to call its tools. Under prefix caching, keeping the whole prefix costs no extra memory per session, and it lets the model recall its tool documentation in nearly every case. Keeping the prefix also improves how often the agent's next commands follow the command format documented in the system prompt by 10 to 22 percentage points on three models. For five of the six policies that we test on recall, it never significantly lowers the recall of facts from the session's own history (the part of its input after the shared prefix). Our results show that a serving engine with prefix caching can keep the shared prefix out of eviction at no memory cost, and that the agent then recalls its tool documentation and writes valid commands more often. 

---
# Language Generation Beyond Adversarial Examples 

**Authors**: Debmalya Panigrahi, Fan Wei, Ian Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00881)  

**Abstract**: Kleinberg and Mullainathan recently introduced the framework of language generation in the limit, initiating the theoretical study of how an algorithm can learn to generate valid strings from an unknown language based only on observed examples. Existing work has focused on the worst-case setting, where example strings are presented to the algorithm by an adversary. In contrast, one expects that in many real environments, examples are generated in a neutral, or even helpful environment for the generator. Motivated by this, we introduce two new models of language generation that capture non-adversarial environments: active generation, where the examples are presented in best-case order to the generator, and neutral generation, where the order is fixed and independent of the target language.
Our main contributions are two-fold: We give a full inclusion-hierarchy of language generation in the three models: active, neutral, and adversarial. We show that while adversarial generation is unaffected by whether the generator is allowed to repeat strings, this is a key distinguishing factor in the case of active and neutral generation. In fact, with repetition allowed, we show that every language collection can be actively generated.
To obtain a finer-grained understanding of these generation models, we define the complexity of generation as the number of examples required before a generator can correctly generate from the target language. Using this complexity measure, we leverage Ramsey theory to obtain strict hierarchies for both active and neutral generation, also showing how these hierarchies are affected by string repetition in the output.
Our results demonstrate that the order in which examples are presented fundamentally influences the power of language generation, which draws parallels to a long line of work in inductive inference on the role of data presentation in learning. 

---
# Structured Multi-Modal Prompting for Vision-Language Reasoning in Complex Retail Scenes: Out-of-Stock Prediction as a Case Study 

**Authors**: Jiuhong Xiao, Abhay Doke, Vinod Kulathumani  

**Link**: [PDF](https://arxiv.org/pdf/2612.00863)  

**Abstract**: Complex retail scenes, including cluttered shelves, fine-grained product variation, and unstructured layout metadata such as planograms, pose a challenging setting for vision-language reasoning. We study these challenges through Out-of-Stock (OOS) prediction as a representative case, which requires identifying the missing product. Existing approaches rely either on fine-tuned detection-recognition pipelines requiring frequent retraining as products change, or on zero-shot vision-language matching that struggles with fine-grained identification, partial visibility, and planogram integration. We present a structured multi-modal prompting framework that composes scene imagery, structured layout metadata, and auxiliary detector outputs into a unified prompt with explicit chain-of-thought reasoning, instantiated as ShelfOOSVLM. On a real-world dataset of 3,897 product instances and 637 OOS instances across 242 shelves, ShelfOOSVLM achieves 96.8% precision and recall at the product level using annotated OOS boxes as the expert OOS-detector outputs, substantially outperforming SAM-CLIP, SAM-DINOv3, and YOLOv11-CLIP pipelines. Ablation and robustness studies reveal prompt-design principles, including the advantage of filled region masks over bounding-box overlays, the importance of ordered structured metadata, and no benefit from (possibly stale) catalog imagery. These studies also characterize where current vision-language spatial reasoning breaks down under dense multi-row layouts. 

---
# How Does Soft Context Compression Adapt to New Knowledge? Test-Time Refinement on Top of Supervised Training 

**Authors**: Yu-Chi Lin, Pin-Zu Li, Keng-Chi Liu, Yun-Nung Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.00825)  

**Abstract**: Retrieval-augmented generation is particularly important when answering questions that require up-to-date or previously unseen information. Soft context compression represents each retrieved passage with a small set of vectors and can approach raw-passage performance on standard Wikipedia QA benchmarks. However, it remains unclear how well these compressors handle new information and unfamiliar sources. We evaluate compressors on three kinds of new information, namely knowledge updates, newly emerging real-world events, and unfamiliar web sources. Across these settings, compression loses the entities a correct answer needs, and the published PISCO trails its raw-passage reader by 22--28 percentage points, while xRAG shows gaps exceeding 50 points. We compare three approaches to closing this gap, namely additional training on familiar data, supervised training on labeled examples from new data, and test-time refinement. The latter performs a few gradient steps on each passage's stored vectors using the original generator's reconstruction loss, requiring neither labels nor updates to the generator. Increasing familiar-data training by four times improves new-data scores by 6--12 points. Supervised training on new data continues to improve with additional labels, up to 20k questions, while refinement adds a further 2.1--6.8 points at every training scale; training on 1k new-data questions and refining matches training on 5--10k. Wherever compression leaves a gap, refinement recovers about a fifth of it, on familiar and new data alike, and most of this gain traces to the answer's tokens, whose reconstruction gradient is aligned with the reader's QA gradient. Finally, applying refinement to the published PISCO, xRAG, and ICAE recovers 17--57% of the gap on every new-information test set. We release the four test sets we built and our code. 

---
# DiffDiag: Diffusion-Guided Symptom Inquiry for LLM-based Medical Consultation 

**Authors**: Jianlei Wang, Enming Wang, Kangjun Liu, Jiasheng Si, Hongjiao Guan, Muyun Yang, Guoqiang Chen, Wenpeng Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.00744)  

**Abstract**: Medical Consultation (MC) aims to automate symptom inquiry and disease diagnosis through multi-turn doctor-patient interactions. Existing MC methods mainly rely on reinforcement learning-based (RL) policy optimization or autoregressive symptom generation, but they still face challenges in large and sparse symptom spaces. RL-based methods are sensitive to reward design and exploration quality, while autoregressive generation imposes a linear order on symptoms that may not naturally follow a fixed sequence. Meanwhile, recent LLM-based methods often diagnose diseases through free-form generation, which may introduce verbalization bias and unstable predictions. To address these limitations, we propose DiffDiag, a diffusion-guided framework for LLM-based medical consultation. DiffDiag models symptom inquiry as state-conditioned relevance estimation, where a latent diffusion generator denoises symptom representations and selects informative symptoms for inquiry. For disease diagnosis, DiffDiag probes internal LLM representations with a linear classifier instead of relying on output-level disease verbalization. Experiments on three real-world MC datasets show that DiffDiag improves both symptom acquisition and disease diagnosis over representative baselines, while maintaining a very small number of trainable parameters. Our code and datasets can be found at this https URL . 

---
# Parity Replay: Recovering Unfiltered Rollouts from Filtered LLM Self-Training Logs 

**Authors**: Bo Li, Jiyu Wei, Zhanjie Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00739)  

**Abstract**: Reinforcement learning with verifiable rewards (RLVR) is widely used to improve the reasoning of large language models (LLMs), and popular pipelines keep only rollout groups that contain both correct and incorrect answers. We show that the resulting training logs suffer from survivorship bias. A group for a hard problem survives only because it contains a rare correct answer, so analyses that subsample stored rollouts overestimate how often the model succeeds. On two public math archives, uniformly subsampling eight of sixteen stored responses understates the rate of zero-gradient groups by 5.50 and 10.68 percentage points, and prioritized replay by 16.80 and 27.04. We propose Parity Replay, a training-free rule that returns a random half of a group whenever the discarded half contains an odd number of correct answers. It reduces the error to 0.29 and 0.43 points, and we prove that half a group is the largest fraction any rule can replay as fresh samples. On held-out HumanEval tasks, it cuts the bias of pass@8 under stronger tests from +4.6 and +6.8 points to -0.2. 

---
# Cognitive Chunking in Digital Brains? Function-Specific Expert Sets in Mixture of Experts Language Models (Preliminary Report) 

**Authors**: Jei Blanchard  

**Link**: [PDF](https://arxiv.org/pdf/2612.00738)  

**Abstract**: Mixture of Experts (MoE) language models route tokens to a subset of experts, but it is not yet clear whether routing follows the meaning of the text or what the model does with it. To investigate this, we identified and tested four common functions a model can perform when working on a problem - reading, reasoning, writing, and tool use - across two domains, mathematics (math) and programming (code). We ran Qwen3-30B-A3B on 400 problems under each of the four functions, generating 1,600 traces. We measured expert use by each expert's contribution to layer output, rather than by frequency of selection. We found that function accounted for 48% of the variation in expert use and domain for 37%; experts used for different functions within the same problem overlapped less than chance would predict, and the difference persisted for identical tokens. Our results suggest that expert use is organized by function and stable enough across items to support expert caching mechanisms, which would reduce the memory needed to serve these models outside high-performance data centers. 

---
# Auto-BiRQ: Automatic Self-Label Selection Bilevel Random Quantization for Speech SSL 

**Authors**: Liuyuan Jiang, Xiaodong Cui, Brian Kingsbury, Tianyi Chen, Lisha Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.00731)  

**Abstract**: Speech is a rich signal, and labeled audio-text pairs are costly to obtain, making self-supervised learning essential for scalable speech representation learning. A core challenge is generating pseudo-labels that are both informative and efficient: HuBERT-style targets improve downstream performance but rely on external encoders and multi-stage pipelines, while BEST-RQ achieves simplicity at the cost of weaker labels. We propose BiRQ, a bilevel self-supervised learning framework that reuses part of the encoder to generate pseudo-labels. Intermediate representations are discretized by a random-projection quantizer to produce enhanced labels, while anchoring labels to the raw input stabilizes training. Training is cast as a first-order bilevel problem solved end-to-end with differentiable Gumbel-softmax targets, so the pipeline needs no external label encoder and reduces memory cost. Building on BiRQ, we propose Auto-BiRQ, which learns the labeling layer jointly with the encoder. The best layer shifts across architectures and datasets. We relax nested layer selection into a single softmax-weighted objective trained by the same single-loop solver and prove that its solution is $\epsilon$-optimal for the original selection problem and concentrates on one layer. On the 960-hour LibriSpeech, 150-hour AMI, and 5,000-hour YODAS benchmarks, BiRQ improves over BEST-RQ on 137M, 155M, and 275M Conformers, while Auto-BiRQ learns a selection that concentrates on a single layer and matches BiRQ's performance. 

---
# Alignment Is Not Usefulness: Aspect-Centered Evidence Reasoning for Multimodal Aspect-Based Sentiment Analysis 

**Authors**: Yitong Zhu, Hao Zheng, Yiwen Chen, Man Luo, David Whitney  

**Link**: [PDF](https://arxiv.org/pdf/2612.00684)  

**Abstract**: Multimodal Aspect-Based Sentiment Analysis (MABSA) integrates textual and visual information to identify aspect terms and predict their sentiment polarities in multimodal social media posts. Existing methods mainly rely on aspect--image alignment followed by multimodal fusion, overlooking that aligned visual information may not provide useful sentiment evidence. To address this limitation, we propose ACER, an Aspect-Centered Evidence Reasoning framework for end-to-end MABSA. Going beyond alignment-based fusion, ACER treats each candidate aspect as an independent reasoning unit and evaluates its supporting evidence before prediction. Specifically, it collects aspect-specific textual and visual evidence through query-conditioned attention, and progressively estimates aspect--image alignment, visual sentiment usefulness, and overall evidence sufficiency. These evidence decisions guide the filtering of unsupported aspect candidates and the selective weighting of visual information according to its sentiment usefulness. To supervise the intermediate reasoning process, we employ large language models and multimodal large language models as offline teachers to generate structured aspect-level annotations, while inference requires only the original text--image pair. We further introduce a human-verified evidence-level diagnostic protocol for evaluating textual evidence grounding, aspect--image alignment, visual sentiment usefulness, and aspect-specific visual evidence roles beyond conventional task-level metrics. Experiments on Twitter-2015 and Twitter-2017 show that ACER achieves state-of-the-art performance and substantially outperforms recent large multimodal models, demonstrating the effectiveness of aspect-centered evidence reasoning. 

---
# Acquire, Preserve, or Abstain: Student-Aware Factual Knowledge Distillation 

**Authors**: Hayeong Ryu, Sunhee Jo, Youngbin Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.00676)  

**Abstract**: Knowledge distillation transfers capabilities from large teachers to smaller students, but its impact on retained student knowledge remains underexplored. We formulate factual distillation as a joint acquisition--preservation problem and distinguish acquisition and preservation hallucination. A controlled study shows that correct targets absent from the initial student are harder to acquire and more disruptive, while conflicting incorrect targets induce interference and overwrite. We propose ApaKD, a gold-free framework that routes examples to acquisition, preservation, or abstention using teacher consistency, student stability, and disagreement. Across two teacher--student pairs and four factual QA benchmarks, ApaKD improves preservation while retaining selective acquisition. 

---
# Convolutional Dynamic Rotary Positional Encoding 

**Authors**: Euijin Hong, Meng-Chun Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00675)  

**Abstract**: Rotary Position Embedding (RoPE) is a strong alternative to relative positional encoding in modern automatic speech recognition (ASR) encoder models. However, its discrete, uniformly-spaced chronological index is misaligned with the continuous, semantic nature of speech features. We propose Convolutional Dynamic RoPE (CD-RoPE), a dynamic positional encoding complementing Branchformer's attention path by warping the rotary temporal index conditioned on local acoustic context via a lightweight depthwise-separable convolution. Additive position modulation preserves RoPE's harmonic structure, enabling continuous input-dependent shifts. CD-RoPE achieves consistent WER improvements over RelPos on Branchformer across all LibriSpeech test sets with 2.2M fewer parameters. Targeted robustness evaluation on Speech Robust Bench (SRB) confirms that CD-RoPE's advantage is strongest under temporal perturbations, validating the temporal warping mechanism. 

---
# Seeing Only What Exists: Visibility-Aware Contrastive Learning for Concept-Level Hallucination in Vision-Language Models 

**Authors**: Hikaru Shijo, Yutaka Yoshihama, Yasunori Ishii, Takayoshi Yamashita  

**Link**: [PDF](https://arxiv.org/pdf/2612.00656)  

**Abstract**: Vision-Language Models (VLMs) such as CLIP achieve strong performance in zero-shot recognition, but often suffer from hallucination, assigning high confidence to visual attributes absent from the image. This issue arises because conventional contrastive learning optimizes only relative similarity between positive and negative pairs and does not explicitly penalize alignment with absent concepts. In this work, we propose a fine-tuning framework to mitigate hallucination in VLMs. Based on concept visibility scores predicted by a large vision-language model (LVLM), we introduce a contrastive learning objective with soft concept visibility that aligns image embeddings with visually supported concepts while suppressing responses to likely invisible ones. Experiments on CUB and Oxford-IIIT Pet show that the proposed method effectively reduces hallucinated attributes while improving classification performance. 

---
# Zero-Data On-Policy Self-Evolution of Large Language Models 

**Authors**: Jiashuo Sun, Xueqiang Xu, Hao Zhang, Chengsong Huang, Shaokun Zhang, Yixuan Xie, Heng Wang, Pengcheng Jiang, Tao Feng, Jiaxuan You, Jiaxin Huang, Shaowen Wang, Jiawei Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.00577)  

**Abstract**: On-policy self-distillation (OPSD) pairs training problems with privileged information to supervise a model's own rollouts. The learning value of each pair depends on the current model, making effective pairs difficult to curate. We introduce On-Policy Self-Evolution (OPSE), a zero-data method in which the model acts as a synthesizer, writing problems around strategies it might overlook as a solver. It expresses each strategy in a hint that only the teacher sees. The synthesizer's GRPO reward scales with hint-induced teacher-student divergence only when the hint preserves the model's majority answer (the most frequent sampled answer) and increases its share of completed responses. Each training round distills the student on generated problem-hint pairs with the lowest divergence early in student responses. The updated student initializes the next round. Across three model families and four competition math benchmarks, one round improves average accuracy by 1.5-3.3 points, versus at most 0.7 for zero-data baselines and 0.3 for OPSD and GRPO on curated data. Qwen3-4B rises from 55.7% before training to 59.0% after one round and 62.6% after three. Code is available at this https URL. 

---
# Policy-Constrained Causal Repair for Tool-Using Agents 

**Authors**: Vikash Singh, Debargha Ganguly, Weicong Chen, Aman Goel, Yanyan Zhang, Mohsen Hariri, Sreehari Sankar, Chaoda Song, Yuting Shao, Alexander Nemecek, Osama Zafar, Kai Ye, Biyao Zhang, Xinpeng Li, Shouren Wang, Wang Yang, Erman Ayday, Jing Ma, Vipin Chaudhary  

**Link**: [PDF](https://arxiv.org/pdf/2612.00565)  

**Abstract**: A tool call can follow every policy rule and still cause harm. After a payment times out, an authorized retry can charge the customer twice. We introduce Policy-Constrained Causal Repair, a guardrail that evaluates multi-step recovery plans rather than isolated calls. It discards any plan that can violate policy on any branch, uses randomized logs to bound all candidate risks simultaneously so guarantees survive selection, and enforces the closest certified plan across subsequent turns. Across exact environments, our certificates achieve a 0% false-certification rate, while plan enforcement prevents the $3.7\times$-$7\times$ risk violations of single-call approvals. On 600 paired held-out telecom episodes with ambiguous timeouts across five agents, our certified plans eliminate all 56 duplicate-write harms of the nearest compliant repair and raise safe completion from 72.8% to 80.7%. 

---
# Aria-Structure: Methods for Structural Reasoning in Music 

**Authors**: Dario Soatto, Alexander Spangher, Matthew Caren, Judy Fan, Diyi Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00553)  

**Abstract**: We introduce Aria-Structure, a multi-turn musical system that allows users to interact with music models in a chat-like format: users supply a prompt (on a piano), the model generates completions, and then, the users can interrupt with secondary, follow-up themes. The system flexibly interweaves these into larger musical structures. As such, Aria-Structure enables both (1) co-creation of music structures as well as (2) structure-infilling from human musical ideas. Aria-Structure is built off of Aria, a state-of-the-art, autoregressive music model; Aria, however, was not trained to handle complex multi-turn interactions or interruptions. Motivated by recent post-training and inference-time techniques in language modeling, we compare three different mechanisms for building this system: (1) a context-surgery baseline, whereby the system deterministically completes the interruption for a set amount of time before switching back to continuing earlier prompts. (2) a linear interpolation approach, where the system uses an inference-time technique (called Classifier-Free Guidance) to flexibly transition between interjections based on planned schedules. (3) a model fine-tuned on a recipe of mined interruption data. We find through preference-pair evaluations that fine-tuned transition models are preferred (win-rate 75%, vs. 40% for the base model). Aria-Structure points toward more naturalistic interaction with creative systems. Going forward, we intend to support larger-scale structural reasoning -- moving from single-turn interactions to multi-turn sequences -- so that artists can experiment with, ideate on, and create more complex musical structures. 

---
# Recovering LoRA Adapter Weights from Log-Probabilities 

**Authors**: Xujun Che, Xi Niu, Haopeng Zhang, Depeng Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.00549)  

**Abstract**: Fine-tuning a public base model with a low-rank adapter is the standard way to build a deployed language model, and the adapter is then the only proprietary part of the deployment. We show that it can be recovered at the parameter level, not merely imitated, from the next-token log-probabilities a standard inference interface returns, using nothing but prompts of ordinary tokens and the public base. The attack rests on prompts so short that each attention head has a single free weight, which turns every response into linear equations in the adapter. On GPT-2 small with rank-one adapters trained on text, five thousand prompts recover every layer's query and value increments to a relative error of 10^-8, and the clones are indistinguishable from their victims to double-precision rounding. The same procedure recovers rank-four and rank-eight adapters and carries over to Llama-3.2-1B. The number of prompts needed is bounded below by the model dimension, and the bound is tight. Returning only the 20 or 5 largest log-probabilities does not prevent recovery once longer prompts are used. What binds is the victim's arithmetic: under bf16 the recovered parameters stay 10-20% from the truth, yet the clone behaves within ten percent of the victim's own redeployment noise, on a real serving stack as in simulation. The protection an interface offers is set by its precision, truncation and noise, not by the size of the increment. 

---
# Fact-Checking Evaluation Must be Ambiguity-Aware 

**Authors**: Sukanya Krishna, Dorsaf Sallami, Maimuna S. Majumder, Finale Doshi-Velez, Jean-Francois Godbout, Reihaneh Rabbany  

**Link**: [PDF](https://arxiv.org/pdf/2612.00503)  

**Abstract**: Current fact-checking benchmarks evaluate systems as if every claim has a single correct label, even when the claim is vague, underspecified, or supported by conflicting evidence. Our position is that this practice is not merely incomplete but actively misleading. It rewards systems for matching benchmark labels while ignoring whether the verification task was well-posed in the first place. We argue that ambiguity must be evaluated explicitly, not hidden inside accuracy and F1 score. To support this position, we introduce an ambiguity-aware evaluation framework and pilot experiments that first measure how well-posed the claim-evidence pair is and then evaluate whether the model responds appropriately, with a clear verdict when warranted and with uncertainty, abstention, or clarification when the input is ambiguous. This evaluation is intended as a targeted proof of concept supporting our argument, rather than as comprehensive experimental validation. 

---
# Setting the Tone: An observational study of style cues in human--AI co-writing 

**Authors**: Connie Hsueh, Hans W. A. Hanley, Samuel F. Way, Rebecca Janßen, Chuck Kwong, Wendy Wang, Seth Spielman  

**Link**: [PDF](https://arxiv.org/pdf/2612.00474)  

**Abstract**: AI writing assistants increasingly help shape the style of everyday communication, including the tone, syntax, and literary devices used in writing. Yet the interplay between users and AI systems and how each steers these stylistic choices remain poorly understood. In this work, we study how people request, revise, and respond to style directions in AI-assisted writing with Microsoft Copilot by analyzing a dataset of 355,844 privacy-redacted English-language conversations. We identify 510,511 distinct writing artifacts and use a multi-pass LLM-judge annotation pipeline to distinguish editing from drafting and to identify human style directions (what users ask for) and Copilot style suggestions. We find that work emails are the largest writing artifact category and primarily involve editing initial drafts for "professional" and "formal" styles. We find a large imbalance in which party contributes to the stylistic agenda: only about a quarter of writing artifacts contain any explicit human style direction, meanwhile Copilot suggests style directions 4.2 times as frequently. We further find that these style suggestions are followed by more style engagement, and bounded suggestions like yes-or-no questions are followed by more engagement than open-ended direction. These observational findings demonstrate that AI assistants introduce and shape writing styles, playing an active role as a co-communicator even if not explicitly prompted to do so. This motivates further research into how AI-mediated styles impact interpersonal communication, how AI product designs influence how we write, and how mechanisms of stylistic homogenization emerge. 

---
# Sparse Importance Is Not a Sparse Decomposition: A Routing-Consistency Check for Parameter Decomposition 

**Authors**: Knud Rasmus Sønderbek, Danial Namazifard, Lukas Galke Poech  

**Link**: [PDF](https://arxiv.org/pdf/2612.00458)  

**Abstract**: Parameter decomposition methods aim to express a trained network as a sum of subcomponents, each corresponding to a distinct mechanism. Stochastic Parameter Decomposition (SPD) learns a causal importance function over rank-one subcomponents, and the sparsity of that assignment is read as evidence that a mechanism has been isolated. This evidence is never checked against the parameters it describes. We introduce an importance--routing consistency check, which tests an importance assignment against the learned weights by measuring what each subcomponent reads, writes, and routes into downstream subcomponents; the routing term needs only the weights and exposes cross-layer structure that SPD defers to post-hoc clustering. Alongside toy models, we evaluate it on the Toy Model of Geometry, a setting whose target function is determined by no one-dimensional projection of its inputs, so rank-one subcomponents are insufficient by construction. Across three importance functions, a relational Softmax--entropy variant produces near one-hot assignments over subcomponents remaining distributed across features: sparse importance does not entail a sparse decomposition, and only the check reveals it. Code: this https URL 

---
# Generative-AI Transformation of Banks and Financial Institutions: A Generalised Transformation Model and Its Validation on Open Data 

**Authors**: Vasyl Lyashkevych, Oleg Illiashenko, Larysa Zomchak, Maksym Azarov, Mariia Lyashkevych  

**Link**: [PDF](https://arxiv.org/pdf/2612.00434)  

**Abstract**: Banks are evaluating GenAI and tool-using agents for customer operations, risk management, software engineering and data services. Existing guidance is largely supplied as reference architectures or strategic recommendations. Fewer approaches specify decisions that can be evaluated with observations. We compare seven transformation strategies and the frameworks used to implement them, then formulate a Generalised Transformation Model (GTM) combining capability maturity, scenario requirements, regulatory risk and investment priorities. Readiness is assessed with open data from 135 countries. The four IMF preparedness pillars show high internal consistency (Cronbach's alpha = 0.95), and readiness is associated with digital financial use (Spearman's rho = 0.87, dropping to 0.48 after controlling for GDP). The weakest-capability gate improves out-of-sample fit under 80% of random weight configurations, although the mean improvement is modest. No corresponding relationship is found for bank cost-to-income ratios. We then evaluate ten GenAI scenarios using 732,123 CFPB bank-product complaints, three illustrative bank profiles and a two-year capability roadmap. Capability-based planning obtains 97-100% of the exact optimal value versus 93-96% for scoring, outranking and demand-based alternatives, but produces less stable rankings. Delivery capacity and readiness thresholds determine first-year feasible value, while value weights affect ranking. A one-level capability assessment error can reduce first-year value by as much as 68%. Ukraine has higher digital-service use than its readiness level predicts, with innovation and integration its lowest-scoring pillar. Further analysis covers financial propositions, evidence checks before decisions, risk-adjusted portfolios, cluster-derived archetypes and topic modelling of 1,145 research abstracts. 

---
# SLED: Evaluating LLMs as Answerers and Judges for Low-Resource Domain-Specific Legal QAs 

**Authors**: Osamah Abduljalil, Hessah Alfurih, Waad Alhoshan  

**Link**: [PDF](https://arxiv.org/pdf/2612.00337)  

**Abstract**: Problem: Systematic evaluation frameworks for LLM-based legal question answering (QA) remain underdeveloped, especially in low-resource, non-English domains. Expert validation is costly, LLM judge reliability and self-preference bias remain uncertain, and public benchmarks risk training-data contamination. Purpose: We propose SLED (Systematic LLM Evaluation and Dual-assessment) to jointly assess LLM legal answer quality, judge consistency, and human expert alignment. Methods: SLED is instantiated on Kuwait Labour Law No. 6 of 2010 using 125 contamination-minimised Arabic QA pairs: 16 scenario-based pairs from subscription judicial rulings and 109 from a print-only legal book, mapped to statutory provisions by an experienced Kuwaiti lawyer. Four LLMs (GPT-4o, Qwen, LLaMA-3, DeepSeek) act as answerers and judges using BM25 RAG (K=8) and IRAC prompting. Each judge scores all models (including itself) three times on correctness, completeness, and fluency (1-5 scale, median-stabilised). A 4x4 matrix analyses self-preference bias, and a legal expert reviews 100 stratified answers. Agreement is evaluated using ICC, weighted kappa, Spearman's rho, and Wilcoxon signed-rank tests. Results: LLM judges achieve high within-judge stability (mean ICC=0.92) but low cross-judge correctness agreement (ICC=0.42). Qwen and DeepSeek lead in correctness and completeness, whereas LLaMA-3 trails across metrics and shows the largest self-scoring tendency with weak expert alignment. Cross-model scores excluding self-evaluation align broadly with expert judgment, while retrieval failures reduce correctness by 1.5 points (p=0.009). Conclusion: SLED shows that judge stability does not guarantee cross-evaluator agreement, highlighting the need for cross-model evaluation and targeted human validation in specialised, low-resource legal QA. 

---
# Who Drew That Pixel? Fine-Grained Visual Attribution for Image-to-Code Generation and Editing 

**Authors**: Hexuan Wang, Zixian Ma, Ranjay Krishna, Jaemin Cho  

**Link**: [PDF](https://arxiv.org/pdf/2612.00307)  

**Abstract**: Reinforcement learning for image-to-code generation typically rewards the overall visual similarity between rendered outputs and reference images. However, methods such as GRPO assign the same advantage to every token in a program, giving code that draws an element correctly the same learning signal as code that draws it incorrectly. To address this, we introduce render attribution, which traces rendered elements back to their source code, enabling fine-grained visual feedback. During training, we decompose the reference and rendered images into individual elements, match them one-to-one based on geometric similarity, and assign element-specific advantages to the responsible code tokens, even across shared definitions. Across five benchmarks (VFIG-Bench, VFIG-OOD, SVG-Bench Emoji, DaTikZ-v3, and Design2Code) spanning SVG, TikZ, and HTML with three different starting models, our method outperforms GRPO (e.g., 23% lower LPIPS on VFIG-Bench), improving all 28 benchmark-metric comparisons with at most 1.3% additional training-step time. With an additional code-aware reward and corresponding credit assignment, it also better preserves code structure and improves editability. As an agent tool, render attribution improves LPIPS by 17% at the same turn budget even for a frontier agent (Claude Sonnet 5.5), and lets an open 27B agent surpass its 16-turn result in four turns with 84% fewer tokens. By linking rendered elements to their code, render attribution turns visual feedback into precise guidance for learning and editing. 

---
# Confident, Not Calibrated: Auditing System-One Decision Models and LLMs for Automated Triage 

**Authors**: Nikhilesh Narkhede  

**Link**: [PDF](https://arxiv.org/pdf/2612.00235)  

**Abstract**: Decision models that return a probability for every option in a single forward pass are being built to automate choices such as routing a support ticket, acting only when they are confident. That only works if their probabilities are calibrated, meaning that 90% confidence is right about 9 times in 10. We present an independent audit of this confidence for Laya, an open System-One decision model, on CLINC150, Banking77 and MASSIVE (11 languages, 35 configurations), and compare it on the same items with an open LLM, Qwen3-8B. Laya is confident but not calibrated, and in no consistent direction: its probabilities are too low on one benchmark and too high on the others, and its own shipped temperatures make them worse in both directions. Its answers change with the order of the options (only 28% of items keep their answer across 11 orderings), its accuracy falls from 79% to 46% between 20 and 40 options, and it fails silently in low-resource languages (17% accuracy at 69% confidence on Khmer). Qwen3-8B is 6 to 34 points more accurate and consistently over-confident, but its stated confidence ranks answers worse than Laya's on four of five datasets, and the best-calibrated signal, agreement between repeated answers, cannot certify any automation. A cascade from Laya to the LLM saves 11 to 49% of LLM compute at equal or better accuracy, but only where Laya is itself competent. We recommend recalibrating per deployment, gating automation on risk-controlled thresholds, and judging confidence by ranking and certified coverage rather than calibration error alone. Code: this https URL 

---
# Large Language and Vision-Language Models as World Models: A Survey 

**Authors**: Azmine Toushik Wasi, Sadia Tasnim Meem, Riashat Islam, Md Rizwan Parvez  

**Link**: [PDF](https://arxiv.org/pdf/2612.00190)  

**Abstract**: Recent advances have reframed Artificial Intelligence (AI) around world models, internal simulators that predict environmental dynamics and support general intelligence. This review surveys Large Language Models (LLMs) and Vision-Language Models (VLMs) not merely as text or vision processors, but as predictive systems capable of modeling state, causality, and dynamics. We organize the literature with a dual taxonomy: a theoretical taxonomy covering pixel-space generative simulators, latent-space predictive architectures, neuro-symbolic and code-coupled models, autoregressive foundation models, and hybrid mixtures of world models; and an application taxonomy covering autonomous driving, embodied robotics, interactive simulation and gaming, and social and agentic simulation. Synthesizing recent works, we conclude that although autoregressive transformers exhibit emergent topological and causal reasoning, robust physical world modeling requires moving beyond next-token prediction toward hybrid architectures that integrate generative diffusion models with symbolic grounding. 

---
# Polaris-Mist: Enterprise Semantic Redaction via Unmasked Bidirectional LLMs and Punctuation-Isolated CRFs 

**Authors**: Jinyuan Liu, Zhicheng Zhao, Xinyi Han, Ziwen Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.00074)  

**Abstract**: Deploying large language models (LLMs) in enterprise workflows requires redacting sensitive spans before documents cross organizational boundaries. Existing de-identification pipelines face a sharp trade-off: rule-hybrid systems (Presidio) and compact token taggers (Piiranha-v1, GLiNER) miss context-dependent trade secrets and trigger false positives on benign technical identifiers (e.g., public git commit SHAs and container digests), whereas autoregressive LLMs incur multi-second latency and schema fragility. We present Polaris-Mist, a non-autoregressive model-only semantic redaction architecture without inference-time regexes or blacklists. Polaris-Mist converts pure self-attention causal LLMs -- or native long-context encoders -- into bidirectional contextualizers by unmasking causal attention and pruning the vocabulary head, paired with punctuation-isolated pre-tokenization and a constrained 49-tag BIOES linear-chain CRF trained under length-normalized negative log-likelihood. Isolating punctuation boundaries eliminates subword straddling on English/Chinese contracts, raising Suite D exact match from 80.0% to 95.0% in v6 ablations. On 150-document test subsets of Nemotron-PII, Gretel PII, and multilingual piimb plus 180 frozen enterprise documents (Suites A-E), Polaris-Mist v7 attains 0.9251 Common-PII Span F1 on Nemotron-PII, 0.9066 on Gretel, 0.9077 on piimb, and 0.9987 untyped $\mathrm{IoU} \ge 0.50$ F1 (99.56% character recall; 0.9771 strict typed F1) on Suite E. Controlled experiments across Qwen3-8B, GLM-4-9B-0414, EuroBERT-2.1B, and Phi-4-14.7B under held-out validation selection achieve 0/29 negative false alarms; the 2.1B-9B models require 4.51-17.58 GiB BF16 VRAM at 5-134 ms amortized BS=8 GPU forward+Viterbi latency per document (vs. 27.61 GiB and 30-238 ms at 14.7B). 

---
# JML: A Large-Scale Fongbe Speech Corpus for ASR and Tonal Modeling 

**Authors**: Fréjus A. A. Laleye, Gaëlle P. Gangbe, Imane A. Adeoti, Izzoudine M. L. Yahaya, Fabroni B. Yoclounon, Jean-Eudes D. Awanvoeke, Kevin Degila, Ferdinand Sodokin, Anziz A. Adehan, Mathieu Soglonou, Marc-André Loko, Mahuna Akplogan  

**Link**: [PDF](https://arxiv.org/pdf/2612.00019)  

**Abstract**: Fongbe is a tonal Gbe language spoken mainly in Benin, and it remains poorly served by speech technology. Existing public resources total a few tens of hours, and none was designed for studying tone at scale. We present a large-scale Fongbe speech dataset built for automatic speech recognition and tonal modeling. The corpus contains about 695 hours of speech through a web platform, from 2,420 registered contributors across the twelve de- partments of Benin, who describe photographs or say written French sentences in Fongbe. About 351 hours are transcribed with tone marks, and 159 validated hours, in the frozen export used here, were checked by a second person. We describe the collection protocol, the orthographic and tonal conventions, and the Unicode normalization applied to tran- scripts. We report an audit of annotation quality: before review, 25.6% of written word forms occurred with more than one tonal spelling and tone-mark density varied from 0.377 to 0.495 marks per vowel across annotators; in the validated data the figures are 22.0% and 0.455 to 0.491, and review changed more than a third of the utterances. We define splits disjoint on the speaker identifier and tone-aware evaluation metrics, discuss what the measured tonal noise implies for training and evaluation, and outline the planned release of the data. 

---
# From Internal Evidence to Behavioral Commitment in Embodied Skill Selection 

**Authors**: Hanyu Wang, Vaishnav Tadiparthi, Nakul Agarwal, Hossein Nourkhiz Mahjoub, Ehsan Moradi Pari  

**Link**: [PDF](https://arxiv.org/pdf/2612.00018)  

**Abstract**: Agent Skills expose a name and a short description for every skill before any procedure is loaded, and an agent selects a skill from this metadata alone. In this study, we examine where skill selection fails. Across three vision language models and two skill libraries grounded in embodied tasks, selectors choose the correct skill for only 43% of the tasks on average. A wrong selection may arise because the selector misunderstands the task or because it misreads the skill library, and the two failures call for different remedies. To investigate them, we first probe the hidden states before the skill name is written and find the correct skill linearly decodable for 64% to 86% of tasks. Task-relevant information thus remains available even when the selector produces a wrong name. We then test contrastive activation steering, which improves selection accuracy by only 1.6 points on average. Next, we edit the skill library while holding the task and selector fixed. Removing the skills that can never be correct raises accuracy by 13 to 24 points. Swapping the names of the correct skill and a closely related skill makes selectors follow the correct name more often than the correct description. Finally, training with token-level or representation-level supervision improves selection in most settings, while instruction-level probe accuracy remains largely stable. Further analysis of Qwen3-VL-8B indicates greater use of descriptions after training, particularly on EB-ALF, alongside continued sensitivity to skill names. These findings suggest that changes in metadata use contribute to the observed improvements in selection. 

---
# Art in Walled Gardens 

**Authors**: Sonia Katyal, Angela Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.00013)  

**Abstract**: Years ago, Lawrence Lessig warned of a "permission culture" and a "pay per use" society requiring licenses in order to create. With generative AI catalyzing the rise of the digital creative marketplace, these predictions are coming to pass. We argue that the unsettled law surrounding digital art is an important prism for examining the broader future of art and technology in the age of artificial intelligence. While many scholars rightfully question the novelty of these issues, we argue that their real danger lies in generative AI's ability to control creativity through contractual restrictions built into its design. Digital art forces us to contemplate how contract, creativity, and intellectual property carry both limits and possibilities within an emerging world of private ordering. Copyright and trademark law will increasingly be asked to respond to these shifts. They can either expand, loosening their grip and enabling generative AI to propel new forms of creativity and ownership, or contract, resurfacing older tensions about access, openness, and unlicensed use while constraining generative AI's power to create transformative digital artworks. As generative AI bolsters digital creativity, putting that creativity in the hands of art licensors risks contracting not only the pool of raw materials artists draw upon, but also the capabilities that empower artists to turn those materials into transformative works. This risks shrinking the public domain, rendering culture something accessible only by digital key. In this article, we argue that these privately ordered worlds, facilitated by restrictive licenses, risk producing a world where creativity is conformed, and thus transformed, not by intellectual property principles, but by contractual control. 

---
