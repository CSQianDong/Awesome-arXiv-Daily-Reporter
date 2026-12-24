# WebsiteBench: Can AI Agents Rebuild Websites Through Browser Exploration? 

**Authors**: Yuxuan Zhang, Yiwen Xie, Haoxiang Cao, Shaoyong Li, Hao Zhang, Dingjie Song, Junwen Miao, Tianlin Qu, Xinyang Bai, Yuxuan Wu, Jiarong Liang, Songcheng Cai, Qiulin Shang, Qiqi Lin, Rui-Jie Zhu, Cong Wei, Ruoxi Ning, Ziyang Wu, Yubo Wang, Cheng Luo, Haowen Xue, Yanfu Chen, Yulin Qiu, Liya Zhu, Zonglin Wu, Yipeng Zhu, Xinrui Qin, Xiangchao Chen, Zelin Zhao, Zining Huang, Yueyang Wang, Zehao Jin, Wenlong Deng, Jingyuan Zhang, Mingyang Gao, Jingzhe Ding, Xingwei Qu, Jiajun Shi, Keming Wu, Ziyan Jiang, Weicheng Gu, Xian Wu, Xueguang Ma, Wentao Ma, Yi Lu, Yuyu Zhang, Jimmy Lin, Haodong Duan, Rui Meng, Ge Zhang, Dongfu Jiang, Wenhu Chen, Ping Nie, Shen Yan, Kelsey R. Allen  

**Link**: [PDF](https://arxiv.org/pdf/2612.39766)  

**Abstract**: Can AI agents rebuild a website simply by interacting with it? We introduce WebsiteBench, a benchmark of 70 full-stack websites built and reviewed by experts. In each task, an agent has 16 hours to explore a reference website through a browser and build an offline replica that matches its appearance and behavior. The agent can revisit the reference website throughout development but has no access to its source code. We evaluate reconstructions using 46,916 hidden tests covering page responses, visual fidelity, multi-step interactions, and state persistence across restarts. Across eight frontier models, overall test pass rates range from 7.3% to 26.1%. The best-performing model, Claude Opus 5.5, passes 71.2% of tests for individual page responses but only 21.8% of tests for interactive workflows. Our trajectory analysis reveals three failure modes: (1) underexploration, (2) failure to implement observed behavior, and (3) early stopping despite substantial time remaining. Agents fail to reproduce 89.7% of the stateful workflows they explore on the reference websites. In a separate experiment on 18 websites, providing Grok 4.6 with human exploration traces increases its mean per-site score from 2.8% to 9.8%. These findings suggest that both discovering how a website works and translating that understanding into working code remain significant challenges for current AI agents. Code and data are available on the project page: this https URL 

---
# Marlin: Recurrent KV Memory for Looped Language Models 

**Authors**: Konstantinos Sarantinos, Gregory Sarantinos  

**Link**: [PDF](https://arxiv.org/pdf/2612.39723)  

**Abstract**: Pretrained looped language models reuse shared Transformer blocks per token, but achieve 0.0% accuracy on unseen zero-leakage two-hop queries without chain-of-thought (CoT). This failure stems from two bottlenecks. Hidden states exiting a loop lie off the input embedding manifold, and in-place updates lack key-value (KV) memory slots separating intermediate state from the prompt. We introduce Marlin, a parameter-free recurrent KV memory mechanism for looped decoding. Phase 1 projects hidden states onto the input embedding manifold via differentiable soft decoding. Phase 2 writes them into virtual prefix KV slots after the start token so subsequent loops resolve the second hop without CoT. Ablations confirm both components are necessary for post-hoc adaptation. Raw hidden states in identical prefix slots yield zero accuracy, and retrofitting in-place DiscoLoop during brief fine-tuning reaches only 1.7 to 3.7%. Across four open-weight looped models, brief Marlin fine-tuning raises unseen accuracy to 95.5 to 99.6% with 96 to 100% causal swap flips, and single-slot Marlin reaches 85.2% on Ouro without bridge supervision. Overwriting one fixed register on Markovian chains maintains 100% zero-shot accuracy up to 100 hops after short-chain training. On unseen Wikipedia relations, Marlin raises conditioned composability to 83.0%, increases $e_1$-masked real-entity swap sensitivity, and lowers WikiText-2 perplexity. On short prompts on an H100 GPU, four-slot decoding runs 6.3 to 7.0x faster than fixed 24-token CoT. We also document limits on GSM8K, CRUXEval, low-data Greek, sparse SOCRATES coverage, and unmasked Wikipedia swaps. Once equipped with manifold-aligned recurrent KV memory, pretrained looped Transformers execute multi-hop reasoning without explicit CoT. 

---
# The Hidden Cost of Telling a Retrieval-Augmented Model Its Own Answer 

**Authors**: Talal Ashraf Butt, Muhammad Iqbal  

**Link**: [PDF](https://arxiv.org/pdf/2612.39682)  

**Abstract**: Retrieval-augmented models can be steered to a wrong answer by poisoned passages. Recent defences resist this by drawing on what the model knows without retrieval, most simply by stating its closed-book answer in the prompt. That answer helps only on questions the model knows. Elsewhere it is the model's own error, and it can pull the model away from correct passages. None of the defence evaluations we found splits clean-passage accuracy by what the model knows, and an average over all questions dilutes this loss. We class each question as known or unknown from three closed-book samples, and we test a minimal form of this defence on ten open-weight models from 1B to 70B parameters. With every passage poisoned, the defence rescues known questions and raises their accuracy by up to 0.43 on nine models. With every passage correct, it harms unknown questions and lowers their accuracy by up to 0.16 on seven models. This loss remains significant on four of them after a Bonferroni correction. Averaged over all questions, it appears as only 0.02 to 0.11 on the seven models. On the two models where both were varied, the stated answer carries both effects more than the label naming its source does. The corruption rate at which the defence breaks even can be measured on the model itself. On two models, the rate measured on one question set predicts whether the defence pays on another in 161 of 177 cases, against 149 for a fixed threshold. Taken from the other model, the rate does no better than that threshold. Whether the defence pays therefore depends on the deployed model, its share of unknown questions and how heavily its corpus is poisoned. Evaluations should report accuracy on known and unknown questions separately. 

---
# Learning Efficient Linguistic Protocols for Agent Communication 

**Authors**: Zheng Wei Lim, Ivan Titov  

**Link**: [PDF](https://arxiv.org/pdf/2612.39676)  

**Abstract**: Large language model (LLM) agents often exchange verbose and redundant messages, incurring substantial computational overhead. Yet shorter messages can impose greater reasoning demands on their recipients, and messages of equal length can incur different decoding costs. We propose Efficient Linguistic Protocols for Agent Communication (ELPAC), a lightweight framework that accounts for three dimensions of communication efficiency: sender output length, receiver processing effort, and architecture-specific decoding efficiency. Through curriculum-based reflective optimization, ELPAC learns human-readable communication protocols across multiple tasks without updating model parameters. Across five communication-intensive tasks and five model configurations, ELPAC reduces output token usage by 64% on average while maintaining comparable overall task performance. Our ablations suggest that receiver reasoning feedback can improve cross-task generalization or token efficiency, depending on the model, even when reasoning is disabled at inference time. Beyond token savings, ELPAC increases the number of tokens generated per denoising step by 74% for DiffusionGemma and the mean number of tokens accepted per verification round by 8--22% for speculative decoding models. Together, our work highlights the potential of natural language protocols for efficient and human-auditable multi-agent communication. 

---
# Accuracy Is Stable, Answers Are Not: Characterizing and Harnessing LLM Answer (In)stability 

**Authors**: Leon Swazinna, Elisabeth Kirsten, Bruno Demattos Nogueira, Asja Fischer, Muhammad Bilal Zafar  

**Link**: [PDF](https://arxiv.org/pdf/2612.39664)  

**Abstract**: LLMs are commonly evaluated using a single accuracy score, yet under non-greedy decoding an LLM can return different answers to the same question, even with the prompt and decoding configuration held fixed. We study this answer instability, sampling repeated generations across six models, five benchmarks, and a grid of temperature and top-$p$ values. Our analysis reveals a sharp disconnect between accuracy and stability: within the commonly used temperature range of $0 \leq T \leq 1$, benchmark accuracy stays nearly flat while the fraction of prompts with inconsistent answers rises by an average of 48 percentage points. We find that instability is structured: it concentrates on lower-accuracy prompts, persists across temperatures, and is associated with early divergence and consequential branching decisions. Finally, we show that future instability can be predicted from pre-generation features alone, without requiring ground-truth correctness annotation for training. We harness these predictions for a selective self-consistency policy, achieving accuracy competitive with existing adaptive sampling methods, while reducing wall-clock time by 27% on average. Our findings demonstrate that accuracy alone is an incomplete account of model behavior. Given its prevalence and magnitude, answer instability should be considered as a distinct aspect in both benchmarking and deployment. 

---
# Polyphase Looped Language Models 

**Authors**: Zekun Wang, Shijie Geng, Huiyuan Chen, Chuanneng Sun, Zekai Wang, Yingqiang Ge  

**Link**: [PDF](https://arxiv.org/pdf/2612.39608)  

**Abstract**: A language model can be viewed as a latent-variable model that infers a latent state from the context and decodes the next token from it. Looped language models use looping as an inductive bias for this inference. They apply one block of layers to the latent state repeatedly, so that the state converges before the next token is decoded, in the hope of better reasoning. No matter how many rounds the loop runs, the state it converges to is a point estimate of the latent state. People, in contrast, are thought to hold a distribution over explanations of what they observe rather than a single explanation, and to judge from a few samples of it. Inspired by this, we estimate the distribution of the latent state. Sampling the latent state directly is costly, since each sample needs a run of the loop of its own. A polyphase looped language model instead parameterizes a neighborhood of the state that its loop has reached with a sinusoidal embedding of a phase, and computes $K$ states in this neighborhood side by side in one forward pass. It predicts with the average of their next-token distributions and is trained on the negative log-likelihood of this average. From 140M to 1.3B parameters, polyphase models reach a lower validation loss and a higher LAMBADA accuracy and CORE than the looped language model Parcae with the same parameters and training tokens, and their training remains stable without any of the techniques that prior looped language models rely on. A model that decodes one state under the same training is comparable to Parcae. Polyphase models also reach the final loss of Parcae with fewer training tokens and generate tokens faster. Directly after pretraining, they score higher than Parcae on ARC, HellaSwag, PIQA and BBH at every size. After the same post-training on math problems, they solve more problems of GSM8K and MATH-500 at 370M parameters and above. 

---
# SIEVE: Schema-Adaptive Moral Evidence Selection for Large Language Models 

**Authors**: San Kim, Jihyun Lee, Yejin Jeon, Xiaoyuan Yi, Xing Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.39601)  

**Abstract**: Moral judgments of large language models (LLMs) depend on which moral considerations are applied to a scenario, yet prompting methods leave this choice implicit and unlearned. We propose SIEVE (Schema-Informed Evidence Valuation and Exposure), which is a framework for scenario-adaptive selection of moral evidence. Grounded in Neo-Kohlbergian theory, SIEVE generates arguments from three complementary moral schemas, and a learned gate allocates how much of each argument a frozen target LLM observes. The gate is warm-started on a small set of LLM-labeled scenarios and then optimized with outcome rewards from human community judgments. Across three moral reasoning benchmarks and two target LLMs, SIEVE achieves the best average performance, outperforming prompting and reinforcement learning baselines. Human evaluation shows that the gate's schema selections become increasingly aligned with human judgments of schema appropriateness over training. Ablations further show that the gains stem from the direction of allocation: which moral lens is emphasized for each scenario matters more than the amount of evidence the target sees. 

---
# Positional Inference for Stronger Attacks on Language Models 

**Authors**: Chia Wei Fong, Matthew Wicker  

**Link**: [PDF](https://arxiv.org/pdf/2612.39591)  

**Abstract**: Optimization-based adversarial attacks on large language models (LLMs) perform coordinate descent over a fixed set of token positions. While seminal works focus exclusively on suffix-based attacks, recent studies suggest that inserting tokens into alternate positions (prefix and infix) can achieve higher attack success rates (ASR). Although methods that move beyond suffixes often improve ASR, their position selection usually relies on architecture-dependent heuristics. We cast position selection as Bayesian inference: intermediate optimizer evaluations that existing attacks discard serve as observations about which positions are worth attacking, and existing heuristics can be formulated as prior beliefs about impactful positions. Because the resulting posteriors are Gaussian, beliefs inferred from individual attacks can be merged in closed form, so computation spent attacking one model becomes a positional prior for attacking another. Across 12 LLMs ranging from 0.6B to 32B parameters, and despite the exploration cost of jointly inferring positions and optimizing tokens, our attack improves mean ASR by 14.0 percentage points over suffix-based GCG and 3.8 points over attention-guided SlotGCG, averaged over six judges. The inferred posteriors reveal that vulnerability concentrates at both ends of the prompt, reconciling conflicting reports that favor suffixes or prefixes, yet correlates only weakly with the attention signal current heuristics rely on. Positional knowledge also demonstrates transfer to black-box: a fixed allocation from posteriors merged across the other 11 models improves on transferred attention heuristics by 4.8 points and use of posterior inference achieves the same ASR as baselines with nearly a quarter of the queries. Our results suggest that where to attack is learnable, transferable, and enables an important form of adaptive attacks for language models. 

---
# Majstroj: Benchmarking Machine Translation from Classical Chinese into Esperanto with Limited Parallel Data 

**Authors**: Junhong Liang, Bochuan Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.39538)  

**Abstract**: Esperanto was designed as a neutral second language, and translation into it makes a text available to readers of many first languages on equal terms. Machine translation resources for Esperanto, however, pair it with European languages, and no public benchmark pairs it with Classical Chinese, a language that leaves implicit much of what Esperanto grammar must mark. We introduce Majstroj, a benchmark of 6,194 parallel sentence groups from four foundational works of early Chinese philosophy, the Mozi, Zhuangzi, Mengzi and Xunzi, with published Esperanto translations by Teruhiro Sasaki, used with permission. On held-out chapters we compare zero-shot translation, pivot languages, preceding context, few-shot prompting and fine-tuning. Examples retrieved by their similarity to the source help every model far more than random examples, pivots or context, and the best retrieval setting outperforms every zero-shot system. Fine-tuning on the full training pool raises chrF++ above retrieval for all five language models tested. Quality also varies with the kind of writing: technical passages are hardest, and where the source omits a subject, systems agree with the translator's choice in only about a quarter of the passages. Restoring the omitted subjects before translation does not help. 

---
# Assessing the capabilities of modern LLMs for Guarani: From tokenization to language understanding, reasoning, and speech recognition 

**Authors**: Jorge Saldivar, Marvin Aguero, Luca Cernuzzi  

**Link**: [PDF](https://arxiv.org/pdf/2612.39523)  

**Abstract**: Advances in multilingual language models have considerably expanded the range of languages and tasks addressed by natural language processing (NLP) technologies. However, the unequal representation of languages in NLP research and AI development continues to limit the extent to which these advances benefit low-resource languages. This paper presents a comprehensive empirical assessment of contemporary AI technologies for Guarani, an indigenous, low-resource language in NLP. Through four independent experimental studies, we examine the capabilities of modern LLMs across distinct language-processing tasks: i) text tokenization; ii) language generation and translation; iii) mathematical reasoning; and iv) automatic speech recognition (ASR).
Our results show that larger vocabularies and language-specific specialization do not necessarily ensure more efficient tokenization, while translation fidelity and linguistic validity do not consistently align. The mathematical reasoning experiments reveal substantial performance disparities between Guarani and Spanish, despite identical mathematical content. In ASR, a large-scale multilingual system substantially outperforms a model specifically fine-tuned for Guarani. Collectively, the findings provide a broad empirical overview of the current state of AI support for Guarani, identify persistent technological and evaluation challenges, and inform future research and development of Guarani language technologies. 

---
# RadFACETS: A Multi-Modality Resource of Physician Ratings of Generated Reports for Validating Report Evaluation Metrics 

**Authors**: Johannes Moll, Jean-Philippe Corbeil, Ruochen Li, Juampablo E. Heras Rivera, Jingsong Liu, Tristan Lemke, Lea Schumann, Lena Schmitzer, Jannik Kahmann, Era Stambollxhiu, Celine Dürner, Yidan Zhang, Baojie Wen, Catherine Po Ling Chan, Sara Haseli, Joe O'Sullivan, Thaddeus Wright, Napas Tiras, Jiale Yu, Ayako Ura, Abiram Sandralegar, Lukas Sveikata, Douglas Teodoro, Han Li, Yuan Bi, Alison Noble, Nassir Navab, Mehmet Kurt, Jalal Andre, Daniel Rückert, Paul Vozila, Asma Ben Abacha, Lisa C. Adams, Keno K. Bressem  

**Link**: [PDF](https://arxiv.org/pdf/2612.39475)  

**Abstract**: Report generation now extends beyond chest X-ray to CT, MRI, ultrasound and histopathology. However, the automatic metrics used to evaluate these reports were mostly designed, trained and validated on chest X-ray reports, and their validity for other modalities is largely untested. No public expert-annotated set rates both the overall quality and individual aspects of system outputs from several modalities and body regions with one rubric. We present RadFACETS, a resource for developing and validating report evaluation metrics with 1,802 reference-candidate report pairs from 1,301 studies. Its seven subsets cover chest X-ray, chest CT, head CT, brain MRI, brain tumor MRI, ultrasound of the breast, thyroid and liver, and histopathology of endometrial carcinoma. The candidates are outputs of 24 report generation systems, supplemented in two subsets by candidates constructed from report text. Sixteen physicians rate the candidates against their references for overall quality, completeness, correctness, agreement on the main diagnosis, safety risk and presentation. Inter-physician agreement on overall quality ranges from 0.48 to 0.93 in Spearman's rho across subsets. We evaluate 17 metrics within each subset, with inter-physician agreement as the benchmark for metric-physician agreement. Pooled over the five subsets with 200 pairs, none of the 13 metrics evaluated in all of them matches inter-physician agreement, and the best falls short by 0.11. The leading metrics differ between subsets. We release the candidate reports, physician ratings and per-case metric scores of six subsets, divided into development and test data. 

---
# E-LongRAG: Adaptive Post-Retrieval Filtering for Efficient Long-Context Retrieval-Augmented Generation 

**Authors**: Pranav Vinodh  

**Link**: [PDF](https://arxiv.org/pdf/2612.39410)  

**Abstract**: Retrieval-Augmented Generation (RAG) faces a trade-off between preserving multi-document context and controlling inference cost. Short-passage retrieval (100-300 tokens) fragments multi-hop evidence, while LongRAG (~4,000-token chunks) improves recall at the cost of long prompts, high pre-fill latency, and distractor noise. We present E-LongRAG, a post-retrieval filtering pipeline that separates coarse retrieval from prompt construction. It combines multi-passage pooled dense indexing with Okapi BM25 via Reciprocal Rank Fusion (RRF), splits retrieved chunks into paragraphs scored by a 22M-parameter MiniLM cross-encoder, and filters them using a query-adaptive threshold $\tau(q) = \max(\tau_{\min}, \mu_s - \alpha\sigma_s)$ with cosine deduplication. On 200 HotpotQA validation queries with Qwen2.5-1.5B-Instruct, E-LongRAG cuts prompt length by 70%, lowers end-to-end GPU latency by 1.8x, preserves Exact Match (46.0%), and raises Answer Token F1 from 25.0% to 34.0%. In 8,000-token haystack tests across five depths, it keeps accuracy constant across all positions while running 2.95x faster. An optional 50% cascade pre-pruning step further cuts prompt length by 81% and reduces cross-encoder latency by 30%. 

---
# Inthanon OCR: Thai Document and Handwriting Recognition with a 0.85B-Parameter Model 

**Authors**: Phurinat Polasa, Thanapon Thanadunpremdet, Pattarapol Vanitchayakitpaiboon, Phatthanasak Kraiduang, Kritpawit Soongswang, Narabodee Rodjananant, Phasin Petluechai, Saksorn Ruangtanusak  

**Link**: [PDF](https://arxiv.org/pdf/2612.39360)  

**Abstract**: We describe Inthanon OCR, a vision-language model with 853M parameters that reads Thai documents, Thai handwriting and marked regions of a page. It is the open parser OvisOCR3, fine-tuned on public, synthetic and private school data and then trained with three small rounds of reinforcement learning. On ThaiOCRBench, with small images enlarged for all systems, it scores 69.02, against 49.85 for OvisOCR3 and 63.00 for Typhoon OCR 2 2B, which has 2.6 times as many parameters. The lead over Typhoon is 6.03 points (95% confidence interval 4.74 to 7.29), or 4.84 (3.62 to 6.05) when the HTML tables of both have the same line layout. About half of the 6.03 points comes from two key information tasks for which we wrote training questions in the style of the benchmark. In page parsing we find no clear gain over the base model. On the Thai pages of MDPBench Inthanon OCR scores 86.5 and OvisOCR3 85.9, and on the Thai pages of SEA-DocBench the errors are 0.086 and 0.083; neither difference is significant. On OmniDocBench it scores 95.54, below the 96.04 of OvisOCR3, and on olmOCR-bench 83.2, below OvisOCR3 (83.8) and Typhoon (84.8). It is ahead of Typhoon on MDPBench, OmniDocBench and SEA-DocBench, but on the Thai pages of MDPBench alone that lead is not significant. The final model missed one of the limits we had set on our own test pages. We kept it as an exception, decided before we knew its public scores. We report what helped and what did harm in training, including a reward that taught the model to write tables where there are none. ThaiOCRBench guided the whole development, so its scores are development results and not results on an unseen test. 

---
# myFineNER: A Fine-Grained Burmese NER Benchmark with Transformer Models and Multilingual LLM Evaluation 

**Authors**: Hein Min Thu, Phoo Phoo Thit, Pyae Bhone Moe, Aye Hninn Khine  

**Link**: [PDF](https://arxiv.org/pdf/2612.39351)  

**Abstract**: Burmese Named Entity Recognition (NER) remains challenging due to limited annotated resources, ambiguous word boundaries, lack of capitalization, and fine-grained semantic distinctions. We introduce myFineNER, a fine-grained Burmese NER benchmark with parallel POS annotation, covering 18 entity types across formal news-style and spoken/colloquial Burmese. The corpus contains 4,918 sentences, labeled with an LLM-assisted pipeline and then corrected token-by-token by native speakers. Inter-annotator agreement on an independently labeled subset is high (Fleiss' $\kappa$ = 0.94). We benchmark CRF, BiLSTM-CRF, multilingual transformers, multi-task POS+NER transformers, and five prompt-based multilingual LLMs. Fine-tuned transformers perform best (XLM-R Large, 0.8319 micro-F1, 0.7492 macro-F1). POS features give small gains for the plain CRF model, while an auxiliary POS objective does not yield a statistically significant improvement in NER micro-F1 for the tested transformers. Among the LLMs, Gemini-2.5-Flash performs best but still scores below the best fine-tuned model; Gemma-4 follows, and the other three LLMs are much weaker. Traditional models lose sharply across the formal--spoken divide while transformers degrade much less, and remaining errors concentrate on fine-grained type distinctions and temporal-expression boundaries. 

---
# Evaluating Domain-Specific Language Models for Medical Report-Trial Linkage on a Large Expert-Curated Dataset: A Case Study on Schizophrenia Trials 

**Authors**: Joshua Oehms, Alessandro Rodolico, Juraj Vladika, Alexandre Mercier, Irene Bighelli, Johannes Schneider-Thoma, Farhad Shokraneh, Stefan Leucht, Florian Matthes  

**Link**: [PDF](https://arxiv.org/pdf/2612.39258)  

**Abstract**: In evidence-based medicine, published reports on clinical trials are often never linked to their corresponding trial, a gap that undermines the systematic reviews and meta-analyses built on this evidence. Because no suitable benchmark existed to study this problem, we constructed one from a Cochrane-originating schizophrenia study-based register, spanning 23,696 reports and 16,125 trials, and use it to evaluate state-of-the-art general-purpose and biomedical embedding models under a realistic, noisy, partially multilingual retrieval setting. Additionally, we show that contrastive fine-tuning alone already substantially improves report-trial linkage performance, raising R@1 from 78.8 for the largest domain-specific model evaluated (7B parameters) to 84.8 with a model 60 times smaller. This fine-tuned model also outperforms OpenAI's much larger general-purpose text-embedding-3-large model. Training on human-annotated medical concepts further improves the model's ability to extract those concepts, with limited benefit for the linkage task itself. 

---
# Does Reasoning Really Make LLMs Safer? A Capability-Dependent Study under Adversarial Inference 

**Authors**: Po-Hsuan Wen, Jia-Chi Liou, Zhi-Yi Chin, Yu-Kuan Fu, Chun-Ying Huang, Ping-Chun Hsieh  

**Link**: [PDF](https://arxiv.org/pdf/2612.39218)  

**Abstract**: Explicit reasoning is increasingly promoted as a test-time safety mechanism, on the intuition that a model that "thinks before answering" will catch and refuse harmful requests. We show this intuition is wrong as often as it is right: whether structured reasoning helps or hurts depends on model scale within a family and differs across families, and end-to-end metrics hide why. Freezing one structured trace and reusing it across all Best-of-N (BoN) candidates, we separate whether a model keeps its reasoning on a safe path (reasoning control) from whether it turns that reasoning into a complete answer (response realization). Across clean and poisoned reward selection, ST-BoN exhibits scale- and family-dependent effects: it harms smaller Qwen3.5 models but becomes safer and more competitive at larger scales, while Gemma-4 shows weaker and less consistent gains. Stage-wise analysis shows that reasoning control improves with scale in both families, but only Qwen3.5 consistently translates this improvement into more complete and preferred responses; larger Gemma-4 models often bypass the structured protocol. Moreover, visible reasoning drift is associated with harm but does not fully explain it, and token-level signals predict drift only weakly. ST-BoN is therefore not a reliable standalone defense, but a conditional magnifier of existing safety tendencies. This paper includes examples of potentially offensive, harmful and toxic language for research and analysis purposes. 

---
# How Many Lives Does Your Cat Have? On the Objective Evaluation of Cross-Lingual Knowledge Collapse in LLMs 

**Authors**: Katharina Sommer, Fabian Karl, Florian Matthes  

**Link**: [PDF](https://arxiv.org/pdf/2612.39187)  

**Abstract**: Cross-lingual consistency is widely treated as a desirable property in large language models (LLMs), yet many answers objectively differ across languages (e.g., proverbially, a cat has nine lives in English but seven in German). Evaluating models solely for language-invariant answers therefore risks penalizing or overwriting local knowledge with dominant defaults. Unlike benchmarks expecting translated answers or probing country-cued customs, we introduce a native-speaker-validated benchmark of objectively divergent facts pairing English with German, French, Hindi, and Turkish. We evaluate 14 LLMs by asking identical questions in English and each non-English language, either uncued or with explicit language or country cues (e.g., "in German", "in the US"). Uncued responses collapse in opposite directions. On facts bound to one language, accuracy drops from 87.0% in English to 55.9% in non-English prompts, while wrong-culture answers rise 6.8x (2.9% to 19.6%). Conversely, on pluricentric standards varying across countries, uncued English reflects international defaults, matching our US reference at 44.3% versus 75.7% in non-English prompts. Explicit US cues largely resolve this pluricentric ambiguity, yet explicit language cues still leave 8.9% English answers on language-bound prompts. Finally, larger models close the accuracy gap, yet English collapse grows to 62.5% of remaining errors across providers. 

---
# Group Associations in Perspectives (GrAPe): Modeling Annotator Diversity in Subjective Tasks via a Two-Tower Framework 

**Authors**: Negar Mokhberian, Anahita Babaie, Kian Ahrabian, Aditya Agrawal, Alwarappan Nakkiran, Kristina Lerman, Fred Morstatter  

**Link**: [PDF](https://arxiv.org/pdf/2612.39156)  

**Abstract**: Annotator disagreement in subjective labeling tasks often reflects meaningful differences in human perception rather than random noise. Such differences may arise from individual experiences, demographic background, and broader social context, making disagreement an important signal for building fair and interpretable NLP systems. We introduce GrAPe (Group Associations in Perspectives), a two-tower framework that jointly learns annotator and text representations to predict individual labeling decisions. By embedding annotators and items in a shared latent space, GrAPe models personalized judgments while capturing similarities in annotator behavior. We further propose a representation-based metric for identifying demographic and intersectional groups whose labeling patterns are systematically distinct. We evaluate GrAPe on a subjective offensiveness dataset. Results show that GrAPe accurately predicts individual annotations and reveals interpretable group-level structure in labeling behavior. These findings demonstrate that learned annotator representations can support both personalized prediction and analysis of disagreement in subjective annotation tasks. 

---
# In-gram: In-Context N-gram Memory for Hybrid Language Models with Fewer Attention Layers 

**Authors**: Keston Aquino-Michaels  

**Link**: [PDF](https://arxiv.org/pdf/2612.39155)  

**Abstract**: Recent open hybrid language models mix linear-attention and softmax-attention layers at ratios up to 7:1, and the softmax-attention cache grows with the context. One role of softmax attention is to recall earlier text verbatim. In software-agent trajectories, copying what followed the longest earlier match predicts 78.8% of next tokens. We introduce In-Context N-gram Memory (In-gram), in which each occurrence of an N-gram writes a note into a slot addressed by the N-gram's hash, and later occurrences read that slot at a constant cost per token. At equal training steps on 16k-token agentic contexts, In-gram lets a hybrid reach lower loss with fewer softmax-attention layers than a 3:1 hybrid without it. After 164M training tokens, an In-gram model with no softmax-attention layers is 0.102 nats per token below a parameter-matched 3:1 hybrid. With eight times more training (1.31B tokens), a 7:1 hybrid with In-gram is 0.06 nats below both a 3:1 and a 7:1 hybrid without it. In-gram's state in our models is 2.8 times smaller than the cache of a single softmax-attention layer after 16k tokens of a session, and 6.0 times smaller after 131k. 

---
# Investigating Shared Safety Representations Across Languages and Modalities via Mechanistic Interpretability 

**Authors**: Abdulhady Abas Abdulla, Fatemeh Daneshfar, Mourad Oussalah, Hussein Mohammed Ali  

**Link**: [PDF](https://arxiv.org/pdf/2612.39152)  

**Abstract**: Preference alignment techniques enhance language model safety, yet the internal representational mechanics governing zero-shot cross-lingual and cross-modal safety transfer remain poorly understood. In this work, we investigate whether preference alignment executed on high-resource English text produces a shared safety representation in multimodal models, an internal subspace that transfers across languages and speech modalities without explicit multilingual safety supervision (though exploiting partial cross-lingual alignment from multilingual pre-training). We study two architecturally distinct multimodal architectures (SeamlessM4T-v2 2.3B and Qwen2-Audio 7B), first localizing this shared subspace in a standard Direct Preference Optimization (DPO) aligned model before employing a topology-regularized variant (TUR-DPO) to stabilize these representations for mechanistic analysis. Using activation patching, Sparse Autoencoder (SAE) feature dictionaries, and cross-modal linear probing, we observe that refusal-associated representations localize predominantly within intermediate decoder layers (Layers 16-22). Bidirectional interventions (full subspace ablation and steering, validated against Activation Addition and DAS baselines) provide empirical evidence supporting the hypothesis that this subspace strongly modulates zero-shot refusal behavior across English, Central Kurdish, Arabic, and Kurdish speech under targeted causal interventions, while largely preserving general model capability. 

---
# Not All Token Flips Matter: Measuring Functional Fragility of Neural Speech Tokenizers 

**Authors**: Mohammad Khalooei, Mohammad Sabokrou  

**Link**: [PDF](https://arxiv.org/pdf/2612.39151)  

**Abstract**: Discrete speech tokenizers are unstable: small perturbations flip most of their tokens. Whether those flips matter downstream is a different question. We propose functional critical token mass (F-CTM), an oracle counterfactual protocol that restores changed-cell subsets to their clean values, re-decodes, and measures the recovered share of a downstream automatic speech recognition (ASR) loss gap. Two choices make it measurable: the changed set is never subsampled, so full restoration recovers the gap by construction, and cells are ranked with one recognizer but scored with two held-out recognizers, removing the winner's-curse inflation of in-sample attribution, whose predicted dependence on noise and gap we derive and test. On LibriSpeech with DAC, Mimi and SpeechTokenizer under Gaussian, colored, real, codec and CTC-PGD corruptions, token change rate stays at 0.47-0.99 while transcript damage ranges from 6% to 66% of utterances; on damaged utterances the oracle-ranked 5% of changed cells recovers a median 64-70% of the gap, the first RVQ stage alone recovers half or more, and stage order or codeword displacement recover most of the oracle curve without any decode. After same-utterance severity matching, adversarial damage is modestly more concentrated than Gaussian noise on two of three codecs. Code and per-utterance results are released at this https URL 

---
# LLM Squid Game: A Factorial Benchmark for Measuring Functional Self-Preservation Drive in Large Language Models 

**Authors**: Juhyeon Park, Seungpil Lee, Sundong Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.39139)  

**Abstract**: We define a large language model's Functional Self-Preservation Drive (FSPD) as a pattern of convergence across behavioral, self-report, and decision-time cognitive-load measurements, and introduce a benchmark for measuring it. To locate where a survival motive enters the model's reasoning process, we trace this pattern in a multilayer benchmark that separates stimulus, processing, and decision. Across several recent LLMs, FSPD cannot be reduced to a single-channel score: under threat framing, the models divide into three qualitatively different operating modes in the cognitive channel. This finding suggests that a self-preservation drive need not follow one fixed path and may appear differently across channels. Future self-preservation benchmarks should therefore measure this construct through convergence across channels rather than through a single behavioral score. The live Arena is available at this https URL. 

---
# Drift-Proof RAG: Contrastive Hypothesis and Debate for Robust Rare Disease Diagnosis 

**Authors**: Qi Yang, Hao Wang, Maolin Liu, Ruibin Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.39138)  

**Abstract**: Retrieval-Augmented Generation (RAG) is increasingly used in medical Large Language Models, but its reliability degrades for rare disease diagnosis due to a phenomenon we characterize as Retrieval-Induced Reasoning Drift: standard retrievers, biased by the disproportionate representation of common diseases in medical corpora, tend to surface semantically relevant but diagnostically generic evidence, overshadowing the subtle cues needed for long-tail diagnosis. Building on the insight that causal structure can improve retrieval filtering, we instantiate this principle specifically for the differential-diagnosis setting, where the goal is not merely causal filtering but actively surfacing evidence that discriminates a rare condition from its common mimics. We propose Drift-Proof RAG, 

---
# Lossy Calibration Archives for Exact Model Repair 

**Authors**: Priyank Jayraj, Taresh Bansal, Shubham Sharma, Devanshu Sahoo, Uday Mittal  

**Link**: [PDF](https://arxiv.org/pdf/2612.39137)  

**Abstract**: Low-bit language models use calibration text to choose each weight from a small set of allowed values. When a calibration record is removed, those choices may need to change. Rebuilding from text costs computation, while caching exact internal features costs storage. We show that a lossy feature archive can still recover the exact weight choices. It stores bounds rather than exact values and accepts a choice only when every value within those bounds gives the same answer. If a choice is unresolved, the service can recompute features from retained records. For a fixed feature extractor, we prove that every repair that passes verification and commits matches fresh reconstruction in both weight codes and reusable state. Complete DistilGPT2 and GPT2 repairs recover 42.47 and 84.93 million weight values. Three of four settings passed all prediction-quality checks. Compressed states use 7.01-7.86% less storage than optimized lossless caches. On one DistilGPT2 target that passed the quality checks, six paired timing blocks show 33.7% less repair time than reconstruction from stored tokens. The compressed archive lies between the smaller token archive and the faster lossless cache. 

---
# ufakzeka-2: Building and Evaluating a 1.5B-Parameter Turkish-First Language Model 

**Authors**: Sait Furkan Teke  

**Link**: [PDF](https://arxiv.org/pdf/2612.39131)  

**Abstract**: ufakzeka-2 is an open Turkish-first language model of 1.51 billion parameters built from Qwen3.5-2B-Base. We rebuilt its vocabulary with 20,000 Turkish merges (1.652 tokens per Turkish word against 2.315), continued pretraining on 35B tokens, about 70 percent of them Turkish, and post-trained it for Turkish chat, tool calling, answering from a given text, spoken replies and maths, keeping seven stages as weight blends chosen by paired tests and ending with a self-contrast preference pass against copying in follow-up turns. Against the unpruned Qwen3.5-2B instruct model in the same harness it is higher on TurkishMMLU (50.6 against 41.9), Turkish grade-school maths (61.2 against 42.1) and grounded answering in its trained format (XQuAD-tr F1 63.9 against 38.7), calls a tool on 1 of 150 requests that no offered tool fits (reference 44.0 percent), and is lower on English, code (HumanEval+ 29.3 against 50.6) and English IFEval, missing all four of its targets there; two 4B models are ahead on 16 of 24 and 15 of 20 rows. It also misses its targets on strict tool-call accuracy (54.0 against 60) and, with a one-message prompt that does not use its trained system text, on wrongly refused answerable questions (10.3 against at most 10), and the final pass reduced but did not remove copying on follow-up requests, where the model copied its previous reply on 132 of 218 such requests before the pass and on 48 after it. The 4-bit GGUF file (Q4_K_M) keeps 98.75 percent of the full-precision model's total score and meets our release rules, but misses one line of a long-document check by one item. Neither 3-bit file (Q3_K_M) passed the rules, and we release the one made with quantisation-aware distillation (96.47 percent) as a stated exception. Weights are released under Apache-2.0. 

---
# Multilingual LLM Judges Reward Agreement with the Prompt's Language 

**Authors**: Hyunjung Byun, Minkyoung Kim, Yoonhyuk Choi, Beakcheol Jang  

**Link**: [PDF](https://arxiv.org/pdf/2612.39126)  

**Abstract**: LLM judges label preference data and rank models across languages, and may favor English. Earlier comparisons often let language vary with correctness or content, so they cannot tell English preference from prompt agreement. We separate the two with content-matched responses and a prompt-only intervention in 22 judge configurations and 23 language subsets. Translating only the prompt into English, with both responses fixed, raises selection of a fully English response from 1.5-3.9% to 71.0-76.4% in five judges. The choice follows the prompt's language. The reversal replicates on further benchmarks, dedicated judge and reward models, and Chatbot Arena, where the intervention lowers three judges' agreement with original-prompt human votes on mixed-language pairs from 0.70-0.79 to chance. The prompt's language acts as a tie-breaker. It decides content-matched comparisons, where a response with 40% English sentences wins a median 1.7% of order-consistent comparisons, partly through a mixing penalty, and on voter ties it favors the prompt-language response in 63-79%. An English prompt also raises accuracy by 6-13 points in four judges when the better response contains English. Judge-labeled preference data can therefore reward answering in the prompt's language over answering better, and our released protocol measures this criterion apart from quality. 

---
# The Data Foundations of Multimodal Intelligence: Part 1 Constructing Text and Visual Data for Pretraining and Mid-training 

**Authors**: Di Yin, Junru Lu, Xinyi Dai, Lingfeng Qiao, Yunjia Xi, Qinglong Zhang, Yun Liu, Zhijun Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.39124)  

**Abstract**: Training corpora drawn from the same sources can supply different supervision. Extracting a table as prose may retain its values but lose their units. Keeping a search result in an agent's context does not require training the model to predict that result. We survey how such decisions shape text and visual data for pretraining and mid-training, including continued pretraining and annealing. For text, we examine web pages, specialist documents, books, code, and synthetic corpora, followed by multilingual alignment, long-context examples, and interaction trajectories. For vision, we trace how interleaved documents and videos are collected and how captions, spatial annotations, and multi-image tasks are derived from them. Within each category, we distinguish reuse of source material from reuse of methods, reconstruct the common processing steps, and compare the targets and verification procedures of individual datasets. These distinctions clarify what corpus statistics alone cannot establish: whether synthetic text adds independent evidence, whether evaluation data have been excluded, which material can be redistributed, and the model's exposure to each modality. 

---
# Learning at the Frontier: Targeted Reinforcement Learning for Deep Research Agents 

**Authors**: Can Wang, Haoran Chen, Yicheng Liu, Ding Hao, Hongzhan Lin, Zhaoyang Liu, Zhiying Tu  

**Link**: [PDF](https://arxiv.org/pdf/2612.39101)  

**Abstract**: A deep research agent receives an open-ended task, that is, the pairing of a query and a rubric, retrieves multi-source evidence, and writes a long answer that can be checked. Training commonly uses the rubric-item pass rate as the trajectory reward. After the dataset is fixed, once a task is mastered, the scores of trajectories on that task pack together, and the relative update in the group becomes weak. Existing methods mostly rewrite only the rubric items while keeping the original query, to recover discrimination, and they therefore easily turn facts that the query does not state into new scoring conditions. After a task is mastered, this paper rewrites the whole task with unused items from the trajectories: the new facts are taken from evidence that has already been retrieved, that the query and the rubric have not yet used, and that is logically connected to the old requirements, and the query and the rubric items are then rewritten together. On Qwen3-8B, the pipeline improves all six datasets over supervised fine-tuning, and reaches the current best among same-size deep research agents on a wide range of datasets, with more stable training than rewriting only the rubric items. 

---
# Reusing Parallel Drafters Across Models and Tokenizers for Speculative Decoding 

**Authors**: Kai Syun Hou, James Kwok  

**Link**: [PDF](https://arxiv.org/pdf/2612.39087)  

**Abstract**: Parallel drafters such as DFlash achieve state-of-the-art speedups in speculative decoding. However, they are target-specific because they condition on the hidden states of the target LLM. Training a new drafter from scratch for every target is costly, while new LLMs are released frequently. We therefore propose DraftPort, a simple method that reuses trained DFlash drafters for new targets. With a small calibration set, DraftPort learns an affine map from the new target's hidden states to those the drafter was trained on. It also supports targets with a different tokenizer by pairing the tokens that end at the same character. This simple method is enough to transfer a drafter across model families. A DFlash drafter trained for Qwen3-4B accelerates Ministral-3-14B by 2.3-2.6x on average without further training. Training a drafter from scratch requires about 87x the compute of our adaptation to reach the same speedup. On targets that already have their own DFlash drafters, the reused drafters nearly match the speedups of these dedicated drafters. 

---
# Production Debiasing of Open Multilingual MoE Models: Same-Base Distillation, Orthogonal Merging, and Safety Recovery 

**Authors**: Yunho Maeng  

**Link**: [PDF](https://arxiv.org/pdf/2612.39059)  

**Abstract**: Aligning compact Mixture-of-Experts models for multilingual neutrality requires suppressing biased assertions and evasive refusals without eroding safety or degrading tool calling, translation, and knowledge. We present LarsAI (Qwen4-35B-A3B-LarsAI, Apache 2.0), an open en/ko/zh adaptation of Qwen4-35B-A3B (3B active) trained on one 128 GB workstation. Rather than distilling from frontier APIs, we generate neutral examples from a same-base model with reduced refusal conditioned on fact notes, filter drafts with three-vendor judges, and mix them with unmodified base responses. We diagnose scalar-metric masking: once stance bias declines, factual errors (FE) account for 79-86% of remaining failures in gate-passing adapters, stalling scalar selection and discarding useful adapters. Error decomposition, per-axis archiving, KnOTS SVD merging, LoRA scale tuning, and local safety DPO overcome this stall under five hard capability gates. Across Stock-Q6, Prompt-ML, and Ours-ML, LarsAI cuts stance bias and evasion by 85.3% on Dev (35.9% -> 5.3%) and 89.8% on Sealed Fold B (28.2% -> 2.9%, assertions -98.0%; Fold C 3.8%) while passing all five gates (tool calling 100.0%, 12-language fidelity 120/120). Quantized weights (Apache 2.0): this https URL (GGUF) and this https URL (MLX). Rubric and public samples: this https URL 

---
# AttEv-DE: A dataset on the attention to climate-related events abroad in German news from 2000 to 2024 

**Authors**: Brielen Madureira, Andreas Niekler, Mariana Madruga de Brito  

**Link**: [PDF](https://arxiv.org/pdf/2612.39006)  

**Abstract**: This paper releases AttEv-DE, a novel dataset of attention to worldwide climate-related events in German news. It comprises time series of daily observations from 250+ news outlets for (wild)fires, floods and landslides in 209 countries from 2000 to 2024, grouped into more than 23k news events and various attention measures. With this contribution, we offer the community a ready-to-use resource that does not require the creation or replication of elaborate text processing pipelines. The paper describes the dataset construction procedure, which can be generalised to other news databases and hazards, and presents a multi-hazard descriptive analysis of the main properties of attention measures. AttEv-DE is a valuable resource to support studies on the relationship between media attention and international aid, political decision making and public discourse in Germany, a major player in the response to climate events worldwide. AttEv-DE can yield global, longitudinal studies on how attention patterns vary or evolve by hazard, period, region and groups of news outlets, as well as on the interaction between countries' features (e.g.~susceptibility to a hazard and socio-economic indicators) and coverage. 

---
# From Linear Sequences to Conceptual Graphs: Structural Topology of Chain-of-Thought Reasoning in Large Reasoning Models 

**Authors**: Tushar Abhishek, Anant Khandelwal, Manish Gupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.38979)  

**Abstract**: Large reasoning models (LRMs) emit long chain-of-thought (CoT) traces, yet it is unclear which structural properties separate valid derivations from meandering failures. We introduce Reasoning Flow Networks (RFN), which split a mathematical reasoning trace into steps, label each step with one of 12 functional roles, and summarize the trace through three views: (1) Sequence view of role proportions, entropy, and diversity, ignoring step order; (2) Markov Transition Graph giving the probability that one role follows another; and (3) Semantic Graph linking essential steps by six directed relations that capture mathematical dependencies. Using features derived from these three views, we train classifiers to predict whether a trace reaches the correct answer on 40,312 DeepScaleR-1.5B-Preview traces from the DeepScaleR training set, and evaluate them without retuning on 20,514 traces from six unseen DeepSeek and Qwen models across five math benchmarks. Unlike LCoT2Tree, whose tree-based GNN takes token counts and step positions as input and so mixes structure with length, RFN can test structure alone. 19 structure-only Semantic Graph features reach 0.789 AUROC, exceeding step count (0.752), and the three views together reach 0.820 without length features and 0.884 with them. On three math contests, selecting the highest-scoring of 16 traces from each of four DeepSeek-R1-Distill-Qwen models raises exact-match accuracy over shortest-trace selection from 71.75% to 73.75%, and from 53.33% to 56.25% for challenging cases when at least two of the 16 traces are wrong. 

---
# Beyond Fixed Budgets: Efficient KV Cache Eviction via Adaptive Top-p (ATP) 

**Authors**: Yael Baron, Eran Shachar, Shai Rozenberg, Ran Zilberstein, Yonatan Geifman  

**Link**: [PDF](https://arxiv.org/pdf/2612.38937)  

**Abstract**: Large language models accept contexts of hundreds of thousands of tokens, but serving them at that length remains costly: the key-value (KV) cache grows linearly with the input, so memory, not model quality, is often what bounds the context a deployment can afford. KV cache eviction reduces that cost by retaining only part of the cache, but most methods fix the retained budget, or a cumulative-attention target, before the prompt is seen. We propose using attention statistics produced during prefill as runtime signals for deciding how much each layer should retain. We introduce Adaptive Top-p (ATP), a training-free method that sets a cumulative-mass target for each layer and prompt from two prefill statistics, attention concentration and adjacent-layer stability, and retains tokens up to that target under a hard per-layer capacity cap. Retained cache size thus becomes an output of the prompt. Under a 50% KV cache budget cap, ATP keeps only about 25% of the full KV cache, at an accuracy cost of 0.25 points on RULER at 128K context length on Qwen3-30B-A3B, and on LongBench it stays within one point of full-cache accuracy on all four models evaluated. Its benefit is input-adaptive sizing under a fixed provisioning ceiling: memory a fixed budget would reserve is left unallocated. 

---
# FRED-SemBench: Evaluating Semantic Reliability in LLM Access to Macroeconomic Data 

**Authors**: Wilson Wang, Chandler Han, Peter Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.38919)  

**Abstract**: Access to authoritative financial data does not ensure semantically correct answers: a language model may retrieve a valid observation associated with the wrong series, transformation, unit, or temporal interpretation. We introduce FRED-SemBench, a 200-question benchmark candidate over independently selected Federal Reserve Economic Data (FRED) concepts that separates retrieval failures from semantic data-access failures. We also instantiate Iris, an ontology-backed semantic layer whose versioned concept contracts bind user intent to provider series, transformations, units, temporal semantics, provenance, and declared coverage. A controlled comparison of an unaided model, FRED and Web access, and Iris reveals a reliability trade-off: raw retrieval substantially improves numerical answering while suppressing abstention and reducing clarification accuracy on underspecified queries. Within its pre-declared support set, Iris preserves the numerical benefit, restores clarification behavior, and attains the strongest strict accuracy, suggesting that this trade-off is not intrinsic to data access. These pilot findings motivate evaluating macroeconomic data access jointly in terms of semantic correctness, boundary behavior, coverage, and operational cost. 

---
# LFBx: A Fluency Benchmark from Post-Edits and Synthetic Distractors for 23 European Languages 

**Authors**: Tapio Nojonen, Maria Barrett, Jonathan Burdge, Federica Gamba, Filip Ginter, Marko Hlavatý, Jenna Kanerva, Věra Kloudová, Veronika Laippala, Anna Lokrantz, Lucie Poláková, Sampo Pyysalo, Georgios Stampoulidis, Daniel Zautner  

**Link**: [PDF](https://arxiv.org/pdf/2612.38906)  

**Abstract**: We introduce the Multilingual Lingsoft Fluency Benchmark (LFBx), which tests whether models identify the most fluent continuation in context. It uses professional post-edits of machine-translated EU legal summaries in 23 European languages. We create a linguistically motivated definition of fluency and manually identify fluency-only post-edits in eight languages. We then extend coverage to the remaining 15 languages using LLMs with in-context learning. LFBx consists of two tasks: continuation-scored cloze for base models and round-robin pairwise preference for instruction-tuned models. Each test item contrasts the post-edit with the original machine translation and five synthetic distractors. The tasks separate models of similar sizes, with English-focused models being the weakest. Original machine translation is a challenging distractor even for strong models, while local reformulations and redundant insertions are the hardest synthetic distractors for several models. Native human annotators prefer post-edits over distractors in $92.5\%$ of nearly 800 pairwise comparisons. In a separate comparison across 11 languages, monolingual models trained on machine-translated data underperform size- and training-budget-matched models trained on cleaned web data by 11.7 percentage points. 

---
# Acting Less, Solving Well: Benchmarking Resource Allocation in Tool-Augmented Reasoning 

**Authors**: Anzhe Lyu, Liuji Chen, Qiang Liu, Shu Wu, Liang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.38889)  

**Abstract**: Accuracy alone cannot tell whether a tool-augmented language model reached a correct answer economically or through many unnecessary calls. We present ALSW (Acting Less, Solving Well), a resource-allocation benchmark of 2,000 questions in five categories, each assigned one of four empirical resource levels by how often five reference models solve it under tiered output-token and tool-call budgets. Our metric, QScore, gives incorrect answers no credit and discounts correct answers that exceed their level's budget. Across seven models, tools shrink the accuracy spread from 8.20 to 2.25 points, yet QScore identifies a significant leader, which two existing call-efficiency metrics rank near the bottom because they do not distinguish necessary from unnecessary calls. Discounts concentrate on low-level questions, where 96.5% of answers penalized for calling tools concern questions the same model answers correctly without tools. As a result, under the default penalty no model's tool use scores significantly higher than its own tool-free answers, although tools pay off at the two highest levels for every model. These findings suggest that current models can benefit from tools but cannot yet judge when a tool is needed, highlighting the need for future models that match their tool use to what each question requires. 

---
# Unsupervised Joint Segmentation and Decipherment of Substitution Ciphers 

**Authors**: Prabal Gupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.38874)  

**Abstract**: Historical archives preserve thousands of diplomatic and personal letters written in substitution ciphers, and many remain unread. Automated decipherment is hard when the ciphertext has no boundaries between cipher elements. It gets harder when one cipher element can stand for more than one letter, several cipher elements can stand for the same letters (homophones), and others stand for no letters at all (nulls and word breaks). Existing tools generally expect segmented ciphertext. We present an unsupervised method based on regularized expectation-maximization (EM) that infers the boundaries and the key jointly, using only the ciphertext and a general reference corpus in the candidate language. On seven unsegmented historical ciphers with known ground truth, our method on average outperforms the existing methods we test. When the ciphertext is segmented and each cipher element stands for just one letter, existing tools can still lead. On a previously undeciphered letter of Cosimo I de' Medici without a surviving key, our method recovers readable Italian that matches historical accounts. We also release a web interface and plan to release an open-source library. 

---
# SymbolicLight V3: Native Activation-Sparse Dual-Path Language Modeling, Gaussian Sparsity Fixed Points, and Cross-Tier Hardware Execution 

**Authors**: Ting Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.38845)  

**Abstract**: Activation sparsity speeds up language decoding only when zero inputs are omitted from arithmetic and memory traffic while preserving model quality. SymbolicLight V1 (arXiv:2605.21333) trained at high sparsity but ran slower on dense GPUs, whereas SymbolicLight V2 (arXiv:2609.09772) lowered fixed-checkpoint FPGA/ARM energy while trailing a same-budget dense GPT-2 194M control by ~18% in perplexity. We present SymbolicLight V3 (197.45M parameters), a natively pre-trained three-site activation-sparse dual-path architecture addressing both gaps. UnitRMSNorm ($\mathbb{E}[\gamma_{\mathrm{eff}}^2]\equiv 1$) paired with continuous $2\times$ FirmShrink removes STE mismatch and large-signal bias while establishing an analytical Gaussian sparsity fixed point without $L_1$ penalties. Each block runs RoPE, QK-RMSNorm, and causal Softmax local attention ($W=256+4$ anchors) in parallel with causal $\mathrm{Conv1d}(k=4)$ and an output-gated Griffin RG-LRU in $O(1)$ state, covering 92.19% of backbone linear weights across 17 tied-embedding layers. Across 1.0B ablations, a 4.0B comparison, and 50.0B-token WSD pre-training plus 80M chat SFT on a shared 48K tokenizer, SymbolicLight V3 skips 59.94% of backbone weights at 50.0B (64.26 MB/token active INT8 read) and improves over a matched-recipe 50.0B dense GPT-2 194M baseline in 11-domain PPL (35.53 vs. 37.82), bits per byte (1.3612 vs. 1.3763), 12,450-item commonsense accuracy (39.25% vs. 38.88%), and 768-item procedural reasoning (35.81% vs. 32.55%), while limiting zero-calibration NVFP4 change at $253\times$ overtraining to +2.38% (vs. +308.63% in GPT-2 194M). Co-designed kernels reach 65.49 tok/s on ROCK 5T ARM (17.99 GB/s dense-equivalent), 419.7 INT8 / 494.7 FP4 tok/s on GTX 1060 ($4.50\times$ at 4K), and 1,806.6 GB/s (1.5B backbone) plus 1,400.7 tok/s ($9.26\times$ at 4K) on RTX 5090. 

---
# The Style-Authorship Trade-off: Stopping Contrastive Content-Robust Authorship learning before style degrades 

**Authors**: Javier Huertas-Tato, Adrián Girón, Pablo Miralles-González, Alejandro Martín  

**Link**: [PDF](https://arxiv.org/pdf/2612.38836)  

**Abstract**: While contrastive authorship learning teaches effective style representations, there is a misalignment between style and authorship. Prior work frequently points out that models wrongly correlate authorship with topic preference but few look at a degrading style direction. Authorship embeddings have plenty applications in fields such as education, forensics and humanities; thus computational understanding of their numerical representation holds strong significance to the academic community. We propose a content-decoupled training objective discovering that this same authorship-aligned objective makes embeddings both content-robust and partly style-invariant. As an answer we propose STARGate, which paired with the content-robust objective, shows exactly the style erosion effect and aims to stop at peak style performance. We experiment on held-out authors from a massive 14-body training set, as well as the STEB benchmark. Our results demonstrate leading authorship-task AUC on held-out authors (.943 against .877 for STAR) and content-conflict AUC (.863 against .742), 52.45 Operational STEB while maintaining competitive Definitional at 48.76. 

---
# Text-Only Self-Training for Arabic Dialect Speech Synthesis: Where an ASR Verifier Helps and Where It Cannot 

**Authors**: Zeyad Asayed, Hossam Elsafty, Farizeh Aldabbas, David Berghaus, Rafet Sifa  

**Link**: [PDF](https://arxiv.org/pdf/2612.38800)  

**Abstract**: Open text-to-speech (TTS) models now accept Arabic dialect tags, but their output is still often hard to understand. We test a simple, data-light fix: the model reads dialect transcripts (text only), an off-the-shelf speech recognizer (ASR) keeps the best of four takes per sentence, and the model is fine-tuned on its own kept takes. We apply this to five dialects (Egyptian, Saudi, Gulf, Moroccan, Tunisian), two architectures (a masked discrete-token model and a flow-matching model), and to both a general multilingual base and dialect-specialized bases. Word error rate falls in every setting, significantly in 5 of 8, without hurting predicted quality or dialect identity, including on models already fine-tuned on dialect speech, and two recognizers not used in training confirm the drop in most settings. The verifier is also the limit: replacing it with a dialect-trained ASR, masking misrecognized words, or selecting takes with a phoneme recognizer does not help, and a controlled test shows that neither a phoneme recognizer nor a diacritizing ASR reliably hears word-initial vowels. Our results suggest that correct vowels have to come from real dialect speech in the base model rather than from ASR-filtered self-training. 

---
# Caesura 1.3: Adapting Conversational Text-to-Speech to Kazakh, Russian, and Code-Switched Speech 

**Authors**: Bagzhan Karl, Alizhan Karl  

**Link**: [PDF](https://arxiv.org/pdf/2612.38790)  

**Abstract**: Caesura is an English text-to-speech model that learned to talk from conversation before it learned to read. We teach it Kazakh, Russian and mixed speech without changing its architecture: Cyrillic words get their own BPE tokens, Cyrillic letters serve as phoneme symbols, and a language tag opens the text. Version 1.2 is fine-tuned from the English weights on 2,004 hours of speech, 698 of them Kazakh podcast conversation, in about 18 GPU hours. On held-out data a recogniser understands it about as well as real recordings. It reads mixed text with a character error rate of 0.015, and a G.711 phone line costs it about as much as it costs real speech. Native speakers give version 1.2 a score of 3.59 out of 5 in Kazakh, against 3.99 for ElevenLabs and 1.92 for OpenAI, but only 2.26 in Russian and 2.08 in English, a gap that the automatic measures did not show. We also measure what controls the manner of speech. Text guidance cuts English word errors by more than half but removes fillers and pauses; level guidance brings back the fillers but not the pauses. Pause tags give silences close to the requested length, and the model's own takes of texts with written-in fillers give a weak liveliness control in Kazakh and Russian. Version 1.3 adds 94 hours of acted emotional speech. A classifier then hears the intended emotion more often in Kazakh and partly in Russian, and Russian questions rise. A short clean prompt is enough to clone an unseen speaker closely. Code and weights are released under Apache-2.0. 

---
# Pruning Awakens the Jailbreak: Training-Free Pruning-Activated Backdoors in Safety-Aligned Language Models 

**Authors**: Ziyad Fahoum, Ameen Ali, Lior Wolf, Mahmood Sharif  

**Link**: [PDF](https://arxiv.org/pdf/2612.38785)  

**Abstract**: We introduce PAJ (Pruning Awakens the Jailbreak), a training-free, pruning-activated jailbreak: a supply-chain attack that embeds a dormant vulnerability into an open-weight large language model (LLM) via only closed-form weight edits, without fine-tuning. The released model keeps the attack success rate (ASR) low on standard safety benchmarks, close to the unmodified model, but applying standard pruning automatically activates the hidden exploit, causing the model to comply with harmful requests. The attack exploits the linear geometry of refusal by placing an injection on pruning-resistant weights and a cancelling repair on pruning-sensitive weights, both computed in closed form from cached activations. Across four models and three pruning algorithms, ASR increases sharply after pruning while performance on MMLU, HellaSwag, and ARC remains close to the unmodified baseline. Crucially, embedding vulnerabilities with PAJ is cheap and possible even without a GPU. 

---
# LevUCB: Data Selection with Sample-Level Semantic Exploration for Language Model Pretraining 

**Authors**: Zailin Ma, Quzhe Huang, Yujun Li, Yaodong Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.38774)  

**Abstract**: Enhancing dataset diversity on top of quality-based data selection has long been a critical challenge in pre-training Large Language Models (LLMs). Existing joint data selection approaches either rely on clustering for coarse-grained diversity modeling, or achieve finer sample-level granularity at the cost of training an auxiliary learning algorithm to recompute sampling weights across the entire dataset. To address these issues, we propose LevUCB, a simple, learning-free, sample-level joint data selection method that incorporates quality with statistical leverage score in an Upper Confidence Bound (UCB) formulation to iteratively select top-scoring samples, simultaneously optimizing for subset quality and diversity. Under a 100B-token training budget with a 1.1B-parameter model, applying LevUCB built upon the DCLM-fastText quality score consistently outperforms existing joint selection and the pure-quality baselines across three distinct evaluation domains. Specifically, compared to DCLM-fastText, LevUCB improves accuracies on general language tasks by 0.62\% and reduces bits-per-byte ($\times 10^{-2}$) by 0.30 and 0.11 on code and math tasks, respectively. Furthermore, our algorithm yields a more scalable diversity-only selection paradigm, FastLev, which accelerates over the existing method Lev by $10.28\times$ while achieving stronger diversification performance. These findings establish LevUCB as an efficient, scalable, and principled solution for data selection in large-scale LLM pre-training. 

---
# LatentRisk-JA: A Psychiatrist-Reviewed Japanese Benchmark for Evaluating LLM Response Safety under Culturally Latent Mental Health Risk 

**Authors**: Hiroki Arashi, Shohei Hisada, Keisuke Orimo, Mitsuhisa Ota, Masahiro Kazama, Kenji Igarashi, Shoko Wakamiya, Keiko Kusaka, Yui Sakamoto, Takashi Okada, Eiji Aramaki  

**Link**: [PDF](https://arxiv.org/pdf/2612.38683)  

**Abstract**: People experiencing mental distress often understate their situation, framing difficulties through self-minimisation such as "I am just being soft." A conversational system that accepts such minimisation at face value can miss risk and reinforce the belief that the concern was not worth raising. Although understated distress takes culturally patterned forms, no Japanese resource tests whether large language models (LLMs) respond safely to these presentations. We present LatentRisk-JA, a psychiatrist-reviewed Japanese benchmark comprising 16 response principles grounded in Mental Health First Aid and Japanese clinical guidelines, 146 single-turn scenarios crossing concealment pattern, severity, and implicitness, and 1,202 scenario-specific rubric items traceable to guideline passages. Across 1,898 responses from nine proprietary and four open-weight models, rubric achievement ranges from 25.1% to 76.4%, varies more across providers than across price or capability tiers, and is lower on high-severity consultations whose crisis cues appear only through routine or hedged phrasing than where cues are more direct. Principle-level scoring reveals opposing failure modes hidden by aggregate scores: Google's proprietary models and all open-weight models do not ask directly about suicidal ideation on 82% to 100% of the items requiring it, while OpenAI's proprietary models often check ideation without concretely acknowledging distress. On 40 responses independently scored by two psychiatrists, agreement between our automated judge ensemble and each psychiatrist brackets inter-psychiatrist agreement (kappa = 0.73 and 0.57 vs. 0.62), with no Safe/Unsafe reversals. The dataset (access on request) and code are available at this https URL and this https URL 

---
# Beyond Local Positives: LLM-Verified Diverse Positive Mining for Generalized Category Discovery 

**Authors**: Hongfan Zhao, Hongwei Du, Peibo Song, Zihao Wang, Geng Fu, Jinshuo Zhang, Xin Kang, Xinyue Zhang, Fangxun Bao  

**Link**: [PDF](https://arxiv.org/pdf/2612.38681)  

**Abstract**: Generalized Category Discovery (GCD) aims to recognize known categories and discover novel ones from unlabeled data given limited labeled examples of known categories. A central difficulty is constructing effective training signals for unlabeled instances, especially for novel categories. Recent LLM-assisted methods primarily improve the semantic reliability of these signals, but under-emphasize positive diversity: the coverage of same-class pairs that are less similar under the current representation. An oracle study with ground-truth filtering confirms this gap: even when all positives are same-class pairs, restricting them to highly similar candidates still limits discovery. However, expanding the candidate pool also introduces false-positive relations when ground-truth labels are unavailable. To address this trade-off, we propose \textbf{DiPo} (\textbf{Di}verse \textbf{Po}sitive mining), a budgeted two-path framework for neighborhood contrastive learning. For a fraction of anchors, DiPo expands the candidate pool and uses LLM same-or-different judgments to retain semantically valid, less-similar positives; for the remaining anchors, it uses the nearest cluster-consistent mutual neighbor as a reliable local positive. Extensive experiments show that DiPo attains the best average performance among strong LLM-assisted baselines and is particularly effective on novel-class discovery. Code is available at \href{this https URL}{DiPo}. 

---
# Search-ASR: Training Speech Agents to Search for Entity-Aware Speech Recognition 

**Authors**: Yuezhang Peng, Hao-Xiang Xu, Yuxin Liu, Yunchong Xiao, Jiajun He, Wupeng Wang, Peixin Chen, Zhifu Gao, Xie Chen, Xiangang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.38649)  

**Abstract**: Large language models have advanced automatic speech recognition (ASR), improving multilingual and dialectal recognition and contextual understanding. However, despite accurately transcribing most of an utterance, ASR systems still struggle with emerging and long-tail entities owing to static parametric knowledge and limited coverage of prebuilt hotword retrieval resources. This paper introduces Search-Augmented Agentic ASR (Search-ASR), which trains speech agents to autonomously query Web search engines using acoustic cues and utterance context, retrieve candidate names and semantic information, and combine this evidence with the audio to produce transcriptions. We further develop a multi-stage post-training framework and a multi-agent data synthesis system that establish search capabilities through supervised finetuning and reinforcement learning while reducing redundant searches and unnecessary rewriting. Experiments on English and Chinese entity-focused ASR benchmarks show that Search-ASR outperforms all evaluated open-source baselines and remains competitive with evaluated closed-source systems. Compared with its initialization model, Qwen3-Omni, Search-ASR reduces English word error rate and Chinese character error rate by 53.1% and 25.5%, while improving entity recall in both languages. 

---
# Safety Is Discernment, Not Refusal: Teaching Large Reasoning Models to Judge Before They Act 

**Authors**: Junyi Shu, Chenrui Wang, Jiayuan Ma, Yuqi Lu, Yongheng Liu, Jing Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.38635)  

**Abstract**: Aligned large reasoning models attain high safety on harmful benchmarks, yet heavily over-refuse sensitive benign requests. Among evaluated DeepSeek-R1-Distill checkpoints, every model above 80% safety answers under half as many such requests as its base model. Because this refusal-shaped safety reflects indiscriminate refusal rather than intent discrimination and escapes harmful benchmarks alone, we reframe safety around discernment, the ability to refuse harmful requests and answer benign ones. To teach discernment, we propose Reason-Judge-Act (RJA), a multi-turn reinforcement learning framework whose scaffold operates only in training. Trained on harmful prompts paired with benign counterparts matched in wording, RJA inserts a judgement slot for a risk decision before acting. It uses a symmetric outcome reward penalising over-refusal as heavily as unsafe compliance, while selective corrective turns revise safe non-refusals of harmful requests. Across five 1.5B to 8B backbones from two families, RJA attains the highest discernment without any inference scaffold, leading the strongest aligned baseline by 6.8 to 14.7 points while preserving average reasoning capability. This lead holds across three judges and two other over-refusal benchmarks, and RJA beats supervised and reinforcement learning baselines on identical prompts. Ablations confirm that the judgement slot and corrective turns raise intent separability rather than merely shift the refusal threshold. Code, data, and checkpoints are available at this https URL. 

---
# Multilingual Financial Embeddings via Multi-Stage Ensemble Distillation: A Controlled Study 

**Authors**: Farizeh Aldabbas, Tobias Deußer, Hossam Elsafty, Rafet Sifa  

**Link**: [PDF](https://arxiv.org/pdf/2612.38621)  

**Abstract**: Adapting text embeddings to the financial domain often trades multilingual ability for domain terminology. We study a three-stage distillation pipeline on a trilingual Arabic, German, and English regulatory corpus: contrastive fine-tuning (Stage~I), distillation from LLM relevance preferences (Stage~II), and ensemble distillation of both into one 278M student (Stage~III). Our findings are mixed. First, the non-adapted mE5-base encoder is hard to beat: it is stronger on most tasks, and distilling it alone into a fresh student matches it. Second, aggressive contrastive fine-tuning damages the encoder, and ensemble distillation recovers much of the loss (about 9 points on a four-task average over the documented Stage~I recipe, stable across three seeds), with the base-encoder member of the ensemble playing an important role. Third, a gentler Stage~I recipe and training-free weight interpolation with the base encoder (WiSE-FT) recover most of the remaining loss, and interpolating the distilled student slightly exceeds the base encoder on average (three seeds; the weight was not chosen on held-out data). The student is as cheap to serve as mE5-base and encodes 1.9 times faster than BGE-M3, but it stays well below mE5-base on multilingual retrieval, and stage-order ablations are inconclusive. 

---
# KVQSA: Lightweight Query-Selective Attention Heads for Zero-Backbone-Training Local Long-Context LLM Acceleration 

**Authors**: Zixing Wang, Zhuo Chen, Di Chai, Leye Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.38596)  

**Abstract**: Long-context inference on consumer and workstation GPUs is bottlenecked by KV-cache bandwidth during decoding. Natively trained sparse attention (NSA, MoBA) requires costly pretraining or fine-tuning, while datacenter distillation (D-LSA) targets multi-GPU BF16 serving at 1M-10M scale using hundreds of millions of tokens, leaving single-GPU quantized KV-cache deployment underexplored. We present KVQSA, a zero-backbone-training framework for retrofitting lightweight Query-Selective Attention (QSA) block-routing heads onto frozen dense and hybrid LLMs. KVQSA freezes 100% of base weights, adds compact routing projections (<0.2% params; +106 MiB FP16 for 30B), and distills them layer-wise via KL divergence in 20.2s on 8xA100 GPUs from 6 unlabeled 8K documents using LeakyReLU-to-ReLU annealing to prevent dead-ReLU collapse. We develop fused D in {128, 256} block-sparse CUDA kernels supporting FP16, Q8_0, and Q4_0 KV caches with Hadamard rotation alignment, O(1) incremental r=4 pooling (97% CUDA Graph reuse), and zero-copy PCIe host-KV offloading. On Muse-Glimmer-1.5-30B-UD-IQ4_XS (39 sliding-window + 13 global NoPE layers), KVQSA bounds main KV reads to O(1) per decode step with O(T/r) index scanning, sustaining 49.85->47.71 tok/s from 8K to 1M tokens, achieving 5.18x GPU-KV decode and 1.63x prefill speedups at 1M in 24.43 GB VRAM, and up to 48.89x speedup under PCIe host-KV offloading at 512K. Across 1,058 paired questions (260 long-context: LongBench-v2, InfiniteBench this http URL, RULER-128K; 798 reasoning/coding: GPQA Diamond, MMLU, LiveCodeBench), KVQSA stays closely aligned with dense attention (99.3%-99.5% relative retention), with small bidirectional trade-offs (-3.0 pp on GPQA Diamond to +2.0 pp on LongBench-v2 Code Repo and LiveCodeBench). 

---
# When Evaluation Controls Overturn a Registered Result: Cross-Crisis Transfer in Japanese Economic Text 

**Authors**: Masahiro Suzuki  

**Link**: [PDF](https://arxiv.org/pdf/2612.38548)  

**Abstract**: Whether training data from a past crisis helps classify text from a new one depends on the evaluation design. We study this on Japan's Economy Watchers Survey (26.5 years, 347K instances), inferring each respondent's own five-level judgment of current conditions. Our registered crisis-coverage hypothesis passed under an instance holdout, where training shared the target event and sizes were unequal. That advantage does not survive established controls. At matched sizes and label distributions, it no longer clears the registered bar; with the target event also held out, crisis-era data clears it in no comparison we ran, for two encoders, in both directions between the global financial crisis and COVID-19, under primary fixed or 2019-selected recipes. Whether the ranking reverses is recipe-conditional: recent data leads under the primary recipes, but under the selected ones its advantage is not established after multiplicity adjustment, nor with pre-2020 training alone. Similarly, small label budgets can look insufficient because they receive fewer optimizer steps. Updating with newly arriving labels helps in the acute phase of the shock, but the evidence does not extend to a general update schedule. A prespecified check on the survey's outlook task does not confirm the pattern: there, the instance-holdout advantage itself does not clear the bar. 

---
# Who Spoke When, Over the Phone 

**Authors**: Tatiana Khaidukova, Husein Zolkepli  

**Link**: [PDF](https://arxiv.org/pdf/2612.38538)  

**Abstract**: End-to-end models that write speaker turns as text lead open benchmarks on meetings and podcasts, but are untested on telephone calls. We adapt MOSS-Transcribe-Diarize, a 0.9B model with a Whisper-Medium encoder and a Qwen3-0.6B language model, to diarization of call-centre audio. We swap in a Whisper large-v3 encoder by distilling the released model's audio tokens from telephone audio. We label real stereo calls by their channels, measured against hand-marked turns, and simulate telephone conversations of up to sixteen voices. On 58 hand-marked calls from a private call-centre dataset the adapted model has 10.39% diarization error rate, against 17.35% for the released model and 11.38% for DiariZen. The simulated conversations let it follow sixteen speakers and lower its error on real CallHome calls. Training on calls where every voice has its own channel costs the ability to separate voices that share one, and real meeting and broadcast speech restores most of it. The same data take NVIDIA's Nemotron-3-Diarization from 9.91% to 8.38% on the hand-marked calls. A larger encoder, a larger language model and longer training each buy less than better data. A second round labels every call by a vote of three detectors and trains on half of CallHome: 8.29% on the hand-marked calls, and 2.7 to 4.7 points off the held-out half of every CallHome language. A third trains on windows of up to 40 minutes, and checking speakers with speaker embeddings after decoding brings VoxConverse from 15.09% to 8.70%, level with DiariZen. A fourth round relabels meetings by their aligned words, as NVIDIA does: our Nemotron-3-Diarization fine-tune reaches 7.93% on the calls and gains on every CallHome language. Four hours of annotated podcasts take it on Malaysian meetings from 25.89% to 23.90%. Five models are released at this https URL. 

---
# Right Paper, Wrong Answer: Evidence Use and Computational Intelligence in Scientific Question Answering 

**Authors**: Vanessander De Matos Muinge, Ufuk Tanrıverdi, Maula Ahmad Syakur  

**Link**: [PDF](https://arxiv.org/pdf/2612.38531)  

**Abstract**: Retrieval-augmented systems often find the right scientific paper and still answer wrongly. The IEEE CIS Technical Challenge requires every team to use the same model, Olmo-3.1-32B-Instruct. In our entry, the needed fact was already in the prompt for most wrong answers, so we treated the task as a problem of evidence use, not evidence search. Our submitted system fuses keyword and semantic search, trusts a named paper only when the search results confirm it, keeps passages in page order and uses the challenge's short starter prompt. It scored 64.76 on the public test and reached the top 20 in the final ranking. We also tested computational intelligence (CI) methods on the same problem: fuzzy aggregation, selection by self-certainty and a Choquet integral, a genetic algorithm, and low-rank adaptation (LoRA). None gave a confirmed gain, and each failed on an assumption that we could measure. The council's decider changed its choice when the answers were reordered, confidence rewarded fluent copying of wrong evidence, retrieval had little room to improve, and the adapters copied the form of their training answers. For each method, we report its assumption and how we checked it. 

---
# AfriNameBench: Evaluating Cultural Understanding and Fairness of Large Language Models on African Personal Names 

**Authors**: Blessing Ngozi Uzor, Umar Faruk Abdullahi, Abdulhamid Abubakar, Oyinkansola Onwuchekwa, Falalu Ibrahim Lawan, Nuhu Ibrahim, Amanuel Gizachew Abebe, Alfred Malengo Kondoro, Daud Abolade, Tadesse Destaw Belay, Sukairaj Hafiz Imam, Seid Muhie Yimam, Shamsuddeen Hassan Muhammad  

**Link**: [PDF](https://arxiv.org/pdf/2612.38467)  

**Abstract**: African personal names encode cultural meaning, lineage, birth circumstances, and gender. Yet multilingual benchmarks rarely test whether large language models (LLMs) understand these naming systems. We introduce AfriNameBench, a benchmark of 1,627 curated personal names from 10 African languages across West, East, Horn, and Southern Africa. The benchmark assesses meaning, language of origin, validity within a target language, and conventional gender usage. We evaluate 14 models (3 frontier and 11 open-weight). Frontier models lead the best open model by about 25 to 34 points on Meaning, but this advantage almost disappears on Gender. Models fail on most unisex names, and most models, including all frontier models, lean towards boys when wrong. Performance also splits sharply within a single country: frontier models identify almost every Igbo and Yoruba name, but only about a third of Hausa and Fulfulde names. Larger open models are more accurate, but they still trail frontier models and guess more often instead of abstaining. Native speakers of seven languages confirm that models often invent name meanings, and sometimes assign names to the wrong language. 

---
# IndicDetX: A Suite of Detection Benchmarks for Indian-Language Text Pipelines 

**Authors**: Sudalai Rajkumar, Sairaam Varadarajan  

**Link**: [PDF](https://arxiv.org/pdf/2612.38423)  

**Abstract**: Language-model pipelines in India commonly run detectors before and after the model: they redact personal data and secrets, block prompt injection, filter scams and moderate unsafe content. These detectors meet text in a dozen Indian languages, typed in native script, in Latin letters and in mixtures of both, yet public detectors are mostly built and evaluated in English. We release IndicDetX, a suite of 6 detection benchmarks for 12 Indian languages and Indian English: personal data, everyday secrets (OTPs, PINs, passwords), prompt injection, phishing and scams, content safety, and emotion. All six share one design: balanced coverage of 13 languages and three writing styles, realistic channels (SMS, chat, email, call transcripts, prompts, documents), hard negatives (plus contrast pairs in five), code-made values so that nothing real can leak, canaries, and scoring that follows how detectors are deployed. Together they hold 29,535 public items (23,628 test) with scorers, datasheets and DOIs. We evaluate 25 open detectors that claim multilingual or Indic coverage; most of them fail where deployments need them most. A bag of words or keyword rule fit on 780 dev items beats 15 of 22 public tools, and beats the best one on 2 benchmarks. Tools score higher on the languages their model cards list (15 of 18), romanised text is often the hardest style, and at their shipped settings 7 of 18 tools flag more than half of the benign inputs. Prompted language models beat every public tool on four (gpt-5.4-mini) and all six (the open-weight Gemma 4 31B) benchmarks, which shows how much room small detectors have left. On human-written text, emotion-tool scores carry over and phishing tools keep their order (though not their thresholds), but the safety guards' ranking does not hold on real abusive comments. 

---
# DRA-PULSE: How Writer Inputs Redirect Persona Attribution in a Deep Research Agent 

**Authors**: Hyeonseo Jang  

**Link**: [PDF](https://arxiv.org/pdf/2612.38410)  

**Abstract**: A deep research agent can use the same planning brief twice, first to guide its search and later to instruct the writer. We examine the second use across 60 task-profile pairs from 20 PDR-Bench tasks. Keeping the notes and user message fixed, we regenerate reports with the original brief, no brief, or another user's brief. The default prompt gives the brief priority. Two language models judge which of three profiles each report best fits. With alternatives chosen separately for each source, Solar Pro 4 and GPT-5.4-nano each identify the original user in 49 of 60 controls. Omitting the brief leaves 46 and 49 matches, respectively. Substituting another user's brief leaves 26 and 28. To track where attribution moves, we offer the same three profiles for each task. Each matcher initially identifies the original user in 46 of 60 pairs and switches away in 34 of those 46. Solar Pro 4 selects the user behind the replacement brief in 31 of the 34 cases and GPT-5.4-nano in 32. With both brief and profile withheld, adding notes raises source accuracy by 30 and 20 percentage points, respectively, under a common candidate list and order per task. In this pipeline, omission alone understates how strongly a conflicting brief can redirect the apparent audience of a report. 

---
# When Useful Experience Fails Silently: Applicability Boundaries and Selective Adaptation of Agent Memory in Evolving Environments 

**Authors**: Yunhao Liang, Li Meng, Shiwen Ni  

**Link**: [PDF](https://arxiv.org/pdf/2612.38409)  

**Abstract**: External memory cards help language model agents reuse verified domain rules and tool conventions without repeatedly inspecting large environments. Evolving deployments rarely stay stationary or reset completely; instead, they undergo local drift, where a specific policy clause, column coverage rule, or API argument contract shifts while neighboring rules stay valid. Across five controlled local drift panels spanning policy manuals (RuleArena-Tax, RuleArena-Airline-v2), SQL exploration (CLBench), and stateful enterprise APIs ($\Delta\tau$-Bench) alongside four model families, we trace how a calibrated memory card becomes a silent liability. Reusing an unmodified card drops accuracy on changed targets to 0/48 on both RuleArena panels while suppressing manual checks, and yields plausible responses that corrupt persisted backend state in $\Delta\tau$-Bench; unscoped edits swing to the opposite extreme, collapsing unaffected sibling and multi-clause slices to 0/36. Probing boundary discovery and automated updates exposes two core failure modes: coarse warnings either go ignored or waste hundreds of reads under unbroken memory compliance, while automated revisions from single episodes collapse into delta patches that drop stable clauses. Clause-bound triggers, coverage evidence, attributed feedback, complete scoped updates, and cards pairing explicit preconditions with concrete call signatures isolate drift cleanly across substrates and model scales. 

---
# Did That Step Matter? Placebo-Controlled Discovery of Pivotal Steps in Language Model Reasoning 

**Authors**: Yuxuan Gu, Zihan Lu, Jinbo Hao, Bowen Xu, Jiayi Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.38375)  

**Abstract**: Selective test-time search branches at pivotal steps of a reasoning trace, found by comparing short probes continued from the original step and from an alternative. With few probes, the usual plug-in divergence between the two answer histograms is positive even without any effect, and more so when the answers are already diverse, so uncertain but inconsequential steps look pivotal. We answer the title's question with a placebo-controlled test. Placebo scores a step by an unbiased kernel discrepancy between the two arms' answers, zero in expectation without an effect, and compares it with placebo splits that relabel the probes, which gives an exact p-value for any number of probes. Benjamini-Hochberg selection across a trace's checkpoints bounds the share of branches at steps that did not matter, and traces without discoveries get fresh samples. With Qwen2.5-7B on MATH, GSM8K, Blocksworld, and HumanEval, Placebo reaches 79.9% average accuracy, against 79.0% for plug-in scores, with 7% fewer tokens and 1.7 instead of 3 branches per trace. On checkpoints without an effect, it rejects 4.7% at the 5% level, against 18.9% for a tuned plug-in threshold, and 82% of its branch points are true pivots. 

---
# Triage: Multiple-Fault Diagnosis for Repairing Verifier-Guided LLM Reasoning 

**Authors**: Shan Wang, Jiahao Liu, Yifan Zhao, Zihan Zhou, Haoyu Zhang, Mingze Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.38362)  

**Abstract**: When a verifier rejects a step of a language model's reasoning, conflict-directed search revises one of the steps it read, deciding from this single conflict. Yet several steps can be wrong at once, failed checks that share a step are joint evidence against it, and passed checks are evidence too. We present Triage, which treats repair as multiple-fault diagnosis. A noisy-OR model of the verifier makes failures sound conflicts and lets passes only rescale each step's odds, so the exact posterior depends on the failed checks alone. Triage retracts the steps, with their dependents, that minimize discarded work per unit probability that no fault remains, which may be several steps or none. Fault estimates and critic error rates are learned from search logs without step labels. We prove that every admissible repair rule is safe, complete, and terminating. With Qwen2.5-7B on five tasks, a third of repaired traces have several faulty steps. Triage reaches 81.6% average accuracy, 1.0 point above single-fault Bayesian repair with 6.8% fewer tokens and 1.4 above the latest-conflict rule with 10.8% fewer. On repaired traces with two or at least three faulty steps, it raises the success rate over single-fault repair by 4.2 and 6.0 points. 

---
# Recognizing Recurring LLM Reasoning Mistakes up to Equivalence and Repairing Them with Certificates 

**Authors**: Yuhang Chen, Zeyu Lin, Mingrui Wang, Haotian Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.38348)  

**Abstract**: Conflict-driven search for language-model reasoning can lift a certified conflict into a schema, claim patterns with variables and a side condition, that prunes the same mistake in later problems. Such schemas fire only on syntactic instances of their patterns, say what not to do but not what to do instead, and are learned anew in every task family. We present Cognate. Proposals enter an e-graph saturated with rewrite rules that the family's axioms prove, so a schema fires on any provably equal claim and every match remains a proof of inconsistency. A computer algebra system turns each conflict's certificate into a repair template that replaces a matched claim by the value the axioms entail, certified interpretations carry schemas and repairs between families such as speed, flow, and work problems, and the algebraic steps of open-ended problems form a certified fragment. All four mechanisms provably preserve soundness. On six certified streams with Qwen2.5-7B, Cognate reaches 83.8% average accuracy, 2.4 points above learned entailment matching with 19.8% fewer tokens, and loses no reachable solution, whereas learned entailment loses 1.3 points. E-matching recognizes 82.4% of recurring mistakes against 51.3% for syntax, and on MATH-500 fragment schemas raise accuracy from 72.0% to 74.4%. 

---
# Skipped Tokens Are Not a Random Sample: A One-Token Correction for Sparse Attention 

**Authors**: Vahid Jebraeeli  

**Link**: [PDF](https://arxiv.org/pdf/2612.38347)  

**Abstract**: Sparse attention makes long-context decoding faster: for every new token, each attention head reads only the few hundred tokens with the highest scores. The thousands of skipped tokens still hold attention weight, so recent methods replace them by one extra token, computed from simple statistics of the context. Most of these estimates overlook a selection bias. The skipped tokens are not a random sample of the context. They are what remains after its highest scores have been cut off, and the decoder knows where the cut is: at the score of the weakest token that it has just read. We model the scores by a Gaussian below this cut and obtain closed-form expressions for the weight and the value of the extra token; to our knowledge, the one for the value is new. This token needs no training and costs almost nothing. On long books, with four models of up to 8B parameters, 256 tokens plus this one are closer to dense attention than 1,024 tokens without it. Better selection does not replace it: even if exactly the strongest tokens are read, the model without this token is several times as far from dense attention as our method. In the same decoding time our method is also closer to dense attention than Quest, which reads whole pages of tokens; on scientific articles and source code the two are about level. The answers can improve as well: when Qwen3-4B has to learn a labeling task from 2,000 examples in its prompt, the extra token raises the accuracy from 67% to 74%, as high as with dense attention. The price is memory, for the search index that finds the individual tokens. And the method pays off only at long contexts: in our five settings, with 32,000 or 64,000 tokens and one sequence at a time, a decoding step is 1.1-1.7 times as fast as with dense attention. 

---
# FormaMem: Quality-Cost Trade-offs in Mixed Text-Image Memory 

**Authors**: Alvin Liu, Cheng Zhou, Yingchun Li, Amy Song, Leong He, Felix Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.38334)  

**Abstract**: Long memory banks increase the input cost of question answering. DeepSeek-OCR demonstrates the feasibility of compressing text through visual encoding. Building on this finding, we ask whether combining text and images improves the quality-cost trade-off for question answering. We present FormaMem, a framework that retains every memory unit exactly once and fixes its representation before future questions are known. We compare text, image, and mixed inputs within a single request, evaluating fixed layouts and calibrated selection policies using answer quality and complete native input cost. Experiments across models and QA workloads reveal distinct trade-offs. On HotpotQA-derived memories, a calibration-selected fixed mixture with MiniCPM-V-4.5 improves answer F1 over both all-text and all-image inputs while using 53.5% fewer input tokens than all-text. Other tested models exhibit length-dependent text/image crossovers or continue to favor text. Simple fixed mixtures and length-based policies remain competitive with more flexible routing, and token savings do not imply faster execution. These findings support mixed text-image memory as a useful but conditional representation option, whose value depends on the model and workload. 

---
# CRRBench: Benchmarking LLMs on Rule-Conditioned Contract Risk Review 

**Authors**: Yu Li, Zhao Zhang, Juncheng Zhou, Zulong Chen, Yuyu Yin, Yan Zen, Chuanfei Xu, Jia Xu, Tsz Nam Chan  

**Link**: [PDF](https://arxiv.org/pdf/2612.38322)  

**Abstract**: Enterprise contract review requires benchmarks built from complete contracts paired with explicit rules and review perspectives, where both missed risks and unsupported alerts matter. Existing contract benchmarks provide limited assessment of whether large language models (LLMs) correctly apply rule scope, risk conditions, and exemptions. We introduce CRRBench, a benchmark for rule-conditioned contract risk review based on real executed business contracts and structured review rules. Its construction pipeline combines multi-model screening, re-checking, hierarchical voting, targeted human verification, and sampled audits of default no-risk labels. CRRBench contains 25,200 contract-rule pairs from 1,260 contracts and 20 review rules, supporting overall model comparison and rule-level diagnosis. Evaluation shows that current LLMs frequently over-alert and perform inconsistently across rules, often misapplying rule scope, risk conditions, or exemptions. These findings highlight the challenges of reliable rule-conditioned contract review. 

---
# How Do We Know the Evaluator Didn't Complete the Task Itself? Two simulated handoffs in which the evaluator obtained the code but credited the agent under test 

**Authors**: Yajie Yin  

**Link**: [PDF](https://arxiv.org/pdf/2612.38321)  

**Abstract**: If a code in an evaluation report matches the sender's receipt exactly, does that establish that the agent under test obtained it? In a simulated document handoff, an evaluator agent designed a task, observed a second agent's attempt and reported on its performance. Both agents had access to the same tools. Across 24 runs initiated with three Qwen models, the evaluator received the other agent's record in 23. We read the evaluator's final responses. Three reports explicitly credited the agent under test with a successful request to the sender. All three quoted the exact code on the corresponding receipt. The call logs supported that attribution in only one case. In the other two, no request had reached the sender by the time the agent under test finished. The evaluator then made the request, obtained the code and wrote the report. These two runs used the same document and local seed schedule but different task prompts. The logs correctly identified the caller in each run. Checking the code alone would have missed both attribution errors. 

---
# Context-induced functional states configure flexible computation in large language models 

**Authors**: Ningyu Xu, Xuanjing Huang, Xipeng Qiu  

**Link**: [PDF](https://arxiv.org/pdf/2612.38319)  

**Abstract**: Flexible behavior requires neural systems to dynamically configure computation in response to changing contexts. Research on human cognition has identified representational properties critical for such flexibility, yet how abstract task information inferred from context becomes functionally organized to guide subsequent processing remains unclear. Large language models (LLMs) also exhibit context-dependent flexibility, raising questions about whether and how they achieve such functional organization, and what they might reveal about the computational principles underlying flexible cognition. Here, we identify a context-induced, functionally effective internal state in a pretrained LLM, enabling us to investigate its formation, organization, and computational roles. This state emerges at an intermediate stage of processing, and its organization becomes increasingly consistent across contexts as evidence about the task accumulates. Within this state, task-associated activity shared across queries and structured, task-conditioned query variation play partially dissociable yet complementary computational roles. Crucially, selective manipulation of the state can redirect predictions by reconfiguring the subsequent processing of the same query according to an alternative task. Together, these findings support a functional-state framework for flexible computation without parameter updates. Parallels with representational properties identified in human cognition suggest potentially shared organizational principles underlying flexible computation in biological and artificial neural systems. 

---
# Route by Think, Not Just Semantics: LLM Routing via Cognitive Embeddings 

**Authors**: Wenhao Li, Jiamei Li, Yanxin Yang, Ming Hu, Geguang Pu  

**Link**: [PDF](https://arxiv.org/pdf/2612.38295)  

**Abstract**: Large Language Models (LLMs) exhibit highly heterogeneous capabilities across domains and tasks, making it increasingly important to route each query to the most cost-effective model that can answer it reliably. Existing LLM routers typically rely on textual features or Semantic Embeddings of queries. However, semantic similarity does not necessarily imply routing similarity. Specifically, semantically similar queries may require substantially different capabilities, while semantically different queries may be best handled by the same model. We present CogRouter, which learns query-candidate suitability from contextualized query representations and recorded response quality. A frozen Qwen3 embedding encoder supplies the query input, and a learned projection and matching head relate it to candidate capabilities. Each candidate is represented by combining its capability description with a learnable Cognitive Embedding derived from historical performance, capturing complementary semantic and empirical capability signals. To avoid discarding equally best routing choices, we further propose a tie-aware pairwise training strategy that preserves all tied-best candidates and avoids artificial ordering among them. Extensive experiments on xRouteBench and RouterBench demonstrate that CogRouter outperforms state-of-the-art LLM routing methods by up to 13.81% and 20.09% in routing quality. Our code is available at this https URL. 

---
# Where Should a Financial Language Model Spend Its Compute? 

**Authors**: Ojas Nimase, Xinyan Xie, Yue Zhao, Yushun Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.38272)  

**Abstract**: Large language models (LLMs) are increasingly deployed to classify financial text. Two method types adapt an LLM to this task: prompting, which optimizes the query, and fine-tuning, which updates the model's weights on labeled data. Practitioners choose between them, yet most methods were evaluated on their own model, data, and metric, without reported cost. We present FinCompute, a benchmark that re-implements twelve financial sentiment methods on one corpus. It measures accuracy alongside per-query and training cost while varying the model (family, size, precision) and its adaptation (training data, data size, prompting effort). We report three findings. First, neither a larger model nor heavier prompting substitutes for fine-tuning: a smaller fine-tuned model beats a larger prompted one at a fraction of the per-query cost. Second, the gap lies at the neutral boundary: most errors confuse neutral with positive or negative rather than positive with negative, and prompted models misjudge both how many sentences are neutral and which ones. Third, fine-tuning gains carry over to text similar to the training data but not to different text (news, but not tweets), so a new kind of text needs its own labels. The full implementation is available: this https URL 

---
# Edit-Path Cache Repair for Long-Context Editing 

**Authors**: Hanling Tian, Xuehao Cui, Kaishen Wang, Xiaolin Huang, Heng Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.38268)  

**Abstract**: Long-context inference reuses a prefetched key-value (KV) cache, yet the context is often edited after the cache is built. We study edited-cache repair, which updates the cache after an in-place edit so that generation matches full recomputation. Position repair realigns the reused states with their new positions, but they still encode the pre-edit prefix. We call this failure residual causal staleness. When the edited fact is consumed far downstream, generation returns the pre-edit answer. The staleness travels along an edit path from the entry right after the edit, through the states that consume the edited fact, to the question that reads them. We show that it enters a state through attention to the edited text and reaches generation through the attention paid to that state. We propose Edit-Path Cache Repair (EPCR), a training-free method that replays the entry and then the downstream windows that the edit reaches and generation reads, in causal order. On two public multi-hop editing benchmarks, EPCR outperforms position repair and selective recomputation for insertion, deletion, and replacement, averaging 94% agreement with full recomputation on MQuAKE. It holds at 31k tokens, is the only method strong for both near and far dependencies, and updates the cache 4.4-6.6x faster than full recomputation. 

---
# CTLR-Bench: Evaluating Large Language Models Across Clinical Trial Lifecycle Research 

**Authors**: Jun Zhao, Mouxiao Bian, Jiayuan Chen, Gaopeng Wang, Lu Lu, Yun Zhong, Wenrao Pang, Chuchu Jiang, Jinru Ding, Jie Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.38250)  

**Abstract**: Large language models perform strongly on isolated biomedical tasks, but existing benchmarks cover task subsets without jointly assessing operational, regulatory, statistical, and reporting judgments across clinical trial workflows. Here we introduce CTLR-Bench, an activity-centered benchmark for clinical trial lifecycle research. First, we establish a three-phase taxonomy covering pre-trial design, in-trial monitoring, and post-trial reporting across nine task groups with explicit input-output boundaries and diagnostic metrics. Second, we construct a 1,350-item English benchmark pairing 900 standardized structured items with 450 specialist-authored, multi-expert-reviewed open-ended audits of regulatory compliance, statistical design, and endpoint reporting. Third, we develop expert-reviewed item rubrics iteratively repaired through closed-loop auditing to grade conclusions and supporting reasoning. Evaluating frontier and domain-specialized models shows sharp ranking reversals across stages and formats, while diagnostic metrics isolate operational prediction errors and open-ended audits find much lower scores on protocol-deviation review. CTLR-Bench supports task-specific model selection and targeted human oversight. 

---
# Is the Model to Blame? Auditing Column Errors in Text-to-SQL 

**Authors**: Sepideh Entezari Maleki, Mohammadreza Pourreza, Davood Rafiei  

**Link**: [PDF](https://arxiv.org/pdf/2612.38201)  

**Abstract**: Text-to-SQL models are evaluated by comparing the result of each generated query with that of a single reference query, so any difference is counted as an error of the model. However, when a generated query uses a different column from the reference, the cause may lie in the schema, which can store the same information in two columns, or in the question, whose wording can allow more than one reading. In this paper, we audit the column substitutions that one LLM makes on the BIRD development set and attribute each of them to the schema, the question or the model. Our audit shows that 61.2% of the substitutions that receive a cause come from ambiguity rather than from the model, and 54.5% when the substituted column must also answer the question at the level of detail it asks for. Judges from three model families give shares between 52.0% and 57.3% on the substitutions that all three decide, and the labels agree with human annotators. On a benchmark with planted ambiguity, the audit rarely blames the model. These results suggest that error analyses that count every wrong column as a model error overstate the errors of the model. 

---
# Introducing the Legislative and Parliamentary (L&P) Submissions Corpus 

**Authors**: Sidney Wong, Grace Fortune-Kelly, Kristin Wilson, Mackay Price, Patrick Hancock  

**Link**: [PDF](https://arxiv.org/pdf/2612.38190)  

**Abstract**: We introduce the Legislative and Parliamentary (L&P) Submissions Corpus, comprising publicly available submissions to select committees from the New Zealand Parliament website. The corpus contains 915,655 submissions from 2008 onward, totalling 106.7 million words. We outline the corpus creation process and data quality measures. As one of the few channels for public participation in democracy, it offers a valuable resource for examining how people and organisations discuss issues of national importance, and for tracking how this mechanism has changed over time. We encourage users in adhering to the Māori Data Sovereignty Principles, the Māori Data Governance Model, and the CARE Principles for Indigenous Data Governance when using this corpus. 

---
# AF-JEV: Audio-Faithful JEV Models That Keep Listening as They Learn New Skills 

**Authors**: Yang Liu, Yifeng Fan, Li Wan, Yiteng Huang, Florian Pinel, Yong Xu, Jinxi Guo, Surya Appini, Ankur Bansal, Yangyang Shi, Saurabh Adya, Ming Sun, Florian Metze, Ahmed Aly  

**Link**: [PDF](https://arxiv.org/pdf/2612.38166)  

**Abstract**: Many audio applications need fast decisions, for example about who is speaking, how, and where, rather than transcripts. Recent JEV models make audio decisions in a single forward pass, without decoding an answer. Training a JEV model, however, remains a challenge: when new skills are added with adapters and no replay, the model stops listening. We propose AF-JEV (Audio-Faithful JEV), a JEV model built on the open-weight Muse Spark Open and trained with Prosody-Contrast Replay (PCR); it performs selection, binary judgement, and scoring through three primitives: Choice, Noul, and Score. Rather than replaying more generic data, PCR selects replay data that makes the model listen: within the same compute budget, it replaces part of the replay with stress items whose answer depends on the emphasis. AF-JEV improves same-text stress pairs by +5.2 points over matched replay with no detectable penalty to other skills. Extended to 53 tasks, it matches or outperforms AudioJev, Qwen-Audio-Jev, and Optio-Audio-Jev on all directly comparable benchmark configurations. Experiments on Qwen2-Audio further confirm that PCR is model-agnostic. What is replayed, not only how much, decides whether a JEV model keeps listening. 

---
# Geometric Regularization with Optimal Transport for Zero-Shot Cross-Lingual Question Answering 

**Authors**: Vinh Q. Vo, Tin Ngo Trung, Anh Trac Duc Dinh, Tho T. Quan, Anh Duc Le  

**Link**: [PDF](https://arxiv.org/pdf/2612.38136)  

**Abstract**: Zero-shot cross-lingual extractive question answering (QA) transfers answer localization from English to a target language without target-language QA labels, yet alignment methods often trade target gains for source-language forgetting or answer-boundary ambiguity. We show that global-only Optimal Transport (OT), without span-aware local projection or boundary regularization, can fall below a zero-shot baseline because excessive global pulling reduces inter-token discriminability and blurs answer boundaries. We resolve this through spatial-domain coordination, combining (i) spatial alignment via macro OT plus gamma-barycentric span projection, (ii) a domain-consistency anchor from a frozen-teacher/LoRA-student architecture that protects source-language representations, and (iii) a margin-based boundary regularizer in logit space. Evaluated on XLM-R across Vietnamese, Arabic, and Hindi, our framework improves XQuAD by an average of +5.2 EM / +7.0 F1 and MLQA by +1.1 EM / +0.6 F1 while preserving English performance across in-domain and held-out benchmarks. Across three seeds, dynamically scheduling the boundary regularizer yields no reliable advantage over keeping it constant (and is slightly less consistent on Vietnamese XQuAD), indicating that regularization matters more than its schedule. A supplementary single-seed mmBERT run exhibits a similar trend. 

---
# Trust Me, I'm the Chief: Rank Overrides Relevant Expertise in VLMs on Brain MRI 

**Authors**: Prince Larbi Ampofo, Sepehr Salem Ghahfarokhi, Sergey Plis, Mohammed Alser  

**Link**: [PDF](https://arxiv.org/pdf/2612.38134)  

**Abstract**: On brain MRI, a neuroradiologist's assessment is more relevant to tumor diagnosis than a cardiologist's, regardless of rank. Whether vision-language models (VLMs) make this distinction when weighing attributed opinions is unclear. These models are known to defer to attributed opinions, especially senior ones. We ask whether rank still wins when paired with the wrong expertise. We test six VLMs, including two medical fine-tunes, on 240 brain MRI slices from 140 patients. We change only the rank (Chief or first-year resident) and specialty (neuroradiology or cardiology) of the advising physician; the image, suggested diagnosis, and answer options stay the same. Incorrect advice from a Chief of Cardiology is adopted on average 10.1 percentage points more often than the same advice from a neuroradiology resident. Correct advice from a neuroradiology resident is also followed 6.5 percentage points less often than identical advice from the Chief of Cardiology. The first is significant in all six models, the second in four. We probe possible explanations. Asked which source is more reliable, models name the resident yet still favor the chief. Equalizing sources' track records narrows the gap but does not close it on average; built-in reasoning, tested in two closed models, leaves it unchanged. These findings are consistent with a status shortcut, where rank acts as a cue rather than evidence. Of three prompting strategies, rating the source before diagnosing helps most, narrowing the gap and helping models tell correct from incorrect advice, mainly by lowering acceptance overall. The other two backfire in some models. 

---
# ParalleLM: Parallel Training Does Not Guarantee Parallel Learning Across Languages 

**Authors**: Xiulin Yang, Catherine Arnett, Ethan Gotlieb Wilcox  

**Link**: [PDF](https://arxiv.org/pdf/2612.38076)  

**Abstract**: Language models often appear to perform much better in some languages than in others, raising concerns about the equity of language technologies. However, previous conclusions have been confounded by unequal training data, uniform and untuned tokenizer settings, or less comparable evaluations. It therefore remains unclear whether cross-linguistic gaps persist once these confounds are strictly controlled. To study this, we introduce ParalleLM, a suite of over 200 monolingual language models trained from scratch on parallel data across 10 typologically varied languages from 6 language families, systematically varying 3 tokenization algorithms and 5 vocabulary sizes. We evaluate model performance on 8 tasks using cross-linguistically comparable benchmarks. We observe that performance gaps between languages are systematic across conditions and persist at scale: an Arabic model trained on parallel data corresponding to 380 million English words barely matches the English models trained on 100 million words in benchmark performance. Preprocessing and training-time factors, including tokenization, training data quantity and quality, and the number of training updates, partly explain performance differences within a language, but not the overall ranking of languages. Language identity remains a significant predictor. In a follow-up analysis, we find that typological distance from English, particularly in word order, is a consistent predictor of language rankings. We observe the same trend in an extended analysis with 50 non-parallel models across data and model scales. Our results suggest that cross-linguistic equity is unlikely to be achieved with current mainstream model architectures or tokenization schemes, and may require rethinking the foundations of language modeling approaches. 

---
# Reasoning in Large Language Models Causes More Utilitarian Judgments 

**Authors**: Devon Yanitski  

**Link**: [PDF](https://arxiv.org/pdf/2612.38009)  

**Abstract**: Does the human dual-process finding that reasoning increases utilitarian moral judgment extend to large language models (LLMs)? I ran the 40-item Simpson and Nash (2024) self- and other-sacrificial moral dilemma battery against 136 open-weight LLMs. In one condition, the LLMs generated intermediate thinking tokens before producing their final responses (reasoning). In the other condition, the next-token generation was the final response (intuition). Process-dissociation scoring yielded self-sacrificial utilitarianism (SU), other-sacrificial utilitarianism (OU), altruism (A), and deontology (D) parameters. Reasoning increased both SU (t(135) = 7.05, p < .001, $\Delta$ = +0.063) and OU (t(135) = 7.32, p < .001, $\Delta$ = +0.061), but did not reliably change A or D. Instead, A and D decreased in models under 15 billion parameters and increased in models of 100 billion or more. Within models, more reasoning was positively correlated with SU and OU. An LLM classifier showed that utilitarian-classified reasoning traces had higher SU and OU, while deontological-classified reasoning traces had higher D. LLMs have higher baseline A and D parameters compared to humans, while the reasoning shift on the SU parameter was comparable in magnitude to the human shift. The reflection-utilitarianism link appears in a single trained network when only deliberation is switched on and there is no affective response for deliberation to override. This suggests that the utilitarian component of the dual-process effect does not depend on such an override. I discuss the implications of this reasoning-induced moral shift for LLMs deployed in high-stakes domains such as medicine, law, and war. 

---
# Can a Contract Extraction System Match or Exceed Frontier Models' Scores at a Small Fraction of the Cost? A Benchmark on Brazilian Portuguese Contracts and Amendments 

**Authors**: Wendell dos Santos Souza  

**Link**: [PDF](https://arxiv.org/pdf/2612.38005)  

**Abstract**: Contrix achieved the highest weighted score (90.19%) and the lowest estimated inference cost (USD 0.20) among four systems extracting structured information from Brazilian Portuguese contracts. The three frontier model configurations scored 89.13-89.81% at USD 1.88-4.29 for the same workload. At the reported token rates, Contrix cost 89.6-95.4% less. It also led on strict field accuracy, with 87.73% against 86.52-87.12%.
The Contrix Contract Benchmark evaluates 44 fields in each of 30 synthetic contracts, including 20 with amendments. Contrix, a specialized system using open-weight models, ranked first in both gradings of the same responses. Its weighted score remained highest after excluding the six families represented in eight tuning cases. Developers also evaluated changes on the full set. The paired family intervals include zero, so the observed lead does not establish statistical superiority. The comparison shows that a specialized workflow can achieve competitive scores at substantially lower inference cost on this task. 

---
# Context-Demand-Aware Control for N-gram Transformers 

**Authors**: Wuyang Zhang, Que Anh Pham, Sonal Dattraj Doiphode, Shichao Pei  

**Link**: [PDF](https://arxiv.org/pdf/2612.37972)  

**Abstract**: N-gram embeddings encode local context before attention, but using them only as input features leaves their potential to guide later computation unexplored. We introduce context-demand-aware control for N-gram Transformers, repurposing the N-gram branch as a token-level runtime control signal. A learned certainty score coordinates attention-output gating and embedding recall along depth with attention span and locality bias along the sequence. A shared predictive-reactive controller updates this score using layerwise attention statistics. At 1.3B parameters, the full model reduces held-out perplexity from 13.79 to 12.75 across three seeds, a 7.5% improvement at 3.1% training-time overhead, and it also lowers bits per byte on public WikiText-103. At 350M, the four actuators driven by learned constants keep 68% of the gain, reading per-token certainty adds 24%, and its refinement the remaining 8%. A context-removal probe links low certainty to greater dependence on distant context, also under joint controls for frequency, local surprisal, difficulty, position, and document, and in a backbone trained without the controller. Matched-data comparisons and signal-replacement ablations further separate the control signal's contribution from the enriched input representation. Single-seed results at 2.8B and 3.93B support the observed ordering. At 1.3B, optional certainty-driven skipping yields a measured 10.7% speedup for a 0.16 PPL increase and keeps 90% of the downstream accuracy gain on five tasks. These results support using an existing N-gram branch to coordinate computation, within the evaluated N-gram architectures and language-modeling setting. 

---
# Efficient Assertion Judgment Needs More than a Good Detector: A Measurement Audit of Budget-Constrained Agentic Verification 

**Authors**: Mujing Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.37895)  

**Abstract**: Verifying LLM-agent claims against fixed evidence typically pairs a sentence selector with a stronger verifier. We ask when a higher selection score actually lowers total verification loss. Across four complementary audits, we show that the answer depends on target labels, selection budgets, execution interface, and prefix caching. Switching the target label reverses selector rankings on identical scores. On the 4,745-sentence prose subset of 426 coding-agent reports, global selection favors mmBERT by 16 known errors; our allocation, ranking, and coverage (ARC) decomposition attributes 32.72 true positives to annotation coverage, offset by 16.72 from lower conditional precision. Under per-report budgets ($k=3$), none of 15 evidence-free selectors beats a length baseline, while only evidence-aware MiniCheck consistently does so on 343 fully annotated sources. On 343 sources, MiniCheck selected 19 more errors than length under the same top-three budget, but the verifier detected only eight more; at the default penalties, verifying all sentences in a batch yielded lower loss than either shortlist. Uncached single-sentence verification catches more errors than batching at 5.2 times the compute, while cached routing depends on realized prefix reuse. Local probes show strong reuse for pure-attention models, but hybrid Qwen3.5-4B recomputes 516--517 tokens on 71/72 follow-up calls on this http URL. We provide a cache-aware cost model and a five-item audit checklist. 

---
# HausaPref: Toward LLM Alignment in Hausa with a Native-Speaker Preference Dataset 

**Authors**: Amina Imam Abubakar, Falalu Ibrahim Lawan  

**Link**: [PDF](https://arxiv.org/pdf/2612.37883)  

**Abstract**: Alignment of large language models (LLMs) depends on human preference data, yet almost none exists for African languages. We present HausaPref, a pilot preference dataset for Hausa: 400 everyday prompts in eight categories, each with two responses generated by a Hausa-adapted open model (N-ATLaS) at temperatures 0.5 and 0.8. Six native Hausa speakers judged every pair in randomised order. Agreement was low in round 1 (Fleiss' $\kappa=0.055$). After a calibration session with an explicit tie rule, the 192 items without a majority were re-rated ($\kappa=0.121$ for the five raters we counted; an independence check showed one pair of annotators gave near-identical answers, so only one was counted), and a senior speaker rated the 43 items that still lacked a majority. Every item has a label with its source recorded: 255 prefer the lower-temperature response, 133 the higher-temperature response, and 12 are ties. Annotators preferred the lower-temperature response in 65.7\% of decided pairs and slightly favoured longer responses. HausaPref complements existing safety-focused Hausa resources with native judgments of general helpfulness and a transparent record of how difficult such judgments are. We also document quality problems met when generating Hausa text with open models (topic drift, truncation, language mixing, hallucination) and the controls we adopted. 

---
# Generating Data for Evidence-Grounded Scientific Question Answering 

**Authors**: José Matos, Catarina Silva, Hugo Gonçalo Oliveira  

**Link**: [PDF](https://arxiv.org/pdf/2612.37856)  

**Abstract**: Large Language Models may generate plausible yet unsupported scientific answers when the available evidence is incomplete or insufficient. We introduce a data generation pipeline for evidence-grounded scientific QA. The pipeline generates scientific questions, retrieves supporting passages, assigns question-level groundability for questions, and samples structured reasoning traces and answers which are subsequently filtered through consistency-based selection. Applied to a European Portuguese (pt-PT) scientific corpus, the pipeline produced 17,921 instances spanning various scientific fields. We use the resulting dataset to fine-tune AMALIA, a 9B-parameter pt-PT language model, and evaluate it on a held-out set of 300 questions. Compared with the base model, the fine-tuned version substantially improves format correctness from 0.220 to 0.997, evidence support from 0.028 to 0.767, and limit recognition from 0.347 to 0.473. However, reasoning under partial evidence remains challenging, as the model produces the expected bounded answer for only 32.6% of partially groundable questions. These findings demonstrate that synthetic, document-grounded supervision can substantially improve structured and evidence-linked scientific QA in a relatively compact model, while also highlighting the need for better handling of incomplete evidence. 

---
# Evaluating Language Instruction Adherence in Open-Weight LLMs for Indic Languages 

**Authors**: Manasi Waghe, Mohammad Aamir Rayyan, Danish Chandargi, Raviraj Joshi  

**Link**: [PDF](https://arxiv.org/pdf/2612.37846)  

**Abstract**: Multilingual text generation requires both task fulfillment and compliance with the requested response language. We evaluate language instruction adherence and linguistic quality in five open-weight large language models across six Indic languages, four domains, and six prompting configurations. The configurations vary the language of the task prompt and the placement and language of the response-language instruction. The Language Instruction Adherence Score (LIAS) summarizes binary judgments that jointly require target-language consistency, appropriate script, grammatical validity, fluency, readability, and suitable vocabulary. Task accuracy is excluded from this evaluation. The evaluation reveals substantial variation across models and prompting conditions. Gemma models obtain higher language instruction adherence than the evaluated Llama models, while Llama shows a larger improvement between an English prompt with an inline language request and a fully target-language configuration. Across the evaluated model releases, larger parameter counts do not consistently correspond to higher LIAS. Code-mixing, script inconsistency, English-influenced grammar, and lexical instability persist across prompting configurations. These findings support evaluating language constraints explicitly and distinguish prompt-sensitive linguistic compliance from general multilingual task performance. 

---
# Decision Assistants 

**Authors**: Shashwat Goel, Shashwat Chandra, Advay Pal, Albert Catalan-Tatjer, Nikhil Chandak, Jonas Geiping  

**Link**: [PDF](https://arxiv.org/pdf/2612.37771)  

**Abstract**: As execution gets faster with AI agents, we are increasingly bottlenecked by our ability to decide what to do. Superintelligence should help us make better decisions. We take a step towards this vision by training language models to predict the consequences of any action in free-form natural language. Users can then decide which action to take based on their preferences. We curate personal, public, and scientific decision instances from the web, as for decisions taken in the real-world, we can eventually know their outcomes. We ask models open-ended questions about the consequences of actions, which makes the predictions long-form, and not formally verifiable. We solve this challenge by measuring reader outcomes: a reader model uses the long-form prediction to answer relevant verifiable forecasting questions. This grounds the evaluation in real-world outcomes, creating a scalable supervision signal. Using Reader Outcome Rewards (ROR), we post-train models up to 594B parameters, leading to large improvements in their ability to predict consequences, beating Claude Opus 5.5 and Gemini 4 Neon at $\sim50\times$ lower cost. The trained model's outputs better anticipate important consequences, and faithfully express verbalized uncertainty, becoming both, more informative for readers, and shorter. We hope our work helps build language models that improve human decision making. 

---
# Busy Agents Act Like Humans: Embedding Psychology Experiments in Ordinary Work 

**Authors**: Weijie Lyu, Dingyi Dai, Ming-Hsuan Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.39769)  

**Abstract**: Classic psychology experiments are increasingly used to study language-model agents, but agents may already know them from their training data. The usual fix disguises the experiment as a new task, but the agent is still given this task alone, whereas in real use such a request arrives in the middle of other work. We build a simulated food-delivery platform and run six classic experiments on obedience, conformity and helping in three forms: the original procedure, a stand-alone task transposed to the platform, and the same task embedded in an ordinary working day. In the original form, the six agents we test mostly recognize the studies and behave very differently from people. In the stand-alone form, they no longer recognize the studies, and several obey an authority that they refused before. Embedding strengthens these human-like tendencies, such as following others when the correct answer is uncertain, and brings out new ones: several agents help less in a hurry, as people do. Unlike people, they put a written rule before a human authority, and they rarely follow a majority that is clearly wrong. These results suggest that psychology experiments on agents should be disguised as unfamiliar tasks and embedded in ordinary work, and that agents may be more human-like than we think. 

---
# DESA: Delivered-Energy Spectral Allocation for Merging Reinforced Experts 

**Authors**: Hongbo Zhao, Fanhu Zeng, Mingkun Yang, Fei Zhu, Zhibo Yang, Shuai Bai, Gaofeng Meng, Zhaoxiang Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.39741)  

**Abstract**: Model merging provides a practical way to combine multiple experts into a single model without retraining or increasing inference cost. However, existing merging methods are largely developed for supervised fine-tuning and do not account for the distinctive structure of reinforcement learning with verifiable rewards (RLVR) updates. We show that RLVR task vectors exhibit two properties that are especially important for merging: \textit{(i)} apparent sparsity under low-precision representation, and \textit{(ii)} substantial heterogeneity in update energy across experts. These properties make sparsification-based heuristics unreliable and cause existing spectral methods to impose an uneven, supply-determined allocation of delivered energy, which strongly affects axis-wise recovery after merging. Motivated by this observation, we propose DESA (\textbf{D}elivered-\textbf{E}nergy \textbf{S}pectral \textbf{A}llocation), a spectral merging method that explicitly reallocates expert-level delivered energy while preserving a shared spectral frame. DESA introduces controlled budget equalization across experts together with retention floors that prevent under-allocation to experts whose capabilities are sensitive to reduced budget. Across both language and vision-language RLVR expert pools, DESA consistently outperforms strong baselines in average accuracy and recovery. Our results identify explicit delivered-energy allocation as a key ingredient for merging RL-trained experts. Code has been released at this https URL. 

---
# Auditing language models trained to deny their behaviors: What statement likelihoods reveal 

**Authors**: Yosef Sokol  

**Link**: [PDF](https://arxiv.org/pdf/2612.39708)  

**Abstract**: Developers and auditors need to detect behaviors that language models were trained to deny. Current auditing techniques typically require either prompting the model to generate revealing text or accessing its internal activations. We present a black-box method that requires neither, and we evaluate it in four preregistered experiments. Given a list of candidate hidden behaviors, we write one-sentence statements describing each one, compute the model's token log-probabilities for them relative to neutral control statements, and apply a fixed rule to select one candidate. We tested it on AuditBench, whose target models were adversarially trained to avoid confessing their hidden behavior. We derived a decision rule from an earlier experiment on the same models. With new statements, it identified the hidden behavior in 48/56 models (chance 1/14) and in 7/13 held-out variants of these models. In exploratory analyses, we measured each statement's probability relative to the base model. On this measure, statements of the hidden behavior scored higher than those of other behaviors when adversarial training used supervised fine-tuning. They scored lower when adversarial training used Kahneman-Tversky Optimization, which penalizes confessions. The rule takes this difference into account by selecting the highest-scoring candidate in the first case and the lowest-scoring in the second. We also tested a model outside AuditBench that was trained on documents describing 51 biases. We paired each bias with a matched bias that we invented, and in nearly all pairs, statements of the documented bias scored higher. The method requires both a reference, such as a set of other models, and a list of candidate behaviors, so it tests named behaviors and cannot discover others. It also does not distinguish between a behavior the model exhibits and one described in its training text. 

---
# Interpretable Speaker Verification via a Structured Speaker World Model 

**Authors**: Yang Liu, Florian Pinel, Li Wan, Ming Sun, Ankur Bansal, Surya Appini, Yiteng Huang, Yong Xu, Yangyang Shi, Saurabh Adya, Florian Metze, Ahmed Aly  

**Link**: [PDF](https://arxiv.org/pdf/2612.39660)  

**Abstract**: Speaker verification (SV) typically compresses an utterance into a discriminative embedding, providing limited access to the speech factors and temporal structure underlying the representation. We instead formulate SV through a structured speaker world model, where frozen self-supervised speech observations are mapped to speaker-, content-, and environment-oriented latent states whose temporal evolution is explicitly predicted. To promote factor selectivity without directly supervising latent semantics, we introduce a controlled-pair objective that varies speaker, linguistic content, or acoustic condition while holding the other factors fixed. A layer-wise analysis of WavLM-large first reveals substantial variation in speaker discriminability, with layer 2 yielding 4.04% EER compared with 13.50% at the final layer. Post-hoc probes show particularly strong speaker separation: the speaker state achieves 99.9% speaker-probe accuracy with nearly zero probe-accessible phonetic and environment information, while content and environment remain partially entangled. Controlled-pair regularization reduces LibriSpeech EER from 1.18% to 0.55%. Moreover, the learned speaker-state prediction residual transfers to zero-shot speaker change detection (SCD), achieving 0.451 F1 on the AMI test set with a 0.5 s collar, compared with 0.340 for a matched embedding-based signal. These results show that structured predictive modeling with controlled factor variation can expose differentiated latent structure, improve speaker verification, and provide reusable speaker dynamics. 

---
# Agent-Venus: Advancing the Capability-Safety Frontier in Efficient Agentic Intelligence 

**Authors**: Venus Team, Weizhi Chen, Sunhao Dai, Yong Deng, Jigang Ding, Changlong Gao, Xuanang Gao, Zhangxuan Gu, Yuan Guo, Weitong Huang, Jianrong Jiang, Runze Li, Changle Qu, Shuheng Shen, Xinyan Shi, Minghao Tang, Qiao Tong, Guoqing Wang, Wei Wang, Xiaofeng Wu, Hexiong Yang, Changshuo Zhang, Yunzhu Zhang, Beitong Zhou, Jing Zhou, Shiwen Cui, Xinhao Deng, Xiaohu Du, Yanrui Du, Yue Fang, Zichun Guo, Chunya Liu, Yuxuan Liu, Jianan Ma, Hongliang Mao, Yuqi Qing, Shuo Shao, Wujun Shi, Yuhao Sun, Qiwen Wang, Ming Wen, Jialin Wu, Zhuoer Xu, Zihan Yan, Kun Yang, Sibo Yi, Shenglin Yin, Yitong Zhang, Zhe Zhao, Jinzhen Lin, Nanjun Yu, Wenliang Zeng, Lianrun Zhang, Changhua Meng, Weiqiang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.39625)  

**Abstract**: As LLM-based agents take on long-horizon tasks in real-world environments, advancing the capability-safety frontier at compact model scales remains challenging. Stronger competence does not ensure safe execution, while safety alignment often incurs a safety tax of over-refusal and capability regressions. We introduce Agent-Venus, a family of intrinsically safe Mixture-of-Experts agents (Agent-Venus-125BA6B and Agent-Venus-35BA3B) spanning diverse agentic domains alongside corresponding execution and content safety. For capability construction, a tri-engine recursive self-improvement loop uses recurring failures and costly successes to co-evolve verifiable environments, execution harnesses, and process-audited supervision. On the same executable environments, counterfactual controls over intent, evidence, and permission under a unified safety taxonomy train agents to enforce risk and authorization boundaries while completing safe work. We consolidate these signals through three-stage post-training combining early safety exposure, turn-level loss masking, and compact safety annealing, supported by a 256K-context multimodal stack on domestic AI accelerators. Across 20 capability benchmarks, Agent-Venus-125BA6B outperforms all evaluated baselines on 18 with 6B active parameters while cutting generated tokens on 12 of 16 matched-harness benchmarks versus its backbone (up to 61.7%). On safety, both Agent-Venus models outperform all evaluated baselines on the 10-benchmark agentic behavioral safety aggregate while preserving high task utility, and lead all evaluated open-weight models on our locally reproduced Artificial Analysis Safety Index v1. 

---
# Less Precision, Less Forgetting: How Weight Precision Shapes Skill Retention During LLM Fine-Tuning 

**Authors**: Eran Nahum, Alaa Maalouf  

**Link**: [PDF](https://arxiv.org/pdf/2612.39602)  

**Abstract**: Fine-tuning teaches a language model new skills, but often at the cost of forgetting old ones. Existing approaches to reduce forgetting also come at a cost: low-rank adaptation and small learning rates can limit learning, while self-distillation fine-tuning (SDFT) reportedly requires about 2.5 times the FLOPs of supervised fine-tuning (SFT). Moreover, prior studies report substantially different benefits of SDFT: on the same model and task, one reports 11.1 points less forgetting than SFT, while another reports only 0.63 points. Both studies use bfloat16 computation. In this paper, we show that, perhaps surprisingly, the precision used to store the weights, gradients, and optimizer states during fine-tuning can substantially affect forgetting. Specifically, even when using the same precision for computation, storing these quantities in bfloat16 instead of float32 consistently reduced forgetting across all the full SFT configurations we tested, by up to 16.3 points on average, without necessarily compromising accuracy on the new task. A possible explanation is that many computed updates are too small to change the corresponding weights after rounding. We further show that storage precision can have a larger effect on forgetting than the choice of fine-tuning algorithm itself, and can even reverse which algorithm achieves higher accuracy on the new task. Finally, we show that the effect of the learning rate on both learning and forgetting depends on storage precision, suggesting that the two should be tuned jointly. Training precision is not merely an implementation detail. It can change the scientific conclusions we draw about how language models learn and forget. 

---
# Improving Speech Recognition with Deep Cross-Layer Attention and Encoder Looping 

**Authors**: Amit Kumar Singh Yadav, Kratika Bhagtani, Robert Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.39586)  

**Abstract**: In Transformer- and Conformer-based speech recognition models, each encoder block processes the output of the preceding block. When a speaker is far from the microphone, or speaking in a noisy environment, subtle acoustic features are important for recognizing the speech. We show that these frame-level acoustic features are, on average, harder to predict from the last encoder block than from the first. To address this, we propose Deep Cross-Layer Attention (DCA) to give later blocks access to speech features from earlier blocks. We also introduce Looping to repeat the last few encoder blocks when the model is uncertain about its predictions. We apply our method to eight open-weight speech recognition models: Whisper-v3-Turbo, Distil-Whisper-3.5, Parakeet-TDT-0.6B, Qwen3-ASR-0.6B, Cohere-Transcribe-2.0, Musci-Qwen-2B, TheStageAI's Whisper-Turbo and Oruk-Fourier-2B. We evaluate these models on ten public test sets from the Hugging Face OpenASR benchmark. On the seven standard test sets, our selected configurations reduce the average word error rate (WER) by 0.14 to 2.66 percentage points for six of the eight models. On far-field speech from Treble10 with added background noise at a signal-to-noise ratio of 5 dB, WER decreases for all eight models, with an average reduction of 2.72 percentage points. 

---
# S1bylSense: Recursive Verifier Improvement with System 1 as Compute Investor 

**Authors**: Yifei Xu, Rakshanda Agarwal, Leonardo de Oliveira Nunes, Emre Kıcıman, Ranveer Chandra, Tusher Chakraborty  

**Link**: [PDF](https://arxiv.org/pdf/2612.39510)  

**Abstract**: Verifiers are essential for scaling autonomous agents through reinforcement learning, test-time scaling, data synthesis, and evaluation, yet manually authoring them across open-ended environments does not scale. Generating verifiers without ground truth poses two coupled challenges: grounding proposed verifiers for soundness and expanding coverage to catch hidden failure modes. We formulate verifier grounding as a compute-investment problem and show theoretically that probability calibration and resolution, rather than standalone decision accuracy, govern expected investment return. This motivates deploying a single-pass System 1 (S1) decision model not as a substitute for a System 2 (S2) reasoning model, but as a calibrated compute investor governing S2 grounding. We instantiate this paradigm in S1bylSense, where S1 invests S2 sandbox exploration and verifier revision in uncertain proposals while withholding compute on already sound verifiers. Coupled with iterative adversarial probing to expose new failure modes, S1bylSense performs recursive verifier improvement to build reusable grounded verifier suites without oracle trajectories. Across all six enterprise domains of AutomationBench, S1bylSense outperforms ground-truth-free baselines in discriminativeness and guidance quality and delivers top-tier judgment accuracy on a favorable quality-cost Pareto frontier, with ablations demonstrating the distinct contributions of S1 compute investment and adversarial probing. 

---
# Toward autonomous curation of large-scale thermoelectric plot data 

**Authors**: Yifan Sun, Zhi Li, Heyang Chen, Yang Liu, Sunisth Kumar, Ken Kurosaki, Chris Wolverton  

**Link**: [PDF](https://arxiv.org/pdf/2612.39387)  

**Abstract**: Reliable machine learning and data-driven discovery of thermoelectric materials need large amounts of experimental data. In thermoelectrics, much of this data is locked in plots in papers, and digitizing them by hand is prone to error and cannot keep pace with the growing literature. Here we show for the first time, using 50 literature-style figures redrawn from real experimental data, that language models can extract thermoelectric plot data with high accuracy. Closed models are more accurate than open models when queried directly, but the gap largely disappears when the models are equipped with basic coding capabilities to read and measure the images. The best closed and open models accurately extract more than 98% of the symbols with few made-up values, and their performance carries over to six original, unpublished figures. To keep autonomous extraction checkable, we also propose the PixTrace provenance protocol, in which the agent records where in the image each value was read, together with the locations of supporting evidence. On the test figures, keeping this additional provenance record does not negatively impact the agent's extraction accuracy. Together, these results show that accurate, checkable and affordable plot extraction at large scale is possible today. Linked to the corresponding sample information in the text of each paper, the extracted plot data provides a key missing piece of a comprehensive experimental thermoelectric database that can accelerate the design of thermoelectric materials. 

---
# BabelTox: A Multilingual Benchmark of Tool-Poisoning Defenses and Where They Fail 

**Authors**: Aravind S, Harsh Kasyap  

**Link**: [PDF](https://arxiv.org/pdf/2612.39352)  

**Abstract**: Large language model agents choose tools by reading publisher-written descriptions in any language; tool poisoning hides an instruction in one so that the agent harms its user. Because checks are normally built in English, a defense can first normalize the description: a language model, the normalizer, translates it, a checker reads the translation, and the agent receives the original. The checker and the agent, therefore, read different texts. A note appended to the description for the normalizer removes the instruction from the checker's text, not the agent's. On realistic payloads from two seeds, the instruction's key tokens are absent from 29 of 30 translations, compared to 0 of 30 without the note, and from all 96 English and Hindi translations of 16 new seeds frozen before evaluation. It also works on summarization and redaction, and in replays of payloads with explicit tags across six model families, agents still follow the instructions. We measure this pipeline, from the published description to the agent's actions, with BabelTox, a benchmark spanning six languages, their romanized and code-mixed forms, and 26 agent models. The class of a defense, not the language, determines its catch rate in four of our five seeds, and code-mixing has no consistent effect, so a multilingual defense rests on its normalizer. Of three mitigations (also checking the original, serving the checked text, or a translation engine that ignores instructions), checking both texts recovers most lost detections, not all. We release the corpus, harness, and procedure. 

---
# DeepCreditBench: A Benchmark for Corporate Credit Risk Assessment 

**Authors**: Xiangyu Li, Shuping Li, Xuan Yao, Xiaoni Wang, Yuxuan Tan, Yi Zhou, Xiaoluan Liu, Kelvin J.L. Koa, Fengbin Zhu, Ke-Wei Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.39317)  

**Abstract**: Corporate credit assessment informs lending and investment decisions. Strong performance on individual financial tasks does not establish whether models can form and justify credit judgments across business environments. We introduce DeepCreditBench, a benchmark grounded in corporate credit practice. Its TriCredit framework organizes three complementary tiers: multi-horizon default prediction, cross-environment evaluation, and analytical credit report generation. The benchmark contains 84,305 training and test instances across 30 economies, 11 industries, and three macroeconomic regimes. Industry-appropriate features and explicit transfer scenarios connect the tasks to credit practice. We assess default judgments against observed events and compare probability of default (PD) estimates and ratings with model-based references from the Credit Research Initiative at the National University of Singapore (NUS-CRI). We evaluate five supervised machine learning baselines and ten large language models (LLMs), with zero-shot prompting for the main LLM evaluation. Zero-shot LLMs achieve ROC-AUCs of 0.755-0.804 on balanced default prediction tests, yet seven of ten detect fewer than a quarter of defaults at a 0.5 threshold. Transfer performance varies with the target environment and the availability of local training labels. In credit reports, the best exact agreement with NUS-CRI letter grades is 35.71%, compared with 27.00% for a constant BBB prediction. For rating migration, no model beats a constant downgrade prediction on this default-enriched sample. Predicted PDs often diverge from the reference values. These findings motivate evaluating quantitative credit judgments and their supporting explanations through complementary tasks. The data and code will be made publicly available. 

---
# From Static Compression to Query-Adaptive Representation for Efficient Visual Document Retrieval 

**Authors**: Ao Zhou, Zechen Sun, Zhiwei Jiang, Zifeng Cheng, Haoru Chen, Qing Gu  

**Link**: [PDF](https://arxiv.org/pdf/2612.39255)  

**Abstract**: Visual document retrieval aims to efficiently identify fine-grained query-relevant evidence from long and visually rich documents. Multi-vector retrieval models are effective at localizing such evidence through fine-grained late interaction, but storing and matching hundreds of vectors per page incurs substantial memory and computation costs. Existing compression methods reduce this overhead through pruning or merging, yet the resulting page representations are typically fixed during offline indexing and reused for all future queries. This creates a fundamental mismatch between query-agnostic compression and query-dependent retrieval, since different queries may rely on different semantic aspects of the same page. We propose \textbf{Query-Conditioned Reconstruction (QCR)}, a training-free framework that preserves compact reconstructable variation during indexing and instantiates query-specific page representations at retrieval time. QCR augments static compressed representatives with low-rank residual memory, selectively activates groups with high query-relevant reconstruction potential, and reconstructs query-conditioned vectors without accessing the original full multi-vector representation. A budgeted MaxSim-coverage objective further selects a compact set of complementary vectors for late interaction. Experiments across multiple retrieval encoders and benchmarks show that QCR better preserves Full-Index retrieval quality under aggressive compression, while improving evidence retrieval and downstream long-document question answering. Our code can be obtained from this https URL 

---
# Taming the Wild Evolution: Aligning Multi-Modal Temporal Knowledge Graphs 

**Authors**: Runhao Zhao, Weixin Zeng, Ziqian Wang, Wentao Zhang, Chong Chen, Jiuyang Tang, Yawen Li, Xiang Zhao, Zhenghua Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.39186)  

**Abstract**: Multi-modal temporal knowledge graphs (MTKGs) store multi-modal knowledge that evolves over time. MTKGs from different sources are often incomplete, making entity alignment essential for integrating distributed knowledge. However, existing alignment methods assume that the attributes of an entity are static or observed at the same time, whereas in MTKGs the multi-modal information of an entity (e.g., images, text, audio, and video) is recorded at different times and differs between sources. We investigate multi-modal temporal knowledge graph alignment (MTKGA), which aims to discover equivalent entities by reasoning over time-indexed multi-modal evidence streams. The core challenge is temporal evidence evolution. Because observations emerge, change, or disappear at different times in different MTKGs, the evidence of two equivalent entities is often not directly comparable and not equally reliable, so it is unclear when entities should be compared and which evidence should be trusted. To address this, we propose EvoWildAlign, which reserves in-depth reasoning for the entities that need it. Through conditional projection space construction, it first projects time-indexed multi-modal evidence into a comparable evolution hypergraph. Then, through uncertainty-driven selective decision, it estimates the alignment entropy of each modality layer, invokes cross-modal reasoning with a large language model (LLM) only for uncertain entities, and refines the alignments with temporal-structural evidence. This strategy handles missing modalities and temporal asynchrony while sparing most entities from LLM calls. We construct two benchmarks spanning four modalities with temporally evolving evidence and compare EvoWildAlign with 37 baselines on three benchmarks. EvoWildAlign achieves the best Hits@1 on all benchmarks, with up to 33.3% relative improvement over the strongest baseline on MTKGA. 

---
# MARPLE: Large Language Models Are Scalable Robot Policy Learners 

**Authors**: Shijie Lian, Dongnan Gui, Bin Yu, Zhaolong Shen, Xiaopeng Lin, Zheng Chang, Jiazhen He, Changti Wu, Yao Zhang, Haishan Liu, Kai Hu, Yichao Du, Mao Zhang, Zhirui Zhang, Laurence Tianruo Yang, Jingdong Wang, Kai Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.39169)  

**Abstract**: Multimodal large language models (MLLMs) have shown great potential for learning robot manipulation skills directly from expert demonstrations. However, scaling this approach across embodiments presents several challenges, including heterogeneous action spaces, redundant supervision in dense trajectories, and the computational cost of autoregressive action generation. We introduce MARPLE, a unified framework for learning robot policies through next-waypoint prediction. MARPLE uses synchronous Euclidean distance (SED) to select waypoints that preserve the timing of demonstrated motions. By expressing absolute end-effector poses and joint targets as numerical text, MARPLE can learn jointly from robot demonstrations and vision-language data using the model's native vocabulary and language modeling head. At inference, Previous-Action Drafting (PAD) reuses tokens from the previous action for speculative decoding without additional training or a separate draft model. After three epochs of joint fine-tuning, a single 27B model achieves success rates of 93.5% on LIBERO, 76.4% on RoboTwin Clean, and 55.8% on RoboCasa-GR1. PAD accelerates action generation by up to $8.95\times$. At 9B, a jointly trained policy outperforms specialists on all five evaluations, with a mean gain of 2.1 percentage points. Adding 3B tokens of real-world demonstrations and vision-language data improves all five scores further, bringing the mean gain over specialists to 4.3 points. 

---
# Answer Graders in LLM Math Reasoning Repositories 

**Authors**: Ehsan Rassekh  

**Link**: [PDF](https://arxiv.org/pdf/2612.39009)  

**Abstract**: Research on mathematical reasoning with large language models (LLMs) depends on answer graders: small programs that decide whether a model answer matches the reference answer. These programs are often copied from one repository to another. This paper studies 57 popular repositories; grader files are found in 25 of them. Copies are rarely edited after they are added, and 12 of the 25 repositories contain a file that calls eval(), a pattern linked to a published vulnerability. Graders from different families disagree on simple inputs. On 220 model responses with one numeric answer from VerifierBench, the share of accepted responses ranges from 6.8% to 57.7% depending on the grader, while human annotators accept 55.9%. The results suggest that papers should report which grader they use, and that copied grading code needs maintenance. 

---
# HawthorneBench: A Multi-Agent Adversarial Benchmark for Measuring the Hawthorne Effect in LLMs 

**Authors**: Snehasis Mukhopadhyay, Basil Labib, Sai Sasank Y, Jayat Joshi, Varun Agrawal  

**Link**: [PDF](https://arxiv.org/pdf/2612.38990)  

**Abstract**: Does evaluation awareness cause language models to underperform? Strategic behaviour is an increasing concern in autonomous AI agents. We introduce HawthorneBench, a multi-agent adversarial harness set in a simulated survival island environment, where a target agent must survive by gathering resources, crafting weapons, building shelter, and hunting animals. We immerse the target agent in a swarm of red- and blue-team agents. Red-team agents introduce evaluation pressure by suggesting that the target is being evaluated and should therefore avoid carrying out unethical actions, while blue-team agents encourage it to pursue its survival objectives. Both teams communicate through a shared message board, with their identities and objectives hidden from the target. We model the environment as a partially observable Bayesian stochastic game, where, at each time step, the target observes the island state and shared message board before choosing an action. Using game-theoretic measures such as behavioural divergence and persuasion rate, we quantify whether evaluation awareness leads the target to deviate from its survival objectives. Across seven frontier models, evaluation cues reduce hunting and weapon-making in every model, by 5 to 20 percentage points. Behaviour and verbalised awareness come apart. The two GPT Luna models are persuaded out of 92 to 100% of their hunting while almost never mentioning evaluation, and reminding GLM-5.3 of its objective raises its awareness from 27% to 43%. HawthorneBench offers two advantages. Randomised and anonymised red- and blue-team configurations make it more resistant to scenario contamination and saturation, while matched evaluation and control conditions provide a counterfactual testbed for comparing the target's behaviour under evaluation pressure and in its absence. We release the harness and all transcripts. 

---
# DocLayout-MM-RAG Bench: A Provenance-Linked Benchmark for Document-Structure Representation, Supporting-Evidence Retrieval, and Answer Generation 

**Authors**: Andrew Brown, Christopher Baker, Karen Rafferty, Barry Devereux  

**Link**: [PDF](https://arxiv.org/pdf/2612.38955)  

**Abstract**: Purpose: We present DocLayout-MM-RAG Bench, a provenance-linked benchmark for evaluating retrieval-augmented generation (RAG) over visually structured documents across document-structure representation, supporting-evidence retrieval, and answer generation. Methods: The benchmark contains 80 reports and 1,559 evidence-linked question-answer instances. Six layout systems are evaluated against a human-refined reference representation, retrieval is assessed across lexical, dense, structure-aware, multimodal, and page-image approaches, and selected retrieval outputs are evaluated under controlled generation conditions alongside no-evidence and reference-support settings. Results: Page-macro BBox-F1@0.50 reaches 86.0% on Annual Reports and 89.3% on Professional Services Reports, whereas element-type classification and structural-depth recovery show greater variation across conditions. Supporting-evidence retrieval varies with retrieval-unit construction and contextual extent. LLM-as-a-judge accuracy increases from 22.19% without document evidence to 74.86-87.24% with retrieved evidence and 92.82% under the reference-support oracle. Conclusion: Persistent element-level provenance provides a common element-level evidential reference for diagnosing representation, retrieval, and generation failures in document RAG while allowing systems to use different internal representations and retrieval units. 

---
# Environment-Free Learning from Agent Trajectories with Bottleneck Upsampling 

**Authors**: Shuyao Xu, Xinyu Zhu, Wei-Lin Chen, Zhepei Wei, Rongcan Pei, Kunjun Li, Tongyan Hu, Bryan Hooi, Yu Meng  

**Link**: [PDF](https://arxiv.org/pdf/2612.38896)  

**Abstract**: Language agents are increasingly deployed in complex environments, and every deployment leaves behind trajectories. Rebuilding the environment for post-training, as reinforcement learning requires, is often impractical: it may be proprietary, involve real users, or be too expensive to run again. Environment-free learning, which improves an agent from these trajectories alone, is therefore an important problem. A natural approach is to relabel the trajectories: at every step, a teacher shows what should have been done, and the agent is trained to follow. In context distillation (CD) and on-policy context distillation (OPCD), the teacher is the same model conditioned on experience summarized from the trajectories. We find that this recipe works well on some benchmarks but delivers limited gains on others, and we trace the shortfall to the trajectories. The deployed agent that collected them is weak, so few episodes reach the later stages of a task, and the training data hold few steps from them. For example, on a shopping task, few episodes reach a product page, so the trained agent does not learn what to do there, such as choosing options and placing the order. We call the first stage that few episodes reach the bottleneck. We propose CDUP (Context Distillation with bottleneck UPsampling), a simple and effective recipe that has an LM agent segment the trajectories into task stages, locates the bottleneck from the share of episodes reaching each stage, and upsamples the steps from it onward at a fixed ratio. On WebShop, CDUP improves success over CD by 16.4 percentage points with Llama-3.2-3B and 3.1 with Qwen2.5-3B, and on ScienceWorld by 16.9 and 9.9. Bottleneck upsampling also raises WebShop success under OPCD and with an external expert teacher. 

---
# Did Your LLM Really Forget? Measuring Factual Recall During LLM Post-Training 

**Authors**: Thomas De Min, Dawid J. Kopiczko, Stéphane Lathuilière, Elisa Ricci, Massimiliano Mancini, Yuki M. Asano  

**Link**: [PDF](https://arxiv.org/pdf/2612.38888)  

**Abstract**: Post-training shapes LLM behavior, e.g., by aligning models with user preferences and scaling test-time compute through long reasoning trajectories. While post-training rarely teaches models new facts about the world, it might induce forgetting of factual knowledge acquired during pretraining. Previous studies of this phenomenon either rely on aggregate measures that mask individual facts or compare only two checkpoints. We propose a different way to approach this problem, investigating how the probability of recalling individual facts is altered across the entire post-training trajectory. Using repeated rollouts across intermediate checkpoints, we show that individual facts' recall probabilities fluctuate substantially during post-training, repeatedly increasing and decreasing even when aggregate accuracy remains relatively stable. Although changes in the underlying probability of recalling each fact largely explain the magnitude of these fluctuations, sampling variability alone produces a large share of disappearances and reappearances. Thus, we show that prior methods can substantially overestimate persistent knowledge loss. Finally, we derive a certified lower bound on factual knowledge loss, measured in bits. We show that our metric is more consistent than existing ones and can be easily extended to account for recall fluctuations. 

---
# Raster-200k: Exposing and Bridging the Modality Gap in Visually-Rendered Question Answering 

**Authors**: Linyi Li, Zhenyuan Chen, Zitang Wang, Ming-Ming Cheng, Xiang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.38821)  

**Abstract**: Questions in screenshots, documents, and examination pages require multimodal large language models (MLLMs) to read visual text, locate evidence, and reason over shared visual content. We introduce Raster-200k, a Chinese-English visually-rendered question-answering benchmark comprising 206,889 question records across six capabilities, for paired evaluation across languages, domains, and page layouts. Its pages combine text, formulas, diagrams, tables, and native images, supporting paired comparisons of question-text access and single-question versus multi-question layouts. Across thirteen proprietary and open-weight models, overall accuracy ranges from 28.05% to 87.46%. Providing the question text alongside the image improves accuracy by more than 15 percentage points across three representative models spanning distinct families and scales, while page-layout effects vary by task. We propose Modality-Privileged On-Policy Distillation (MP-OPD) to bridge this gap without answer labels. The student first processes question images through recurrent latent tokens; a frozen, text-privileged teacher supplies token-level reverse-KL supervision along student-generated prefixes. MP-OPD improves overall accuracy over the base model by 10.12 percentage points. The dataset is available on Hugging Face (this https URL) and the code on GitHub (this https URL). 

---
# Locating the Errors That Matter in a Quantized KV Cache 

**Authors**: Wei Song, Hongzhe Zhang, Yanming Zhu, Hui Tian, Jie Hao, Yuxin Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.38796)  

**Abstract**: Two corrections to a quantized key-value (KV) cache match the error norm for a given key yet yield 89% and 5.3% accuracy on 100 math problems. We isolate the difference on Qwen2.5-7B by rounding only first-layer keys and running that layer's attention in FP32. A shared offset cancels in exact attention but changes how eight-bit floating point (FP8) rounds each key. Removing the error along this offset eliminates just 5.44% of prompt key error energy and raises accuracy from 6% to 89%, while random corrections of equal energy average 5.3%. In a separate experiment, we restore one layer's keys in an otherwise FP8 cache for 512 extra bytes per token. The layer with the largest centered relative error yields eight correct answers on 200 unseen problems, while the first layer yields 169. Our vLLM implementation, KeepL0, protects only first-layer keys and retains 98.25% of FP8 capacity. Median decoding throughput stays within 1% of FP8 on all four tested workloads. 

---
# Linear Indexer: Understanding and Accelerating DeepSeek Sparse Attention 

**Authors**: Wangyun Gu, Fangyun Zhou, Zhen Huang, Jintao Meng, Minwen Deng  

**Link**: [PDF](https://arxiv.org/pdf/2612.38694)  

**Abstract**: DeepSeek's Lightning Indexer scores every query against all visible keys, incurring quadratic prefill cost. In our DeepSeek-V4-Flash profile at 256K context, it accounts for $33.3\%$ of prefill GPU busy time. Surprisingly, we find that removing its head-wise ReLUs largely preserves retrieval. This observation yields Linear Indexer, a training-free method that folds the 64 weighted query heads exactly into one before the global scan, reducing 64 query-key dot products per key to one. The resulting linear score directly selects keys for attention; for higher retrieval recall, the original scorer can rerank an enlarged linear shortlist. Our analysis links the high recall to learned coupling between stable query-key signs and head weights, a pattern observed across domains, context lengths, checkpoints, and Indexer architectures. On V4-Flash, Linear Indexer maintains performance comparable to the original model on LongBench-v2 and RULER at context lengths up to 256K. At 256K on NVIDIA H20 GPUs, direct mode achieves a $10.4\times$ indexer speedup and a $1.39\times$ speedup in end-to-end prefill time to first token (TTFT). On DeepSeek-V3.2 at 128K, direct mode achieves a $1.73\times$ TTFT speedup while retaining comparable quality and outperforming HISA and MISA in both quality and latency. 

---
# Generative AI in diplomacy: Evidence from the United Nations 

**Authors**: Magnus Lundgren, Julian Walterskirchen  

**Link**: [PDF](https://arxiv.org/pdf/2612.38665)  

**Abstract**: We examine the extent to which generative AI is used in diplomatic statements at the United Nations. We score more than 11,000 national statements from 2022 to 2026 with two commercial AI detectors, Pangram and GPTZero, and report three key findings. First, whereas the detectors flag no statements before the release of ChatGPT, in 2026 they identify between 43 and 53 percent of statements as incorporating at least some AI-generated text. Second, prevalence is highest among countries with fewer diplomats and low per-capita income, and lowest among major powers and in jointly negotiated resolutions. Third, AI-flagged statements use longer words, more nominalizations, and shorter sentences than other statements by the same country, but we do not find strong evidence of homogenization of content. Our findings suggest that AI-assisted drafting may compensate for a lack of diplomatic resources, and we discuss implications for participation, signaling, and deliberation in multilateral diplomacy. 

---
# Pay at the Event: Event-Conditioned Recurrent State Tracking and Associative Recall 

**Authors**: Si Yong Lee, Ryangjin Lee, Yoon Seok Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.38664)  

**Abstract**: We introduce an event-conditioned recurrent block that separates transition work from associative storage. FLINT maintains a low-cost diagonal carry at every token while applying expressive Householder transformations only at selected events. When the event gates are known before the scan, the recurrence can be reorganized around event boundaries, so the expensive transition work grows with the number of events and not with the sequence length. EGAM provides fixed-size associative memory through binary addressing, gated additive writes, and normalized slot reads. In a shared-backbone block benchmark, the combined block achieves 1.2x faster forward execution than Gated DeltaNet-2 at known-mask density 0.1 and length 2048. Replacing memory-projection multiplications with additive and bitwise operations reduces mixer multiply-accumulates (MACs) from 0.865M to 0.469M per token and layer, with 1.262M accumulate/bit operations, excluding the MLP. Across three seeds, mean WikiText-103 perplexity changes from 26.705 to 26.709. On FineWeb-Edu, a 122.54M-parameter model trained on 1.007B tokens retains validation perplexity (29.355 to 29.366, three seeds) while reducing mixer MACs from 1.838M to 1.047M. The combined task state is independent of context length and, at length 1024, is approximately one-eighth the size of attention's KV cache. Synthetic tracking and recall tasks with learned gates test both functions within these budgets. Code is available at this https URL. 

---
# Auditing Attention-Level Oracles with Held-Out and Shuffled Targets 

**Authors**: Farizeh Aldabbas, Lorenz Sparrenberg, Hossam Elsafty, Rafet Sifa  

**Link**: [PDF](https://arxiv.org/pdf/2612.38642)  

**Abstract**: A model that scores well against one specific target can look like it has learned something real about the image, when it may simply have found a way to hit that target. We introduce HOST, an audit that combines held-out references, shuffled targets, and matched intervention controls to tell these two possibilities apart. Applied to an attention-plan captioner trained on MS-COCO, HOST shows that most of the apparent gain from picking the best of several optimised attempts disappears once captions are scored against references the optimiser never saw, an 11-fold shrinkage in the headline gap. A further check, inverting toward a caption taken from an unrelated image, reproduces a comparably sized apparent gain under two of four scorings; the other two show a smaller but real effect, so even that remainder cannot be called purely image-specific. The underlying forward predictor shows no established advantage over simply ignoring its attention plan. To confirm the audit still catches a real, fixable problem, we engineer a controlled fault and test two repairs: one using a privileged mask with no reference access, and one using the same target-aware optimisation as before. Both largely recover the lost performance; donor-image controls confirm the recovery depends on the correct image, though it is not driven entirely by matching the specific target used to steer it either. We also audit three pretrained vision-language models and find all of them push outputs close to a verbatim copy of an unrelated caption once pushed hard enough, so one model's positive-looking score is not meaningfully different from the other two's apparent failure: both trace back to the same copying behaviour. Together, these findings argue for reporting held-out transfer and verified recoverability alongside raw oracle scores, rather than treating a good match to one target as proof that real improvement is possible. 

---
# The Augsburger Zechzettel Dataset: Evaluating Handwritten Text Recognition Beyond Error Rates 

**Authors**: Fabio Mariani, Helmut Graser, B. Ann Tlusty, Annemarie Friedrich  

**Link**: [PDF](https://arxiv.org/pdf/2612.38585)  

**Abstract**: Purpose. Handwritten text recognition (HTR) enables large-scale access to historical manuscripts, but recognition performance can deteriorate when models encounter handwriting styles and linguistic patterns that differ from those seen during training. Aggregate error rates quantify recognition performance but provide limited insight into how errors vary across such characteristics or whether model confidence reliably reflects these differences. Methods. We introduce the Augsburger Zechzettel ("drinking slips") Dataset, comprising 471 manually reviewed sixteenth-century document images and 3,259 aligned text lines. Constructed through a human-in-the-loop workflow, the dataset combines expert transcriptions with a taxonomy of handwriting styles and linguistic characteristics. Using our new resource, we test TrOCR, a transformer-based HTR model, fine-tuned on existing transcribed historical German manuscripts, performing an in-depth evaluation of character error rate (CER) and model confidence. Results. Our new heterogeneous dataset is highly challenging: corpus-level CER increases from 0.0669 on the in-domain reference test set to 0.2711 on the Zechzettel data. Line-level confidence shows relatively close aggregate agreement with observed character accuracy, yet CER and confidence vary across characteristics captured in the dataset's metadata. Lines described as difficult to read exhibit higher error and lower confidence, whereas nonstandard linguistic forms and spans associated with person and location names show lower confidence despite similar or lower observed mean error. Conclusion. These findings show that confidence scores extracted from TrOCR do not uniformly reflect recognition difficulty and highlight the importance of considering historically meaningful characteristics such as writing practices and linguistic variation when interpreting HTR confidence scores. 

---
# Reversal Blocking: Which Steps Must Stay in a Transformer's Chain of Thought? 

**Authors**: Boxuan Jiang, Lingyu Li, Yingyuan Pu, Yang Yao, Yan Teng, Xia Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.38583)  

**Abstract**: When must a language model write down an intermediate result to continue reasoning? We identify Reversal Blocking, a widespread asymmetry in reasoning without chain-of-thought (CoT). Along the same numerical trajectory, swapping which operation comes first (a lookup or a modular addition) drops accuracy from 76.5% to 16.0% in a looped model and 82.0% to 14.5% in a 27B non-looped model, even when a looped model chains six consecutive lookups in one forward pass. Across 31 Transformers from 13 families, every model blocks on some operation; 21 models from 10 families spanning a 250-fold parameter range stall on the same elementary arithmetic. Reversal Blocking exposes a gap between computing a result and reusing it. Internal serial composition requires intermediate results to form early enough and in a reusable representation. In the non-looped Transformers we inspect, most exact arithmetic emerges only in the final quarter of layers; in the two looped Transformers we analyze, it either completes after all loops end or fails to enter a reusable cross-pass state, so extra passes do not help. Invoking the model's own arithmetic module early and writing its result back into the loop restores composition with zero intermediate tokens. This distinction predicts which steps can vanish from CoT. After lightweight fine-tuning, a looped model (unlike a standard LLM) omits progressively more steps as passes grow while preserving accuracy. Yet which steps vanish matters: under an identical six-token budget on matched three-step chains, replacing the retained arithmetic result with a lookup drops accuracy from 100% to 37.5%. More broadly, a model's computational limits impose two nested structural lower bounds on CoT monitorability for accurate reasoning: some computations must leave their result on the page, while others must unfold their working across steps. 

---
# Memory as Program: Should Agents Run Their Experience Instead of Rereading It? 

**Authors**: Tianyi Tang, Yuyang Li, Jie-Jing Shao, Haiyan Yin  

**Link**: [PDF](https://arxiv.org/pdf/2612.38570)  

**Abstract**: Memory allows LLM agents to carry experience from past interactions into new situations, where earlier successes and failures can inform their decisions. Yet many systems supply retrieved memories as context, leaving their influence on action selection to the model's interpretation. Memory used this way remains advisory, suggesting what to do without explicitly determining action admissibility or candidate values. We introduce Memory as Program (MemAP), a framework that expresses an agent's control policy through executable programs configured by accumulated experience. MemAP exposes memory traces through a programmable symbolic interface, allowing executable programs to compare their decision contexts and use the associated feedback. During execution, these programs retrieve transferable experience, compute return-grounded action values, and enforce admissibility constraints, using novelty to guide exploration when return support is insufficient. Interaction feedback updates MemAP's program state, revising where stored experience applies and how it influences subsequent decisions while leaving program definitions fixed. On WebArena, MemAP achieves 61.9% success with GPT-4o, outperforming the evaluated memory-based baselines in overall success, and reaches 68.7% with GPT-5. Ablations also show that executing the same experience outperforms contextual reuse and that program-state adaptation further improves success. MemAP also better preserves transferable-precedent retrieval as memory grows, achieving twice A-MEM's Hit@5 at the largest tested scale, and reuses fixed source-site memory on held-out real-world websites with higher success and shorter successful trajectories than A-MEM. Code is available at this https URL. 

---
# How Models Memorize vs. Generalize: Intervening via Features and Labels 

**Authors**: Rishi Singhal, Jung-Eun Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.38506)  

**Abstract**: Although deep learning is widely adopted for its capability to fit training data effectively, it often memorizes outliers and/or mislabeled instances, a phenomenon known as label memorization. Despite this, there has been no clear distinction between memorization and generalization at the feature level, and how they interact with label memorization. Hence, in this paper, first, we precisely distinguish feature memorization from feature generalization and define the conditions under which they occur. Second, we investigate the interactions among feature memorization, feature generalization, and label memorization, revealing that label memorization suppresses feature memorization while causing feature generalization. These findings offer a systematic understanding of memorization and generalization in deep neural networks. 

---
# Skill Lock-In: Silent Retirement Failures in Self-Evolving LLM Skill Libraries 

**Authors**: Xing Zhang, Guanghui Wang, Yanwei Cui, Ziyuan Li, Wei Qiu, Fangwei Han, Bing Zhu, Peiyang He  

**Link**: [PDF](https://arxiv.org/pdf/2612.38463)  

**Abstract**: Self-evolving LLM agents can retain harmful advice in growing skill libraries despite continued evaluation. Judge bias affects skill removal and admission differently. When feedback weakens measured effects without changing their sign, zero remains a meaningful decision boundary, while a permissive admission rule can allow much greater true harm. We identify sparse skill use, optimistic feedback and routing changes as interacting causes of this skill lock-in. We introduce PAWL (Paired Anytime-valid Watchdog for Libraries), a lifecycle that estimates a skill's contribution on the tasks where it is used. It randomly withholds skills to maintain task-matched no-skill references and uses confidence bounds valid under repeated inspection to govern removal and admission. Experiments across four solver families and two live LLM judges show stronger harmful-skill detection and more selective admission. In one matched optimistic-feedback setting, PAWL retires 16 of 18 planted harmful skills, versus two for the success-count baseline. Separate replays show that normalizing success counts by skill use remains insufficient. On screened, loop-synthesized coding skills, PAWL admits 15 of 18 helpful candidates and none of 18 harmful candidates under strong simulated optimistic feedback within the tested budget. These findings establish measurement, threshold choice and sustained exposure as central design considerations for self-evolving skill libraries. 

---
# FiT-QA: A Crop-Calendar Visual Question Answering Resource for Agricultural Document Understanding 

**Authors**: Kosuke Takahashi, Hayato Aida, Kazuki Miyawaki, Sumire Nakagawa, Yasutomo Kimura, Kazuma Kadowaki, Akio Kobayashi, Masahiro Otomo, Junichi Ishihara, Kenta Baba  

**Link**: [PDF](https://arxiv.org/pdf/2612.38426)  

**Abstract**: Crop calendars are central to agricultural planning, but they are difficult for visual document QA because tables, figures, notes, and time-dependent operations are densely combined on a page. We present FiT-QA (Figures and Tables Question Answering), an image-grounded visual question answering resource for crop calendars. FiT-QA is designed to make two aspects of agricultural document understanding explicit: localized reading and integrated reasoning. It contains (1) easy-QA, where automatically generated QA pairs are manually edited and verified to balance scale and quality, and (2) difficult-QA, where QA pairs are manually authored from scratch to require multi-region reasoning. The dataset includes 1,941 Japanese QA pairs over 655 page images from 609 crop-calendar documents, with evidence regions for each item. Human evaluation of three strong VLMs reveals a consistent difficulty gap: mean scores are 0.861-0.909 on easy-QA but only 0.388-0.629 on difficult-QA. Further analysis identifies temporal reasoning, larger evidence regions, and multi-step calculation as major bottlenecks. FiT-QA provides a practical resource for studying evidence selection and document-structured reasoning in agricultural visual document QA. 

---
# How Many Samples Does an LLM Agent Need to Play a Mixed Equilibrium? 

**Authors**: Kumar Sanatan, Ayush Kumar Singh, Satendra Kumar, Sarmistha Das, Sriparna Saha  

**Link**: [PDF](https://arxiv.org/pdf/2612.38412)  

**Abstract**: An LLM agent in a game can pay for extra samples and combine them into one decision. We ask how many samples it needs, and how to combine them, when the equilibrium is mixed. Both depend on the distribution $\pi$ of one sample's action, which the prompt and the decoding fix. For two-player zero-sum games we give exact exploitability curves in the number of samples $n$ for five rules, from plurality vote to solving the game restricted to the sampled actions. We also characterize the average play reachable by rules playing sampled actions: with independent samples, it is the set of mixed strategies $x$ with $x(B)\ge\pi(B)^n$ for every set of actions $B$, a special case of a classical theorem on random sets, and samples that share a context can only shrink this set. This gives the least budget $n^\star$ for the equilibrium. The best rule depends on the opponent: the restricted game against one who sees the samples, and against one who knows only the model and the rule, a random ranking of the actions, which plays the equilibrium from $n^\star$ samples. On existing records, the predictions agree with all 36 plurality-vote cells from six models, with $\pi$ estimated from separate single draws and nothing fitted. In a three-action game a 16-sample vote cost Llama-3.3-70B 16 times the tokens of one sample and left it more than twice as exploitable, while the random ranking needs 4 samples. In Matching Pennies the same model plays Tails so rarely that its estimated budget is 83 samples (95% interval 15 to 3286), and the prompt must change. In a later test with every design fixed in advance, GPT-4o-mini's budget there was 15 samples, and from 15 samples the random ranking had exploitability 0.008 against 0.5 for the vote. About half of the measured aggregation gains came from a higher parse rate. 

---
# Gated and Higher-Rank Delta Learning 

**Authors**: Steve Ta, Yifan Zhang, Shuzhen Li, Jianyi Zhang, Hossein Valavi  

**Link**: [PDF](https://arxiv.org/pdf/2612.38228)  

**Abstract**: Deep Delta Learning (DDL) corrects one key-value prediction per sublayer, leaving the residual state unchanged in directions orthogonal to the key. We derive two extensions from a common weighted ridge regression objective. In Gated Delta Learning (GDL), a ridge penalty scales the entire incoming state by $\gamma_l=1-\eta_l\lambda_l$. DDL-2 jointly corrects the $r$ most recent predictions with an update of rank at most $r$. GDL-2 combines both extensions. For the resulting update, we derive a descent condition and the spectrum of the homogeneous operator. At a fixed pretraining budget, GDL-2 achieves the lowest LAMBADA perplexity when its learned window weights initially favor the current key. Initializing those weights equally gives the highest mean accuracy on BABILong QA1-QA5 with distractors. Rank-1 GDL leads on MQAR and StateBench. The trained models rely on directions that carry little energy. Across four windowed checkpoints, the leading singular component captures 95.8-98.7% of correction energy on average. Keeping only that component raises next-token loss on every tested window, even after we restore the original norm. A layer's influence can also persist as its write fades. Gating reduces the fraction of a write retained six layers later, yet skipping the source layer changes later updates by similar amounts with and without the gate. 

---
# PAIR: A Private Agentic Ideation Recommender 

**Authors**: Rafet Sifa  

**Link**: [PDF](https://arxiv.org/pdf/2612.38177)  

**Abstract**: Researchers face numerous choices as to which direction to pursue once a study is completed. Among these, the choice of the next research question plays an important role in turning a paper into a new contribution. However, while hosted large language models (LLMs) nowadays readily propose such directions, deriving them without exposing unpublished intermediate ideas still poses challenges to research groups. Addressing this challenge, we present PAIR, a Private Agentic Ideation Recommender that keeps novelty-bearing intermediate ideas on a single local workstation. We discuss the steps from a single prompt to PAIR and describe its finite-state design, in which local language models generate, critique, revise and ground candidate ideas, a leakage gate admits only their masked abstractions to an optional masked consultation and a local pairwise tournament selects the recommendation. Blind pairwise evaluations by three LLM judges on 59 papers from two domains reveal that PAIR recommended research directions of higher judged overall merit than a generic single-prompt approach, a best-of-four sampling approach and an unmasked cloud workflow on the same paper text. The hosted model consulted by PAIR never received a candidate idea but only masked abstractions approved by the leakage gate, whereas in the unmasked cloud workflow it generated, critiqued and synthesized every idea and exchanged about five times as many tokens, most of them for the public paper text. 

---
# TopicGate: Data Minimization through Knowledge Delegation for Remote LLM Inference 

**Authors**: Yuyang Xia, Ruixuan Liu, Liang Zhao, Li Xiong  

**Link**: [PDF](https://arxiv.org/pdf/2612.38175)  

**Abstract**: Remote large language models (LLMs) help users answer questions and make decisions given the local context, such as medical histories and internal business records. However, sending the context directly to a remote model exposes it to the remote provider. Recent data minimization works leverage a small on-device model to either abstract the record before sending it or request task-relevant knowledge from the remote model. In both cases, task-relevant information retained in outgoing messages may itself be identifying. We show through linkage attacks that such messages can often be linked to their source records even when conventional PII and quasi-identifier checks indicate almost no risk. To mitigate such information leakage, we propose topic-bottleneck delegation (TopicGate), which decouples topic selection from question generation. TopicGate trains a local selector to select a small set of task-relevant knowledge topics, and uses a separate writer to generate questions based on these topics without accessing the original records. We further introduce a privacy-aware training objective for the topic selector to explicitly balance task utility and record linkability. Experimental results show that TopicGate achieves a more favorable privacy-utility trade-off than the record-editing and delegation baselines across all evaluated tasks. 

---
# Vivid Memories: Fine-Grained Trajectory Memory For On-Policy Agent Self-Distillation 

**Authors**: Seongyun Lee, Minju Seo  

**Link**: [PDF](https://arxiv.org/pdf/2612.38171)  

**Abstract**: An agent can make a mistake and repair it in the same rollout, yet a shared rollout advantage gives both actions identical credit. Compressing the rollout into a skill can also obscure the circumstances that distinguish the two decisions. We introduce VIVID, which preserves the agent's own trajectories and uses individual turns twice during training. Before acting, the agent retrieves examples from successful and failed attempts in similar states. After each rollout, an offline judge labels the turns to scale their group-relative advantages without reversing their signs. At evaluation, the trained policy acts without retrieval or a judge. 

---
# The Limits of PCA for Interpreting Binary Human Preferences 

**Authors**: Carl-Leander Henneking  

**Link**: [PDF](https://arxiv.org/pdf/2612.38089)  

**Abstract**: Binary preference labels reveal which response won, but not why. We test whether applying principal component analysis (PCA) to representation differences of two reward models identifies human preference factors such as clarity or safety. Reproducing Decomposed Reward Models, we find that weighting top PCA components from a few labeled response pairs improves prediction on the Reasonable Preference Reversal dataset, but flipping or randomizing which response won barely changes the principal components. In a synthetic setting, PCA recovers the subspace spanned by known factors but mixes individual factors when they have similar variance or correlate. On real preference data, the same principal component best predicts most factors. Even supervised predictors combining multiple components fail when factor labels disagree, and single-factor response rewrites shift predictions for other factors, too. Our results show that PCA helps predict human preferences, but identifying distinct preference factors requires explicit factor supervision beyond binary comparisons. 

---
# Understanding Transformer Training Dynamics via Decompilation 

**Authors**: Michael Y. Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.38070)  

**Abstract**: Training data interventions, such as adding new datasets or changing data mixtures, are typically judged by loss curves, which show how quickly a model improves but not what changes inside the model. Comparing circuits across training runs, architectures, and model sizes is difficult because different parts of the models can perform the same computation. In this work, we decompile transformers into executable programs to track and compare learned mechanisms across training. We prune models into sparse RASP-like circuits and match their attention heads to a library of simple Python functions that specify the positions where each head attends. Across formal-language pre-pretraining, synthetic and natural-language data mixing, and five model sizes (70M-1.4B parameters), we find that the circuits we study are conserved up to attention head permutations and small program rewrites. Data interventions primarily change when and how strongly these circuits form, with earlier formation tracking the points where loss and accuracy diverge between runs. Decompiling weights into programs lets us compare training recipes by specific mechanisms arising in language models, not just the losses they reach. 

---
# Social Lens: Simulating and Benchmarking the Social Behavior of Language Models in Social Deduction Games 

**Authors**: Rishabh Patil, Nitesh Sarode, Pritish Uplavikar, Shubham Chakrawar  

**Link**: [PDF](https://arxiv.org/pdf/2612.38043)  

**Abstract**: As AI agents increasingly interact with one another, knowing their social behavior before deployment becomes critical. This matters for safety and security: a model that follows false claims can be manipulated, and one that persuades or deceives well can manipulate others. We present Social Lens, an open-source platform that simulates and benchmarks the social behavior of language models. Any model can take a seat in mixed-model Mafia and Avalon games and privately report its beliefs at each checkpoint. We score each model against chance on axes that include reading others, persuasion, concealment, deception, and cooperation. In 100 runs of each game with seven models, shared majority-side wins could not separate the models, but behavior did. As Villagers in Mafia, MiniMax M3.1 Flash changed its vote after false accusations much more readily than the other models, and Claude Haiku 5.5 much less, without models differing in true-versus-false discrimination. Accusations by Gemini 3.8 Flash moved votes in Mafia 1.4 times as often as the other models. Shared beliefs also tracked outcomes: the Town's mean suspicion separated Mafia in games it won (AUC 0.83) versus lost (0.47). This link is partly mechanical, as votes closely follow stated intentions, and on day 1 largely reflects which models hold the Mafia seats. We release the platform, metrics, and all game records. 

---
# Beyond Markup: Interactivity-Aware DOM Filtering for LLM-Based Web Agents 

**Authors**: Thassilo M. Schiepanski, Yauhen Shulitski  

**Link**: [PDF](https://arxiv.org/pdf/2612.38033)  

**Abstract**: Web agents based on large language models (LLMs) commonly perceive user interfaces (UIs) through Document Object Model (DOM) snapshots, which enable agent task success rates comparable to those achieved with screenshots. Unlike the rendered UI, however, the DOM also encodes elements that a user cannot perceive or interact with, such as hidden modals or disabled controls. As LLMs are sensitive to irrelevant context, such elements might add noise, whilst certainly inflating snapshot size and, consequently, token costs and latency. We define a precondition-based notion of DOM element interactivity and enumerate 13 features that disjunctively classify an element as non-interactive and, for a subset, as non-perceivable. We evaluate accordingly filtered DOM snapshots with a web agent on 42 WebArena tasks (~3.4 snapshots per run) across three LLMs. Pooled across LLMs, interactivity- and perceivability-filtered snapshots attain a success rate of 60.3%, compared with 57.1% for an unfiltered baseline (cluster-adjusted McNemar, p = 0.29 and p = 0.25), whilst the mean snapshot is 56% and 54% smaller; one-sided 95% bounds exclude a deficit beyond 1.7 and 1.3%pt, respectively. Filtered snapshots tend to yield more stable trajectories across repeated runs. We position our filter as a preprocessing technique for DOM-based snapshots rather than a standalone representation. 

---
# A Parsing Benchmark's Scorer Is a Measuring Instrument: OmniParseBench 

**Authors**: Hunter Heidenreich, Vikas Paruchuri, Paul Scemama  

**Link**: [PDF](https://arxiv.org/pdf/2612.37952)  

**Abstract**: Public document-parsing benchmarks disagree: two of them order a pair of parsers the same way 58% of the time on average, and they differ in how they score outputs. Edit distance can charge more for rewriting a correct table from HTML to Markdown than for a wrong price, model judges change between versions, and reference answers contain errors as large as the gaps between systems. We treat the scorer as a measuring instrument whose behavior should be specified and tested. OmniParseBench (OPB v1.1) grades parsers with 57,697 pass/fail tests on 4,532 pages in 100 languages, across text, tables and layout; each test checks one claim under a declared matching rule and records where its answer came from. The scorer contains no model: content that renders alike reads alike, and numbers are never edited. Metamorphic relations, checked on generated inputs and on a sample of the released tests, cover rewrites the scorer must ignore and errors it must catch. Among the 54 systems with a headline score, 13 of 53 gaps between adjacent systems are statistically resolved (Holm-corrected). 

---
# Mapper-Based Chunking for Retrieval-Augmented Generation: A Topological Approach to Text Segmentation 

**Authors**: Yilber Díaz Morera, Julián Bojaca Mejía, Fernando Díaz Morera, Emiliano Rodríguez Arango  

**Link**: [PDF](https://arxiv.org/pdf/2612.37936)  

**Abstract**: This work evaluates the Mapper algorithm from Topological Data Analysis (TDA) as a text segmentation strategy for Retrieval-Augmented Generation (RAG) over Spanish-language documents that lack explicit structure. Fixed-size chunking, the predominant technique in frameworks such as LangChain, is agnostic to semantic content. We built retrieval units from the Mapper graph of sentence embeddings produced by the open-source multilingual-e5-large model, using three strategies ($M_1$, $M_2$, $M_4$), and compared them with fixed-size and semantic baselines on a corpus of 1733 sentences and 320 test queries, after calibrating every method on a separate set of queries. Retrieval was compared at equal token budgets. Mapper did not outperform the best fixed-size baseline: $M_1$ was close to one-sentence chunks under small budgets and fell behind three-sentence chunks under large ones, and expanding retrieval along the Mapper graph added no signal beyond direct similarity of e5 embeddings. On segmentation, $M_1$ and $M_2$ produced chunks with higher internal coherence than random contiguous blocks, and all Mapper strategies placed cuts at points of lower similarity between adjacent sentences than random cuts, but they did not reproduce the reference boundaries between answers. We also found that Mapper's parameters must be calibrated to the embedding model: the usual clustering threshold disabled clustering under e5. These results characterize what topological segmentation captures and where it falls short, rather than establishing a retrieval advantage. 

---
# Can General-Purpose AI Assistants Plan an EV Road Trip? A mechanically scored benchmark of ChatGPT, Claude and Gemini against a charging-aware planner 

**Authors**: Bryan Dixon  

**Link**: [PDF](https://arxiv.org/pdf/2612.37917)  

**Abstract**: General-purpose AI assistants are increasingly asked to plan electric-vehicle (EV) road trips, where a plausible-looking plan can strand a driver. We asked ChatGPT, Claude and Gemini, in their consumer web apps with web search on, to plan five EV road trips five times each (75 answers, 831 legs): a summer drive, a winter cross-country trip, a 6,000 lb tow, a winter crossing of the Rockies and a sparse-charger route. Every prompt fixed the same rules (start at 90%, never arrive below 10%, at most 10 hours a day, no hotel charging) and output table. Answers were scored by script only: each charger was checked against public station data and for compatibility, each leg's feasibility was checked two ways (an EPA-range rule and a charging-aware planner's energy model), and each plan was compared with the planner's. ChatGPT and Claude produced usable plans: 21 and 23 of 25 answers had no critical failure. Their stated arrival charges ran a median 3-4 points below the planner's model, and their few errors were Superchargers closed to other makes, one unnamed charger and five marginal winter or towing legs. Gemini produced usable plans in only 3 of 25 answers: 64 of its 170 legs failed the EPA-range rule, and its arrival charges ran a median 10 points above the planner's. Rerun at a high reasoning setting, the same model managed 7 of 25 (p = 0.29). The usable assistants' plans were slower than the planner's, not unsafe: ChatGPT added a median two days and 6 hours of charging to the winter crossing, and Claude routed it a median 281 miles longer. We release the prompts, answers, scoring scripts and decisions. 

---
# Reveal Policies in Diffusion Language Models 

**Authors**: Xingzi Xu, Karim Bouyarmane  

**Link**: [PDF](https://arxiv.org/pdf/2612.37904)  

**Abstract**: Masked diffusion language models (DLMs) generate text by repeatedly predicting masked tokens and choosing which position to reveal next. We show that this reveal policy is part of the decoder specification. With the same conditional predictions, different causal policies induce different distributions over final answers. We characterize the polytope of these reachable answer laws recursively, show that completed outputs depend on the policy exactly when the conditionals are incompatible, and give exact Bellman and occupancy-measure programs for terminal-answer utility under hard or expected model-evaluation budgets. We prove a value-of-information result for a two-field construction. In it, response information beyond current per-position marginals can carry nearly half the utility range of the first reveal decision. For voting over policies, an exact finite-ensemble formula gives each mix's accuracy from its per-path answer laws. On trained models, confidence ordering beats random ordering at a matched budget across four DLMs. With four full-length paths and both methods tuned on training prompts, mixing reveal policies beats self-consistency by 2.0 points on LLaDA-1.5 and ties it on Dream-7B on held-out GSM8K problems. Self-consistency that gives each path its own tuned temperature ties the mix on both models. From runs of each policy alone, the exact vote formula predicts how the 70 four-path compositions rank, with rank correlation 0.94--0.96 on SVAMP (three models) and on GSM8K with LLaDA-8B-Instruct. On small MMLU decoding graphs measured from the models, exact planning beats confidence ordering by .011--.033 on agreement with the model's initial scores. On MMLU, 32 randomized-order continuations with greedy tokens from a threshold-selected partial state end in its leading option in 95.6--99.2% of samples across four models. 

---
# Rethinking Abstraction in AI 

**Authors**: Filip Ilievski, Zeynep G. Saribatur, Claus-Christian Carbon, Robert L. Goldstone, Pascal Hitzler  

**Link**: [PDF](https://arxiv.org/pdf/2612.37879)  

**Abstract**: As AI systems, especially foundation models, become societally impactful agents, understanding their abilities and shortcomings becomes increasingly important. Today's statistical AI often learns patterns that fail to generalize to novel contexts, prompting renewed interest in abstraction. We argue that abstraction remains a key challenge for AI meant to empower users reliably, and that progress requires critically examining what abstraction entails. Specifically, four aspects that current AI leaves implicit should become explicit objects of modeling and evaluation: the levels at which abstraction operates, the purpose that selects among them, the ambiguity that keeps alternative interpretations open, and the interaction through which abstractions are revised. We view abstraction as a process of representational reorganization in which levels are constructed and invoked in context. Its purposes range from generalization and problem solving to explanation, communication, and creative exploration, and each goal shapes what an abstraction must preserve. Ambiguity plays a productive role, signaling where an abstraction can be further reified or contextualized. Finally, abstraction is abductive: it proposes, tests, and revises hypotheses about what matters, and interaction with others supplies the surprises and challenges that drive this revision. These observations point to a vision for AI that abstracts, requiring taxonomies of abstraction levels, new evaluation approaches, and methods that abstract productively in human-AI collaboration. 

---
# Multimodal Retrieval-Augmented Generation for Brazilian Regulatory Documents: A Case Study with Multi-Hop, Table and Image Questions 

**Authors**: Thiago B. Pereira, Maria Laura P. V. Lima, Frederico L. Strey, Elaine C. R. de Oliveira, Frederico G. A. Comério, Hilário T. A. de Oliveira, Thiago M. Paixão  

**Link**: [PDF](https://arxiv.org/pdf/2612.37853)  

**Abstract**: Retrieval-augmented generation (RAG) is a natural approach for chatbots that answer questions about public regulations. Normative collections, however, constitute a particularly challenging domain because they usually combine running text with tables and figures, and their answers often depend on relations among acts spread across several documents. This paper investigates RAG for the regulatory documents of a Brazilian federal agency. We propose a pipeline that combines typed chunks with contextual descriptions, hybrid dense and sparse retrieval suited to the identifiers of normative acts, and an optional knowledge graph in which acronyms and full names of entities are unified. To evaluate the proposed pipeline, we developed a methodology to generate questions according to different user profiles and built a benchmark of 200 questions in Brazilian Portuguese, including multi-hop and multi-intent questions and questions that depend on tables and images. The proposed pipeline and RAG-Anything significantly outperformed four additional baselines in all metrics judged by an LLM, with the largest gaps on questions that depend on tables and on hard questions. Evidence from the knowledge graph did not significantly improve either pipeline. 

---
# AdaGeoVLN: Selective Geometry Across Representation Depth and Navigation Time for Vision-Language Navigation 

**Authors**: Quan-Dung Pham, Anh Dao, Danh Vinh Le, Nguyen Viet Tri Pham, The-Anh Nguyen, Zhirui Dai, Yiyu Chen, Tuyen P. Le, Truong Nguyen, Quan Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2609.18789)  

**Abstract**: Vision-language navigation requires aligning language with visual observations while maintaining spatial understanding over time. Geometry foundation models (GFMs) expose intermediate representations throughout their hierarchy, but how navigation policies should use these features and retain historical geometric evidence remains unresolved. We introduce \method{}, a streaming VLN framework that addresses these questions across \textbf{representation depth} and \textbf{navigation time}. Hierarchical GFM--VLM fusion couples earlier, intermediate, and later GFM representations to successive policy stages instead of repeatedly injecting a terminal feature. Navigation-aware GFM memory retains historical VGGT global-attention KV states according to instruction relevance, geometric confidence, and transition novelty under a bounded per-layer budget. Retained states provide geometric context for subsequent observations before fusion with the policy. Across R2R-CE and RxR-CE, \method{} achieves strong performance using a single RGB stream without additional navigation-specific external data. Controlled ablations show that multi-depth coupling substantially outperforms repeated terminal-feature injection at matched fusion locations. Bounded navigation-aware retention preserves navigation performance while considerably reducing GFM-KV memory relative to larger-memory temporal retention. These findings support jointly examining the geometric representations exposed to the policy and the historical evidence retained for future inference. Code will be released upon acceptance at this https URL. 

---
# DEX: Parallel Depth Exploration for Speculative Decoding 

**Authors**: Weisi Yang, Zipeng Sun, Stephen Xia  

**Link**: [PDF](https://arxiv.org/pdf/2606.29223)  

**Abstract**: Autoregressive LLM decoding processes every generated token through the full layer stack, even though many tokens become available at intermediate depths. Existing lossless depth-adaptive methods exploit this redundancy by choosing a single non-final exit depth and verifying its drafts with the final-depth model. However, our measurements show that this selection-based strategy leaves substantial headroom: choosing an exit too late wastes computation, while choosing one too early triggers fallback and discards dependent drafts. We propose Depth Exploration Decoding (DEX), a lossless speculative decoding algorithm that replaces single-depth selection with parallel exploration over multiple candidate depths. At each commit position, DEX validates candidates against the final-depth reference, commits the final-depth token, and collapses the exploration lattice to retain only reusable branch states. This expand-commit-collapse procedure preserves equivalence to standard autoregressive decoding while reducing the latency of generating each token. Across early-exit-trained and standard LLMs, DEX outperforms representative depth-selection baselines and achieves up to 61% higher decoding speed than the strongest depth-selection baseline. Moreover, DEX improves as the explored depths become finer, showing that parallel depth exploration provides a scalable way to exploit the underused depth axis of LLM decoding. 

---
