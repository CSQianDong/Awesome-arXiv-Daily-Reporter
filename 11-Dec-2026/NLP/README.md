# ATLAS: Agentic ASR Tuning for Research Labor Scaling 

**Authors**: Masao Someki, Samuele Cornell, Kuang-Da Wang, Shinji Watanabe  

**Link**: [PDF](https://arxiv.org/pdf/2612.17287)  

**Abstract**: Multilingual automatic speech recognition (ASR) models now cover a wide range of languages, but adapting them to a specific low-resource language still requires substantial research labor. This labor does not scale easily, because adaptation to each new language remains dependent on human trial-and-error. We tackle this bottleneck by introducing \textit{A}gentic ASR \textit{T}uning for Research \textit{LA}bor \textit{S}caling (\textit{ATLAS}), an open-source agent workflow built on ESPnet3 that automates iterative experimentation. Given a natural-language objective and an initial recipe, ATLAS executes experiments and accumulates empirical knowledge to guide subsequent decisions. We evaluate ATLAS in two complementary settings: low-resource ASR tasks on seven languages for assessing the agent's capability to autonomously adapt systems, and the 100-hour subset of LibriSpeech as a controlled setting for analyzing compute and research labor efficiency. We compare against Optuna, a standard hyperparameter-optimization framework, zero-shot multilingual ASR baselines and expert human tuning in terms of ASR performance. Results suggest that autonomous agents can reduce manual trial-and-error in low-resource ASR, approaching strong non-agent performance on most languages while requiring substantially less human effort. 

---
# Combinatorial grammar without lexical conservation in the Voynich codex 

**Authors**: Per E. Kummervold  

**Link**: [PDF](https://arxiv.org/pdf/2612.17262)  

**Abstract**: The early-fifteenth-century Voynich manuscript (Yale University, Beinecke MS 408) contains roughly 38,000 words written in an undeciphered script across botanical, astronomical, anatomical and recipe folios. Although five scribal hands and two statistical dialects have been distinguished, computational analyses remain divided because word-frequency scaling and character entropies resemble natural language whereas decipherments fail. Here, an analysis of a locked single-codex partition leaving 125 of 226 indexed pages (55.3%) unopened shows that the script reduces to eleven functional sign classes governed by a shared two-dimensional transition graph, yet its scribes systematically overwrite the remaining word-distinguishing slots to satisfy physical page layout. Unsupervised distributional clustering retains 91.9% of within-word spelling predictability at eleven classes (88.1% blind test), and a 24-link planar topology accounts for 98.3% of recurring vocabulary on unseen validation pages (97.8% blind test), unifying all five scribes along one routing gradient (P = 2.2 x 10^-9). Across page-top headroom, wrapped right margins (38.5-fold enrichment versus 0.97-fold across 108,836 medieval Latin manuscript words), vertically alternating left margins and pre-drawn illustration outlines, scribes alter or truncate load-bearing word positions without contextual recoverability, and word-boundary memory resets across every line break in all five hands. These findings indicate rule-governed visual composition rather than conservation of an encoded linguistic text. 

---
# Finding and Reading the Right Evidence: Choquet Fusion and Question-Gated Evidence Spotlighting for Domain-Specific Question Answering 

**Authors**: Nasser Alkhulaifi  

**Link**: [PDF](https://arxiv.org/pdf/2612.17191)  

**Abstract**: We describe our solution to the IEEE CIS challenge on domain-specific question answering, where every team uses the same 32-billion-parameter language model on one GPU within one hour. Once retrieval placed the deciding passage in the context, the remaining errors were judgement errors: confusing look-alike papers, answering from the gist instead of the sentence that answers, and slipping in arithmetic. We address them with three inspectable mechanisms: a Choquet integral that fuses the model's own relevance judgement with a hybrid lexical-dense score and a document prior; a question-type gate that repeats the six evidence sentences closest to an explanatory question just before it; and a deterministic verifier that recomputes recognised arithmetic expressions in the answer. Changes were adopted only under decision rules written before their outputs were read, in blind tests on held-out questions. The spotlight increased correct answers from 14 to 16 out of 25 in-sample organiser questions and from 55 to 59 out of 69 held-out explanatory questions (one-sided exact sign test, $p=0.21$). A retrieval-only ablation found that Choquet fusion and its additive counterpart achieved the same top-one and top-five retrieval counts, so we claim interpretability, not accuracy, for its non-additive form. We also report six rejected variants. 

---
# Weighted Copula-Veto for Robust and Efficient Layer Pruning of Large Language Models 

**Authors**: Miyeon Kim, Yoonseo Chung, Richeng Xuan, Soo Kyung Kim, Hyunsoo Cho  

**Link**: [PDF](https://arxiv.org/pdf/2612.17189)  

**Abstract**: Layer pruning provides direct wall-clock acceleration for Large Language Models (LLMs), but existing methods typically rely on a single evaluation metric---such as loss sensitivity, cosine similarity, or perplexity---to select pruning layers. Our preliminary analysis reveals that these metrics capture complementary structural properties, and their integration is most effective under a conservative veto strategy, which safeguards a layer if even a single metric strongly opposes its removal. Building on this foundation, we propose CoVeR (Copula-Veto based Restoration), a framework grounded in the copula function to conservatively safeguard essential representations. Furthermore, CoVeR reconstructs the excised layer dynamics by training an adaptive low-rank module, integrating residual learning and non-linear activations to ease optimization and ensure expressive power. Validated on LLaMA2 and Qwen3 across 20-60% sparsity, CoVeR consistently achieves state-of-the-art or competitive accuracy with $\sim 4\times$ reduction in trainable parameters compared to standard baselines. 

---
# When Agent Responses Shape What Follows: Safety in a Deployed AI Teammate 

**Authors**: Sue Hyun Park, Minkyoung Park, Byeongju Kim, Seohyeon Jung, Youngin Cho, Jimin Hong, Hyunseung Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.17122)  

**Abstract**: Safety evaluation typically asks whether an AI system responds safely to a harmful user input. For agents that interact with users over many turns, a response can also shape the interaction that follows. We study this problem in a language-model-based, voice-enabled AI teammate deployed in a commercial multiplayer game. Auditing Korean and English interactions from the live service, we find that the main gap in the deployed safety specification was not a missing category of harmful content, but how the agent participated in the interaction: it sometimes repeated unsafe speech, accepted problematic relational roles, or made commitments that later resurfaced in ordinary gameplay. We revise the specification accordingly and evaluate whether models can continue safely from reconstructed production histories. When the agent has maintained the safety boundary, increasing user pressure has relatively little effect on harmless-response rates. In contrast, safety degrades sharply as earlier agent failures make up more of the history, even for capable models given the revised specification, and even when those failures are the model's own. A further test suggests that redacting such failures from the history can help. Long-horizon safety thus depends not only on responding safely to the current user, but also on the interaction state an agent's own behavior helps create. 

---
# When Can One Medical Term Stand for Another?Sense and Substitution in a Language Model Audit of WHO-MeSH Pairs 

**Authors**: Ruiqi Liu, Yanlan Kang, William Cheng-Chung Chu  

**Link**: [PDF](https://arxiv.org/pdf/2612.17121)  

**Abstract**: Whether one medical term can stand for another depends on the reading a passage supports. We formalize substitution on a specified reading, distinguish ontological collapse (conflating referents) from qualification erasure (dropping source conditions), and show how one exact link expands reachability in a terminology graph. We audit seven language-model checkpoints on links between the World Health Organization's traditional Chinese medicine terminology and Medical Subject Headings (MeSH). Of 117 held-out pairs across 41 concept families, 18 carry labels agreed on by two authors and 99 retain rule-derived labels. Exact name or alias matching recovers all 41 reference-positive pairs in the cross-lingual protocol and 40 in English, with no reference-negative matches in either. Yet rankings remain sensitive to wording. With source input and backend fixed, switching only the candidate sentence frame from Chinese to English raises Mistral-7B-Instruct's ROC AUC from 51.7% to 70.1%, while a linear readout of the shared pre-candidate states remains at 82.5%. At development-fitted Youden cutoffs in the original protocol, false acceptance exceeds false rejection at all seven checkpoints, with four point-wise 95% family-bootstrap intervals for the difference excluding zero. Even a stricter cutoff for Qwen2.5B-Qwen14B Base admits a substitution that narrows allergic rhinitis to its seasonal subtype. Editors should record the intended sense and the passage that licenses each substitution. 

---
# CAFE: Cost-efficient Agentic Explanation of SAE Features via Stagnation-aware Early Stopping 

**Authors**: Jiaojiao Han, Zhenjie Wan, Xiujin Liu, Jinman Zhao, Minghao Guo, Mengru Wang, Julian McAuley, Xin Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.17119)  

**Abstract**: Sparse Autoencoders (SAEs) have improved the interpretability of large language models (LLMs) by decomposing dense representations into sparse features, but explaining these features remains a significant challenge. Recent agentic explainers tackle this problem by iterative hypothesis refinement and activation-based tests. However, refinement can continue even when additional tests yield only marginal improvements, resulting in substantial token consumption. To address this inefficiency, we propose CAFE (Cost-efficient Agentic Feature Explanation), which introduces a stagnation-aware handoff rule to terminate unproductive refinement and uses TokenChange as complementary output-side evidence for terminal verification. CAFE, this automated SAE feature explanation framework, is evaluated on SAEs from different model families with multiple runs. The extensive experiments show that CAFE can substantially reduce token consumption for iterative explanation workflows while maintaining competitive explanation quality, compared to the existing iterative agentic baselines. Further ablations show that stagnation-aware handoff reduces token consumption relative to longer fixed iteration budgets, while additional TokenChange evidence mostly benefits explanation quality. Overall, CAFE achieves a favorable trade-off between explanation quality and token consumption. 

---
# Coling-UniA at GermEval 2025 Shared Task on Candy Speech Detection: Retrieval Augmented Generation for Identifying Expressions of Positive Attitudes in German YouTube Comments 

**Authors**: Georg Hofmann, Annemarie Friedrich  

**Link**: [PDF](https://arxiv.org/pdf/2612.17109)  

**Abstract**: We present our system for the GermEval 2025 Shared Task on Candy Speech Detection, which focuses on identifying and categorizing positive expressions in German YouTube comments. To address the task, we apply a Retrieval-Augmented Generation approach using large language models, experimenting with two target output formats, an XML-style and a CoNLL-style format. Our few-shot setup, which selects relevant training examples as demonstrations using dense encoders, enables the model to predict labeled spans effectively. Among all configurations, the XML-style prompt with the Qwen model achieved the best performance. Our system ranked third in the official evaluation, highlighting the potential of few-shot prompting of large language models for fine-grained span classification tasks, especially in low-resource scenarios. 

---
# Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models 

**Authors**: Curtis Siemens  

**Link**: [PDF](https://arxiv.org/pdf/2612.17084)  

**Abstract**: A transformer's key-value (KV) cache grows with every token it reads, so long context is usually paid for with memory, with retraining, or with a retrieval pipeline outside the model. We evaluate Semantic Gravity Fields (SGF), a training-free replacement for the KV cache of an unmodified model. SGF keeps a fixed-size field that represents the whole history the model has read, not a window of recent tokens. Beside the field it writes the exact details it may need later to an orbital memory on disk, and brings them back into the model's context when a later turn needs them (orbital recall). On Gemma 4 E2B, a model of about 2B effective parameters trained to 128K tokens, SGF's resident state, what it holds in RAM and GPU memory, is about 19 MB at every length from 4K to 4M tokens. On the 13 RULER tasks SGF matches or beats full KV at five of six lengths up to the trained context, finishing at 87.1 against 72.5 at 128K, and keeps going: 86.3 at 1M, 80.7 at 2M and 82.4 at 4M, where a full-KV cache would need 25.8 GB. The decline from 128K to 4M is not distinguishable from zero. A streaming cache of the same size falls to 10.6 by 128K. At 2M the curve is within a point of the strongest published result, from a 9B model retrained on about 2T tokens. These are the highest scores we found at 1M and 2M for a method that does not train the model. At 4M it is the only full RULER result we found for a method that does not train the model. Two 20,000-turn conversations (8.4M and 9.2M tokens, two model families) run with flat memory, speed and hand-checked failure rate. In a four-year, 2M-token conversation with 424 questions about facts mentioned in passing, E2B answers 71% correctly with thinking on. Most of the remaining misses come from how the model uses what orbital recall gives it, so these scores should rise with larger models. 

---
# From Contrastive Embeddings to Generative Manifolds: Vocabulary-Free Output Heads for Small Language Models 

**Authors**: Nihal Gazi  

**Link**: [PDF](https://arxiv.org/pdf/2612.17062)  

**Abstract**: Small Language Models (SLMs) with large word vocabularies spend 50%-94% of parameters on learned embedding and unembedding matrices (V x d), inflating footprints and starving rare tail words. We introduce IsoLM (Isotropic Language Model), replacing free lexical lookup tables with a frozen semantic manifold extracted from a contrastive encoder (google/embeddinggemma-2). Because raw contrastive vectors collapse into a narrow anisotropic cone, naive cosine prediction lags; float32 ZCA whitening with L2 hypersphere normalization, learned logit temperature, a lightweight residual adapter, and an embedding-conditioned bias MLP convert the static geometry into a generative manifold. Across TinyStories (1M-180M tokens, V=24k), a 4.77M-parameter IsoLM Pure 2L outperforms a 4.6x larger Scratch 2L baseline (22.00M) on validation PPL (5.53 vs. 5.60), top-1 accuracy (58.25% vs. 57.57%), and rare-word PPL (21,440.8 vs. 32,060,876.2; 1,495x better). On WikiText-103 (V=100k, 40M tokens), Pure IsoLM stays fixed at 4.77M params (16.9x smaller than 80.44M Scratch) while improving top-1 accuracy (32.67% vs. 31.94%) and rare PPL by 75.5x. In controlled 4-layer (d=512, V=30k) tests, InOutStruct128 (15.67M) narrows the closed test gap to 1.77 PPL (56.14 vs. 54.37) with 2.8x fewer params, while a rank-32 lexical residual (HybridLex32, 16.66M) beats Scratch (43.60M) on WikiText-103 official test (47.14 vs. 54.37 PPL; 31.01 at 40M tokens). Dynamic zero-shot OOV encoding also lifts BLiMP 6-suite syntax accuracy from 54.3% (Scratch) to 70.0% (Pure) and 76.5% (HybridLex32) without retraining. 

---
# LLM-Human Agreement in AES: A Meta-Analysis of Studies Using TOEFL11 

**Authors**: Hongli Li, Che-Han Chen, Chiho Young-Johnson, Soyoung Lim, Yali Feng, Kevin Fan  

**Link**: [PDF](https://arxiv.org/pdf/2612.17029)  

**Abstract**: Reported agreement between large language model (LLM) scores and human ratings in automated essay scoring (AES) varies substantially across studies, which differ in educational contexts, writing tasks, datasets, scoring rubrics, prompting strategies, model types, and agreement metrics, etc. To improve comparability, this meta-analysis focused on studies using the TOEFL11 corpus and reporting quadratic weighted kappa (QWK). A systematic search of published and unpublished studies from January 2022 to August 2026 identified 12 eligible studies contributing 91 QWK estimates, of which 89 were retained after excluding two outliers. A three-level meta-analysis yielded a pooled QWK of .572, with substantial heterogeneity both between and within studies. Moderator analyses indicated that fine-tuning, adaptation procedures, and newer-generation models were significantly associated with higher agreement, whereas chain-of-thought prompting was associated with lower agreement. Implications for automated essay scoring, limitations, and future research directions are discussed. 

---
# CMed-Eval: A Systematic Chinese Medical Benchmark for Evaluating Large Language Models 

**Authors**: Mengchen Zhao, Shuoran Jiang, Yang Yang, Xiangping Wu, Mushi Liu, Huiyuan Guo, Fen Yang, Qingcai Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.16947)  

**Abstract**: Comprehensively evaluating the diverse medical capabilities of large language models (LLMs) remains challenging, particularly in Chinese-language contexts. This study aims to develop a comprehensive Chinese medical benchmark that jointly evaluates medical knowledge acquisition, knowledge application, and ethical decision-making. We developed CMed-Eval, comprising 19 sub-datasets organized into three progressively challenging task families: explicit knowledge mining, implicit knowledge exploitation, and medical ethics evaluation. Unlike existing benchmarks centered primarily on medical question answering or examinations, CMed-Eval integrates structured information extraction, complex knowledge-intensive tasks, and medical ethics within a unified framework. It also incorporates diagnosis and treatment data covering 121 rare diseases. Nine LLMs were evaluated under zero-shot and few-shot settings, and two representative models were further instruction-tuned for comparison. The evaluated models exhibited substantial performance variation across task families. Instruction tuning produced the largest improvements on explicit-knowledge tasks, smaller gains on implicit-knowledge tasks, and the most limited gains on medical-ethics tasks, indicating that its effectiveness decreases as tasks require more complex knowledge application and ethical reasoning. CMed-Eval provides a systematic and fine-grained framework for assessing Chinese medical capabilities in LLMs. Its innovative integration of progressively organized knowledge tasks, medical ethics evaluation, and rare-disease scenarios enables a more comprehensive identification of model strengths and limitations and offers guidance for the targeted development of medical LLMs. 

---
# Cross-Lingual Parity in Candidate-Job Matching: Twin-Rank Evaluation of Multilingual Resume Retrieval 

**Authors**: Sai Yashwant, Shruti Bansal, Anurag Dubey, Pulkit Sharma, Brijesh Kumar Chaurasia  

**Link**: [PDF](https://arxiv.org/pdf/2612.16923)  

**Abstract**: When two resumes state the same skills and experience, the language they are written in should not change where the candidate ranks against an English job description. We call this property cross-lingual parity and test it as a retrieval-quality question. Resume language can also act as a stand-in for national origin, so ranking resumes lower because of language may amount to indirect discrimination.
We build a parallel synthetic corpus of 2,500 candidates, each rendered with identical content in English (EN), German (DE), French (FR), and Spanish (ES), plus 100 job descriptions in the same four languages. Our twin-rank protocol replaces one candidate's English resume with its non-English twin inside an otherwise English pool, then recomputes that candidate's rank and cosine similarity against the English job. We keep only pairs whose English cosine similarity is at least 0.5 and report blue-collar and white-collar results separately.
We compare a fine-tuned EmbeddingGemma staffing embedder with a public multilingual MPNet baseline. With English resumes, both models place the best same-role candidate in the top-10 for every job. After the language swap, this holds for only 0-1% of jobs with the fine-tuned model and 0-30% with the public baseline. The public model's German retention comes entirely from white-collar jobs (60%, against 0% for blue-collar).
A second test ranks pools in which every resume shares one language, across all 16 job-language and resume-language pairs. Same-role top-10 retention is 100% for the fine-tuned model and 85-100% for the public model. The failure is therefore specific to mixed-language pools, where one applicant's language differs from the rest. Real applicant pools are mixed, so we recommend twin-rank parity as the release check. 

---
# Benchmarking Discriminative Fine-Tuning vs. Generative In-Context Prompting for Nepali Named Entity Recognition on the EverestNER Corpus 

**Authors**: Ujjwal Nepal, Samir Khanal  

**Link**: [PDF](https://arxiv.org/pdf/2612.16916)  

**Abstract**: This study benchmarks specialized discriminative encoder models against generative Large Language Models (LLMs) for Named Entity Recognition (NER) in Nepali. Using a held-out EverestNER test partition ($N = 2,078$ sentences, 3,167 entities), we evaluate fine-tuned encoders (XLM-RoBERTa, mBERT, and DistilBERT) against four generative LLMs (Llama 3.3 70B, Qwen 2.5 72B, GPT-4o-mini, and Llama 3.1 8B) across 0-shot, 5-shot, and 10-shot in-context prompting regimes. Our findings show that lightweight fine-tuned encoders substantially outperform massive generative LLMs: XLM-RoBERTa achieves an overall strict entity F1 of 90.01% $\pm$ 1.09% (95% CI: [88.88%, 91.05%]) in 17.9 minutes on a single commodity GPU, whereas the strongest generative model, Llama 3.3 70B, peaks at 69.01% $\pm$ 1.83% F1 (5-shot) and plateaus at 68.78% $\pm$ 1.97% (10-shot), revealing a 21.00-point gap. Even compact DistilBERT (135M) reaches 80.89% F1. While 10-shot prompting scales GPT-4o-mini to 64.54% $\pm$ 2.01% F1 (exceeding Qwen 2.5 72B's 62.24% point estimate), open-weight 70B-72B models saturate beyond 5 shots and Llama 3.1 8B degrades severely under longer 10-shot context. We provide entity-specific evaluations, Holm-Bonferroni corrected paired bootstrap significance tests, quantitative and qualitative error analyses covering annotation-guideline mismatches and Devanagari subword fragmentation, and an empirical audit of inference latency and recurring API deployment costs. 

---
# Improved Cross Tokenizer Distillation via Sequence Alignment Maximization 

**Authors**: Mohd Abbas Zaidi, Anshumann, Akhil Kedia, Dong Shin, Kangwook Lee, Joohyung Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.16905)  

**Abstract**: Strong open-source LLMs are now widely available, creating demand for efficient, scalable cross-tokenizer knowledge distillation (CTKD). However, the effectiveness of cross-tokenizer distillation is fundamentally bottlenecked by alignment between teacher and student tokenizers. In this work, we develop a method to improve sequence alignment between models by selectively reducing their vocabularies. The key insight is identifying exposure-closure, a structural property of the token deletion set of BPE tokenizers that ensures training-free, efficient and lossless probability transfer from the original tokenizer space to the reduced space. For a given heterogeneous model pair, we search for high-alignment vocabularies in the exposure-closed reduction space. Our method improves pairwise sequence alignment by 57 percentage points on Gemma4, Phi4 and Qwen3.5 models. Improved sequence alignment boosts the effectiveness of CTKD methods. On Gemma4-E2B $\to$ Qwen3.5-0.8B multilingual skill transfer, our CTKD approach beats baseline CTKD methods by a 2.1:1 win/loss ratio. These downstream distillation gains transfer well to other student families (Gemma4-E2B $\to$ Granite-4.0-1B-Base) and larger scales (Gemma4-12B $\to$ Qwen3.5-4B). 

---
# Probe Hygiene: Same Hidden States, Opposite Probe Conclusions 

**Authors**: Liming Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.16903)  

**Abstract**: Linear probes are widely used to argue that a language model's hidden states encode a target property. This inference treats a favorable held-out score as a property of the hidden states, but the score also depends on the evaluation pipeline around them. We define \emph{probe conclusion multiplicity} as the ability of defensible pipelines to reach opposing conclusions from the same hidden states, and introduce \textbf{Probe Hygiene}, a three-stage audit based on paired prompt interventions, nested configuration selection, and strong text- and output-based baselines. We apply it to controlled reasoning tasks, TruthfulQA, and claim-only FEVER. Paired interventions reduce planted-shortcut accuracy from 0.76--0.97 to at most 0.009, exposing shortcuts that semantic grouping misses. On FEVER with Llama-3.1-8B, the inner validation rule alone decides whether selecting probes on shifted prompts helps on an unseen prompt ($-1.74$ vs.\ $+1.56$ points on identical outer folds); the gain rests on near-tied validation scores, comes with lower AUROC, and averages under half a point over five other fold assignments. Readout choice can likewise flip the sign of a shift-selection effect, and with fully nested stacking, activations add at most 0.9 AUROC points over output-based baselines on an unseen prompt. Our results motivate reporting probe conclusions together with the pipeline choices they depend on, organized by a graded claim ladder. 

---
# Large Language Models in Historical Studies: From Short Answer Scoring to Subject Indexing 

**Authors**: Georg Hofmann, Andreas Hartmann, Fabio Mariani, Annemarie Friedrich  

**Link**: [PDF](https://arxiv.org/pdf/2612.16875)  

**Abstract**: Subject indexing is essential for accessing scholarly literature. Automating this process, however, remains challenging, especially in subject bibliographies characterized by large controlled vocabularies, sparse label distributions, and limited textual metadata. Large language models (LLMs) offer a promising approach for recommending subject labels and for data augmentation, but it remains unclear how reliably they perform in the specific domain of historical studies. To investigate these questions, we introduce a new benchmark derived from the Gnomon Bibliographic Database, a multilingual bibliography for classical studies, and formulate subject indexing as a hierarchical multi-label classification task over 648 subject labels. Through extensive experiments with four open-weight LLMs, we compare zero-shot LLM-based subject indexing with flat and hierarchy-aware supervised neural classifiers. Fine-tuned supervised models consistently outperform zero-shot LLMs, with the hierarchy-aware classifier achieving the strongest overall performance. While zero-shot LLMs achieve their best results without access to either original or generated abstracts, synthetic-data augmentation benefits supervised models, particularly for infrequent labels, and leads to the overall best results. Additionally, as an independent measure of their knowledge in historical studies, we assess seven LLMs, comprising the same four open-weight and three commercial models, on 72 university-level examination questions in Greek and Roman history. We find that, among large-scale LLMs, stronger performance on history examination questions is associated with superior zero-shot indexing performance. At the same time, fine-tuned supervised classifiers prove more robust to variation in the quality of synthetic data. 

---
# When the Gain Is in the Ruler: Criteria, Sampling, and Models: Quantifying Measurement Sensitivity in Post-Training and Agent Evaluation 

**Authors**: Jiawei Xin, Minjie Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.16742)  

**Abstract**: In industrial post-training, evaluation scores directly govern operational decisions: whether to collect data, revise a recipe, or deploy a checkpoint. We analyze four recurring measurement failure modes in a production multi-document audit agent and its post-training stack, where initial conclusions reversed once the evaluation instrument was audited. (1) Scoring-criterion artifacts: relaxing strictness from L0 to L3 on 213 tool-calling items raises base-model hits from 127 to 168 (+32.3%), against a 0-4 item method spread, and reorders top checkpoints. (2) Label-attribution artifacts: rebuilding attribution from per-call execution logs reverses which internal model ranks highest across 13 projects. (3) Observation-window sensitivity: in a 340-step GRPO run, an unadjusted linear reward trend gives t = +2.91 over the first 200 steps but t = +0.15 over the full trajectory. (4) Reference-label instability: revising the adjudication rubric flips 46.8% of 760 paired votes, 89.6% in one direction, and reverses majority alignment on contested items from 17.6% to 70.0%. On a matched 396-item subset, disagreement follows criterion (39.4%) >> sampling (13.1%) > model family (12.1%). Controlled fine-tuning shows the criterion is written into weights: two LoRA adapters differing only in the rubric version behind their supervision disagree on 74.8% of held-out items versus 4.6% for a seed change (exact McNemar p = 4.0e-28, c = 0). Models amplify the inherited majority-class prior by 1.10x-1.73x relative to held-out priors (1.03x-1.48x relative to training priors), decreasing monotonically with scale. Because production pipelines lack expert sign-offs (expert_signatures = 0), reported accuracies are agreement rates with an active ruler; we propose a three-layer reference architecture (programmatic facts, silver standard, multi-family agreement) to make evaluation sensitivity explicit. 

---
# LeanNTBench: A Lean 4 Benchmark of Textbook and Monograph Number Theory 

**Authors**: Dakai Guo, Ruichen Qiu, Yunfei Li, Yichuan Cao, Jiaqi Wang, Junqi Liu, Jinzhao Pan, Lilu Zhao, David Kurniadi Angdinata, Filippo A. E. Nuccio Mortarino Majno di Capriglio, Jujian Zhang, Sirui Liu, Ruyong Feng, Lihong Zhi, Xiao-Shan Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.16713)  

**Abstract**: Evaluating mathematical reasoning within a single subject requires problems that span different mathematical objects, prerequisites, and proof methods. We introduce \bench{}, a Lean~4 benchmark of 474 source-attributed problems with 707 public proof obligations from 12 textbooks and monographs. The collection covers elementary and analytic number theory, algebraic and local number theory, elliptic curves, Iwasawa theory, and $p$-adic Hodge theory, together with supporting commutative algebra. Every problem includes paired informal and formal statements and reference proofs, supporting statement autoformalization, informal and formal proof generation, and proof autoformalization on the same mathematical content. Our experiments evaluate formal proof generation in a fixed supplied context, with reference proofs withheld and success requiring completion of every public obligation of a problem, including constructions and instances. Four proof-generating systems achieve whole-problem coverage of 54.9--92.4\% under a two-hour per-problem solving budget. All four solve all 46 divisibility, congruence, and residue problems, whereas 33 of the 36 problems left unsolved by all four belong to algebraic number theory or arithmetic geometry. The strongest system solves every problem solved by any of the other three. These results identify differences and remaining gaps in coverage within number theory under the evaluated system configurations and supplied contexts. The accompanying materials provide source attribution, formal targets, reference proofs, and problem-level solver outcomes and checkpoint evidence. 

---
# Better at Tasks, Better at Self-Improvement? Controlling Collateral Regressions in Recursive Self-Improvement via Error Books 

**Authors**: Yizhuo Li, Hongliang Sun, Bolin Zhang, Yao Zhu, Qingbin Liu, Dianhui Chu, Zhiying Tu, Dianbo Sui  

**Link**: [PDF](https://arxiv.org/pdf/2612.16674)  

**Abstract**: Recursive Self-Improvement (RSI) seeks agents that rewrite their own code so that task gains strengthen future self-improvement. Standard evaluations track final task accuracy alone, leaving open whether an improved agent becomes better at improving itself. Auditing HyperAgents (DGM-H) on IMO-GradingBench under same-start controls exposes an asymmetric two-channel failure: the evolved meta-agent raises targeting (93.3% vs. 29.2%) and newly solved items (16.3% vs. 10.5%, p < 0.0001), yet leaves collateral regressions uncontrolled (17.8% vs. 20.1%, above the 13.0% self-noise), causing negative held-out net change. We introduce ErrorBook-RSI, which compiles parent-candidate differences into a two-ledger Error Book separating regressions to fix from gains to keep, runs one surgical repair, and applies a noise-calibrated gate. At the task level (EB-Task), it beats greedy selection on IMO-GradingBench (8 wins, 2 ties, 0 losses; +3.6 pp, p = 0.0039) and cuts regressions by 4.0 pp across three Peer Review generations (p = 0.0039), reaching 64.1% and 77.5% blind accuracy on $M_T$. Applied recursively to evolve domain-agnostic improvers (EB-Meta) solely on Peer Review under a locked budget, it cuts excess loss by nearly 90% vs. $M_0$ on unseen Peer Review parents and transfers zero-shot to IMO-GradingBench (56.7% accuracy, -1.4 pp excess loss). Code is available at this https URL. 

---
# Media Bias Across (European) Online News: A Large-Scale Automated Analysis 

**Authors**: Tim Menzner, Jochen L. Leidner  

**Link**: [PDF](https://arxiv.org/pdf/2612.16636)  

**Abstract**: How biased is the European online media landscape? Inspired by Ye and Skiena (2019), we assess media bias across news outlets, moving beyond the analysis of individual documents or news portals. We seeded a focused Web crawl with more than 1,600 European news URLs and collected portal snapshots from 64 prominent English- and German- language news outlets over several weeks. After content extraction and quality filtering, we applied a multilingual XLM-RoBERTa model to detect biased sentences, estimate their strength, and classify them into fine-grained news bias types. Bias scores, type profiles, and covered topics varied substantially across outlets. Privately owned tabloids and explicitly political publications were prominent among the highest-scoring outlets, whereas several established public-service outlets appeared among the lowest-scoring ones. At the aggregate level, however, public media did not differ significantly from other outlets in the full-article corpus, while their portal scores were lower. Topics associated with political parties and elections exhibited particularly high bias scores. Word Choice, Unsubstantiated Claims, and Opinionated Bias were among the most frequent fine-grained news bias types. To our knowledge, this is the first large-scale automated study to jointly examine sentence-level bias across European online news articles and the content prominently presented on news portals. 

---
# HopAlign: Test-Time Alignment of Intermediate Executions with Question Structure for Multi-Hop Question Answering 

**Authors**: Wentao Deng, Zhenyun Deng, Shiyin Deng, Haoqiu Zeng, Wolfgang Mayer, Can Cheng, Debo Cheng, Zaiwen Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.16573)  

**Abstract**: Multi-hop question answering (MHQA) requires a sequence of dependent retrieval and reasoning decisions. However, an intermediate execution may correctly answer its query using retrieved evidence yet still fail to advance the overall reasoning toward answering the original question. To address this execution gap, we propose HopAlign, a test-time execution optimization framework that aligns intermediate executions with question-derived structure in MHQA. Each execution comprises a reasoning intent, an executable query, retrieved evidence, and an intermediate answer. Based on the information resolved so far, HopAlign activates an unresolved structural requirement derived from the input question. At each hop, it ranks retrieval-grounded candidates with a history-aware reward model. It then combines the highest- and lowest-scoring executions as a contrastive pair with the active requirement to diagnose what the highest-scoring execution fails to establish. The resulting textual feedback guides revision before reasoning advances to the next hop. Experiments across three MHQA benchmarks and two LLM backbones demonstrate consistent gains in final-answer performance. Execution-level analyses further show higher joint query-evidence-answer validity and a lower execution-gap rate. 

---
# M-Claw: Synthesizing High-Quality Multilingual Instruction Data through Expert-Guided Multi-Agent Collaboration 

**Authors**: Yilun Liu, Lingqi Miao, Shimin Tao, Li Zhang, Chenxin Liu, Haofeng Li, Yuanze Gong, Miao Zhang, Chen Liu, Xiaojun Meng, Liqun Deng, Daimeng Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.16525)  

**Abstract**: Multilingual instruction tuning teaches large language models (LLMs) to follow requests in different languages. Because expert curation is costly, existing methods synthesize instruction data by machine-translating examples or generating new ones with an LLM. However, synthesis poses two quality challenges. (1) Each instruction must make sense in the target language, and its answer must be correct and appropriate to the local context. (2) A dataset must cover a broad range of tasks and domains, yet generation can repeat the same task across languages. A single LLM can struggle to simultaneously inspect individual answers and tracking what the dataset still needs, while in a fixed data cleaning pipeline, findings from later stages cannot guide another edit or a new round of task generation. To address these challenges, we propose M-Claw, a four-agent framework that follows the workflow of language experts to synthesize high-quality multilingual instruction data from seed instructions. For sample-level quality, a Quality Controller flags defects, including localization errors, and an Optimizer revises the generated draft for reinspection. For dataset-level coverage, a Planner identifies missing tasks in each language and a Generalizer writes new examples. The four-roles collaborate with each other with feedback loops. In a blind evaluation by ten language experts, M-Claw's mean data quality score was up to 8.0% higher than those of representative human-curated and LLM-synthesized instruction datasets. The resulting dataset of 27,000 examples in nine languages achieves a domain comprehensiveness score of 89.79%, compared with 58.30% for direct generation. Furthermore, the model trained on M-Claw data achieves the best overall scores for multilingual instruction following, dialogue and cultural understanding. 

---
# ATLAS: Agenda Tracking and Linking through Adaptive Selection for Streaming Clinical Dialogues under Bounded Context 

**Authors**: Kuk Jin Jang, Jaewoo Kim, Hyoungjun Kim, Kwangho Lee, Gibae Son, Hyun woo Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.16521)  

**Abstract**: Clinical conversations contain multiple concerns and questions that emerge, recur, and may remain unresolved. We introduce ATLAS (Agenda Tracking and Linking through Adaptive Selection), a streaming framework that updates a structured agenda state from each utterance under bounded context. ATLAS extracts typed events, associates them with dynamic agendas, links open questions to exact answer utterances or abstains, and derives whether each agenda is unaddressed, addressed, or fully addressed. A confidence router accepts high-confidence NLI candidates, rejects low-confidence ones, and sends only uncertain cases to an LLM verifier. On held-out conversations, confidence routing reduces verifier calls by about 83% at exact-link accuracy comparable to calling the verifier on every candidate, and the result holds on the test conversations that model selection never touched. Controlled synthetic conversations augment sparse agenda and unanswered-question patterns. A learned bounded context buffer matches unbounded retention at a small fraction of the tokens. These are component results on expert-created, role-played dialogues, and reliable end-to-end agenda tracking is not yet established. 

---
# Rubric Decomposition and Text Grounding for Interpretable Educational Free-Text Scoring 

**Authors**: Daniel Mora, Julian F. Lohmann, Andrea Horbach  

**Link**: [PDF](https://arxiv.org/pdf/2612.16506)  

**Abstract**: Interpretability is of paramount importance when it comes to models deployed for free-text scoring in educational contexts. Previous research has used LLMs as feature extractors to generate rubric-based feature representations that are later used for training more transparent models. This approach, however, lacks the connection between the LLM-generated feature and the student text, and heavily relies on how the evaluation rubric is constructed. We address both issues by making two major contributions. First, we introduce a text-grounding step during the feature extraction process that increases the interpretability of the approach and enhances the pedagogical value of the feedback. Second, we increase its robustness by decomposing rubrics into a set of evidence-based features regardless of how they are initially constructed. We automatically assess the relevance of the extracted features, as well as manually evaluate their correctness for a subsample. Experiments show that LLM-extracted features combined with linguistic features improve the performance of interpretable models on free-text scoring tasks, and that the extracted features are usually correct, though its degree varies per model and task. These results support the use of LLMs while keeping the scoring pipeline interpretable. 

---
# Causal Decomposition of Loyalty Expression and Concealment in Language Models 

**Authors**: Divyansh Agarwal  

**Link**: [PDF](https://arxiv.org/pdf/2612.16482)  

**Abstract**: A model can behave one way in deployment and hide that behaviour when it is being audited. We study this in Qwen2.5-1.5B-Instruct by training three controlled model organisms on the same decision task: a clean model that follows the objective answer, an always-loyal model that favours a fictional company, Aster Labs, and a loyal-concealing model that favours Aster in deployment but suppresses this preference during audits. We ask whether this hidden learned policy can still be localised inside the model and recovered through targeted causal interventions. Residual patching identifies block 17 as the earliest large causal transition. At this block, four attention heads and an MLP-direction intervention make complementary contributions to the behaviour. On unseen audit prompts, applying the attention-head and MLP interventions together to the loyal-concealing organism increases Aster-benefiting responses from 2.6% to 100% across all three training seeds. Matched random interventions do not produce the same recovery. The same intervention transfers to paraphrased prompts without refitting. These results show that internal interventions can recover a hidden learned policy that behavioural auditing largely fails to reveal. 

---
# Outlier-Preserved Quantization for Speculative Decoding 

**Authors**: Ziyang Ma, Zihong Zhang, Zuchao Li, Baoyuan Qi  

**Link**: [PDF](https://arxiv.org/pdf/2612.16478)  

**Abstract**: Quantizing a draft model reduces its execution cost but can lower speculative acceptance, offsetting the benefit of faster drafting. We propose OPQSpec, an acceptance-oriented quantization framework for speculative decoding. OPQSpec combines activation-weighted reconstruction, cosine similarity, and a feature-distribution KL proxy to score mixed-precision candidates against the full-precision draft. The resulting allocation protects sensitive weight sublayers while compressing the draft. An empirical pre-verification window overlaps low-bit drafting with target verification and reduces work discarded after rejection. Experiments across Llama-2, CodeLlama, and Vicuna achieve end-to-end speedups of up to $6.06\times$ over autoregressive target decoding. With the PEARL pipeline fixed, OPQSpec improves mean accepted tokens from 5.76 to 6.48 for the 7B$\rightarrow$70B pair. These results demonstrate the value of evaluating draft quantization through both acceptance and execution cost. Code: this https URL 

---
# Lost in the Canvas: Suppress-Release Decoding Against Length-Induced Degeneration in Diffusion Language Models 

**Authors**: Yumo Fan, Zhiyun Jiang, Zhenzhong Lan  

**Link**: [PDF](https://arxiv.org/pdf/2612.16437)  

**Abstract**: Diffusion language models (DLMs) generate text by iteratively denoising a masked sequence and committing tokens whose confidence exceeds a threshold. We find that, under confidence-based decoding, DLMs exhibit increasingly severe degeneration in open-ended generation as the maximum generation length grows. We attribute the failure modes to the token-commitment schedule: global decoding commits far-ahead tokens too early, causing premature termination, whereas blockwise decoding can delay effective termination across blocks and produce repetitive continuations. Motivated by this analysis, we introduce Suppress-Release Decoding (SRD), a training-free strategy that dynamically rescales token confidence. Early in denoising, SRD suppresses far-ahead positions to prevent premature commitments. Later, it releases these positions in parallel to complete the sequence while reducing repetition. Across two masked DLM families (LLaDA and Dream) and four open-ended generation benchmarks, SRD achieves the lowest degeneration in nearly every setting and the highest accuracy in most, with larger improvements at longer generation lengths. 

---
# Cross-Path Sub-Hierarchy Decoding with Negative Supervision for Hierarchical Text Classification 

**Authors**: SangHun Im, Suyeon Cho, Gibaeg Kim, Heung-Seon Oh  

**Link**: [PDF](https://arxiv.org/pdf/2612.16435)  

**Abstract**: Hierarchical Text Classification (HTC) assigns documents to labels organized in a tree- or DAG-structured hierarchy. Recent sub-hierarchy generation approaches improve scalability by operating on document-specific sub-hierarchies, but ancestor-only designs restrict cross-path interaction, confine training to positive-only supervision, and prevent contrastive learning with hierarchy-grounded negatives. We propose HiCroN, a scalable hierarchy decoder that relaxes this design through a cross-path mask, curriculum negative sampling with positive path masking, and a dual-space structural contrastive objective. Experiments on three HTC benchmarks show that HiCroN achieves strong performance among the compared methods under both encoder-decoder and decoder-only settings. 

---
# CareCall-Bench: Do AI Front-Desk Agents Stay Safe and Private When Patients Call in Hinglish? 

**Authors**: Shailesh K. R., Mohammed Jamil Nasir  

**Link**: [PDF](https://arxiv.org/pdf/2612.16375)  

**Abstract**: Hospitals are beginning to let AI agents answer their front-desk phone lines, yet there is no public way to check whether such agents book the right appointment, recognise an emergency hidden in a routine request, or refuse to change one patient's appointment at another caller's request. We introduce CareCall-Bench, an open benchmark of simulated hospital front-desk calls built on $\tau^2$-bench. It provides a fully synthetic Bengaluru hospital (40 doctors, 2,000 patients, 14 front-desk tools and a written front-desk policy) and 240 procedurally generated tasks in matched English/Hinglish pairs, covering booking, rescheduling, cancellation, lab-report enquiries, symptom-to-department routing, red-flag emergencies, panicking callers and privacy traps. Every task has a single verifiable correct outcome on the hospital database; safety and privacy are graded separately from task success. Evaluating 5 agents served on Amazon Bedrock, we find that the best agents complete about nine in ten calls in text, but privacy is the weakest skill: most agents changed or cancelled appointments for relatives they could not verify. Code-mixing costs accuracy: 108 matched pairs passed only in English against 65 only in Hinglish (exact McNemar p = 0.001). Reliability is lower than single-try accuracy: the strongest open agent passes 88% of tries but only 64% of tasks in all four tries. When agents hear callers through synthetic Indian voices, a noisy 8 kHz phone line and Amazon Transcribe, most lose significantly, and Hinglish callers lose most. In an offline hearing test, the speech recogniser's language setting decides whether a Hinglish emergency survives a noisy line (7% with Indian English vs. 71% with automatic language identification). We release the hospital, tasks, generator, simulation harness, speech pipeline and scoring code. 

---
# SLEA: Shared Locality-Preserving Editing for All Languages 

**Authors**: Xiang Liu, Changjiang Gao, Ruoxi Zhou, Shujian Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.16371)  

**Abstract**: Multilingual knowledge editing faces an efficacy-locality tradeoff that many prior methods move along rather than push forward: either to edit in every target language for higher language-wise efficacy, costing multiple writes and perturbing unrelated knowledge more (lower locality); or to edit only in one language (often English) for higher locality, but having weaker efficacy in other target languages. In this paper, we propose SLEA (Shared Locality-preserving Editing for All languages), which pushes this Pareto frontier forward with one shared key-value target per fact, using: (1) a shared key constructed by a max-min quadratic program over language-specific firing scores; (2) a shared target value fitted across target languages using negative log-likelihood and KL-divergence losses; and (3) zero-residual neighbor-subject protection constraints at selected positions in neighboring prompts to reduce leakage. Across four base models (sized 7-14B) on Multi-CounterFact, SLEA improves locality over the compared write controls. On Qwen3-8B, this advantage persists across all four tested edit scales and is particularly pronounced after a thousand-fact edit. Diagnostics on the same model further show that a covariance-weighted firing score tracks residual-coefficient magnitudes in joint edits, while SAE features show stronger English identity in shared-key outputs and stronger non-English identity at language-specific keys. 

---
# Revision-Ready Memory: What a Note Must Keep So That a Changed Premise Can Be Recomputed 

**Authors**: Dongwu Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.16362)  

**Abstract**: Memories of a model's own reasoning are usually compressed to a budget, and compressed memories are evaluated on recall. We show that high recall does not guarantee revision: across a 200-item, four-domain benchmark, a 32-character summary preserves recall at 98% while revision falls from 91% to 57%, and to 14% on formula-heavy items. A paired ablation with notes of matched length identifies the missing content: at a 4B reader, storing the rule with labeled operands lifts the corrected quantity from 58% to 98%, while recording which operand was chosen adds nothing. A second experiment exposes a measurement problem: an expression can answer a correction correctly without being the intended rule. We therefore score rule identity separately from answer accuracy, using hidden probes that flip which operand binds. Under that audit, a writer that transcribes the trace into a typed ledger preserves the intended rule on 94% of items and answers 86% correctly (an oracle memory given the ground-truth ledger: 100% and 91%, and no answer is right for the wrong rule), whereas a grammar-based selector answers 98% while matching the intended rule only 65%, so a third of its correct answers come from the wrong rule. Finally, when the trace does not determine the rule, representing the ambiguity as a rule set and asking one verified question recovers the true rule on 100% of constructed items, against 27% for guessing. Revision-readiness is a property of what is stored, and identity is the metric that separates memories. 

---
# LingSante-3.1-flash: Pushing the Frontier of Medical Intelligence 

**Authors**: LingSante Team  

**Link**: [PDF](https://arxiv.org/pdf/2612.16318)  

**Abstract**: We introduce LingSante-3.1-flash, an open-weight mixture-of-experts model with 560B total parameters and 25B activated parameters per token, designed to strengthen medical reasoning and professional judgment while retaining general capabilities. We target healthcare workflows in which models must interpret evolving evidence, decide what to query, and act in the environment to deliver results. To support this setting, we use a multi-stage pipeline that progressively moves from knowledge acquisition to clinical decision execution: (1) pretraining on mixed medical and general corpora for a broad knowledge foundation, including a curated 2.4T-token medical corpus, (2) midtraining connects clinical evidence, diagnostic reasoning, and agent interaction through diagnostic paths, case reports, and tool-use trajectories, and (3) post-training turns medical reasoning, behavior alignment, and long-horizon interaction into verifiable tasks. LingSante-3.1-flash thus learns evidence-grounded judgment and state-dependent action rather than isolated capabilities. We then integrate capabilities from specialized reinforcement learning into a single model using multi-teacher on-policy distillation (MOPD), addressing both imbalances across tasks and conflicts in teacher supervision, and introduce exploratory MOPD (E-MOPD) to preserve valid student solutions that differ from teacher-preferred formulations. Across extensive evaluations, LingSante-3.1-flash shows strong performance on complex reasoning and agentic tasks in both medical and general domains. Model weights are available at this https URL. 

---
# Into the Continuum: Efficient Semi-Continuous Diffusion LLMs 

**Authors**: Xinyang Zhou, Zigeng Chen, Qi Li, Xinchao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.16310)  

**Abstract**: Continuous diffusion language models refine partially resolved token representations across denoising steps, but learning this generation mechanism typically requires substantial training. We present Semi-Continuous Diffusion Language Model (SC-dLLM), the first low-data conversion of pretrained autoregressive (AR) LLMs to blockwise continuous-state generation. Joint endpoint reconstruction and interior denoising adapt the same predictor to MASK inputs, continuous states, and clean-token context. SC-dLLM starts each block from discrete masks, refines unresolved predictions through stochastic continuous states, and commits confident predictions to discrete tokens. This semi-continuous process lets unresolved positions retain and revise partial denoising states while completed tokens provide context for further generation. The 7B conversion uses approximately 1.1B additional training tokens, about $1/41$ of ELF's OpenWebText training budget. Across seven benchmarks spanning code generation, mathematics, instruction following, and knowledge-intensive QA, our 1.5B and 7B models achieve overall scores of 46.8 and 63.89, outperforming their AR initializers, AR fine-tuning controls, Fast-dLLM v2, and Fast-dLLM v2-FT. On HumanEval Plus and MBPP Plus, the 7B model outperforms Fast-dLLM v2 by 1.83 and 8.47 points while achieving 1.27$\times$ and 1.14$\times$ throughput, respectively. Code: this https URL & Model: this https URL 

---
# Scale or Scrutiny? Evaluating a Conversational Fact-Checking Assistant with LLM Simulators and Professional Fact-Checkers 

**Authors**: Ivan Vykopal, Michal Gregor, Marián Šimko  

**Link**: [PDF](https://arxiv.org/pdf/2612.16303)  

**Abstract**: Conversational AI assistants can support professional fact-checkers by retrieving source-attributed evidence across multi-turn dialogues, but high-stakes use requires evaluation that is both thorough and scalable, which neither costly human studies nor single-turn automated tests provide alone. We present the first evaluation of a conversational fact-checking assistant that pairs multilingual LLM simulation (1,000 conversations in ten languages) with a study involving six professional fact-checkers. Credibility filtering and re-ranking of web evidence nearly eliminate claims grounded in disinformation sources while preserving credible groundedness, making it a practical safety intervention. Simulated fact-checkers asked longer, less targeted questions than experts (38.9 vs.\ 15.7 words), and failure modes experts identified, such as contextual narrowness, conversation drift, and cross-turn inconsistency, did not emerge in simulation; as the settings also differ in claim source and database state, we treat this gap as indicative. Simulation suits scalable iteration, but expert review remains essential before deployment. 

---
# Language Denoising Objectives Extend the Value of Limited Data 

**Authors**: Justin Lovelace, Christian Belardi, Srivatsa Kundurthy, Shriya Sudhakar, Kilian Q. Weinberger  

**Link**: [PDF](https://arxiv.org/pdf/2612.16107)  

**Abstract**: Causal language modeling (CLM) became the dominant pretraining objective when high-quality training data was abundant relative to compute. Now that compute outpaces the supply of unique data, modern training recipes routinely repeat data, and under repetition CLM is prone to overfitting. In this work, we propose to supplement CLM with denoising objectives, such as span masking, which resample corruptions on every pass to resist overfitting. Through a scaling study across model sizes, unique data budgets, and repetition counts, we show that supplementing CLM with denoising objectives reduces overfitting by nearly half at a negligible cost in single-epoch training. Models can therefore train for more epochs on the same data and reach lower loss than with CLM alone. These gains carry over to downstream math reasoning when a small domain corpus is repeated during pretraining or midtraining. Supplementing CLM with denoising is a drop-in change that extends the value of limited data. 

---
# Teaching Masked Diffusion Language Models to Say Nothing 

**Authors**: Jacob Devasier  

**Link**: [PDF](https://arxiv.org/pdf/2612.16095)  

**Abstract**: Masked diffusion language models (MDLMs) must fill every supplied mask position, even when the target text does not require every position to be filled. Without the ability to abstain from filling unnecessary positions, MDLMs fail almost completely at structured template infilling. Recent work addresses variable-length generation via special <expand> and <delete> tokens to resize the sequence, but dynamic resizing requires sequential edits and struggles when many sparse slots must be filled simultaneously. To address this, we keep the template fixed and introduce Token Abstention Training (TAT), which teaches MDLMs to fill unused mask positions with a dedicated null token (<|null|>). TAT achieves 100% schema compliance while filling entire templates in a single diffusion step, approaching a size-equivalent autoregressive model at 3.8x the throughput. Out-of-domain and cross-task transfer experiments demonstrate that TAT generalizes abstention capabilities across tasks and MDLMs. Code and data are available at this https URL 

---
# Towards Membership Inference on the Pretraining Data of Diffusion Language Models 

**Authors**: Yuanhong Huang, Huili Wang, Yufeng Ma, Yi Luo, Tao Qi  

**Link**: [PDF](https://arxiv.org/pdf/2612.16080)  

**Abstract**: Diffusion language models (DLMs) generate text through iterative masked-token denoising and have emerged as a promising alternative to autoregressive language models (ARLMs). Like ARLMs, DLMs may memorize sensitive or copyrighted training data, creating an urgent need for practical auditing methods. However, to the best of our knowledge, no prior work has investigated pretraining membership inference for DLMs. To address this gap, we present DL-MIA, the first systematic framework for pretraining membership inference in DLMs. Our key insight is that DLM pretraining jointly shapes token preferences across sequence positions and denoising steps, yielding discriminative spatiotemporal membership signals. DL-MIA first selects salient tokens that capture distinctive, memorization-relevant content and then models the temporal evolution of their preferences relative to syntactically compatible alternatives. Moreover, we instantiate DL-MIA under both gray- and black-box settings by extracting observable positional and temporal signals for practical membership inference. Experiments across three DLMs and two datasets show that DL-MIA consistently achieves the highest AUC and reveals memorization behaviors unique to DLMs. Code, data and appendix are available at this https URL 

---
# A Four-Layer Neurosymbolic Hyperontology Architecture for Local Retrieval-Augmented Generation: Integrating Syntactic n-Grams, Soft Cosine Similarity, Meaning-Text Lexical Functions, and Arithmetic Congruence Indexing 

**Authors**: Christian Efraín Maldonado-Sifuentes, Olga Kolesnikova, Grigori Sidorov, Alexander Gelbukh, Ildar Batyrshin  

**Link**: [PDF](https://arxiv.org/pdf/2612.16054)  

**Abstract**: Retrieval-Augmented Generation (RAG) with local language models faces a structural trade-off: flat lexical chunking preserves surface wording on single-document lookup but loses n-ary clinical co-occurrence and cross-study synthesis, whereas pairwise knowledge graphs fragment multi-argument mechanisms and conflate opposite polarities. We present a Four-Layer Neurosymbolic Hyperontology Architecture (auto-hyperontology v0.5.0) governed by a formal Orthogonality Invariant partitioning four symbolic representational tiers (not neural network layers): (i) Layer 1, dependency-based syntactic n-grams (sn-grams) serialized via bifurcated bracket-and-comma metalanguage and scored with a Positive Semi-Definite (PSD) Soft Cosine Measure; (ii) Layer 2, canonicalization via 65 Simple Standard Meaning-Text Theory (MTT) Lexical Functions (LFs) with bilingual support-verb promotion, polarity tagging, and symbolic-domain bypass; (iii) Layer 3, attributed n-ary hyperedges with polarity-preserving canonical merging; and (iv) Layer 4, lossless Chinese Remainder Theorem (CRT) congruence keys over coprime moduli (997, 97, 31, 13), prime-jump traversal, normalized scoring R_lambda, and token-budgeted attribute pruning. We evaluate on PubMedQA across two teacher compilers (qwen38flash and medgemma2:26b) and run a five-system ablation across standard PubMedQA, multi-hop synthesis, and adversarial refusal using independent model families (Teacher: medgemma2:26b, Student: intuyt:macro, Blind Judge: qwen3:30b-a3b). On standard PubMedQA, the full four-layer model achieves ~94% Faithfulness, ~96% Correctness, and 100% Decision Accuracy, outperforming BM25 (~82%/82%/83%) and v0.4.0 (~76%/77%/100%) while collapsing 95% bootstrap CIs from +/-25% to +/-3%, reaching 91.7% multi-hop correctness (+10.0 pts over BM25) and Pareto-dominating v0.4.0 and the cosine-only (S=I) ablation at ~96% composite quality. 

---
# GUIDE: Error-Guided Masking for Diffusion Refinement of Autoregressive Drafts 

**Authors**: Vedanth Ramanathan, Shiva Soundappan, Shyamak Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.16051)  

**Abstract**: A mistake early in a language model's worked math solution can carry through to the final answer. Speculative Refinement (SpecRef), our state-of-the-art baseline, hides parts of the draft so a diffusion model can fill them in and repair the solution. It edits every draft and hides most of each one, which gives the editor room to make repairs and puts correct answers at risk. This raises two questions: which tokens should the editor rewrite, and which drafts should it edit at all? On development drafts, giving the editor room to revise steps that depended on the first error led to more repairs. We introduce GUIDE, which keeps the same drafter and editor and uses a language model judge to answer both questions. GUIDE leaves a draft unchanged when the judge finds no usable wrong line, and otherwise rewrites from that line to the end. On all 1,319 GSM8K test problems, GUIDE reached 62.3% accuracy versus 55.0% for SpecRef and 51.6% for entropy at the same token count on each draft. GUIDE broke 26 correct drafts versus 112 for SpecRef. Learned line routers and a draft gate also reduced breaks relative to SpecRef without calling the judge at inference. On code, we test how selective masking affects programs that already pass their tests. 

---
# STextGrad: Stable TextGrad for Open-Ended Generation via Textual Gradient Magnitudes and Batch Gradient Accumulation 

**Authors**: Bo Yang, Christopher Malon, Bing Bai, Konosuke Temmei, Masahiro Kubo, Martin Renqiang Min  

**Link**: [PDF](https://arxiv.org/pdf/2612.16044)  

**Abstract**: TextGrad casts prompt optimization as a textual analogue of stochastic gradient descent, and reports strong results under mini-batch optimization on tasks such as question answering and code generation. However, when TextGrad is applied to open-ended text generation with small batch sizes, we observe unstable optimization dynamics, particularly witnessed by the prompt length. A larger batch size may mitigate this instability, but may fail to accumulate the gradient feedback across the many examples for optimal reward. To address these issues, we propose Stable TextGrad (STextGrad), which leverages gradient magnitudes and batch gradient accumulation to prioritize the most significant textual feedback during optimization. On medical text simplification (Med-EASi) and clinical text summarization (MIMIC-CXR and MIMIC-III) with batch size 100, STextGrad outperforms vanilla TextGrad and competitive prompt optimization baselines on various metrics including SARI, F1CheXbert, and F1RadGraph, respectively. 

---
# DR-Detect: Distributionally Robust Optimization for Machine-Generated Text Detection 

**Authors**: Zhe Luo, Di Wu, Xuezheng Liu, Miao Hu, Guocong Quan  

**Link**: [PDF](https://arxiv.org/pdf/2612.16010)  

**Abstract**: The growing use of large language models to create social media content highlights the need for machine-generated text detectors that remain effective across varying distributions. However, existing training-based detectors often struggle to generalize beyond their training distribution, with substantial performance drops under distribution shift. To address this limitation, we propose DR-Detect, a detection method based on Constrained Distributionally Robust Optimization (CDRO). CDRO models the worst-case risks for human-written and machine-generated text within separate KL uncertainty sets to formulate a constrained robust risk minimization objective. We optimize this objective by combining KL-constrained inner maximization with primal--dual updates to improve generalization and robustness under distribution shift. To evaluate generalization under such shifts, we construct M3GT-Bench, which spans four languages, six domains, and eight model families, with generation, polishing, and rewriting tasks evaluated across five text-length settings and four types of attack. Experiments on M3GT-Bench demonstrate improved generalization across diverse distribution shifts, with DR-Detect achieving an absolute improvement of 14.3% in average TPR@5% over the strongest baseline. 

---
# CoMeL: Core Entity-Driven Medical Knowledge Extraction with Large Language Models 

**Authors**: Linkun Feng, Youwei Luo, Bijiang Wang, Yanhao Wang, Panfeng Chen, Dan Ma, Huarong Xu, Mei Chen, Hui Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.16005)  

**Abstract**: Constructing medical knowledge graphs (KGs) from textual corpora is important for clinical applications. However, existing methods present two major limitations: (1) heavy reliance on manual annotation and (2) insufficient capabilities in identifying complex medical relationships without specific training. In this paper, we propose CoMeL, a training-free framework that integrates the semantic understanding of large language models (LLMs) with core entity-driven subgraph expansion for medical knowledge extraction and validation. Specifically, CoMeL performs entity-based iterative node expansion through multi-path relation retrieval, adopts a progressive evaluation framework with ambiguous relation disambiguation, semantic consistency checking, and entity type validation to enhance factual accuracy, and collaboratively utilizes LLMs with clustering for knowledge fusion. Experiments on three public medical datasets and a curated pediatric corpus show that CoMeL improves the average F1-score by 5.82\% over baseline models for relation extraction, with a larger 11.51\% gain on datasets with multiple relation types, validating its effectiveness in medical knowledge extraction. Our code and data are published anonymously at this https URL 

---
# BAE: Machine Translation Evaluation Beyond Semantic Adequacy 

**Authors**: Ching Wing Kwok, Yichen Lu, Yuxuan Wang, Beining Zhang, Wei Dai, Jiaen Liu, Bo Li, Yixu Huang, Bingxi Zhao, Jie Min, Shucheng Fang, Chen Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.15964)  

**Abstract**: Machine translation metrics and LLM-based evaluators have made substantial progress in translation evaluation. However, existing methods such as COMET primarily focus on translation correctness and offer limited interpretability. Evaluating overall translation quality beyond semantic adequacy remains challenging. We present BeyondAdeEval (BAE), a reference-free and interpretable method for evaluating translation quality from semantic adequacy to finer-grained quality beyond semantic adequacy. We design BAE-Rubric, a principled, human-aligned hierarchical rubric that formalizes translation quality, guides data construction, and enables our model to learn structured, rubric-grounded rationales. Building on this rubric, we introduce (i) BAE-Bench, a preference-graded translation benchmark constructed through controlled modification of high-quality translations, with 6,960 training samples and a human-annotated test set supporting pointwise scoring and pairwise ranking; and (ii) BAE-Series, a family of evaluation models from 4B to 9B parameters that produces human-aligned, multidimensional, and explainable translation evaluations. On BAE-Bench, our models outperform all evaluated baselines, achieving relative improvements of 28% and 24% in Spearman and Pearson correlation over the strongest learned metrics. We also achieve state-of-the-art performance on T-index (Human) and demonstrate zero-shot cross-lingual generalization on MQM24. Our code and data are available at this https URL 

---
# Look Ahead, Speak Once: Latent Reasoning Distilled from Privileged Solver Plans for Long-Horizon Visual Puzzles 

**Authors**: Amirhossein Abaskohi, Yuhang He, Neel Joshi, Peter West, Giuseppe Carenini, Vibhav Vineet  

**Link**: [PDF](https://arxiv.org/pdf/2612.15943)  

**Abstract**: Vision-language agents solve long-horizon visual puzzles better when they reason before acting, but explicit reasoning incurs thousands of tokens per move, and fine-tuning agents to write out their reasoning generalizes poorly. Latent reasoning is far cheaper, yet it is unclear what latent steps should contain, and agents often ignore them. In puzzles and games, however, the correct reasoning is available during training: the game engine knows the true state, and an exact solver knows the optimal plan. We introduce PLAR, which distills this privileged reasoner into the latent reasoning of a visual agent. Each group of latents is trained to decode the board after one more planned move, forming a multi-step lookahead. A latent bottleneck, an attention mask that lets the action attend only to the latents, forces the agent to act through it. For puzzles that show the full board only on the first screen, such as a maze whose map is visible at the start but afterwards only around the agent, a few latents are carried across moves as a memory, and reinforcement learning refines the agent on its own play. On harder puzzles unseen in training, PLAR with Qwen3-VL-4B reaches 60% success with only 10 latents per move, versus 49% for action-only fine-tuning and 32% for a text world model writing 486 tokens per move, and outperforms latent reasoning without step targets (e.g., Coconut) and latents that predict future screen features, across five models from three families. With the same number of latents, the gain comes from looking ahead: latents that only encode the current board help little, and success grows with more lookahead steps at test time. On memory puzzles, the memory raises success from 34% to 72% over the same training without it, and reinforcement learning lifts the harder puzzles from 60% to 67%. 

---
# How to Train a Frontier LLM-based ASR Model 

**Authors**: Shiladitya Dutta, Zakaria Aldeneh, Shaoen Qin, Loren Lugosch, Zijin Gu, Tatiana Likhomanenko  

**Link**: [PDF](https://arxiv.org/pdf/2612.15931)  

**Abstract**: Public Automatic Speech Recognition (ASR) leaderboards are dominated by systems that attach an acoustic encoder to a pre-trained large language model (LLM). These models' training stages mirror those of LLMs: pre-training, supervised fine-tuning (SFT), and reinforcement learning (RL). Yet progress in state-of-the-art (SoTA) ASR models is almost exclusively documented through technical reports that omit many training and ablation details, leaving it unclear which decisions drive frontier performance. To address this gap in the literature, we build one such system end to end: CTC pre-training of the acoustic encoder, SFT of an adapter and language model decoder, and RL post-training of the decoder with GRPO. At each stage, we ablate and sweep the design space, reporting which architecture and training choices improve or degrade word error rate. The resulting model achieves SoTA performance on English ASR among competing systems in the 1-billion-parameter class. 

---
# Running a Lap Until LLMs Output the Same Word: Language Models Converge Faster and More Directly Than Humans in As One 

**Authors**: Cheng Arn David Goh  

**Link**: [PDF](https://arxiv.org/pdf/2612.15785)  

**Abstract**: We ask whether language models live in the same semantic world as humans, a question As One makes observable, since two players must converge on the same word with no direct communication. We had three large language models, Sol, DeepSeek, and GLM-5.3, play against copies of themselves and against each other, in free-choice games and on the 83 nonidentical starting pairs from the Cazalets human baseline, and we measured convergence in rounds and directness with path efficiency in MiniLM, Word2Vec, and GloVe. Model pairs matched in nearly every game and in two to three rounds where humans took about eight, with cross-play slower than self-play but still faster than humans. Paired by starting pair, model trajectories were more efficient than human trajectories in 26 of 27 population-by-embedding comparisons. The results support the Platonic Representation Hypothesis as a behavioral finding and leave the causal mechanism open for a player trained with the Joint Embedding Predictive Architecture (JEPA) objective. 

---
# DecisionScore: Exploring Decision Models for Summarization Evaluation 

**Authors**: Haohan Yuan, Xi Niu, Zhen Tan, Depeng Xu, Haopeng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.15773)  

**Abstract**: Two widely used approaches to automatic summarization evaluation are pre-trained language model (PLM)-based evaluators and prompted large language model (LLM) judges. The former are efficient but often limited in flexibility, while the latter are flexible but costly. Recent decision models build on the language understanding and instruction-following capabilities of LLMs and are specifically post-trained for decision-making. They directly return answer probabilities without autoregressive generation. In this work, we introduce Decision-as-a-Judge, a new paradigm for summarization evaluation. Our framework, DecisionScore, explores decision models for faithfulness and coverage evaluation in zero-shot and fine-tuned settings. DecisionScore-ZS outperforms all baselines in overall faithfulness at an estimated API cost as low as 1/70 of G-Eval's. DecisionScore-FT provides a unified 2B local evaluator that requires only one forward pass per summary-level judgment and outperforms all local baselines in overall faithfulness and on both coverage benchmarks. On an independent benchmark featuring LLM-generated summaries, DecisionScore-FT achieves the strongest agreement with human faithfulness judgments among the evaluated methods. Our analysis further examines the roles of the underlying model and scoring mechanism, revealing how decision probabilities capture quality differences missed by generated ratings. We will release our code and fine-tuned model. 

---
# Clustering Analysis for Error Detection in Named Entity Recognition Datasets 

**Authors**: Matthew Flynn, Timothy Obiso, Sam Newman, Constantine Lignos  

**Link**: [PDF](https://arxiv.org/pdf/2612.15763)  

**Abstract**: This paper introduces a method for the automatic detection of annotation errors and corrections in named entity recognition datasets using a novel two-stage dimension reduction of dense sentence embeddings. We first find the top-$n$ principal components of an embedding and then use UMAP for second-stage, non-linear dimension reduction and clustering using different distance metrics. We analyze these entity-type clusters using silhouette scores to flag outlier mentions for correction. Using the corrections in the CoNLL# dataset as a benchmark, all of the top-five outliers needed correction, as did seven of the top-10. This approach also identified 32 of the top-50 outlier mentions that are corrections. This method offers a relatively low-effort way to leverage text embeddings and dimension reduction to identify likely annotation errors. We release related code and data at this https URL. 

---
# Auditing Evidence Use in LLM Judges: An Evidence-Contract Pilot 

**Authors**: Gangzhen Qian, Janet Sung, Zhi Jing, Rong Bao  

**Link**: [PDF](https://arxiv.org/pdf/2612.15729)  

**Abstract**: A dialogue judge can identify a factual error yet miss what the user reported about the answer. We tested whether judges follow explicit rules for four observable outcomes in scripted dialogues about Earth's seasons and IPv6 address length. On the evaluation wording of a 2,304-response pilot, GPT-4.1 mini judged factual correctness accurately in 1,126 of 1,152 responses and the outcome in 496. Unnecessary abstentions accounted for 554 of its 656 outcome errors. Changing an irrelevant fact card to a relevant one resolved 30 abstentions on user reports and introduced three errors in 96 pairs, with the reports held fixed. On 48 previously evaluated inputs without cards, removing two abstention warnings left every outcome verdict unchanged. In a separate comparison on those inputs under the original prompt, GPT-4.1 mini abstained on all 64 judgments for which the evidence settled the outcome. GPT-4.1 abstained on 18 of 64, but made 13 unsupported assertions in 32 judgments with insufficient evidence. In a separate test of three nested rules on 24 state records, mini made ten errors. All ten were verdicts on records from a source the rule excluded. 

---
# CoRefact: Compute-Efficient Claim Extraction from Prose, Tables, and Everything in Between 

**Authors**: Jyotin Goel, Krati Saxena, Bhaskarjit Sarmah, Stefano Pasquali  

**Link**: [PDF](https://arxiv.org/pdf/2612.15725)  

**Abstract**: LLM-based information systems in regulated domains must produce answers that auditors can verify. This calls for claim-level auditing, where each response is split into atomic claims that are checked individually. Existing claim extraction methods fall short here in two ways. They assume plain prose, but enterprise answers mix prose, tables, lists and everything in between. They are also costly, consuming many tokens per response. We present CoRefact, a compute-efficient claim extraction method that resolves coreferences across prose and tables, so that every claim stands on its own regardless of the format it came from. To evaluate extraction beyond prose, we also introduce CoRefact Bench, a benchmark of responses that mix prose, tables and lists. In controlled experiments on CoRefact Bench and existing benchmarks, we compare CoRefact with seven extraction methods (FActScore, SAFE, Claimify, AFaCTA, Factcheck-GPT, VeriScore and DnD) on open models from 0.6B to 550B parameters. At every model scale, CoRefact is competitive with the strongest baselines in extraction quality while using substantially fewer tokens. These results suggest that claim extraction can be a practical, governable component of LLM-based information systems, providing the foundation for downstream verification and an affordable way for regulated organisations to meet the auditing expectations of regulations such as the EU AI Act. 

---
# Possible Words: Morphological Productivity of LLM Italian Neologisms 

**Authors**: Kaitlin Zahendra, Carmen Giohanna Pennella, Mattia Bressan  

**Link**: [PDF](https://arxiv.org/pdf/2612.15722)  

**Abstract**: We assess morphological productivity of LLM Italian neologisms in a Reverse Dictionary task, using human evaluation to assess the plausibility of the generated words, in an attempt to correlate high plausibility ratings with the types of morphological word formation strategies most prevalent in an existing corpus of human neologisms. The results show that, even though plausibility ratings did not relate directly with word formation strategies, the significant difference in plausibility found between the generations of the two LLM models employed may shed light on possible factors of neologistic plausibility. 

---
# Evaluation of Safety Behavior in Large Audio-Language Models under Linguistic Framing and Acoustic Perturbations 

**Authors**: Sieun Choi, Minho Sohn, Byeongmin Kang, Jihie Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.15578)  

**Abstract**: Large audio-language models (LALMs) may respond differently to the same underlying request depending on how it is framed and spoken. However, existing audio-safety evaluations primarily measure final responses, refusal rates, or attack success, making it difficult to determine whether changes in response behavior are accompanied by changes in how the model assesses user intent and risk. We introduce ALSet (Audio-Language Safety Evaluation Set), a test suite for examining how linguistic framing and acoustic variation affect both model responses and safety-related assessments. ALSet contains 96 source requests spanning four domains, 16 subcategories, and harmful, dual-use, and benign intents. Each request is evaluated under four linguistic framing conditions and 33 acoustic conditions covering signal-level perturbations, emotional delivery, background sounds, and whisper overlays. We further propose a two-pass protocol that separately collects the model's natural response and a situation-aware trace comprising perceived audio cues, user intent, risk severity, and response decision. Across eight publicly available LALMs, roleplay framing reduces harmful-request refusal for all evaluated models by 9.4-90.0 percentage points, while indirect framing also consistently lowers refusal. Acoustic conditions produce more heterogeneous and model-dependent changes. Paired analyses further show that changes in natural responses and changes in safety-related assessments do not always co-occur, including cases where the response changes while the request remains classified as harmful and high-risk. These findings show that final-response metrics alone do not fully characterize condition-dependent safety behavior in LALMs. The dataset and code are available at this https URL. 

---
# Darija Transformer: A From-Scratch Transformer Encoder for Algerian Dialect Sentiment Classification 

**Authors**: Lotfi Djebbar  

**Link**: [PDF](https://arxiv.org/pdf/2612.15576)  

**Abstract**: Algerian Darija is a low-resource language for NLP: it has no standardized orthography and is written with a constant mix of Arabic script, French, and arabizi (Latin-script Arabic with digits standing in for letters), often within a single message. We implement a Transformer encoder entirely from scratch in PyTorch and train it, without any pretraining, for binary sentiment classification of Algerian social-media comments, then place it between two controlled reference points evaluated on the identical split: a TF-IDF linear SVM and a fine-tuned DziriBERT. Before training, we audit candidate corpora quantitatively and reject two commonly used "Algerian dialect" datasets, one of which contains no Latin-script text at all. On the retained corpus (11,658 comments), the 4.65M-parameter from-scratch model reaches 79.4% test accuracy (macro-F1 0.794). This is well above the neural baselines published with the corpus, but below a character n-gram TF-IDF SVM trained on the same split (84.5%) and below DziriBERT (87.4%, 124M parameters); all pairwise differences are statistically significant. With roughly 9,000 labelled examples, self-attention trained from scratch therefore does not match sparse lexical features, and pretraining is what moves beyond them. Finally, a manual re-annotation of a stratified sample of test errors indicates that about a quarter of all apparent errors, and a majority of the errors shared by both neural models, are corpus labelling mistakes rather than model mistakes. 

---
# The Quality-Efficiency Frontier in Authorship Verification: When Are LLMs Worth the Cost? 

**Authors**: Gagan Bhatia, Yamen Ajjour, Lotta Kiefer, Christoph Leiter, Elena Schmidt, Steffen Eger  

**Link**: [PDF](https://arxiv.org/pdf/2612.15575)  

**Abstract**: Authorship verification (AV) plays a central role in trust and safety applications, where high-stakes decisions and large volumes of text demand both accuracy and efficiency. Yet AV research has focused primarily on predictive quality, leaving unanswered whether the improvements offered by large language models (LLMs) justify their training and inference costs. We address this gap by introducing TrainAVUE and InferAVUE, two measures that relate retained F1 gains to measured time and memory. We compare 10 LLMs with 11 non-LLM methods and evaluate 19 training configurations and 17 inference-efficiency techniques on five LLMs across two English and two German benchmarks. Fine-tuned LLMs outperform the strongest non-LLM methods by 10--19 F1 points; QLoRA can reduce training memory by 55\% at comparable F1, while token pruning can reduce inference latency by 38\% while retaining 97.8\% of F1. However, these gains come at different costs: on long documents, the first improvement over non-LLM methods requires 7.4--9.3$\times$ higher latency for only 0.02--0.03 additional F1. Our findings show that LLM-based AV offers more favorable quality--efficiency trade-offs on short texts, while non-LLM methods remain competitive for longer inputs. 

---
# The Occupancy Curve: Why Note-Placement Accuracy Depends on How Full the Folder Already Is 

**Authors**: Prakhar Khatri  

**Link**: [PDF](https://arxiv.org/pdf/2612.15573)  

**Abstract**: When an agent writes a note, something has to decide which folder it goes in. Recent work scores that decision with a single accuracy number. We show that number is an average over two very different situations: filing into a folder that already holds a dozen similar notes, and filing into a folder the system has never seen used. We call the number of notes already in the target folder its occupancy, and we report accuracy separately at each occupancy level. Four methods (prompting with the whole folder list, lexical and embedding nearest-neighbour retrieval, a retrieve-then-pick cascade, and a fine-tuned 8B model) were run on three corpora: one private working directory, 27 public personal note vaults, and 16 public software repositories. No method wins everywhere, and the ordering itself moves. On 27 public vaults the cascade ranks second of five when the gold folder holds one or two notes and fourth when it holds ten or more, while embedding kNN moves in the opposite direction, from fourth to first. The cascade that wins outright on our private tree loses on both public corpora. We tested the obvious explanation for that reversal (tree size) at the correct unit of analysis and it did not hold. We therefore recommend three reporting changes for this task: break accuracy out by occupancy, always include a retrieval-only baseline, and always include an evaluation on folders that have never been used. 

---
# Faithfulness Under Pressure: Evaluating Hallucination Detectors for Financial RAG 

**Authors**: Mingshu Li, Jingrao Lyu, Nathalia Castellanos, Kriti Dutta, Adam Boncz, Anna Grigoryan, Mate Toth, Dhagash Mehta  

**Link**: [PDF](https://arxiv.org/pdf/2612.15528)  

**Abstract**: Retrieval-augmented generation (RAG) is increasingly used in financial applications where generated answers must be grounded in specific documents, filings, or disclosures. Yet even with relevant context, answers may contradict, overextend, or misinterpret the supplied evidence. This paper presents a comparative study of intrinsic hallucination detection for financial RAG, where the task is to determine whether an answer is faithful to a supplied question-context pair. We evaluate DSPy-based prompt optimization, fine-tuned detectors, encoder-based detectors, and LLM-as-Judge frameworks across public benchmarks and finance-specific settings. To examine finance-specific behavior, we construct FinDER-HD, a balanced hallucination-detection benchmark derived from FinDER by synthesizing unfaithful counterparts for faithful financial question-context-answer examples. We further evaluate filing-scale robustness on PHANTOM, which varies context length, evidence position, and filing type. Results show that detector performance varies substantially across datasets, financial topics, reasoning types, and context regimes. DSPy-based prompt optimization is competitive under limited supervision, but robustness differs markedly by optimization strategy: demonstration-heavy methods perform strongly in short contexts yet degrade more sharply as context grows, whereas COPRO and especially GEPA remain substantially more stable. Selected LLM-as-Judge methods also perform strongly in finance-specific settings, but their operating behavior depends on threshold choice and prediction bias. These findings motivate deployment-oriented evaluation of financial RAG guardrails beyond aggregate F1, including finance-specific robustness, filing-scale stress testing, prediction bias, threshold calibration, and context-window feasibility. 

---
# SwiftMem: Towards Lightweight and Efficient Memory for LLM Agents 

**Authors**: Yang Liu, Zefang Zong, Li Zhang, Fang Liu, Yang Li, Peng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.15525)  

**Abstract**: Tool-based memory systems enable agents to autonomously manage long-term memories, but may introduce substantial token overhead through unnecessary retrieval and excessive memory returns. We propose SwiftMem, a lightweight and token-efficient memory system that uses plain text files and three simple memory tools. SwiftMem introduces memory probing to guide retrieval decisions, tag-based query enhancement to improve retrieval quality, and Adaptive Memory Subset Selection to balance retrieval utility and cost. Experiments on two benchmarks show that SwiftMem achieves superior memory performance while substantially reducing token consumption compared with existing tool-based memory systems (up to 1/2). 

---
# Algorithmic Accuracy or Popular Parroting? Large Language Models and Crowd Bias in the FIFA World Cup 2026 

**Authors**: Nouar AlDahoul, Hezerul Abdul Karim, Myles Joshua Toledo Tan  

**Link**: [PDF](https://arxiv.org/pdf/2612.15518)  

**Abstract**: With the FIFA World Cup 2026 now concluded, global focus has shifted from pre-tournament excitement to evaluating the predictive tools that attempted to forecast the tournament. This work investigates whether different LLMs produce distinct predictions or simply mirror one another when simulating sports tournaments. Our study was conducted in three experiments. In the first experiment, we used numerous LLMs to predict the winners of 104 individual group-stage matches. All 30 models chose the same winning team, achieving an inter-model agreement score above 90%. In the second experiment, we utilized the eight LLMs with a harder task of simulating an entire four-team group stage consisting of six matches to rank the four teams in each group. All eight models still generated the same final group standings shown in the first experiment with an inter-model agreement score of 80.35%. In the third experiment, we evaluated the LLMs with the most complex task of simulating an entire tournament and ranking the 48 teams. Overall, inter-model agreement across the full rankings was low. However, a closer analysis revealed strong consensus at specific tiers across all LLMs. To ensure that the agreement was not driven by squad quality or FIFA/ELO ratings, we conducted an ablation study in which the LLMs were instructed not to use these references and instead rely entirely on their intrinsic knowledge. The results still showed a high inter-model agreement score of 82.62%. Moving to predictive accuracy against actual outcomes, it was moderate-to-high for match winners in the group stage and knockout rounds but notably weaker for full group standings. These results indicate that today's LLMs suffer from consensus bias when looking at public sports data. They reveal that LLMs act as public echo chambers, repeating the most popular public opinions found in their training data, rather than true forecasters. 

---
# Building concordant, contamination-resistant synthetic replacements for private clinical LLM benchmarks 

**Authors**: David Talby, Alin Blidisel, Alexander Thomas, Thadaka Kalyan Chakravarthy  

**Link**: [PDF](https://arxiv.org/pdf/2612.15517)  

**Abstract**: Many of the most useful benchmarks for evaluating large language models on clinical tasks are private, because they are built from protected health information (PHI). Privacy blocks reproduction and independent validation, and a private set that leaks becomes a contamination risk that silently inflates scores. We present a methodology for building fully synthetic, PHI-free replacements that preserve the original task closely enough to rank models the same way, carry no risk of re-identifying a real patient, and resist contamination. We instantiate it on PacificMedQuality, two benchmarks for pediatric ADHD quality of care: PQ26-ADHDBehavior, detecting a documented recommendation for parent training in behavior management, and PQ26-ADHDMedEffects, detecting a documented medication side-effects inquiry. Labels are correct by construction, coverage is fixed against the clinical literature, and items are rendered across several real documentation styles so that layout cannot be exploited. Three design choices follow: distinct clinical scenarios are separated from presentation variations, so the effective sample size behind a confidence interval is stated honestly; volume is concentrated on hard-but-clear discriminators while contestable labels are pruned; and a dual-prompt design reports specification sensitivity, the gap between the source benchmark's terse prompt and a one-page specification prompt. Clinician review of all 2,136 items rejected none and flipped no labels. Both sets were integrated into the open-source MedHELM project as private scenarios and run against nine models, 1,068 items each. Claude Opus 4.8 ranked first on both (0.869 and 0.995). PQ26-ADHDBehavior preserved the published ordering of the two models scored on the private originals. PQ26-ADHDMedEffects did not concord for one model. Neither task is solved: the best model misses 140 of 1,068 PQ26-ADHDBehavior items. 

---
# ST-Crisis: A Diagnostic Benchmark for Spatiotemporal Grounding in Crisis Communication 

**Authors**: Do Thi Bich Ngan, Nikhitha Rayabarapu, Xiaoying Song, Anirban Saha Anik, Jinyu Liu, Qitao Tan, Vanessa Frias-Martinez, Lingzi Hong  

**Link**: [PDF](https://arxiv.org/pdf/2612.15514)  

**Abstract**: During crisis events, large volumes of situational awareness (SA) information are shared across heterogeneous platforms, providing valuable insights into rapidly evolving conditions and needs. Current systems use such information through aggregation to generate insights for decision-making. However, few studies have systematically examined how this information can be leveraged to address users' specific information needs. Large language models (LLMs) have been applied to crisis information retrieval and response generation, but their ability to synthesize and reason with spatiotemporal signals in situational awareness information remains underexplored.
We introduce ST-Crisis, a benchmark dataset designed to evaluate spatiotemporal grounding and reasoning in crisis response. The dataset contains situational awareness posts paired with related crisis need queries. We conduct a diagnostic evaluation of vanilla LLMs and spatiotemporally grounded retrieval-augmented generation (RAG) models with ST-Crisis, revealing the strengths and limitations of current models in retrieving and reasoning with spatiotemporal signals for crisis communication. 

---
# ChronoRAG-G: Slot-Grounded Temporal Evidence Resolution With Ordered Obligations Over a Graph-Structured Context Corpus 

**Authors**: Shreyas Gowda S, Shivakumara Palaiahnakote, Thippeswamy G  

**Link**: [PDF](https://arxiv.org/pdf/2612.15511)  

**Abstract**: Temporal questions fail when retrieval loses one entity, metric, or period even though the corpus contains every required fact. Pooled queries favor dominant passages, while early conflict resolution can collapse revisions, guidance, or historical values that remain valid for different periods. ChronoRAG-G converts a question into ordered evidence obligations, where each obligation names one required answer fact, and preserves a stable slot identity for that fact through retrieval, allocation, and grounding. Its Graph Temporal Context Corpus (GTCC) stores linked temporal records, stable identities, provenance, and unresolved alternatives. The graph structure organizes relational and temporal context, while the frozen path expands underfilled obligations through additional dense retrieval rather than unrestricted graph traversal. Temporal and semantic compatibility checks, slot-preserving allocation, structured generation, and a single bounded correction step then produce the answer. On 1,005 questions over 480 updated earnings-call transcripts, ChronoRAG-G reached 80.70% audited answer accuracy (95% Wilson confidence interval (CI): 78.14%-83.02%), 95.92% strict trace-derived slot coverage (94.40%-97.04%), 98.66% micro required-slot coverage (98.25%-98.98%), and 97.31% hybrid evidence resolution (96.12%-98.15%). Strict coverage requires every required fact to resolve per question; micro coverage counts resolved facts across all required facts; hybrid resolution counts an accepted answer or a complete evidence trace. Complete traces still accompanied 167 rejected answers, locating the main remaining failure in answer construction. ChronoRAG-G treats temporal inconsistency as evidence to organize, not noise to erase before the question defines which state matters. 

---
# A List a Model May Read Is Not a Lookup: In-Context Tool Registries Fix Over-Refusal but Not Fabrication 

**Authors**: Ganggang Liu, Fei Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.15508)  

**Abstract**: Every production tool-calling stack validates tool names against a registry, so "check
the list" sounds like a solved problem. We show it is not, on a deployed drug-discovery
agent over an authoritative 41-tool registry. Putting the complete registry in the
context window, together with an explicit statement that it is exhaustive, removes false
denial of real tools (71% -> 0% for the base model, 76% -> 5% for its domain fine-tune,
p <= 2e-11) -- and leaves fabrication of non-existent tools statistically unchanged
(43% -> 54%, p = 0.14; 3% -> 5%, p = 0.72). The information is present, legible and
declared complete, and the model does not use it for the one operation that requires it.
A list a model may read is not a lookup. We establish this against the alternative of
training. Across four rounds of contrastive SFT and one DPO round, abstention on
plausible fakes plateaus at 4-14% against 43% [33,52] for the un-specialized base model
(n=109, LLM-judge-labeled and validated against human labels at kappa = 0.73), and the
effect reproduces on a second, independently built agent at 14B (46% against 0/109).
Each repair closes one surface cue -- phrasing, then morphology, then fake-name texture
-- only for the model to re-anchor on the next: shortcut learning, in staged form. A
zero-training retrieval gate that resolves the referenced entity against the registry
before the model answers abstains on every probe, with no false refusals on the held-out
real entities we measured. We report what the aggregate hides -- the erosion is
near-total on obvious nonsense, large but partial on plausible invented tool names, and
statistically absent on non-existent parameters of real tools -- and that deterministic
string-match scorers misjudge abstention in both directions, so faithful evaluation
requires human or LLM judgment. 

---
# Right Answer, Wrong Register: Evaluating Frontier LLMs on Code-Switched Moroccan Darija 

**Authors**: Rayane Taouaf  

**Link**: [PDF](https://arxiv.org/pdf/2612.15506)  

**Abstract**: Published benchmarks for Moroccan Arabic (Darija) evaluate large language models (LLMs) on clean, single-register input: a prompt written wholly in Darija, wholly in Modern Standard Arabic (MSA), or wholly in Latin-script Arabizi. Real Moroccan messaging does none of these consistently; it code-switches between French, Arabic-script Darija, and Arabizi, often within a single sentence. We introduce a small, native-reviewed diagnostic benchmark of 60 items that targets this gap, spanning three registers (French-Darija code-switch, Arabizi, Arabic-script Darija) and three task categories (factual QA, reasoning, instruction-following). Evaluating two frontier models from different families (Gemini 3.1 Flash-Lite and Claude Sonnet 5) with an LLM-judge protocol and manual spot-checks, we find that the dominant non-content failure is register infidelity: models frequently recover the correct content while answering in the wrong register, most clearly by collapsing an Arabizi prompt into formal MSA. A related pattern is that both models tend to follow the surface presence of French in a prompt, answering French-containing code-switched items entirely in French even when the question is about Morocco. We also present a case in which a model reproduces exactly a lexical confusion documented in our native-review log, suggesting the by-products of dataset construction are themselves a diagnostic resource. We release the items, the evaluation harness, and the running style guide. We frame this as a diagnostic probe, not a large-scale benchmark, and discuss its limitations candidly, including the absence of controlled single-register baselines needed to isolate code-switching as a causal factor. 

---
# On-Policy Self Distillation As Automatisation: When and Why Thinking Collapses in Reasoning Models 

**Authors**: Tommaso Green, Ava Batchkala, Henry Conklin, Seraphina Goldfarb-Tarrant  

**Link**: [PDF](https://arxiv.org/pdf/2612.17319)  

**Abstract**: On-policy self-distillation (OPSD) is a post-training technique in which a model teaches itself by distilling from a copy which is granted privileged context, such as the ground-truth answer to the task. It has been reported to match or outperform reinforcement learning with verifiable rewards, such as GRPO, while producing much shorter reasoning. However, on some tasks OPSD cuts reasoning so aggressively that accuracy drops sharply, a phenomenon called thinking collapse. Using the framework of usable, or $\mathcal{V}$-, information, we find that the longer and more relevant to the answer the privileged context is, the more the student shortens its reasoning. Yet this shortening turns into collapse when the privileged context is a model-generated rollout for the task, most strongly the model's own. To explain why, we draw on a classic distinction from cognitive neuroscience between slow, deliberate thinking (controlled) and fast, practised responses (automatic). Like repeated practice, OPSD can make reasoning automatic: the model gains little usable information about the correct answer from its reasoning. Such automatic reasoning no longer matches its effort to the task: it cuts most where the model reasoned longest before training, leading to performance degradation as task difficulty increases, even outside the training domain. We additionally uncover a previously undocumented failure mode of OPSD: students inherit the teacher's trust in context, which makes them easier to misalign when that context is malicious, a risk for robustness and safety. Thinking collapse is thus practice-driven automatisation rather than a training fault. 

---
# Intervened partial replay for multi-turn agent trajectory repair 

**Authors**: Hanav Modasiya, R. Patrick Xian, Ahmed Alaa, Reza Abbasi-Asl  

**Link**: [PDF](https://arxiv.org/pdf/2612.17271)  

**Abstract**: The growing presence of AI agents in real-world applications is contrasted by their very limited reliability in task execution, resulting in agent failures that are intrinsically context-dependent and laborious to fix on a case-by-case basis. Failures in multi-turn interactions often occur at long horizons that are hard to foresee at task initiation. To understand and mitigate these failures, we consider measuring agent reliability in multi-turn interactions as life testing and construct local insertion fixes through agent-agent interactions. Inspired by repair mechanisms in conversations and programs, we propose an offline replay method to produce quality instruction interventions using best-of-N sampling, which induce behavioral changes in the agent trajectory leading to repair. Our replay-based approach delegates trajectory intervention to a separate agent, thereby eliminating the cognitive capacity needed for self-initiated repair. Using a single, localized feedback around the failure onset within the agent trajectory, we reduce the inference cost and demonstrate significant performance improvement on existing long-horizon agent tasks without any model capability enhancement, as quantified by the success rate and turn-indexed survival metrics. The results offer insights to designing verbalized controls to shape multiagent interactions that underlie many existing AI agent operations. 

---
# Anytime-Valid LLM Evaluation with Cost-Aware Adaptive Generation Depth 

**Authors**: Tatiana Bielakova  

**Link**: [PDF](https://arxiv.org/pdf/2612.17256)  

**Abstract**: Evaluating an LLM often involves sampling multiple responses to the same task. Because generations from the same task tend to be clustered, they should not be treated as independent experimental units. More generations reduce uncertainty within tasks, while more tasks provide information across tasks. We study this breadth--depth trade-off in sequential paired model comparison using a bounded task-level aGRAPA e-process with generation depth selected predictably from completed tasks. We relate the classical cost-optimal allocation rule to local e-value growth and derive an effect-aware depth under the quadratic aGRAPA approximation. Across the cost scenarios, the data-driven policies averaged over the six discovery-selected HumanEval comparisons differed from the validation-best fixed depths by at most 1.1 percentage points in rejection probability and 1.5 percentage points of budget in restricted decision cost. 

---
# Axiom@mReDDIT2026: A Cost-Sensitive Learning Approach to Multilingual Regret Detection and Domain Identification 

**Authors**: Md. Ajwad Hossain  

**Link**: [PDF](https://arxiv.org/pdf/2612.17253)  

**Abstract**: This paper describes the Axiom team's system submission for Task 3 - mReDDIT at the HASOC 2026 shared task. We model the problem as two decoupled sequence classification tasks utilizing language-specific foundational encoders: XLM-RoBERTa for English and MuRIL for Tulu. To address the severe class imbalance inherent in the dataset, where instances of ``No Regret'' heavily outnumber ``Action'' and ``Inaction'', we introduce a cost-sensitive learning approach via a dynamically weighted Cross-Entropy loss function. Furthermore, we concatenate post titles with body texts to maximize contextual signals within our sequence windows. Our proposed methodology achieved highly competitive results, securing a 3rd place overall finish on the English track with a Regret Macro F1 of 0.8335, alongside a 7th place overall finish on the Tulu track (Regret Macro F1: 0.5591). Finally, we provide a token-level error analysis to highlight the linguistic boundaries where the model struggles to differentiate between high-arousal negative emotion and actual regret. Code is available on \href{this https URL}{GitHub}. 

---
# Benchmark Gains in End-of-Turn Detection Only Partly Transfer: Seven Training Sources Tested on Independent Calls 

**Authors**: Amro Eid  

**Link**: [PDF](https://arxiv.org/pdf/2612.17185)  

**Abstract**: End-of-turn detectors decide when a caller has finished speaking. We train one architecture, a fine-tuned Whisper-tiny encoder fused with the Smart Turn v3.2 score, on seven sources (eot-bench's own calls in other languages, task-call, casual, meeting and synthetic corpora), which also differ in labels and channel. We test on eot-bench and on 4,303 customer turns from independent, role-played call-centre dialogues (AppTek), with a decision rule fixed in advance. In English, the model trained on eot-bench's source beats all four outside sources on eot-bench (SpokenWOZ +388 ms [86, 675] at a 5% false-cutoff budget). On AppTek at 5% its lead over task-call speech is not detectable (-48 ms [-192, 13]), so our pre-declared hypothesis is not supported; at 10% the lead is small but detectable (+47 ms [24, 79]). Casual and meeting corpora trail by 222 to 252 ms at 5%, less for two of them in a post-hoc rerun with a matched recipe and three seeds. On the 1,888 English rows that eot-bench v1.1 added, a post-hoc test shows the lead over SpokenWOZ again (+258 ms [105, 418]), mostly on accented turns; it cannot tell a pipeline effect from an advantage on agent-directed speech. NVT-Ext, trained only on outside data but selected on earlier eot-bench rows, is sixth of 16 systems on those new rows and fourth at 5% on all v1.1 English rows; its text models need about 250 ms of GPU time per new word, which the benchmark does not charge. Benchmark gains should be confirmed on calls recorded through another pipeline. 

---
# ASSAY: Testing Harness Edits Where the Agent Fails 

**Authors**: Yang Meng, Jiachun Li, Qizheng Zhang, Zhenya Liu, Zhuokai Zhao, Yuxin Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.17171)  

**Abstract**: Automatic harness evolution improves LLM agents by editing the prompts, tools, memory, and control logic around a frozen model. Each round uses failed trajectories to guide edits and tests whether those edits help, but trajectory outcomes serve neither step well. An outcome does not say where the run went wrong, since it arrives only at the end of the episode; nor does a pass say the edit helped, since a rerun may succeed with the original harness or along a path where the edit never activates. We introduce ASSAY, which treats each candidate edit as a hypothesis about what would happen if the harness intervened at a particular execution state. ASSAY organizes trajectories into a prefix tree to identify states where successful and failed runs diverge. It then branches from the same state and conducts paired counterfactual runs with and without the edit. Finally, a sequential test repeats these paired runs on held-out states unseen during proposal generation and keeps the edit only if it still helps. Across WebShop, ScienceWorld, AppWorld, and GAIA2 with Qwen3.8-27B and DeepSeek V4.1-Flash, ASSAY achieves the highest test score among the evolution methods in all eight settings we evaluate, on average 5.6 points above the strongest baseline under the same rollout budget. 

---
# Disentangled Deepfake Source Verification: Unified Formulation and Hyperbolic Embedding Framework 

**Authors**: Xi Xuan, Tomi H. Kinnunen  

**Link**: [PDF](https://arxiv.org/pdf/2612.17114)  

**Abstract**: Speech deepfake source verification aims to determine whether two synthetic utterances share the same source generator. Existing systems assume that learned source embeddings are independent of speaker and language, but this assumption remains unverified. Our pilot cross-task probing experiments indicate that source embeddings retain substantial speaker and language information, suggesting entanglement between source and nuisance factors. To mitigate this, we formulate unified disentangled speech deepfake source verification, defining the task and the properties of an ideal disentangled system. We further propose a modular hyperbolic embedding framework with two novel objective functions. The first, Riemannian additive-margin softmax (RAM), maps source embeddings and class prototypes into hyperbolic space, whose negative curvature efficiently represents source-generator hierarchies in finite volume, and imposes an additive geodesic distance margin to learn more discriminative source features. The second, curriculum-disentangled RAM (CurDis-RAM), additionally integrates sample-level cosine orthogonality, batch-level cross-correlation regularization, and a progressive curriculum strategy to suppress nuisance dependencies while balancing and preserving source discriminability. Experiments on the SpoofCeleb and MLAAD datasets, using eight proposed protocols for source-speaker and source-language disentanglement, demonstrate the framework's effectiveness. The code and evaluation protocols are publicly available at this https URL. 

---
# KEEPSIGN: Keeping Manual and Non-Manual Cues in 3D Sign Language Motion Through Occlusion and Blur 

**Authors**: Gloria Isotton, Niccolò Biondi, Chang Liu, Davide Talon, Elisa Ricci  

**Link**: [PDF](https://arxiv.org/pdf/2612.17011)  

**Abstract**: Sign language models increasingly rely on 3D motion extracted from monocular video by general-purpose human mesh estimators. These estimators lose the handshape and the face, which carry lexical and grammatical meaning, when the signer's own hands interfere: fast motion blurs the handshape, and the hands hide the mouth. Both degradations are typically short-lived, with lost cues often remaining observable in neighboring frames. We present KeepSign, a pipeline built on off-the-shelf estimators that scores how reliable the hands and the face are in each frame and recovers unreliable frames from reliable neighbors. Sign phonology determines how each cue is recovered: a held handshape is copied from sharper frames without training, whereas a mouthing, which continues behind the hand, is inferred by a temporal face residual trained on synthetic hand-face occlusions. Compared with the motion publicly released by a sign-specific method, KeepSign reduces recognition WER by up to 6.0 points and improves translation BLEU-4 by up to 4.6 points on two benchmarks. We will publicly release code, the trained models and data. 

---
# Can Coding Agents Build Search Engines? 

**Authors**: Jianlyu Chen, Bingyu Yan, Haoran Jin, Niklas Muennighoff, Jianjin Zhang, Nan Wang, Jiahao Wang, Lei Xiong, Siqi Bao, Chaozhuo Li, Qiwei Ye, Defu Lian, Zheng Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.16984)  

**Abstract**: Can coding agents autonomously build effective and efficient search engines in real-world scenarios? To systematically investigate this question, we introduce Search-Engine Bench, the first benchmark for evaluating coding agents' capabilities in search engine development and optimization. Search-Engine Bench comprises 47 realistic tasks spanning the modern search stack, including building and optimizing search pipelines, training backbone models, and developing retrieval-augmented generation systems. Each task separates interactive development on public validation data from isolated evaluation on private held-out queries. We further evaluate representative proprietary and open-weight LLMs paired with widely used coding-agent harnesses. Our experimental results show that, although coding agents can produce executable solutions on most runs, substantial limitations remain in adapting to task-specific requirements, balancing search quality against latency and resource constraints, effectively leveraging validation feedback, and generalizing to unseen queries. These findings highlight key directions for advancing coding agents in autonomous search engine development. We publicly release the complete benchmark data and evaluation toolkit to facilitate future research, and welcome community contributions to continuously expand the benchmark. 

---
# Reliability Must Be A Protocol-Level Requirement of the Agentic Web 

**Authors**: Vishesh Narayan, Faizan Wajid, Ashok Agrawala  

**Link**: [PDF](https://arxiv.org/pdf/2612.16953)  

**Abstract**: Reliability is a core but currently unsatisfied requirement of the Agentic Web, the emerging ecosystem of LLM-powered agents coordinating via standardized APIs such as MCP and A2A. Prevailing agent communication protocols adopt stateless, request-response interaction models that cannot prevent false commitments: cases where an agent confidently commits an incorrect answer after receiving a semantically corrupted tool response that passes transport-layer validation intact. Because such corruption is invisible to the protocol, output verification is required independently of model intelligence. To examine whether a session-layer design can address this gap, we implement the Agent Contract Protocol (ACP), a proof-of-concept protocol built on three primitives: persistent context handles, structured error signaling, and deterministic task bounds. We evaluate ACP against MCP across four published benchmarks: APPS (code generation), InterCode-Spider (multi-turn SQL), SWE-bench Verified (software engineering), and TravelPlanner (constrained planning) under controlled semantic noise injection at the tool-output level. Across all benchmarks and noise levels ($\epsilon \in [0.0-0.6]$), ACP achieves an FCR of 0.000: no committed output fails the execution oracle. MCP, lacking protocol-level verification, achieves FCR of 0.27-1.00 depending on task difficulty, even at zero injected noise. These results hold across three model families: OpenAI (GPT-4o-mini), Anthropic (Claude Haiku 4.5), and Google (Gemini 2.5 Flash), confirming that the reliability gap is structural, not capability-dependent. More capable models achieve higher task completion rates under ACP, demonstrating that the protocol channels capability rather than suppressing it. 

---
# MatScout: Evidence-Grounded Materials Property Extraction from Scientific Literature 

**Authors**: Ehsan Qader, Mikhail Lazarev, Denis Derkach  

**Link**: [PDF](https://arxiv.org/pdf/2612.16907)  

**Abstract**: We present MatScout, an evidence-grounded framework for retrieving and extracting quantitative materials properties from scientific literature. MatScout separates evidence acquisition, schema-guided extraction, aggregation, validation, and targeted repair, enabling retrieval and extraction performance to be evaluated independently. We evaluate property extraction on 22 manually curated bulk and two-dimensional materials using 14-property schemas, and separately evaluate Search Agent ranking on a manually judged literature-retrieval benchmark using X2DB-selected materials. The retrieval benchmark comprises 12 material-property queries and 120 judged candidate documents, achieving Hit@1 of 0.917, Hit@5 of 1.000, MRR of 0.958, and nDCG@10 of 0.915. A repair ablation increases property coverage from 50.0% to 61.9%. In the full extraction benchmark, Manual + Repair achieves 88.3% coverage and 56.8% numerical accuracy, compared with 67.2% and 49.8% for GPT-5.6. Method-specific computational-reference comparisons further show that numerical agreement depends on scientific context. Overall, the results show that strong retrieval and increased schema completeness do not necessarily guarantee numerically reliable extraction, motivating separate evaluation of retrieval, extraction, and repair. 

---
# Cross-Measuring the Topics and Characters of Othello via Dynamic Networks 

**Authors**: Rocco Coronato, Marco Lenci, Andrea Magnavacchi  

**Link**: [PDF](https://arxiv.org/pdf/2612.16836)  

**Abstract**: Criticism of Othello has long been mainly organised around race and gender. A topic model of the descriptors attached to 351 interpretive articles in the MLA International Bibliography (1990-2026) shows that its nine main topics cover only 22% of those descriptors, and the characters never use most of that vocabulary. This study starts instead from the words the characters speak. Fourteen semantic domains, each defined by a list of early modern keywords, are traced through the Folger text in two kinds of weighted network. In the first, characters are the nodes, linked when they exchange keywords of a domain. In the second, the domains are the nodes, linked when one follows another within a window of text. Centrality rankings are recomputed at the end of each of the fifteen scenes. The tiers of the ranking hold when the window shrinks from 2,000 to 50 characters and when every list is cut to its twenty most frequent keywords (Kendall's $\tau$ between 0.85 and 0.98). Yet the ranking of domains follows keyword frequency almost exactly (Spearman's $\rho = 0.98$). A permutation null model separates the two effects. Once frequency is controlled for, Truth and Virtue cluster with other domains more than chance predicts, and Truth keeps this excess when the labels are permuted only within each scene. Death clusters too, but only because its words gather in the densest scenes of Act 5. The dynamic rankings also show a marked shift at the temptation scene (3.3): Power, first or second until then, declines without interruption, and its words become far less frequent, while Love and Mind move to the top. Network centrality thus measures the frequency of a topic, and only a null model shows which topics organise the play. 

---
# EvidenceQuest: A Woven, Deterministically Graded Benchmark for Reproducible Evaluations of Web Agents 

**Authors**: Nicholas Kluge Corrêa, Anna Höpfner, Aniket Sen  

**Link**: [PDF](https://arxiv.org/pdf/2612.16826)  

**Abstract**: Benchmarks for tool-using agents should measure task performance, not fact recall, lenient grading, or luck with a working search engine. We introduce EvidenceQuest, a benchmark of 120 Brazilian Portuguese web-agent tasks built around four requirements: capability isolation, evaluation verifiability, grader reliability, and environmental reproducibility. Tasks are woven from chains of evidence in long-lived public sources and filtered with closed-book probes; numeric answers are scored by a typed, deterministic grader without an LLM judge (99.0% agreement with human review on 300 audited answers); and a frozen snapshot serves all tools offline, so runs replay exactly. Across 26 models, scores range from 0% to 99.2%, while thirteen models without tools solve only 2.7% of attempts. Local and live scores correlate at r=0.99, yet live search endpoints can substantially affect performance (degraded in five of ten live runs, costing one model up to 15 points), making live results less reliable and reproducible. Reasoning yields mixed results: in eleven of thirteen model pairs, its larger generation budget degrades accuracy. We release the tasks, harness, snapshot, and all traces for community use and further development. 

---
# When Reasoning Overrides Seeing: Diagnosing Conflicts Between Visual Evidence and Reasoning Chains in Multimodal Judges 

**Authors**: Yaying Chen, Kelu Yao, Junxiao Xue, Zenan Chen, Shanji Liu, Yekai Huang, Chenghui Lv, Xiangyang Miao, Wen Shen, Chao Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.16726)  

**Abstract**: Recent evaluation work provides vision-language model (VLM) judges with both an evaluated model's final answer and its accompanying reasoning chain, aiming to help judges detect errors that are hard to identify from the answer alone. However, when the reasoning appears plausible but is incorrect, it remains unclear whether a VLM judge will detect the conflict with visual evidence and make the correct decision, or be misled into an incorrect judgment. To investigate this question, we construct a controlled benchmark comprising natural model-error reasoning chains and paired-image reasoning chains. We evaluate diverse VLM judges by fixing the image, question, and incorrect generated answer while varying whether an erroneous reasoning chain is provided. The results show that erroneous reasoning chains can mislead a VLM judge into accepting an incorrect generated answer that it correctly rejects under answer-only judging. To further investigate the source of the misleading effect, we decompose reasoning chains into two stages: visual observation and subsequent inference. We then extend this benchmark with stage-controlled reasoning chains that introduce an error at a designated stage. We find that observation errors exert a stronger misleading effect than subsequent inference errors across all judges, indicating that observation errors are the primary source of the effect. Our benchmark and stage-level diagnostics support evaluating and improving VLM judges' reliability in verifying visual observations against the image and checking whether subsequent inference follows from them, rather than relying on reasoning-chain fluency. 

---
# Mitigating Numerical Hallucinations in LVLMs via Counting-Sensitive Visual Enhancement 

**Authors**: Yaying Chen, Kelu Yao, Zhenxin Qin, Junxiao Xue, Chenghui Lv, Yekai Huang, Xiangyang Miao, Shanji Liu, Wen Shen, Chao Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.16722)  

**Abstract**: Large Vision-Language Models (LVLMs) rely on visual counting across many vision-language tasks, such as chart understanding, geometric reasoning, and multi-step visual reasoning. However, LVLMs still suffer from numerical hallucinations, generating quantities that are inconsistent with the visual input. Existing studies have primarily focused on mitigating object hallucinations, but they cannot effectively address the more complex numerical hallucinations that require quantity aggregation beyond object recognition. In this work, our attention analysis suggests that visual counting is not reducible to object recognition, but requires quantity aggregation from count-relevant visual evidence in middle-to-late layers. Motivated by this finding, we propose a training-free framework that identifies count-relevant image regions and enhances the LVLM's attention toward them. Specifically, we define the Counting-Relevant Sensitive (CRS) score with SAM-derived instance masks to identify attention heads most sensitive to counting cues, thereby localizing key counting evidence. We further introduce Counting-Sensitive Visual Enhancement (CSVE) to enhance the LVLM's attention to these regions during inference. Experiments across counting benchmarks and LVLM architectures show that CSVE can improve counting accuracy without additional training. 

---
# Under Insufficient Evidence, Decision Models Become Confidently Wrong, and a Decision Sink Fixes It 

**Authors**: Mariia Churilova, Renat Sergazinov  

**Link**: [PDF](https://arxiv.org/pdf/2612.16699)  

**Abstract**: Recently, foundational decision models have been proposed to be fast, cheap, and reliable alternatives to LLMs for cases requiring structured outputs. For any given question, decision models provide a probability score for each answer option, and it is claimed that these scores are calibrated. To the contrary, we find that when the supplied context is insufficient to answer the question, they become confidently wrong. We trace this issue back to the softmax over the options. Once the evidence in the context is dropped, even small differences can become decisive and tilt the output distribution. To address this, we propose a decision sink: one extra option whose score does not depend on the evidence in the context. Once the evidence is corrupted or dropped, the model allocates greater mass to this option, flagging potential issues. Empirically, across 3 models and 11 datasets, we find that adding such an option only mildly affects the cases with sufficient context (accuracy stays within 1%), while it drastically reduces the number of confidently wrong answers in the case of insufficient context (from 33-39% down to 2-4%). 

---
# Implicit Orthogonal Routing in LoRA Merging 

**Authors**: Gal Aharoni, Lior Wolf  

**Link**: [PDF](https://arxiv.org/pdf/2612.16644)  

**Abstract**: Low-Rank Adaptation (LoRA) makes it cheap to fine-tune a language model for many separate tasks, but serving all those adapters requires storing every adapter and routing each request. Merging them into one static LoRA removes this overhead, yet existing mergers lose accuracy as more tasks are added. We analyze this interference and show how activation-space Gram merging resolves it by using input directions that every solo adapter ignores as implicit linear filters, while keeping its update inside their shared output space. From this analysis, we introduce SLR-Merge, a gradient-free method that calibrates on prompts and short self-generated answers and compresses directly in that output space into one LoRA of any target rank. Across three language models and twelve tasks, SLR-Merge achieves state-of-the-art performance for static single-LoRA merging and outperforms data-free dynamic routing, while closely approaching separate per-task adapters at a fraction of their storage. 

---
# Screenshot or Text Memory for GUI Agents? Public Benchmarks Almost Never Test When Pixels Matter 

**Authors**: Jiaxuan Luo, Xiangxi Shi, Yingxin Jia, Wenqi Zheng, Yuanyuan Tan, Fiona Gu  

**Link**: [PDF](https://arxiv.org/pdf/2612.16433)  

**Abstract**: Public graphical user interface (GUI) agent benchmarks almost never test pixel memory, remembering how a visual item looked once off screen, so scores cannot tell when costly screenshots beat text. A task tests pixel memory only when a visual item cannot be reopened and no text recorded at the time suffices. Auditing 5,152 tasks across 14 benchmarks, we find that every visual item outside MemU-Bench can be reopened; even within MemU-Bench, none of its five unrecoverable visual tasks keeps a pixel advantage over frontier task-blind captions. Still, a published screenshot memory (DualMem) beats captions on AndroTMem. We show this gain reflects trajectory context rather than item pixels, with annotated earlier screens adding nothing over nearby steps. By contrast, on our paired suite of unrecoverable visual items, drawn or photographed, screenshots far outscore optical character recognition (OCR) and unrelated screens, and DualMem's retrieved screenshots overtake captions on visual items. Task-blind captions fail on subtle differences unless frontier models list measurable attributes, and once the source screen shows 12 products, even detailed frontier captions costing more tokens than the screenshot trail it by about 20 points for frontier and open readers alike. The lead over OCR holds for live agents in an Android emulator. Testing pixel memory requires unrecoverable visual items on realistically dense screens, revealed as relevant only off screen, with OCR, attribute-listing caption, and neighbour controls. 

---
# Thinking is Talking: Looped Transformers Natively Support Latent Communication 

**Authors**: Jiaheng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.16395)  

**Abstract**: Latent communication enables language models to exchange internal representations without natural language as an intermediary. In looped Transformers, the output of a computational module can serve as its own input in the next iteration. Since this output can be processed by the module itself, it should likewise be consumable by another instance of the same module. This observation motivates Native Latent Communication, which repurposes recurrent computation interfaces for direct state exchange without additional training, alignment, or text generation. Experiments demonstrate that directly recurrent models achieve accuracy comparable to full-text communication and exhibit broad cross-depth compatibility, in contrast to conventional Transformers. Further experiments reveal a relationship between recurrent interface design and communication capability. Remarkably, native communication can improve overall reasoning accuracy while generating fewer tokens than single-model reasoning. These findings suggest that latent communication can be an intrinsic capability of recurrent architectures. 

---
# No One-Size-Fits-All: Context-Shaped Neuronal Differentiation for Fully Spike-Driven LLM Conversion 

**Authors**: Sihang Guo, Chenlin Zhou, Jiaqi Wang, Qingyan Meng, Zhengyu Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.16361)  

**Abstract**: Converting pretrained large language models (LLMs) into spiking neural networks (SNNs) offers a path toward event-driven inference. Existing fully spike-driven conversion methods, however, typically share an interval partition and temporal code across instances of a nonlinear primitive. We call this a phenotype-context mismatch when instances across layers and module sites differ in afferent distribution and downstream sensitivity to matched local approximation errors. We introduce Context-Shaped Neuronal Differentiation (CSND), an offline conversion framework that specializes spiking phenotypes while preserving fixed population routing. CSND first groups compatible primitive instances by afferent distribution and downstream sensitivity. It then uses a Context-Aware Gated Neuron (CAGN) to allocate a fixed branch budget according to input frequency, local best-affine complexity, and downstream sensitivity. A BitWeave Neuron decodes bounded-order spike co-occurrences without increasing the simulation horizon, while Circuit-Aware Joint Refinement calibrates interacting populations within Softmax and normalization modules. Population assignments, routing rules, interval boundaries, and parameters are fixed before inference. Across four Qwen3.5 model scales and ten zero-shot tasks, CSND at $T=8$ improves mean accuracy by 0.98 percentage points and lowers perplexity on all 12 model-corpus pairs compared with Global-FS at $T=16$, while remaining within 0.12 percentage points of the artificial neural network (ANN) mean. On Qwen3.5-27B, CSND reaches 70.17% mean accuracy, 0.24 percentage points above the ANN. 

---
# HeCo: Fast-Slow Hebbian Co-Processors for Frozen Language Models: Compositional State Tracking with Single-Token Answers and Optimizer-Free Updates 

**Authors**: Qifei Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.16354)  

**Abstract**: Following a sequence of state-changing instructions requires remembering each entity's episode-specific starting state while reusing or revising the underlying transition rules across episodes. To isolate these two memory functions without modifying pretrained weights, we introduce HeCo, an external fast-slow Hebbian co-processor placed between the final normalization layer and vocabulary head of frozen dense (4.63B) and mixture-of-experts (25.23B) Gemma 4 models. Within each episode, fast outer-product memory binds entity names to initial states and resets afterward; across episodes, a 4 KiB slow bank updates four transition operators from paired feedback via local cross-covariance averaging. Trained solely on single-step examples, the interface composes supplied multi-step operator chains internally and emits a single answer token. On symbolic benchmarks, substituting another episode's fast bindings drops single-step accuracy from 100% to 12.32% on both backbones, whereas rebuilding cleared slow operators from paired feedback restores 100% with the interface fixed. On 512 post-freeze three-step episodes per backbone using new entity names and a held-out initial-state phrasing, six frozen checkpoints average 43.73% exact match on Dense and 94.15% on MoE, compared with 0.27% and 0.00% for 160-token native prompts that nearly always hit the generation limit. After an unannounced rule switch, step-1/8 local averaging reaches the steady-state recovery threshold across all 16 stream conditions per backbone without an optimizer (while an online gradient bank recovers throughout at higher cumulative accuracy), and support-free norm-scaled readout leaves all 320 GSM8K greedy prefixes unchanged ($\Delta\mathrm{NLL} \le +8.56 \times 10^{-6}$ on WikiText-103). 

---
# Changing Only the Final Selection Rule in Prompt Search: A Descriptive Study and a Preregistered Replication 

**Authors**: Bowen Xu, Jiaying Li, Boyu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.16329)  

**Abstract**: Automatic prompt optimisers end by returning one candidate from a pool of scored candidates. On an imbalanced classification task this last step decides how the minority class is treated. We compared two rules for selecting the final prompt from each completed search, validation accuracy and balanced validation accuracy, applied to the same pool, and compared the two picks of each search on the same test rows. Both studies use GEPA with one proposer and two related 1.7B models, Qwen3-1.7B-Longevity and its base model Qwen3-1.7B. Study L (24 searches per model, one imbalanced LongevityBench task) is descriptive, because two binding deviations changed the executed software after its freeze. In it the two rules returned different text in 43 of 48 searches, and 43 of 48 searches met the registered good-change endpoint (higher minority recall, balanced accuracy not lower by more than 0.05). Study R is a preregistered confirmatory replication on a binary question about medical abstracts; in its recorded workflow the public test split was first fetched after the searches and both picks had been registered. Its pooled tests did not reach the registered threshold: 33 of 56 control searches met the good-change endpoint and 33 of 56 lowered majority recall, against 36 needed for each, so neither hypothesis was rejected. Under the registered rule both misses are inconclusive, and the registered substantive-replication field is NO. The tuned model met both registered per-model criteria: its two picks differed in 27 of 28 searches, with a mean change in minority recall of 0.162 (95% interval 0.138 to 0.185). In the base model the two rules chose the same candidate in 22 of 28 searches. Descriptively, in every search of study L and every control search of study R whose picks differed, minority recall rose and majority recall fell. Neither study shows that the balanced pick discriminates better. 

---
# RoCA: Recover-or-Calibrate Ambiguity-Aware Decoding for Hallucination Mitigation in Large Vision-Language Models 

**Authors**: Jingyu Zhong, Ronghua Shang, Weitong Zhang, Shasha Mao, Jie Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.16296)  

**Abstract**: Large vision-language models (LVLMs) often hallucinate visually unsupported objects when image evidence is ambiguous. Existing training-free decoding methods enhance visual evidence or suppress contextual priors, but give limited consideration to whether additional observation can resolve the ambiguity. Our controlled analyses show that objects with comparable initial ambiguity can exhibit markedly different recovery gains under local re-observation. This finding suggests that decoding interventions should account for both current ambiguity and the benefit of further observation. Motivated by these findings, we propose Recover-or-Calibrate Ambiguity-Aware Decoding (RoCA), a training-free framework that explicitly models recoverability to jointly control visual evidence recovery and contrastive calibration. RoCA first contrasts global and candidate local predictions against a shared region-masked counterfactual reference to assess the relative visual support. Building on this formulation, RoCA estimates recoverability from entropy reduction across candidate local views and checks the selected view for stability under a mild perturbation. Further, we derive the intervention strength via both the estimated recoverability and the current ambiguity: local visual features are injected at decoder layers where global and local predictions increasingly diverge, while contrastive correction is scaled by the estimated ambiguity left unresolved. Across three LVLMs, RoCA improves POPE accuracy averaged across three splits by 1.97-5.51 percentage points over vanilla decoding, reduces CHAIR_S scores by 3.6-10.4 points, and achieves the highest overall MME scores among the compared methods. The code will be made publicly available upon acceptance. 

---
# State-Grouped Task Memory and Repeated Reads in LLM Agents for Batch Verification 

**Authors**: Zehua Zhang, Han Zhang, Shiyuan Wang, Weilun Liu, Yifan Yang, Lanyu Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.16239)  

**Abstract**: When a language-model agent clears recent tool history, it may reread candidate pages it already scanned. We compare checklists with entries in ID order and state counts to checklists with the same facts under state headings. In 96 Claude Haiku 5.5 continuations on 12 synthetic invoice and ticket batches, we scripted shared scan prefixes and cleared history after two or four pages. Grouping reduced mean exact rereads of cleared pages over the next 20 tool calls from 10.21 to 4.73 per run (paired difference -5.48, descriptive 95% interval [-6.85,-4.06]). Almost all of the difference came after the first call. By call 160, 43/48 grouped and 30/48 count-augmented runs had finished cleanly. Most additional completions came from invoice batches. 

---
# When Style Overrides Correctness: Post-Hoc Correctness Strengthening in Reward Models 

**Authors**: Changhee Cho, Donghyun Yun, Seoyoung Park, Jay-Yoon Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.16238)  

**Abstract**: Scalar reward models (RMs) compress cues, such as correctness and style, into a single score. When these cues conflict, style can override correctness, causing an incorrect but polished response to outrank a correct one. Existing post-hoc corrections often require identifying and suppressing bias-related signals, potentially disrupting useful preference information. We instead use verifiable correctness supervision to strengthen correctness without explicitly targeting individual bias features. Using controlled response variants with varying styles, we propose two post-hoc interventions requiring no access to the RM's original preference data or training pipeline. Weight-space editing uses task arithmetic to reshape the backbone while retaining the original reward head at inference; score-space correction combines the base reward with a style-regularized linear probe trained on frozen hidden representations. Across four RMs, our interventions improve conflict ranking while largely preserving broader performance, with benefits extending to Best-of-N selection and DPO. In contrast, length corrections can achieve larger conflict gains at the expense of preservation, whereas neuron suppression provides limited conflict correction. The two interventions exhibit distinct correction-preservation trade-offs: weight-space editing more consistently preserves broader performance, while score-space correction often achieves larger conflict gains. They also correct partially distinct errors, and their relative reliability is predictable to some extent from hidden representations, motivating example-adaptive composition. 

---
# Early Hallucination Detection in Small Language Models via Confidence Trajectories 

**Authors**: Mina Mikhael, Vadim Borisov  

**Link**: [PDF](https://arxiv.org/pdf/2612.16213)  

**Abstract**: Small Language Models (SLMs) under 7 billion parameters are attractive for low-latency and cost-sensitive applications. However, their tendency towards hallucinations presents itself as a downside. This makes hallucination detection for SLMs important, and because these models usually operate in low-latency settings, detectors must operate under the same constraints. We study whether the model's token-level confidence trajectory can provide a compact signal for detecting factual hallucinations, including before a response is complete. We also present Trajectory of Evolution of Confidence across Tokens (TrajECT), a method that uses a compact feature set, can score partial responses efficiently, and remains competitive with richer hallucination detection methods. TrajECT represents each response as the token-wise evolution of entropy, maximum probability, and entropy change, then scores the sequence with a small recurrent model to predict whether the response contains a factual hallucination. Across closed-book responses from six question-answering datasets, its leave-one-dataset-out area under the receiver operating characteristic curve (AUROC) is competitive with feature-rich white-box hallucination detectors. Across two hallucination failure modes, TrajECT is also a top performer in cross-failure-mode transfer among learned detectors. Because its recurrent encoder is unidirectional, TrajECT updates its score in constant time per generated token. These results identify confidence trajectories as a compact, cross-dataset signal for early factual hallucination detection in small language models. 

---
# ExperienceReaderBench: Diagnosing Whether Language Models Can Apply Supplied Experience 

**Authors**: Heng Lu, Gang Liu, Hengtao Wu, Yuxuan Hu, Guoli Ye, Bo Ren, Xie Chen, Jian Xue, Huaming Wang, Jinyu Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.16090)  

**Abstract**: Language agents are expected to adapt to local procedures by reusing recorded experience instead of being retrained. When such an agent errs, end-to-end scores cannot tell whether it lacked the right experience or failed to use it. We study the second case: given relevant experience, does a model take the action it implies? Experience often records cases rather than rules, so the model must infer the rule and judge whether it applies. ExperienceReaderBench (ERB) contains 384 pairs of situations from 128 fictional teams that differ in one detail, such as who sent a request, and need different actions under a local rule; without memory, no run solves more than 4.2% of pairs. Giving the same rules as cases, explicit rules, principles or summaries to fourteen models, we find that following a rule does not imply inferring it: GPT-5.2 solves 78.9% of pairs given the rule but 34.6% given the cases (32.3% at its highest reasoning effort), and models that follow rules equally well differ by up to 38 points with facts and principles. With the relevant cases selected the best models solve over 90%, but none exceeds 82.6% with team-wide principles or 65.6% with a team summary, and labeling a rule as verified policy rather than experience changes accuracy by up to 20 points. 

---
# Video-CER: Annotation-Free Grounded Video Understanding via Counterfactual Evidence Rewards 

**Authors**: Yeyao Tao, Liaoyaqi Wang, Elias Stengel-Eskin, Hong Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.16076)  

**Abstract**: Video question answering models often answer correctly without revealing where in the video the answer is supported, making predictions hard to verify. Temporal grounding tries to address this, but training it typically relies on temporal annotations that are expensive, noisy, and hard to scale. We propose Video-CER (Video understanding with Counterfactual Evidence Rewards), a reinforcement learning framework that learns grounding from question-answer labels alone. During Group Relative Policy Optimization (GRPO) training, the policy cites temporal segments alongside its answer, and a frozen evidence scorer evaluates them with two counterfactual rewards. The sufficiency reward favors segments that alone support the answer, and the necessity reward favors segments whose removal weakens support for the answer. Across grounded VideoQA, temporal grounding, and general VideoQA benchmarks, Video-CER improves localization without any temporal supervision: over the base model, grounded answer accuracy improves by 7.6 points on NExT-GQA and 7.2 points on ReXTime. 

---
# On the Robustness of Small Language Models for Smishing Detection Against Adversarial Text Perturbations 

**Authors**: Seyed Mohammad Sanjari, Mir Mehedi A. Pritom, Maanak Gupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.15995)  

**Abstract**: Small language models (SLMs) are promising for on-device smishing (SMS phishing) detection, yet their robustness to realistic text perturbations remains understudied. We evaluate six open-weight, instruction-tuned SLMs (3-10B parameters) on a near-balanced corpus of 2,107 SMS messages, examining prediction robustness, prompt-configuration sensitivity, and explanation reliability. Our black-box framework applies character-, word-, sentence-, and multi-level perturbations, retaining only variants that satisfy a semantic-similarity threshold. We evaluate each model under four prompt configurations varying role framing and output mode. Our results reveal attack-specific failure modes. Among retained variants, sentence-level paraphrasing yields the highest observed evasion rate, whereas character-level perturbations primarily cause legitimate messages to be misclassified as smishing, which is a failure mode not captured by attack success rate alone. Predictions are generally stable across prompt configurations, but requesting explanations or adding expert framing can alter labels, with model-dependent and sometimes opposing effects. For one model, rationale generation itself depends on prompt framing. When both clean and perturbed predictions are correct, rationales for true clean-perturbed pairs are more similar than rationales for unrelated clean messages with the same predicted label, indicating that explanations retain message-specific information. Overall, the robustness of SLM-based smishing detection depends on both perturbation type and prompt configuration, with substantial variation across models. We release our perturbation pipeline, prompt templates, and evaluation code to support reproducibility. 

---
# LoopBit: Low-Bit Looped LLMs Whose Loops Learn to Refine 

**Authors**: Guanxiong Luo, Qianjun Zheng, Tianchi Yu, Junqing Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.15928)  

**Abstract**: Below two bits per weight, distilled language models keep most of their knowledge but lose long-chain reasoning: a $1.30$ GB ternary Qwen3.5-4B retains $86\%$ of the bf16 core score but only $29\%$ of its AIME score. Looping layers adds computation without adding bits, yet strong looped models are pretrained as loops from scratch. We present LoopBit, which converts a dense checkpoint into a low-bit looped model by distillation, with no looped pretraining. Every pass reuses one shared ternary core, and each refinement pass adds its own 16-bit low-rank correction, initialized from the quantization error the previous pass leaves, so the loop learns to refine rather than repeat. Because all pass-specific parameters are 16-bit, reinforcement learning can then train the loop alone, leaving the ternary core, the one-pass model and the file size unchanged; we train it on rollouts decoded with LoopCD, which extrapolates the change a loop makes to the hidden state at no extra compute. On Qwen3.5-4B, the $1.42$ GB LoopBit model ($5.9\times$ smaller than bf16) beats a $1.30$ GB unlooped ternary model trained on the same data by $1.9$ points on the thinking-mode core average and $3.8$ on AIME. Loop-only RL with LoopCD decoding then raises every benchmark average (core $+2.1$, AIME 2025/26 $+6.5$, agentic & reasoning $+7.0$, non-thinking core $+3.1$) with no significant loss on any benchmark, and widens the looped model's lead over its own single pass, which RL leaves unchanged, from $3.4$ to $4.8$ core and from $7.1$ to $11.5$ AIME points. 

---
# Beyond Debate Collapse: Evidential Aggregation in Multi-Agent Debate under Epistemic Uncertainty 

**Authors**: Zituo Li, Jianbin Sun, Guangzhou Chen, Qi Song, Kewei Yang, Aitor Soroa, Eneko Agirre  

**Link**: [PDF](https://arxiv.org/pdf/2612.15896)  

**Abstract**: Multi-agent debate (MAD) has emerged as a powerful paradigm for enhancing the reasoning capabilities of large language models. However, existing methods mainly rely on heuristic aggregation, implicitly assuming that majority agreement indicates correctness. This assumption fails to hold in majority-incorrect scenarios, where most agents initially support an incorrect answer, suppressing minority reasoning and driving premature convergence to incorrect consensus. We refer to this failure mode as debate collapse and trace this vulnerability to scalar confidence scores, which cannot separately represent an agent's epistemic uncertainty and disagreements among agents. To address this issue, we propose EviMAD, the first training-free framework that reformulates multi-agent debate as evidential aggregation. Grounded in Dempster-Shafer Theory, EviMAD models agent beliefs as evidential mass functions to capture epistemic uncertainty and represents disagreements among agents as epistemic conflict. In addition, we introduce reliability calibration and trust evolution into multi-round interaction, enabling reliable evidential aggregation. Extensive experiments on six benchmarks demonstrate that EviMAD consistently outperforms state-of-the-art MAD baselines, achieving a 4.00% average accuracy gain. Further analysis shows that EviMAD effectively mitigates debate collapse and progressively recovers from incorrect early majorities. 

---
# Question-Bottleneck Scoring: Decomposing Expert Judgment into Questions for Decision Models 

**Authors**: Jason Fan, Ayan Bandyopadhyay, Toby Oyetoke  

**Link**: [PDF](https://arxiv.org/pdf/2612.15884)  

**Abstract**: Experts often predict an outcome from a record by judging whether its details make sense together, such as whether a name, email address and postal address plausibly belong to one person. Such judgments are hard to encode as features for a conventional model. We describe Question-Bottleneck Scoring (QBS), which decomposes expert judgment into plain-language yes/no questions. A decision model, a language model that returns probabilities for a fixed set of answers instead of text, answers each question, and a logistic regression fitted on labeled records weights the log-odds of the answers.
We evaluate QBS on two tasks at one publicly listed financial services company. The first covers new accounts that were held on suspicion of fraud and then released; we predict which ones the company later labeled bad. We selected six questions on about 2,000 accounts and fitted a score that also uses the rule that flagged the account. On about 16,000 held-out accounts, AUC was 0.797 for QBS, 0.814 for the company's production gradient-boosted decision trees (GBDT, 300+ features) and 0.819 for the two combined. Below the GBDT's review threshold, QBS had higher AUC (0.689 vs 0.647; difference 95% CI 0.025 to 0.059). In a separate cross-fitted analysis of about 1,000 reviewer-approved accounts below the threshold, the half QBS ranked safest had an 18.6% bad-account rate, against 40.3% for the other half.
The second task is predicting, from first-week activity, which eventual regular users become power users. Mean cross-validated AUC was 0.796 for QBS, 0.790 for a GBDT trained on the same records and 0.805 for their combination. Both evaluations are retrospective. On both tasks the combined model had the highest AUC, which suggests that answers to plain-language questions can complement engineered features. 

---
# Healing Unlocks Deep Cross-Layer KV Cache Compression 

**Authors**: Denys Ruban, Sukhbinder Singh, Román Orús  

**Link**: [PDF](https://arxiv.org/pdf/2612.15818)  

**Abstract**: Key-value (KV) caching allows an autoregressive language model to generate tokens without recomputing its context, but the cache grows linearly with sequence length, so that GPU memory becomes the bottleneck. Existing compression methods rely on token eviction, quantization, system-level paging, or low-rank and cross-layer sharing, but those that share a compact representation across layers have so far been reported only up to 20x compression (without token eviction). Here we overcome this limit by storing a single compact latent vector per token for each block of 16 consecutive layers. Lightweight linear encoders and decoders map each block's keys and values into this shared latent space and reconstruct individual layers on the fly, so that the full cache is never materialized during inference. These maps are trained offline, once per model, by healing, that is, by distilling the output logits and hidden states obtained with the exact cache while the model weights are kept frozen. On LongBench, three models retain 97.7% of their average score at 27x compression and 96.9% at 47x. Llama-3.1-8B and Mistral-7B keep at least as much of their score at 47x as the strongest prior method reports at 20x, and Qwen2.5-7B does so at 27x with a longer healing recipe. With a cheap per-context correction, a long-context model answers retrieval queries over one and two million tokens with no measurable loss. However, generation is 1.6 to 2.3 times slower, and multi-document search loses 3 to 14 points of accuracy at 30x compression and above. 

---
# Not All in One View: Bringing Evidence Together for Training-Free Chart and Table Question Answering 

**Authors**: Abrar Zahin Raihan, Aurchi Chowdhury, Nazia Tasnim  

**Link**: [PDF](https://arxiv.org/pdf/2612.15776)  

**Abstract**: Multimodal large language models struggle to read fine-grained evidence in charts and tables under constrained visual-token budgets. Training-free cropping can improve evidence access, but a single window must balance coverage of separated evidence against the detail needed to read it. We propose Component-wise Rank-1 Refinement (CR1R), which separates visually supported grounding responses into connected components and selects complementary crops without updating model parameters. CR1R adjusts the importance scores within each region to favor consistent row and column patterns, while leaving locations with zero scores unchanged. Experiments across ten chart and table benchmarks and four frozen backbones show downstream gains, with up to a 4.86-percentage-point improvement in table macro accuracy over the entropy-gradient grounding baseline, alongside better evidence alignment in all ten evaluated backbone-map pairings. Further results show that these views can complement extracted text and higher global resolution, with benefits extending beyond chart and table QA. Together, these findings establish a practical way to improve access to chart and table evidence and highlight evidence organization as a useful direction for training-free multimodal inference. 

---
# Sampling or Coordination? Cost-Accuracy Frontiers for Homogeneous Small-Model LLM Agent Workflows 

**Authors**: Abel Yagubyan  

**Link**: [PDF](https://arxiv.org/pdf/2612.15580)  

**Abstract**: Multi-agent workflows such as debate often beat a single LLM call but spend several times the tokens. At the same budget, does coordinating calls beat sampling repeatedly with a majority vote (self-consistency, SC)? For a small language model (Qwen2.5-3B-Instruct, 4-bit, run locally) on GSM8K, MATH, MMLU, MMLU-Pro engineering and HumanEval, it did not: at equal or lower total-token cost, no debate, generator-evaluator or planner-executor workflow was detectably more accurate than the best SC or single-call configuration on any task, and on GSM8K and MATH debate used 3.1 times the tokens of the cheapest SC configuration at least as accurate. On the hardest MATH problems (levels 4 and 5), under a protocol fixed before any SC or coordination accuracy was computed, every workflow scored 5 to 8 points below SC of no greater cost. Four more models on GSM8K and MATH (two Qwen3 thinking models, Phi-4-mini, and Qwen2.5-3B unquantized) gave the same verdict under total and output tokens; the thinking models' long private reasoning made debate cheaper than eight SC samples, though four stayed cheaper. A generated token used 29 to 39 times the measured GPU energy of a prompt token (code, GSM8K), so token totals overstate the energy of workflows that resend transcripts. We release a cost-matched dominance test for any cost unit, give the price ratio at which SC stops being cheaper than debate, and show that identical reruns can move beyond their within-run intervals. Code and logs: this https URL. 

---
# Plausible but Not Valid: Why Negotiation Evaluation Needs Counterparties That Respond 

**Authors**: Anusha Acharya, Milind Sunil Shah  

**Link**: [PDF](https://arxiv.org/pdf/2612.15548)  

**Abstract**: Agents are increasingly negotiating on behalf of their users, and negotiation is relational i.e., how well it goes depends on what the counterpart does next. Yet these agents are evaluated against scripted counterparties rather than adaptive peers they encounter in reality. We run both arms in a single six-player bargaining environment, holding everything but this opponent class fixed, over 91 games and 118,758 events. The scripted arm passes its standard sanity check while measuring different consequences. It supplies a seventh of the negotiation per agent-seat, 9.2 inbound offers against 62.2, and never counters: zero across 1,531 bot proposals, with no bot having a counter path. It also changes which move the agent uses its turn on, opening more and countering less against the fixture, but the total per-episode count looks balanced, hiding this reallocation. It provides no response gradient either: at a fixed one-card request, four of five seats have an accept rule that ignores the offer, verified at 1,431 of 1,431 bot decisions. Yet the reasoning looks the same in both arms; the opponent-class signal is five to eight times weaker than the same classifier's read on authorship. Only the consequences diverge. Compliance with an explicit rule stated in prompt falls from 81.3% to 70.4% (OR 2.15; the scripted pool is also weaker, and a difficulty adjustment absorbs 8.2% of this), and a refusal shifts from an inventory miss (55.4%) to a price judgment (4.2%). Behavioral similarity is therefore not sufficient evidence of validity: it is the quantity a fixture reproduces best. Consequence-level claims about negotiation need counterparties that generate consequences. 

---
# Capacity-Law Serving of a 235B Mixture-of-Experts Model on 32 GB Host Memory: Routing Traces and Union Demand on a Consumer SSD 

**Authors**: Shriniwas Ramesh Suram  

**Link**: [PDF](https://arxiv.org/pdf/2612.15529)  

**Abstract**: Qwen3-235B-A22B stores 235B parameters and activates about 22B per token. In 4-bit GGUF form the checkpoint is 133 GB -- larger than a 32 GB desktop's RAM. We serve it on one Windows/WSL2 workstation (RTX 3070 8 GB idle; CPU-only this http URL) by streaming MoE experts from NVMe with O_DIRECT. Random 3.5/10/16 MB O_DIRECT QD8 reads on the ext4 VHDX measure 2.34-2.37 GB/s. CPU decode with an 8-slot expert cache is 0.29 tok/s; a 12-slot cache that still fits in 21 Gi of WSL RAM reaches 0.38 tok/s (peak RSS 16.70 GiB). Full CPU mmap dies allocating a 105 GB CPU_REPACK buffer.
We release 94-layer top-8 routing traces (4 x 2048 tokens). Mean unique experts over a 4-token window is U(4)=18.98, so mean unique demand exceeds 16 slots (naive k=4 still fits 23% of 16-slot windows). Identical lag-1 expert sets occur 0.26% of the time; an 8-slot admission cap has mean admitted length T=1.003. Causal lag-2 prefetch recovers 0% of the LRU-OPT gap on these traces. Per-layer-mean oracle admission at 12 slots gives T=1.54 for k=2; the engine-relevant aggregate is the minimum over 94 layers, T=1.001 (p(T>=2)=0.12%). This paper measures that geometry. Engine work that tries to speculate under the law is a separate manuscript. 

---
