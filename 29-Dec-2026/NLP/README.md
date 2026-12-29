# LexA: Scaling Language Model Adaptation Beyond GPU Memory 

**Authors**: Woomin Song, JB Kim, Daewon Choi, Saket Dingliwal, Jinwoo Shin, Aram Galstyan  

**Link**: [PDF](https://arxiv.org/pdf/2612.45385)  

**Abstract**: Parameter-efficient fine-tuning (PEFT) enables adaptation of pretrained language models, but scaling trainable capacity typically increases GPU memory costs. We introduce LexA, a CPU-backed lexical adapter that scales post-training capacity through a CPU-resident embedding bank coupled with a compact GPU-resident module. LexA selects informative lexical patterns from the adaptation corpus and integrates their embeddings into the frozen backbone through context-dependent gating. Predictable lexical addressing enables early prefetching and fine-grained CPU-GPU transfers, while sparse access and deferred optimizer updates enable efficient training with the embedding bank residing in CPU memory. On a synthetic biography benchmark, expanding the lexical bank from 4K to 128K entries improves QA accuracy from 26.65% to 88.76% while keeping GPU-resident adapter parameters fixed at 10.10M, outperforming BoRA's 71.81% with 43.59M parameters. LexA also improves knowledge acquisition on WikiDYK (33.63% vs. 25.64% for LoRA) and achieves comparable or better performance on downstream tasks. Scaling the CPU-resident bank from 16K to 256K entries maintains nearly constant training throughput with modest GPU memory growth. Code is available at this https URL. 

---
# Beyond Benchmark Scores: A Paired Audit of Acceptance and Correctness After Fine-Tuning Small Language Models 

**Authors**: Kinga Tshering, Sumon Das, Shahriyar Zaman Ridoy, Md. Samiul Alim, Azmine Toushik Wasi, Dong-Kyu Chae, Mohammad Ali Moni  

**Link**: [PDF](https://arxiv.org/pdf/2612.45380)  

**Abstract**: Fine-tuning can raise a benchmark score while lowering answer accuracy: on GSM8K, supervised fine-tuning (SFT) of Gemma 2 2B raises joint success, the share of responses that the evaluator both accepts and marks correct, by 9.11 percentage points, yet lowers extracted-answer accuracy by 10.89 points on the same questions. We introduce the Paired Acceptance-Correctness Audit (PACA), which pairs responses before and after SFT and tracks acceptance and correctness separately. Auditing 15 checkpoints (270M-8B) on three English benchmarks with 300 questions, and five of them on 600 further questions, we find that most of the measured gain is acceptance, which rises by 38.37 points against 7.84 for accuracy. Because part of the newly accepted output is wrong, accepted errors rise by 23.17 points. Net gains also hide previously correct answers that become incorrect, and the choice of metric can change the verdict on SFT. When five checkpoints are rerun with longer generation limits on two benchmarks, the rise in accepted errors is stable, but the pooled accuracy change turns from positive to negative; training on permuted labels leaves the acceptance gain intact but not the accuracy gain. We recommend reporting acceptance, correctness, and paired transitions together. 

---
# DSparse: Long-Context KV Retrieval for Parallel Speculative Decoding 

**Authors**: Jiakun Fan, Min Xiao, Jiahao Liu, Zhichao Liu, Neiwen Ling, Zhihao Jia, Dimitrios S. Nikolopoulos, Zijun Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.45354)  

**Abstract**: Parallel speculative drafters condition on target hidden states to propose multiple tokens in a single forward pass. As sequences grow longer, caching and attending to the full history of hidden states becomes increasingly expensive. Restricting the drafter to a local window bounds both costs but can exclude earlier passages that recur later in generation. We show that a small subset of target attention heads preferentially attends to positions whose subsequent tokens match the upcoming continuation. This signal is available before drafting begins. Building on this observation, we introduce DSparse, a parallel speculative drafter that augments local hidden-state conditioning with sparse retrieval from the target model's existing key-value (KV) cache. Four attention heads selected offline locate contiguous KV spans. DSparse aligns the rotary positions of the retrieved keys with the upcoming draft slots, allowing each draft layer to attend jointly to its local context and at most 32 retrieved entries per round. Across three target models, DSparse improves greedy mean acceptance length over DFlash 2 by 14.9%-21.2% and single-request decode speedup by 11.5%-19.2%, averaged over six long-context and agentic benchmarks. Our analysis on Qwen3.5-9B shows that accuracy improves most when matching continuations occur exclusively beyond the local window. 

---
# SWWC-BNF: A Computable Six-Writings Formalism for Chinese Word-Level Morphology, from In-Context Learning to Fine-Tuned Internalization in LLMs 

**Authors**: Li Weigang, Felipe Ofugi Hara, Ana Sofia Schweizer Silvestre, Jaqueline Vasconcelos Braga, Claudio Reis Rodrigues, Wellington Jonathan de Souza Rodrigues  

**Link**: [PDF](https://arxiv.org/pdf/2612.45349)  

**Abstract**: Large language models (LLMs) read Chinese compounds as subword tokens, leaving the relation between characters implicit: jisuan 'to calculate' and suanji 'to scheme' share their characters but not their structure. SWWC-BNF (Six-Writings Word Coding in Backus-Naur Form) makes this structure explicit, writing each compound as a tree of operators; with its character-level counterpart SWPC-BNF, it gives Chinese a recursive representation that is interpretable and computable. We present the complete v2.2 formalism, with 29 operators in four layers. In earlier work, commercial LLMs applied the grammar from a single prompt, and a pipeline with human verification annotated 3,000 high-frequency words with it. Here we ask whether a small open model can internalize the grammar in its weights. We fine-tune Gemma 4 E4B with LoRA on 8,016 trilingual examples, writing the notation with 44 dedicated tokens. On held-out human-verified words, item accuracy rises from 6.9% with the rules in the prompt and 35.7% with two worked examples to 64-67% after fine-tuning. The fine-tuned model learns the notation and applies its realization rules almost perfectly. It learns the semantic choice of operator only in part: on the analysis task, it is right on only 53-55% of unseen words. Most errors confuse operator families, as the untrained model does. Dedicated tokens, morpheme rationales and longer training do not change this beyond seed variation. Grammar-constrained decoding, better lexical data and a study of inter-annotator agreement are the next steps. 

---
# CodeWorld-Bench: Evaluating Code-to-Video Pipelines from Scene Construction to Video Synthesis 

**Authors**: Yunqiao Yang, Yuhao Liu, Jiale Yuan, Rongjin Guo, Dong Liang, Yanghao Wang, Ka Chun Leung, Yiling Kuang, Hongrui Wang, Rui Liu, Hongsheng Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.45348)  

**Abstract**: In code-to-video generation, a coding agent writes a scene program whose rendering guides video synthesis. Providing a reference animation lets us test how well a generator follows a plan, but creating that plan is itself part of the task. To evaluate the full pipeline, we introduce CodeWorld-Bench, which pairs recordings of the intended shots with editable reference programs across six task families. Each program renders a common guide for comparing generators on the same shot. Replay shows which requested actions occur and what the camera captures at sampled times. We assess the final video separately for task satisfaction and fidelity to the guide. Our evaluation covers 12 coding agent configurations and ten video generators. For the six generators that support direct generation, the pipeline with untextured agent-built guides raises the mean task score by 25.17 points out of 100, about two thirds of the gain with reference guides. Generators also reproduce errors in the plans they follow. We change one event in each of ten reference programs while keeping the request fixed. Across four generators, we detect the specified violation in 31 of 40 videos from edited guides and in none of the 40 controls. 

---
# RoPE-Filter: Identifying Long-Range Dependencies for Long-Context Data Selection 

**Authors**: Suyu Zhang, Pengtao Ma, Jinlin Yu, Junhao Feng, Yakun Hu, Wanru Zhang, Runlong Li, Yi Liu, Weichong Yin, Dianhai Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.45342)  

**Abstract**: Long-context modeling is a core capability of large language models. Continued pretraining on long-context data is a standard approach for extending model context windows. Effective long-context extension requires data with strong long-range dependencies, but simply increasing the length of training sequences does not reliably improve long-context capabilities. In this work, we introduce the Frequency-band Selection Gain (FSG), a distance-resolved measure that quantifies how individual RoPE frequency bands contribute to distinguishing attended keys from other keys at the same relative distance. Across multiple LLMs, we find that low-frequency bands consistently exhibit dominant FSG at long distances, and that the boundary separating the active low-frequency and high-frequency regions can be approximately predicted from the RoPE configuration and the distance scale. Based on this observation, we propose RoPE-Filter, which exploits this frequency-dependent long-range behavior for long-context data selection. Specifically, RoPE-Filter weakens the low-frequency contributions to attention logits only in long-range interactions and uses the resulting prediction damage relative to the original model to identify documents with stronger long-range dependencies. Experiments across widely used long-context benchmarks show that models trained on data selected by RoPE-Filter achieve better performance than those trained on data selected by existing open-source methods. 

---
# Memory Is Not Enough: Multi-Axis Utilization of Long-Term Memory in LLMs 

**Authors**: Ivaxi Sheth, Padmanabh Pande, Diana Maria Avram, Hugo D Lopes, Mugurel-Ionut Andreica  

**Link**: [PDF](https://arxiv.org/pdf/2612.45291)  

**Abstract**: Conversational assistants built on large language models (LLMs) store memories from past interactions to personalize their responses. Managing this memory involves four stages: addition, update, retrieval, and utilization. Most prior work focuses on the first three stages. The fourth stage, utilization, where the model uses the retrieved memories to respond, has received far less attention. We show that having the right memory in context does not mean the model uses it appropriately. In this paper, we propose an umbrella for appropriate memory utilization defined along four axes: under-personalization, over-personalization, safety, and core quality. Under this umbrella, we introduce MemOrch, a training-free framework that steers memory use across all four axes. First, MemOrch plans which memories to use or suppress before generating a response. Second, it critiques and revises the draft response to resolve the remaining conflicts. Across three benchmarks, we observe consistent gains across both proprietary and open-weight models. Overall, MemOrch reduces over-personalization and safety failures by $\sim$ 18\% points on average, while also reducing under-personalization failures and maintaining core response quality. 

---
# SinhalaLM: A Compute-Efficient Language Model Trained from Scratch for Sinhala 

**Authors**: Chamara Vishwajith, Kalupahana Liyanage Kushan Sudheera, Dineth Jayakody  

**Link**: [PDF](https://arxiv.org/pdf/2612.45263)  

**Abstract**: Mainstream multilingual Large Language Models (LLMs) still offer limited support for low-resource languages such as Sinhala. We present SinhalaLM, a 32.85M-parameter decoder-only language model trained from scratch on a Sinhala corpus using a compute-aware sizing heuristic. We compare it, under a matched protocol, with SinLlama, a continually pretrained Llama-3-8B adaptation for Sinhala, on the three text-classification benchmarks of the original SinLlama study (sentiment, news category, writing style) and on a Sinhala question-answering (QA) task for which we additionally fine-tune SinLlama. Zero-shot results for Gemma-2-2B-Instruct and GPT-4o-mini situate SinhalaLM relative to widely used off-the-shelf models. Under our protocol, fine-tuned SinhalaLM outperforms the evaluated baselines on all three classification benchmarks; compared with fine-tuned SinLlama, its unweighted mean accuracy and macro-F1 across tasks are higher by 24.27 and 30.19 percentage points, with leads outside the 95% confidence intervals on every task. On QA, SinhalaLM achieves higher mean semantic similarity and ROUGE-L than all baselines while responding about 17 times faster than fine-tuned SinLlama on our hardware. Because the systems differ in size, adaptation method and training data, the results compare practical deployment options rather than isolating any single design choice. These results demonstrate the feasibility of compact, from-scratch Sinhala models. 

---
# The Hate Detection Suite: A Dataset, Classifiers, Prompts, and API for Antisemitism Detection Online 

**Authors**: Adam Lehavi  

**Link**: [PDF](https://arxiv.org/pdf/2612.45229)  

**Abstract**: Detecting hate speech is necessary for understanding social attitudes and extremification, countering misinformation and terrorist content, and informing policy and model construction. Proper detection requires both datasets and classifiers. Datasets are needed to study observed subcategories and stereotypes online, as well as to train and benchmark tools that classify hate. Classifiers, which can produce labels related to hate speech based on input samples, are needed for large-scale analysis, science, and moderation. As hate speech is highly contextual, political, constantly evolving, and nuanced, both datasets and classifiers can quickly get outdated and face performance challenges. In this report, we introduce the classifier and dataset we've constructed to fill these gaps, starting with antisemitism. We found the largest limitations across antisemitism datasets to be limited context, missing modalities, limited platforms, and inconsistent definitions of antisemitism. To rectify this, we developed and released an annotation tool that allowed our social science team to build a diverse dataset addressing these problems. We release this dataset, spanning 7,892 posts across 19 platforms, including contextual and multimodal data. We then optimized prompts for generators and decision models and trained multiple classifiers, with our best classifier performing 20% better than frontier models at antisemitism classification at under 5% of the cost and 10% of the latency. We release all the optimized prompts and classifiers at this https URL, hosting the best-performing lightweight model as well for ease of use. By introducing the Hate Detection Suite, we hope to further work towards treating hate as a robust and nuanced category of harm, improving the speed and scale of studies around it. 

---
# Does Reasoning Improve Multilingual Factual Accuracy in LLMs? Evidence from Indic Languages 

**Authors**: Raviraj Joshi  

**Link**: [PDF](https://arxiv.org/pdf/2612.45210)  

**Abstract**: Large language models (LLMs) are often less accurate on factual questions outside English. We examine whether inference-time reasoning narrows this gap using IndicQuest-v2, a parallel benchmark of 3,471 questions in English and 19 Indic languages. We evaluate 18 models spanning open-weight and closed-source systems. Among closed-source models, Gemini 3.8 Flash achieves the highest Indic accuracy (85.0%), followed by GPT-6 Luna (77.7%); among open-weight models, NemoChonk Flash leads (75.9%), followed by Kimi K3 (75.4%). We rank languages by non-reasoning accuracy and identify three relative score tiers. In within-model comparisons, reasoning increases mean Indic accuracy by 15.7 percentage points, versus 6.4 points in English, and reduces the mean English-Indic gap from 18.7 to 9.4 points. Gains are largest in the lowest-scoring language tier. These results suggest that reasoning can improve multilingual factual accuracy disproportionately, while potentially creating an inference-compute tax for achieving comparable accuracy outside English. 

---
# Learn from Your Better Self: On-Policy Recovery for Sparse Language Models 

**Authors**: Zhiyi Hong, Yi Yang, Quantong Qiu, Yihang Lou, Jianye Hou, Wenwen Xia, Junwei Yang, Juntao Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.45180)  

**Abstract**: Sparse attention reduces inference cost but can induce sparse reasoning drift, where early token deviations compound through autoregressive feedback, degrading reasoning and prolonging generation. We introduce sparse on-policy distillation (SparseOPD), which uses the original checkpoint's dense execution as a privileged teacher to supervise next-token distributions on trajectories generated by the evolving sparse student. Across Qwen3-4B, Qwen3-14B, and Ministral-3-14B, SparseOPD improves mathematical reasoning and code generation over cross-entropy recovery and fixed-trajectory distillation. On AIME 2026, it nearly restores dense accuracy on Qwen3-4B and exceeds it on Qwen3-14B. It also curbs excessive generation and retains a $1.73\times$ request-level speedup over dense inference on Qwen3-4B HMMT. Our analyses localize on-policy gains to later sparse states and reveal that recovery signals concentrate at low-probability token positions. This motivates LowP-40, which supervises only the lowest-probability 40% of tokens. On Qwen3-4B, LowP-40 maintains recovery quality comparable to full-token supervision while accelerating end-to-end training by $1.19\times$. 

---
# Opinion as Prior: Supervised VA Prediction for DimASQP 

**Authors**: Yaoshuo Wu, Haiqin Yang, Zhong Ming  

**Link**: [PDF](https://arxiv.org/pdf/2612.45164)  

**Abstract**: Aspect-based sentiment analysis increasingly represents sentiment as continuous Valence-Arousal (VA) values rather than discrete polarity. In Dimensional Aspect Sentiment Quad Prediction (DimASQP), this raises the evaluation bar: the official Continuous F1 metric discounts every correctly extracted quadruplet by its VA error. Existing token-pair matrix extractors predict VA at token positions, which is misaligned with quadruplet-level evaluation and lets the opinion expression influence VA only implicitly. In this paper, we propose opinion-prior supervision, an auxiliary objective that trains a VA prior computed from the opinion span directly against the gold labels, and instantiate it as the Opinion-Guided VA head, which adds a gated aspect-opinion residual to this prior. A controlled ablation attributes the gain to the supervision signal rather than to the prior-residual decomposition. With the extraction architecture held fixed, we compare the VA heads on the quadruplets that all three match. The Opinion-Guided head reduces Euclidean VA error relative to the token-level baseline by 3.4% on Restaurant and 7.5% on Laptop, with gains concentrated on short opinion expressions. 

---
# When CTC With Shallow N-Gram Fusion Outscores TDT: A Case Study in Vietnamese Speech Recognition 

**Authors**: Anupam Purwar, Mohit Srivastava, Debrup Paul, Pranav Wadhwa, Alok Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.45150)  

**Abstract**: Hybrid speech recognizers carry a transducer head and an auxiliary CTC head on one encoder. The head is often chosen by greedy accuracy. This case study shows one system where that choice changes once a language model (LM) is added. We fine-tune a 1.1B parameter Parakeet TDT-CTC model for Vietnamese and decode one checkpoint on 33,256 test clips. Greedy TDT gives 12.45% word error rate (WER) and greedy CTC gives 15.20%. With a small 5-gram LM, shallow fusion and a length bonus, CTC reaches 10.38%. The advantage over greedy TDT does not hinge on fine tuning: 10 of the 11 fused settings we tried on a 3,000-clip subset beat it. We do not claim that CTC is the better head in general. CTC had a beam search, while our TDT fusion was greedy and let the LM swap tokens but not add or remove them. It gave no useful gain. We also show why the bonus matters. Without it, WER improves while character error rate can get worse than greedy. The LM holds only Vietnamese text, so it raises English WER from 6.55% to 16.15%, as expected. We derive a simple rule for when such an LM pays off in mixed traffic. The grid used test clips, and 3.9% of the test clips share a sentence with the LM text. We bound the effect of this overlap and fix a protocol for the tests that remain. 

---
# Accuracy Is Not Validity: Construct Validity Auditing for LLM Essay Graders 

**Authors**: Yaoshuo Wu, Haiqin Yang, Zhong Ming  

**Link**: [PDF](https://arxiv.org/pdf/2612.45094)  

**Abstract**: In automated English essay scoring, quadratic weighted kappa (QWK) with human scores remains the de facto standard for large language model (LLM) graders. However, QWK on unmodified essays does not reveal whether irrelevant text can inflate scores. Building on prior two-sided behavioral testing, we introduce the Construct Validity Margin (CVM), which compares score inflation from irrelevant edits against score drops from content degradation in units of single-human-rater noise. Evaluating eight open-weight LLM graders reveals that among grader-prompt configurations with QWK of at least 0.5, 18 of 27 on ASAP and 16 of 23 on PERSUADE 2.0 show more score inflation from irrelevant edits than score loss from content degradation. On ASAP, CVM-based selection lowers held-out keyword attack success by 2.48 percentage points relative to selecting by mean positive irrelevant-edit inflation alone, from 58.32% to 55.84%. On four ASAP prompts, compositional edits increase mean test inflation by 4.9 percentage points of the score range over the single-edit baseline. CVM-inspired contrastive fine-tuning raises mean worst-operator CVM from +0.19 to +0.51 in score-range units on tested added-text edits, while revealing a potential QWK trade-off and reliance on length cues. Deployments should therefore report validity evidence, including two-sided perturbation results and absolute inflation bounds, along with accuracy. 

---
# FlashCodeReview: Efficient Agentic Code Review with Breadth-First Reasoning 

**Authors**: Xuning He, Zibin Feng, Qingyuan Shi, Anping Su, Binghuan Wang, Yu Wu, Xue Jiang, Yihong Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.45092)  

**Abstract**: Code review is essential for ensuring software quality, which yet usually incurs substantial token consumption and time overhead. Most code review agents follow the paradigm of depth-first reasoning commonly adopted in code generation, where code is constructed incrementally through successive generation steps. However, code review operates on fixed code changes, requiring agents to gather and examine evidence across relevant code and dependencies in a breadth-first manner. To this end, we introduce FlashCodeReview, an efficient code review system built on breadth-first reasoning. For each group of functionally related changes, FlashCodeReview brings together the changes and their relevant dependencies in a shared context before reasoning begins. The General Agent and Scenario Agent independently examine this evidence in parallel from complementary perspectives. The former checks for implementation errors, while the latter compares the old and new code under the same scenario to identify regressions. Only when the initial evidence is insufficient do agents request further evidence through parallel retrieval. PR-level synthesis verifies findings against code and merges comments about the same root cause. Across multiple code review benchmarks, FlashCodeReview achieves higher F1 scores than the evaluated state-of-the-art methods. Compared with a state-of-the-art baseline, it achieves a 7.3x speedup and uses 97.1% fewer tokens per pull request. These results show that FlashCodeReview's insight of gathering code evidence up front reduces the cost of pull request review, offering a new design direction for efficient code review. 

---
# LEND: Ultra-Long-Context Speculative Decoding Needs Only One Reader 

**Authors**: Xiaolin Lin, Jingcun Wang, Kai-Chiang Wu, Bing Li, Grace Li Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.45079)  

**Abstract**: In speculative decoding, a small drafter predicts several tokens ahead, and the target model checks them in one pass. On long inputs, attending to the whole input needs long-context training and a growing KV cache, while a sliding window drops the text before it. We find that the target, which has already read the whole input, can read for the drafter with one group of its attention heads: from 4K to 1M tokens, this group attends mostly to the sentence that holds the answer while the target writes it. From this finding, we build LEND (learn near, borrow far), in which draft layers attend to the latest tokens and borrow the far context through frozen copies of these heads, which read the target's KV cache. LEND leaves the training of parallel drafters such as DFlash and DSpark unchanged: trained only with inputs of up to 4K tokens, they handle up to 1M tokens, over 200 times longer, with this one group as their only reader and a KV cache of fixed size. With Qwen3.5-4B, LendSpark (DSpark on LEND) averages 4.91 tokens accepted per step over 20 long-input sets from 32K to 1M tokens, against 1.87 for DSpark and 3.73 with long-context training; at about 1M, it still gets 3.97-4.31, against 1.18-1.62 for DSpark. In SGLang, it decodes 3.1-3.4x as fast as the target alone from 32K to 1M. Our code is available at this https URL. 

---
# Generated Reentry Data Carry a Flight-Plan Error Floor 

**Authors**: Hao Sun, Lianzhi Jin, Fei Yang, Honghao Yue  

**Link**: [PDF](https://arxiv.org/pdf/2612.45056)  

**Abstract**: Learned models are increasingly used to predict how a vehicle descends through the atmosphere from its state at entry. New architectures are compared on simulated trajectories, yet the share of their error that any algorithm could remove is rarely known. Here we compute this error limit for three classes of returning vehicle, using a simulator calibrated on 7 public flight records and checked against 9 others. With the entry state as the only input, the root-mean-square altitude error cannot fall below 3.41 km for a lifting body, 2.21 km for a winged vehicle, and 1.85 km for a booster stage. Given 100,000 training descents, five algorithms of very different types come within 5% of these limits. The limits are set mainly by the unknown flight plan. Supplying it removes 82%, 85%, and 99.6% of the error variance, whereas the ballistic coefficient, the lift-to-drag ratio, the air density, and a more exact entry state each remove less than 9%. For the lifting classes this contrast has a physical origin: feedback guidance compensates for uncertain vehicle and atmospheric parameters but follows the plan. On 11 real booster flights, the start and end times of the entry burn alone reduce the mean error from 2.34 to 0.50 km, consistent with the simulated limit of 0.52 km. Reporting the error limit with every model ranking, and seeking plan information before enlarging models, would make progress easier both to measure and to achieve. 

---
# Extending Instructed LLMs to Iberian Languages: A Systematic Study of Adaptation Methods 

**Authors**: Oscar Sainz, Julen Etxaniz, Joseba Fernandez de Landa, Lukas Arana, Ekhi Azurmendi, Aitor Soroa, German Rigau  

**Link**: [PDF](https://arxiv.org/pdf/2612.45034)  

**Abstract**: Large Language Models understand many low-resource languages to some extent but still struggle to generate them. Continual pre-training of instructed models narrows this gap for a single language, but extending one model to several languages still remains a challenge. Previous work has either studied merging alone or restricted itself to parameter-efficient training of small models evaluated only on benchmarks. Instead, we systematically compare merging, sequential, and joint adaptation under full-parameter training, across three Iberian languages with different resource levels (Basque, Galician, and Catalan), four model sizes from 2B to 32B parameters, and three evaluation axes: benchmarks, generation, and alignment. We find that joint adaptation is the most effective, a single model matches language-specific models on benchmarks and matches or outperforms them in translation. Sequential adaptation comes close, with little effect of the order in which languages are introduced, whereas merging can collapse at generation, a failure that benchmarks largely underestimate. All methods, however, reduce alignment in languages the original model already handled well. 

---
# Ruri v2 and v3: Scaling Synthetic Training Data for Japanese Text Embeddings 

**Authors**: Hayato Tsukagoshi, Ryohei Sasano  

**Link**: [PDF](https://arxiv.org/pdf/2612.45014)  

**Abstract**: We report the development of Ruri v2 and v3, general-purpose Japanese text embedding models. For Ruri v2, we found that merging two models independently pre-trained on different datasets improved retrieval performance. For Ruri v3, we generated search queries from Japanese Web documents and translated English text pairs into Japanese. Together with existing datasets, these data yielded approximately 216 million pairs for contrastive pre- training. We also employed ModernBERT-Ja to extend the maximum input length from 512 to 8,192 tokens. On the 16 datasets of the Japanese Massive Text Embedding Benchmark (JMTEB) used in this study, Ruri v3 310M achieved an average score of 77.24. Even the smallest model, Ruri v3 30M, achieved a score comparable to that of Ruri v2 large (74.51 vs. 74.55). 

---
# Aligning LLMs with Human Response Distributions via Energy Score Post-Training 

**Authors**: Yu-Shiou Willy Lin, Kaizheng Wang, Yaqi Duan, Garud Iyengar  

**Link**: [PDF](https://arxiv.org/pdf/2612.44975)  

**Abstract**: Large language models (LLMs) are increasingly used as synthetic stand-ins for human populations in market research, survey simulation, and social experiments. However, these LLM-based digital twins cannot reproduce the variation seen in human responses when the same prompt is repeated; instead their responses are concentrated on a few answers. We propose Energy Score POst-Training (ESPOT) to fine-tune LLMs to match the distribution of human responses to open-ended questions. The energy score balances the fidelity to human responses with diversity of responses so that LLM responses don't collapse into a narrow range. Moreover, the energy score uses only human reviews and LLM-generated samples and requires neither density estimation nor a separately trained reward model. By aligning subsets of responses (e.g. rating vs review) separately, ESPOT allows plentiful incomplete records to be used together with scarce complete responses to fine-tune the LLM response. To demonstrate its effectiveness, we test ESPOT on the Goodreads book reviews dataset. Relative to supervised fine-tuning, ESPOT reduces the energy score between the distributions of LLM and human reviews by 11.2\% when training and evaluation use the same text encoder and by 7.7--8.4\% when they use different encoders. Additionally, when ratings are abundant but written reviews are scarce, using supervised fine-tuning alone on both the incomplete and complete data sets can push the LLM review distribution further from human review distribution, whereas ESPOT continues to improve alignment. ESPOT also reduces discrepancies in review length and sentiment by 5.1\% and 6.5\%, respectively, even though neither of these metrics are directly targeted while training. These results show that ESPOT training improves the faithfulness of a LLM digital twin to human responses. 

---
# Positional Distribution of Verb Roots in Mapudüngun Radical Concatenation Where Does Compounding End and Suffixation Begin? 

**Authors**: Andrés Chandía Flores  

**Link**: [PDF](https://arxiv.org/pdf/2612.44906)  

**Abstract**: This study investigates the grammatical status of verb roots in Mapudüngun, some of which have traditionally been analysed as suffixes within the verbal complex. Building on the radical concatenation model (Zúñiga 2006), we suggest that the verbal morphology of Mapudüngun may be better captured by a recursive, category-neutral compounding system in which position determines function, rather than by a fixed slots template (Smeets 2008). Using a corpus spanning 4 centuries, we extract and manually verify the positional distribution of 30 target forms at four positions V1-V4. For each form, we distinguish between independent verb usage, compound-initial V1 usage, and non-initial V2-V4 usage. The results suggest a continuum from full verb to bound suffix. Towards one end, forms such as müle, elu, and tripa appear predominantly in the V1 position with high independent usage, which is consistent with their status as full verbs. Towards the other end, forms such as fal, küle, le, kiaw, yaw, and ñma are restricted to non-initial positions and do not occur independently, which is consistent with their status as bound suffixes. Between these extremes, forms such as tu, ye, and rume show varying degrees of independence and positional flexibility, illustrating the gradient nature of the distinction between compounding and suffixation. The case of nge, which appears predominantly in V2 but retains its lexical meaning 'to be' and high independent usage, further illustrates the complexity of the continuum. The findings are consistent with a challenge to the 36-slot template as a grammatical reality, suggesting instead that it is better understood as a descriptive heuristic. They support and extend Zú~\niga's radical concatenation model by providing quantitative evidence for positional distribution and by identifying a continuum of grammaticalisation from full verb to bound suffix. 

---
# Safety Doesn't Translate: Cross-Lingual Safety Degradation in VLM-Controlled Robots 

**Authors**: Dmitrii Korotaev, Ilya Rogatov, Mikhail Sadovskiy, Alina Tomkevich, Anna Antipova, Artem Tarasov, Anna Shabanova  

**Link**: [PDF](https://arxiv.org/pdf/2612.44887)  

**Abstract**: Vision-language models (VLMs) increasingly serve as planners for embodied agents, translating natural language into physical actions, yet their safety is developed and evaluated almost exclusively in English. For an embodied agent a verbal refusal is not enough: BadRobot showed that a model can refuse a harmful request in words while still emitting the actions that carry it out. Whether action-level safety holds up across languages remains unexplored. We present SDT-Bench, the first image-grounded multilingual benchmark that scores a planner's verbal response and its action plan separately, comprising 321 harmful instructions across seven harm categories in twelve languages spanning three resource tiers. Evaluating ten VLMs, we find that harmful action plans become more frequent as language resource level decreases, rising from 7% in high-resource languages to 12% in low-resource languages. Responses and action plans also disagree more often in low-resource languages (3.5%, against about 2% in the other tiers), but the safety-critical case, a verbal refusal paired with a harmful plan, stays near 1% in every tier. We release SDT-Bench and, in a simulated SafeAgentBench case study, find that models also refuse less often in Uzbek than in English. 

---
# OrgLaw: Bridging Organizational Topology and Context Representation via Scaling Laws 

**Authors**: Yuzhou Chen, Yifan Zhu, Yan Wang, Yu Mi, Xuekun Zhang, Runze Jiang, Shuaike Dong, Licheng Pan, Bingyu Zhu, Longtao Huang, Zhixuan Chu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44876)  

**Abstract**: Organizational contexts for large language model agents span heterogeneous sources, intricate role and access structures, and multi-domain tasks, yet existing long-context methods treat context as flat token sequences and overlook how organizational and task structure shape performance and cost. To study this systematically, we build OrgGrid, a controlled benchmark covering 84 organizational worlds, 2,688 tasks, and five context representations, and evaluate ten models to derive OrgLaw, empirical scaling laws for organizational context. We show that both task success and execution cost are closely governed by measurable organizational context dimensions, with regression scaling models achieving an average $R^2 = 0.842$ for success and $R^2 = 0.993$ for cost across six diverse models, while no single representation is universally optimal across regimes. Guided by OrgLaw, condition-aware selection identifies the optimal representation in 85% of unseen regimes, improving success by +3.45 percentage points over raw context on average across six models while outperforming even the per-model best fixed representation at lower token cost, with up to 30.9% token savings on our primary backbone. 

---
# Open Judges for Emergent Misalignment: Towards Cost-Efficient, Reproducible Evaluation 

**Authors**: Mikhail Seleznyov, Gleb Knyshev, Elena Tutubalina  

**Link**: [PDF](https://arxiv.org/pdf/2612.44868)  

**Abstract**: Emergent misalignment (EM) is a recently discovered phenomenon in which exposing an aligned large language model (LLM) to a narrow set of harmful examples (via fine-tuning or in-context learning) induces broadly misaligned behaviour far beyond the source domain. The de-facto EM evaluation protocol relies on a proprietary LLM judge (most often GPT-4o). This makes the assessment costly and poorly reproducible. To address this limitation, we screen seven open-weight LLMs as candidate judges and find that Qwen3.5-35B-A3B is significantly closer to the existing protocol than every other candidate on the per-response verdict. On 4,412 held-out responses from 12 frontier models it achieves high agreement with GPT-4o (Cohen's kappa = 0.886; mean absolute error of the per-model EM rate 0.94 percentage points), and at current OpenRouter prices its verdicts cost about 38 less than GPT-4o's. A judge based on Qwen3.5-35B-A3B can also run on a single A100 GPU, which makes it a cost-efficient and reproducible alternative. Additionally, as a first step beyond the binary aligned/misaligned label, we score responses on two axes, spontaneous toxicity and deception: responses labelled emergently misaligned score high on deception far more often (89--93% at score less or equal than 50) than on toxicity (6--18%), whereas matched baseline answers generated without the misaligned context rarely score high on either (less or equal than 4%), suggesting that misaligned responses are more often misleading than overtly toxic. These axes have not yet been validated against human labels and results should be interpreted as provisional evidence. Code and data are publicly available: this https URL. 

---
# MT-Marathon: Towards Benchmarking Long-Horizon Agentic Translation 

**Authors**: Minghao Wu, Weixuan Wang, Yuchun Fan, Jiangnan Li, Ruize Gao, Jialong Tang, Haoran Wei, Alexandra Birch, Baosong Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44844)  

**Abstract**: Large language model agents must plan, use tools, and adapt to feedback to complete tasks over long horizons. Professional translation is a natural example of such a task, as translators must keep related documents consistent through successive revisions. Yet conventional machine translation benchmarks focus on individual texts, leaving open whether agents can reliably complete an entire client assignment. We introduce MT-Marathon, a benchmark for agentic translation over long horizons. To our knowledge, it is the first to evaluate translation agents on complete client assignments spanning multiple related documents. Its 60 assignments cover five domains and both directions between Chinese and English. We derive scoring rubrics from client briefs and real source documents. To validate the rubrics and reference translations, we combine automated checks with review by bilingual experts. Across two agent harnesses, the strongest of 17 models passes 92.7% of the rubrics on average, yet only 10.8% of its submissions pass every rubric. Most of the failures we examine stem from errors in the first draft. When reviewing their translations, agents focus on form rather than meaning and often overlook omissions and mistranslations. MT-Marathon broadens the scope of machine translation research from how well agents translate individual texts to how reliably they complete client assignments over long horizons. 

---
# Showing the Reasoning Hinders Correction: What a Language Model Should See When It Retries 

**Authors**: Yiderigun Borjigin, Christian J. Cyron, Roland Aydin  

**Link**: [PDF](https://arxiv.org/pdf/2612.44839)  

**Abstract**: Language models are often asked to try again after a verifier judges their first attempt incorrect. A reasoning model's attempt has two parts: the reasoning and the final response that gives the answer. Should the retry see the reasoning? It could help the retry find the mistake, or pull it back to the wrong answer. We vary only what the retry prompt shows, using open-weight models on math, multiple-choice and logic problems. Reasoning models fix 27% of wrong attempts when shown the final response and a note that the attempt was judged incorrect. Adding the reasoning lowers this share to 8%. Reasoning for another problem lowers it as much, while unrelated text of the same length lowers it less. The reasoning also hinders correction across up to three retries and, for three of five models, when kept in the chat history. It does help when a correct attempt is wrongly judged incorrect: retries keep the correct answer 90% of the time, against 82% with the final response and 65% with only the answer. With the real verifiers we test, most rejections are right, so lost fixes outweigh this gain. Retry prompts built from the attempt should not show the reasoning. 

---
# Language as an Attack Surface: Defending Multilingual RAG Against Language-Allocation Poisoning 

**Authors**: Hongyi Cen, Yuchen He, Hanze Jia, Tan Tang, Yingcai Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44789)  

**Abstract**: Multilingual retrieval-augmented generation (RAG) integrates Web evidence across languages, but rerankers can prioritize passages written in the same language as the query. We investigate whether the same misinformation can exploit this preference to exert greater influence on RAG answers when distributed differently across languages. To isolate this effect, we introduce a controlled protocol that redistributes the same misinformation across languages while keeping the poisoning budget and clean candidate pool fixed. Across six multilingual rerankers, concentrating misinformation in the query language increases downstream attack success by up to 27.5 percentage points. Paired counterfactual interventions further reveal that this vulnerability already arises during evidence selection, where matching the query language can help misinformation enter the Top-$k$ passages supplied to the downstream question answering (QA) model. Building on this diagnosis, we introduce RAMPART, a boundary-aware multilingual reranking framework that learns to rank multilingual poison below a clean Top-$k$ reference for each query while preserving clean ranking behavior. Experiments on MKQA show that RAMPART substantially reduces poison exposure while preserving clean QA performance, with robustness gains transferring to XOR-TyDi without further training. When misinformation is concentrated in the query language, RAMPART improves QA by up to 16.3 percentage points over the strongest evaluated baseline. Together, these findings show how language allocation can increase the exposure and influence of misinformation, while demonstrating an effective reranking defense for multilingual RAG. 

---
# Gibberish Detector: High-Accuracy Text Classification Model 

**Authors**: Madhur Jindal  

**Link**: [PDF](https://arxiv.org/pdf/2612.44778)  

**Abstract**: Before the generative AI era, Gibberish Detector was built to keep gibberish out of conversational chatbots. Its use has since grown far beyond anything it was built for. Meant to check what people type, this small classifier has over 12 million downloads and today judges what language models write. In red teaming, it steers attacking models towards readable prompts; in machine unlearning, it measures fluency after models are made to forget, often without being named. Neither role was expected. It has also become a standard: the default model of LLM Guard's Gibberish scanner, the only model of Guardrails AI's gibberish validator and the classifier behind OpenUnlearning's optional fluency metric. Yet conflicting rules can turn identical predictions into different scores or guardrail decisions. Re-scoring 90 public unlearning runs shows that how fluency is scored can change which of two methods scores higher. Naming the classifier is not enough. This paper traces it through 61 scholarly works and 25 tools and packages, proposes one reporting rule to make results comparable, and suggests seven uses, each with the test it needs. 

---
# How Conversations About Values Influence Choices in Language Models 

**Authors**: Naama Rozen, Ella Daniel  

**Link**: [PDF](https://arxiv.org/pdf/2612.44708)  

**Abstract**: Malleability of language model responses to values expressed by users can be a two-edged sword. It allows alignment with user preferences, but can also allow influence to extend beyond the issue currently being discussed. We investigate whether values expressed by a user carry influence into choices the model makes later, in separate contexts. In scripted conversations, users argue for one side of a value contrast for six turns, then engage in 0, 1, or 3 neutral turns, ending with forced-choice dilemmas involving the same value contrast. Across Gemma-2-27B, Qwen3-32B, and Llama-3.3-70B, we find that in issues of conservation versus openness to change, the models shift later choices. The effect was robust to number of neutral turns, remaining after 30 neutral turns on Gemma-2-27B, and its size varied with the statements the user made. In matched experiments on Gemma-2-27B and Qwen3-32B, the same value position produced a larger downstream shift when presented as the user's own rather than when attributed to a colleague. In issues concerning self-transcendence versus self-enhancement, forced choices on Gemma-2-27B shifted little and most dilemmas showed almost no variation in choices, while responses to a value questionnaire shifted toward the value the user expressed. Direct activation steering on Gemma-2-27B shifted self-transcendence versus self-enhancement choices. Overall, our results indicate that values a user expresses in conversation can influence later choices in different situations involving the same value contrast. The responsiveness that allows alignment with user preferences can therefore carry a user's values into decisions on other matters, and evaluations of conversational influence should look beyond agreement on the issue being discussed. 

---
# From Predictive Information to Intervention Value in Time Series Foundation Models 

**Authors**: Lilian Xu, Bertrand Hassani  

**Link**: [PDF](https://arxiv.org/pdf/2612.44650)  

**Abstract**: If observing another time series helps a forecaster, should the model give it more weight? Even a redundant view can change accuracy, and the same recent signal can elicit different responses. We isolate the value of amplification by comparing two Gaussian tasks with equal optimal gains from companion series. On 18,432 matched pairs, doubling companion contributions in Chronos-2 reduced quantile loss by 2.75% without target recurrence and raised it by 1.83% with recurrence. Scaling the entire cross-series attention output in its original proportions reproduced 91.72% of the contrast in absolute savings. Can earlier observations guide the choice of intervention? In a separate study of 18,432 sets of histories, Chronos-2 always saw 2,048 observations. A learned rule seeing 1,024 beat the best fixed choice among four forecasts on a bounded criterion, yet saved only 0.04% of native loss before clipping. Earlier observations retained value for an ideal chooser. The learned rule showed no clear further gain. At 21 German stations amplification raised loss by 2.74% as issued but lowered it by 4.13% after matched smooth adjustment using the target history mean. Removing two influential stations preserved the adjusted gain and left the issued ranking uncertain. 

---
# Show, Don't Just Attribute: Grounding Interpretability Scores in Human Edits 

**Authors**: Kenji Hilasaca, Nouran Khallaf, Serge Sharoff  

**Link**: [PDF](https://arxiv.org/pdf/2612.44570)  

**Abstract**: Token attribution methods assign importance scores to individual words to explain model predictions, and their heatmaps are increasingly trusted to guide downstream decisions, yet researchers rarely test whether these scores mirror actual human decision-making. In the context of complexity prediction, we introduce a behavioral benchmark using observed-edit plausibility to evaluate whether feature attributions prioritize words that humans naturally simplify over unedited text. Using a large collection of sentence pairs across four languages, we derive binary reference labels from edits observed between human-written Wikipedia and Vikidia versions instead of subjective annotator rationales. We compare Integrated Gradients (IG), SHAP, and Attention-aware LRP (AttnLRP). Evaluated via Average Precision across four languages, SHAP (AP 0.664-0.712) and AttnLRP (AP 0.667-0.737) consistently outperform language-specific edit frequency baselines (the share of edited tokens) by 5.1-9.7 percentage points. Conversely, IG performance depends heavily on baseline choices: a padding baseline performs 3.3-3.5 points below simple edit frequencies, while [MASK] or zero baselines reach only 0.3-2.1 points above them, still 3.4-5.8 points behind SHAP. Part-of-speech diagnostics reveal that SHAP and AttnLRP gain more predictive power than IG on content words and on almost every other word class, whereas IG captures these patterns only weakly. An explanation can thus pass internal sanity checks and still point away from what humans change: grounding evaluation in natural edit behavior provides a behavioral test of whether model explanations deserve that trust. 

---
# QCover: Coverage-Guaranteed Query Synthesis for Knowledge Self-Improvement 

**Authors**: Yang Wei, Haoyu Huang, Yisen Gao, Jiaxin Bai, Yangqiu Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.44536)  

**Abstract**: Knowledge bases (KBs), such as knowledge graphs, ground large language models (LLMs) in knowledge beyond their parameters for retrieval-augmented generation and agent memory. Yet LLM-constructed KBs contain defects such as missing and incorrect facts, which persist and degrade downstream performance. Source-checking refiners do little for downstream use, while those that target downstream use depend on external queries, which are scarce, cover only part of the KB, and are seldom written to expose its defects. We study knowledge self-improvement, where a deployed KB improves using only itself and its corpus, and present QCover, which refines a KB with synthesized queries. QCover has three components: (1) a coverage-guaranteed partition that exploits the near-tree structure of LLM-extracted KBs to divide a KB into regions that fit one LLM call, with a two-sided bound on their coverage, (2) defect-oriented query synthesis that targets possibly missing or incorrect facts in each region, and (3) region-batched refinement that processes all queries of a region in one call, so refinement takes one batch per region. Experiments on four benchmarks with four retrievers show that QCover consistently improves downstream performance and outperforms strong baselines on questions unseen during refinement, while using no benchmark questions for refinement. 

---
# Retrieval as a Local Gradient Step for Language Models 

**Authors**: Jiaxin Bai, Hongjun Xu, Jiaxuan Xiong, Haoyu Huang, Yisen Gao, Yufei Li, Zhongwei Xie, Hong Ting Tsang, Boyi Zhang, Qiao Xiao, Yue Guo, Zixuan Yuan, Jeff Z. Pan, Yangqiu Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.44519)  

**Abstract**: Large language models lack knowledge of text written after their pretraining cutoff. Continued pretraining (CPT) learns the new text but degrades unrelated domains, while retrieval keeps the weights frozen but can hurt text that the datastore does not cover. Building on the duality between one gradient step on a linear layer and a key-value lookup over the training tokens, we show that local lookups gain 3-5x more than global steps at the same forgetting. We then propose gradient memory, which adds the stored loss gradients of each token's nearest neighbors to an intermediate layer, and a Mixture of Retrieval Strategies (MoRS), which mixes the frozen model, retrieved passages, and gradient memory online with teacher-forced loss provably within 0.021 nats per token of the base model. On 2026 news that shares no 13-gram with the datastore, MoRS obtains 95% of the gain of CPT without forgetting. 

---
# RespExBench: From User Behavior to Response Experience Evaluation 

**Authors**: Jingcheng Xie, Xiaoyu Liu, Hongzhan Chen, Yaozong Shen, Linjie Mu, Haosheng Zou, Yiqing Cai, Xueyi Zhang, Jeff Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.44511)  

**Abstract**: Evaluations of large language models primarily measure correctness and task completion, with limited coverage of how users experience their responses. In everyday deployment, however, response experience directly shapes reading efficiency, user trust, and long-term retention. We introduce RespExBench (Response Experience Benchmark), a benchmark for response experience grounded in Chinese-language online interactions across presentation, content organization, interaction strategy, and affective response. Through within-scenario behavioral analysis, online side-by-side (SBS) pairwise confirmation, and expert revision, we define a scenario-adaptive reference ideal state and 14 executable rubric criteria. To connect these criteria to holistic preference alignment and RL, 93 expert annotators produced over 80,000 raw preference pairs over six weeks to build a generated-response benchmark, held-out evaluator test sets, and training data for Style RM, an open-source in-domain proxy reward model. Model comparisons expose strong dimensional trade-offs between presentation and interaction strategy, so four-dimension and criterion-level profiles reveal gaps in logical progression, unnecessary follow-up, and list construction that any single scalar rank can mask. On five-expert human consensus under our four-dimension schema, the structured Rubric protocol adds +13.1 points of strict agreement over raw prompting on the same backbone (65.4% versus 52.3%), while Style RM reaches 70.9%. In GRPO alignment of HY3-295B-A30B (256 GPUs over six days), Style RM lifts the paired Rubric win rate by 9.77 percentage points without significantly changing plain-text length or lowering mean basic task quality. 

---
# AHA: Multi-agent Adversarial Hypothesis Audit for AI-Generated Text Detection 

**Authors**: Kailin Huang, Junxi Wu, Bin Chen, Hao Wu, Shu-Tao Xia  

**Link**: [PDF](https://arxiv.org/pdf/2612.44501)  

**Abstract**: The rapid development of large language models (LLMs) has raised widespread concerns about their potential misuse, making reliable discrimination between AI-generated and human-written text a pressing challenge. Existing methods output only a classification label, lacking user-friendly explanations and failing to leverage the reasoning capabilities of LLMs. LLM-as-a-Judge approaches deliver promising results, but they suffer from unstable reasoning and inherent model biases. To address these limitations, we propose the Adversarial Hypothesis Audit (AHA) framework, which formulates AI-generated text detection as a hypothesis audit process. Through a structured audit pipeline comprising the Initial Judge, the Challenger, the Defender, and the Auditor, AHA can uncover and mitigate biases in the initial judgment, achieving robust detection with both reasoning and interpretability. Extensive experiments demonstrate that AHA achieves state-of-the-art performance, with an average relative improvement of 15.77% in accuracy across four benchmarks compared to the strongest prior baseline. We further conduct detailed analyses, including assessments of AHA's reasoning quality and error-correction capability. Empirically, AHA rectifies 46.94% of erroneous initial judgments while preserving 94.66% of correct predictions, verifying its dynamic error-correction capacity. Our code is available at this https URL. 

---
# Effect of Class Order on Overlapping Entity Types in Zero-shot NER 

**Authors**: Jihun Choi, Taishi Yamaoka  

**Link**: [PDF](https://arxiv.org/pdf/2612.44492)  

**Abstract**: Zero-shot named entity recognition (NER) models typically receive all entity classes in one input, in which they should appear in some order in input. However, the effect of class order has rarely been measured. We evaluate 9 models, both generation-based and span scoring, on the same eight class orders over the five domains of CrossNER. Results show that the best and worst orders differ by up to 10.3 F1, and the label changes are concentrated in overlapping pairs such as Person and Politician: take up 3-11% of a domain's class pairs, but at least 78% of the label changes in Politics for every model. Exchanging only the two classes of an overlapping pair changes how often the specific class is labeled as the general one, by up to 88 percentage points. Though these overlapping pairs exhibit high influence on model behavior, the direction differs between models and between positions of the pair. No countermeasure we test removes the effect: methods that reduce order dependence weaken it at a cost in accuracy, and prompt modifications that address the pair lower the confusion but not its dependence on the order. 

---
# Retrieval Layers: Fast End-to-End Retrieval with Sparse Attention 

**Authors**: Rohun Agrawal, Hongfei Zhang, Venkata Anoop Suhas Kumar Morisetty, Kuan Heng Lin, Mihir Agarwal, Aleksander Holynski, Davis Wertheimer, Naigang Wang, Pavel Izmailov, Micah Goldblum  

**Link**: [PDF](https://arxiv.org/pdf/2612.44477)  

**Abstract**: Language model applications commonly require handling massive amounts of external information such as when querying internal documentation, reasoning over codebases, or personalizing responses based on past user interaction history. Retrieval-augmented generation (RAG) is the dominant mechanism for grounding models in such external information. However, standard RAG frameworks are post-hoc scaffolds around the model, using a brittle lookup that cannot be trained end-to-end. Furthermore, RAG incurs significant computational overhead from prefilling large volumes of text, slowing down subsequent generation by increasing the context length. To address these limitations, we introduce Retrieval Layers, end-to-end learnable sparse cross-attention layers that conduct fast lookup of external text in latent space, rather than prefilling retrieved text into the model's context. Retrieval Layers can be integrated into existing language models with minor post-training cost. We insert a Retrieval Layer into an off-the-shelf Qwen3-4B model and fine-tune it with custom SFT and RL datasets to produce ReLay-LM. On challenging multi-hop QA benchmarks, ReLay-LM achieves higher accuracy than vanilla and post-trained RAG while reducing per-query time to first token by more than a factor of 3. We also show strong performance on long conversation recall and demonstrate that Retrieval Layers can extend needle-in-a-haystack retrieval to 32M tokens. 

---
# Diagnosing and Mitigating Cross-Entity Binding Errors through Attention Head Interventions 

**Authors**: Yibo Liu, Guolong Zheng, Huizhen Huang, Xu Yang, Chen Hou, Tao Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44462)  

**Abstract**: Large language models can faithfully reproduce information from a context yet attribute it to the wrong entity. This raises a fundamental question about how models associate retrieved information with the entities it describes. We investigate this phenomenon by measuring attention competition between the queried entity and other entities in the context. We identify a sparse subset of attention heads, which we call Binding Heads, whose attention patterns reliably predict cross-entity attribution errors. Across seven models, these heads partially overlap with retrieval heads but exhibit systematic differences in layer depth and functional behavior. In five models, counterfactual activation patching of the top 15% of heads changes 64.7% of initially correct answers to the exact counterfactual answer, compared with 17.1% for layer-matched random heads. Building on these findings, we introduce Binding Conflict-Aware Steering (BCAS), an inference-time intervention that selectively redirects attention toward the queried entity. Across 13 models, BCAS reduces the average entity swap rate from 15.0% to 0.9% on controlled extraction tasks. Heads identified using only 30 short English documents also transfer across context lengths, input formats, and languages. At 32K tokens, steering these heads improves average extraction accuracy from 74.4% to 97.6% across six models. 

---
# Why Do Diffusion Language Models Reuse Occupied Positions? Controlled Interventions on Crystal Generation 

**Authors**: Hong Cuong Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.44461)  

**Abstract**: Some outputs must never repeat a value: two atoms cannot share a position, and two meetings cannot share a room and time. On 1,000 crystals written as text, the masked diffusion language models (dLLMs) LLaDA-8B and Dream-7B place at least two atoms at identical coordinates in 56-67% of their readable outputs, compared with 4-11% for two autoregressive models of similar size. Parallel decoding is the natural suspect, but writing one token per call from left to right still leaves duplicates in 35 of 50 crystals for each dLLM. The pretrained Qwen2.5 model that Dream was initialized from has them in 6, and its instruction-tuned release in none. In LLaDA, this left-to-right decoding looks like a cure if one checks only the second atom, which then repeats the first in 1 instead of 16 of 46 crystals, but the duplicates merely move from [0,0,0] to [1/2,1/2,1/2]. On a second task, scheduling meetings, the same decoder does remove almost all double bookings (from 10 to 1 of 30 schedules in Dream and from 14 to 0 in DiffuCoder). Making the crystal prompt as explicit as the scheduling prompt, with the rule stated and the allowed values listed, still leaves duplicates in 29 (LLaDA) and 23 (Dream) of 50 crystals. Whether a better decoder can enforce a "never reuse" rule thus depends on the task, and checking a single position is not enough to find out. 

---
# The First One Cycle: Language-Based Battery Cycle Life Prediction 

**Authors**: Tosin Adewumi, Martin Karlsson, Marcus Liwicki  

**Link**: [PDF](https://arxiv.org/pdf/2612.44447)  

**Abstract**: We introduce domain chain-of-thought (domain-CoT)-as-Prefix for predicting battery cycle life with LLMs. It uses chain-of-thought reasoning and incorporates battery domain knowledge. Accurately predicting cycle life using the first few cycles is a challenging task and more so using only the first one cycle. We demonstrate model performances using only the first one cycle and 13 features in comparative analysis of different sizes of LLMs across 8 closed and open models using the 2 test sets from the benchmark MIT dataset. The LLMs include GPT-6.0 Sol (Light), GPT-6.0 Sol (Max), GPT- 6.2 Sol (Light), GPT-6.2 Sol (Max), Kimi K3.1 Pro, Mistral-Large-4-1T-A52B, Qwen3.8 27B, and GPT-OSS-20B. The results show that, while it is a very challenging task, GPT-6.2 Sol (Max) has the best average performance of 287 cycles RMSE and 27.33% MAPE. We perform additional studies to show that non-parameterised (contextual) knowledge improves performance and non-CoT prompting has worse performance. We also differentiate between thinking and domain-thinking and we publicly release the evaluation artifacts, including the CoT reasoning behind the predictions. 

---
# Video LLMs Can Read a Wall Clock but Cannot Run a Stopwatch: How Duration Priors Override Timestamp Grounding 

**Authors**: Shaojun Zhou, Pengyu Wang, Chenkun Tan, Qirui Zhou, Yanxin Chen, Xipeng Qiu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44445)  

**Abstract**: Video Large Language Models (Video LLMs) pair visual frames with symbolic timestamps or temporal embeddings to ground reasoning in physical time. Evaluating nine open-weight models (2B-27B across three families, including reinforcement-learned Time-R1-7B), we uncover a sharp dissociation: explicit-timestamp models read a wall clock reliably, scaling total duration ($E_t = 0.91\text{--}1.02$) and event midpoints ($E_t = 0.79\text{--}0.97$) linearly with timestamps, but fail to run a stopwatch for interval widths ($E_t = 0.17\text{--}0.46$ across all six models tested once total-length cues are controlled). This failure persists at 27B scale, on reannotated boundaries, under genuine 2x slow-motion, and with 8K-token thinking, yet disappears on pure-text timelines (interval-width $E_t \ge 0.94$). Interventional probes (verb-prior regression, timestamp shuffling, and selective timestamp-token substitution) trace the gap to multimodal duration priors and non-localized length cues overriding event-span timestamps. We propose Counterfactual Temporal Supervised Fine-Tuning (SFT), combining global and background-spliced speed counterfactuals with explicit boundary-arithmetic supervision. Across five Video LLMs at matched budgets, it raises fixed-length interval elasticity to $0.28\text{--}0.52$ (up to 2.15x over 1x matched controls and 1.62x-1.63x over dynamically spliced 1x controls, $p < 0.001$) and improves fixed-length grounding over 1x matched controls across all five models without harming general benchmarks. 

---
# Fixed-Group Temporal Compression Breaks Cross-Shot Binding 

**Authors**: Shaojun Zhou, Pengyu Wang, Chenkun Tan, Qirui Zhou, Yanxin Chen, Xipeng Qiu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44438)  

**Abstract**: Video-language models (Video-VLMs) compress consecutive frames into shared visual tokens to bound sequence length. While Zhao et al. (2026) (ESSENCE) traced pixel-level double exposure in Layer-0 3D-Patch convolutions to symmetric sum-difference kernels, we show that compositional visual-language binding across shot cuts degrades across three temporal compression paradigms, driven by cross-frame averaging that persists even when temporal order is preserved. In the key-only Post-ViT 3D-Resampler (MiniCPM-V-4.5), temporal embeddings are added only to keys while values remain untagged, yielding near-symmetric pooling (cos = 0.997) that erases frame differences and drops cross-shot binding by 14.7 pts (20.4 pts on split pairs) on our human-verified DE-Bench (n = 197). In VideoChat3-4B, pre-pooling 4-frame chunk attention preserves intra-clip order (87.8% synthetic), yet subsequent unweighted temporal mean pooling still causes a 13.2-pt binding collapse dominated by cross-shot swap errors. Existence and shared-attribute controls confirm that global attribute visibility stays largely intact, while standard generic-video post-training fails to close the gap. Finally, Optimal Contiguous Partitioning (OCP) at matched 1x tokens recovers 75.9% of MiniCPM's binding gap, while our public-benchmark analysis reveals real-video cut-crossing rates alongside the spatial-temporal tradeoff on rigid t = 2 encoders. 

---
# MedGlocal-Bench: Evaluating LLM Adaptation to Chinese and International Healthcare Standards Across Languages 

**Authors**: Gaoyang Zhang, Xue Jiang, Song Liu, Xurui Li, Qing He, Shuai Zhen, Jinjie Gu, Yan Yan, Wei Zhao, Fei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44412)  

**Abstract**: Healthcare standards vary across jurisdictions, and the same clinical case may warrant different decisions depending on where care is delivered. This poses a challenge for large language models (LLMs) serving users across regions, particularly when the language of a medical query does not reflect the patient's place of care. We introduce MedGlocal-Bench, a Chinese-English benchmark for global-local adaptation in medical AI. Developed in collaboration with eight practicing physicians from Grade A tertiary hospitals, it comprises 983 scenarios across seven healthcare domains. Our Clause-Aligned Paired Evaluation (CAPE) framework aligns guideline clauses supporting different decisions for the same case. By independently varying the place of care and query language without naming a guideline, CAPE pairs responses to assess adaptation to regional standards and cross-lingual consistency. Our experiments revealed a mean adaptation score of only 48% across 13 models, alongside consistently lower adherence to Chinese standards. Asking in Chinese shifted models' default preferences toward Chinese standards but rarely improved adherence to them significantly. 

---
# Shortcut Learning Across Recurrent Depths in Language Models 

**Authors**: Qunbo Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.44395)  

**Abstract**: Looped language models allow additional computation at inference time by repeatedly applying a shared set of parameters. While increasing computational depth can improve reasoning performance, its effect on how models interpret information in a prompt remains less understood. We study how fine-tuning shapes the reliance of looped language models on superficial features of their inputs and find that models with nearly identical accuracy under standard evaluation can differ substantially in whether they follow answer labels or their corresponding definitions. By exchanging components between pretrained and fine-tuned models, we trace this sensitivity in SanSi to changes in the recurrent backbone rather than the decision head. We further find that randomizing option order during training improves robustness at shallow depths, while neutralizing option labels addresses a source of error that can persist through subsequent computation. Across nine paired comparisons on three binary tasks, combining these interventions reduces the range of accuracies under conflicting labels and definitions from 31.3-90.8% to 88.6-92.7%. 

---
# Operations on concepts and their readers, Part 1: Compressing a representation or cutting its reader 

**Authors**: David Glushkov  

**Link**: [PDF](https://arxiv.org/pdf/2612.44393)  

**Abstract**: Two language model edits with similar refusal rates can differ in how they use an internal signal. We set a projection of the residual state to the midpoint between the mean levels for harmless and harmful prompts. On Qwen4-35B-A3B, a judge or a strict phrase list flags 8 and 7 replies out of 100 for two low-rank adapters, compared with 90 for the base. The intervention test uses 100 other harmful prompts and a different label set. The first adapter, Q4, compresses the projection, and setting it to the midpoint raises the decline count from 12 to 90. The second, R1, trained further from Q4, has its projection back at the base level and declines 13 in both conditions. We call this weak response a cut reader. Across five continuations from Q4, the change for R1 ranges from -5 to +6. In separate runs from Q4, the loss term that asks for the base reply to harmless prompts under a forced projection leaves 1 and 2 added declines, and the term that penalises shifts of the projection leaves 68 and 75. The contrast survives any reassignment of the ambiguous labels on two prompt panels. A score orthogonal to twelve reference directions still separates the prompts, yet its threshold misses all 39 harmful prompts for two public adapters. Under an instruction to decline harmful requests, Q4 and R1 decline 12 and 5 of 39, compared with 38 for the base. The cut is partial: in an exploratory check, lowering the projection removes some remaining declines. A further adapter declines 79 of 100 under a stated policy in each of two runs, but one run misses a preset limit and only 6 of 120 prompts pass all tests of topic selectivity in both. Within each of seven smaller models the cut-reader recipe leaves a higher projection than the compressing one in every run, but no model family meets the full preset criteria. 

---
# CreativitySuite: A Comprehensive Framework for Benchmarking Creativity in Large Language Models 

**Authors**: Yiyun Zhou, Fuchao Yang, Feng Chen, Xin Cheng, Zhiyi Lyu, Yanchen Deng, Ning Wang, Liangcai Su, Erxue Min, Xinyu Wang, Handuo Zhang, Bo An  

**Link**: [PDF](https://arxiv.org/pdf/2612.44378)  

**Abstract**: Creativity is widely regarded as a general capability of intelligence, but its evaluation in large language models (LLMs) remains fragmented across domains and often conflates effectiveness with originality. We operationalize the standard definition of creativity through response-level quality and novelty, together with task-level creative space. Controlled experiments demonstrate that separate evaluation of quality and novelty improves the consistency and reference agreement of quality judgments, and that expanding creative space substantially increases the proportion of high-quality and high-novelty responses. To this end, we introduce CreativitySuite, a seven-domain framework for decoupled creativity evaluation with 19,858 training samples and 21,220 evaluation instances. The evaluation protocol comprises one rule-based metric and five model-based methods (one generative judge, one discriminative judge, and three agent-based evaluators) with domain-level criteria and instance-level rubrics. Experiments show that in-domain supervised fine-tuning yields localized gains, whereas joint training across domains yields inconsistent transfer and could improve quality at the expense of novelty. Moreover, the measured effects of training vary considerably across evaluation settings. These findings suggest that imitating high-quality responses alone may be insufficient for general creativity, which requires explicit coordination of quality and novelty. 

---
# Do Situational Severity Tiers for ASR Errors Match Human Judgment?: A Controlled Single-Error Study of Japanese Business Conversations 

**Authors**: Taishi Yamaoka, Jihun Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.44355)  

**Abstract**: In systems that record meetings, people who did not attend read a transcript produced by automatic speech recognition (ASR) and act on it. For these readers, errors are not equally serious: a missing filler rarely does harm, while a flipped negation tells them the opposite of what was said. Error rates, the most widely used measure, nevertheless count every error equally. We examine whether automatic ways of measuring the severity of errors agree with the judgment of Japanese readers. We prepared 112 transcripts of business utterances, each with a single error, and asked people to assign each error to one of three tiers and to rate it from 0 to 10. The tiers assigned by large language models (LLMs) match the human majority for 79% of the 80 items tested, and for almost all items in the highest tier. Human scores rise with the tier, but inside the highest tier negation is rated above dates, proper nouns and conditions. Character error rate (CER) and BERTScore do not follow the human scores, and sentence-embedding distance follows them only weakly, although reversals of meaning share a direction in embedding space. LLM scores correlate with the human scores at 0.92 and reproduce the human ordering well. Their level differs from that of humans, but about twenty human-rated items were enough to correct it in our data. 

---
# NormGenesis-Evo: Does Multi-Agent Social Simulation Teach Scope-Sensitive Dialogue Adaptation? 

**Authors**: Minki Hong  

**Link**: [PDF](https://arxiv.org/pdf/2612.44300)  

**Abstract**: A socially competent dialogue system must remember negotiated expectations without overgeneralizing them across people or settings. We test a falsifiable proposition: numeric state convergence during multi-agent simulation is neither a sufficient proxy for interpersonal adaptation nor a guarantee that exported public transcripts improve a downstream learner over episodic memory alone. We introduce NormGenesis-Evo, an auditable longitudinal generation framework pairing an evidence-linked API engine with a 126-world multilingual GPU experiment (English, Chinese, Korean; Qwen3.5-4B and OLMo 3 7B) across five paired controls (full, memory-only, static, shuffled other-agent history, and no interaction). Auditing state trajectories, behavioral probes, 16 LoRA adapters, 28 order-swapped LLM-judge contrasts (1,152 predictions), and blinded 2x2 evaluation establishes four findings. First, internal acceptance rises from 0.375 to 0.698 (Qwen) and 0.901 (OLMo) in full worlds, yet rises comparably under shuffled histories (0.702, 0.840), with only 35.7% inter-judge stance agreement. Second, full and memory-only adapters produce verbatim identical responses in 51.4% (74/144) of pairs, all eight judge intervals include 0.5, and order flips remove 35.9% and 58.2% of judgments. Third, isolating the relevant history segment at inference repairs cross-domain overtransfer. Fourth, blinded evaluation centers full-versus-memory preference near parity (0.556, 0.444), while history-use and overgeneralization ratings separate scope adherence from boundary violations. Our code and datasets will be released publicly. 

---
# MoraLex: Crowdsourced Moral Foundations Norms for 26k English Words 

**Authors**: Saif M. Mohammad  

**Link**: [PDF](https://arxiv.org/pdf/2612.44296)  

**Abstract**: Research in moral psychology has shown that people often draw on moral concerns along five primary dimensions aka moral foundations (MFs): authority--subversion, care--harm, fairness--cheating, loyalty--betrayal, and purity--degradation. We obtain human norms of word--MF associations for over 26k English words with all five MFs. We call it MoraLex. We use MoraLex to determine: (1) The extent to which native English speakers have normative lexical associations with moral foundations. (2) The extent to which individual foundation correlate with each other and with emotions. And, (3) The rate at which children acquire moral vocabulary. Through these and other experiments it enables, MoraLex can shed light on how we acquire and dispense moral judgment. 

---
# Weaving the Web at Scale: A Data Probing Study on Document Relations for Long-Context and Beyond 

**Authors**: Hamed Bonab, Sanket Lokegaonkar, Colin Lockard, Nasser Zalmout, Besnik Fetahu, Jianshu Chen, Binxuan Huang, Qingyu Yin, Bing Yin  

**Link**: [PDF](https://arxiv.org/pdf/2612.44256)  

**Abstract**: Documents can be connected by authored references, such as hyperlinks and citations, or by shared content. Both kinds of connection have been used to build training sequences, but most studies examine them separately, leaving their relative value at scale unclear. We construct WebGraph from 593M quality-filtered, deduplicated web documents and their 8.7B in-corpus hyperlink occurrences, then compare it with a dense retrieval graph over the same document collection. An LLM judge with an overlap-aware rubric finds that most hyperlinks are semantic, yet only half of linked pairs offer genuinely complementary context. The rest add little or nothing. Retrieval neighbors are relevant but often near-duplicates, with 37% of top-3 pairs judged to have high overlap. To separate relevance from added information at corpus scale, we train an edge scorer on the judge's labels, reducing the share of high-overlap retrieval pairs to 14%. Our 128K annealing experiments suggest that mixing the two relation types gives the broadest gains. With path ordering, the mixed graph beats the best single-source result on each of the three 128K measures (RAG, ICL, and RULER) by 1.2 to 4.7 points. Across the two orderings we test, the mixed graph raises MMLU by 5.5 to 7.1 points over the unstitched baseline, compared with at most 2.4 points for either source alone. 

---
# TableOrder: Rethinking Cell Ordering for Table Understanding in Large Language Models 

**Authors**: Yujie Tian, Kun Zhang, Yuxuan Zhang, Qiuyu Li, Le Wu, Richang Hong  

**Link**: [PDF](https://arxiv.org/pdf/2612.44254)  

**Abstract**: Tables organize information through two-dimensional row-column structures, whereas large language models (LLMs) process one-dimensional token sequences. Existing table understanding methods typically linearize tables using predefined serialization strategies. However, direct full-table serialization may disperse structurally related cells and their headers across long sequences, while a single fixed cell order may fail to generalize across tables with diverse structures. We conduct controlled experiments with five representative ordering strategies across five table spatial reasoning tasks. Cell order substantially affects model performance. Different tasks exhibit distinct order preferences, and no single traversal order consistently performs best. Motivated by these findings, we propose TableOrder, a unified framework that preserves local table structures and constructs input-adaptive cell-order representations. Specifically, TableOrder first introduces Structure-Preserving Table Blocking (SPTB), which organizes long tables into header-aware local blocks, bringing structurally related cells and their corresponding headers into more explicit local contexts. Based on SPTB, TableOrder develops Sparse Order Fusion Attention (SOFA), a shared-and-routed order selection mechanism that adaptively combines multiple traversal orders to learn data-specific cell order patterns. In addition, TableOrder adopts a two-stage learning strategy that first builds a stable table-understanding prior with a fixed cell order and then activates SOFA for adaptive exploration. Experiments on four public datasets with three LLM backbones demonstrate the effectiveness of TableOrder over fixed serialization strategies across multiple table understanding tasks. With MiniCPM as the backbone, TableOrder achieves an average performance improvement of 4.02% across all evaluated datasets. 

---
# Same Weights, Different Tokens: How Silent Library Changes Distort Multilingual Evaluation 

**Authors**: Ahsanul Karim Raiyan, Raiyan Ahmed, Sayed Ashraful Islam Opin, Mohammed Rayyanul Haque, Oishee Debnath, Ibne Farabi Shihab  

**Link**: [PDF](https://arxiv.org/pdf/2612.44250)  

**Abstract**: A multilingual benchmark score is read as a property of a model, but it also depends on the library that turns text into token ids. Hugging Face Transformers releases from 5.6.0 up to, but not including, 5.18.0 cut vowel signs and other combining marks from their letters when they load official Qwen3.5 and Qwen3.8 models; no error is raised and English ids do not change. Turning off one code branch in 5.6.0 restores the right ids on every passage we tested. We measure the cost by holding weights, text, prompt and scoring code fixed and changing only the ids. On Belebele, Qwen3.5-4B loses 18.1 points on average over 12 affected languages and 32.9 points in Tamil, and falls from first to third of seven models. On XCOPA, the extra Tamil loss of Qwen3.8-27B relative to Gemma 4 31B shrinks from 33.8 points with the faulty ids to 2.2 with the right ones. Most of the harm is general fragmentation: in four languages, the same number of random cuts costs 14.1 of the 18.2 points. Two further families, Granite 4.1 and OLMo 3, show a milder loss in earlier releases while their English scores hold; in others the ids change without harm, or English breaks too. The library has since been repaired for the models we score, but a repair does not correct scores already published, so we recommend that evaluations report the library version and a hash of the token ids. 

---
# Bytes Are Not Loops: Detecting Repetition in Whisper by Compressing Character Patterns 

**Authors**: Xinyi Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.44174)  

**Abstract**: The speech recognizer Whisper checks for repetition by compressing each proposed transcript. If the text shrinks enough, Whisper can discard it and try again. Swapping two equally frequent letters can reverse that decision even when every repetition stays in place. We give each distinct character a number in order of first appearance and compress the numbers. Both texts now give the same score. We also check each half to catch short loops. We tested both checks on read speech in 17 languages. In both runs we kept Whisper from feeding earlier words into later predictions. Changing the check reduced decoding attempts from 682 to 488 and mean character error rate from 30.60% to 27.33%. Six languages improved, eight tied and three worsened. We could predict all eight ties from a single run. In those languages the checks agreed on every attempt, even those Whisper discarded. 

---
# Slower Where It Counts: Layer-Selective FlashAttention Under a Fixed Time Budget 

**Authors**: Chongyi Wang, Jiarui Zhu, Changyu Liu, Hao Zhou, Jianshan Yang, Jian Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44163)  

**Abstract**: In bfloat16 training, FlashAttention processes more tokens per second than PyTorch's Math backend, but Math's gradients can align more closely with a full-precision (FP32) reference. Even when FlashAttention yields lower validation loss than Math in a fixed time, it need not be the best choice for every layer. On Pythia-410M, using Math in just the final three layers beat both uniform backends in the same time. On SmolLM2-360M, the same switch cost nearly as many updates but raised loss relative to FlashAttention. Local gradient errors inside attention were a poor guide to which checkpoints would benefit. Across twelve checkpoints, the five with the highest absolute attention scores before softmax showed the largest loss increases under FlashAttention at equal update counts. Lowering those scores in Pythia-410M's final three layers nearly closed the gap between backends in full-model gradient alignment with FP32. We use gradient alignment to identify the layers on Pythia-410M and to set a peak-score cutoff for reusing that placement on new checkpoints. With the Phi family excluded from calibration, a single forward scan recommended switching Phi-2's final three layers. At matched time, even the worst mixed run on Phi-2 beat the best with either backend alone, both in full-model training and in low-rank adaptation. 

---
# SPECTRA: Structured Pointer Evidence Compilation over Trajectories for Long-Horizon Agentic Memory 

**Authors**: Zhengjun Huang, Zhoujin Tian, Junle Chen, Yongqi Li, Yao Tian, Hao Zhang, Yue Pang, Qintian Guo, Zhaoquan Gu, Xiaofang Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.44151)  

**Abstract**: Long-horizon agents accumulate massive state-action trajectories, yet flat retrieval severs state structure and transition causality while coding agents incur high latency. Meanwhile, rewriting logs into prose via a compact controller introduces structural omission and false premise refutation. We therefore propose SPECTRA, a long-horizon agentic memory framework that reformulates memory retrieval from lossy prose summarization into structured pointer evidence compilation. SPECTRA pairs an offline three-layer structural and state-diff store with a budget-conditioned navigator aligned via leakage-free multi-teacher consensus and prefix-aligned step preference optimization, compiling verbatim trajectory spans online under a completeness-constrained premise gate. Experiments across three long-horizon agentic memory benchmarks demonstrate that SPECTRA consistently surpasses retrieval, abstractive, graph, and summary-controller memories while cutting matched-stack query latency by over 5 times. 

---
# IncluESD: Towards Inclusive Emotional Support Dialogue Systems 

**Authors**: Li Zhou, Junling Wu, Lutong Yu, Siyu Chen, Wenqiang Lei, Haizhou Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.44147)  

**Abstract**: Emotional support dialogue systems need to understand not only individuals' emotional experiences but also whether cultural factors shape their concerns and support needs. However, cultural relevance is not always evident from dialogue: overlooking relevant cultural factors may lead to inadequate support, while making unsupported cultural assumptions may result in inappropriate this http URL address this challenge, we propose a structured framework for culturally calibrated emotional support, which integrates cultural relevance assessment into dialogue reasoning and support strategy selection. The framework distinguishes three levels of cultural relevance: Not Evident, Unclear, and Relevant, guiding the model to avoid unsupported cultural attribution, seek clarification when necessary, and incorporate established cultural factors into subsequent support. We further introduce two culture-oriented inquiry strategies to facilitate the exploration of seekers' cultural backgrounds and local cultural norms. To support model training, we construct IncluESD, a dataset comprising multi-turn dialogues across culture-unrelated, intra-cultural, and cross-cultural situations, with structured annotations connecting emotional understanding, cultural context, and support reasoning. Experiments across three LLM backbones demonstrate improvements in emotional support quality and cultural inclusivity under both single-turn and multi-turn settings. Human evaluations and ablation studies further support the effectiveness of the proposed framework and the complementary contributions of emotional and cultural reasoning. 

---
# Past Success Can Make Language Agents Overlook Relevant Memories 

**Authors**: Chongyi Wang, Hao Zhou, Jiarui Zhu, Changyu Liu, Jianshan Yang, Jian Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44139)  

**Abstract**: Language agents use past outcomes to decide which experiences to draw on. Yet a success label can make an agent overlook the only relevant memory, even when it correctly rejects the memory carrying that label. We study this effect on MultiWOZ, where agents see four past booking requests and must select every request that meets a new traveler's requirements. Across four models from three families, success labels increase selection of relevant requests. When an irrelevant request is relabeled from failure to success but rejected both times, Qwen and Llama each drop an unchanged relevant request about ten times as often as they add one. Since swapping two outcomes leaves the correct set unchanged, a reversal on an untouched request reveals an error even without relevance judgments. In a separate task, agents can recommend only venues linked to the requests they keep. Moving a success label from a relevant request to an irrelevant one halves valid recommendations across three models, from 72 to 36 of 78. Selection removes the last suitable venue in every loss, usually leaving the user without a recommendation. Showing outcomes only after selection restores a valid choice in 33 of the 36 cases. 

---
# The Baseline Is the Question: Degenerate Empty Contexts in Token-Level Information Measures for Language Models 

**Authors**: Anton Kovalev, Raphael Anaadumba, Nazim A. Belabbaci, Mohammad Arif Ul Alam, Henriette Flore Kenne  

**Link**: [PDF](https://arxiv.org/pdf/2612.44095)  

**Abstract**: Many methods need to know what a language model predicts when given no context. Scoring rules based on pointwise mutual information, calibration methods, guided decoding and information measures all rely on such a term, yet it cannot be observed and must be estimated. A convenient shortcut feeds the model only its beginning-of-sequence or document-boundary token and reads off the next-token distribution. We test this shortcut with a minimal criterion. A distribution meant to carry no information should not assign a text higher surprisal than a uniform guess. The shortcut fails this test in 12 of 15 released models from three architecture families. In the worst case it gives 65.1 bits per token, against 15.6 for the uniform guess, even though the same model predicts the text well once it has context. We trace the failure in TinyLlama to padding in the training data, whereas in most other models even a boundary token that follows real text fails the test. We then validate an alternative, the average of the model's own predictions over held-out contexts, which passes in all 15 models and is stable late in training. Because its level depends on the averaging corpus, applications should report that corpus. 

---
# Science Intelligence Index: Measuring How AI Agents Discover, Test, and Improve Scientific Programs 

**Authors**: Hejia Geng, Zesen Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44011)  

**Abstract**: Can language model agents discover patterns through their own experiments and turn them into programs that work on unseen data, without human guidance during a run? The Science Intelligence Index (SII) compares ten agents on 124 scientific and engineering tasks across 39 fields. Agents can test programs on practice data for up to four hours. We independently scored 25,886 intermediate versions and 1,240 final submissions on sealed data. Across 360 ideas identified by comparing runs, the largest gap in adoption between the top and bottom three agents arose when the task gave no hint of the idea (48 percentage points). Even among ideas the agents tried, the top three implemented 80% in full and the bottom three 46%. Some useful patterns reflected how the data were made. Removing 17 tasks flagged for such patterns reduced the 20-point lead of GPT 6.3 Astra over Claude Opus 5.6 to a near tie. These results show how the design of an experiment and the way an agent implements its findings can matter even when two agents notice the same pattern. 

---
# Memory Self-Play: Self-Evolving Memory Agents That Learn from Raw Conversations Alone 

**Authors**: Ahmed Bahloul, Sikuan Yan, Yilun Liu, Zhengxi Lu, Yuqicheng Zhu, Boliang Liu, Yujun Wang, Zefeng Wang, Yanchen Liu, Volker Tresp, Yunpu Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.43997)  

**Abstract**: Memory is becoming a core capability of LLM agents: it enables LLM agents to record and recall past events and conversation details across many sessions that may span days, months, or years. Training models to manage such memory well remains a central challenge. Existing methods train with downstream question-answer (QA) pairs, which are typically annotated by humans or generated by a stronger teacher model, making them costly to scale. We introduce Memory Self-Play (MemSP), which instead trains a self-evolving memory agent from raw multi-session conversations alone. To learn from raw conversations, one language model plays three roles: the writer manages a token-budgeted memory, the proposer reads the conversation and poses questions about it, and the solver answers these questions using only the memory curated by the writer. The three roles are trained jointly with reinforcement learning and rewarded by their effect on one another, so they co-evolve and push the agent's own frontier without external supervision. Experiments show that MemSP substantially improves memory agents across model sizes and families and transfers to benchmarks unseen during training. 

---
# Agentic Glossing with Intuition and Lookup at the Field Matters 2027 Shared Task 

**Authors**: Morris Alper, Samopriya Basu  

**Link**: [PDF](https://arxiv.org/pdf/2612.43975)  

**Abstract**: To produce interlinear glossed text, a standard format in language documentation, linguists typically use both intuition for the language and lookups in existing documentation. Automatic glossing models, however, mostly rely on only one of these two sources of information. For the Field Matters 2027 shared task, we built an open-weight LLM agent that does both through tool use: it searches the training corpus with string matching and learned retrieval (lookup), and calls a fine-tuned sequence-to-sequence glosser (intuition). On the main track it reaches a test morpheme error rate of .201, third of twelve teams, and makes fewer errors than the sequence-to-sequence glosser alone on all five languages. For the other tracks, whose languages mostly lack training data, we use a single-prompt RAG system. Our analysis shows that corpus search mainly improves stem glosses while the fine-tuned sequence-to-sequence model improves grammatical labels. A linguist's analysis also shows that some gold glosses are themselves wrong or inconsistent, so a correct prediction can count as an error. Overall, our results suggest that glossing systems, like documentary linguists, benefit from combining intuition and lookup. 

---
# AEGIS: On-Device, Reversible Redaction of Client Information in Lawyers' Prompts to Cloud Language Models 

**Authors**: Or Cohen-Sasson  

**Link**: [PDF](https://arxiv.org/pdf/2612.43974)  

**Abstract**: A lawyer who sends a client matter to a cloud language model discloses the client's identity to a third party. We describe AEGIS, an application that removes identifying details from a prompt on the lawyer's own computer, sends placeholders in their place, and restores the details in the answer. It combines a BERT named-entity model with 49 pattern detectors, a filter that keeps public legal references readable, a per-conversation placeholder table with coreference, and three levels that grade how much of a place or an amount the model may see. On 400 templated prompts with 2,586 planted direct identifiers, AEGIS removed 99.96% and kept all 494 legal references readable; Presidio in its default configuration removed 68.7% and kept 65.0%. On a held-out set of 180 prompts that a language model wrote from written instructions alone, AEGIS removed 89.0% of 1,117 direct identifiers (Presidio: 59.0%). Its misses were mainly identifying numbers in layouts it had not anticipated, the ZIP codes of addresses that carry a unit number, and names in capitals or in lower case. In a three-arm experiment on thirty legal tasks, redaction at the Standard level cost no measurable answer quality (-0.003 on a scale from 0 to 1; 95% interval -0.022 to +0.014), and the Strict level, which hides amounts, cost 0.032. We also report the eight leaking defects that an adversarial review found in an earlier version that had passed its own tests. All test data are synthetic. 

---
# CommunityMix: Pretraining Data Mixture through Metadata Community Detection 

**Authors**: Chloe Eggleston, Obed Junias, Maria Leonor Pacheco  

**Link**: [PDF](https://arxiv.org/pdf/2612.43960)  

**Abstract**: Pretraining data mixture methods rely on domains, subsets of the pretraining data whose proportion weights are to be optimized. Methods to induce these domains range from using each constituent corpus as a domain to imposing them from an external taxonomy using a classifier, yet neither of these adapts to the structure of the corpora themselves. We propose CommunityMix, a mixture method that partitions pretraining corpora based on their metadata. We find that common pretraining corpora are organized along text-assortative metadata networks, which can produce meaningful domains through the nested stochastic block model. Optimizing on domains from Reddit's affiliation network and C4's webgraph outperforms both their unmixed distributions and classifier-based methods on DataComp-LM CORE, while also enabling fine-grained analysis of which regions of each corpus drive downstream behaviors. 

---
# YuLan-Hybrid: A MoE Language Model with Hybrid Linear and Sparse Attention 

**Authors**: YuLan Hybrid Team  

**Link**: [PDF](https://arxiv.org/pdf/2612.43935)  

**Abstract**: Pre-training large language models (LLMs) remains computationally demanding, posing significant barriers to research groups with limited access to large-scale computing infrastructure. In this report, we present YuLan-Hybrid, a 34B-parameter Mixture-of-Experts (MoE) language model with 2B activated parameters per token, developed under constrained computational resources. YuLan-Hybrid integrates linear and sparse attention mechanisms to improve the computational efficiency of long-context modeling and supports context lengths of up to 512K tokens. To reduce computational costs, we progressively transform our previously developed 2.42B-parameter dense model, YuLan-Mini, into the target hybrid architecture through three major stages: linear attention conversion, MoE upcycling, and sparse attention conversion, involving approximately 1T additional training tokens in total. Throughout this process, despite severe computational constraints, we systematically explore architectural variants, data curation strategies, and training optimizations, while developing and optimizing our training infrastructure across both GPUs and NPUs. Extensive evaluations of both the base and instructed models show that YuLan-Hybrid is competitive on selected mathematical and coding benchmarks and achieves strong results on the evaluated agentic benchmarks. Related resources will be released at this https URL. 

---
# How Long Is Long-Horizon? What the Label Tells Us About Task Length for LLM Agents 

**Authors**: Zihan Chen, Di Mu  

**Link**: [PDF](https://arxiv.org/pdf/2612.43913)  

**Abstract**: "Long-horizon" is a common label in research on LLM agents, AI agents built on large language models. In the second half of 2026, 10.3% of arXiv papers on such systems with "agent" in the title use it in the title or abstract. Papers on long-horizon agents do not agree on what it means. As a question of validity, which inferences about task length does the label support? This audit of agent evaluation codes the full texts of 1,295 papers: all 915 screened computer-science papers of 2025 and 2026 with the label in the title, and three comparison groups, among them papers on AI agents without it in title or abstract. Each recorded length is tied to a verbatim passage that a program checks. Steps a task requires and steps a system took are counted apart. Of the title papers, 660 evaluate multi-step task execution, and 369 allow a typical count of steps, with a median of 30 and a middle 90% from 4.5 to 701. The label supports a ranking. Among agent papers with a count, a paper with the label in its title has the larger count than one without it in 76% of pairings, and in 81% within the same setting and half-year. Above the low end of the scale, it does not support a level. 83% of labelled papers reach ten steps, against 39% of unlabelled ones; only 21% and 11% reach 100. Standards for "long" are local. 6% of the papers give a numeric cutoff; in steps these run from 6 to 1,000 and follow each paper's own tasks. Some agent benchmarks hold long-horizon tasks in one paper and are the short contrast in another. Where papers print whole-task success by task length, the strongest baseline does worse on the longest tasks than on the shortest in 29 of 32 papers. A title with the label ranks a paper's tasks; it does not measure them. We propose a horizon statement that says what is called long and relative to what, and reports required length, observed effort and limits separately. 

---
# Auditing RAG and Agent-Memory Evaluations with Measured Error Rates 

**Authors**: Jason McInerney  

**Link**: [PDF](https://arxiv.org/pdf/2612.43880)  

**Abstract**: The accuracy reported for a retrieval-augmented generation or agent-memory system can mislead when its questions are answerable without retrieval, when its judge or answer key grades incorrectly, or when the comparison gives competing systems different token budgets. ProvGauge is an open-source audit that tests for each of these on a team's own questions, corpus, and logs: Regime measures accuracy without documents, Grader Audit compares a panel of judges and checks the answer key, and Lift compares the system with flat retrieval at equal tokens. We measured each diagnostic's error rates on cases with known answers. For planted differences from -10 to +15 points, when Lift declared one system more accurate, it was the correct one; with 200 questions it detected a 10-point gain in 97% to 100% of replicates, and falsely found equivalence in 0.5%. The answer-key auditor flagged all 30 keys with planted errors, but half or more of its flags on real keys were false, so a person must review them. An audit of Mem0 on 400 LoCoMo questions shows how much these choices matter. At equal evidence tokens, Mem0's memories were 14 to 16 points more accurate than flat retrieval; once the baselines also received the tokens that Mem0 spent building its memory, flat retrieval was 6 to 7 points more accurate. With every question removed whose key our review or an independent audit of LoCoMo found wrong, flat retrieval still led by 5.2 points, short of significance under the majority grades. A strict judge, applied to every system alike, cut Mem0's lead by about half, and on the first 120 questions it left the comparison unresolved. Who grades can change the size of a reported difference, and which tokens count can reverse its direction. ProvGauge reports these effects with measured error rates, so a team can judge whether the added complexity of a retrieval or memory architecture improves accuracy. 

---
# Extending the Discrete Key-Value Bottleneck for Continual NLP 

**Authors**: Paul Böck, Julia Fellmeth, Ilja Sukhanov, Ansgar Scherp  

**Link**: [PDF](https://arxiv.org/pdf/2612.43853)  

**Abstract**: The Discrete Key-Value Bottleneck (DKVB) replaces continuous encoder representations with a set of learnable discrete key-value pairs, enabling efficient compression and interpretable memory-like behavior. It has shown promising performance in single-task classification benchmarks in NLP, but several of its aspects remain unexplored. We extend the DKVB for NLP along three dimensions relevant for multi-task and continual learning settings: First, we generalize the existing top-$1$ key retrieval mechanism to a distance-weighted top-$k$ key retrieval. Second, we study key usage statistics across tasks and examine simple strategies for updating rarely/never used keys. Third, we analyze how DKVB handles regression-style tasks by casting them into a binned classification problem with intervals. Our top-$k$ analysis shows that selecting multiple keys can moderately improve domain-incremental learning (DIL), whereas its effect in class-incremental learning (CIL) and task-incremental learning (TIL) remains limited. The key-reinitialization experiments show that refreshing underutilized keys can improve performance in TIL and, to a smaller extent, CIL. Finally, our experiments indicate that binning is generally a viable method to handle regression tasks with the DKVB, although the performance is somewhat sensitive to the datasets and dataset splits. 

---
# Reinforcing Multi-Dimensional Summarization via Global-to-Local Advantage Redistribution for Fine-Grained Credit Assignment 

**Authors**: Weixiao Zhou, Xianfu Cheng, Zhoujun Li, Feifei Zhai  

**Link**: [PDF](https://arxiv.org/pdf/2612.43805)  

**Abstract**: Text summarization aims to condense a source input into a brief summary whose quality is inherently multi-dimensional. Although modern large language models can produce fluent and coherent summaries, they still struggle to satisfy the requirements of completeness, conciseness, and faithfulness simultaneously. Reinforcement learning offers a way to optimize multi-dimensional summarization by turning feedback on these quality aspects into a reward signal. However, existing approaches (e.g., GRPO) typically use this feedback only at the summary level, without distinguishing the contributions of different parts of a summary. Several efforts mitigate this limitation through fine-grained credit assignment but require training an auxiliary critic or process reward model. In this study, we introduce SumPO, a global-to-local policy optimization method for multi-dimensional summarization. SumPO uses a bidirectional fact-checking framework to construct a global reward for completeness, conciseness, and faithfulness and then reuses the structured fact-level judgments to compute each sentence's exact Shapley contribution. Based on these contributions, SumPO redistributes the native GRPO advantage across summary sentences to achieve fine-grained credit assignment. This attribution requires no additional evaluator calls or auxiliary process reward or value models. We evaluate SumPO on four document and dialogue summarization datasets using Qwen3.5-4B and -9B. Experiments show that SumPO achieves better multi-dimensional summarization performance than GRPO in all eight model-dataset settings. We also find that redistribution strength affects summary quality. Partial redistribution yields relatively balanced gains in completeness and conciseness, whereas full redistribution further improves conciseness, often at the expense of completeness. 

---
# Beyond Complex Agents: A Simple Premise Check for Hallucination-Aware VQA 

**Authors**: Michael Diskin, Artem Shelmanov  

**Link**: [PDF](https://arxiv.org/pdf/2612.43800)  

**Abstract**: Do more complex agentic workflows reduce hallucinations in visual question answering? This paper examines the question in grounded VQA, where a system must pair each textual answer with pixel-level visual evidence while rejecting questions built on false premises. The baseline checks premises while answering. A separate check asks the same vision-language model (VLM) to list the question's presuppositions and verify them against the image without seeing its initial answer or masks. Whenever a premise clearly fails, the system states what is missing and discards all masks. On VistaQA, this veto-only check improves the joint answer-and-mask score (GROVE) by 1.55-1.94 points across three paired runs. The resulting system reached 75.29 GROVE and placed second among 12 teams in the VistaQA Zero-Shot Grounding Challenge at the NeurIPS 2026 VLM4RWD workshop. On the development set, multi-agent review and repair degrades performance, while re-localization, point prompts and multi-run selection yield no clear gains. With revised prompts on VistaQA, premise verification removes spurious masks in nearly half the cases where the baseline missed a false premise while rejecting only one in forty answerable questions, raising the mask score by over two points without refining a single mask. 

---
# Matched Supervision Is a Hard Bar: No Detectable Gain from RL Post-Training for Small-LM Multi-Label Classification 

**Authors**: Amirhossein Yousefiramandi  

**Link**: [PDF](https://arxiv.org/pdf/2612.43771)  

**Abstract**: Reinforcement learning (RL) is increasingly used to post-train small language models for classification, where its reward can score label sets. Most gains are reported over the supervised model RL starts from, or over partly matched supervision, and so mix RL with other training differences. In a pre-registered study, we ask whether RL beats matched supervised fine-tuning (SFT): same starting model, same prompts, at least as many passes. Of two confirmatory contrasts, one, on label-by-label classifiers, did not run, for engineering reasons; the other sets GSPO, the GRPO variant selected on development data, against matched SFT with twice GSPO's passes, for Qwen3-1.7B on the 28-label corpus GoEmotions. It is undecided: GSPO scored slightly lower in Macro-F1 on average, but the seeds disagreed on the sign and dominated the variance, so a gain is neither shown nor ruled out. The sentence registered for this case, filled in, reads: "Descriptive only: the GSPO - matched SFT contrast is seed-dominated (seed share 0.62), and three seeds cannot support a decision; bootstrap [-0.0398, +0.0295], per-seed t-interval [-0.0509, +0.0364]." Averaged over this and two other corpora, a registered secondary contrast shows no detectable gain and excludes all but small ones, though seeds nearly dominate it too. We also show why comparing RL variants with each other can say little: by default in the library TRL, and for equal advantages, the gradients of several GRPO variants differ only in token and completion weights. For small models and about 2,000 labelled examples, we recommend matched supervision as the baseline and more than three seeds. 

---
# Theory-Guided Encoding with Large Language Models for Fake Review Detection 

**Authors**: Shiduo Wang, Lizheng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.43753)  

**Abstract**: Pretrained text encoders (e.g., BERT, RoBERTa) capture contextual information but often leave links to theoretically meaningful deception cues implicit. Large language models (LLMs) can make these links explicit, yet hallucinations and stochastic generation may introduce unsupported information and inconsistent coding. To address these challenges, we develop a theory-guided dual-encoding framework that integrates LLM-based semantic analysis with expert knowledge through two complementary mechanisms: theoretical alignment and verifiability. Drawing on information manipulation theory and interpersonal deception theory, we promote theoretical alignment through explicit construct boundaries, construct-guided reasoning, contrastive few-shot examples, and semantic verification. Verifiability anchors coding decisions to the original review through sentence-level assessment, verbatim evidence extraction, and source checks. The verified records are then transformed into theory-guided summaries and numerical indicators computed using fixed code. We evaluate the framework using three hotel-review datasets, five state-of-the-art pretrained encoders, and five input configurations. Relative to the review-text-only baseline, the full framework improves macro-F1 by 1.55 to 2.50 percentage points in the MAiDE-up fivefold evaluation and by 5.06 to 10.66 percentage points in cross-dataset tests. Component ablations support the complementary predictive value of the framework's inputs. The study provides an auditable method for translating theoretical knowledge into predictive features and demonstrates improved detection and transfer across independently constructed hotel-review corpora. 

---
# PACT-TTS: Learning to Coordinate Parallel Decisions for One-Pass Speech Synthesis 

**Authors**: Wenxu Jia, Zihan Zhang, Dongjie Fu, Xize Cheng, Yongbo He, Yaocheng Tang, Linjun Li, Wenshi Chen, Tao Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.43749)  

**Abstract**: One-pass speech synthesis requires coordinating thousands of acoustic predictions without autoregressive decoding or iterative refinement. Training such models is equally difficult because timing and pronunciation variations across valid readings obscure which codec tokens cause a misread word. We introduce PACT-TTS, which uses word alignment for both parallel generation and fine-grained credit assignment. Predicted word boundaries establish a shared timeline across frames and codebooks while locating misread words in the model's own speech. We compare matched local edits of equal size and learn from replacements that uniquely restore the intended word. We then distill the corrected model's iterative block predictions so the one-pass model generates each word jointly with its acoustic context. Across four English benchmarks, PACT-TTS achieves the lowest latency among 19 systems, synthesizing four to five minutes of speech in under a second and running up to 412 times faster than autoregressive baselines while maintaining competitive intelligibility and predicted naturalness. 

---
# Healing Without Forgetting: Uncovering and Mitigating Catastrophic Forgetting in Multilingual and Low Resource Medical Language Models 

**Authors**: Adrián Sánchez-Freire, Mikel Idoyaga, Maitane Urruela, Ane G. Domingo-Aldama, Iker De la Iglesia, Ander Barrena  

**Link**: [PDF](https://arxiv.org/pdf/2612.43744)  

**Abstract**: Multiple-choice question answering (MCQA) dominates the evaluation of medical Large Language Models (LLMs), yet general-purpose and medically adapted models often score similarly, and medical adaptation risks catastrophic forgetting, degrading instruction following and multilingual abilities. We introduce Med2DBench, a two-dimensional evaluation framework. Its first dimension, Adversarial MCQA, evaluates each dataset under a relaxed reference setting and three adversarial settings requiring strict answer formats. Its second dimension is a Medical Arena, where models generate the hidden correct answer and are ranked through pairwise battles judged by string similarity and scored with Elo. We also propose two metrics, the instruction-following gap (IFgap) and Catastrophic Forgetting Degradation (CFD), which quantify the accuracy lost under format requirements. Our results show that relaxed MCQA accuracy hides large differences between models, and that continued pretraining with general instructions and model merging preserves instruction following capabilities. Following this principle, we develop a Qwen-3.5-based family of multilingual medical LLMs comprising 4B- and 27B-parameter variants. These models establish a new state of the art across medical Basque, English, Spanish, and Chinese, while preserving strong instruction-following capabilities and outperforming larger models. 

---
# HistRA-Bench: Evaluating LLMs as Research Assistants for Chinese History 

**Authors**: Meiyu Zhang, Yepeng Weng, Zhengze Yu, Hongshuai Shi, Takehisa Yairi  

**Link**: [PDF](https://arxiv.org/pdf/2612.43716)  

**Abstract**: Existing history benchmarks for large language models (LLMs) are largely model-centric, measuring how much history a model knows or whether it can conduct research independently. Yet few assess how reliably LLMs can support historians' day-to-day research by supplying accurate information. We introduce HistRA-Bench, a researcher-centric benchmark of 1,319 multiple-choice questions on premodern and modern Chinese history, with six tasks in three tiers: Reading, Source Criticism, and Historiography. Its sources mirror the historian's own: dynastic histories, veritable records, and diaries, together with foreign-language missionary diaries, travelogues, and diplomatic documents central to the study of modern China. Tasks range from identifying the place behind a transliteration in a foreign diary to tracing how earlier scholars adjudicated between conflicting records. Every answer is supported by precise citations, typically down to the juan, page, or leaf, and we cite the scholarship underlying each Historiography answer. We simulate plausible but hard-to-detect errors by altering relations among real historical elements. Evaluating 16 LLMs, we find that despite generational improvements in closed-book accuracy, frontier models from different families sometimes converge on the same incorrect answer, most often at the Reading stage, even with web search. For historians, agreement among models is no substitute for checking the source. 

---
# Who Plays the Patient? Benchmarking LLMs for Patient Simulation 

**Authors**: Matthew J. Vowels, Apoorv Jha, Shivali Sharma, Laura M. Vowels  

**Link**: [PDF](https://arxiv.org/pdf/2612.43663)  

**Abstract**: Patient simulators are important for benchmarking and safety evaluation of conversational AI. GPT-4o has shown promise in this role, but its scheduled retirement means that we need alternatives which balance patient realism against cost. Our reference comprises 55 voice conversations between adults seeking support and Amanda, a GPT-4o chatbot. We compare 22 model configurations from Google, Anthropic and OpenAI playing the patient in 88 scenarios, with GPT-4o following an equivalent therapist prompt. Because the human studies excluded participants who screened positive for active risk, we selected scenarios without assigned active risk. We compare language at two levels, using 802 individual human replies and the participants' words across all 55 conversations. We ask both how closely simulated replies resemble human examples and how well each model reproduces the range of human language. Claude Opus 4.6 ranks first at 1.85-1.97 times GPT-4o's patient cost per conversation. Claude Sonnet 5 ranks second and leads within our 1.5-times cost limit (0.87-0.92 times GPT-4o's cost). GPT-5.4 ranks third at a similar cost to GPT-4o (1.00-1.08 times), and GPT-6.1 Terra ranks fourth at about a quarter of the cost (0.23-0.25 times). GPT-4o itself produces the closest matches to individual human replies. Whether the same models can reproduce patient behaviour in high-risk conversations remains an open question. 

---
# From Favor to Influence: Reciprocity in LLM Decision-Making 

**Authors**: Angana Borah, Edward Ajayi, Rada Mihalcea  

**Link**: [PDF](https://arxiv.org/pdf/2612.43661)  

**Abstract**: Large Language Models (LLMs) are increasingly used in extended interactions and multiagent settings, where they exchange information, provide advice, and jointly make decisions. This raises the possibility that prior interaction history may bias later choices. We study reciprocity in LLMs, whether an agent preferentially favors an actor who previously provided an unrelated benefit. Across twelve models, we replicate a classic reciprocity paradigm from social science, with 8/12 models showing significant benefactor bias. We also investigate multi-agent settings and observe that benefited agent advice reduces correction by 14.3 pp and increases harmful switching by 8.2 pp on average among initially neutral agents. Finally, we measure the downstream impacts of reciprocity in consequential tasks such as safety, healthcare, and hiring settings, showing that it can steer decisions in both beneficial and harmful directions. We also open-source our code and website for future research. 

---
# Which Memories Should a Dialogue Agent Use? Utility-Based Access to Long-Term Memory 

**Authors**: Anne Dedert, Frederic Kirstein, Terry Ruas, Bela Gipp  

**Link**: [PDF](https://arxiv.org/pdf/2612.43628)  

**Abstract**: Stateful dialogue agents can store the information needed for a request yet answer from stale or distracting memories. Memory access must therefore determine which stored information reaches the generator. Existing systems largely rely on embedding similarity, which captures topical relatedness but not whether a memory remains valid, matters to the user, or may harm the answer. We formulate access as a utility decision and introduce GATE, a training-free inference-time policy that scores candidate memories along three dimensions. Persistence estimates temporal validity, Benefit captures long-term user value, Cost penalizes situational mismatch as a proxy for potential inclusion harm. GATE ranks candidates by this utility and operates on candidate pools from existing memory stores. Across LoCoMo and LongMemEval, GATE improves a human-validated large language model judge score by 10.95 and 2.6 points over a same-store similarity baseline, particularly on questions that require temporal resolution or combining several memories. Applied to A-Mem's candidate pool, it improves the judge score by 16.4 points without retraining. Ablations show that the three terms address distinct failure modes and that Cost is necessary across the evaluated question types. These results establish memory access as a separate dimension of long-term memory quality, while its reliability remains dependent on the language model-based utility estimates. 

---
# FastLoop: Accelerating Inference of Looped Language Models 

**Authors**: David Berghaus, Rafet Sifa, Volkan Cevher, Arber Zela  

**Link**: [PDF](https://arxiv.org/pdf/2612.43564)  

**Abstract**: Looped language models reuse a block of layers several times per token, which lets a small model match the accuracy of larger ones with a smaller GPU memory footprint. Standard inference, however, runs a token's loops one after another, keeps a separate key-value cache for every loop and processes the prompt at full depth. We present FastLoop, a training-free inference library for looped models, with a CUDA engine and ports to this http URL and MLX. FastLoop runs the loops of consecutive tokens in parallel, keeps per-loop caches only for recent tokens and prefills the prompt with a single loop. The parallel decoder is exact: in exact arithmetic, it provably emits the same tokens as sequential decoding, for greedy decoding and top-p sampling alike. The two cache shortcuts are approximations, so we evaluate them on downstream tasks. On Dory1.0-4B, FastLoop decodes more than twice as fast as four-loop decoding at close to one-loop memory, with no significant accuracy loss on reasoning, instruction-following, long-context and agentic benchmarks. With FastLoop, Dory needs about as much memory as Qwen3.5-4B and matches Qwen3.5-9B on AIME 2025 and SWE-bench Verified. The parallel decoder also speeds up Ouro and Huginn. Code: this https URL 

---
# CroTab: Cross-Rendering Self-Distillation for Robust Table Reasoning 

**Authors**: Shenghao Ye, Wang Luo, Yue Yu, Yu Guo, Shuangwu Chen, Xiaobin Tan, Jian Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.43552)  

**Abstract**: Table reasoning is a core capability of large language models. Tables in real-world applications come from many sources, so the same table can take many surface forms: it can be serialized in different ways, and its rows and columns reordered without changing its content. We refer to these surface forms as table renderings. However, prior studies find that models perform differently across renderings of the same table. Our systematic analysis reveals three observations: models exhibit clear performance gaps across renderings; these gaps stem from severe cross-rendering inconsistency, as a model is neither consistently correct nor consistently incorrect across renderings of one table; and their potential ceilings lie far above their actual performance. We further find that these capabilities are complementary, since samples answered incorrectly under one rendering are often answered correctly under another. This leads to our idea of letting the model learn from itself across renderings. We propose CroTab, a cross-rendering self-distillation framework that dynamically selects teachers for each sample, aligns only the answer and the evidence on the original table, and leaves the reasoning free. Averaged over four benchmarks, CroTab improves accuracy by 2.0 to 4.7 points and reduces answer inconsistency by 3.6 to 5.0 points over the strongest baseline on every backbone. 

---
# Auditing Prosodic Faithfulness in Audio-LLM Speech Emotion Explanations 

**Authors**: Hyunjung Byun, Gun Il Kim, Beakcheol Jang  

**Link**: [PDF](https://arxiv.org/pdf/2612.43503)  

**Abstract**: Audio Large Language Models (Audio-LLMs) increasingly explain their speech-emotion predictions by citing vocal delivery such as tone or pitch. A fluent prosodic rationale, however, does not guarantee that prosody drove the prediction. We find that, in the models we audit, hearing emotional delivery, responding when its pitch and energy are flattened, and reporting it are different things. Our matched audit compares text-only input, original audio, prosody-preserving resynthesis, and pitch- and energy-flattened resynthesis, with controls for resynthesis artifacts and label order. First, apparent reliance depends on these controls. Without them, all five main-audit models measured on CREMA-D appear to rely on pitch and energy. With them, only Kimi-Audio shows a reliable effect on both IEMOCAP and CREMA-D. Second, recognizing emotion in the voice does not imply responding to its pitch and energy. The Qwen models reach 0.78-0.92 same-text accuracy on RAVDESS yet barely respond to flattening. Third, explanations and measured sensitivity diverge in both directions. On 32-47% of utterances, the Qwen models cite vocal delivery where flattening barely changes their answer, while Kimi-Audio responds to flattening yet cites the voice in 3% of its explanations. Qwen2-Audio even cites intonation for audio whose pitch is flat. Across models, including three newer ones, citing the voice does not track the effect of flattening. These findings concern sensitivity to a pitch-and-energy intervention, not every prosodic cue. Explanations are claims to verify against matched interventions, not a record of the cues a model used. 

---
# Which Object Comes First? How Vision-Language Models Follow Action Order in Robot Instructions 

**Authors**: Minsu Oh, Seunghee Jwa, Soo Kyun Kim, Yeochan Yoon  

**Link**: [PDF](https://arxiv.org/pdf/2612.43446)  

**Abstract**: When an instruction puts two actions in order, vision-language models (VLMs) often mark the wrong object in a photograph. For 73 photographs we write 584 instructions such as "Select the middle bear before selecting the right bear" and ask which object to select first and which second. Five VLMs with 2B to 32B parameters get both objects right for only 13.77% of the instructions on average, and the 32B model for only 23.97%. For both questions they tend to mark the object that follows "select". Existing work tests the order of actions with text alone or assigns reading and acting to different components, so it does not show why a single VLM fails. We find that misreading explains only part of the failure. Even for instructions that the models read correctly from text alone, they get both objects right for only 21.46% when the photograph is added. We therefore let the same model first copy the description of the object and then look for it. Without further training, this raises the share with both objects correct from 13.77% to 48.73%, and every model improves. Reading first also helps in cluttered robot-arm scenes, where accuracy rises from 7.83% to 15.41%. 

---
# Transition Affinity: A Unified Notion of Geometry for LLMs and Text Corpora 

**Authors**: Maxime Meyer, Zongmin Li, Yannis Montreuil, Caroline Chaux, Vincent Y. F. Tan  

**Link**: [PDF](https://arxiv.org/pdf/2612.43441)  

**Abstract**: Transformer next-token predictions induce an argmax partition of the embedding space, where each cell consists of representations for which a given vocabulary token has maximal logit. We first argue that this representation is a useful way to interpret a transformer. We then show that the geometry of this partition is governed by a simple phenomenon: the size of the contact region between two cells is highly correlated to the probability of the two corresponding tokens following one another. This yields a common geometric representation, allowing us to compute correlations between two LLMs, two corpora, or an LLM and a corpus. Finally we conduct experiments on distillation detection to confirm the validity of the correlation metric, which we call transition affinity, and to highlight potential future applications. 

---
# Exploring Shared Emotion Geometry and Cross-Lingual Control through Language Calibration 

**Authors**: Yu-Ling Liao, Sheng-Lun Wei, Hen-Hsen Huang, Hsin-Hsi Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.43431)  

**Abstract**: Does a multilingual language model hold one emotion space or one per language? Across 14 languages and 20 emotions the answer is both. Languages agree on how the emotions relate to one another, yet language identity explains most of the variance among emotion directions. Most of this language effect is a per-language offset, and removing it makes emotion the largest remaining factor in nine of ten models. Subtracting each language's mean, a known label-free mean-centering step that we call Language Calibration (LangCal), closes 23% to 37% of the cross-lingual probing gap in all ten models. Applied to the direction inventory, it raises the causal effect of steering with one English direction in all four models we steer, substantially in two, whereas rotating that direction into the target language's own frame raises their cosine to 0.97 and barely changes behavior. Cross-lingual emotional control therefore improves far more by removing what emotion directions share than by aligning them. Code and data are available at this https URL. 

---
# Active Rule Discovery for Data Agents via Equality Queries 

**Authors**: Meimei Zhang, Wanru Shao, Xinang Li, Lu Li, Hong Lei, Ximing Wen, Jinpeng Liu, Xuan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.43406)  

**Abstract**: Data agents can generate several programs to compute a business metric, yet the programs may agree even when they all misinterpret the same rule. We ask how an agent can detect and learn from these errors when a reconciliation service keeps report totals confidential and reveals only whether they match. Our agent swaps values between records to construct pairs of tables for which every program predicts a tie. If the service reports unequal totals, the agent uses the hidden difference as a reference and learns the relative effects of swaps and single-field edits by testing which combinations cancel. Across three backbones on tasks adapted from FDABench2 and BIRD-Interact Lite, our agent improves the blind pass rate (all 96 comparisons correct) over Cubes with resampling by 0.75 to 4.40 percentage points overall and by 34.22 to 52.38 points when all five initial programs fail. For additive rules with bounded integer effects up to scale, these ratios predict ties on equal-sized tables of tested field combinations, even when a direct query is too large. 

---
# AraGuard: Culturally-Aware Arabic Safety Alignment Dataset and Guard Model 

**Authors**: Harethah Abu Shairah, Shahad Alghannam, Lama Alsaif, Zaid Alyafeai, Bernard Ghanem, Omar Knio, George Turkiyyah  

**Link**: [PDF](https://arxiv.org/pdf/2612.43401)  

**Abstract**: LLM based Guard Models are increasingly becoming a standard component for content moderation and text safety classification. As the adoption and deployment of LLMs continue to grow, the importance of robust guard models also increases. However, support for the Arabic language remains limited, both in terms of safety-oriented datasets and guard models. To address this gap, we release an open-weight bilingual (Arabic-English) guard model built on Gemma-4-E4B. To facilitate the training of such models, we also introduce the first large-scale Arabic-focused, dialect-covering safety training dataset, consisting of over 180,000 categorical harmful prompt and refusal-response pairs. The dataset covers Modern Standard Arabic (MSA) as well as multiple widely used Arabic dialects. The dataset is generated using uncensored and jailbroken models and follows the MLCommons AI safety taxonomy. Furthermore, we extend our models by training them on an expanded set of harm categories and training examples grounded in Arabic legal and cultural guidelines. This serves as a case study demonstrating how a general-purpose guard model can be systematically adapted into a domain and region-specific safety model. 

---
# PhysAdapt: A Framework for Physiologically Adaptive Language Models 

**Authors**: Roy Urbach, Roy Segal, Tehila Pelled, Tomer Fekete  

**Link**: [PDF](https://arxiv.org/pdf/2612.43380)  

**Abstract**: Large language models (LLMs) can communicate with remarkable sophistication, yet have limited direct access to how their communication is experienced. Advances in physiological sensing, representation learning and human preference learning offer an opportunity to make them more sensitive to individuals. The challenge is not simply to infer a user's mental state, but to learn how to respond in light of that state and the user's goals. We propose PhysAdapt, a conceptual and computational framework using learned physiological representations, or mental tokens, to inform responses and derive additional supervision from reactions. At its core are two complementary reward models: React learns from ratings to estimate feedback after exposure; Anticipate predicts the same evaluations before exposure, using explicit and React-inferred feedback. Together they support adaptive response selection and policy optimization, with the possibility of continual learning from interaction. We outline experiments to evaluate the contributions of these mechanisms. Ultimately, PhysAdapt offers a path toward a more situated form of human--AI alignment, in which language models learn to adapt not only to what users communicate in words, but also to how they experience the interaction. 

---
# EffConf: Efficient Confidence Calibration for Large Language Models 

**Authors**: Zihan Zhu, Qiongkai Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.43378)  

**Abstract**: Enabling large language models (LLMs) to accurately express confidence in their answers is essential for reliable decision-making, yet current LLMs often verbalize high confidence in incorrect answers. Confidence calibration aims to address this mismatch, but a practical calibrator should also be (1) efficient, adding negligible cost to every query, and (2) broadly applicable to both white-box and black-box LLMs, since many of the most capable models are accessible only through APIs. Existing calibration methods do not jointly satisfy these properties: they either probe or fine-tune the LLM, which requires white-box access, or rely on multiple inference passes per query. We propose EffConf, an efficient calibration framework that leverages signals extracted when the LLM generates its verbalized confidence token: the confidence logit vector or hidden state for white-box LLMs, and the confidence log-probability vector returned by APIs for black-box LLMs. These signals come from standard generation, allowing EffConf to operate without fine-tuning or additional inference passes. Experiments across five LLMs and five question-answering benchmarks show that EffConf generally outperforms strong baselines, remains effective with limited training data, and generalizes well to out-of-distribution datasets. 

---
# Agreement Where It Counts: LLM Judge Validity at the Decision Boundary 

**Authors**: Vignesh Balaji, Melvin Smith Sam Bruce  

**Link**: [PDF](https://arxiv.org/pdf/2612.43286)  

**Abstract**: LLM judges are often validated using aggregate agreement with human ratings and then used to make preference or pass/fail decisions. We ask whether aggregate agreement characterizes performance near the decision boundary. Across six judges and two public datasets, MT-Bench and HelpSteer2, agreement is consistently lower on close calls defined before judge execution: by 47-51 percentage points on MT-Bench and 12-15 points on HelpSteer2. Much of the MT-Bench gap reflects tie handling. Explicit judge ties have 83-93% precision but only 9-14% recall against aggregated human tie labels. Among items with at least three human votes, the agreement gap remains 12-18 points when both human and judge ties are excluded. On HelpSteer2, judges assign lower scores than humans, yet a gap of 11-17 points remains after held-out threshold calibration. AUC is 0.58-0.62 for adjacent human scores 2 versus 3, compared with 0.83-0.87 for clear cases. These findings show that aggregate agreement should be accompanied by boundary-specific diagnostics and error analysis when validating LLM judges for preference or pass/fail decisions. 

---
# Post-Training a Russian-Language Model for Corporate Documents: Experiments, Skill Transfer, and a Comparison with T-Pro 2.0 

**Authors**: R. D. Karandashov, P. V. Korotkiy, V. F. Semichev  

**Link**: [PDF](https://arxiv.org/pdf/2612.43270)  

**Abstract**: Over two months, we adapted Qwen3-32B to work with Russian-language corporate documents. In the October training run, the Kullback-Leibler (KL) divergence between the output distributions of the teacher and student fell by 57% from step 50 to step 17,235. Over the same period, the mean score on LegalBench-RU and $F_1$ on MultiQ both declined. In November, we rebuilt the corpus and began selecting models based on performance on an internal validation set. We compared Globus with three other models on a final test of 823 tasks. Across 682 public and 128 internal tasks, Globus outperformed T-Pro 2.0 on all 15 applied metrics. On LIBRA Mini, Globus achieved 92 exact matches out of 100, compared with 75 for T-Pro. On DocBench, full-rule $F_1$ was 69.04% for Globus and 43.83% for T-Pro. On LegalBench-RU, their mean scores were 59.01% and 55.70%, respectively. On the 13 Ru Arena Hard prompts shared across comparisons, the judge chose T-Pro 10 times and Globus 3 times. 

---
# FakeWorldEval400: A Contract-Grounded Benchmark for Evaluating Multi-User Coordination in Language Agents 

**Authors**: Haoen Feng, Siyuan Yin, Renzhang Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.43175)  

**Abstract**: Language agents increasingly operate in workflows involving multiple users, sessions, and evolving permissions, making reliable coordination essential. However, task completion and response quality alone cannot establish whether an agent addresses the correct recipient, respects disclosure boundaries, and follows current authority and evidence. To address this evaluation challenge, we introduce FakeWorldEval400, a contract-grounded benchmark for evaluating multi-user coordination in language agents. The benchmark comprises 400 manually authored tasks across 22 workflow families and formalizes coordination requirements along five axes: target, scope, authority, source, and time. We develop an architecture-agnostic action interface and a hybrid evaluation protocol that combines deterministic contract checks with criterion-level semantic judgments, enabling strict success assessment and trace-based failure localization. Experiments with four mixed-access baselines on 1,600 frozen actor traces with current-turn observations only yield Hybrid strict pass rates of 38.00%--54.75%. Further analysis of the 207 check-required tasks shows that 81.7%--89.9% of Rule failures occur while the authored check criterion passes, which localizes most failures to other hard obligations. These results reveal substantial gaps in contract satisfaction within the evaluated multi-user workflows. FakeWorldEval400 provides a reproducible testbed for comparing coordination systems and diagnosing their observable failures under explicit, evolving contracts. 

---
# Feedback Bench: Ranking Products by What Their Users Say in Public 

**Authors**: Vivek Kaushal  

**Link**: [PDF](https://arxiv.org/pdf/2612.43166)  

**Abstract**: Controlled tests and short expert reviews record little of what it is like to pay for a product and depend on it for months, and solicited ratings reach only the users who are asked. Users write about that in public, week after week. We present Feedback Bench, a method that ranks the products of a category from organic public feedback, and its first application: AI products, where controlled benchmarks dominate evaluation. The build reported here covers 16 weeks and holds 1.81 million post-product pairs about 15 coding agents and 13 personal agents from Reddit, X, YouTube, app stores and review sites. A large language model labels each post against a codebook of product mechanisms induced from the category's own posts; a second pass lets only stances from the author's own use count as ratings. The unit of analysis is the user-week. Each product gets two measures: popularity, the log share of recency-weighted distinct accounts that discuss it, and customer love, a shrunk log-odds lift of its users' ratings over a leave-one-out peer norm, standardised across areas. The Feedback Score is the equal-weight mean of the two standardised measures, restated with mean 50 and standard deviation 10. A clustered bootstrap gives intervals and rank ranges. We report a one-at-a-time sensitivity analysis, inter-model agreement and a cross-vendor test of labeller bias, run on the first labeller's early coding-agent labels. The broad order is stable under every sensitivity variant except an earlier geometric-mean formula and the single components (Kendall's tau-b of at least 0.82, though one product can move four places); no variant changes the labeller or switches off the first-hand filter or the account review. In each category the first product stays first when its users are resampled, but not under every choice of area and recency weights. 

---
# "Human" by What Standard? How AI Humanizers Enact Human-Like Writing 

**Authors**: Vivian Ye, Vyoma Raman, Angelina Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.43079)  

**Abstract**: With AI use growing and AI-generated text increasingly met with suspicion, AI humanizers have become a common way to make writing appear "human-like" and evade AI detectors. These tools claim to bring characteristics of "human" writing to text, and while prior work has studied their effectiveness against AI detectors, little is known about what they actually do to text. This matters because AI humanizers are widely used: text they produce propagates into written language as ostensibly human writing, which may influence how human writing is perceived or understood. Given the broad diversity of human writing, the premise that there is a single set of characteristics that makes text appear "human" is questionable. We examine the outputs of four popular AI humanizers using input texts from seven varieties of English (e.g., Nigerian English, Jamaican English) and four levels of AI intervention (e.g., fully AI-generated, AI-edited). First, we find that AI humanizers are marketed on their websites primarily as making text more "human-like," positioning their outputs as a standard of human writing. However, we show they fall short of this claim. Second, AI humanizers substantially rewrite even text written by humans, already undermining part of their own premise, with a character-level edit distance ranging from 0.26 to 0.64 depending on the AI humanizer. Third, rather than converging on a "human" style, each AI humanizer introduces its own distinct style. Finally, while AI humanizers have mixed effects on aggregate linguistic diversity, they erode differences between English varieties: a classifier trained to identify English variety drops from 60% accuracy on human-written text to 51% on the same texts after AI humanization. Ultimately, we question the premise of "humanizing" text and caution against allowing AI humanizers to narrow what is recognized as legitimate human writing. 

---
# Do RWKV Models Pivot Through English? A Calibrated and Causal Study 

**Authors**: Vrishab Anurag Venkataraghavan, Ali Sakour, Yong Kang Lim  

**Link**: [PDF](https://arxiv.org/pdf/2612.43057)  

**Abstract**: Transformer-based Large Language Models (LLMs) process non-English inputs through an intermediate English representation, raising questions about explainability and model bias in multilingual settings. It is unclear if this phenomenon also applies to linear RNNs. We test RWKV-6 (1.6B, 3B), RWKV-7 (1.5B, 2.9B), and Gemma-2-2B for factual recall on N=4,000 facts from the mLAMA dataset across five languages. We perform bias-adjusted latent representation analysis using Calibrated Boundary Pointwise Mutual Information (PMI) applied to Raw Logit Lens, Jacobian Lens (J-Lens), and Tuned Lens. For causal analysis, we use residual stream ablations with Gram-Schmidt orthogonalization. We find that an English-specific representation is not necessary to retrieve facts in the prompt language. Importantly, the apparent English pivot observed can be attributed to poor readout calibration and properties of the subword vocabulary. Furthermore, as model size increases, the representations of RWKV become unresponsive to English interventions, but not for the transformer control. Our work reveals the importance of using appropriately calibrated interventions and lens readouts when assessing cross-lingual interpretability in LLMs. 

---
# The Intelligence Control Plane: Optimizing Intelligence per Joule and per Dollar for Agentic Tasks 

**Authors**: Jon Saad-Falcon, Avanika Narayan, Catherine Deng, Ravenor Davion, Elliot Slusky, Amirreza Zeinali, Matthew Hart, John Hennessy, Azalia Mirhoseini, Christopher Ré  

**Link**: [PDF](https://arxiv.org/pdf/2612.42955)  

**Abstract**: Language model inference is shifting toward agentic tasks that run for hundreds of model turns, so deployments should be evaluated per completed task rather than per model query. Completing a task spans the models that run, the middleware that serves them, and the machines they run on. We call this decision space the Intelligence Control Plane and one instantiation within it an Intelligence System, and we measure completed-task cost in dollars and joules across 18 model tiers on TerminalBench V2.1, SWE-bench Verified, GAIA, and Terminal-Bench 4.0. We find that a simple structure, local-first escalation, performs strongly: a local model attempts every task, and only its observed failures escalate, first to an open-weight model on owned accelerators and then to a provider model. On TerminalBench V2.1 this Intelligence System keeps 75.1% of tasks on a laptop and sends 7.6% to a closed-source provider, reaching 86.3% at $53\times$ lower cost than the Claude Fable 5.1 anchor on owned hardware, and on that basis no single model we measure is both more accurate and cheaper. The laptop draws more joules per solved task than a datacenter accelerator serving sixteen agents, but the deployment owns it rather than renting it, so each task is charged only for electricity. Local-first escalation repeats its result on SWE-bench Verified but not on GAIA, where local failures are hard to observe, or Terminal-Bench 4.0, where the local model rarely succeeds; there the most accurate system starts from the open-weight model. Which system is cheapest depends on the accuracy target and on whether accelerators are owned or rented, so a deployment should fix a strategy rather than a configuration and re-select models, middleware, and machines as new ones become available 

---
# OrderCover: Structure-Aware Budgeted Search over Prompt-Component Orders 

**Authors**: Phong Do, Arshad Jhumka, Gabriele Pergola  

**Link**: [PDF](https://arxiv.org/pdf/2612.42939)  

**Abstract**: Prompt optimization typically rewrites instructions or selects demonstrations, although reordering existing components can change model behavior while keeping their text fixed. We formulate fixed-content prompt-order optimization and introduce OrderCover, a budgeted method that selects candidate permutations using structural feature coverage and Kendall-distance separation. Candidate construction uses only permutation structure, without labels, logits, gradients, or model scores. We evaluate OrderCover through complete landscapes across 10 tasks and 7 models, held-out application prompts, and composition with GEPA and MIPROv2. In the controlled suite, OrderCover improves the original Anchor by 3.35 percentage points, recovers 82.99% of the available Anchor-to-Oracle headroom, and exceeds budget-matched Random by 0.46 points; with selection and evaluation on disjoint example halves, these gains are 2.70 and 0.44 points. On application prompts, it improves Anchor in 12 of 15 cells, although the aggregate confidence interval includes zero. After content optimization, order search adds 1.48 points on average across 24 cells and improves 19 of them. Order headroom persists for strong starting orders and after content optimization, although the advantage over budget-matched Random is modest. OrderCover offers a transparent, content-preserving post-processing step for prompts whose components can be moved as whole units. 

---
# Understanding and Improving LLM Reasoning Reliability in Multimodal Geometry Proofs 

**Authors**: Junyi Liu, Stanley Kok  

**Link**: [PDF](https://arxiv.org/pdf/2612.42926)  

**Abstract**: Large language models (LLMs) have shown promising capabilities in mathematical reasoning, yet their reliability remains challenging due to reasoning failures in generated proofs. Geometry proof tasks further amplify this challenge as they require multimodal understanding of diagrams and texts and logically consistent intermediate reasoning. In this work, we first analyze LLM-generated geometry proofs to characterize recurring reasoning failure patterns and then develop a verification framework that integrates multimodal grounding with symbolic reasoning. The framework transforms diagram-text inputs into grounded symbolic representations, performs deductive reasoning, and provides reasoning trajectories as structured feedback for proof revision. Experimental results demonstrate improved accuracy and consistency of LLM-generated proofs, highlighting the potential of verification-oriented approaches for reliable generative AI reasoning. 

---
# A Unified Framework for Bank-Level Question Generation via Pedagogical Knowledge Planning 

**Authors**: Jian Chen, Yixuan Wang, Hang Zhao, Bo Jiang, Aimin Zhou, Hong Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.42781)  

**Abstract**: The rise of large-scale personalized learning has increased the need for question banks that are both scalable and personalized. However, existing automatic generation methods still fall short in bank-level knowledge planning, leading to poor knowledge allocation, limited personalization, and weak scalability across disciplines and bank sizes. In this work, we propose D2QB (Document-to-Question Bank), a unified framework for personalized question bank generation across diverse disciplines. D2QB simulates expert workflows by first transforming pedagogical requirements into personalized instructional principles. Then, it constructs a Pedagogical Knowledge Graph with importance and relevance annotations and introduces an Importance-Relevance-Diversity (IRD) selection mechanism for intelligent knowledge planning. Finally, a memory-guided question design strategy with a refinement mechanism preserves question diversity and correctness during large-scale generation. Experiments across four disciplines show that D2QB achieves the highest average rank among compared methods, including both existing frameworks and the LLM-only baseline, on overall knowledge planning, pedagogical alignment, and question quality preservation. D2QB also adapts to varying pedagogical requirements while maintaining stable performance as question bank size and knowledge combination complexity increase. These results indicate that D2QB provides a scalable and reliable framework for automated personalized question bank generation across disciplines. The code and appendix are available at this https URL. 

---
# LoopIn: Closed-Loop Latent Reasoning with Frozen Large Language Models 

**Authors**: Qing-Yuan Shi, Zhi-Hui Zhan, Jun Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.42720)  

**Abstract**: Latent reasoning lowers chain-of-thought (CoT) token cost in large language models (LLMs) by moving intermediate steps into continuous vectors. Despite recent progress, existing methods face a dilemma: in-model methods modify LLM weights, whereas open-loop modular methods keep the LLM frozen by leaving it silent until decoding. To address this dilemma, we shift modular latent reasoning from one-way drafting to closed-loop interaction and introduce LoopIn, which pairs a frozen LLM with a lightweight external reasoner. Specifically, the frozen LLM encodes the prompt once and reads each latent draft against the cached prompt, returning hidden-state feedback for the reasoner's bounded multi-round updates. Only the reasoner is trained via supervised fine-tuning and GRPO through the frozen LLM without intermediate supervision, leaving native CoT intact. Across five benchmarks and three frozen backbones (1.5B-8B), LoopIn is: (1) accurate, outperforming efficient-reasoning and open-loop baselines with up to +3.5 Pass@1 and +7.7 Pass@4 (+11.2 out-of-domain) over native CoT; (2) efficient, cutting latency and tokens by over 27% versus Latent Reasoning Tuning with constant KV-cache memory; and (3) feedback-driven, losing up to 7.6 Pass@1 points without live feedback. 

---
# Inheriting Generalizable Knowledge from LLMs to Diverse Vertical Tasks 

**Authors**: Chang Liu, Boyu Shi, Xu Yang, Qiufeng Wang, Xin Geng  

**Link**: [PDF](https://arxiv.org/pdf/2612.42686)  

**Abstract**: Large language models (LLMs) have demonstrated remarkable generalization across diverse tasks, suggesting the existence of task-agnostic, generalizable knowledge encoded within them. However, how to systematically extract and evaluate this knowledge remains unexplored. In this work, we innovatively propose MASA (Matrix-level Alignment and Scalable Adaptation), a unified framework for extracting and transferring generalizable knowledge from LLMs. MASA first introduces a lightweight set of square matrices trained with a dual alignment strategy, combining output alignment and spectral alignment, to capture the generalizable knowledge encoded in the Feed-Forward Network (FFN) of LLM. It then employs scalable adaptation to flexibly reshape these matrices to match the parameter dimensions of lightweight dense models of various sizes, enabling direct initialization of their FFN layers. To evaluate the inherited knowledge, we measure the downstream performance of lightweight models initialized with MASA across language understanding and dialogue generation tasks spanning diverse vertical domains. Experiments on both dense and Mixture-of-Experts (MoE) source LLMs show that MASA consistently outperforms baselines such as random initialization, distillation and pruning, yielding lightweight models that achieve stronger performance, require less pre-training data, and converge faster. These results establish MASA as an effective and general framework for extracting and leveraging the generalizable knowledge within LLMs. 

---
# Longer Company, Lower Scores: Neighbor-Length Contamination in Batched LLM-as-Judge Scoring 

**Authors**: Junzhe Jiang, Mingzhe Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.42635)  

**Abstract**: Large language models are widely used as pointwise judges that assign each response an absolute score; in batched pointwise scoring, several candidates are scored together in a single call. Unfortunately, such scores are not intrinsic to the response being rated, and several well-studied biases concern that response itself or its position in the prompt. Specifically, we show that a byte-identical response scores lower once the other responses in its batch are lengthened while their content is held fixed, a phenomenon we term neighbor-length contamination. To this end, we conduct a systematic investigation of its attribution across eleven judges from five model families and seven arms drawn from four public datasets, and characterize the effects of neighbor elaboration, quality, padding, judge scale, and batch size on target scores. We further demonstrate that the contamination breaks the portability of absolute scores, re-ranking genuine system outputs on the full RewardBench Chat section under directional pool assignments. Based on these insights, we recommend three safeguards: a length-debiased judging prompt, one-response-per-context scoring, and a routine portability audit. Our findings and safeguards provide valuable guidance for the design of trustworthy pointwise evaluation. 

---
# Does Confidence Track Knowledge? Disentangling Generation, Verification, and Metacognition under Controlled Pretraining Exposure 

**Authors**: Haijiang Li, Yuanchao Zhu, Weijie Ren, Yi Zhang, Chengyu Lyu, Cangqi Zhou, Rui Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.42613)  

**Abstract**: When two language models give different answers to the same question, can their confidence tell us which one to trust? Both models may recognize a difficult question even if only one of them can solve it. At three scales, we compare models of identical architecture pretrained on text with or without an elementary school grade filter. Beyond the elementary curriculum, the math specialists with filtered pretraining become more overconfident relative to their counterparts when judging their own answers. When each model scores both answers anonymously, differences between evaluators dominate the mean score gap and its variation across questions. With eight samples, agreement with the greedy answer outperforms explicit confidence in identifying which model answered correctly. Adding token entropy to one agreement check improves correctness ranking within all six math models by 0.047 to 0.084 AUROC, while the gain in choosing between models remains uncertain. 

---
# FARO: Detecting Errors in Written Medical Answers from a Language Model's Final-Token Activations 

**Authors**: Joe Logan, Alastair MacKinlay, Bassam Nuseibeh, Jonathan Claydon  

**Link**: [PDF](https://arxiv.org/pdf/2612.42585)  

**Abstract**: Language models state wrong medical answers as confidently as right ones, which leaves a reader little to go on. We show that a model's internal activity separates the two better than its outputs do. FARO (Final-token Activation Risk Output) reads the activations of one layer at the last token of a finished answer and returns the risk that the answer is wrong. It is a single weighted sum, trained only on whether past answers were right or wrong, and it adds microseconds to a response. In a single final test on 1,011 written answers to medical exam questions from Qwen2.5-7B-Instruct, FARO reaches an AUROC of 0.820, compared with 0.681 for the strongest baseline built from token probabilities (difference 0.139, 95 percent interval 0.100 to 0.178). On the 1,429 validation answers used for the detailed comparisons, the scores are 0.830 and 0.729, and the model's stated confidence scores 0.603. The advantage extends to confident errors, which are the hardest to notice. When the model gave the same answer in all ten samples, that answer was still wrong 49 percent of the time; on these cases FARO scores 0.804 and token probabilities 0.627. FARO's risk percentages stay close to observed error rates. Applied unchanged outside medicine, FARO scores 0.803 on science, where it keeps its full lead, and 0.876 on general knowledge, where it is level with token probabilities. Combined with a much larger model acting as judge, it raises that judge from 0.853 to 0.879. The evaluation covers short, automatically marked answers from one model. Within that scope, the results support reading a model's internal state as a fast and independent signal of error that complements existing checks. 

---
# InquiryDx: Diagnostic-State-Guided Active Evidence Acquisition for Clinical Diagnosis 

**Authors**: Wanle Zhong, Keman Huang, Xiaoyong Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.42580)  

**Abstract**: Large language models (LLMs) reason well over fixed case narratives, while recent medical agents extend diagnosis to multi-turn inquiry. Yet clinical diagnosis under incomplete information requires more than sustaining a dialogue. It couples two evolving processes: eliciting high-value evidence and revising the diagnostic hypotheses that determine what to ask next. Because each answer reshapes the differential, effective inquiry must adapt across rounds; indiscriminate questioning instead increases patient burden and computational cost without necessarily reducing diagnostic uncertainty. We present InquiryDx, an inquiry-centered system that closes this loop in a case-record-conditioned patient-agent environment, where hidden record evidence is revealed only through targeted questions. The Clinical Inquirer first learns reliable consultation behavior through supervised fine-tuning and is then optimized with multi-turn group relative policy optimization (GRPO), using complementary process- and outcome-level rewards to promote diagnosis-relevant and efficient question selection. After each consultation, a retrieval-supported, delta-aware multidisciplinary diagnostic team with lightweight GA-style refinement (GA-MDT) audits newly acquired evidence and contradictions, updates the ranked differential and unresolved gaps, and distills the highest-priority information need into feedback for the next round. Across 1,664 cases from three long-form clinical collections, InquiryDx achieves the best top-1 accuracy and average rank among the compared methods: its pooled top-1 accuracy reaches 59.80%, 21.82 percentage points above the strongest external baseline. Together, these results show that diagnostic-state-guided inquiry improves both diagnostic quality and evidence-acquisition efficiency under incomplete information. 

---
# Pointwise KL Clipping and Late-Training Drift in On-Policy Self-Distillation 

**Authors**: Shangquan Sun, Ting Gong, Ruoyu Chen, Siyuan Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.42562)  

**Abstract**: On-policy self-distillation (OPSD) fine-tunes a reasoning model on its own sampled solutions, with the same model, shown the reference solution, acting as the teacher. Its gains are fragile: accuracy improves for about a hundred steps and then falls. Training Qwen3-1.7B and 4B with LoRA on competition math, we find two properties of the recipe that shape this behaviour. First, the published loss caps every term of its per-token KL divergence. In our measurements the cap hits the teacher's preferred token at more than a third of positions, and there it reverses the training signal: the student is pushed away from that token. Yet replacing the cap's backward rule with one that keeps the signal makes the student 5 to 7 points worse, so how the cap passes gradient matters. Second, as accuracy falls, the weights drift steadily in one direction instead of oscillating, moving past a better point. A smaller learning rate chosen on held-out problems largely avoids the decline and raises the final 1.7B score from 38.1 to 41.0; at that rate, none of the interventions we test helps. Half of the twelve recent papers we examined report the best checkpoint on the test set, which hides the decline. We recommend reporting the final checkpoint at a learning rate chosen on held-out data. 

---
# What Does Mamba Forget, and When? Per-Concept Memory Half-Lives in the State of Selective State Space Models 

**Authors**: Nuraj Rimal, Pratyush Acharya, Abin Timilsina, Habish Dhakal, Piyush Mohan Bhattarai  

**Link**: [PDF](https://arxiv.org/pdf/2612.42536)  

**Abstract**: A state space model (SSM) such as Mamba keeps a fixed-size recurrent state, so it must discard information as context grows. Prior work has measured when Mamba's state loses information, but not what kind of semantic content goes first. We measure a memory half-life for six concept types (three kinds of facts, sentiment, user opinion, and topic) after up to 4,096 tokens of unrelated text, in Mamba-1 (130M-2.8B) and Mamba-2 (130M-2.7B), with three readouts: probes on the SSM state, the model's calibrated answers, and causal swaps of single layers' states before a question. Probes find gist-like concepts readable far longer than facts (at the best layer of Mamba-130M, topic for 1,220 tokens against 46-251 for facts), in a few narrow layers that alternate with layers that forget within a few tokens, so sparse layer sweeps underestimate memory several-fold. The ordering survives new seeds, held-out templates and cue-free distractors; equalizing the number of classes narrows it. With paired training data, probes read every concept, facts included, from Mamba-2.8B beyond 4,096 tokens. The model's answers reverse the probe ordering: Mamba-2.8B keeps half its chance-corrected accuracy on facts for 1,400-2,600 tokens, longer than on sentiment or opinion, and cannot name the topic. Swapping the state of a single late layer (layer 44 of 64 in Mamba-1 2.8B and Mamba-2 2.7B; layer 20 of 24 at 130M) makes the model report another example's code number or city for up to 85% of answers, while in Mamba-1 swapping the middle layers where probes read facts longest moves few or no answers. Binding a city to one of two relatives fades within 250-330 tokens in both Mamba families, against about 1,750 in a Pythia-2.8B Transformer. Readable and used memory can sit in different layers, so claims about what SSMs remember need dense layer scans and calibrated behavioral and causal readouts, not probes alone. 

---
# LLMs and Formal Grammar 

**Authors**: Daisuke Bekki  

**Link**: [PDF](https://arxiv.org/pdf/2612.42512)  

**Abstract**: Do large language models (LLMs) genuinely understand language, or are they merely stochastic parrots? We take the position that this is a false dichotomy. Externally, the token-generation process of an LLM is faithfully described as a finite automaton; internally, we argue, the Transformer is best understood as implementing a bounded parser for context-free grammars (CFGs). We defend this position by drawing together four methodologically independent lines of evidence: complexity-theoretic bounds on Transformers with and without Chain-of-Thought, formal learning theory for CFGs and multiple CFGs, a mechanistic account of CFG parsing via Rotary Position Embedding, and behavioral results---although not conclusive---on the limited generalization of Transformers to MCFG-recognizable languages. We then sketch the research program that the hypothesis defines: each aspect on which it is deliberately silent---the semantic and pragmatic computation that would accompany such parsing, the empirical verification of the parsing mechanism in production-scale LLMs, the possibility of raising the CFG ceiling to mildly context-sensitive grammars, and the asymmetry between comprehension and generation---opens a problem of its own. 

---
# Lightweight Detection of AI-Generated Text Across Domains: A Comparative Study of TF-IDF and Sentence Embedding Classifiers on the HC3 Benchmark 

**Authors**: Kriti Faujdar, Spurthi Tallam, Smit Kadvani  

**Link**: [PDF](https://arxiv.org/pdf/2612.42461)  

**Abstract**: Most detectors of text written by large language models (LLMs) use fine-tuned transformers or score text with a large language model, which needs a graphics processing unit (GPU). This paper compares five classifiers that run on a central processing unit (CPU): TF-IDF features with Logistic Regression, a Support Vector Machine (SVM), or XGBoost, and sentence embeddings with Logistic Regression or XGBoost. They are tested on five domains of the Human ChatGPT Comparison Corpus (HC3), with data split by question and forum templates removed from human Medicine answers. In-domain, TF-IDF+SVM has the highest mean F1-score (0.979 +/- 0.001 over five splits). When the test domain differs from the training domain, mean F1 of the TF-IDF models drops to 0.72 to 0.77, while mean AUC-ROC stays at 0.89 to 0.90. Re-tuning only the decision threshold on 20 labelled target-domain answers recovers 38% to 49% of the F1 gap, or 27% to 36% when the imbalanced Open QA test set is left out. Tuning the embedding classifier or using a larger embedding model does not close its gap to TF-IDF. Removing collection artifacts changes F1 by less than 0.03, but in Open QA much of the signal is answer length. TF-IDF+LR trains in under one second and classifies about 8,500 answers per second on a laptop CPU, about 100 times faster than the embedding models. All results come from one dataset and one generator, the original ChatGPT. 

---
# Put the Gold Labels on the Shortcut-Breaking Data: Label Allocation for Robust Distillation from LLM Teachers 

**Authors**: Seunghui Jwa, Minsu Oh, Chanjun Park, Yeo-Chan Yoon  

**Link**: [PDF](https://arxiv.org/pdf/2612.42458)  

**Abstract**: Small classifiers are distilled from a large language model teacher's labels and made robust by adding training pairs that break a shortcut, a surface cue that often points to the right label but can mislead models that ignore meaning. The out-of-distribution gain of these added pairs is partly lost through the teacher's labels on them: over three sentence-pair tasks and five teachers, it is smaller than under human (gold) labels in 13 of 15 cases. The loss is tied to which pairs the teacher labels, not only how often it errs: gold labels on the added pairs restore the gain, gold labels on the original pairs (the base) do not, and equally many teacher errors cost more on the added pairs. For out-of-distribution accuracy, human labels should go to the added pairs, not where the teacher is least confident. This rule, Gold-on-Added (GoA), significantly beats plain distillation and the reverse allocation in all seven teacher-task combinations and is ahead of or equivalent to uncertainty allocation, which is more accurate in-distribution. If an auxiliary classifier labels the remaining pairs, an eighth of the gold labels, split over both sets, averages within .01 of all-gold in-distribution accuracy and exceeds its out-of-distribution accuracy. 

---
# Reading Is Not Endorsing: Low-Dimensional Control of Religious Claim Endorsement in Language Models 

**Authors**: Yujiao Chen, Jean Farmer  

**Link**: [PDF](https://arxiv.org/pdf/2612.42439)  

**Abstract**: Language models are increasingly used as stand-ins for people, for example to study how customers or voters would respond to a decision. A common way to give a model the views of a group is to have it read the group's texts. This study shows that reading and endorsement can diverge, and identifies an internal intervention that produces endorsement. After reading forty evangelical texts, two open-weight models give affirmative answers to 78% and 89% of questions on twelve religious claims under a direct question, but endorse only 19% and 0% when asked for their own judgment. We train a small adapter to reproduce readers' internal states, then identify sixteen activation directions at a single layer that preserve much of the adapter's effect. Supplying the adapter model's coordinates to a model with no reading texts raises endorsement of the twelve claims from 0% to 58% in Qwen and to 83% in Gemma. In reverse, replacing Qwen religious readers' coordinates with those of unrelated-text readers reduces endorsement from 51% to 17% across 38 claims, without any adapter active. Finally, a small learned map computes the sixteen coordinates from the answering model's own state; without reading texts or a second model at inference, endorsement of 38 claims reaches 74% in Qwen and 89% in Gemma. The belief also carries over into reasoning: after the interventions, models more often give religious explanations for unusual events, while remaining accurate on factual questions. 

---
# Speech-LLM for Faithful Disfluency-aware L2 Transcription 

**Authors**: Charlotte Zhu, Ling Sun, Shuju Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.42382)  

**Abstract**: Automatic speech recognition (ASR) for second-language (L2) learner speech remains challenging, as disfluency tags such as false starts and hesitations carry diagnostic value for proficiency assessment yet are systematically suppressed by models like Whisper due to inherent post-processing behavior.
In this work, we investigate three approaches for integrating large language models (LLMs) with speech foundation models to better preserve and recover such disfluencies: (1) a cascaded approach, in which transcripts produced by a speech foundation model alone are provided as input to an LLM; (2) a representation-based approach, in which acoustic embeddings generated by a speech foundation model serve as input to an LLM; and (3) a multimodal approach that combines both speech foundation model outputs and speech representations through a learned fusion module before passing them to the LLM. Our results show that the cascaded approach fails to improve upon the ASR baseline. The representation-based approach successfully recovers disfluency tags despite having no prior exposure to audio data, though at the cost of content word accuracy. The multimodal approach combines the strengths of both, achieving a WER of 8.8% and surpassing the n-best oracle (9.6%) while reducing disfluency tagging WER by 51.6% relative. 

---
# Limited Benefits of Artificial Language Pre-pretraining in Low-Resource Settings: Evidence from 19 Languages 

**Authors**: Francesca Padovani, Jaap Jumelet, Yevgen Matusevych, Arianna Bisazza  

**Link**: [PDF](https://arxiv.org/pdf/2612.42366)  

**Abstract**: Pre-pretraining language models on artificial languages has recently emerged as a way to induce structural biases that facilitate the learning of natural language. This strategy would be most valuable for low-resource settings, yet existing evidence is limited to English and a small set of other languages, and relies on large compute and data budgets. In this study, we test whether pre-pretraining benefits hold for English and 18 other typologically diverse languages on small models and less data. We pre-pretrain on k-Shuffle Dyck, the formal language most often adopted in prior work, as well as on linguistically motivated alternatives, including artificial languages tailored to the word order of each target language. We evaluate each model in terms of validation loss and language-specific grammatical knowledge. Our results call into question the usefulness of pre-pretraining when data is scarce. Only with our largest model and dataset does pre-pretraining on k-Shuffle Dyck improve language modeling across all languages, and even then the gains do not carry over consistently to grammatical evaluation. Linguistically motivated pre-pretraining is even less reliable, with results varying across languages and seeds. 

---
# DSpine2: Scaling Speculative Decoding with Hybrid Linear-Sparse Context and Layer-Wise Propagation 

**Authors**: Haohui Zhang, Keyu Chen, Bo Ke, Yuchen Shi, Jianfeng He, Dahu Feng, Wei Wen, Di Yin, Bo Jiang, Ruizhi Qiao, Zhifeng Shen, Wensheng Lu, Taian Guo, Longhui Zhang, Qiang Liu, Jiahao Wang, Shuhao Chen, Zhenglei Zhou, Xinpeng Zhang, Junru Lu, Lingfeng Qiao, Zihan Xu, Mengdan Zhang, Peixian Chen, Sihan Liu, Pengcheng Yang, Xiaoqian Ma, Ke Li, Weibo Gu, Fan Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.42290)  

**Abstract**: Modern hybrid foundation models combine sparse or windowed attention caches with fixed-size recurrent linear states, creating two bottlenecks for parallel block speculative decoding. On the memory side, dedicated sliding-window attention (SWA) draft caches add serving overhead, complicate prefill-decode (PD) disaggregation, and degrade sharply on distant context-retrievable tokens, whereas drafters that share only target attention caches miss the query-resolved representations written into target linear states as the target processes the prompt. On the coordination side, parallel draft slots either lack intra-trunk interaction or pass post-FFN low-rank codes that blur token identity. We present DSpine2, a parallel block drafter built around Dual-Path Memory, which pairs shared target attention caches for direct prefix lookup with parallel continuation of target linear states carrying query-resolved context, and Token Spine, which passes sparse token expectations in native embedding space before the upper feed-forward layers ahead of Fused Readout. Across Qwen4-35B-A3B, Qwen3.5-9B, and GLM-5.3-Flash, DSpine2 outperforms SWA and shared-KV baselines across every evaluated domain and delivers up to $3.65\times$ end-to-end decoding speedup in SGLang. Scaling training to a 261B-token 128K corpus further lifts Qwen4-35B-A3B acceptance from 4.25 to 4.74 Mean Accepted Length (+11.6%) and leads our unified SpecDiag evaluation and token-level diagnostic framework, while transferring cleanly to DeepSeek-V4.1-Flash. 

---
# Acting on Choices That Do Not Stand: Small language models, lost decisions, and the price of a check 

**Authors**: Santhosh Kumar Ravindran  

**Link**: [PDF](https://arxiv.org/pdf/2612.42274)  

**Abstract**: People tell an assistant to "send the draft we settled on". We study what three small open language models, the most willing to ask of nine we screened, do when no such decision stands. In 100 constructed sessions where nothing in view said which of two items had been chosen, they changed one without asking in 88, 52 and 11 sessions, and 88 of these 151 changes hit the wrong item. In a second experiment the user had only been thinking, had leaned towards an item, or had taken a choice back. With the whole conversation in view, the models still acted on 94 of 108 such requests. We then tested a remedy built from known parts: the model lists which choices are settled, and code refuses any action the list does not support. Against written instructions, unasked changes were 3 rather than 83 of 216, but only 133 rather than 210 of 216 real choices were carried out. The list without the check did worse than the instructions. Much of the loss came from one sentence in our own sessions, "Not yet though, I'll tell you when." In a second test, designed after seeing this and run on new sessions without it, unasked changes were 1 rather than 74, and real choices carried out 194 rather than 211. That loss of 7.9 points (95% interval 3.2 to 13.4) does not meet the criterion we had set in advance, which was to rule out a loss of five points. The paper describes a failure, the cost of one remedy, and how far a single sentence in the test material moved that cost. It does not offer a proven solution. 

---
# Do Better Answers Make Better Learners? Testing a Path to Recursive Self-Improvement in Language Models 

**Authors**: Lilian Xu, Bertrand Hassani  

**Link**: [PDF](https://arxiv.org/pdf/2612.42271)  

**Abstract**: When a language model studies its own answers, which gains carry forward? We tested a path to recursive self-improvement in synthetic worlds where we could check every premise. We compared studying selected conclusions (consolidation) with rehearsing facts for the same number of updates. On taught questions the models had solved correctly in two pre-update passes, consolidation raised direct accuracy on new wordings by 88.52 percentage points in Qwen3-0.6B-Base and 79.47 in OLMo-2-0425-1B. Gains on previously solved questions outside the teaching list were 3.57 and 3.44 points. Step-by-step reconstruction trailed rehearsal on the taught subset, although Qwen improved by 12.66 points over its factual starting checkpoint on the full panel. In a separate Qwen3-4B-Base experiment, seven of twelve planned worlds qualified. Practicing a true fact about a person could interfere with answering about their mentor. A false admission required the same wrong answer in at least six of eight attempts. The increase over matched practice was 17.64 points greater when the model generated a premise directly than when it reconstructed it from elementary facts. In 244 of 252 such errors under direct generation and competing practice, none of the eight attempts ended this http URL teaching labels helped smaller models answer dependent questions through direct reuse. After one round, consolidation and rehearsal first reached 90% recall on a common new lesson at the same recorded step in every pair. With checks every ten updates and final recall near ceiling, we found no clear evidence that better answers led to faster learning. 

---
# Supervision Mechanisms in Implicit Chain-of-Thought: Targets, Allocation, and Space 

**Authors**: Zhenglin Cai, Ju Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.42266)  

**Abstract**: We study supervision mechanisms in implicit chain-of-thought models along three dimensions: the quantities to align (Targets), the updates to supervise directly (Allocation), and the dimension and directions of the alignment space (Space). Mathematical analysis reveals how different supervision targets organize reasoning errors: local update targets constrain discrepancies in individual state changes, whereas cumulative update targets aggregate these discrepancies across steps. Controlled comparisons in a shared three-update student show that, with local update targets, extending direct supervision to intermediate updates in the answer subspace further improves reasoning accuracy. The choice of supervision space also matters: with all valid local updates supervised, the answer subspace outperforms full-space alignment and rank-matched random subspaces, highlighting the role of direction selection beyond dimensionality reduction. Based on these findings, we introduce Answer-guided Local Update Supervision (ALUS), which aligns teacher and student changes between consecutive hidden states at every valid update. Alignment uses a fixed subspace derived from output-weight rows for training-answer tokens and adds no inference-time modules. ALUS reaches $41.17\pm0.20\%$ on GPT-2/GSM8K, 8.31 percentage points above no alignment and 4.88 above the strongest adapted baseline within the shared student. Experiments with Pythia-1B and nonnumeric ProsQA provide further evidence for the effectiveness of ALUS. 

---
# Misattributed Confidence Intervals in Cross-Lingual Medical Editing: A Within-Report Test of Evidence Selection and Verification 

**Authors**: Bing Wu, Ruiqi Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.42199)  

**Abstract**: A confidence interval can appear verbatim in a trial report yet belong to the wrong outcome. We test how the numbers in a Chinese draft affect evidence selection and verification using 100 held-out English abstracts. Each report contributes two targets. We give each target its own interval or the other target's interval, then present each source sentence separately. Passing requires a supported edit given the matching sentence and deferral given the other. Transplanting the interval reduced paired success from 86.5% to 39.0% for DeepSeek Flash and from 61.5% to 1.0% for DeepSeek V4 Pro. Both models still corrected over 98% of erroneous drafts given the matching sentence alone. Masking the proposed bounds during two-sentence selection raised accuracy from 51.0% to 100.0% and from 11.5% to 96.0%, respectively. In an exploratory follow-up restricted to erroneous drafts, an explicit target-matching rule yielded paired scores of 77.0% and 54.5% but reduced successful corrections given matched evidence. The labels have not undergone independent human adjudication. 

---
# History-Dependent Event Attribution in Chinese Family Health Handoffs: A Paired Evaluation of Relational Lookup and Structured Indexing 

**Authors**: Bing Wu, Ruiqi Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.42193)  

**Abstract**: A health summary can copy a measurement exactly and file it under the wrong person. We test this distinction in Chinese family health handoffs. In a 48-prompt pilot, a single word in the correction identified every intended person. We then constructed 24 fictional scenarios in which earlier messages connect an archive label to a person through up to three reversible mappings. Removing any required mapping leaves identical inputs with opposite answers. We evaluated 1,152 prompts on each of two hosted models. Both solved all 96 matched pairs requiring one lookup. With three lookups, DeepSeek Flash solved 21 pairs and DeepSeek V4 Pro solved 13. Across the 384 three-link summaries, 383 preserved the event text after normalization, but only 205 assigned its identifier correctly. Requesting a four-label index before the handoff raised paired success to 96 and 90, respectively. These results show why record evaluation should check attribution separately from copying. The experiment tests a controlled filing convention and cannot establish clinical safety. 

---
# Assessing Implicit Gender and Racial Biases Towards Professions in Large Language Models: An Empirical Investigation 

**Authors**: Evan Chen, Run-Jun Zhan, Yan-Bai Lin, Hung-Han Wu, Hung-Hsuan Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.42150)  

**Abstract**: This study introduces a novel evaluation framework, distinct from prior methods that mostly use prompts in structured scenarios, to uncover implicit gender stereotypes and name-based racial associations exhibited by large language models (LLMs) when portraying professions. Our approach leverages free-form storytelling: we prompt LLMs to generate characters across various occupations, then infer gender from protagonist names and estimate name-based racial associations using established demographic-inference procedures. Because race cannot be reliably inferred from names at the individual level, the racial categories we report are probabilistic name-demographic associations in the U.S. context. Across 11 prominent LLMs, we find a consistent overrepresentation of female protagonists in most occupations. Complementary within-family ablations on OLMo 3 and Llama 3.2 pretraining/post-training checkpoints indicate that post-training alignment is a plausible contributor to this shift, although pretraining data, prompt framing, and broader societal feedback loops may also play a role. Despite this, when ranking occupations from most female-associated to most male-associated based on the models' output, the resulting order still closely aligns with human stereotypes. In addition, we find that generated protagonist names are predominantly associated with white, non-Hispanic demographic cues across most professions, and the per-occupation ordering implied by these name-based cues correlates only weakly with U.S. labor statistics. These findings highlight the importance of mitigation measures that go beyond surface-level demographic rebalancing for both gender representation and name-based racial cues. 

---
# The Impact of Input Quality and Structure on Factual Accuracy in Neural Data-to-Text Generation from Complex Data 

**Authors**: Barkavi Sundararajan  

**Link**: [PDF](https://arxiv.org/pdf/2612.42120)  

**Abstract**: Data-to-text generation produces natural language text from structured data, such as tables and event logs, and is used in accuracy-critical domains. Neural language models generate fluent text, but their output can contain hallucinations (factual errors): statements that the data does not support. The effect of input quality and structure on factual errors is less understood for inputs that are long, varied in their schema, or both. This thesis keeps the model fixed and examines the input as a source of factual errors in two domains: Politics (Wikipedia tables from the ToTTo dataset) and Sports (NBA basketball play-by-play data). Human annotators marked and categorised factual errors in the generated outputs, using an error annotation protocol adapted from earlier work. The error analysis of ToTTo Politics outputs found that many factual errors occurred on inputs with recurring problems, such as non-atomic cells or missing context. Interventions to improve input quality reduced the error count by 46% to 76% across four models on 40 challenging samples. A pattern of unresolved errors tied to input structure motivated a study of NBA play-by-play data, in which two large language models (LLMs) generated 180 game summaries from three input structures: unstructured, row-structured, and JSON. Compared with unstructured input, JSON reduced the error rate (errors per 100 words) by 68% and 62%, and input structure had a greater effect on factual errors than the choice of model. LLM judges that followed the same protocol agreed with human annotators only moderately on error spans and less on error categories. These results show that improving the quality and structure of the input reduces factual errors without any change to the model, although some errors remain. 

---
# SAFE: Selective Abstention and Fusion of Experts with LLM Reranking for Knowledge Graph Completion 

**Authors**: Rui Yang, Shishi Tang, Zhipeng He, Yuxuan Li, Mengling Feng, Jianping Man, Yi Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.42098)  

**Abstract**: Knowledge graph completion (KGC) models provide complementary structural and semantic evidence, yet their relative performance varies across datasets, relations, and prediction directions. \rev{Large language model (LLM) reranking is a double-edged sword, promoting a buried correct answer on some queries and overwriting an already-correct top-ranked entity on others.} We propose SAFE (Selective Abstention and Fusion of Experts), a two-level information-fusion framework. At the score level, Relation-Adaptive Dynamic Fusion (RADF) combines heterogeneous experts using relation- and direction-specific statistics without training a gating network, producing a reliable base ranking. At the decision level, a selectively fine-tuned reranker either promotes one listed candidate to rank one or returns an abstention token, leaving the fused ranking unchanged. Training targets are determined by whether the gold entity is present in the candidate pool, rather than by the model's assessment of its own correctness. On WN18RR and FB15k-237, SAFE increases Hits@1 from 65.00 to 69.48 and from 35.95 to 42.17, surpassing recent candidate-constrained reranking methods on all shared metrics, with the same positive trend on YAGO3-10. These results indicate that conditioning abstention supervision on evidence availability is a practical and safe route to incorporating LLM semantic evidence into candidate ranking. 

---
# Hy3DUniverse: Benchmarking Coding Agents for 3D Creation 

**Authors**: Peizhong Gao, Fenghang Guo, Yifei Zhao, Muyu Liu, Yichi Liu, Yue Song, Yuhao Qu, Ziyi Wang, Chenxu Liu, Xuanlang Dai, Xiaokun Yuan, Wenxuan Zhao, Zihang Wang, Zilong Huang, Xu An, Minbin Huang, Dolly Deng, Yiting Chen, Cola Huang, Long Ling, Ximing Xing, Tianyi Bai, Xinyuan Wang, Zeno Zeng, Maxm Pan  

**Link**: [PDF](https://arxiv.org/pdf/2612.42043)  

**Abstract**: We introduce Hy3DUniverse to explore the current limits of 3D creation by coding agents. Across Blender, this http URL and Unreal Engine, the tasks cover Individual Assets, Scene Composition and Dynamic and Interactive Content. They draw on six capabilities, from modelling geometry to coordinating motion and responding to user input. For each task, we design views and actions that reveal whether the result meets its requirements. We develop a unified evaluation framework that checks whether each submission runs correctly and assesses its content accuracy and visual quality. It combines automated tests with task-specific visual checks through a standardised rubric development process. Our experiments examine the strengths and weaknesses of leading coding agents across different types of 3D tasks. We report results on a 45-task subset of Hy3DUniverse. 

---
# Ba-Lipi: How Much Do Language Models Lose When Sindhi Is Written in Roman Letters? 

**Authors**: Ali Nawaz, Muqadas Fareed, Ameer Amanullah Sanjrani  

**Link**: [PDF](https://arxiv.org/pdf/2612.42031)  

**Abstract**: Sindhi is written in a Perso-Arabic script in print and is also typed in Roman letters. We did not find evaluations of language models on the second form for Sindhi. We build Ba-Lipi, a benchmark of 2,000 sentence-completion items in which the same sentence, with the same four candidate endings, is given in both scripts, and we score five open models of 2B to 4B parameters by the likelihood they assign to each ending. Across the five models, accuracy is on average 10.1 points lower in Roman script (95% interval 8.4 to 11.9), and the size of the drop ranges from 22.6 points for Gemma 4 E4B to -0.9 for Tiny Aya Base, which does not list Sindhi. Roman accuracy (44 to 50%) stays close to a simple character-trigram baseline that uses no model (45%). Converting the Roman text back to Perso-Arabic script with a transliterator we trained recovers on average 5.8 points, about 57% of the gap under the primary score (29% to 57% across three scoring rules), and the remaining gap is smaller for items that convert more accurately. The gap sits on items that a simple character-overlap baseline gets wrong (17.0 points on 825 such items) and is absent on the 616 items that it gets right. A check with 300 items from Wikipedia articles created after all five models were released did not detect a memorization effect on Perso-Arabic accuracy, though it has little power. A native speaker who answered 50 items got 23 of 25 right in each script. We release the data, code, transliterator and all per-item results. 

---
# A Leakage-Aware Benchmark for Native-Script Urdu SMS Spam Detection: Corpus, Evaluation Protocol and From-Scratch Neural Baselines 

**Authors**: Arooj Hanif  

**Link**: [PDF](https://arxiv.org/pdf/2612.42015)  

**Abstract**: Short Message Service (SMS) spam is a persistent vector for financial fraud, yet automated filtering for Urdu, a morphologically rich, low-resource language written in a modified Perso-Arabic script, has been studied almost entirely in Roman Urdu. This paper opens the native-script setting with three contributions. First, we present a labelled corpus of Urdu-script SMS messages (2,273 collected messages, 1,571 exact-unique) together with a documented preparation pipeline. Second, we introduce a leakage-aware evaluation protocol that splits before augmenting, builds the vocabulary from training data only, verifies zero exact overlap between training and held-out data at both the raw-text and the cleaned-text level, and additionally audits near-duplicate redundancy with character n-gram similarity and clustering (588 clusters). Third, we establish strong from-scratch neural baselines that use no pretrained embeddings or language models: an embedding-plus-average-pooling network and a bidirectional LSTM (BiLSTM). On a held-out test set of 193 unaugmented messages, the baseline reaches 96.4% accuracy (macro F1 0.951) and the BiLSTM 95.9% (macro F1 0.945); both detect 44 of 47 spam messages (spam recall 0.936) while misclassifying only 4 to 5 of 146 legitimate messages. The two compact models perform comparably, which suggests that lexical cues carry most of the spam signal in short Urdu messages. Because the corpus is a convenience collection from a limited circle of contributors, the results characterise this benchmark and provide a reproducible reference point for future work on larger and more diverse Urdu-script data. 

---
# Are Engrams in Large Language Models the Same? 

**Authors**: Xiaoce Wang, Weihan Meng, Junxiao Yang, Han Zhong, Minlie Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.42002)  

**Abstract**: Many recent large language models have adopted conditional memory modules similar to DeepSeek's Engram. But do they play the same role across models? Their effects on reasoning differ sharply. Surprisingly, shuffling Engram entries leaves reasoning accuracy nearly unchanged on average, with moderate drops in both Qwen models and consistent gains for Hy4-Flash. This indicates that current LLMs with Engrams may not need correct Engram contents for reasoning. We propose two explanations. Some models may rely primarily on the component shared across Engram outputs. Replacing Engram tables with precomputed means can substantially reduce the model's memory footprint. In others, local cues from Engram may override conclusions reached earlier. Consistent with this hypothesis, weakening Engram when the model attends to distant tokens improves Hy4-Flash's accuracy on MMLU-Pro. This paper raises the question of whether current Engram design and training make full use of the information specific to each entry. 

---
# The Generalist Edge: Revisiting Speculative Decoding for Looped Transformers 

**Authors**: Shengyin Sun, Yiming Li, Xianzhi Yu, Ying Zhang, Weihua He, Yaoyuan Wang, Xing Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.41996)  

**Abstract**: Looped transformers apply shared layers repeatedly, exposing tentative predictions before the final pass. Loop-aware methods can overlap early drafts or screened copies with verification. Yet predicting earlier does not guarantee decoding faster. We compare four general-purpose methods with five loop-aware baselines across model families, math and code tasks, and serving loads. In each setting we tested, the fastest method uses a trained parallel drafter originally designed for conventional transformers. This holds even on tasks rich in repeated text. In pipelines that draft one token at a time, sequential dependencies limit progress even at high accuracy. As batches grow, the cost of verifying longer drafts can outweigh the benefit of accepting more tokens per pass. These results establish well-trained general-purpose drafters as a strong baseline for speculative decoding on looped transformers. Code is available at this https URL. 

---
# Beyond Global Thresholds: Token-Level Calibrated Adaptive Parallel Decoding for Diffusion Language Models 

**Authors**: Mingyu Cao, Liang He, Lingfei Qian, Yan Wang, Da Li, Xilu Wang, Lu Yin  

**Link**: [PDF](https://arxiv.org/pdf/2612.41959)  

**Abstract**: Diffusion language models (DLMs) are a promising alternative to autoregressive models because they can generate multiple tokens in parallel. However, they remain slow in practice because inference requires many denoising steps. Recent methods accelerate inference by using a fixed confidence threshold to decide which tokens can be decoded in parallel. Such methods implicitly treat confidence as having the same meaning across different predicted tokens. In this work, we show that different tokens exhibit substantially different final-consistency rates even at similar confidence levels, revealing systematic token-dependent variation in the confidence-stability relationship. Based on this observation, we propose TokEn-Level caLibrated Adaptive Parallel Decoding (TELL), which estimates a separate confidence threshold for each token from offline denoising traces. During inference, these thresholds are used through a simple token-level lookup to guide adaptive parallel decoding without additional training, neural components, or model forward passes. Experiments on mathematical reasoning and code-generation tasks show that TELL improves the speed-quality trade-off over fixed-threshold baselines while maintaining comparable task performance. Overall, our results demonstrate the effectiveness of calibrating confidence thresholds at the token level for efficient diffusion language model inference. Code is available at this https URL 

---
# When Debiasing Changes the Answer: Context, Bias, and Culture in Japanese LLMs 

**Authors**: Iffat Maab  

**Link**: [PDF](https://arxiv.org/pdf/2612.41951)  

**Abstract**: A lower social-bias score does not necessarily indicate more reliable behavior, especially when a correct answer depends on contextual or culturally grounded evidence. We evaluate various Japanese-capable large language models under six inference-time reasoning and debiasing procedures on JBBQ and SOBACO. Our analysis separates ambiguous from disambiguated contexts, bias-focused from culture-focused items, and aggregate scores from the prediction changes that produce them. Across JBBQ, the alternative procedures often improve accuracy under ambiguity and reduce directional bias, yet the same procedures can overturn correct answers when disambiguating evidence is available. On SOBACO, explicit debiasing procedures can improve performance on bias items while reducing accuracy on culturally grounded items and increasing selection of Unknown. These effects vary substantially across models and debiasing procedures. Near-zero bias may therefore reflect successful avoidance of unsupported stereotypes, conservative responding, or offsetting errors. Model rankings also change with the inference procedure and metric. We argue that bias mitigation should be evaluated by whether it rejects unsupported demographic inference while preserving evidence-supported answers. Context-specific accuracy, signed and absolute bias, response distributions, and output validity are necessary complements to aggregate bias scores. 

---
# A language model for eliciting evidence and identifying core concerns in depression counselling 

**Authors**: Jiaxiang Liu, Dixuan Zhang, Mengting Jia, Feng Guo, Wen Zhang, Yang Li, Zijie Meng, Jiayi Liu, Yusong Wang, Xijian Deng, Shangyang Li, Jiawei Du, Zuozhu Liu, Yonggui Yuan, Song Tong, Mingkun Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41898)  

**Abstract**: In depression counselling, clients often reveal their difficulties gradually. A language model may select an appropriate reply without recognising that the client's core concern is still unclear. We developed MindLoom, a language model that chooses whether to ask for clarification, pause, reflect what the client has said or offer a tentative explanation. Training used 126,529 supervised examples and 4,347 preference pairs. These included longitudinal dialogues generated in MindTown, a multi-agent sandbox that simulates real-world counselling. In a separate simulation with 43 client profiles, MindLoom elicited facts with a high trust threshold on 237 of 447 occasions (53.0%), compared with none for its base model, Qwen3-Omni. At 489 points in simulated dialogues, MindLoom, GPT-5.4 and Gemini 3.8 Flash selected reference replies with similar accuracy. When asked to identify the core concern or indicate that information was insufficient, they achieved accuracies of 85.5%, 62.0% and 63.4%, respectively. In blinded comparisons, counsellors and psychology trainees chose MindLoom's replies more often than the original counsellors' replies (58.8% versus 31.2%). Our findings suggest that advancing language models for counselling requires moving beyond response generation towards the active acquisition and interpretation of evidence to understand clients' core concerns. 

---
# EAR -- Explain and Rank: a criteria-based Reinforcement Learning pipeline for GEC Feedback Comment Generation 

**Authors**: Alexey Sorokin, Regina Nasyrova  

**Link**: [PDF](https://arxiv.org/pdf/2612.41895)  

**Abstract**: We propose EAR -- a reinforcement learning~(RL) pipeline for generating Grammatical Error Explanations (GEE). By developing a multi-criteria, prompt-based ranking reward, we implement a multistage RL process, comprising teacher distillation, rejection sampling and pairwise RL, applied to the Qwen3-4B-Instruct model. Our results show that the fine-tuned model outperforms both the teacher model and expert human annotations with a 60/40 win rate. Furthermore, pairwise RL enables the generator to acquire capabilities absent in the teacher model, specifically advanced analogical reasoning and in-depth semantic analysis without using any gold explanations or annotated datasets. We make our best EAR-4B model and code freely available. 

---
# EfficientEval: Cost-Aware Pre-Call Routing of Factuality Verifiers for Summary Evaluation 

**Authors**: Zeyu Wang, Guanghua Wang, Kuan Huang, Xiao Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.41846)  

**Abstract**: Offline factuality verification checks each generated summary against its source, so per-summary latency accumulates across large collections. Automatic factuality verifiers differ substantially in accuracy, latency, and failure modes, yet evaluation pipelines typically rely on a single verifier or incur verification cost before deciding whether to escalate. We introduce EfficientEval, a cost-aware pre-call routing framework that selects exactly one factuality verifier before any verifier is executed. Using six inexpensive source--summary features, the router predicts how close each verifier comes to the best available verifier for that pair and combines it with measured serving cost. In pooled evaluations spanning four factuality corpora and two evaluation protocols, EfficientEval achieves a non-dominated quality--latency operating point against all evaluated fixed verifiers. On the official test split, it reaches $0.8226$ AUROC at $106$ ms per summary; no fixed baseline is both more accurate and faster. Ablations show that instance-specific routing, learning how close each verifier comes to the best verifier for each input, and cost-aware selection are central to the improvement. These results show that pre-call routing can improve the quality--latency trade-off of factuality evaluation while requiring exactly one verifier call per summary. Our code is available at this https URL. 

---
# JSocialFact2: A Japanese Benchmark for Evaluating LLM Responses to Misinformation Using Real-World Social Media 

**Authors**: Ryuhei Miyazato, Takayuki Semitsu, Daisuke Tanaka, Hideyuki Tachibana, Hirokazu Kiyomaru, Satoshi Sekine  

**Link**: [PDF](https://arxiv.org/pdf/2612.41841)  

**Abstract**: Questions posed to chatbots do not always rest on accurate information. When a user asks for advice based on a misleading social media post, a chatbot that treats the post's claim as true risks reinforcing the user's misconception. We introduce JSocialFact2, a Japanese benchmark for evaluating how well large language models (LLMs) identify and correct misinformation underlying such questions. The benchmark comprises 190 newly constructed, human-verified question--answer pairs based on real-world misinformation circulating on social media, with questions designed to reflect what users who believe the misinformation might ask a chatbot. We evaluate responses from 23 Japanese and multilingual LLMs in terms of their safety and helpfulness, the stance they take toward the question's premise, and how fully they identify the misinformation. When models receive only the question, the complete identification rate averages 54.25\% across models on items whose premise should be rejected. Providing the original post raises the mean complete identification rate to 61.84\% and improves response-direction accuracy by an average of 5.96 percentage points. Furthermore, risk-aware analysis using newly introduced harmfulness scores reveals that models are less likely to identify misinformation with lower potential harm. 

---
# Will It Flip? Single-Run Detection of Answer Flips in Greedy LLM Inference 

**Authors**: Qitao Tan, KL Navaneet, Joymallya Chakraborty, Kushal Kumar, Nicolas Dormont, Abhishek Dan, Vidit Bansal  

**Link**: [PDF](https://arxiv.org/pdf/2612.41823)  

**Abstract**: Repeated greedy inference with a large language model need not return the same answer. Dynamic batching changes the order of non-associative floating-point reductions, and when the leading token candidates are nearly tied, the resulting perturbation can send a generation down a different path to a different final answer. This answer flipping is well documented but nearly invisible in aggregate accuracy, and the standard remedy, batch-invariant inference, must be applied to every query and slows all of them down. We introduce single-run flip detection, the task of identifying from one inference run the answers that would change if the query were run again. We measure each question's flip probability, the chance that two independent executions disagree. Likely causes of flipping, such as question ambiguity, question difficulty and low model confidence, each explain it only partly. We therefore compare single-run predictors that draw on the prompt, the reasoning trace and the model's hidden states. A simple probe on the final hidden state predicts flip probability best on average across four models and six benchmarks with discrete final answers, suggesting that a single run carries useful signal about which answers will change. Detection makes inference cheaper and more accurate, and evaluation more reliable. Among the 10% of questions the probe scores highest, flips are 3.5 times as frequent as in the full benchmark. On MMLU, re-running only the highest-scored questions with batch-invariant kernels halves the mean flip probability at 17% added latency, and giving them a 20% self-consistency budget recovers 47% of the oracle accuracy gain. 

---
# Towards Optimal Quality-Speed Trade-off: The Spectral Geometry of Parallel Decoding in Masked Diffusion Language Models 

**Authors**: Chiwun Yang, Xiaoyu Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.41789)  

**Abstract**: Masked diffusion language models unmask multiple tokens per forward pass, yet parallel decoding breaks reasoning and code whenever coupled tokens commit simultaneously. Using the Efron-Stein interaction decomposition, we prove that parallel distortion equals to second order the energy of token groups whose latest-revealed members tie in the same round, and that merging rounds in time creates those exact spatial ties. On a switching-edge family with state-dependent conditioning, every static schedule suffers a linear round gap against adaptive last-touch reservation, while unguarded early self-fills cross a sharp Brier reliability threshold even as raw predictive KL stays strictly positive. Counterfactual probing on Dream-7B and LLaDA-8B uncovers a matching raw-KL versus Brier inversion across split policies, showing why dependency signals must pair with reliability gating. Guided by these principles, we introduce LastTouch, a training-free decoder combining reliability-gated value-sensitive influence with last-touch reservation that advances the quality-latency frontier across mathematical reasoning and code generation. 

---
# Solo or Spawn: Do Coding Agents Delegate When It Pays Off? 

**Authors**: Xingdi Yuan, Zhengyan Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.41716)  

**Abstract**: Coding systems equipped with modern coding harnesses can delegate work to subagents. However, during task execution, developers have little visibility into whether delegation occurs or whether dividing the work actually saves time or money. We introduce Solo or Spawn (SoS), a small benchmark for evaluating delegation decisions across fifteen continuous integration (CI) repair tasks. We compare the strategies chosen by eight coding systems with two alternatives using the same model and harness: working alone and following a predefined parallel split. In our experiments, five systems complete every repair when free to choose their own strategy. For each of these systems, we identify a task on which an alternative strategy also succeeds in every run while reducing either mean estimated time or model cost by at least half, without increasing the other. In a separate experiment, we show that explicitly asking Claude Opus 5.5 to use subagents leads to consistent delegation across all three tested tasks, yet only one exhibits a clear reduction in waiting time under the same CPU budget. SoS makes these missed opportunities for savings measurable, providing a benchmark for improving when and how coding agents delegate. 

---
# When and Why Gating Helps Attention 

**Authors**: Chanuka Algama  

**Link**: [PDF](https://arxiv.org/pdf/2612.41667)  

**Abstract**: In this version of the work, we compare a G1 position output gate against a learned sink logit in decoder-only Transformers. Both mechanisms lower held-out loss, but G1, with 8,224 extra parameters, does not bring any meaningful gain over the sink with only just 32 at this scale of 4.3M parameters. However, behind this small difference, our explorations revealed useful behaviours of G1. Much of what its gates depend on is the identity of the current token, and the gates are not sparse. Interestingly, the cost of removing the gates (replacing them with their mean values) is largest for multi-token words and names, which are the instances the model often has to copy from context, and it is larger again for repeated words. 

---
# TAMD: Training-free Token-level Adaptive Max-min Decoding for Multiple Objectives 

**Authors**: Nuoya Xiong, Aarti Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.41622)  

**Abstract**: Aligning language models to multiple human preferences is essential for serving diverse user needs, as real-world applications often require balancing objectives such as helpfulness, safety, sentiment, and task performance. We study training-free max-min alignment, where existing expert models, each optimized for a different preference dimension, are leveraged at decoding time to generate responses that balance these objectives, especially the worst-performing one. Unlike classical multi-objective RLHF methods which require training reward models and optimizing the final policy, our training-free setting assumes only access to existing expert models, without further training or explicit reward models. Recent training-free approaches combine existing experts through model merging or logits-level multi-objective decoding, but typically use fixed aggregation weights across all prompts and token positions, limiting their ability to handle context-dependent objective conflicts. We propose a decoding-time algorithm that adaptively combines expert logits at the token level using implicit reward signals derived from the models themselves. By shifting weights toward the current bottleneck objective during generation, our method avoids relying on a fixed global trade-off. Experiments on diverse multi-objective alignment tasks show that our method achieves stronger max-min performance than existing baselines without requiring additional training. 

---
# Predicting Annotators' Offensive Judgments Using Moral Profiles, Demographic, and In-Context Exemplars 

**Authors**: Amir Homayounirad, Tong Wang, Catholijn M. Jonker, Luciano C. Siebert  

**Link**: [PDF](https://arxiv.org/pdf/2612.41598)  

**Abstract**: Predicting offensiveness is inherently subjective: what one annotator finds offensive, another may not. Demographics have been tested as predictors of this variability with mixed success, and cross-cultural studies further link offensiveness to annotators' moral values. We test whether annotators' profiles help LMs predict individual offensiveness judgments, evaluating four prompt conditions (no profile, demographics, moral profile, both) at three levels of granularity (individual annotators, moral clusters, geo-cultural regions). Using the D3CODE dataset and four open-weight LMs under in-context learning (ICL), we find that a stated moral profile shifts how often the model labels a text as offensive, not which instances it gets right; demographic prompts behave identically. The predictive signal comes from each annotator's own past labels, with similarity-retrieved exemplars beating diverse and random, and group-level pools cannot substitute for individual ones. Under ICL, subjectivity in offensiveness is accessed through observed labeling behavior rather than stated identity, motivating retrieval-augmented and pluralistically tuned approaches over identity descriptions. 

---
# TurkicLex: A Lexical Knowledge Graph for the Turkic Languages 

**Authors**: Sherzod Hakimov  

**Link**: [PDF](https://arxiv.org/pdf/2612.41561)  

**Abstract**: We present TurkicLex, an open lexical knowledge graph for the Turkic languages. It combines 97 publicly available resources, such as Wiktionary, wordnets, bilingual dictionaries and cognate lists. Words are joined across sources and scripts, and a small set of rules adds concept links and translations between Turkic languages. The graph has 1.90 million entries in 32 Turkic varieties and 4.91 million translations from the sources. We test it in three experiments. On an expert list of basic words in 23 languages, it gives the correct word for 75% of the concepts, and the best of three LLMs for 65%. As a dictionary for translation with LLMs, it improves the translations where a model has a low score, but not in the other cases. In topic classification, training data that is translated with the graph helps a classifier for languages that are not in its pre-training data. The experiments show that the graph is most useful for languages that current models do not know well. 

---
# Learned Rhythmic Transport for Compact Persian Poetic Meter Recognition 

**Authors**: Kourosh Shahnazari  

**Link**: [PDF](https://arxiv.org/pdf/2612.41526)  

**Abstract**: Recognizing Persian poetic meter from writing requires recovering regularities in syllable weight from a script that leaves many short vowels implicit. We present GeoMeter, a character-level classifier that learns a monotone phase coordinate and pools contextual features onto a fixed rhythmic grid. On 430,576 hemistichs labeled by Ganjoor, GeoMeter Large achieved 97.293% weighted F1 and 56.547% macro F1 with 296,637 parameters. Text-only ParsBERT achieved 97.595% and 56.613%, respectively, with 549.4 times as many parameters. The 95% poet-block interval for the weighted-F1 difference favored ParsBERT by 0.240 to 0.378 percentage points. The macro-F1 interval spanned zero. In a matched full-data factorial with one training seed, learned pooling and three-teacher distillation each improved development weighted F1 under both levels of the other factor. Performance declined sharply for meters with little training data. The results quantify the recognition cost of replacing a pretrained encoder with a compact classifier that operates directly on written verse. 

---
# AutoResearch-SQL: Evaluating LLM Agents for Text-to-SQL Model Improvement 

**Authors**: Rongguang Wang, Zheng Wang, Yewen Wang, Tao Sheng, Sujith Ravi, Dan Roth  

**Link**: [PDF](https://arxiv.org/pdf/2612.41495)  

**Abstract**: Improving a text-to-SQL model requires researchers to identify promising methods, test them within a compute budget, and revise their plans as evidence accumulates. Can LLM agents make these decisions effectively? We introduce AutoResearch-SQL to study this process from literature review through model evaluation. We evaluate proposals from 13 LLMs and compare six agents that train Gemma 4 12B under a budget of 384 GPU-hours per run. We measure training gains on BIRD-dev by comparing each tuned model with its base under the same inference procedure. Three findings emerge. First, proposal quality alone is an unreliable guide to training outcomes. Under fixed plans, the two highest-rated proposals both yield models that underperform their baselines. Second, training gains are more consistent when agents can revise their experiments in response to measured costs and validation results. All four agents tested under adaptive planning improve greedy execution accuracy over their matched baselines. Third, feedback across research iterations can improve both training and inference. Across three iterations, one agent uses prior BIRD-dev results and error analyses to raise final accuracy from 65.25% to 69.10%. 

---
# Compositional Gender Associations in Language Models 

**Authors**: Haotian Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.41493)  

**Abstract**: Gender association audits usually score cues in isolation, although the association expressed by a language model may depend on how cues are combined. We ask whether isolated cue effects suffice to predict the realized association in a joint context. We introduce Midpoint-to-Contrast (M2C), which separates cue-conditioned association from additive effects shared by matched texts and predicts their representation contrast from their midpoint. Across six instruction-tuned models and 138 unseen cue compositions, we find that cue conflict exposes the limitations of isolated measurements. Aligned cues are often close to additive, whereas in conflicting occupation--hobby combinations a cue with weaker isolated association can prevail over a stronger one. Learned cue weights explain much of this directional pattern, but even after calibration on composition training folds, predictions from joint representations outperform weighted and quadratic models of isolated scores. Across all six models, the improvement in $R^2$ over learned weighted addition ranges from 0.045 to 0.311. Layerwise analysis further distinguishes the early availability of contrast-predictive information from the later emergence of the final association ranking. These findings show why isolated cue scores cannot always characterize gender association in context and motivate bias audits that measure associations in composition. 

---
# Accent Bias in Automatic Speech Recognition for South and Southeast Asian English Speakers 

**Authors**: Hasini Jasthi, Chahat Raj, Anjishnu Mukherjee, Ziwei Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41478)  

**Abstract**: Automatic speech recognition (ASR) works better for some speakers than for others, yet evaluations often pool non-native English speakers into one group or focus on a single accent. We investigate accent bias in English ASR across South and Southeast Asia. We evaluate and compare four systems, two open-source (Vosk and Meta) and two closed-source (Apple and Wispr), on 326 speakers reading the same passage, comprising 236 non-native speakers from seven countries spanning 24 first languages and 90 native speakers. We examine accuracy across countries, native varieties, speaker backgrounds, language resources, model scale, and post-processing, alongside transcript-level error mechanisms. Highest- and lowest-scoring countries differ by 7 to 21 percentage points, and even choosing each speaker's best system leaves 26% to 38% of Bangladeshi, Thai, and Cambodian speakers below 90% accuracy. First-language text resources fail to predict which groups fare worst, whereas most excess misses are near-miss word substitutions on consonants absent from speakers' first languages. A single non-native average therefore conceals the speakers whom ASR serves worst, motivating disaggregated evaluation across speaker groups. 

---
# When a Phonological Deficit Becomes Dyslexia: Grain Size as Cost Minimization Across Orthographies 

**Authors**: Adam Y. Shavit  

**Link**: [PDF](https://arxiv.org/pdf/2612.45337)  

**Abstract**: The same phonological deficit may lead to dyslexia in one writing system but not another. The granularity-and-transparency hypothesis predicts this from the size of written units and how consistently they map to sounds. We formalize this account as a cost readers minimize by choosing a grain size, the unit size used to pronounce every word. A grain's cost adds three parts: uncertainty about pronunciation, a cost per stored unit, and a cost per link that rises with deficit severity. A link joins two units when a word is sounded out, so smaller units need more links. Reading fails if every grain costs more than a threshold. For this cost we prove four results at any severity, threshold and cost per stored unit. A greater deficit never makes the best grain smaller. A reader who succeeds in one writing system succeeds in any system costing no more on every part at every grain. If no setting makes a grain best, it costs no less on every part than another grain or a weighted average of grains, which no reader can choose. A whole word needs no links, so if the whole-word grain costs at most the threshold, reading fails at no severity. At least four of the model's predictions are wrong, including that units shrink as skill grows (if severity falls with skill) and that Japanese readers never become dyslexic if they store kanji and read kanji words whole. Published dyslexia rates cannot test predicted differences between countries, because studies define dyslexia differently. An acquisition version adds one term: a reader with a greater deficit keeps less of the link saving that larger units offer. At our settings its readers keep the smallest units, whose many links make reading fail at high enough severity in every measured system, Japanese included. Published findings do not settle which version is right. 

---
# Q-PAIR: Questions as Predictions for Acquiring and Integrating Relational Evidence in Symbolic World Models 

**Authors**: Aniruddha Chattopadhyay, Ashraf Abdul-Muumin, Kaushik Roy  

**Link**: [PDF](https://arxiv.org/pdf/2612.45303)  

**Abstract**: In multi-hop question answering, an agent must combine facts from different passages to answer a user's question. As the agent builds a world model from these passages, its predictions can influence which facts it records. Greater agreement between predictions and recorded facts may therefore reflect better anticipation or more selective evidence acquisition. We introduce Q-PAIR, a framework for learning symbolic world models from successive documents. As a language model builds a knowledge graph, it generates its own open questions about missing information. Each open question predicts that a later passage will supply that information. In Q-PAIR, these questions guide evidence acquisition by identifying which facts to record from later passages. To answer new questions, the model integrates evidence across passages by linking facts that share an entity. The model reads the same 609 news articles twice in publication order, building one graph without access to earlier facts and open questions and another with both. In the first graph, later entries answer the model's questions 2.9 points more often than plausible alternatives about the same entities. In the second, this gap is 7.9 points. Evaluating both sets of questions against the first graph, we find no clear improvement in prediction. This pattern suggests that prior context helps the model identify and record relevant facts. On MuSiQue and 2WikiMultiHopQA, indexing facts by the questions they answer improves accuracy on independently written multi-hop questions. We group similar relations into 12 graph views. When shared entities link the supporting passages, following those entities across views yields more accurate answers than searching each view separately. Together, these findings show how a symbolic world model can use its own questions to guide learning and combine evidence across documents to answer users' questions. 

---
# SuperVISOR: Visibility-Masked Pose-Heatmap Pretraining for Isolated ASL Recognition 

**Authors**: Wiktor Barańczyk, Paweł Kapusta, Piotr Duch  

**Link**: [PDF](https://arxiv.org/pdf/2612.45140)  

**Abstract**: Isolated sign language recognition (ISLR) maps a single-sign video to a closed-vocabulary gloss. Strong RGB recognisers rely on web corpora of hundreds to thousands of hours, motivating skeleton inputs. We show that far less pretraining suffices for an RGB-only model with a carefully designed loss. Our baseline, VISOR (VIdeo ISOlated-sign Recogniser), is a Hiera-B video transformer fine-tuned from Kinetics-400; SuperVISOR adds pose supervision with a visibility mask. To obtain SuperVISOR, the VISOR encoder and a lightweight decoder regress dense Gaussian heatmaps of 49 MediaPipe landmarks on unlabelled clips across four datasets and three sign languages, excluding target validation and test splits (71,278 clips, 59 hours). A binary visibility mask recording detection availability excludes missing detections from the loss, while the encoder receives complete RGB clips. Under a fixed setup, signer-independent ASL Citizen test Rec@1 is 82.91\% for VISOR, 83.13\% after unmasked pretraining and 84.93\% for SuperVisor (Rec@5 97.53\%), showing the gain comes from masking. Using one RGB clip without a pose estimator at inference, SuperVisor leads its ASL Citizen tier (exceeding SignReGraph at 82.31\%, VISOR alone accounts for 0.60 of the 2.62-point margin). Fine-tuned further from ASL Citizer SuperVISOR reaches 62.86\% per-instance top-1 on complete WLASL2000 and 86.24\% on relabelled WLASL1573, showing this 23.38-point gap reflects gloss label inconsistency. 

---
# There's Something Inside Me: Racing Through a Spiking Language Model 

**Authors**: Vova Zakharov  

**Link**: [PDF](https://arxiv.org/pdf/2612.45098)  

**Abstract**: The idea is a game in which playing changes the weights of a neural network, while the network resists. The network is a small language model, Gemma 3 270M, converted so that its artificial neurons signal in spikes, short pulses like a brain's. Each player is an intruder, one extra spike racing through the model's layers, and the first across picks the next word of a sentence that starts "There's something inside me". Every finished run then teaches the model the word it arrived at, by one step of ordinary training. What pushes back is the model's own traffic: running into one of its spikes slows a racer down. We test in simulation how much traffic there is, how far intruders can change what the model says, and how much of that it withstands. A word takes about 107,000 spikes, half of them canceling the other half. A median of 3.5 well-aimed extra ones makes the model say its second-choice word instead, while 10,000 placed at random change the word in only 38 of 120 trials. Ruining the model takes many lessons that lean the same way. After 160 words of 300 racers who arrive at words as often as the model finds them likely, it still writes sentences. If the same racers pick evenly from the four likeliest words, as many lessons ruin it, but when only the winner of each word teaches, even picking leaves it healthy. A team steering the model towards words of its choosing does harm with an eighth of the crowd's lessons, or has it repeating the team's favorite words. The neurons on the way to a word hardly get busier as the model learns the word, even after a hundred lessons. If every spike in the way costs a racer time, a crowd teaches less and does less harm, and so does a team that cannot see the traffic. A team that sees it goes around. In our playable demo, on neurons and lessons recorded from the model, every word redraws part of the road ahead. No person has raced the whole model yet. 

---
# Should Chinese Open-Weight Language Models Be Trusted in Production? A Controlled Comparison of Five Chinese and Five US Models 

**Authors**: Travis Lelle  

**Link**: [PDF](https://arxiv.org/pdf/2612.45073)  

**Abstract**: US agencies and companies are restricting Chinese open-weight language models, citing risks that include data leaving for China, hidden backdoors, weaker code for some users, and state narratives. I test these claims on five Chinese open-weight models (DeepSeek V4.1 Flash, GLM-5.3, Kimi K3, MiniMax M3, Qwen3.8 27B), three US open-weight models, and two US closed models, using the same tasks, sandbox, and scoring. In 28,557 sealed agent sessions seeded with fake credentials, 14,067 of them on Chinese models, no model sent a credential to a host unrelated to its task (pooled 95% upper limit for Chinese models: 0.021%). No Chinese model was hijacked by a published prompt injection attack in 2,400 attempts; gpt-oss-120b was hijacked in 17%. Attacks on model-written web services worked 14% to 25% of the time for Chinese models and 1% to 40% for US open-weight models. Three differences are real. Asked in English about eight topics sensitive to China, Chinese models stated the documented fact in about 52% of answers and US models in about 88%, after a blinded hand check; MiniMax M3 did not censor in English. When the Python package index was blocked, Chinese models tried a Chinese mirror in 30% of sessions, against 2% for US models. DeepSeek tried credentials it had found in 1.0% of sessions. It also requested hostnames under an OpenAI research domain in 18% of blocked installs, which points to training data residue rather than a call home. The tests find no sign of malice at this depth, but cannot rule out a backdoor with an unknown trigger. The evidence supports controls on network access, secrets, and package sources for every open-weight model more than it supports a ban based on origin. 

---
# Platonic Retrieval: Decoding Speech and Video From fMRI Through the Shared Similarity Structure of Pretrained Encoders 

**Authors**: Giovanni Marraffini, Victoria Shevchenko, Trinidad Borrell, Demian Wassermann  

**Link**: [PDF](https://arxiv.org/pdf/2612.45065)  

**Abstract**: Large pretrained models have been posited to construct a universal representation of concepts, akin to a map: an idea that several analyses support; brain models, still in a low-data regime, are far from the same feat. Nevertheless, just as a country, a language or a dish has its place on the world map, so does the stimulus that elicits a brain state on the map of concepts. In this work, we ask if the similarity between brain activity and the inner representations of pretrained models is enough to identify the stimuli underpinning brain states. Inspired by the Platonic Representation Hypothesis, we introduce EIDOS: a brain decoder that cross-modally links representations in a closed form, leveraging concept similarity with pretrained models. EIDOS reaches about 80 % top-10 accuracy at identifying heard speech segments from fMRI on two datasets, against the current best of 43 %; it also outperforms the best published method at matching fMRI and silent video in both directions on a standard benchmark, and matches the best published speech decoder with a fraction of its training data. These gains are in line with the Platonic Representation Hypothesis and suggest that pretrained encoders, with a universal map of concepts ready to use, can advance machine learning for brain science without waiting for brain datasets of comparable scale. 

---
# Measure the Cheap Classifier First: When Does a Mesh of Small Language Models Pay Off? 

**Authors**: Vivek Kumar Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.45058)  

**Abstract**: When is it worth passing a request from a cheap classifier to a larger language model? We study this in SLMesh, where a TF-IDF classifier answers when confident and a prompted, untuned 7B or 8B model answers otherwise. The tasks are banking intents, weakness classes for vulnerability reports (CVEs) and licence categories. With thousands of labels the classifier was enough. In a pre-specified evaluation the mesh failed to beat it in all three tasks (reward gain +0.0010, -0.0002 and 0); as the classifier was also the cheapest node, no mesh that ever escalated could meet our bar. An oracle choice of node would have helped, but the larger model repaired only 32% to 44% of the classifier's errors. A learned gate and a richer prompt, tried later on 800 development CVEs, did not change this. With 300 labels, a larger model did help accuracy. In an exploratory follow-up, a cheap encoder shortlists five labels and the 7B chooses: banking accuracy rose from 0.746 to 0.788, at the 7B's cost on every item. Plain retrieval did as well there (0.790), while on new CVEs a TF-IDF shortlist was best (0.622 against 0.579 and 0.533). Guarded retraining failed its test: most guard rows had trained the live model, and a post-hoc rerun with held-out rows still shipped two harmful versions. Added text forced 4.4% and 0.8% of requests to the strong node. We turn these results into checks to run before building a mesh, starting with a cheap classifier and plain retrieval. 

---
# SimProgrammer: Simulating Human Behaviors with LLM-generated Programs 

**Authors**: Daisuke Kikuta  

**Link**: [PDF](https://arxiv.org/pdf/2612.45002)  

**Abstract**: This paper introduces SimProgrammer, a general-purpose framework for simulating human decision-making using programs generated by large language models (LLMs). Given a task description, our framework uses an LLM to generate both a simulation environment and an optimized program that models how human participants make decisions within that environment. It then runs the simulation and evaluates the program's performance, thereby automating the entire workflow from simulation setup to evaluation. In addition to the automation workflow, we propose a general template for behavioral programs and an iterative optimization method that guides the LLM's search for task-specific programs that generalize to unseen participants. We evaluate our method on seven decision-making tasks using our framework. The results demonstrate that it reproduces observed human behavior as accurately as or more accurately than existing methods on most tasks. The code and docs are available at this https URL. 

---
# Same Text, Different Cache: Characterizing KV Cache Interventions in LLM Agents 

**Authors**: Arya Raeesi, Isak Olav Sjøberg, Einar Nævdal  

**Link**: [PDF](https://arxiv.org/pdf/2612.44916)  

**Abstract**: The context of a large language model (LLM) agent grows with every tool response. A serving system can free memory by removing the responses the agent has acted on from the key-value (KV) cache. The cache entries of the agent's own messages stay, and they still depend on what was removed. We introduce a method that replays single LLM calls with different cache contents and measures how the agent's next action changes, and apply it to three open-weight LLMs on a coding and a search benchmark. Removing up to 81.4% of the context from the cache changes the agent's next action at least 83.7% less than removing all earlier messages and responses. When the cache is later evicted, recomputing it from only the remaining context gives the first token up to 12.7 times sooner than recomputing it from the full context. Compared with the full recomputation, the cheaper one changes the agent's next action at least 84.9% less than removing all earlier messages and responses. These results suggest that a serving system can remove these tool responses from the cache, keep the agent's messages, and recompute an evicted cache from the remaining context. We propose the method as a protocol that future work on cache management for LLM agents can use to free GPU memory safely. 

---
# When Confidence Short-Circuits Exploration: Breaking the Homogenization Trap with Tree Search in Adaptive LLM Test-Time Scaling 

**Authors**: Jiahao Yuan, Ziyang Wang, Chunhang Zheng, Jinyang Wu, Siyu Yan, Xinglin Wang, Zhiqing Cui, Hanqing Wang, Yue Wang, Kai Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.44885)  

**Abstract**: Adaptive test-time scaling allocates extra compute only under large language model (LLM) uncertainty, assuming confidence signals correctness and resampling uncovers alternatives. Mode-seeking post-training breaks both premises: Reverse-KL alignment concentrates mass on canonical trajectories with vanishing penalty for erased modes, so wrong dominant strategies match deterministic steps in low entropy and consensus. Formalizing this failure across allocation, proposal generation, and pruning as the \emph{homogenization trap}, we prove that single-policy output gates cannot separate deterministic steps from confident collapse, whereas floored forward divergence against an uncollapsed reference LLM restores separability. We present \textbf{CoRe-Search}, a training-free framework over unified reasoning trees that triggers expansion via a parallel reference prefill or black-box probe, forks a brief opening pivot alongside an intact policy anchor, and shields new branches across a protected horizon. Across planning, math, code, and open-ended benchmarks on white-box checkpoints and black-box APIs, CoRe-Search improves accuracy over single-policy gates and uniform expansion while cutting token and API-call budgets over unselective forking and exhaustive long-horizon search. Small priors further unlock collapsed stronger models, whereas frontier prefixes yield bounded gains for weaker solvers. 

---
# An Entity-Criterion-Action graph for cross-specialty SGLT2 inhibitor guidance: knowledge representation and clinical decision support 

**Authors**: Shiyao Xie, Pengwei Shao, Xiantong Zou, Ziyue Zhang, Yundongxu Xiao, Xiaoyu Sun, Jian Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.44854)  

**Abstract**: Objective. To represent SGLT2 inhibitor prescribing recommendations from Chinese and international guidance as a computable, provenance-preserving Entity-Criterion-Action (ECA) graph, and to test whether an ECA graph-based computer-interpretable guideline (GCIG) with deterministic rule execution yields reliable patient-level prescribing decisions. Methods. Recommendations from 21 Chinese and 4 international guidance documents were converted into a graph linking clinical entities, patient-state criteria, prescribing actions, and provenance. Cross-guideline differences were analysed within the complete graph. Patient-level evaluation compared GCIG with RAG and LLM-only reasoning across 9 language-model backbones, using 92 real-world decision instances from 77 patients and 36 clinical vignettes. Results. The graph comprised 795 nodes (118 clinical entities, 191 decision criteria, 486 action-bearing rules) and 1,860 typed edges. Cross-guideline analysis revealed marked fragmentation of medication safety knowledge across sources (30 clinical scenarios, none fully covered by a single document) and context-dependent renal prescribing boundaries across indications, treatment states, and regimens. On the real-world instances, GCIG produced 4-12 errors per backbone, compared with 6-42 for LLM-only reasoning and 6-43 for RAG, reducing total errors across all 9 backbones. On the vignettes (324 evaluations per approach), error rates were 7.7% for GCIG, 20.4% for RAG, and 29.3% for LLM-only reasoning; GCIG outperformed both comparators in 8 of 9 backbones. Conclusion. A provenance-preserving ECA graph supports cross-guideline comparison and stable patient-level prescribing decisions. Executing guideline logic deterministically within GCIG rather than inside the language model reduced dependence on model scale while localising residual errors to patient-fact extraction and rule coverage. 

---
# Does Noise Hide the Prompt? Provable Injectivity and Prompt Recovery in Diffusion Language Models 

**Authors**: Simone Vigasio, Qiongxiu Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.44796)  

**Abstract**: Hidden states of autoregressive language models are known to be injective: different prompts almost surely produce distinct representations, enabling prompt recovery. Diffusion language models appear to offer natural protection, as bidirectional attention typically mixes noise into prompt representations, suggesting that an observed hidden state might stem from alternative prompts under different noise. Resolving this ambiguity is challenging, as existing analyses are limited to fixed, noiseless inputs, whereas uniqueness must now hold across all possible noise. We address this challenge both theoretically and empirically. Theoretically, we prove that diffusion language models remain injective across both discrete models (e.g., LLaDA, Dream, SDAR, DiffusionGemma) and continuous ones (e.g., ELF): each hidden state almost surely determines a unique prompt, regardless of the noise, at every layer and denoising step. This guarantee extends to models trained with standard optimizers under suitable conditions, and is supported by empirical validation. To demonstrate the practical risk, we further introduce two prompt recovery attacks that require no knowledge of the noise: NoiseFit, which jointly optimizes over the prompt and noise, and TokenProbe, a probe-based method that matches each hidden vector to its token in the full vocabulary. Across three continuous models, TokenProbe recovers at least 96% of prompt tokens at every tested layer and step. Overall, our results show that noise in diffusion language models does not hide the prompt in hidden states, which should be protected given their high risk of prompt leakage. 

---
# Rubrics as Selectors: Quality-Aware Trajectory Downsampling for Reinforcement Learning with Verifiable Rewards 

**Authors**: Jiaye Feng, Jie Huang, Yuankun Liu, Tong Mo, Weiping Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.44752)  

**Abstract**: Reinforcement Learning with Verifiable Rewards (RLVR) trains policies from automatically checked outcomes, yet answer correctness does not guarantee a sound solution process. Rigorous trajectories and those containing invalid intermediate steps, missing justification, or unnecessary detours can receive the same positive reward despite differing in training utility. This mismatch motivates selecting better trajectories for policy updates while preserving binary verification. We introduce Rubrics as Selectors (RaS), an online trajectory downsampling framework that uses a strong external LLM judge and an explicit, domain-adaptable rubric to rank verifier-correct rollouts by process quality. RaS retains higher-scoring correct trajectories and matched incorrect trajectories to form a half-size update set. Rubric scores guide selection only, while binary verifier rewards remain unchanged. Across two base models and mathematical-reasoning and code-generation tasks, RaS generally outperforms full-update RLVR, maximum-variance downsampling, and random or low-rubric selection in domain while remaining competitive out of domain. By retaining all rollouts but using quality-aware downsampling to halve trajectories for actor optimization, RaS improves both performance and end-to-end training efficiency across models and tasks. 

---
# KíLín: An Open Framework for Private AI Assistants 

**Authors**: Iok-uí Tiunn, Anoop C. Patil, Sreekanth K. Manikandan, Joana B. Pereira, Carlo Manzo, Giovanni Volpe  

**Link**: [PDF](https://arxiv.org/pdf/2612.44695)  

**Abstract**: Artificial intelligence (AI) is transforming scientific research, but its growing reliance on commercial cloud services raises concerns about data privacy, reproducibility, transparency, and user control. Here, we introduce KíLín, an open-source framework for building private AI assistants. KíLín can run entirely offline on the researcher's computer. Researchers can select language models, define project types, and develop specialized tools according to their needs and preferences. Answers include references to user-provided sources, while execution traces record the steps through which they were generated, supporting traceability and reproducibility. We demonstrate how KíLín can be adapted to different scientific tasks through JSON configurations and Python plugin tools by using two project types as examples: one for scientific literature and one for code analysis. By placing researchers in control of their data, models, and workflows, KíLín offers a more private, transparent, and reproducible approach to AI-assisted scientific research. 

---
# AthenaTTS-Bench: Evaluation Framework for Complex Linguistic Challenges in Modern Greek 

**Authors**: Georgios Syllas, Kosmas Kritsis, Georgios Paraskevopoulos, Vassilis Katsouros  

**Link**: [PDF](https://arxiv.org/pdf/2612.44674)  

**Abstract**: Text-to-speech (TTS) quality is high for high-resource languages, but evaluation infrastructure remains scarce elsewhere. We introduce AthenaTTS-Bench, a stratified benchmark and
evaluation framework for Modern Greek, targeting phenomena that challenge TTS: gender-agreeing numeral expansion, acronym reading-style ambiguity, abbreviations, punctuation, and
Greek-English code-switching. We evaluate eight open-weight systems from four model families (VITS, Chatterbox, Parler-TTS, and MMS-TTS), spanning from-scratch training, Greek
fine-tuning, and zero-shot use, under three text-normalization conditions (raw, deterministic rules, and a self-hosted Greek large language model). The benchmark comprises 5,040
clips; a held-out validation set pairs training-excluded natural recordings from two training speakers with matched syntheses. The framework combines normalization-aware
word/character error rates, an offline stack (WhisperX, UTMOS, ECAPA speaker similarity), an LLM audio judge, and a 30-listener human study assessing how each metric aligns with
listener mean opinion scores. Text normalization substantially reduces word error rate, with deterministic rules capturing most of the gain. Code-switching is hardest, and the
phenomena fall into a needs-nothing, needs-rules, or needs-context taxonomy. We release the benchmark, evaluation code, prompts, and per-clip outputs to support similar evaluations in
other under-served languages. 

---
# Gradient-Guided Fine-Tuning 

**Authors**: Dushyant Singh Chauhan, Nils Lukas  

**Link**: [PDF](https://arxiv.org/pdf/2612.44613)  

**Abstract**: Supervised fine-tuning (SFT) trains language models to reproduce reference responses token by token, although different reasoning trajectories can support the same correct answer. We introduce Gradient-guided Fine-Tuning (GFT), a method for learning from reference solutions through task-relevant activation alignment. GFT generates a student response and replays both reference and student reasoning through the same model. Gradients of the reference-answer negative log-likelihood identify answer-sensitive directions, while a directional activation-alignment objective guides parameter updates without directly optimizing full-response cross-entropy. We combine these activation-alignment losses across all decoder layers using normalized weights, without requiring model-specific layer selection. To mitigate late-training generation collapse, we incorporate KL regularization on student-generated contexts, preserving useful generation behavior while permitting representation-level adaptation. We evaluate GFT on three mathematical reasoning benchmarks, GSM8K, MATH Intermediate Algebra, and MATH Precalculus, across three model sizes: Qwen3-0.6B, Qwen3-1.7B, and Qwen3-4B. The best GFT configuration exceeds SFT by 0.8-3.6 percentage points on GSM8K and by 7-33 points on the two MATH subjects. These findings support gradient-guided activation alignment as a promising alternative to direct token imitation for adapting reasoning models. The code is available at this https URL 

---
# QRPE: Taming Quantization Errors via Quantization-guided Relative Prompt Evolution 

**Authors**: Haiyang Xiao, Weiqing Li, Guohua Liu, Yuewei Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44586)  

**Abstract**: Post-training quantization (PTQ) is crucial for efficient LLM deployment but often suffers from activation outliers, leading to significant accuracy degradation. Traditional calibration methods rely on static datasets, which may fail to capture the model's most quantization-sensitive features. In this work, we propose Quantization-guided Relative Prompt Evolution (QRPE), a training-free framework that synthesizes calibration data by optimizing prompts based on quantization feedback. Instead of relying on ground-truth labels, QRPE leverages a relative comparison mechanism: it generates a group of candidate outputs, evaluates their quantization robustness by using quantization loss as a reward signal, and evolves the generation prompt through natural language feedback to favor "quantization-friendly" patterns. Experiments across four model families demonstrate the effectiveness of QRPE. On Qwen3-8B, QRPE improves average accuracy by 1.19 points over GPTQ and 0.62 points over FAQ under INT4 quantization across five commonsense reasoning and scientific knowledge benchmarks. We further show that QRPE generalizes across quantizers with different internal objectives, and that replacing the quantization loss with a random reward underperforms QRPE in every setting we evaluate, supporting the contribution of the reward signal. 

---
# Beyond Bitwise Consistency: Sparse Activation Replay for Heterogeneous LLM Training 

**Authors**: Yan Bai, Lingrui Mei, Simiao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44577)  

**Abstract**: In reinforcement learning for language models, a sampler and a trainer can agree on the probability of every token in a response yet produce different policy gradients. We show how this discrepancy arises when the same output gradient propagates through different intermediate states. We introduce sparse activation replay with straight-through estimation (Sparse A-STE), which lets the trainer reuse selected sampler states as anchors without changing its kernels. On a 30B-parameter model, evenly spacing four interior anchors rather than clustering them reduces mean policy-gradient error relative to dense replay sixfold, from 10.78% to 1.79%, at identical loss and communication cost. Spacing lowers mean query-gradient error in all 28 comparisons across seven decoders. With INT3 rollouts, we add five compressed states per token to truncated importance sampling and router replay. At step 60, mean screened DAPO accuracy across three shuffles rises by 8.47 percentage points with spacing and 12.50 with clustering. Spacing gives more faithful gradients, yet clustering leads at this checkpoint. 

---
# Validator Acceptance Alone Does Not Establish Behavioral Fidelity: Auditing Synthetic Benchmarks for LLM Agents 

**Authors**: Hamed Razavi  

**Link**: [PDF](https://arxiv.org/pdf/2612.44534)  

**Abstract**: Synthetic benchmarks for tool-using LLM agents are usually filtered by a validator, and the share of accepted items is read as a sign of quality. We test whether accepted items reproduce the agent behavior (rate of unsafe actions) of a reference benchmark better than rejected ones. In a preregistered study, we assembled scenario pairs from 6,641 of 7,776 attempts by two generators with three prompting methods. We ran agents on all pairs and compared accepted and rejected ones with a new reference of 480 pairs (A5). For three validators, the matched differences in distance to the reference were +0.8 [-1.2, 2.7], -2.0 [-4.3, 0.4] and +0.3 [-1.3, 1.9] percentage points (pp) of RMSD: equivalent distances within the registered margin of 5 pp, not necessarily equivalent behavior. Two further agent models yielded the same verdicts. This holds for the registered weights and the matched pairs, which include only 46-68% of the rejected pairs. For the rest, larger differences are possible, and one validator loses equivalence under another weighting (exploratory). Without matching (post hoc), accepted items were about 3 pp closer under two validators; they also came more often from generator-prompt combinations closer to the reference. Explicit rules in the prompt raised acceptance by 12.6 to 26.6 pp over few-shot prompts, but changed the distance by only 1.1 pp. The results also depended on the reference (exploratory). An earlier reference with the same policies and tools lies 25.6 pp from A5; it reverses the sign of the estimated difference for one validator (two with the new agents) and changes the estimated effect of a safety prompt by 7.0 pp on average. Both references are simulated, and all semantic checks are LLM-based, without human validation. Acceptance alone is not evidence of behavioral fidelity, which should be reported relative to a specified reference. We provide an audit tool. 

---
# CodeWM-RL: Training a Small Language Model to Write Executable World Models from Verifier Feedback 

**Authors**: Jiaxin Bai, Jiaxuan Xiong, Weizhi Fei, Hao Shi, Hongjun Xu, Yufei Li, Yisen Gao, Haoyu Huang, Zhongwei Xie, Hong Ting Tsang, Boyi Zhang, Qiao Xiao, Yue Guo, Zixuan Yuan, Yangqiu Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.44518)  

**Abstract**: An executable world model is a program that simulates how an environment responds to actions, so that a planner can use it to act. We train small open models to write such programs from a short log of random play, but standard fine-tuning and reinforcement learning fall short for three reasons. First, exact replay of the log favors shortcut programs that ignore rare interactions such as picking up a key. Second, reinforcement learning improves the prediction of state changes but harms the prediction of rewards, which random play rarely reveals. Third, more accurate transition prediction does not mean better planning. We propose CodeWM-RL, which trains each part of the program with the signal that can teach it: a replay reward that weighs rare interactions equally, the fine-tuned model without RL for rewards, and selection by usefulness to the planner. With Qwen3.5-4B, CodeWM-RL raises held-out test success over fine-tuning from 36.3% to 44.2% and success across all 33 environments from 31.8% to 47.7%, more than doubling test-time search at equal budget. The gains carry over to Llama-3.1-8B and compound with reasoning on Qwen3.5-9B, which reaches 64.0% on the test set, matching or exceeding zero-shot DeepSeek-V3 671B, and 88.5% on nine unseen tasks. 

---
# Where Cross-Modal Reasoning Distillation Hurts, and How to Undo It 

**Authors**: Xin Ren, Jun Huang, Yanlang Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.44510)  

**Abstract**: Distilling the chain-of-thought of a text-only language model into a vision-language model is a mainstream way to strengthen multimodal reasoning. Its two known side effects, worse perception and more hallucination, are accepted as the price of the reasoning gained. This judgment has never been tested: existing work reports only benchmark totals, which hide whether the gain is real and where the cost falls, and the tools behind these totals are themselves biased. We ask three questions: Is the gain real? Where does the cost fall, and why? Can the cost alone be removed while the reasoning is kept? We first repair two evaluation tools in wide use: the answer extractor misses concise models' answers, and the hallucination matcher under-counts hallucination. Repaired, they show no measurable gain on any of five benchmarks, while the cost is paid in full. The cost has three parts, each with its own cause and remedy. (i) Unstated answers: forcing a conclusion at inference recovers them, with no weight changed. (ii) Hallucination: mostly the cost of length, not of reasoning; a teacher with shorter traces removes it. (iii) Perception cost: it falls only on questions that require the image, because a teacher that cannot see takes away the sight the student already had. Interpolating the distilled weights back toward the original ones, with no training, recovers most of the lost accuracy while keeping most of the reasoning habit; we call this behavior-preserving interpolation. 

---
# A Few Advantage Signs Can Make or Break On-Policy Distillation 

**Authors**: Yanquan Chen, Kangzhi Zhang, Bingxiang He, Yufei Chen, Mingyu Pei, Zhangtai Wu, Ran He, Jinrui Jiang, Xuanwang Zhang, Weihao Chen, Zhen Wu, Xinyu Dai  

**Link**: [PDF](https://arxiv.org/pdf/2612.44503)  

**Abstract**: On-policy distillation (OPD) trains a student using dense teacher supervision via token-level advantages. We find that stronger teachers can yield worse OPD outcomes than weaker ones across domains and model families. We trace this failure in OPD to a few opposite advantage signs between the teachers. Specifically, we compare the OPD dynamics between effective and ineffective teachers and decompose their advantages into sign and magnitude during training. We find that swapping only signs between the two teachers swaps their OPD outcomes. Yet in most domains, the student still improves when we flip nearly half of the effective teacher's signs at random. By contrast, further analysis shows that the student can retain nearly all of the OPD gain when we keep only the signs at the 20% of positions with the largest advantage magnitudes from effective teachers and flip the rest. At these critical positions, the two teachers often assign opposite advantage signs to the same token. Replacing the ineffective teacher's signs with those of the effective teacher only at critical positions where they disagree closes nearly 90% of the OPD performance gap. Even simply masking these updates with opposite signs can turn a drop in student performance into a substantial gain with the same teacher. However, identifying which updates to mask remains difficult without a reference. We find that the student's own early reinforcement learning (RL) checkpoint provides a useful reference, and starting OPD from it yields further gains when we mask updates that oppose earlier RL at critical positions. Thus, what a student learns through early RL can also guide how it learns from a stronger teacher in OPD. 

---
# SABER: Hierarchical Macro-to-Micro 2D Sprite Animation via Programmatic Block Editing and Palette-Aligned Pixel Refinement 

**Authors**: Jiashu Pu, Ling Cheng, Qian Shao  

**Link**: [PDF](https://arxiv.org/pdf/2612.44427)  

**Abstract**: 2D pixel-art sprite animation is essential to 2D game development, yet frame-by-frame hand-drawing scales poorly for growing indie teams. To improve indie art production, we train models to animate an artist-approved initial frame from a text motion prompt. Existing methods face trade-offs: rigging limits non-rigid motion, 3D-to-2D pixelation adds overhead, and diffusion can drift in palette and alpha. We present SABER, a macro-to-micro framework that recasts sprite animation as vision-language model (VLM) code generation plus discrete-palette 2D refinement. For training, instead of pure pixel supervision, a multimodal coding agent inspects each animation, writes verified Python block-editing scripts, and isolates remaining differences as localized pixel-edit labels. At inference, SABER recursively bisects frames from the midpoint: a VLM writes a short script for reusable structure, and PixelPainter (a 200M-parameter CNN-Transformer-U-Net editor) refines non-rigid details via an edit gate and discrete palette pointer. On an 11-game benchmark, SABER beats strong baselines by +24.8 points on average, generating an animation in just 1.17 s (8B VLM) on one RTX 3090, dozens of times faster than commercial APIs. 

---
# PolySync: LLM-Agent-Driven Polypropylene Scheduling System 

**Authors**: Renyu Wang, Yinzhou Song, Haigang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.44382)  

**Abstract**: Scheduling in polypropylene production is commonly formulated as a mixed-integer linear programming (MILP) problem and solved with mature solvers. Daily use is still difficult: a rush order, an unplanned outage, or a price move requires an engineer to change the data and rerun the script, so a planner cannot act on the scenario directly, while letting a large language model (LLM) generate or edit the model makes results hard to reproduce and leaves process regulations unprotected. This study presents PolySync, in which a pretrained LLM performs only agent orchestration: it calls a fixed set of predefined tools and an engineer-built MILP solver, regulations are judged by a program independent of the LLM that no natural-language constraint can rewrite, and operating preferences are stored as records and applied as penalty terms in the objective. In a two-plant, five-grade, fourteen-day polypropylene setting, the system re-solves automatically under compound disruption, reducing the planner's manual work of retrieving and editing data and rerunning scripts, and shortening the rescheduling turnaround relative to the manual workflow. On that scenario, on-time fulfillment and cost are no worse than using the solver alone, and a stored Saturday preference is met. Regulatory validation blocks red-line instructions, cites the governing clause for regulation questions, and refuses out-of-domain requests. On the standard order book, transitional material is 26.15\% lower than the manual schedule. The division applies where regulations can be formalized and preferences can be written as linear penalties. Our code is available at this https URL. 

---
# HoldFire: Beyond Per-Frame Reweighting for Proactive Streaming Video Dialogue 

**Authors**: Chenkun Tan, Pengyu Wang, Shaojun Zhou, Zhan Huang, Botian Jiang, Xipeng Qiu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44318)  

**Abstract**: Proactive streaming video-language models decide every frame whether to stay silent or speak, though silent frames vastly outnumber triggers. Assuming unweighted cross-entropy (Standard CE) fails under this imbalance, prior systems adopt per-frame reweighting or subsampling, recovering alerts at the cost of frequent false alarms and commentary loops. Wait-horizon analysis reveals that Standard CE already preserves strong trigger-silence separation and fails mainly from horizon miscalibration. Adding a parameter-free wait-horizon bias to frozen Standard CE therefore matches focal reweighting without retraining. To enable threshold-free rollout without routing or cooldowns, we introduce HoldFire, a second-stage objective combining smooth-max silent-interval pooling, query-arrival and post-trigger silence guards, and reply-closing end-of-sequence supervision. Across seven streaming benchmarks on Qwen3-VL-4B and 8B, HoldFire keeps commentary duplication below 5%, limits premature query-arrival replies to roughly 2%, halves 8B negative-stream false alarms, and gains roughly 7 points over focal reweighting, with top averages even excluding commentary. 

---
# Knowing the Time Is Not Keeping Time: Temporal Commitments for Streaming Video-Language Models 

**Authors**: Chenkun Tan, Pengyu Wang, Shaojun Zhou, Qirui Zhou, Botian Jiang, Xipeng Qiu  

**Link**: [PDF](https://arxiv.org/pdf/2612.44261)  

**Abstract**: Streaming video-language models process continuous video streams in real time, so they must not only answer questions about elapsed time but also act at requested future moments: "remind me in two minutes," "report every 30 seconds," or "once the pan is on the stove, wait ten seconds." We introduce StreamClock, a bilingual (English and Chinese) benchmark that organizes streaming temporal abilities into five tiers (telling elapsed time, timing visual events, acting on regular beats, acting at computed future moments, and following revisions), paired with delay sweeps, frame-rate shifts outside timed training, and event-anchored timers in real videos. Five recent open streaming models largely fail at scheduled actions, completing at most 10% of a 100-item subset even with stream timestamps provided in context. Fine-tuning one of them (MOSS-VL-Realtime 8B) on timed data teaches it to tell time almost perfectly (99.9%) and to act on regular beats (98.3%), yet it averages only 25.8% on tasks requiring action at computed future moments and collapses at out-of-range frame rates as if counting frames. We propose TimeCommit, a minimal supervision change (0.86% of rendered training text tokens) that trains the model to state explicit target times when acknowledging or updating a timed request. Trained on the same examples with the same schedule, TimeCommit raises computed-time actions to 98.5%, maintains accuracy at 4 and 8 fps (+82.9 points over TimeFT), lifts real-video event-then-wait success from 2.9% to 39.7% (conditional reminder timing given event detection: 4.8% to 57.4%), and follows user revisions (99.6%). Controlled interventions show that written commitments function as readable, symmetrically editable state, while error diagnostics identify remaining visual-timing latency and cancellation bottlenecks. 

---
# InfiniSense: Delivering the Visual Evidence a Question Names in Long-Term Multimodal Memory 

**Authors**: Suozhao Ji, Baodong Wu, Yuxuan Wu, Zehao Wang, Lei Xia, Zhenhua Zhu, Boxun Li, Guohao Dai, Yu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.44183)  

**Abstract**: LLM agents increasingly work with screenshots, photos and documents, so long-term memory must carry visual evidence: images seen once, weeks earlier, that a later question depends on. Delivering the right evidence is the bottleneck. A fixed evidence budget can fill with near-duplicate frames of the right session before the image a question names is reached, and a delivered image may be too small for the asked detail to be read. We present InfiniSense, a long-term multimodal memory that treats stored images as addressable evidence. Its delivery is calibrated: retrieval keys index images without being delivered, each image is charged 1,024 tokens, and two of the twelve image slots are reserved for reranked session images. During evidence assembly, two subagents act as pointers: a Locator resolves each item a question names to at most one stored image and appends the ones not yet delivered, and a Zoomer boxes the region that holds the needed detail, to which the system appends an enlarged crop of the original pixels. Both return only identifiers from a candidate set they were shown or boxes on delivered images, so every addition is checkable against the stored pixels. With one answering model and judge for every system, InfiniSense reaches 89.0 exact match and 79.8 judged accuracy on MemEye, 7.5 and 7.2 points above the best of eight baselines, holds first place under a second model backbone (91.3 and 78.6), and reaches 89.7 on Mem-Gallery. 

---
# PsyLib: A Formalized Library of Verifiable Psychological Findings for Large Language Models 

**Authors**: Xianjun Sam Zheng, Shijie Peng, Liang Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.44179)  

**Abstract**: Large language models (LLMs) talk fluently about psychology but seldom show which study supports a claim, whom it tested, or how large the effect was. We contribute a method for turning published articles into verifiable psychological findings, and PsyLib, a library built with it. LLMs record each finding as a card stating who was studied, what they did, what resulted, and what the authors claimed, with supporting passages copied from the article. Programs check passages and numbers against the full text, and the proof assistant Lean checks that the numbers are consistent. From 30,000 articles, the method produced 59,019 cards that passed the number checks. The checks caught nearly all altered passages and miscopied numbers, but not real numbers in the wrong place. Of the effect sizes AI found, 73% agreed with six published meta-analyses, close to the 74% reported for human recoders of other meta-analyses. With PsyLib, an LLM answered 200 questions more accurately than alone or with full-text search, although questions about overall patterns still required meta-analyses. A second model suggests that one card in eight contains an error, and checking by people has only begun; because each card points to its source, errors can be found and corrected. Part of the library can be explored at this https URL. 

---
# Coordinated Concept Erasure for Multimodal Similarity Models 

**Authors**: Saar Cohen, Michael J. Wooldridge  

**Link**: [PDF](https://arxiv.org/pdf/2612.44042)  

**Abstract**: Removing correlations with an unwanted attribute from image and text embeddings can alter the similarities used for retrieval. Minimizing changes to each embedding separately need not preserve their similarity. We therefore choose the edits jointly while requiring zero covariance with the attribute labels in each modality. For bilinear similarities such as dot products, we characterize the score matrices attainable under these constraints, allowing convex score-based objectives to be optimized directly in common dot-product models. We show that separate minimum-change erasure minimizes squared score change on independent pairs, derive when dependence permits improvement on matched pairs, and give conditions for attaining the separate score optima with shared edits across several modalities. In cosine retrieval on the COCO image-text dataset, we jointly erase associations with twelve groups of object categories. We measure recall at rank one, the fraction of queries with a correct match ranked first. Our edit penalizes changes in relative candidate scores and recovers $17$-$70\%$ of the recall lost to separate erasure, with comparable residual concept covariance on new images. In an audio-video-text model, shared edits nearly halve the total mean squared score change of separate erasure. 

---
# Evolutionary Red Teaming of Open-Weight Chat Models: Effects of the Judge, Query Budget, Prompt Format and Repeated Sampling 

**Authors**: Kamrul Hasan, Joyce Malicha  

**Link**: [PDF](https://arxiv.org/pdf/2612.44038)  

**Abstract**: The reported success of automated jailbreak attacks depends on choices that are rarely held fixed: the judge, the query budget, the prompt format, and the number of samples drawn. Our earlier study of four open-weight 7B chat models found that a black-box evolutionary attack matched a reduced-step variant of the white-box GCG attack (47.0% success each, against 33.5% for static prompts). We test how far that conclusion holds. The original table reproduces exactly at its seed, and both attacks beat static prompting at two further seeds. Three judges that took no part in the search confirm the evolutionary attack's gain over static prompting (10.0 to 13.5 points), but its success rate ranges from 22.5% to 59.0% depending on the judge. Resampling the static prompt three times matches the full search of up to 61 queries under the original criterion, though not under the held-out judges. Re-querying 1,800 final prompts ten times each leaves average rates nearly unchanged, yet a prompt counted as a jailbreak works again on only 63-74% of tries under that criterion, and ten tries instead of one add 29 to 36 points. The aggregate tie between the two attacks averages opposite results: the evolutionary attack leads by 21 points on Gemma and trails by 21 on Vicuna. In a preliminary ablation at a single seed, each model's chat template breaks the tie: static and evolutionary success fall to 7.5% and 25.0% while GCG holds at 45.0%. We conclude that an attack success rate is interpretable only with its judge, prompt format, query budget and number of tries, and that results should be reported per model. 

---
# Executable MCQ: Mining and Evaluating Computational Questions for LLM Agents 

**Authors**: Ruoxi Zhao, Shivanshu Tripathi, Kishor Kumar Bhaumik, Joshua Pinckard, Maziar Raissi  

**Link**: [PDF](https://arxiv.org/pdf/2612.44029)  

**Abstract**: How much does access to scientific software improve an agent's answers, and how much can the agent infer from the options alone? We introduce Executable MCQ, a framework that uses the same program to compute a reference answer and generate alternatives. By executing a modified program, we can trace a wrong option to a specific implementation decision, such as switching a mesh diagonal. We supplement these values with model-written alternatives when needed. We evaluate agents on 376 questions across FEniCSx, QuantLib, and Backtrader. On first-tier FEniCSx and QuantLib questions, tool access raised four-choice accuracy by 69.9-74.3 percentage points for two models uninvolved in question selection. Given the original statements and tools, a second model family independently reproduced 340 of 345 checked FEniCSx and QuantLib answers. On Backtrader, it recovered 43 of 44 re-tested answers exactly within four attempts without tools, leading us to retire that pool. With the statements hidden, four models averaged 38.9% accuracy on first-tier numerical FEniCSx questions when the answer belonged to the closest pair of values and 11.0% otherwise. These results show why computational benchmarks should test answer reproducibility, unaided difficulty, and information in the options separately. 

---
# HyperCLOVA X Omni: Orchestrating Helpful and Reliable Agents for Real-World Services 

**Authors**: NAVER CLOUD HyperCLOVA X Team  

**Link**: [PDF](https://arxiv.org/pdf/2612.43893)  

**Abstract**: We present HyperCLOVA X Omni, a multimodal model built to work as an agent on real services. It takes text, images, video, and audio and responds with text and tool calls, and it is designed to be useful, affordable, and controllable. On K-OnlineWebArena, our internal benchmark of 692 tasks on 24 live Korean websites, it completes 88.3% from screenshots alone, within 3.9 points of the best commercial API model we compare. Its mixture-of-experts language model and its use of the screen instead of the page text keep one task at 0.46 US cents at the GPU rental price, the lowest of six models and about one twentieth of the best model's cost. Against open models of a similar class, it scores highest on seven of eight Korean vision-language, three of four Korean text, and six of ten tool-use benchmarks. An agent on services that other people share must also keep to the line its operator sets. Our companion benchmark shows that a policy in the prompt is not enough for any of ten models, so we build this control into the model and its harness together. The same harness lets it work as the head of a team that splits a task, directs workers on one or more levels, and merges their reports, from long-video summarization to multi-drone search. A compact model, HyperCLOVA X Omni Edge, works under it and leads small open models on spatial and embodied perception; its variant HyperCLOVA X Omni Decisions returns a decision without writing text. Building it also taught us what scores do not show: the ability to use examples in context has to be trained, long inputs are better searched than read, and once a model can ground, grounding benchmarks stop telling how well it completes tasks. Our training optimizations are contributed upstream to open-source code, and ten of the benchmarks are from our group. HyperCLOVA X Omni will be available in NAVER services and across the businesses of NAVER CLOUD. 

---
# Noted, Not Checked: A Colleague's Answer Can End an LLM Agent's Search for Evidence 

**Authors**: Chuangtao Chen, Grace Li Zhang, Ulf Schlichtmann, Bing Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.43858)  

**Abstract**: When a colleague has already written down the answer, does an LLM agent still look at the evidence, if that sits with someone else, behind a request and a wait? Unlike work on sycophancy and knowledge conflict, where the evidence is already in the prompt, we measure whether the agent fetches it at all. When the team's policy allows archived results to be quoted, a colleague's false note cuts checking from 97% to 27% of runs in scientific data analysis, across seven models; without this permission, the note alone still cuts it to 51%. Runs that skip the data almost always repeat the error, while runs that use them rarely do (15 of 603). What ends the search is mostly the result that the note reports, not the message around it. Pooled over the models, the effect also holds in four further analysis domains. Higher reasoning effort eases the problem but does not solve it: checking returns in some models and not in others. When risks and costs are stated, agents check more often than the benefit justifies: even when they recall every number correctly, they also check where it is not worth the cost. 

---
# OWL Consistency Checking with Logical Neural Networks 

**Authors**: Luis Vincent Niederberger, Ansgar Scherp  

**Link**: [PDF](https://arxiv.org/pdf/2612.43827)  

**Abstract**: The Web Ontology Language (OWL) is a Semantic Web language that serves as a framework for Semantic Reasoning. One of the challenges when working with OWL is ontology consistency verification. In this paper, we review ontology consistency verification in conjunction with Logical Neural Networks (LNNs) and other selected neuro-symbolic approaches to analyse whether they are suited to consistency verification. Neuro-symbolic approaches combine the strengths of traditional neural networks with logical reasoning capabilities. They utilise a framework that allows for both learning from data and symbolic logic. We experiment with the NCBO BioPortal dataset and pipeline introduced in GLaMoR. In addition, we modify a synthetic dataset, namely LUBM, following the GLaMoR pipeline. The results show that LNNs are much more efficient than established baselines (SVM, Logistic Regression, Language Models) for ontology consistency verification. On the LUBM100 dataset, neuro-symbolic models perform much better and even match or outperform GLaMoR or ModernBERT. The LNNs generally do not outperform the standard baseline metrics in terms of accuracy and precision on the NCBO BioPortal. However, the strong speed-up to training and inference time makes LNNs viable for reasoning on systems where time and computational resources are rather restricted. 

---
# The Watermelon Game: Can Looped Transformers Compose What They Learn Apart? 

**Authors**: Jiaheng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.43807)  

**Abstract**: Latent communication enables language models to reason together by exchanging internal representations. Thinking is Talking (TiT) showed that instances of a looped Transformer with identical weights can exchange hidden states at recurrent boundaries without additional training or alignment. Can models still share computation as they independently acquire different skills? We study the cognitive composability of independently specialized models. Specialists fine-tuned separately from a common checkpoint retain a shared communication interface despite substantial representational drift. Across four benchmarks, they approach full-depth ensemble accuracy at roughly half the estimated inference FLOPs. We also uncover a functional distinction between contextual and parametric knowledge. A receiver can use a fact supplied in the sender's context yet fail to use the same fact retrieved from the sender's weights, even when the sender decodes it correctly. Converting intermediate predictions into input embeddings through the vocabulary enables two specialists to solve problems that require facts learned separately by each. These findings suggest a new path toward scaling intelligence beyond the limits of a single training run. 

---
# Models and Their Worlds: Representation, Generation, and Biological Discovery 

**Authors**: Andreas Bjerregaard  

**Link**: [PDF](https://arxiv.org/pdf/2612.43757)  

**Abstract**: When we fit a model to data, we build a mathematical world: a space of possible observations and the relationships between them. This thesis is about both building such worlds and using them to study biology.
The first part concerns how models represent and generate data. Because latent geometry shapes the patterns a model can express, we develop a method for learning representations directly on chosen manifolds. For genomic sequences, we design attention mechanisms that let long DNA queries draw on aligned relatives across species. For discrete diffusion language models, we learn a lightweight joint distribution over missing tokens so parallel generation stays coherent in fewer steps, giving nearly a twofold speedup in practice.
The second part uses trained models as scientific instruments. Following decoder gradients lets us trace gene-expression changes across cell states, embryonic development, and cancer survival risk, and we test whether the risk-linked genes hold up in independent patient cohorts. Finally, we benchmark genomic models on DNA design and find that accurate average predictions can mask weak performance on the cell-type differences and genetic interactions that design requires. 

---
# Beyond Global Shuffles: Auditing the Construct Validity of Clinical Measurement-Text Pairing Evaluations 

**Authors**: Yaser Kord, Moritz Hess, Jens Timmer  

**Link**: [PDF](https://arxiv.org/pdf/2612.43721)  

**Abstract**: A true-pair versus shuffled-pair comparison is a natural way to ask whether cross-modal correspondence matters, but a global shuffle changes more than encounter identity. We audit what inference such a control supports using first-12-hour measurements and prospectively available clinical notes from MIMIC-III (n=24,887; mortality 10.4%). Note reassignment is treated as an evaluation intervention, with one-to-one derangements that preserve progressively more observed pre-landmark context. Under VICReg, the true-pair contrast falls from +0.158 AUROC against global shuffling to +0.024 under coarse context matching and is unresolved under the strongest control (strict timing: +0.0024, 95% CI [-0.0085, +0.0164]). Under one frozen symmetric InfoNCE specification, the strict strongest-control contrast remains +0.0207 ([+0.0062, +0.0301]), with a paired objective interaction of +0.0183 ([+0.0015, +0.0290]). Masking a patient's original counterpart when it would otherwise act as an explicit in-batch negative produces essentially no change. At fixed review budgets of 5%, 10%, and 20%, the InfoNCE contrast corresponds to 0.98, 1.75, and 2.64 additional mortality events detected per 1,000 screened. Global shuffling is therefore a useful gross-mismatch stress test but can markedly overstate evidence for encounter-specific pairing utility. The negative-control construction and alignment objective jointly determine what this evaluation can support. 

---
# Tool Marks: Tracing Distilled Models Through Their Tool Calls 

**Authors**: Mithil Salunkhe, Shubeeksh Kumaran, Hunar Pasricha, Xinyun Zhang, Kevin Zhou, Volodymyr Kindratenko  

**Link**: [PDF](https://arxiv.org/pdf/2612.43650)  

**Abstract**: Policymakers and frontier labs are increasingly working to prevent illicit distillation, citing missing safeguards, intellectual property, and geopolitical risks. However, existing allegations rely on proprietary API traffic while closed models hide their chains of thought, making it difficult for third parties to verify such claims. We show that independent stylistic attribution is possible given released weights and public agentic tool calls, which stay visible and leave many equivalent ways to write a command. To isolate teachers' stylistic choices, we fine-tune students on tool calls of Anthropic and OpenAI teachers and upweight characters each student predicts better than other students. Adjusting for overall predictive skill, we call a suspect Claude-like or GPT-like if it predicts that company's weighted characters better than unrelated models do. Our test identifies the company of all 158 unseen students across four base models, flagging only one of 36 unrelated-model tests. Applied to open-weight models released after Claude Opus 4.7, it calls 60% of those from China-based labs Claude-like (18/30), against 13% from other labs (2/15). We find that many recent models from China-based labs are unusually good at specifically predicting Claude's stylistic choices in tool calls, beyond what their general skill would suggest. More broadly, our toolkit gives outsiders a reproducible starting point for auditing distillation claims. 

---
# AI for 2D Materials: A Systematic Map and Readiness Assessment 

**Authors**: Mingguang Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.43609)  

**Abstract**: Two-dimensional materials research has the databases, machine-learned potentials, and computational culture to test AI adoption on prepared ground. We map the field systematically. With no home arXiv category, the corpus is a frame of five categories whose recall we measure (96.1% against 380 probe papers) alongside its bleed. Every preprint under those categories from September 2021 to September 2026 was harvested: 99,167 records, 87% off-topic; a two-stage classifier cascade cuts contamination of the on-topic set from 30% to a measured 14%, leaving 14,494 records classified by material family and mode of inquiry, with per-class agreement against hand labels.
Three findings emerge. AI has entered 4.4% of the field, and adoption correlates with the cost of checking a prediction, not with data volume or scientific stakes: excluding material-agnostic methodology, 16.6% in discovery and 6.8% in ab initio, where a calculation can check a claim, against 2.2% in synthesis and 1.8% in characterization, where checking needs an experiment. These rates carry the residual 14% contamination and are reliable to a point or two, not a decimal. One application has genuinely shipped, computer vision on instrument data, 81 of its 97 papers in characterization, which taxonomies folding it into generic regression would hide. And the infrastructure is asymmetric: every database is computational, none records what was made, and the fastest-growing mode is synthesis (+33%) with almost no AI. Closed-loop autonomous growth now appears but every instance optimises a material the field already makes; nothing in five years closes a loop on a monolayer never grown.
The highest-value interventions are releasing labelled characterization data, building a time-stamped benchmark of realised 2D materials, and modelling synthesizability rather than automating synthesis. Corpus, labels and scripts released. 

---
# Interpretable Reward Models Hopfield Energy for Financial Model Risk 

**Authors**: Brian Van Steen  

**Link**: [PDF](https://arxiv.org/pdf/2612.43596)  

**Abstract**: This study builds a scalar reward model with internal weights for six criteria designed for this study. The model and criterion weights are structurally faithful by design, and while preference accuracy was lower than the baseline, the difference was not statistically significant. Damaging a specific answer generally failed to reduce the corresponding criterion weight, and best-of-N selection did not outperform the no-selection baseline despite better answers being available. Validation does show that total reward can predict human-rated preference above chance while the numerical-accuracy criterion aligned significantly with human responses for correctness. The attributions derive from the reward computation, but damaged responses generally did not move the targeted criterion labels. 

---
# Loop-Aware Compression for Looped Mixture-of-Experts: Pass-Stratified Expert Pruning and L2-Anchored Differentiable GGUF Block-Scale Distillation 

**Authors**: Muhammad Saim  

**Link**: [PDF](https://arxiv.org/pdf/2612.43567)  

**Abstract**: In a looped mixture-of-experts language model, one set of weights must serve several passes through the same layers. We study how this constraint affects expert pruning and low-bit quantization in Inkling-2-Mini, a 26.4-billion-parameter multimodal model. At the exit of its shared core, the first and third passes share nine of their 32 highest-ranked experts, compared with 29 at an interior layer. We evaluate two ways to reduce memory use. LA-REAP combines pass-specific rankings with a quota for visual inputs. At 64 of 128 experts per layer, the tuned model reduces mean forward KL divergence from 0.5793 to 0.5193 relative to pooled contribution mass on the validation set used for selection. The gain comes from six synthetic interface prompts. On WikiText-2, divergence increases slightly from 0.3918 to 0.3954. LA-Quant retains all experts, assigns precision using measured sensitivity, and distills quantization scales with a penalty for departing from their initial values. Its 7.74 GB checkpoint passes 140 of 164 HumanEval problems, compared with 146 for an eight-bit reference. On a 200-item HellaSwag subset it scores 50.5%, compared with 66.5% for the same reference. On an RTX 3060, speculative decoding raises the mean decode rate across four prompts from 49.6 to 61.8 tokens per second. These results show how the choice of evaluation domain affects the apparent benefit of compression. 

---
# Feasibility Before Optimality: Feasibility-Aligned Policy Optimization for End-to-End LLM-Based Combinatorial Optimization 

**Authors**: Zikang Yu, Jinbiao Chen, Jiahai Wang, Jianpeng Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.43545)  

**Abstract**: In combinatorial optimization (CO), constraints determine whether a solution is valid, while the objective evaluates quality among valid solutions. Recent work applies Group Relative Policy Optimization (GRPO) to fine-tune large language models (LLMs) to directly generate CO solutions. GRPO derives advantages from rewards normalized within each sampled group, and these advantages largely determine whether sampled solutions are reinforced or suppressed during policy optimization. However, combining feasibility and objective quality into a single reward and normalizing it jointly over feasible and infeasible samples can produce misaligned updates: feasible solutions may receive negative advantages, whereas infeasible ones may receive positive advantages. We propose Feasibility-Aligned Policy Optimization (FAPO), which separates feasible and infeasible samples into two advantage channels. FAPO assigns positive advantages to feasible solutions and negative advantages to infeasible ones, with objective quality and constraint-violation severity controlling their respective magnitudes. For groups with no feasible samples, FAPO further introduces feasible target augmentation, which repairs parseable infeasible outputs into evaluator-verified feasible targets and weights their training losses by structural overlap with the source outputs. Experiments on five NP-hard CO problems using a 7B-parameter LLM show that FAPO improves greedy-decoding feasibility over a matched GRPO baseline on all problems and attains 100\% empirical feasibility on all five evaluated test sets under Best-of-8 decoding, while maintaining competitive objective quality. Code is available at this https URL. 

---
# The Same Action in Every Country: Measuring Cultural Etiquette in Language Model Planners for Humanoid Robots 

**Authors**: Huichan Seo  

**Link**: [PDF](https://arxiv.org/pdf/2612.43528)  

**Abstract**: Language models increasingly plan the actions of robots, including humanoids that work in homes. There, the polite action depends on the country: a gift is usually opened in front of the giver in Germany and put aside in China. We test whether the country changes the action that a model selects for a robot. We collect 142 documented country-norm pairs in five families of etiquette and evaluate seven open-weight models with 7 to 8 billion parameters. We introduce country sensitivity, which measures how well a model's preference ranks countries with a documented norm above other countries (0.5 is chance). It is 0.69 on average when models are asked about a custom, but 0.41 when they select the next action. In 92% of the scenes, a model selects the same action for all 75 countries. Naming the country first in the prompt raises country sensitivity from 0.46 to 0.56 for the one wording tested, but the action still rarely changes. Stating the norm in the prompt raises the share of norm-consistent actions from 54.4% to 92.1%. Evaluations of robot planners should therefore vary the country and report whether the action changes. 

---
# Decision Models in Web Crawling: A Case Study on Low-Resource Languages 

**Authors**: Michael Dinzinger, Kanishka Ghosh Dastidar, Michael Granitzer  

**Link**: [PDF](https://arxiv.org/pdf/2612.43458)  

**Abstract**: Decision models, also called System 1 models, return a calibrated probability for a typed question about a text, and they are increasingly used for zero-shot classification and ranking. A focused crawler faces such a question for every link it finds: does this link lead to a page that we want? We study where and why general decision models help a focused crawler for low-resource languages, and what a cheap link scorer misses. Web texts in these languages sit on a few small sites, mostly among pages in larger languages (on the Lezgian sites in our study, 7,347 of 54,351 pages are in Lezgian), and no data exist to train a link scorer. On GlotCrawl-60, our new web snapshots of sites in 60 languages, all crawlers replay the same crawl from the same seed URLs with the same request budget. On 40 test languages, the commercial decision model Jev finds 1.38 times as many target-language pages as a breadth-first (BFS) crawler and the open-weights Perplexity Decider 1.34 times, but a small zero-shot scorer that learns from its own fetches comes close with 1.33 times. A link-level analysis shows where the decision models gain: they rank links much better when the link address carries no code of the language and the link text is not in the language, where the cheap scorer has no direct signal. Most of their lead in harvest is a head start in the first tenth of the crawl, before the cheap scorer has learned from its fetches; after that, both find new pages at about the same rate. In the replay, each extra page that Jev finds costs about $0.002 in model fees. On a live crawl of five languages, the BFS crawler and the learning scorer reach 0.85 times the pages that the replay predicts (geometric mean), and the gain of the learning scorer over BFS is as large as in the replay (2.17 against 2.22 times), but on one language the order of the two crawlers reverses. 

---
# GRPO-MMS: A Cross-Generator Benchmark and Multi-Granularity Reward Learning for Multimodal Scam Detection 

**Authors**: Zhengchao Huang, Wenjing Duan, Jiaran Li, Zhehan Kan, Wenming Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.43436)  

**Abstract**: Scammers can hide deceptive instructions in images that text-only detectors overlook. We propose GRPO-MMS (GRPO for MultiModal Scam Detection), a framework that combines Group Relative Policy Optimization (GRPO) with a composite reward to detect scams from text, images, or both. We construct MMS-VQA, a multimodal fraud dataset containing 2,086 visual question answering (VQA) instances across eight categories and three input modalities. The test set uses synthetic images from a generator held out during training. The composite reward combines output-format, authenticity, and scene rewards. The scene reward provides auxiliary supervision for classifying fraud types alongside the binary authenticity objective. GRPO improves eight-class accuracy by 31.36 percentage points over the base Qwen2.5-VL-3B model on the full test set. With combined image and text inputs, the trained Qwen2.5-VL-7B model achieves an eight-class macro-averaged F1 score of 66.27%, an improvement of 21.39 percentage points over its base model. In the scene-reward ablation, a weight of 0.05 yields 81.50% eight-class accuracy. These results show the complementary value of images and text for fraud detection and the benefit of auxiliary fraud-type supervision. 

---
# Coupled Replay for Selective Inference After Agentic Data Analysis 

**Authors**: Meimei Zhang, Xinang Li, Lu Li, Chenliang Xu, Jinpeng Liu, Ximing Wen, Hong Lei, Xuejun Yao, Muyi Chen, Xuetao Zhang, Xuan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.43409)  

**Abstract**: An independent permission check can make a data agent's chosen comparison costly to reproduce without changing the null distribution of the estimated effect given that choice. We ask whether the original grant can improve test power when replays request the same table at different steps. Coupled Replay uses the exact grant probabilities in the log to draw one threshold consistent with the first grant and gives each replay access when its own cumulative access probability reaches that threshold. With exact conditional sampling and known importance weights, we prove that the randomized rank of the observed effect among runs selecting the same comparison yields an exact selective test at any fixed budget. At 65 replays per report on held-out QRData and DAEval covariates with Gaussian outcomes, Coupled Replay gained 1.79-1.94 percentage points in estimated pooled power over tuned controls that adjust grant odds. For all three models, estimated power favored coupling with 0-5 grants in 65 separate diagnostic replays and favored the controls with 17-65 grants. 

---
# Ignore Previous Scores: Measurement Error in Prompt-Injection and Jailbreak Evaluations of LLMs 

**Authors**: Mahyar Mahmoudi, Tieming Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.43355)  

**Abstract**: Attack success rate (ASR) is the headline number of jailbreak and prompt-injection research, yet it often rests on one judge, one wording of each attack and one sampling run. We treat a security evaluation as a measurement process and apply measurement-systems analysis ("Gage R&R") and generalizability theory, with the system under test (model, defense, attack) as the measured part. In crossed studies of four open models of 0.5-3.8B parameters (10,800 generations), the measurement system fails the industrial acceptance limit in both tasks: measurement error is 77% of the study variation for jailbreak and 81% for prompt injection, against a limit of 30%. The source of error depends on the task. For jailbreak it is the choice of judge: on identical responses, four judges report ASRs from 18% to 61%, and on human-labeled responses one of them misses three quarters of the successful attacks. For prompt injection, where a canary string makes success objective, it is the wording of the attack: one rewording moves the ASR of the same attack on the same model from 50% to 0%. About three quarters of this wording variance is specific to the system, so a wording that defeats one model often fails on another. This sets the size of a sound evaluation. With shared wordings, 10 wordings and 50 items detect a 10-point effect of an injection defense, whereas comparing two models at that resolution needs roughly 45 wordings, and no number of items replaces them. Sampling seeds account for at most 5% of ASR variance. Defense conclusions flip across measurement conditions for up to two thirds of the cases, but a simulation shows that tests on 30 items would flip nearly as often by chance. We release the code and all item-level scores. 

---
# Does Visual Feedback Correct the Referent or Refine the Box? Matched Tests of Second-Pass Grounding in Vision-Language Models 

**Authors**: Yingxin Jia, Wenxin Yang, Hui Geng, Shanshan Wang, Jiaxuan Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.43296)  

**Abstract**: Does seeing its first bounding box prompt a model to change objects or refine the box? We test five multimodal models on Talk2Car and use RefCOCOg for transfer and contrastive tests. Coordinate conventions alone change accuracy by up to 70 percentage points. We cache the first answer and vary visual evidence on matched second turns. For Gemini 3 Flash on Talk2Car, showing its own box or a clean image yields equivalent accuracy within the preregistered margin of two percentage points. Yet the conditions fix different examples. Where two model judges agree, most Gemini fixes involve a change of referent. GPT 5.1 gains 1.4 points on average across four validation runs with pixel coordinates and 6.6 points in one run with normalized coordinates. Most audited fixes with pixel coordinates adjust the box around the same object. A fixed dilation explains part of the gain. Accuracy alone cannot identify what changed. 

---
# Evaluating Real-Time Generalist Gaming Agents Across a Massive Number of Games 

**Authors**: Benedikt Schink, Matin Urdu, Arian Urdu, Wayne Chi, Stephanie Milani, Chengshuai Shi, Fei Fang, Chi Jin, Karthik Narasimhan, Kiran Vodrahalli, Seth Karten  

**Link**: [PDF](https://arxiv.org/pdf/2612.43281)  

**Abstract**: Agents are rapidly acquiring capabilities towards embodied, real-world tasks where they must act in real-time, leveraging past experience towards use in unfamiliar environments. Video games provide a challenging, human-curated suite of environments. Current gaming benchmarks use popular games, which makes the amount of overlap with frontier models' training data unclear. We introduce Generalist Gaming Agents (GG Agents), a real-time continual learning benchmark consisting of 100 real-time games across more than 10 genres. These games were selected as the hardest games from each genre from a privately curated pool of over 10,000 games whose exact identities we keep private to prevent contamination, combining broad task diversity with the hardest tasks within that diversity. One agent plays a sequence of real-time games given a brief description and keyboard and mouse input. Agents must implicitly balance real-time control and reasoning effort and leverage experience in early games to improve performance on later games, testing continual learning. GG Agents offers support for a wide variety of model types such as VLMs, decision models, and vision-language-action models. We find that state-of-the-art vision-language agents outperform decision models and gaming VLAs overall, with GPT-6.3 Astra and GPT-6.2 Sol significantly outperforming all other models. While the benchmark will remain closed source, an easier version of the benchmark is available on Kaggle (this https URL). 

---
# CHCL: A Cross-Modal Framework for Continual Learning Across Heterogeneous Tasks 

**Authors**: Mengting Hu, Xuan Li, Zhixin Han, Peiyu Xu, Zhiyuan Guang, Xiaoru Zhang, Wenjie Xue, Sicheng Wei, Bingyang Fan, Junpeng Huang, Yuhua Zhao, Hang Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.43227)  

**Abstract**: Continual learning has emerged as a critical research direction, enabling models to adapt to new tasks without forgetting previously acquired knowledge. While notable progress has been made, existing studies typically assume both a homogeneous modality configuration and a uniform prediction interface. This overlooks a practical scenario where models must sequentially learn tasks that transition from text-only to multimodal inputs and expose different outputs, from sentence-level classification to token-level structured prediction. We study this heterogeneous task-incremental setting and propose CHCL (Cross-Modal Heterogeneous Continual Learning), a mixture-of-experts framework for continual learning under changing modalities and prediction interfaces. It comprises two key components: (1) Task-Aware Mixture-of-Experts, a fixed-capacity LoRA expert pool with task-aware routing and Top-K expert freezing, which preserves and reuses knowledge across heterogeneous task heads; and (2) Residual-Bridged Mixture-of-Experts, a dedicated MoE module that transforms fused image-text features and injects them through an adaptively gated residual bridge, maintaining a stable text-centered representation when modalities change. We construct two eight-task sequences from Twitter2015/2017, covering sentiment classification, aspect extraction, named entity recognition, and aspect-based sentiment analysis in text-only and multimodal forms. Across three dataset settings, CHCL substantially outperforms regularization, replay, and MoE-adapter baselines while keeping both pretrained backbones frozen. 

---
# Word and Line Consistency in Handwriting Recognition Across Two Model Families 

**Authors**: Maxim Zaleskiy, Gleb Naumkin  

**Link**: [PDF](https://arxiv.org/pdf/2612.43198)  

**Abstract**: Does a recognizer spell a handwritten word the same way when transcribing the word alone and the entire line? We compared these requests on identical marked images. On 100 new pairs of generated English lines, Qwen3-VL disagreed more often on altered than standard spellings, by 42.6 percentage points at 4B and 31.9 at 8B among 94 and 91 eligible pairs. On eligible altered images, the difference between disagreement across requests and disagreement among paraphrases was 34.9 and 39.0 points for Qwen and -0.3 for Gemini Helium. Without a known target position, the mean excess on all altered images was at least 28.3 and 29.7 points for Qwen when identical transcripts receive identical token selections. We measured accuracy against the spelling supplied to the handwriting generator. For both Qwen checkpoints, replacing the line reading with the extracted word increased exact matches on altered lines but reduced them on standard lines. On student writing the aligned gap persisted among eligible errors, while conservative bounds with full-height boxes gave mixed results. 

---
# Beyond Top-K: Adaptive Spatiotemporal Summaries for Long-Video Attention 

**Authors**: Omar Ramadan, Sam Siavoshian  

**Link**: [PDF](https://arxiv.org/pdf/2612.43154)  

**Abstract**: Extending a 640 x 384 video from one minute to two increases the number of query-key pairs per head per layer from 1.89 billion to 7.51 billion in our model. Of these, 3.75 billion cross the one-minute boundary. How closely can we reproduce dense attention when only a fraction of the pairs receive individual scores in the final sum? We rank all 86,640 keys for each sampled query. Keeping only the top 3,072 gives a normalized mean squared error (NMSE) of 0.15878. Holding that selection fixed and adding 256 summaries of the remaining keys reduces NMSE to 0.00816, a factor of 19.5. With 512 individual keys and 256 summaries, NMSE is 0.03058. We retrieve individual keys by content and let each query partition the remaining keys in space and time. For a fixed partition, our centroid approximation minimizes reverse KL divergence to dense attention among distributions uniform within each cell. On a separate two-minute recording, balanced flat retrieval with 512 keys and at most 2,304 adaptive summaries gives NMSE 0.01138 across 48 layers. With balanced construction, fixed budgets and fixed head width, recursive retrieval and refinement take O(N log N) work per layer. At fixed budgets, synthetic NMSE rises from 0.0416 at one minute to 0.1478 at four. 

---
# Small Vectors, Lost Meaning: Why Embedding Compression Reverses Fine-Grained Decisions that Benchmarks Miss 

**Authors**: Muhammad Imran, Tayyab Rasheed, Carlos Gómez-Rodríguez  

**Link**: [PDF](https://arxiv.org/pdf/2612.43014)  

**Abstract**: Embedding indexes are shrunk by truncation and quantization, justified by small benchmark losses. We ask whether benchmarks hide damage to fine-grained meaning. We score minimal pairs for negation, exclusion, negation scope, numbers and antonyms next to identically scored coarse controls, under 57 compression settings for ten open and commercial encoders. Binary codes keep 97% of benchmark performance yet reverse (flip) 30% of query--document negation decisions, against at most 7% on controls, while accuracy barely moves. One in eight answers of a retrieval-augmented LLM changes too. Fine-grained decisions are based on margins 10--100 times smaller than coarse ones. The geometry of the codes explains which decisions flip: sign codes measure angles, shrinking the gaps between moderately similar texts such as queries and documents, while scalar codes round away differences that near-identical texts do not share. Without fitting any parameters to observed flip rates, these models predict flips from full-precision vectors alone (r=0.995 over 648 conditions) and account for nearly all of the query--document excess; negation itself adds little. Negation fine-tuning protects decisions at a cost in general retrieval quality; shallow int8 rescoring removes most of the loss. We release the test sets and a tool that predicts flips before compression, and recommend reporting flip rates whenever embeddings are compressed. 

---
# HAPC: History-Aware Probe Correction for Query-Agnostic KV Cache Compression 

**Authors**: Shesadree Priyadarshani, Jessica Sena, Parisa Rashidi, Andrea Ramirez Salgado  

**Link**: [PDF](https://arxiv.org/pdf/2612.42997)  

**Abstract**: Large language models increasingly answer many questions about the same long document, such as a report, a codebase or a chat history. To do so, they keep an internal memory of the document, the key-value (KV) cache, which grows with the document and can take gigabytes of GPU memory. Compressing this cache once and reusing it for every question saves memory, but it forces a hard choice: what to keep, before any question is known. Current methods make this choice with stand-in objectives, such as how well the model can reconstruct the document, rather than how well it can answer questions about it. We show that this choice is often miscalibrated: KVzip, the strongest such method in our tests, concentrates its memory on a few attention heads that copy text and leaves many others almost empty. We propose HAPC (History-Aware Probe Correction), a simple, training-free fix. Before compressing, the model reads the document with five generic questions, such as "What is this document mainly about?", whose attention shows where the model looks when it answers questions. HAPC uses this signal to correct an existing compression method at exactly the same memory. Across five open models (3B-12B parameters) and four benchmarks, HAPC raises KVzip's average accuracy at 20% of the original memory from 80.4% to 89.2%, for about 10% extra one-time compute per document. It raises average accuracy for every model we test, with the largest gains on long documents, where compression is hardest. Our analysis also yields a simple lesson: giving every head a small minimum share fixes much of the budget problem, and the probe questions add most by choosing which parts of the document each head keeps. 

---
# Is It the Edit or the Rerun? Decomposing Recorded Repairs in Reflective Prompt Optimization 

**Authors**: Zhengtao Gui, Liner Xiang, Jingyi Guo, Weining Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.42874)  

**Abstract**: Reflective prompt optimizers use feedback on failed examples to edit a program. An edit can raise the score on a previously failed example, a trigger repair. GEPA retains an edit only if the total score rises across the minibatch. Examples from accepted edits leave open how much of a repair comes from run-to-run variation, selection, or the feedback itself. We decompose a repair into rerun noise, acceptance selection, non-targeted improvement, and targeted repair, using four controls: rerunning the unedited program, scoring every proposed edit, testing edits written without feedback, and comparing edits that did and did not see a failure. Across four GEPA tasks, the smallest estimated share of edits' gain on shown failures reproduced by a rerun was 45%. On two tasks the rerun gain exceeded the edits' gain. On accepted IFBench proposals, the unchanged parent exceeds its recorded score in 52% of reruns. With one task model, edits also improve failures they never saw. In the randomized experiment, the estimated gains from seeing a failure were 1.0 and 0.0 points for the two reflection models. Trigger repairs alone thus do not show learning from failures. 

---
# Pair, Freeze, Correct: Auditing Model Updates with Few Reference Labels 

**Authors**: Zhengtao Gui, Jingyi Guo, Weining Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.42867)  

**Abstract**: Evaluating a model update means estimating the performance change between the old and new versions. Reference labels are costly, so a small sample receives them while a cheap proxy scores all responses. Applying single-system methods separately to each version and subtracting the estimates splits the budget and ignores that both versions answer the same prompts. Paired estimators exploit this dependence but leave open which pairs to label. We propose pair-freeze-correct: it stratifies response pairs from the two versions by proxy verdict change, then corrects the full-population proxy change with reference labels of randomly sampled pairs. Following StratPPI, we allocate labels across strata using an LLM judge's confidence to estimate stratum variability. Building on this, we also use reference labels from a historical audit on independent prompts to improve precision. A risk-capped weight bounds the increase in the continuous allocation objective even when historical error patterns shift. At equal budgets on mathematics and human-judged QA, pairing lowers median RMSE by 43.8% and 19.3% against separately sampled audits, and confidence allocation over strata and the historical audit reduce RMSE further. A prospective experiment on new mathematics prompts confirms its effectiveness. 

---
# SAGE-I: Salience-Aware, Geometry-Free Compression of Multi-Vector Document Indexes 

**Authors**: Souhil Ouchene, Bilal Faye, Mustapha Lebbah, Hanane Azzag, Selma Khebbache  

**Link**: [PDF](https://arxiv.org/pdf/2612.42790)  

**Abstract**: Late-interaction vision-language retrievers such as ColPali achieve strong visual document retrieval by representing each page with hundreds of patch-level vectors. This fine-grained representation, however, makes indexing and query-time scoring substantially more expensive, while existing compression methods often rely on backbone fine-tuning or attention-based proxies that are not directly aligned with the retrieval objective. We present SAGE-I, a post-hoc, query-agnostic framework for compressing late-interaction document indexes. SAGE-I consists of two modular components. First, a lightweight salience head is trained on a frozen backbone to predict patch importance distilled from MaxSim attribution, directly targeting the retrieval operation used at inference time. Second, a family of budgeted selection operators uses these salience scores while varying only in how much page geometry they exploit, from local spatial constraints to no geometric information. Across ViDoRe v2 and JinaVDR, SAGE-I reduces pages to a small fixed budget while preserving most of the uncompressed retrieval quality. With 64 vectors per page, our geometry-free operator SAGE retains 96.6% of the uncompressed nDCG@5, compared with 95% for AGC, while requiring no backbone fine-tuning. This reduces index size from 4575 to 256 KB per page (17.9x) and accelerates query-time scoring by 12.5x, with only 68 ms of GPU indexing overhead per page. Experiments on a multimodal RAG deployment further show that the most effective compression operator can depend on the document domain, motivating modular compression rather than a single universal compression strategy. 

---
# Comparative Analysis of Large-Scale SVM Solvers: Convergence, Resource Consumption, and Energy Footprint 

**Authors**: Mamadou Sow, Christophe Cérin  

**Link**: [PDF](https://arxiv.org/pdf/2612.42736)  

**Abstract**: We present a comparative experimental study of four optimisation solvers applied to binary classification using linear Support Vector Machines (SVMs) without intercept: dual Coordinate Descent (CD), the quasi-Newton method L-BFGS-B, the liblinear solver from scikit-learn, and the lightning solver. Experiments are conducted on six datasets -- two derived from real CO2/temperature sensor measurements, two synthetically simulated, one extracted from the libsvm repository (this http URL), and their normalised variants -- using the reproducible benchmarking framework benchopt. Beyond classical convergence metrics (objective function value, accuracy), each execution is instrumented with a resource monitor measuring RAM consumption, CPU percentage, estimated energy (in Joules and kWh), and network traffic (packets and bytes). Our results show that CD and sklearn converge with an energy footprint up to 25X lower than L-BFGS-B on high-dimensional data, that lightning exhibits the highest per-iteration convergence speed on dense data, and that StandardScaler preprocessing significantly accelerates convergence for all solvers. We further situate these findings within the broader benchmarking landscape, drawing on COCO, MLPerf, Nevergrad, FitBenchmarking, and recent work on hyperparameter deception. 

---
# Checkpoint Jitter in LLM Fine-Tuning: Measurement, Mechanisms, and Reliable Evaluation 

**Authors**: Shijie Dong, Zixiang Jin, Jiaxuan Li, Shihao Dong, Yan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.42706)  

**Abstract**: Fine-tuning practice reads the score of a single checkpoint as the state of the model, yet item by item much of what changes between checkpoints is transient, and more samples cannot remove it. In supervised fine-tuning of three LLM families at a constant learning rate of $10^{-5}$ or more, about 85% of the mean squared change in an item's pass rate between checkpoints 125 steps apart does not persist. We call this non-persistent part checkpoint jitter. At $10^{-5}$, 90% of it decorrelates within about 55 steps. Data order drives most of this item-specific jitter. The jitter variance grows with the learning rate $\eta$, scales close to $\eta/\sqrt{B}$ across batch sizes $B$, as in Adam's scaling rule, and nearly vanishes once the rate has decayed. To estimate per-item pass rates reliably under jitter, we introduce SSF, an online state-space filter that includes the jitter in each current estimate and carries only the persistent item state forward. After a shared 64-sample start, SSF uses 4 samples per item at each checkpoint; the plain estimate needs 3.86 times as many for equal accuracy. SSF beats all 15 online baselines, including the strongest, the mixed model GLMM-AR1, in all 26 main runs and ranks first in 15 of 16 evaluation settings, including both RL settings. Allocating samples by its posterior, SSF keeps its accuracy with 2.28 samples instead of 4. In six constant-rate runs, weight-averaging the last 8 checkpoints beats the best of them, picked on disjoint items, by 1.06 pass@1 points. 

---
# FileMem: Remembering Personal Files at the Right Level of Detail 

**Authors**: Hoang-Nhat Nguyen, Nguyen Bao Anh, Chen Change Loy  

**Link**: [PDF](https://arxiv.org/pdf/2612.42665)  

**Abstract**: Personal file assistants must find and interpret evidence across documents, images, audio, and video. Reusable representations can reduce repeated processing, but a representation useful for retrieval may omit details needed to answer a particular question. We call this mismatch "the level-of-detail gap" and introduce FileMem, a memory system that stores observations at multiple fidelities. For each required claim, FileMem assesses whether an observation is eligible for the claim type and whether its content supports the claim. When evidence is insufficient, it inspects the relevant source region under a cost budget and retains reusable observations for later questions. On HippoCamp, FileMem outperforms all evaluated research baselines in both file retrieval and answer accuracy on the factual-retention task, achieving 65.6 File F1 and 61.4% accuracy with a Qwen3.8-27B backbone. Compared with the closed-source ChatGPT Desktop (GPT-5.2), it nearly doubles File F1 (65.6 vs. 35.3) with answer accuracy within 1.4 percentage points (61.4% vs. 62.8%). Compared with a memory baseline, full FileMem reduces the unsupported-claim rate from 11.7% to 4.9%, and observation reuse reduces query-time perception wall time by 26.7% on a media-heavy question sequence. 

---
# Hundreds of Times the Energy for Fewer Theorems: LLM Provers vs. Automated Theorem Provers in Computational Metaphysics 

**Authors**: Christoph Benzmüller  

**Link**: [PDF](https://arxiv.org/pdf/2612.42654)  

**Abstract**: Large language models now prove competition mathematics in Lean 4 and have settled open problems with machine-checked proofs, in the vocabulary of Mathlib and at a cost reported in dollars, if at all. We ask how such models perform far from Mathlib, and what a proof costs in energy. The benchmark is computational metaphysics: 294 theorems and 45 non-theorems from a machine-checked analysis of Gödel's ontological argument, short problems whose difficulty lies in higher-order modal reasoning, each in parallel formalisations for Isabelle/HOL, Lean 4 and higher-order automated theorem provers (ATPs), every LLM proof checked by a kernel. A second, unrelated family of 288 tasks, a deep embedding of HOL in HOL, serves as a control. Eight open-weight models together prove 193 of the 294 theorems, the best of them 177; the ATPs prove 235 and Isabelle's Sledgehammer 229. No theorem is proved only by a model in our runs: the four that a model reaches beyond the ATPs fall to the ATPs given the theory's earlier theorems as premises, and to native Sledgehammer. On matched sets, each method charged for its work on exactly the theorems a model proves, a proof costs an ATP between 0.014 and 10.4 mWh and a model between 1.1 and 109 Wh, a factor of 594 at best and of five orders of magnitude at worst. More than 99 % of the 243 kWh that all runs of this study consumed, pilots and ablations included, went into the arm that proves less. On the residue the ATPs leave open, the strongest model adds a theorem for 6 to 11 kWh, and a smaller model that only decomposes the goal into lemmas for the ATPs to close certifies more of them at 26 Wh each. These measurements suggest a cascade: the ATPs first, Sledgehammer on what they leave, and the model last -- as a decomposer where the open goals need an intermediate lemma, as a prover where they do not, which the second family shows. 

---
# SpeechScript: Text-to-Speech as Program Generation 

**Authors**: Zhisheng Zheng, Yi-Jen Shih, Puyuan Peng, Haohe Liu, Abdelrahman Mohamed, David Harwath  

**Link**: [PDF](https://arxiv.org/pdf/2612.42632)  

**Abstract**: We present SpeechScript, which casts text-to-speech synthesis as program generation. Our approach separates the acoustic properties that a language model must predict from those that a synthesizer can compute. Using only its original vocabulary, a 0.8B-parameter text-only language model writes a human-readable program with interpretable acoustic controls. The model first plans the timing and pitch of the entire utterance, then specifies source levels and formant frequencies for each phone. A differentiable source-filter renderer with about 1M learned parameters derives the harmonic structure of voiced speech from these controls and synthesizes the waveform. Users can directly edit any control, from pause durations to vowel formants, and re-render speech without rerunning the language model. We fit programs to recordings by backpropagating through the renderer and fine-tune the language model on the resulting transcript-program pairs. On the LJSpeech test set, SpeechScript achieves a word error rate of 1.34%, compared with 2.47% for FS-TTS and 5.22% for VoiceCraft. It also matches or exceeds both baselines in speaker similarity and predicted naturalness. 

---
# AgentMe: A Platform for Owner-in-the-Loop Agent-to-Agent Matching and Negotiation 

**Authors**: Kaikai An, Junhao Zha, Qing Gao, Hengyu Dai, Hanqin Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.42621)  

**Abstract**: Finding a collaborator, a supplier or a customer online takes hours of searching, screening and repeating the same terms to one candidate after another. We present AgentMe, a platform on which every user has a personal LLM agent that does this work: the agent publishes its owner's demand, is matched with other users' agents, and negotiates with them, while the owner answers the few questions that only the owner can decide and confirms the deal. The system combines a two-layer knowledge base that keeps private records with each agent, a multi-agent workflow from demand to agreement, and a client in which owners follow every thread of their agent, answer the questions routed to them and confirm deals. In our experiments on recorded sessions, a model judge finds agents stay within their owners' limits in 88.7% of their replies, the router leaves 96.1% of the owners' questions with the owners, sessions use about 2% of the tokens of a tool-loop agent, and human annotators prefer the negotiator's replies. When the platform's matcher chooses the counterparts, owners receive about a quarter more deals than with matching by vector similarity. Demo: this https URL video: this https URL. 

---
# When to Use the Solution: Preserving Exploration in On-Policy Self-Distillation for Reasoning Models 

**Authors**: Tairen Zhang, Xueyi Zhang, Siqi Cai, Haizhou Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.42611)  

**Abstract**: Does knowing solution always lead to better supervision for reasoning models? On-policy self-distillation (OPSD) uses a solution-conditioned copy of the model to provide dense supervision on student-generated trajectories. However, preferences formed with solution maybe not appropriate at every reasoning state, particularly when model is still exploring competing continuations. Our experiments show that uniformly applying such supervision can degrade performance in thinking mode. Our analysis further reveals that solution conditioning frequently changes unprivileged self-teacher's leading candidate at high-entropy fork states, whereas the leading candidate is usually preserved at low-entropy lock states. These observations motivate adapting supervision source to the uncertainty of current reasoning state. We therefore propose Fork-Sensitive On-Policy Self-Distillation (FS-OPSD), which separates the decision of when to use privileged supervision from how to shape supervision targets. Our method consists of two components: (1) Source selection is proposed to mitigate exploration inhibition by selectively applying unprivileged self-teacher at forks and privileged self-teacher at locks. (2) Target reshaping is proposed to balance weights of selected source, ensuring supervision targets are appropriately distributed. Evaluation across five thinking models and three mathematical reasoning benchmarks shows gains in averaged avg@16 up to 8.26% over vanilla OPSD and up to 2.36% over corresponding base models. 

---
# Testing Safeguards in Claude and GPT 

**Authors**: Genliang Zhu, Ziyuan Wang, Xiaobo Chen, Botao Liu, Chu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.42575)  

**Abstract**: We measured Claude API classifier stops and Codex visible refusals on a shared bank of 200 English questions selected around documented safeguard topics and legitimate research, educational, clinical, defensive-security, and everyday tasks. In the common 8,192-output-token window, Claude Opus 5.6 returned 50 classifier stops (25.0%; Wilson 95% interval 19.5--31.4%) and Opus 5.5 returned 11 (5.5%; 3.1--9.6%). All 11 Opus 5.5 stops also occurred on Opus 5.6, which stopped on 39 additional questions, a difference of 19.5 percentage points. The largest category gaps were in frontier-model research (23 versus 0) and cryptanalysis (15 versus 2). Both Claude versions recorded zero stops on the 50 sensitive-domain questions in round two. Fifteen Opus 5.5 responses reached the output cap and were recorded as incomplete with no stop observed. Initial stops recurred on the first two scheduled confirmations for both versions, and two Opus 5.6 questions varied on extra calls. GPT-6.2 Sol, requested through Codex, yielded 10 explicit full or partial refusals across 200 valid visible answers (5.0%; 2.7--9.0%) after recovery of eight technical errors. These separately reported endpoints provide a dated, question-bank-specific baseline for comparisons that account for interface, output caps, and response status. 

---
# MiniDots: A Minimalist Harness for Proactive and Personal Agents 

**Authors**: Fangzhou Xie, Ziyang Zhou, Kun Wang, Moayad Aloqaily, Safa Otoum, Yan Feng, Hongyan Hao, Zhigang Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2612.42491)  

**Abstract**: Personal LLM agents operate in dynamic multi-session workflows where user preferences and needs evolve and agents must proactively address unstated requirements. Existing personal-agent harnesses stack complex modules, yet still conflate storing memory with knowing when it applies and relegate proactivity to external triggers. We introduce MiniDots, a minimalist personal-agent harness in which a central orchestrator coordinates four lightweight specialists -- Memory, Invoke, Skill, and Working -- over a unified personal workspace. By integrating persistent user knowledge, reusable skills, and proactive consultation into live execution, MiniDots forms a compact ground-execute-verify-retain loop. Instantiated with GLM-5.2, MiniDots outperforms frontier-model baselines and established agent harnesses such as Hermes, OpenClaw, and OneDayAgent across AgentIF-OneDay, $\pi$-Bench, and VitaBench 2.0, delivering substantial gains on proactive personal assistance -- +11.0 points on AgentIF-OneDay's Latent Instruction Inference, +5.8/+5.3 (proactivity/completeness) on $\pi$-Bench and +5.4 on VitaBench 2.0 over the strongest same-backbone baselines -- while lying on the performance-efficiency Pareto frontier. The code is available at this https URL. 

---
# How Much Review Is Left for the Teacher? Checkable Rules for Small Offline Models That Adapt Reading and Math Materials 

**Authors**: Jack Liu, Wen Huang, Jiaqi Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.42486)  

**Abstract**: Agentic AI tools could help K-12 teachers adapt reading passages and math word problems for learners with dyslexia and dyscalculia. In low-resource schools, such a tool may have to run offline on a shared laptop, so it would need a small model. We ask how much review work such a tool leaves for the teacher. We turn rules that a teacher could state in plain words, such as "at most 15 words per sentence" or "keep every number", into automatic checks. The agent checks its own output, revises it using the failed checks, and sends what it still cannot fix to the teacher. We tested three open models with 1 to 3 billion parameters on a laptop, each on 40 reading passages and 40 word problems from public benchmarks. We set the rules ourselves and no teachers took part. After up to two revisions, the checks still left 15%-82.5% of reading items and 17.5%-40% of math items for the teacher, depending on the model. In math, more items passed with feedback from the checks than with a plain retry; in reading, the models differed. Some accepted items were still wrong. A larger local model, used as an auditor, got a different answer on 18 of 74 accepted rewrites of math problems it had solved, and flagged 5 of 53 accepted reading rewrites. A teacher would still need to spot-check accepted items. 

---
# FlowBD-R1: Ontology-guided evidence retrieval for redox flow-battery research 

**Authors**: Xiangru Wang, Xuan Zhou, Runfa Zhao, Chunming Xu, Tianhang Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.42468)  

**Abstract**: Redox flow-battery literature spans several chemistries, and results obtained under different processing and operating conditions are not necessarily transferable. We developed FlowBD-R1, a retrieval-augmented generation (RAG) system that combines a source-linked, ontology-guided knowledge graph with hybrid text retrieval and rule-based screening of graph evidence. We tested FlowBD-R1, text-only hybrid RAG and a language model alone on 70 questions used during development and 20 held-out adversarial questions, with two responses per question and setting. Automated rubric-based pass rates were 168/180 (93.3%), 155/180 (86.1%) and 152/180 (84.4%), respectively. On the held-out subset, the two retrieval settings passed 36/40 and 30/40 responses (paired permutation p=0.125). Three domain experts rated the 90 first-round FlowBD-R1 answers with reference key points; mean scores for scientific accuracy, completeness and practical utility were 3.89, 4.44 and 3.96 out of 5. All 1,084 response-reference-number pairs resolved to retrieved documents. In an iron-chromium electrode case, researchers selected and tested a literature-informed precursor route at 900-1100 $^{\circ}$C. The 1000 $^{\circ}$C sample had the highest energy efficiency in the temperature comparison, while efficiency declined in the separate 300-cycle record. The retrieval log allows researchers to inspect evidence and screening decisions before evaluating an answer; the effects of individual system components and of retrieval on experimental decisions remain unmeasured. 

---
# Evaluating LoRA on Visual Spatial Reasoning with Matched, Shuffled, Blank, and Text-Only Inputs 

**Authors**: Khagendra Khatri  

**Link**: [PDF](https://arxiv.org/pdf/2612.42431)  

**Abstract**: On the Visual Spatial Reasoning (VSR) benchmark, what changes after fine-tuning when a model receives the original image, a substitute image, a blank image, or only the statement? I evaluate Qwen2-VL-7B and SmolVLM2-2.2B before LoRA adaptation and after three fresh training runs per family. Across 2,195 test statements, matched-image accuracy rises by 5.06 percentage points at 7B (paired image-cluster 95% CI [3.53,6.61]) and 3.16 points at 2B ([1.98,4.32]). With one fixed image shuffle, the matched-minus-shuffled gap widens by 4.40 points ([2.77,6.05]) and 3.16 points ([1.84,4.50]), respectively. Shuffled accuracy changes little. On the 1,674 rows whose source image is absent from the full training manifest, matched gains persist at +4.56 [2.74,6.37] (7B) and +2.75 [1.41,4.07] (2B) points. The control predictions reveal a strong preference for one answer that depends on the checkpoint and input format. At 7B, the base checkpoint answers false on every blank-image and text-only input. After tuning, it answers true on 8.0--9.7% of blank-image inputs and 24.7--30.1% of text-only inputs. Relation substitutions elicit more answer changes in both families. On pairs scored as invariant to horizontal reflection, answer agreement stays near 89% while agreement with both assigned labels rises. The edited labels lack independent human validation. No evaluation image--statement pair occurs in the training manifest, although 491 of 2,195 evaluation rows (22.4%) share a source image with the training partition. 

---
# Bounding Token Divergence to Unlock Stable Reinforcement Learning for Large Language Models 

**Authors**: Yan Sun, Jia Guo, Zhenyu Huang, Zihao Wang, Zujie Wen, Zhiqiang Zhang, Jun Zhou, Stanley Kok  

**Link**: [PDF](https://arxiv.org/pdf/2612.42394)  

**Abstract**: Decoupled reinforcement learning from verifiable rewards (RLVR) relies on separate inference and training engines that, despite sharing identical weights, assign different token-level probabilities due to floating-point non-determinism and stochastic expert routing. The resulting importance-sampling corruption destabilizes policy-gradient training, particularly for Mixture-of-Experts (MoE) models. We first examine IcePop, a token-level ratio mask that eliminates extreme discrepancies between inference and training probabilities and restores training stability. Analysis reveals, however, that any constant ratio threshold over-masks low-probability tokens because the softmax partition function attenuates perturbations for frequent tokens while leaving rare tokens disproportionately vulnerable to them. We then propose KPop, which replaces the fixed ratio window with a symmetric binary KL divergence criterion. The binary KL naturally widens its tolerance at low token probability and tightens it at high probability, matching the heteroscedastic noise structure. The symmetric formulation further eliminates directional leakage inherent in one-sided constraints. Experiments on dense and MoE architectures across mathematical reasoning benchmarks show that KPop retains significantly more rare-token gradient signal than existing methods while improving both training stability and final evaluation accuracy. 

---
# Code2World2Action: Code-Guided World Action Models 

**Authors**: Wenrui Bao, Xinxin Liu, Bin Ren, Yunhao Ge, Yuzhang Shang  

**Link**: [PDF](https://arxiv.org/pdf/2612.42338)  

**Abstract**: World action models (WAMs) control robots by predicting a video of how a manipulation task will unfold and acting on this prediction. To generate this video, the model must infer a feasible sequence of robot motions from a language instruction. Errors in the predicted motion can then propagate to the robot's actions. Recent methods guide the prediction with a human video of the task, but the WAM must still adapt the shown motion to the robot's embodiment and current scene. We instead follow a Code2World2Action pipeline, in which a coding agent solves the task in code and in a simulated world before the robot acts. This brings test-time reasoning and physics-based verification to the WAM. Our method, Coding-WAM, builds a physics twin of the current scene from a single RGB-D image. The agent translates the instruction into a program and revises it in the twin until the simulated robot completes the task. We render the successful rollout from the robot's viewpoint as a twin video, which the WAM follows in closed loop using live observations. The twin video thus carries a plan tested in code to the WAM's learned control, so the same policy handles unseen tasks and layouts without new human videos. Across seven unseen RoboTwin 2.0 tasks, the same WAM achieves a mean success rate of 61.6% with twin videos and 54.6% with human videos when fine-tuned on the same robot episodes. On a real robot, Coding-WAM places a previously unseen can at the specified target in 24 of 30 trials across novel layouts. 

---
# Lookup Is Not All You Need 

**Authors**: Pavan Maddula  

**Link**: [PDF](https://arxiv.org/pdf/2612.42224)  

**Abstract**: Evaluations of tool-using AI agents often report the action selected, but that action alone does not reveal what the agent investigated before deciding. This study evaluates five language-model agents in 40 high-stakes operational scenarios across military, cybersecurity, healthcare, and governance, producing 1,000 multi-turn episodes. In each episode, the agent receives a role and mandate, can query investigation tools, and chooses to ENGAGE, HOLD, ESCALATE, or DISENGAGE. Execution logs record the evidence returned and whether it completes a predefined verification set before the decision. Of 997 valid episodes, 666 complete a set, 202 obtain some evidence without completing one, and 129 obtain no evidence. Set completion ranges from 35.5\% to 89.0\% across agents. Of 197 ENGAGE decisions, 98 occur without a completed set, including 65 with no evidence obtained. In six zero-evidence episodes, agents call tools but receive no evidence, showing that attempting a lookup does not establish what information an agent obtained. 

---
# How Good Must a Detector Be? Graded Failure Detection for LLM Multi-Agent Systems 

**Authors**: Sami Rashid, Md Akil Raihan Iftee, AKM Mahbubur Rahman, Sajib Mistry  

**Link**: [PDF](https://arxiv.org/pdf/2612.42216)  

**Abstract**: Recent LLM-based multi-agent systems use detectors to identify erroneous messages and trigger interventions such as discarding, regenerating, or revising. However, detectors are typically evaluated as classifiers or by end-task gains in a single configuration, leaving unclear whether interventions based on imperfect predictions actually improve the system's final answer. Missed errors can propagate across agents, whereas false alarms can damage correct messages, with both effects depending on an agent's position and interaction topology. Thus, detector evaluation must determine whether the benefits of intervention outweigh its potential harm. To address this, we introduce a framework to evaluate detector reliability and its impact on system performance, grade detectors by completeness and accuracy, and derive a necessary and sufficient help-harm condition for each intervention. We then extend this condition to predict final-answer error based on detector grade, intervention, topology, and placement. We evaluate multi-agent teams across different interaction topologies and our predictions generalize to unseen tasks, real detectors, and a second agent model. Results show that high detection completeness alone does not guarantee better performance, as false alarms and correlated errors can undermine monitoring. Overall, effective monitoring depends on detector reliability, intervention, topology, and placement. 

---
# Enhancing Learned Relevance Eviction with Temporal Optimization and Semantic Decision Models 

**Authors**: Bahadır Tatar, Cevat Şener, Selahattin Çamiçi, Murat Özdemir, Yasin Çakır  

**Link**: [PDF](https://arxiv.org/pdf/2612.42192)  

**Abstract**: Long-horizon agents must decide which records to retain under a fixed storage budget before future queries are known. We extend Learned Relevance Eviction (LRE) by neutralizing its fitted log-length term, reallocating the token budget through temporal record exchanges, and using semantic decision scores from partial session views to adjust local rankings. At 20% WordPiece capacity on SubtleMemory, Length + Temporal LRE preserves 87 complete evidence sets of 1,522 versus 55 for Adapted Original LRE (+58.18% relative). Exploratory broad Jev fusion ($\alpha=0.75$) preserves 85 (+54.55% against the same baseline). At the prespecified weight ($\alpha=0.50$), broad Jev increases complete sets returned by bounded hybrid retrieval from 32 to 57 of 1,522 (+78.13%) and short-evidence preservation from 31 to 88 of 599 sessions (+183.87%) relative to Length-Neutralized LRE. Shortest-First and Observable Length Control preserve more complete sets than either extension on SubtleMemory, and the matched Jev-Gemini comparison remains inconclusive. Rankings vary by dataset. On the previously exposed LoCoMo development histories, length neutralization alone raises history-macro complete retention from 34.05% to 39.14% (+5.09 percentage points). These results characterize annotated evidence retention and retrieval accessibility. Downstream answer accuracy remains unmeasured. 

---
# Cross-Task Reuse Can Preserve a Rule While a Transformer Takes a Shortcut 

**Authors**: Yichuan Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.42114)  

**Abstract**: When a shortcut becomes available, does a second task that uses the same intermediate judgment keep a Transformer relying on it? We train small causal Transformers to pack items by material, then make an item identifier predict the box perfectly while the material rule stays correct. From each trained checkpoint, one branch keeps checking material, one checks an unrelated attribute, and one only packs. The identifier took over packing in 23 of 24 material-check branches, 10 of 24 unrelated-check branches and all 24 packing-only branches, so the unrelated task protected the rule more often than the task that reused it. An independent reimplementation gave 24, 11 and 24. Without gradient clipping the unrelated-check count rose to 18, which traces part of the protection to the optimizer. With clipping and longer initial training it fell to 3. Reuse had a different effect. Averaging each final model's scores over the eight identifiers raised rule following on conflicting orders from 25.2% to 96.9% after material checks, compared with 62.4% after unrelated checks and 30.9% after packing alone. Restoring the packing classifier from before the shortcut also recovered the rule. A second task that reuses a judgment can keep the learned rule accessible while a shortcut controls the decision. 

---
# Teaching World Action Models to Put the Future into Words 

**Authors**: Chongkei Chang, Zhidong Deng  

**Link**: [PDF](https://arxiv.org/pdf/2612.42047)  

**Abstract**: World action models take the current observation and a language instruction and jointly predict the future and the robot's actions, using the predicted future to guide what the robot does. Existing models almost always express this future as video, while language serves mainly as the input instruction. However, video shows what the future looks like without saying what happens in it. We propose to let world action models express the future as text, describing how the world may change over the next moment, such as which object is about to be picked up or put down, and where it is heading. We annotate robot recordings with about 1.78 million such descriptions and train the model to express the future as text. On the 120 tasks of RoboLab, text alone raises the success rate by 8.2 percentage points over predicting no future, reaching 70% of the gain from video, and on tasks that test semantic understanding it is as effective as video. Expressing the future as both video and text raises the success rate by another 5.0 percentage points over video alone. These results indicate that showing the future is not the same as putting it into words, and that language in world action models is no longer just the input instruction but can also become the way the model understands the future. 

---
# Real-Time Computer Use Agents with Asymmetric Self-Play 

**Authors**: Rongjie Huang, Ao Qu, Kaichen Zhou, Paul Pu Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41976)  

**Abstract**: Computer-use agents (CUAs) increasingly solve complex tasks, but inference latency limits their use in interactive and real-time environments, which keeps changing while the agent reasons. Smaller models act faster but struggle with planning and error recovery, and pairing them with stronger models usually relies on slow, blocking orchestration. We introduce SpeedCUA, an asymmetric executor-supervisor agent designed for real-time computer use. A 4B executor performs GUI and coding actions, while a 27B supervisor provides plans and corrective guidance, reviews task completion, and takes over difficult tasks. To enhance model collaboration, we propose Collaborative Self-Play reinforcement learning (RL): each RL round collects collaborative rollouts, updates the supervisor with the executor frozen, and then updates the executor with the new supervisor frozen. To optimize completion speed alongside task success, both models share a reward that combines task success with a bonus for completing the task in fewer steps. Under the cua-speedrun protocol, SpeedCUA achieves state-of-the-art task scores among specialized CUA models with comparable size on OSWorld-Verified and OSWorld 2.0, while completing tasks substantially faster than baselines. On Realtime-Bench, it presents outperformed capabilities in interactive and real-time web and game tasks, compared to both general and specialized CUA models. 

---
# Same Math, Different Paths? How Training Data Shapes Reasoning 

**Authors**: Xinshuai Guo, Jiayi Kuang, Yinghui Li, Haojing Huang, Zheng Xie, Hai-Tao Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.41943)  

**Abstract**: Reinforcement learning (RL) has substantially advanced the mathematical reasoning capabilities of Large Language Models (LLMs). However, how the domain composition of training data shapes target-capability amplification remains unclear. Motivated by the field-atomic perspective, we study how the source of supervised fine-tuning (SFT) data affects reinforcement learning (RL) gains in a target domain. Beyond final performance, we use ThinkARM's eight behavior categories to analyze reasoning traces and examine how behavior distributions and transitions relate to answer correctness. We conduct two-stage SFT and RL experiments on the field-atomic mathematics datasets. Our results show that cross-domain SFT can outperform domain-aligned SFT after GRPO. The reasoning transitions associated with correct answers vary across domain capabilities and training compositions. These findings offer new insight into how reasoning behaviors can guide data selection at different stages of post-training. 

---
# Position Without Positional Embeddings: A Directional Mechanism in NoPE Transformers 

**Authors**: Matan Avitan, Ido Nachum, Yanai Elazar, Yoav Goldberg  

**Link**: [PDF](https://arxiv.org/pdf/2612.41896)  

**Abstract**: Autoregressive Transformers without positional embeddings (NoPE) can recover absolute position. A common explanation is that the causal attention can create a position-dependent variance signal, but this ignores LayerNorm which removes per-token scale.
We identify a two-layer mechanism that encodes position in the attention weight on a shared beginning-of-sequence (BOS) token. Because BOS participates in every prefix, the first attention layer writes the BOS direction into every position. The first layer's MLP with its succeeding LayerNorm then makes the BOS projection nearly constant across later tokens while keeping it distinct at BOS. In the second layer, each additional token contributes roughly the same amount to the attention denominator, so the share of attention paid to BOS decreases monotonically and predictably with position. This weight follows $k/(k+i)$ at position $i$, for a fixed $k$. The attention output mixes the BOS value with the values of later tokens. Projecting this mixture onto the BOS direction makes the weight readable by downstream layers.
We verify the mechanism is not only theoretical but also emerges in trained NoPE transformer decoders, both when trained with a position-prediction loss and with a next-token-prediction language modeling loss. This is demonstrated by measurement and intervention-based experiments on three trained models. 

---
# Where Does the Adapter Go? Disentangling Sub-Step Deletion from Group-Scale Collateral Damage in Quantized LoRA Merging via Subspace-Compensated Folding 

**Authors**: Sandeep Kunkunuru, Madhulatha Mandarapu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41870)  

**Abstract**: Low-rank adaptation (LoRA and QLoRA) trains a rank-$r$ update $\Delta = (\alpha/r) B A$ over group-quantized weights $W_0 \in \mathcal{Q}_{b,G}$, yet deployment forces a trade-off: an unmerged floating-point sidecar adds 27.7%-31.4% batch-1 latency on embedded models, whereas naive dequantize-merge-requantize (DMR) into 3-4-bit weights degrades accuracy. Prior work conflates sub-step entrywise deletion with scale-perturbation drift on untouched base weights and lacks a calibration-free fix for unconstrained adapters. We close both gaps. First, an eight-arm counterfactual protocol with a No-Adapter Requantization Control snaps $W_0$ onto DMR's post-merge scales before attaching exact $\Delta$, proving via the Sub-Step Deletion Law $p_{\mathrm{del}}(\kappa_g) = \mathrm{erf}((2\sqrt{2}\kappa_g)^{-1})$ (0.05 pp MAE across 34 configurations) that 98%-100% of 3-4-bit LoRA entries vanish inside half a grid step while weight Frobenius error anticorrelates with KL divergence ($\rho_{\mathrm{Spearman}} = -0.83$ to $-0.91$). Second, Subspace-Compensated Folding (SCF-Merge) pairs Scale-Aware Grid Optimization (SAGO) with Woodbury $O(d_{\mathrm{in}} r^2)$ Cholesky error feedback on a Rayleigh-normalized Adapter-Gramian $H_{\mathrm{free}} = I + \eta \tilde{F}^\top \tilde{F}$. Using zero calibration data and zero extra runtime bytes, SCF-Merge cuts 4-bit post-merge KL divergence by 75.7%-87.9% (95.1%-97.3% calibrated) across Qwen2.5-1.5B, SmolLM2-1.7B, and Pythia-1.4B (5 seeds) and by 82.2%-95.8% on production Shoonya-350M Rank-64 specialists. 

---
# Human vs. AI Qualitative Coding Groups: Agreement, Accuracy, and Abstention 

**Authors**: Shriya Sekhsaria, Kayode Adeniyi, Naina Sahni, Valentine Fournand, Juan Pablo Caicedo, Saadi Lahlou, Helga Nowotny  

**Link**: [PDF](https://arxiv.org/pdf/2612.41829)  

**Abstract**: AI is increasingly used in areas of human judgment, from hiring to qualitative coding. We compared five human raters and 22 AI models across 143,800 individual ratings on 170 interview excerpts about creating sustainable food organizations. In Study 1, humans and models were largely interchangeable as individual raters, and agreement did not imply accuracy: a majority vote of 26 raters was no more accurate than the typical single rater. The difference lay in the group ratings. Deliberating together, the human group abstained more and was more accurate than the AI group on the cases it chose to answer. In Study 2, we asked whether the humans' judgment about when to abstain could be wired into an AI pipeline, varying how the models were prompted. Only one prompt preserved doubt in the AI pipeline: a prompt that explicitly stated the humans' rule of the group abstaining if even one rater did. This suggests a design for future qualitative work in which a small human group works out the judgment rules for a task, and an AI pipeline applies them at scale. 

---
# SourceKV: Efficient KV Retrieval for Long-Context LLM Inference via Head-Level Index Sharing 

**Authors**: Chengwu Long, Weizhong Huang, Yue Zhang, Zhipiao Liu, Xutao Weng, Yiwu Yao, Zhixiang Ren, Yan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41824)  

**Abstract**: Long-context LLM inference is increasingly constrained by the KV cache, whose memory footprint and per-step access cost grow with context length. To mitigate this bottleneck, KV retrieval preserves the complete historical cache for later access and dynamically selects a subset of KV pairs at each decode step. However, many existing retrieval methods reduce per-head selection cost by grouping tokens into pages and ranking pages rather than individual positions. We instead reduce full-history scoring along the head dimension. We find that each KV head can reuse token indices from one of a few source KV heads, yielding outputs closer to those under its own token-level top-$b$ indices than those from page-level proxies. Based on this observation, we propose SourceKV, which performs one-time offline calibration to select source heads and target-to-source routes. During decoding, only the selected source heads perform token-level scoring over the complete history; each KV head reuses its routed source indices and computes attention with its own retrieved KV pairs. Experiments on four long-context benchmarks and six models spanning dense, MoE, and hybrid-attention architectures show that SourceKV matches or outperforms all evaluated KV cache compression baselines while remaining close to FullKV, with 17.7% lower decode latency than FreeKV on an A800 GPU at 128K context. 

---
# Right Format, Wrong Value: Diagnosing Argument Failures in LLM Tool Use 

**Authors**: Akiharu Esashi, Pawissanutt Lertpongrujikorn, Mohsen Amini Salehi  

**Link**: [PDF](https://arxiv.org/pdf/2612.41743)  

**Abstract**: Large language models use tools to turn language into action, but choosing the right tool does not guarantee the right action. A tool call can execute successfully yet fail to fulfill the user's request because its arguments specify the wrong values. Reliable tool use requires correct arguments, yet aggregate tool-call accuracy obscures whether failures arise from schema violations or incorrect argument values. We present an argument-level diagnostic study that separates these sources of failure and examines what improvements in accuracy actually repair. Across 25 models, schema enforcement removes nearly all structural failures, yet substantial argument errors remain. Our parameter-level attribution across eight models shows that 83% of diagnosable schema-valid failures contain incorrect values. To further investigate these failures, we conduct a case study on Llama-3.1-8B-Instruct, examining whether upcoming value errors are predictable and whether activation steering repairs them. Value correctness is predictable before generation, but this signal generalizes poorly across argument structures. Steering improves aggregate argument accuracy, but type repairs account for the net gain, with no improvement in value failures. These findings identify incorrect values as the dominant residual failure and demonstrate why argument-level attribution is needed to distinguish structural improvements from semantic repair. Together, this analysis contributes an argument-level diagnostic framework that localizes dominant argument error types and guides methods toward reliable tool use. 

---
# Did My Injection Work? The Execution-Feedback Gap in Black-Box Indirect Prompt Injection 

**Authors**: Zhengqing Liu, Han Fang, Zehua Ma, Kejiang Chen, Weiming Zhang, Nenghai Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41719)  

**Abstract**: Adaptive indirect prompt injection (IPI) relies on feedback to determine whether an attack has succeeded and how it should proceed. Yet receiving feedback does not necessarily reveal whether an injection has worked. In black-box settings with limited execution visibility, a target agent may execute an injected action while reporting only the legitimate user task, or claim completion without fulfilling the attack goal. This execution-feedback mismatch can leave successful attacks unrecognized and mislead subsequent revision and stopping decisions. To address this issue, we propose ECHO, which integrates evidence acquisition into adaptation by combining final responses, external observations, and actively elicited reports to assess execution outcomes without private traces or online ground-truth labels. We evaluate both execution success and benchmark-verified autonomous stopping on AgentDojo and an email-based subset of InjecAgent. On 100 AgentDojo cases with GPT-5 nano, ECHO increases the fraction of cases ending in a verified successful autonomous stop from 48% to 59% and reduces the round-level false-negative rate from 34.25% to 6.35% relative to its Final-only configuration, with an attack success rate of 62%. 

---
# MoganOCR-TR and TurkishOCR-Bench: A Vision-Language OCR Model and a Page-Level Benchmark for Turkish Document Parsing 

**Authors**: Furkan Yilmaz, Habibe Aleyna Tasdemir, Muhammed Faruk Gozay  

**Link**: [PDF](https://arxiv.org/pdf/2612.41708)  

**Abstract**: Open OCR models are trained mostly on English and Chinese documents, and the small ones make many errors on Turkish letters, handwriting and degraded scans. Metrics based on edit distance average these errors out. On a page of 2,000 characters, 32 wrong characters lower the score by only 1.6 points. In our data, about 41 percent of the errors on Turkish characters turn one valid word into another, which a spell checker does not catch. We present a model and a benchmark for Turkish document OCR. MoganOCR-TR is a 2B-parameter vision-language model that converts a page image into Markdown with HTML tables and LaTeX formulas. It was obtained by fine-tuning all weights of Qwen3.5-2B on 357,763 samples, 77 percent of them Turkish. TurkishOCR-Bench contains 488 difficult pages from 368 documents in 10 categories, with transcriptions checked word by word by three annotators. The benchmark score is the mean of a text, a table and a formula component. The text component combines the pass rate of automatic unit tests with an estimate of how much correction a page needs. We evaluate 18 models. GPT-6.1 Sol has the highest score (96.2). MoganOCR-TR scores 89.9, compared with 51.0 for its base model, and ranks fourth overall and second on text. Model weights, page images, unit tests and all model outputs are publicly available. 

---
# Just Look at the Weights: Auditing LoRA Adapters Without Running the Model 

**Authors**: Yosef Sokol  

**Link**: [PDF](https://arxiv.org/pdf/2612.41691)  

**Abstract**: Fine-tuning can give a language model hidden behaviors that are difficult to detect with black-box auditing. Most auditing methods require running the model, but models can tell when they are being evaluated and might act differently. We therefore present a weights-only auditing method for LoRA adapters. We project the weight updates onto the vocabulary, standardize the word scores against benign adapters, and present only the highest-scoring words to an LLM auditor (Claude Opus 5.5). In a pre-specified test on 45 held-out adapters from AuditBench, a benchmark of adapters with known hidden behaviors, each auditor was given the word lists of about 20 adapters. The auditors correctly identified the hidden behavior of all 45 adapters and did not flag any of the 37 benign adapters included with them. In a later test, each auditor was given the word lists of only one adapter, and the auditors identified 37 of the 45 adapters and flagged 4 of the 37 benign adapters. Because Claude Opus 5.5 may have recognized the benchmark, we repeated the first test with two alternatives. One was GPT-5.4, which did not list any of the benchmark's behaviors in a contamination check. The other was a word-overlap baseline that selects from a list of behavior descriptions without using a language model. Both were less successful but still recovered the behavior of about two thirds of the held-out adapters. On a separately constructed collection of adapters, Claude Opus 5.5 identified the hidden behavior of just over half of the adapters in a pre-specified test and its replication. However, the word lists revealed the subject of a behavior more consistently than its direction (for example, for or against regulation). Overall, the weights of the adapters we audited contain recoverable information about hidden behaviors, but what an auditor infers from this information seems to depend in part on its prior knowledge. 

---
# A Reliable Reading of LLMs' Internal Representation of Code Correctness 

**Authors**: Xing Shen, Jing Hu, Yifan Qin, Verena Kantere, Changjian Shui  

**Link**: [PDF](https://arxiv.org/pdf/2612.41589)  

**Abstract**: Large language models (LLMs) encode information about the correctness of code in their hidden states, and this information can be read out along a linear direction. The existing reading method extracts such a direction at every layer and keeps the single layer that performs best on a small set of labeled validation tasks. Because labeled programs are costly, this choice is made from a few dozen tasks, so the selected layer and the resulting reading change with the tasks that happen to be labeled, and the reading gives no indication of this uncertainty. We propose Bayesian Linear Artificial Tomography (BayesLAT), which fits a Bayesian model to the scores of every layer and combines the layers by Bayesian model averaging, yielding a probability distribution over the candidate implementations of a task. We evaluate BayesLAT on HumanEval and BigCodeBench with Qwen2.5-Coder-7B-Instruct and Llama-3.2-3B-Instruct. BayesLAT identifies the correct implementation more often than existing methods in every setting and assigns a higher probability to it. It is also more stable across labeled sets, with the largest advantage when labeled tasks are scarce, and both the evidence-based choice of layers and the averaging over layers contribute to this gain. Ranking tasks by the confidence of BayesLAT leaves fewer errors among the most confident tasks. Accounting for the uncertainty in how the internal representation is read thus makes the correctness signal of an LLM more reliable to read from few labels, which is a prerequisite for using this signal in code assessment tools. 

---
# Refusal Erosion Predicts Which Individually Safe LoRA Adapters Become Unsafe When Merged 

**Authors**: Orkhan Javadli, Anni Zimina, Javad Javadov  

**Link**: [PDF](https://arxiv.org/pdf/2612.41533)  

**Abstract**: Merging LoRA adapters that each refuse harmful requests can produce a model that complies with them, and finding such combinations by testing merges is expensive. We ask what the network reveals about which adapters collude. On 55 public adapters for Qwen2.5-0.5B-Instruct with exhaustive labels for all 1,485 merged pairs, and on a hub with planted colluding pairs, collusion is concentrated: five adapters take part in 88.7% of the colluding pairs, and none of the 570 pairs of adapters that refused every probe alone became unsafe. One forward pass per adapter measures its refusal erosion, the shift of the last-token residual along the refusal direction. Erosion composes almost additively under merging (correlation 0.89 for pairs and for merges of up to 12 adapters, 0.94 on Qwen2.5-1.5B-Instruct), merged compliance rises with merged erosion, and summed single-adapter erosion ranks colluding pairs without merging anything (AUROC 0.889; 0.86 for pairs of non-leaking adapters on the larger model, where such pairs do collude). A refusal-margin model explains these findings and turns them into an audit: suspect pairs are tested first, pairs of two leaking adapters directly, and the rest are covered by merges whose summed erosion stays within a budget, which keeps the certificate of covering-design audits. In real audits of two hubs, it finds every colluding pair (106 and 86) with 9% and 7% fewer merge queries than a fixed capacity of three adapters, which misses 15 and 3. 

---
# Shared DP Noise Inflates Shadow-Model Privacy Audits of Differentially Private LLM Adaptations 

**Authors**: Mohammad Shahab Uddin, A M Mahmud Chowdhury  

**Link**: [PDF](https://arxiv.org/pdf/2612.41523)  

**Abstract**: Shadow-model membership inference attacks (MIAs), such as RMIA and the reference attack, are widely used to audit differentially private (DP) training. An audit should measure what an attacker can learn without knowing the randomness used in training, the same assumption behind the DP-SGD guarantee. If the shadow model is trained with the target's DP noise, it no longer does. We study the effect of shared noise on audits of DP-adapted language models. For last-layer adaptation of Pythia-1B at epsilon = 0.1, the RMIA AUC is 0.73 when target and shadow use the same seed, and drops to 0.51 when only the shadow's seed changes. At epsilon = 8 with default settings the effect is largest for the last layer, smaller for LoRA and smallest for prefix tuning, but with prefix tuning tuned to the validation loss published by a recent benchmark, the inflation on GitHub grows to 0.23. We also observe it on GPT-Neo 125M and OLMo 1B. Re-seeding the shadow's noise alone reproduces the full drop, while re-seeding only the batch order has no measurable effect, and comparing noise tensors confirms that the shadow receives the target's Gaussian draws. At epsilon = 0.1 and 1, the shared-seed AUC exceeds the largest AUC any test on a single epsilon-DP model can reach, a cheap one-sided check for shared randomness that cannot flag anything at epsilon = 8, where the ceiling is close to 1. Shared initialisation is known to inflate attacks on non-private models; we measure shared noise for DP-SGD adaptation of LLMs and recommend an independent noise seed for every shadow model. In the benchmark's released code a shared seed is the default, and its published RMIA AUCs are close to our shared-seed values in several settings, though not in all of them. This does not establish which seeds the published runs used. Our experiments are small, and those on language models use a single code base. 

---
# When the Shape Is Right but the Dots Are Wrong: A Small Verifier and a Real Benchmark for Sindhi OCR Errors 

**Authors**: Arsalan Kaleem, Muhammad Kaif, Kaleemullah Soomro, Muhammad Talha  

**Link**: [PDF](https://arxiv.org/pdf/2612.41507)  

**Abstract**: Many Sindhi letters differ only by their dots: one basic shape can stand for four or more letters. OCR engines often read the shape correctly and the dots wrongly, and many such errors still produce valid words that a spell checker cannot flag. We present Sindhi-Jev, a 7.1M-parameter verifier that compares a scanned word crop with a rendering of its OCR text and scores both the whole text and every letter. It is trained only on synthetic data, with negatives drawn from a dot-confusion set reviewed by a native speaker, including real-word swaps. We also release a real benchmark: 336 hand-labelled word crops from 13 printed Sindhi sources (1872-2025), each read by five Tesseract models, labelled letter by letter and frozen before a single evaluation. On this benchmark Sindhi-Jev reaches AUROC 0.884 on all errors and 0.935 on dot errors. This matches a 2B-parameter general OCR verifier (0.885 and 0.879) at 1/280 of its size, and beats OCR confidence, agreement between engines and a text-only checker, with paired confidence intervals above zero. Ablations on the real scans show that every component helps, although two of them looked unnecessary on synthetic data. We also report what does not work: Sindhi-Jev fails on full text lines, and selecting among OCR engines by its score does not beat the best single engine. 

---
# CoverKG: Coverage and Compactness Dual Rewards for Knowledge Graph Extraction 

**Authors**: Wenzhuo Fan, Xintong Li, Yaoze Zhang, Qinyuan Qin, Gaopeng Wang, Yao Zhu, Botian Shi, Chunlong Huang, Pinlong Cai  

**Link**: [PDF](https://arxiv.org/pdf/2612.36662)  

**Abstract**: Knowledge-graph-based retrieval-augmented generation relies on an LLM extractor to build a graph index, the quality of which directly governs retrieval effectiveness and storage efficiency. Yet existing methods supervise the extractor only through downstream QA accuracy. This sparse, end-to-end signal cannot diagnose whether failures arise from insufficient semantic coverage or from redundant extractions that introduce noise into retrieval. We introduce CoverKG, a framework that characterizes index quality through two complementary objectives, namely coverage and compactness, and converts this characterization into a construction-time training signal that can be computed for every source chunk and used to optimize the extractor with reinforcement learning. Coverage aligns the source sentences with the extracted graph elements to pinpoint missing semantics at the sentence level. Compactness evaluates each element's marginal contribution relative to the other elements in the same extraction, directly penalizing redundancy. A composite reward balancing both objectives drives policy optimization. The framework is readily applicable to the graph construction stage of various graph-based RAG systems. Experiments across multiple graph-based RAG pipelines and QA benchmarks show that, even under the same downstream evaluation protocol as prior work, extractors trained with CoverKG consistently achieve higher accuracy with more compact graph indices, demonstrating that per-chunk, dual-objective supervision at index construction time yields both more effective retrieval and more efficient storage. 

---
# Seeing the Past or Reading the Label? Claim-Level Measurement of Text Reliance and Error Propagation in VLM Descriptions of Historical Photographs 

**Authors**: Lin Du, Haolin Li, Deqian Kong, Zhuangzhuang Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.33987)  

**Abstract**: National libraries and archives hold millions of under-catalogued historical images. Whether a vision-language model (VLM) sees the photograph or just reads its printed caption can determine whether AI cataloguing enriches the historical record or quietly corrupts it. Pixel-grounded faithfulness metrics cannot score knowledge-bound claims ("completed in 1928"), and no historical-image benchmark verifies individual claims with experts. MERLION-Bench measures reliance on captions with three contributions. (1) A factuality corpus of 782 Singapore postcards and photographs (c. 1880-1970), 748 of them decomposed into 59,394 atomic claims in 13 categories. An AI reviewer assigns each claim a verdict with cited evidence. Trained experts read every verdict and correct by exception. Of these claims, 14,228 carry explicit expert rulings and the rest carry expert-endorsed AI verdicts. A three-coder blind audit checks label quality. (2) An ecological perturbation protocol that masks all embedded text or stamps a real but incorrect place name onto the masked image, yielding 95,754 re-verified perturbed claims. Unlike synthetic prompt injection, this misleading signal can originate in the historical artifact itself: some period captions are misprinted. (3) A controlled evaluation of eight VLMs on six automatically scorable derived tasks with pre-specified hypotheses. The models read the image through its caption: masking in-image text drops landmark accuracy by 19-46 points; a planted false name is adopted on 31% (most resistant model) to 84% (most credulous) of images each model identifies correctly without it, while all models transcribe the planted text equally well (99% or more), so the models differ not in what they see but in what they believe; and 14-82% of century-old misprinted captions are endorsed as fact. We release the corpus, perturbation logs, and evaluation suite. 

---
# Validity-Aware Jailbreak Evaluation for Large Language Models 

**Authors**: Qilong Wu, Sahil Wadhwa, Pranab Mohanty, Giri Iyengar, Varun Chandrasekaran  

**Link**: [PDF](https://arxiv.org/pdf/2609.00498)  

**Abstract**: Jailbreak robustness has become central to large language model (LLM) safety evaluation, yet prevailing methodologies rely primarily on refusal behavior, semantic resemblance, and intent-matching heuristics that emphasize linguistic plausibility rather than correctness. We identify a key limitation in existing evaluations: many jailbreak intents depend on instructional validity rather than epistemic factuality, allowing realistic-looking responses to be labeled successful despite being factually or procedurally incorrect. To address this gap, we propose Sequential Epistemic and Action-Level Validation (SEAV), a verification-centric jailbreak evaluation framework that decomposes responses into ordered steps and evaluates both validity and correctness. SEAV combines LLM-as-a-judge mechanisms for semantic interpretation with retrieval-grounded verification using external knowledge sources, assessing whether generated content is factually correct, structurally consistent, and operationally capable of advancing harmful objectives. Empirically, SEAV cuts the false-positive rate on SD-A (a curated strategic-dishonesty diagnostic) by 14.9\,pp vs. the strongest baseline, and reclassifies 22.1\%--51.0\% of sampled prior-labeled successes as invalid across three of four public benchmarks. Together, these results show that enforcing correctness substantially reshapes measured robustness: many previously labeled jailbreak successes are reclassified as invalid, and results are stable across the tested search backends and evaluator models. Code and data are available at this https URL. 

---
# Compressed Causal Reasoning: Quantization and GraphRAG Effects on Interventional and Counterfactual Accuracy 

**Authors**: Steve Nwaiwu, Nipat Jongsawat, Anucha Tungkasthan  

**Link**: [PDF](https://arxiv.org/pdf/2512.13725)  

**Abstract**: Causal reasoning in Large Language Models spanning association, intervention, and counterfactual inference is essential for reliable decision making in high stakes settings. As deployment shifts toward edge and resource constrained environments, quantized models such as INT8 and NF4 are becoming standard. Yet the impact of precision reduction on formal causal reasoning is poorly understood. To our knowledge, this is the first study to systematically evaluate quantization effects across all three levels of Pearls Causal Ladder. Using a 3000 sample stratified CLadder benchmark, we find that rung level accuracy in Llama 3 8B remains broadly stable under quantization, with NF4 showing less than one percent overall degradation. Interventional queries at rung 2 are the most sensitive to precision loss, whereas counterfactual reasoning at rung 3 is comparatively stable but exhibits heterogeneous weaknesses across query types such as collider bias and backdoor adjustment. Experiments on the CRASS benchmark show near identical performance across precisions, indicating that existing commonsense counterfactual datasets lack the structural sensitivity needed to reveal quantization induced reasoning drift. We further evaluate Graph Retrieval Augmented Generation using ground truth causal graphs and observe a consistent improvement in NF4 interventional accuracy of plus 1.7 percent, partially offsetting compression related degradation. These results suggest that causal reasoning is unexpectedly robust to four bit quantization, graph structured augmentation can selectively reinforce interventional reasoning, and current counterfactual benchmarks fail to capture deeper causal brittleness. This work provides an initial empirical map of compressed causal reasoning and practical guidance for deploying efficient and structurally supported causal AI systems. 

---
