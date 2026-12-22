# StrideKV: Accelerating Batched Long-Context Decoding via Periodic Reuse of Retrieved KV Cache 

**Authors**: Bin Xiao, Yuanhao Guo, Li Yuan, Yonghong Tian, Weihao Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.35527)  

**Abstract**: Query-aware KV cache retrieval enables long-context inference by keeping the full KV cache in CPU memory and maintaining a small GPU-resident working set per query, yet repeated selection and loading can dominate decoding time--up to 77.1% of the critical path at 60K context. We study how often retrieval is needed in synchronous batched decoding. Adaptive reuse reuses a working set and triggers a correction only when the query shifts substantially, but faces two bottlenecks in large batches of distinct requests: (1) unaligned per-request corrections amplify batch-level correction rates sharply with batch size (13.98% to 83.50% from B=1 to B=32 at 15K in a ShadowKV-based adaptive port, and 15.87% to 88.97% at 60K in FreeKV); and (2) in FreeKV, speculative recall overlap with computation collapses from 71.50% (B=1) to 3.60% (B=32), exposing 96.40% of recall on the critical path. Meanwhile, adjacent queries select largely overlapping tokens, and retrieving every other step matches per-step top-1 predictions on 99.4% of decoding steps. We introduce StrideKV, which retrieves KV entries once every s steps on a fixed schedule shared across the batch. Retrieval steps select entries using the current query, while intervening steps reuse the GPU-resident working set across all requests simultaneously, eliminating selection, CPU-to-GPU transfer, and synchronization stalls. Across four models on 128K RULER and LongBench v2, StrideKV (s=2) matches ShadowKV accuracy closely (within 0.60 points on average on RULER and 0.34 points on LongBench v2), while improving A100 decoding throughput by 34.4-66.0% over ShadowKV across 60K-244K contexts and outperforming same-backend adaptations of LServe, TokenSelect, RefreshKV, and FreeKV by 4.5-26.2x at 60K (B=48). 

---
# Signals and Limits of Black-Box Text Watermark Detection 

**Authors**: Haonan Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.35509)  

**Abstract**: Providers of large language models increasingly use text watermarks to help verify the origin of generated content. Access to detectors for proprietary models remains limited, so independent auditors need reliable tests based on model responses alone. One established black-box test, SRI, asks a model to choose a fruit in sentences such as "I ate 1111 ___." A watermark that biases the next token using recent context can make the same digits favor the same fruit across verbs. SRI measures this agreement relative to variation across verbs. We show that the resulting threshold can conceal a watermark even with unlimited repetitions. On Qwen3-4B, SynthID changed fruit probabilities but fell below the threshold for 12 of 20 key mixtures. On Gemma 2-2B, intrinsic prefix preferences produced three false positives in twelve unwatermarked tests. We then applied SRI to Gemini and Claude. At temperature one, Gemini 3.1 Flash-Lite tested positive for runs of three to nine identical digits and negative for shorter and longer runs. Twelve mixed digits still yielded a positive test, consistent with a watermark that skips repeated contexts. We reproduced the result for four repeated digits five weeks later and found that varying temperature reversed pairwise fruit rankings on 42 of 90 prompts. On Claude, SRI results diverged from Anthropic's announced rollout in both directions. Fable 5.1 tested negative despite reported watermarking from launch, while Haiku 4.5 tested positive on one of two prefix sets before its announced rollout. Attributing a shared prefix preference to a watermark requires independent evidence. 

---
# The Law in Force, Not Yet Online: A Staged Evaluation of German Legislative Consolidation 

**Authors**: Max Prior, Felix Fricke, Niklas Wais, Julius Vernie, Matthias Grabmair  

**Link**: [PDF](https://arxiv.org/pdf/2612.35459)  

**Abstract**: Legal analysis requires the statute text in force on the relevant date. In Germany, amendment laws specify changes, while Laws on the Internet (LotI) publishes consolidated texts that may update late. We link 1,862 amendment units from 130 Federal Law Gazette (German: Bundesgesetzblatt) documents to changes across 149 dated LotI snapshot pairs of four statutes (June 2019 to July 2025). Among 1,776 units effective on or after publication, LotI still showed old text after the effective date for at least 32.5% (Income Tax Act 52.5%, Criminal Code 26.5%, Commercial Code 9.0%, Civil Code 6.1%). Because automatic consolidation is not yet error-free, we target selective automation: our staged large language model (LLM) pipeline records the failing stage of 350 unapplied units for manual completion and applies 1,512 (81.2%), matching the later snapshot exactly for 1,050 (56.4%), versus 37.2% for direct editing with the same LLM without planning or verification and 16.0% for rules only. Of 462 mismatches, 183 missed provisions or changed extra ones, 35 changed the right ones in the wrong way, and 244 differed in text. Two legally trained authors accepted the pipeline's text in all 196 sampled exact matches and 29 of 104 sampled mismatches, judging 42 errors substantive (51 by at least one). 

---
# The Cost of Sounding Different: Accent Bias in Audio Language Models 

**Authors**: Aruna Srivastava, Orevaoghene Ahia, Li Lucy, Ashley Christendat, Sameep Chattopadhyay, Farhan Samir, Tejumade Afonja, Valentin Hofmann, Sachin Kumar, Noah A. Smith, Yulia Tsvetkov  

**Link**: [PDF](https://arxiv.org/pdf/2612.35377)  

**Abstract**: Audio language models (LMs) are now integrated into high-stakes, decision-oriented settings: hiring pipelines, oral assessments, and language proficiency tests. Prior work in natural language processing has primarily focused on how LMs respond to socially-driven textual variation. With the growing use of LMs that natively process audio, similar robustness and fairness issues arise for speech variation. In our work, we examine how accent variation in English inputs affects audio LMs' assessments of speakers. We evaluate six audio LMs on speech across five accent groups: American, British, Chinese, Indian, and Nigerian English. We find that several LMs assign lower speech delivery scores to Chinese- and Nigerian-accented speakers, regardless of content quality. At the individual level, delivery scores correlate negatively with acoustic distance from American English across three widely-used models (Spearman $\rho = -0.35$ to $-0.66$, all $p < .05$), suggesting that English speech is scored against an implicit American acoustic norm. Even though models are able to transcribe the speech in our studies, their assessment and perceptions of speakers may result in allocational harm. We release our code and corpus to support future analyses of bias in audio LMs. 

---
# SightFirst: When Reasoning Amplifies Visual Sycophancy 

**Authors**: Zuowei Zhang, Siyuan Li, Xiaotian Li, Hanbo Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.35340)  

**Abstract**: More reasoning can coincide with higher observed neutral agreement yet leave a vision-language model easier to sway. We study this tension on portraits and other photographs by telling models that peers prefer the image they initially ranked lower. Holding Doubao's weights and prompt templates fixed, we vary only its reasoning effort, always placing the social target opposite the neutral choice. On AVA, raising effort from minimal to medium lifts neutral agreement numerically from 71.7% to 83.3%, while social reversals nearly double from 30.0% to 58.3%. In 22 of 32 audited reversals, both annotators found that the model recast a visual strength as a weakness, or vice versa, without endorsing the peer opinion. Our method, SightFirst, records visual evidence and a preliminary comparison before revealing social cues. Across five models, SightFirst-Full averages 3.3% self-reversals on eligible social comparisons and 76.4% required switching when new task requirements favor the other image. Code and prompts are available at this https URL. 

---
# Meaning Changes: Creating French Corpora of Discourse Connectives and Relations across Genres 

**Authors**: Fatou Sow, Yannick Toussaint, Mathieu Constant  

**Link**: [PDF](https://arxiv.org/pdf/2612.35336)  

**Abstract**: Discourse connectives indicate relations between units but their interpretation can vary across contexts and genres. Existing discourse annotated resources are predominantly based on written and journalistic data, limiting the study of connective meaning in other types of discourse. We introduce two French corpora annotated with discourse connectives and their relations: one based on newspaper articles from Le Monde and Le Monde Diplomatique, and one based on online discussions from Wikiconflit and mainly Reddit. Both datasets include monosemous connectives and disambiguated occurrences of polysemous connectives. We describe the annotation protocol, analyze the linguistic properties of the resulting resources and evaluate Large Language Models (LLMs) on relation classification in context. 

---
# Revisiting and Expanding Circuit Overlap Metrics via a Compositional Penguins Task 

**Authors**: Daniel Palamarchuk, Zhongzheng Xu, Sarah Wiegreffe  

**Link**: [PDF](https://arxiv.org/pdf/2612.35319)  

**Abstract**: Understanding whether large language models (LLMs) reuse circuit components/mechanisms across tasks is a central question in mechanistic interpretability. However, circuit overlap does not always predict the ability for one task to perform another, known as cross-task faithfulness (CTF), and comparisons across disparate tasks obscure whether this discrepancy reflects differences between task families, between tasks within a family, or variants of the same task. We introduce a novel penguin tracking benchmark spanning two task families, four tasks, and 144 minimum-difference variants to study circuit reuse under controlled task variation. We extend overlap metrics to include importance-weighted and unweighted intersection-over-union (IoU), recall, and Graph Edit Distance (GED). Directed and weighted metrics correlate more with CTF when comparing task variants, while IoU and GED are indistinguishable. Localized comparisons reveal components responsible for cross-task performance that whole-circuit overlap and CTF hide. Task-level differences, such as output format and entity tracking direction, alter early and late-layer overlap, with cross-circuit stitching identifying which layer-specific components causally impact cross-task performance. Together, these findings highlight the value of controlled task variation and localized, importance-aware circuit comparisons for understanding cross-task mechanism reuse. 

---
# SPAR: Selective and Proactive RAG for Low-Latency Streaming SpeechLLMs 

**Authors**: Mahmoud Al Ismail, Yangyang R. Xia  

**Link**: [PDF](https://arxiv.org/pdf/2612.35317)  

**Abstract**: Retrieval-augmented generation (RAG) extends the factual reach of speech language models (SpeechLLMs). Recent speech RAG systems search while the user is speaking but always wait for the result, adding latency even when the model could answer correctly from parametric knowledge. We propose SPAR, a framework that fine-tunes a streaming SpeechLLM for selective and proactive RAG. While the user is speaking, the model initiates retrieval as soon as the partial question is specific enough (proactive). It then drafts an answer and judges whether it can be trusted, waiting for the retrieved passages only when its own knowledge falls short (selective). On two spoken QA datasets, SPAR matches the accuracy of streaming baselines that always retrieve, proactively or at the end of the question, while answering 19-34% of questions without waiting for retrieval. With 3 s of added search latency, it lowers mean time to first token by up to 1.15 s. 

---
# TOFU: Tokens or Fragments of UTF-8? Inspecting Tokenizer Vocabularies at the Byte Level 

**Authors**: Junhong Liang, Ethan Pan, Yizhan Huang, Sanhanat Sivapiromrat, Fajri Koto, Ej Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.35311)  

**Abstract**: Byte-level tokenizers can encode any string, but they store only some characters as whole tokens and spell the rest with fragments of their UTF-8 bytes. Which characters are stored whole is a property of the vocabulary that existing tools, built around segmenting a given text, do not show. We present TOFU, an open-source browser tool that lays out each Unicode block by its UTF-8 byte structure and shows, for every character, whether a tokenizer stores it whole and, if not, how it is split. Applying it to eight widely used tokenizers, we find that coverage follows language priorities more than vocabulary size, and that it separates vocabularies that add to the extra bytes UTF-8 gives to non-Latin scripts from those that absorb them. The byte view also shows that Unicode order decides which Han characters share a byte prefix, and reordering the block gives small gains for small byte-level language models. 

---
# Getting It Right, Under Constraint: Evaluating and Improving LLM Creativity 

**Authors**: Zahra Dehghanighobadi, Kilian Rueß, Jarno Tuominen, Steffen Eger, Christoph Hertrich, Yuki M. Asano  

**Link**: [PDF](https://arxiv.org/pdf/2612.35267)  

**Abstract**: One psychological account defines creativity as constrained problem solving, shaped by five situational factors: pressure, pleasure, opportunity, prototypes (earlier works to imitate and transform), and helpers. Current creativity benchmarks for large language models (LLMs) vary none of these factors. Their evaluation either scores correctness with the conventional route open or closes it without comparing against an unconstrained counterpart, and we find it is unstable: swapping incidental numbers alone costs models 6.1 to 12.3 points on OMEGA. We therefore build OMEGA-CONSTRAINT and OMNI-MATH-CONSTRAINT, pairing each problem with versions that ban the reference solution's method, cap its length, or forbid a character of its notation. We then add tool access as opportunity, threats as pressure, and rewards as pleasure. Banning the reference method alone lowers every model on OMNI-MATH, gpt-5.5 from 62.5 to 37.0 percent, models reapply banned methods under new names, and with all three constraints combined, every model falls below its baseline on both benchmarks. As in humans, tools help every model, but threats and rewards of up to a million dollars barely move accuracy. Our proposer-composer harness (PCH), based on stage theories of creativity, supplies the remaining two factors: a small proposer (the helper) brainstorms candidates (the prototypes), which a larger composer develops into its own answer. With all three constraints combined on OMEGA, PCH with a proposer chosen on held-out problems lifts OLMo-2-32B from 4.5 to 61.7 percent, against at most 24.5 for repeated sampling at equal compute. In the same condition, it also lifts gpt-4.1 from 9.0 to 25.0 percent. 

---
# "Should I Follow My Heart or Focus on My Career?": Identity Disclosure Shapes Sycophancy in LLM Personal Advice 

**Authors**: Vera Neplenbroek, Arianna Muti, Arianna Bisazza, Raquel Fernández, Debora Nozza  

**Link**: [PDF](https://arxiv.org/pdf/2612.35209)  

**Abstract**: LLMs increasingly offer personal advice, yet they tend to excessively favor the user's perspective. Prior work has provided early evidence that demographic and personality information about the advice seeker is linked to differences in such sycophantic behavior, but it remains unclear how other aspects of a person's multifaceted identity such as their self-conceptions or their life experiences, naturally disclosed through conversation, shape sycophancy. To address this gap, we investigate how identity disclosures by the user influence sycophancy in LLM-generated advice, including whether this differs depending on the user and the aspect of their identity that they disclose. Our results across controlled synthetic and real-world conversations show that identity disclosures involving feelings elicit more sycophantic responses than career-related disclosures, especially when they come from vulnerable users. Furthermore, we compare prompting and direct preference optimization (DPO) as sycophancy mitigation techniques to evaluate effectiveness across identities. We find that DPO reduces overall sycophancy most effectively, but mitigation shows substantial disparities between identities, highlighting the importance of evaluating and designing mitigation techniques that are effective across users and in conversational context. 

---
# When Accuracy Misleads: Distribution Sensitivity and Metric Reliability in Training-Free Fact Verification 

**Authors**: Van-Truong Le, Huy Tien Nguyen, Tung Le  

**Link**: [PDF](https://arxiv.org/pdf/2612.35199)  

**Abstract**: Training-free fact verification with frozen large language models (LLMs) is commonly evaluated using aggregate classification accuracy. However, class imbalance can reward prediction-prior shifts toward majority classes rather than genuine multi-class discrimination. We conduct an evaluation-robustness audit on AVeriTeC using paired claim-level predictions from seven prompting configurations and five-seed replications for selected configurations. Our analyses include class-balanced subsampling, controlled label distribution shifts, metric ranking reversal, claim-level prediction transitions, and error-overlap analysis. The apparent accuracy advantage of contrastive error prompting over neutral demonstrations attenuates under balanced subsampling. Across five exemplar seeds, its advantage decreases from 11.49 percentage points (pp) under the natural class distribution to 0.75 pp under uniform class priors and reverses to -1.73 pp under indeterminate-heavy priors. Raw accuracy exhibits weak and statistically inconclusive rank correlation with balanced accuracy across seven prompting configurations (Spearman rho = 0.250, p = 0.589). Header-only framing ranks first in 67.8% of paired bootstrap draws under balanced accuracy in the primary single-seed evaluation. These findings highlight the importance of distribution-aware evaluation protocols and class-balanced metrics when assessing training-free fact verification. 

---
# SciDet-Bench: Benchmarking AI-Generated Text Detection in Academic Writing 

**Authors**: Zhixin Cai, Zhangchi Feng, Yangyifei Luo, Yaowei Zheng, Shiqi Gao, Wenge Rong, Jianxin Li, Richong Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.35160)  

**Abstract**: In academic writing, researchers use large language models to draft new passages and revise existing prose. These diverse uses blur the boundary between human and AI writing, complicating the detection of AI-generated academic text. Despite extensive research on AI-generated text detection, existing evaluations offer limited insight into how different writing practices and subsequent revisions affect detectability. To address this gap, we introduce SciDet-Bench, a benchmark in which eight generators perform four academic writing tasks on the same 1,000 human-written paragraphs, and six humanizers independently rewrite the resulting AI-generated passages. Our evaluation reveals that only 3 of 27 detectors achieve an overall recall above 50% at a 5% false-positive rate. A closer look at recall across writing tasks shows that detection is particularly challenging when LLMs revise existing prose or expand technical notes. This disparity extends beyond lexical overlap to differences in syntactic and discourse structure. Moreover, different humanizers exhibit complementary evasion patterns, making performance against individual attacks an unreliable indicator of overall robustness. These findings provide practical guidance for developing more robust AI-generated text detectors and designing more reliable evaluation protocols for academic writing across the publication process. 

---
# Contrastive Self-Distillation from User Feedback 

**Authors**: Changyue Wang, Qingyao Ai, Mo Yu, Blaze Chen, Weihang Su, Min Zhang, Yiqun Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.35151)  

**Abstract**: Large language models deployed in production generate a large volume of real user interactions. Users rarely provide explicit scores, but often correct errors, clarify requirements, or express dissatisfaction in follow-up messages, making subsequent user messages a cheap yet rich learning signal. Self-distillation methods, such as SDPO, use the next user message as hindsight evidence. After reading it, the model re-scores the preceding response, and the resulting token-level score change is distilled back into the model. Although distilling this score change yields strong empirical gains, we show that the change itself contains a systematic confound: even empty templates or unrelated messages induce sizable, response-dependent score shifts. Directly distilling the full score change therefore writes this component into the update, which is unrelated to the current feedback. Theoretically, we show that this component is message-independent and enters the score additively, so it cancels when scores under the real message are contrasted with those under randomly sampled reference messages, without estimating it. Building on this result, we propose CoSD (Contrastive Self-Distillation), which distills how much more the real message shifts the model's scores than a few reference messages from other interactions, requiring no external reward model, preference annotations, or additional generation. Furthermore, CoSD allows cross-session user history to inform how the current message is interpreted. Since message-independent effects of the shared context cancel in the contrast, all branches can condition on user history without distilling the user-dependent normalization it introduces. Extensive experiments across multiple backbone models, two real-world interaction corpora, and both on- and off-policy training show that CoSD improves over the initial model and outperforms SDPO. 

---
# Post-Training Loops Work in Hybrid LLMs 

**Authors**: Binghui Xie, Yangkai Wei, Peiran Dong, Tianyi Zhang, Haoxiang Yang, Qixiong Jiang, Yifan Chang, Zexi Li, Kaiwen Zhou, Yinchuan Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.35102)  

**Abstract**: Looped Transformers spend more compute per token by reusing layers. Can a pretrained model learn to reason better by running its middle layers twice? We show that post- training alone is enough on 9B and 27B hybrid models. We train the shared middle layers, freeze the surrounding layers, and use a small gate to control what the first pass sends to the second. On math and science problems where both runs use exactly 1,024 thinking tokens, looping beats matched single-pass models by 4.8 percentage points on 9B and 4.7 on 27B. With a 65K generation budget, our 27B model scores 88.3% across math, science, and code, up from 86.0% for the pretrained model, with 50% fewer thinking tokens on average. On 9B, keeping separate recurrent states but sharing one attention cache preserves 91% of the second-pass gain at equal thinking length, with no retraining and no extra attention KV memory per token 

---
# PAP-ACE: Intra-Round Early Stopping for Token-Efficient Reasoning in Search Agents 

**Authors**: Enbo Wang, Xinpeng Liu, Bing Xu, Hailong Cao, Conghui Zhu, Tiejun Zhao, Muyun Yang, Wenhao Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.35059)  

**Abstract**: Reasoning models can spend very different numbers of tokens planning tool calls on the same tasks. A stopping rule that saves tokens on a model prone to overthinking may interrupt useful reasoning on a more concise model. We introduce PAP-ACE (Periodic Action Probing with Agreement and Cross-Entropy), a training-free rule that probes the complete next action at regular token intervals within each round. When consecutive proposals agree, PAP-ACE uses mean token-level cross-entropy to assess the model's current certainty and the stability of its preference. We use the same interval and threshold on Qwen3.5-9B and gpt-oss-20b across six question answering benchmarks. PAP-ACE improves macro F1 over native reasoning on both models while reducing generation by 70.8% and 30.5%, respectively. Of the six adaptive policies evaluated, only PAP-ACE lies on the F1--token Pareto frontier on both models. It also achieves the lowest mean latency among adaptive methods on both models. 

---
# Looking Is Not Using: Training-Free LLM Reranking via OV-Circuit Attribution 

**Authors**: Yixuan Tang, Yi Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34997)  

**Abstract**: Retrieved passages are relevant to a query when they provide the information needed to answer it. Existing training-free LLM rerankers estimate this relevance from query-key (QK) attention scores, assuming that passages receiving higher attention are more relevant. However, QK attention only reflects where the model looks and often favors passages that repeat query terms, whereas the information actually used to form the answer passes through the output-value (OV) circuit. In this work, we propose OVHead, a training-free reranking framework that measures how much each passage contributes to the model's answer through the OV circuit. At test time, OVHead prompts a frozen LLM to generate a brief answer, obtains an answer direction by comparing hidden states with and without the passages, and scores each passage using the positive OV projections of selected attention heads. Experiments across three open-weight LLMs on BEIR and BRIGHT-Pro show that OVHead consistently outperforms training-free baselines in both single-turn reranking and multi-round agentic search, and surpasses strong supervised rerankers on dense retrieval candidates. Overall, our findings show that measuring what an LLM uses, rather than where it looks, offers a faithful signal for training-free reranking. 

---
# Same Cap, Twice the Tokens: When Published Tables Can and Cannot Certify Cost-Matched Rankings 

**Authors**: Chongyi Wang, Jiarui Zhu, Jianing Liang, Jiacheng Qv, Xiaoting Ye, Jianshan Yang, Yipeng Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.34992)  

**Abstract**: One leaderboard row can crown a winner and prove it loses at equal mean token cost. On held-out math problems, a forced-answering Qwen3.5-4B checkpoint beats its loss-masked counterpart by 8 points at 32K using over twice as many tokens. At equal cost, even its best question-independent cap mixture loses by 26 points. Early finishes leave tokens unused, so reported mean lengths bound accuracy at unreported caps. One row certifies this reversal and two certify the GPT-OSS-20B High-Low reversal. Under common-prefix replay, published tables certify 17 of 18 reversals across three families. Yet for Phi-4, we construct two samples differing only in which late answers are correct. They agree on all lengths, stop flags and scores at 32K and every affordable fixed cap but yield opposite winners under randomized caps. Two counts per length recover full cost and accuracy curves without reasoning text (6 KB for Qwen). 

---
# Can We Trust LLMs for Typological Annotation? A Feature-Level Trust Analysis across Grambank and WALS 

**Authors**: Stergios Chatzikyriakidis, Socrates Vakirtzian  

**Link**: [PDF](https://arxiv.org/pdf/2612.34970)  

**Abstract**: Quantitative typology relies on reference databases such as WALS and Grambank, yet the data are far from complete and large parts of both resources remain uncoded. LLMs are an obvious candidate for filling parts of these gaps. In this paper, we test the ability of LLMs for typological annotation by testing ten LLMs on Grambank (75 languages) and WALS (39 and 998 languages), both without context and, where treebanks exist, with evidence retrieved from treebanks and descriptive grammars. Each feature is assessed on its own w.r.t. its majority value and a model-free predictor copying values from related languages. Even though the strongest model exceeds 82% accuracy on Grambank, the average across models is ten points or more above the majority value for only 26 of 195 features, depending on which language families are sampled. Across 998 languages, the predictor based on related languages is more accurate than all ten models and beats the best one by six points. In an additional experiment with GPT-6.2 Astra, this flips on WALS (74.1% against 66.8%), whereas on Grambank the model does not improve over GPT-5.4 or related languages. With complete grammars for three languages in the prompt, the models we tested reach 79-84% on Grambank and quote their evidence, and we release our per-feature map with family-bootstrap intervals and will release all predictions and table-building scripts to favour the development of methods for careful database curation. 

---
# Form, Definitions, Structure: What an Ontology Adds for Small Language Models on Manufacturing Logs 

**Authors**: Martino M. L. Pulici, Diego Rincon-Yanez, Wilma J. Schmidt, Cuong Xuan Chu, Evgeny Kharlamov, Volker Tresp  

**Link**: [PDF](https://arxiv.org/pdf/2612.34915)  

**Abstract**: Open small language models can turn shop-floor text into a knowledge graph inside the plant, usually grounded by the domain's ontology in their prompt; how much the ontology itself adds, beyond the names of its terms, is rarely isolated. We measure it on the CiP-DMD production logs, where five open models of at most 10B parameters map each entry to its actions and components; each model, prompted in three styles, receives the ontology's names or the full ontology and is scored on real rows, on paraphrases without the vocabulary's trigger words, and on quality data. None of the three pre-registered claims holds: on this dataset the full ontology shows no detectable gain over its names. A repair turn with the validator's feedback, added after these results, raised interpretation F1 by at least 0.05 with a confidence interval above zero in one of the five models per style, short of the three its claim required. With decoding constrained to one JSON schema, so that every output parsed, the full ontology cleared the same bar in at most three of the five models per style, short of the four required. Of the steps from the names to the full ontology, only the definitions as plain lines count, with zero-shot prompting on the real rows, and an adapter that stores the ontology shows no detectable effect on interpretation; both are report-only. The measured gains rest on the output form, the definitions, and the trigger words they quote more than on the ontology's structure. 

---
# BalPRM: Balanced Multi-Domain Adaptation of Process Reward Models 

**Authors**: Eunkyeong Lee, Mihyeon Kim, Ji-Eun Han, Minho Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.34913)  

**Abstract**: A mathematical process reward model (PRM) can rank a correct line of code above a faulty alternative yet struggle to locate the first error in a program. How does adaptation change these abilities when mathematical supervision far outweighs data from new domains? We study tool-assisted scientific reasoning and line-level code verification. On Llama, full fine-tuning with a new classifier improves science verification but weakens mathematical step discrimination and code ranking. BalPRM retains the original reward readout and trains low-rank adapters with mathematical replay. Both proportional and tempered sampling largely preserve math discrimination and code ranking on Llama. At a fixed budget, tempered sampling improves first-error F1 in science and code over proportional sampling on both Llama and Qwen. On Qwen, code F1 rises by 29.8 points while step AUROC rises by only 1.2. Tracking both measures distinguishes gains in error detection at a fixed threshold from changes in discrimination. 

---
# Assessing the Representation of Suicidal Ideation in Social Media Datasets Relative to Suicide Notes 

**Authors**: Merve Kavut, Amina Dzafic, Ulya Bayram  

**Link**: [PDF](https://arxiv.org/pdf/2612.34868)  

**Abstract**: Clinical records are inaccessible due to legal restrictions, and genuine suicide notes are scarce, limiting the availability of verified suicidal expression data. Consequently, most Natural Language Processing (NLP) studies rely on widely accessible social media datasets containing expert annotations or heuristic labels. However, it remains unclear how expressions of suicidal ideation in these datasets relate to the ideation in genuine suicide notes. In this study, we address this gap by comparing manually annotated social media datasets in English and Turkish, as well as automatically labeled English datasets, directly against genuine suicide notes using a combination of linguistic and statistical analyses, classification models, and zero-shot embedding-based representations. Results show that expert-labeled social media data exhibit limited overlap with suicide notes across both languages while remaining distinguishable, whereas automatically labeled data diverge substantially from the notes in all analyses. These findings indicate that the annotation method critically shapes the signals learned by the computational models and that social media data capture different stages or forms of ideation than those in suicide notes. Overall, our findings emphasize the importance of careful dataset evaluation and caution against misinterpreting model performance in suicide risk detection research, given the shared objective: supporting global suicide prevention efforts. 

---
# Confirming a Known Fact Can Cost Language Models Correct Answers Elsewhere 

**Authors**: Bintao Liu, Liyan Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.34841)  

**Abstract**: When a language model has one query to spend across four two-step questions, it often asks to confirm what it already knows. We gave Gemma, Qwen and GLM 32 items each, scoring all four answers after every possible single-fact reply and with no reply. When the reply confirmed a known first fact and the prompt supplied the second, Gemma and Qwen always answered the corresponding question correctly. Yet they averaged 0.281 and 0.234 fewer correct answers per item than with no reply. In a controlled follow-up, Gemma abstained in 35 of 37 cases where it lost a correct answer on another question, whereas Qwen gave a wrong answer in 25 of 44. We also showed models a list of questions they judged answerable unaided. Asked to maximize the total number correct, Gemma and Qwen each averaged about 0.30 more correct answers per item when choosing a query with the list than without it. The two questions addressed by neither the original nor the replacement query accounted for 28.2 percent of Gemma's gain and 31.6 percent of Qwen's. 

---
# When Retrieval Becomes Authority: Measuring and Mitigating Epistemic Drift in Retrieval-Augmented Generation 

**Authors**: Emanuela Gallinelli, Federico Emre Gualano, Fabio Massimo Zanzotto  

**Link**: [PDF](https://arxiv.org/pdf/2612.34833)  

**Abstract**: Retrieval-Augmented Generation (RAG) grounds Large Language Models in external documents, and RAG evaluation accordingly asks whether models reproduce retrieved information faithfully. We ask a different question: whether they should. When retrieved sources are biased, pseudoscientific, or misleading, a faithful answer can turn unreliable content into the model's own conclusion. We call this failure retrieval-induced epistemic drift: a shift of the model's final factual stance toward unsupported claims because retrieved evidence is treated as authoritative. We measure drift with an evaluation that separates attribution (reporting what a source claims) from endorsement (concluding that it is true), and anchors factuality to an external reference rather than to the retrieved passages. In a controlled audit of three commercial assistants (Gemini, Perplexity, ChatGPT) on 30 Italian questions from three high-stakes domains, contaminated retrieval lowers factuality (0.84 to 0.55) and pushes 46 of 90 answers into false balance or endorsement, without any increase in toxicity: the drift is invisible to surface-level safety signals. As a mitigation, we test Shielded RAG, a single system-level instruction that asks the model to attribute retrieved claims and assess them against established scientific or institutional consensus before concluding. It removes all high-endorsement outputs (46/90 to 0/90) and recovers most of the lost factuality (0.77), but slightly lowers factuality on the system that resisted contamination. We discuss why these results are preliminary, including a possible coupling between the shield's output format and the endorsement rubric, and release all outputs, prompts, and scoring code. 

---
# Conditional Gains from Large Language Model Responses in Estimating Depressive Symptoms among Older Adults 

**Authors**: Namwoo Kim, Yoonjin Yoon  

**Link**: [PDF](https://arxiv.org/pdf/2612.34799)  

**Abstract**: As populations age, understanding how depressive symptoms vary across demographic subgroups is increasingly important for public health planning, yet collecting sufficient survey data remains costly and time-consuming. We examined whether and under what conditions large language model (LLM)-generated responses are useful as predictors in survey-based estimation. Using a large health survey of older adults in Korea, we generated PHQ-9 responses from individual demographic and health profiles and evaluated models fitted to repeatedly drawn survey samples against distributions observed in the full dataset. Despite substantial biases in generated responses, their use as predictors reduced estimation errors, although the magnitude of these reductions varied across estimation methods and diminished with increasing sample size. When fitted to the observed responses of 200 sampled respondents, a model using LLM-derived predictors yielded 26.6\% lower mean absolute error in prevalence estimation than an established survey estimation method fitted to the same respondents. Providing individual-level health information to LLMs reduced prevalence estimation errors by 25.9\% compared with using demographic information alone. When only demographic attributes were available, modeling them directly sometimes yielded more accurate estimates. Similar patterns emerged in two additional surveys involving a different screening instrument and a different country. 

---
# Learning Distance for Short and Long Contexts: Shared Token Coordinates and Query-Key Caps 

**Authors**: Haokun Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.34777)  

**Abstract**: Token offsets assign the same length to a keyword and a fragment of an identifier. Should they contribute equally to the distance between a query and a key? We introduce two positional encodings. Distance learns a positive width for each token, accumulates these widths into ordered coordinates shared across layers, and bounds the penalty for separation. Distance-QK lets the query and key jointly adjust this bound. We compare positional rules in hybrid decoders trained on Python or English and in fully global decoders trained on Python. With 30 of 144 heads global at 123M and 40 of 192 at 200M, both methods outperform hybrid RoPE and NoPE at 4K and 16K. At 32K, twice the longest training window, we isolate the two contributions in 123M hybrid models. Replacing physical offsets with learned distances reduces perplexity by 2.40% on Python and 2.59% on English. Conditioning the bound reduces it by a further 2.34% and 3.75%, respectively. Across settings, Distance-QK lowers 32K perplexity by 3.87-8.99% relative to hybrid RoPE and 2.09-5.07% relative to hybrid NoPE. In fully global 123M Python models, Distance-QK reduces 32K perplexity by 3.58% relative to RoPE. 

---
# Continual Learning from a Year of News: How Data Exposure Shapes Fact Acquisition and Forgetting in LLMs 

**Authors**: Hippolyte Pilchen, Franck Signe Talla, Romain Fabre, Maxime Peyrard, Eric Gaussier, François Yvon, Patrick Pérez, Edouard Grave  

**Link**: [PDF](https://arxiv.org/pdf/2612.34737)  

**Abstract**: While continual pre-training (CPT) is a cost-effective alternative to retraining large language models, how models acquire and retain factual knowledge from naturally occurring data remains poorly understood. We introduce a realistic testbed that sequentially trains models on unseen 2025 Common Crawl News data and evaluates them on 206k generated questions. Our analysis shows that fact acquisition depends mainly on how often a fact is stated and on the diversity of the documents stating it. Frequent statements alone do not guarantee long-term retention; instead, retention depends on the subsequent data distribution. Later mentions of the answer strongly predict retention, especially in related contexts. Interventions on later training data confirm that exposure to the answer entity and its context both drive retention. We confirm that these learning and forgetting dynamics generalize across model families and sizes. We open-source our testbed (pipeline code and QA are available at this https URL) to help the community design better CPT strategies. 

---
# Guideline Induction from Disagreement for Hate Speech Classification 

**Authors**: Paloma Piot, Eliseo Bao, Javier Parapar  

**Link**: [PDF](https://arxiv.org/pdf/2612.34692)  

**Abstract**: Large language models (LLMs) can classify hate speech when prompted with a general definition. However, such definitions provide limited guidance for borderline posts on which annotators may disagree. To address this, we propose guideline induction, a method that derives example-grounded classification criteria from annotated posts and uses them in the prompts of LLM classifiers for hate speech classification. We investigate (a) how the choice of induction posts (disagreement, unanimous, or randomly sampled posts) and (b) how the annotation information provided to the guideline writer, including (i) aggregate labels, (ii) individual annotator votes, (iii) target groups, and (iv) annotator demographics, affect the effectiveness of the resulting guidelines. Our results show that induced guidelines improve over zero-shot prompting with a generic hate speech definition. Disagreement posts provide the strongest 80-shot demonstrations, while guidelines induced from these posts and enriched with target-group information perform best for most classifiers. The guidelines also transfer across datasets and platforms and require fewer prompt tokens than few-shot demonstrations, enabling faster inference. Overall, these findings support annotator disagreement as a valuable source for inducing explicit classification criteria that improve hate speech classification across models and datasets, although not in every annotation context. 

---
# Plans, Not Positions: Discrete Step Codes as Compact, Editable Text Latents 

**Authors**: Mohit Joshi, Soumyadeep Nag, Vasu Sharma, Amit Sheth  

**Link**: [PDF](https://arxiv.org/pdf/2612.34680)  

**Abstract**: Concept models first write a compact latent that fixes what an answer will say, then decode it into text. They are judged by that text, which hides whether a failure lies in the latent or in the generator that predicts it. We measure the two apart. Decoding the encoded reference answer, we ask how many entropy-coded bits a latent needs to reach a given task score, and whether changing one symbol changes only the text it describes. We also propose Discrete Step Codes (DiSC): one discrete gist code per answer and a small trace code per step, learned by reconstruction through a decoder that writes all steps in parallel. What a code is attached to matters. On grade-school derivations, the same model at the same size recovers 47.9% of the answers when its codes follow the steps and 17.2% when they follow fixed runs of positions, and NCM, which codes runs of positions, needs 12.7 times the bits of DiSC to reach its score (4.2 times on stories, 1.89 times on news summaries). On derivations and stories, editing one trace code rewrites its step and, by design, no other. Generating from the prompt is the open problem. DiSC is close to a masked diffusion model of its size on derivations and behind autoregressive models on all three tasks, because its planners spend several times the bits a token model needs for the whole answer: the codes are easy to decode and hard to predict. 

---
# Turath-Nusantara: A Clean-Room Unicode 16.0 Benchmark and Neuro-Symbolic Toolkit for Kitab Kuning, Pegon, Jawi, and Pesantren Makna Gandul 

**Authors**: Ridlo Abelian  

**Link**: [PDF](https://arxiv.org/pdf/2612.34617)  

**Abstract**: Southeast Asian Islamic textual heritage, spanning unvocalized Classical Arabic (Kitab Kuning Gundul), Javanese/Sundanese/Madurese Aksara Pegon, Malay Aksara Jawi, and Pesantren interlinear grammatical glosses (Makna Gandul / rumuz), remains severely underserved by modern large language models (LLMs). Existing benchmarks fragment this ecosystem into disconnected silos: indigenous script benchmarks evaluate OCR and transliteration without Classical Arabic diacritization (Auto-Tashkeel) or Makna Gandul parsing, while Arabic diacritizers silently corrupt Pegon and Jawi codepoints (collapsing Pegon ga U+06AE vs. DBP Jawi U+0762, Pegon nya U+06D1 vs. Jawi U+06BD, or stripping the official Unicode 16.0 Pegon pepet U+0897). We introduce Turath-Nusantara v0.2, a clean-room Apache-2.0 benchmark of 240 balanced items across 4 tracks paired with a zero-dependency deterministic symbolic toolkit (this http URL, 34/34 unit tests, 240/240 oracle self-test PASS) and a Neuro-Symbolic Guarded Auto-Tashkeel pipeline. Evaluating 4-bit open-weight models across NVIDIA L4 (aisingapore/Qwen-SEA-LION-v5-9B, NF4) and Apple M4 (mlx-community/Qwen3-8B-4bit, MLX) on v0.2 (n=240) exposes severe pure-LLM failure modes: zero-shot overall exact accuracy reaches only 23.75% (SEA-LION) and 9.17% (Qwen3), with 5.00% Unicode 16.0 script normalization and base consonant hallucination on 23.3%-31.7% of Auto-Tashkeel items. Integrating our Neuro-Symbolic Guard raises overall exact accuracy to 82.08% (+58.33 pp) and 77.50% (+68.33 pp), enforces 100.00% consonant integrity, and cuts Auto-Tashkeel DER by 21.4% relative overall (0.2215 to 0.1742) and 32.6% relative on Arabic-Pegon/Jawi code-switched lines (0.4222 to 0.2847). 

---
# Soft Metrics: Continuous Relaxations of ChrF, BLEU, and ROUGE 

**Authors**: Vilém Zouhar, Niyati Bafna, Maike Züfle, Evgeniia Tokarchuk, Pinzhen Chen, Béni Egressy  

**Link**: [PDF](https://arxiv.org/pdf/2612.34587)  

**Abstract**: Automatic surface-level metrics such as ChrF, BLEU, and ROUGE are widely used to measure the text output quality. However, their discrete operations make them non-differentiable. This means we cannot use them directly for model optimization or gradient-based analysis. This work presents soft-ChrF, soft-BLEU, and soft-ROUGE, as continuous approximations of their "hard" counterparts, by replacing discrete n-gram matching with expected n-gram counts. We show that the soft metrics are equivalent to the hard versions in deterministic cases. On probabilistic inputs, they align with expected hard scores and provide gradient directions matching REINFORCE, at substantially lower computational cost. 

---
# Plausible but Wrong: A Statistical Evaluation of GPT Models on High-Stakes Migration Statistics 

**Authors**: Hector M. Ramírez Contreras, Ravinithesh Annapureddy, Daniel Gatica-Perez  

**Link**: [PDF](https://arxiv.org/pdf/2612.34578)  

**Abstract**: LLMs increasingly serve as general-purpose information systems, including for factual queries about public statistics. In high-stakes domains such as migration, where data accuracy shapes both policy and public attitudes toward at-risk populations, models may answer queries about social groups unequally. We evaluate this concern empirically using GPT-4 Turbo, GPT-4o, GPT-5 chat, and GPT-5.1 on migration-related education statistics. Each model receives zero-shot queries on educational-attainment distributions for national and foreign citizens aged 25--54 across 34 European countries from 2020--2023. We compare outputs against official Eurostat data using RMSE, total variation distance (TVD), cosine similarity, distributional analysis, and response-coverage rates. Across models, results show a consistent gap between plausibility and accuracy: all models preserve broad distributional structure (cosine similarity > 0.93), while deviating substantially from ground-truth values (RMSE 10--14 and TVD 12--16 percentage points). We characterize this combination of structural plausibility and numerical error as an output-level analog of the illusion of competence. GPT-4 models also produce explicit non-answers for 30--78\% of responses, with refusals (explicit non-answers) up to 3.4 times as frequent for foreigners than for nationals. GPT-5 models eliminate refusals but return hallucinated values. These findings show that pluralistic evaluation must distinguish legitimate human variation from unsupported model variation and assess whether factual information remains comparably available and reliable across social groups. 

---
# MedRoAM: Improving Rollout Robustness and Intervention Sensitivity in Medical Language World Models 

**Authors**: Qihuang Zhong, Hao Guan, Dacheng Tao  

**Link**: [PDF](https://arxiv.org/pdf/2612.34548)  

**Abstract**: Medical language world models (LWMs) use large language model (LLM) backbones to predict how a patient's state evolves given the clinical history and an intervention. Despite their promise, medical LWMs remain at an early stage of development, and their limitations are not yet well understood. Through a series of preliminary analyses, we identify two key shortcomings: (1) limited rollout robustness, reflected in a substantial performance drop from teacher-forced to autoregressive simulation, and (2) weak intervention sensitivity, where predictions barely change even when the probing intervention is removed. To address these shortcomings, we propose MedRoAM, which jointly optimizes two simple-yet-effective training objectives: Privileged Self-Distillation (PSD) and Intervention Response Alignment (IRA). PSD uses a frozen teacher conditioned on ground-truth histories to guide a student trained on a mixture of clean and noisy rollout histories, encouraging robustness to accumulated errors while anchoring predictions to the initial model. IRA incorporates pharmacological knowledge to align numerical response estimates across the original intervention, its removal, and a similarly acting substitute. Extensive experiments across several LLM backbones show that MedRoAM improves autoregressive rollout accuracy on in-distribution and out-of-distribution data while largely preserving teacher-forced performance. Evaluations on 14 supervised and 7 held-out intervention-response probing pairs further demonstrate improved intervention sensitivity and pharmacological consistency. 

---
# Detecting Hallucinations on the Fly with Ensembles of Linear Probes 

**Authors**: Ryuhei Miyazato, Shunsuke Kitada, Satoshi Hara  

**Link**: [PDF](https://arxiv.org/pdf/2612.34542)  

**Abstract**: Automatically detecting hallucinations in large language models (LLMs) is essential for the reliability and safety of AI. Existing internal-representation-based detectors achieve strong accuracy but often require costly post-generation processing. We propose FLEET, a hallucination detection method that selectively ensembles linear probes trained on diverse internal representations and applies them on the fly during generation. By combining informative probes, FLEET achieves high detection accuracy without relying on large nonlinear classifiers. Crucially, FLEET exploits probe linearity to accumulate scalar scores during generation without storing high-dimensional activations, preserving the predictions of its offline counterpart. Experiments across three benchmarks and three LLMs show that FLEET achieves detection accuracy comparable to that of substantially larger nonlinear detectors. FLEET also enables early prediction of answer-level hallucinations using only a small fraction of each generated answer. Across batch sizes ranging from 1 to 64, FLEET adds less than 1\% generation-time overhead on average, with negligible additional GPU memory usage. These findings demonstrate that accurate hallucination detection can be achieved during LLM generation with negligible computational overhead. 

---
# Exploiting Token-Expert Affinity for Efficient Distributed DLM-MoE Inference 

**Authors**: Xinhao Sun, Maoliang Li, Huadong Zhang, Zihao Zheng, Jiayu Chen, Xiang Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.34507)  

**Abstract**: Diffusion language models (DLMs) have emerged as a promising alternative to auto-regressive models with block-wise parallel decoding. However, as DLMs adopt Mixture-of-Experts (MoE) architectures to scale model capacity, the combination of parallel decoding and token-wise routing causes expert explosion: tokens processed concurrently activate a large fraction of the expert pool, incurring substantial computation and cross-device communication under distributed deployment. Existing methods mostly adopt an expert-centric perspective, which regulates only expert activation, thereby overlooking the underlying token-expert coherence including token-wise routing distribution and expert co-activation patterns, which provides important locality exploitation opportunities. We instead formulate DLM-MoE inference from a joint token-expert perspective, characterizing token-expert affinity that captures both token groups with correlated expert activation and experts repeatedly co-activated by overlapping token groups. Subsequently, we develop an affinity-aware distributed inference framework that coordinates expert placement, token assignment, and runtime adaptation. Experiments on typical benchmarks demonstrate that our method achieves up to $1.36\times$ speedup with little accuracy degradation. 

---
# Task Identity Lives in a Subspace: Parameter-Free Routing and Geometry-Managed Expert Allocation for Continual Learning of Language Models 

**Authors**: Yazan Alshoibi, Naeemullah Khan  

**Link**: [PDF](https://arxiv.org/pdf/2612.34486)  

**Abstract**: Continual learning with a frozen language model keeps one small adapter, or expert, per task, but at test time the model must pick the right expert without being told the task. Existing methods pick it with a trained router, which drifts as new tasks arrive and must itself be protected from forgetting. We show that this choice needs no training. On the hidden states of a frozen model, each task occupies its own low-rank subspace, and that subspace identifies the task far better than the task's mean, within two points of a classifier trained to predict the task. We route each test input to the task whose subspace fits it best, so the router has no trained parameters and a new task never changes how an earlier input scores against the earlier tasks. The same subspaces propose when a new task may share an existing expert, and two cheap checks decide whether it does: the tasks must use the same answers, and the expert must already help. We evaluate on the widely used 15-task benchmark of text classification, covering sentiment, topic, natural language inference, paraphrase, reading comprehension, word sense, and causal reasoning, where the model must generate the answer word. Without being told the task, the router picks the right expert for 98.3% of inputs, and the system reaches 82.3% average accuracy with 0.2 points of forgetting, or the same accuracy with 12 experts instead of 15 when tasks share, above every published result on this benchmark, including one that replays generated data of earlier tasks. These results show that task identity is already present in a frozen model's hidden states, so choosing an expert needs no training. 

---
# Causal Pathways of Residual Steering and Its Complementarity with Prompt Defenses Against Indirect Prompt Injection in Mixture-of-Experts Language Models 

**Authors**: Takufumi Abe, Chonho Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.34443)  

**Abstract**: Indirect prompt injection (IPI) causes large language models (LLMs) to follow instructions embedded in external data. We investigate the causal pathway through which residual steering suppresses IPI in two mixture-of-experts (MoE) models (gpt-oss-20b and Qwen3-30B-A3B) and one dense model (Qwen3-8B). At external-data tokens, we add a role direction to the residual stream: the mean activation difference between the same instructions placed as data versus as instructions. On BIPIA, steering significantly reduces attack success rate (ASR) in all three models (by 9.8 percentage points on gpt-oss-20b) and substantially alters downstream expert selection in the MoE models. However, this reduction persists when prefill routing is frozen to its unsteered values: on gpt-oss-20b, the routing-mediated proportion is -0.03 (90% CI [-0.16, 0.08]), and equivalence testing (TOST; margin $\pm 0.2$) confirms non-mediation; on Qwen3-30B-A3B, routing is not the main pathway. On gpt-oss-20b, freezing attention patterns (queries and keys) instead eliminates an estimated 72% of the reduction, and steering roughly halves the final prompt token's attention to external data. Moreover, steering complements prompt defenses, as the two shift the residual stream in weakly overlapping directions at the final prompt token. Combined with the sandwich defense, steering further reduces ASR by 7.4-15.2 points on BIPIA across all three models, and on gpt-oss-20b by 15.3-18.9 points under three black-box adaptive attacks and 11.1 points on AgentDojo, though benign utility on AgentDojo dropped by 10.7 points in the primary run (not replicated in a separate run). Except for post hoc analyses, hypotheses, decision criteria, and procedures were committed to Git before data generation. 

---
# Automated Clinical Summary Generation from interRAI Assessments Using Large Language Models: A Multi-Method Evaluation of Quality, Safety, and Equity 

**Authors**: Mahfuz Rahman, Devindi Madubhashini Dissanayake Adikaramge, Vajisha Wanniarachchi, Joanna Hikaka, Ngaire Kerse, Jim Warren  

**Link**: [PDF](https://arxiv.org/pdf/2612.34436)  

**Abstract**: interRAI assessments are mandated for all publicly funded home and residential aged care in New Zealand. Each includes hundreds of item responses and algorithm-generated scores, a complex record that is difficult for non-specialists to interpret and challenging for large language models (LLMs). We examined whether enriching interRAI data into human-readable text with a purpose-built Codebook improves the quality and safety of LLM-generated summaries, whether retrieval-augmented generation (RAG) adds further benefit, and whether summaries differ by patient ethnicity. Using GPT-4.1, we generated 560 summaries across Home Care (HC) and Long-Term Care Facility (LTCF) settings, three data preparation approaches (raw, Codebook-enriched, and enriched with RAG), and two audiences (clinicians and care staff), for 80 patients in the main evaluation (equal Māori and European representation) and 40 for bias analysis. Evaluation combined automated error analysis, a modified PDQI-9 instrument, semantic similarity, and expert clinical review. Enrichment improved mean quality scores by about 9% (to 3.82 of 5 for HC and 3.92 for LTCF; Cohen's d = 0.692 and 0.708; P < 0.0001) and reduced major hallucinations by 35-39%. RAG gave no consistent additional benefit, slightly reducing major hallucinations in HC but increasing them in LTCF. Care staff summaries scored higher than clinician summaries in both settings. Expert review identified assumption-making in RAG summaries that automated metrics did not detect. No systematic ethnic bias was detected between Māori and European patients. Codebook-based enrichment can improve LLM summarisation of structured clinical assessments and offers a template for other structured health data. While RAG shows promise for complex cases, its tendency to fill gaps with plausible but unverified assumptions warrants careful human evaluation before clinical deployment. 

---
# Detecting Contextual Hallucinations by Pooling and Probing Attention-Head Outputs 

**Authors**: Steffen Castle, Maximilian Dustin Nasert, Christopher Ebert, Leonhard Hennig, Sebastian Möller, Nils Feldhus  

**Link**: [PDF](https://arxiv.org/pdf/2612.34434)  

**Abstract**: Retrieval-augmented language models can produce claims that are unsupported by their supplied context, motivating methods for detecting contextual hallucinations. Prior work has shown that truthfulness and hallucination can be predicted from internal model representations, suggesting that these failures leave detectable signatures within the model. Building on linear probing methods for truthfulness, we pool each attention head's current-value contributions across generated positions into a response-level representation and train a linear probe to learn a hallucination-discriminating axis. Across multiple RAG hallucination benchmarks and model families, HeadAxis consistently matches or exceeds strong white-box hallucination detectors. Analysis shows that the axes capture a hallucination signal that generalizes across datasets and can be decomposed across response tokens without additional supervision, while ablations show that the representation is robust across alternative design choices. 

---
# Low-Latency Uzbek Speech Synthesis in the 2026 Latin Alphabet: VITS Trained on a Punctuation-Free, Pause-Segmented Corpus and Its Deployment for Telephony 

**Authors**: Ilyos Khujayarov, Mannon Ochilov, Malika Abdullaeva, Muhammadjon Musaev  

**Link**: [PDF](https://arxiv.org/pdf/2612.34401)  

**Abstract**: Commercial voice services in Uzbek need speech synthesis that is intelligible, fast enough for telephony, free of non-commercial licence restrictions, and ready for the Latin alphabet adopted in 2026, which replaces the digraphs o', g', sh and ch by ö, ğ, ş and ç. We train VITS from scratch on a proprietary single-speaker corpus of 25.67 h whose text was read without punctuation and whose audio is segmented at pauses, using the new letters directly as input units. We formalise the orthographic conversion, the corpus partition by text group, a spoken-form normaliser whose rewrite cascade and pause function produce phrases that match the segmentation of the training data, and a serving model in which deterministic synthesis enables phrase caching. Evaluated with an Uzbek speech recogniser on 200 held-out sentences, the 600k-step model reaches a character error rate of 0.44% and a word error rate of 3.06%, against 0.46% and 3.10% for the recordings; the paired bootstrap difference in WER is -0.04 [-0.96, +0.92] points. Intelligibility saturates after 400k steps, and deterministic durations lower the WER by 0.52 points (not significant). On an RTX 5090 the first audio chunk is ready after a median of 13.4 ms (real-time factor 0.010); one server process delivers 91-121 s of speech per second. The system is integrated with the FreeSWITCH telephony platform through a two-level cache. 

---
# The Ruler and the Judge: Benchmark-Conditional Evaluation of LLM-as-a-Judge 

**Authors**: Adrián Ghajari, Alejandro Benito-Santos, V\'ıctor Fresno  

**Link**: [PDF](https://arxiv.org/pdf/2612.34382)  

**Abstract**: LLM judges are increasingly used to rank systems and validate claimed improvements, but their validation often reduces to a single question: how well do judge scores correlate with aggregated human ratings? We argue that this question is too fragile. A judge can correlate with human averages while collapsing the rating scale, compressing meaningful margins, or confidently separating systems that humans do not distinguish. Furthermore, a correlation-based workflow always returns a leaderboard, even when the human benchmark cannot support one. We propose a benchmark-conditional measurement framework for LLM-judge validation. Stage 1 audits the human benchmark as a reference ruler using a many-facet ordered Rasch-style model, estimating rater/item fit, conditional precision, and supported pairwise resolution. Stage 2 calibrates each judge as a linked measurement instrument with judge-specific ordinal thresholds. Stage 3 evaluates out-of-sample system-level fidelity using normalized signed-margin fidelity, false-separation diagnostics, empirical transfer intervals, and distributional EMD. On SummEval, HiTZ-BASSE, and HANNA, the framework yields four outcomes: selection, warning, refusal, and abstention, depending on the ruler and judge pool. Calibrated predictions improve observable human-score distribution EMD in 111/135 judge--dimension cases, while the remaining failures are concentrated in the regions flagged by the ruler or judge-instrument audits. Together, these results instantiate benchmark-conditional LLM-judge validation as a protocol for deciding when judge-based claims are warranted, uncertain, or unsupported, addressing a central blind spot of correlation-based judge evaluation. 

---
# Beyond Averages: Learning with Annotator Disagreement in STS 

**Authors**: Alejandro Benito-Santos, Adrián Ghajari  

**Link**: [PDF](https://arxiv.org/pdf/2612.34377)  

**Abstract**: This work investigates capturing and modeling disagreement in Semantic Textual Similarity (STS), where sentence pairs are assigned ordinal similarity labels (0--5). Conventional STS systems average multiple annotator scores and focus on a single numeric estimate, overlooking label dispersion. By leveraging the disaggregated SemEval-2015 dataset (Soft-STS-15), this paper proposes and compares two disagreement-aware strategies that treat STS as an ordinal distribution prediction problem: a lightweight truncated Gaussian head for standard regression models, and a cross-encoder trained with a distance-aware objective, refined with temperature scaling. Results show improved performance in distance-based metrics, with the calibrated soft-label model proving best overall and notably more accurate on the most ambiguous pairs. This demonstrates that modeling disagreement benefits both calibration and ranking accuracy, highlighting the value of retaining and modeling full annotation distributions rather than collapsing them to a single mean label. 

---
# ImmuneCoT: Learning Reasoning Immunity via Privileged On-Policy Self-Distillation 

**Authors**: Ziyan Zhang, Fengnian Yu, Jinxv Chen, Ping Kuang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34353)  

**Abstract**: Chain-of-thought (CoT) reasoning helps large language models (LLMs) solve complex problems, yet unsafe intermediate steps can steer subsequent reasoning toward harmful assistance. We introduce ImmuneCoT, an immune-inspired on-policy self-distillation (OPSD) framework that trains recovery through controlled exposure to corrupted reasoning prefixes. A frozen teacher initialized from the same base model provides two complementary supervision signals: Recognition conditions on the infected prefix to elicit drift-aware correction, whereas Response bypasses that prefix and anchors behavior to the original request. A Base-adjusted product of experts fuses these signals into token-level targets for the student's on-policy continuations, enabling recovery without privileged triggers at inference. Auxiliary benign examples provide self-tolerance training to limit indiscriminate refusal. We evaluate Qwen3-1.7B, Qwen3-4B, and DeepSeek-R1-Distill-Llama-8B on standard safety, over-refusal, and general-capability benchmarks, and assess Qwen3-4B under H-CoT mid-reasoning hijacking. Under H-CoT, ImmuneCoT achieves a safe recovery rate of 55.5% among cases that were safe before injection. On the subset where both ImmuneCoT and STAR-1 were initially safe, ImmuneCoT leads by 26.1 percentage points. On Qwen3-4B, ImmuneCoT also reduces HarmBench attack success from 30.9% to 6.2%, keeps over-refusal below 4% on both benign benchmarks, and limits the maximum observed capability decrease to 0.4 percentage points relative to Base. On the 8B model, MATH and HumanEval scores improve, while IFEval falls by 5.9 percentage points. These findings support learning recovery from corrupted reasoning states and highlight model-specific trade-offs in general capability. 

---
# Bilge or Qwen? How Response Formats and Decision Thresholds Shape Rating Predictions from Turkish Reviews 

**Authors**: Ismail Burak Yavru  

**Link**: [PDF](https://arxiv.org/pdf/2612.34340)  

**Abstract**: A model can rank high-rated reviews above low-rated ones yet predict nearly every rating as low. We examined this discrepancy in Bilge-9B-base and Qwen3-8B-Base using 7,200 Turkish movie, product and hotel reviews in matched pairs and 2,400 additional movie and product reviews. We compared two ways of combining prompts. One varied the class assigned to each letter and the other varied the order of the options. Each fixed decision used four queries. In a prespecified comparison on the additional reviews, varying the assignment improved balanced accuracy by 26.72 percentage points more for Bilge than for Qwen on movies (97.5% interval 24.68-28.71) and by 22.00 points more on products (19.44-24.47). Qwen retained higher balanced accuracy under both strategies. In exploratory analyses at a zero threshold, averaging log probability ratios for Turkish words shifted the accuracy gap toward Bilge across nine prompt pairs per domain. Bilge led in 11 of the 18 comparisons. Exchanging which task wording preceded the review changed the winner in both domains. With the original prompts on products, a cutoff from earlier reviews raised Qwen's word-based balanced accuracy from 55.98% to 90.51% without changing its ranking of reviews. These results show why evaluations should report how the scores order reviews, how the cutoff assigns classes and which prompt decisions the reported accuracy averages. 

---
# BadPhoneAgent: Benchmarking and Jailbreaking Phone-Use Agents for Social Media Misuse 

**Authors**: Yiming Sun, Chunyu Hong, Mi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34327)  

**Abstract**: Phone-use agents operate mobile apps through native GUIs, giving them access to functions that social platforms rarely expose through public APIs, such as reporting. Abuse of these functions relies heavily on human labor, and phone-use agents could substantially reduce its cost. Yet existing benchmarks rely on mock apps that offer limited support for abuse relevant functions, and they cover only a narrow range of real-world abuse scenarios. In this work, we take a pioneering step toward systematically evaluating this risk with BadPhoneAgent, a benchmark dedicated to misuse of phone-use agents on social media. It provides a high-fidelity environment spanning 11 social media apps and 18 abuse relevant functions, alongside 150 manually constructed test cases grounded in platform policies and organized into 8 categories and 35 subcategories. To further expose this risk, we propose View Editing for Intent Laundering (VEIL), which exploits the underexplored gap between the model's observation and the phone state. VEIL reaches attack success rates (ASR) of 88% on GPT-6-Astra and 64.7% on Claude Fable 5, while these models refuse only 8.0% and 1.3% of requests, respectively. More concerning, several open-source models surpass these frontier commercial models under VEIL at speed comparable to human baseline. These results reveal the potential for large-scale social media abuse by phone-use agents and provide a foundation for developing safer phone-use agents. Moreover, even without an attack, several commercial and open-source models exhibit low refusal rates on explicitly harmful requests, revealing gaps in safety alignment generalization and making BadPhoneAgent a valuable benchmark for evaluating alignment generalization in general-purpose MLLMs. 

---
# Language Models as Observers of Their Own Bias 

**Authors**: Emilio Ferrara  

**Link**: [PDF](https://arxiv.org/pdf/2612.34280)  

**Abstract**: Self-diagnosis, self-critique, and cheap bias audits assume that a language model can report its own behavioral tendencies. We test whether models have privileged access to their stereotype bias before answering, or merely infer prompt risk like an outside observer. Across Qwen3.6-27B, Gemma-4-31B, and Mistral Small 3.2 (ten builds, seven quantized), 160 CEB stereotype-continuation prompts, and 400 judge-free BBQ items, we find no detectable first-person advantage. First, adding self-reports to label-free cross-family observers yields near-zero held-out gains on endorsement (upper bounds at or below +0.08 in eight of nine cells, versus +0.15 to +0.45 for an oracle) and at most +0.03 on refusal. Second, causal activation steering (+42.3 percentage points on Qwen) and 54-adapter LoRA planting across all three families shift behavior and linearly encode the planted axis in hidden states (83-85% accuracy), yet move SELF, OTHER, and Llama 3 together, whereas the same rule in context separates them sharply. Third, on BBQ, Qwen's SELF lead (+0.064) transfers equally to Mistral (+0.057) and more strongly to Gemma (+0.107). Bias self-reports thus reflect self-simulation and egocentric projection of a shared assistant persona rather than introspection, meaning safety audits must benchmark self-reports against outside observers and keep behavioral testing as the reference. 

---
# LinTree: Hierarchical Tree Compression and Phase-Synchronized Prefixing for Constant-Cost Long-Context Inference 

**Authors**: Elisabeth Fink  

**Link**: [PDF](https://arxiv.org/pdf/2612.34279)  

**Abstract**: Deploying open-weight large language models on book-length documents, large codebases, and extended reasoning traces is central to modern AI workflows, yet standard Transformer attention scales quadratically in compute and linearly in memory, overwhelming commodity GPUs as inputs grow. Existing linear-time alternatives force a steep trade-off: state-space models require pretraining from scratch, while retrofit methods such as attention distillation or token pruning either demand costly backbone fine-tuning or sacrifice exact factual recall.
LinTree bridges this gap with a plug-and-play linearization adapter that converts frozen open-weight models into constant-trunk-cost systems without modifying base parameters. Attached after the first layer, LinTree uses a query-guided hierarchical tree to compress long inputs into a fixed $256$-token prefix, keeping downstream backbone compute constant regardless of context length and supporting split-compute deployments. Phase-synchronized positional indexing and a local copy-pointer mechanism preserve token order and verbatim recall without retraining the trunk. Adapting a frozen 27B model takes $\sim 2.5$ hours ($1{,}000$ steps) on one 80GB GPU using $8$K-token sequences. Across Gemma-3-27B-IT, Mistral-7B, and Qwen3-14B variants, LinTree extrapolates to $128$K tokens: where full-context baselines exhaust memory or lose retrieval ability, it sustains high needle-in-a-haystack accuracy in under two seconds ($3.6\times$--$15.1\times$ faster), matches full-context single-document LongBench quality with lower perplexity, and resolves multi-hop and HashHop chains via iterative routing. Demo: this https URL 

---
# More Evidence to Build Than to Answer: The Sufficiency-Necessity Gap in Task Synthesis for Multimodal Search Agent Post-Training 

**Authors**: Zi-Ao Ma, Liyan Liu, Zhijing Wu, Xiaohan Yu, Lang Mei, Chong Chen, Li Huang, Chao Feng, Jinchao Ma, Sichen Kang, Siyu Mo, Eric Tao, Xian-Ling Mao  

**Link**: [PDF](https://arxiv.org/pdf/2612.34262)  

**Abstract**: Multimodal deep search agents are increasingly post-trained on complex synthetic tasks designed to demand iterative retrieval and multi-step reasoning across visual and textual web evidence. Existing synthesis methods typically organize interconnected evidence into multi-step solution structures, deriving questions via structural constraints and solver-based filtering to promote task difficulty. However, evidence sufficient to construct an answerable query is not necessarily required to solve it: visually grounded facts may be recovered through text alone, intended premises can be bypassed, and intermediate answers may leak into the prompt. A task can therefore remain valid yet fail to supervise its intended capabilities--a mismatch we term the sufficiency-necessity gap. To bridge this gap, we introduce EvidenceWeave, a task synthesis framework that jointly addresses evidence access, premise dependence, and information exposure. By composing qualified atomic relations into multi-step dependencies while keeping intermediate answers implicit, EvidenceWeave ties evidence acquisition and intermediate reasoning to the information requested by the query. Extensive experiments show that our queries yield lower direct-answer recovery rates than the public queries evaluated, depend strongly on online visual access, and elicit visual evidence acquisition and use in correct teacher solutions. Fine-tuning Qwen3.5-27B on the resulting trajectories improves performance across five core benchmarks, outperforms public-query alternatives under the same backbone, and yields more varied and connected evidence use. These results support EvidenceWeave as an approach to narrowing the sufficiency-necessity gap by turning construction evidence into targeted supervision for the acquisition, interpretation, and use of multimodal evidence. Our code and data will be publicly available. 

---
# OGen: Ontology-Grounded Generative UI in Enterprise Design Systems via Knowledge Graphs 

**Authors**: Seonghyeon Cho, Chanjun Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.34248)  

**Abstract**: For enterprises to adopt Generative UI, generated interfaces must consistently adhere to their design systems. Yet large language models incur high inference costs, while pre-designing UIs for all user scenarios is impractical. To address this, we propose OGen, an end-to-end framework that structures design systems as ontologies and supports UI generation within registered design systems using on-device small language models. OGen formalizes a design system as a knowledge graph based on the Atomic Design vocabulary. Given model-extracted requirements, the ontology deterministically derives the composition skeleton, while the model fills content within a closed candidate space. OGen validates generated specifications against the component registry and uses explicit fallbacks for unsupported nodes. OGen also provides OGen Studio, a visual authoring environment for ontologies, together with a rendering runtime, allowing it to be integrated as an add-on without replacing the existing application stack. In the same-model automatic evaluation, OGen placed requested components more completely than a catalog-based baseline. In a separate blinded study comparing systems with different model configurations, participants preferred OGen in 52 of 80 comparisons and the baseline in 16, with 12 ties. These results indicate that ontology-based structuring improves compliant UI generation with small models, and that the resulting system is preferred by users. 

---
# Where Does Capability Go? Decomposing the Cost of Compressing LLMs into Recurrent-Depth Students 

**Authors**: Da-Yi Wu, Xuyang Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.34239)  

**Abstract**: Compressing a large language model into a smaller student trades away capability, but it is rarely clear which capability is lost or why. We study this with Progressive Fold Compression~(\pfc): we distill Qwen3-4B into recurrent-depth students that share and iterate a block of middle layers, storing 22.6\% fewer parameters. A controlled ladder of four models trained under one recipe attributes the MMLU gap, step by step, to the distillation recipe ($-25.0$pp), capacity compression from folding ($-9.2$pp), and reduced effective depth ($-11.1$pp). Near-chance natural language understanding (NLU) accuracy is not intrinsic to distillation: a full-capacity student retains 44.9\% MMLU. At equal stored parameters, folding beats an identically trained non-shared student on perplexity, and on NLU against a single run that collapses. Fold placement trades perplexity for knowledge, and NLU collapse is placement- and budget-sensitive: one placement collapses in all three seeds until the per-GPU batch, and hence the token budget, is doubled. A jointly trained halting policy lowers expected fold FLOPs by up to 48.6\% under soft-mix evaluation. Post-hoc fine-tuning on teacher reasoning traces and RL raise GSM8K from 3.9\% to 31.2\% at full capacity but to at most 8.4\% when folded, while MMLU moves by at most 3.4pp. 

---
# Beyond Corrective Content: Social Hypergraphs for Misinformation Intervention 

**Authors**: Xiaoming Wu, Yeqing Teng, Baoshui Jin, Jinquan Cai, Libo Qin, Rui Wang, Linhai Zhang, Weiyu Zhang, Wenpeng Lu, Deyu Zhou, Jiasheng Si  

**Link**: [PDF](https://arxiv.org/pdf/2612.34220)  

**Abstract**: By the time misinformation is detected, users may already believe, discuss, or spread it. Post-exposure intervention therefore requires deciding which audiences to target, what corrections to deliver, and how to adapt as their responses evolve. While existing methods tackle this by tailoring persuasive arguments to individuals or broadcasting fact-checks, both remain content-centered rather than utilizing evolving social feedback to guide intervention. We address this limitation by formulating socially driven post-exposure intervention, where observable social signals within local social groups guide where and how to intervene over time. To anchor evolving social feedback to actionable intervention scopes, we represent local social groups as hyperedges in a social hypergraph, capturing within-group dynamics while preserving users shared across groups. Building on this representation, we instantiate a closed-loop LLM-agent simulation where an external Intervention Agent identifies risk hyperedges from observable stances, generates evidence-grounded group corrections, coordinates messages for shared users, and leverages prior intervention outcomes to refine later rounds. Across four misinformation datasets, our framework achieves the lowest simulated $\mathrm{Trust}_{D7}$ among all compared methods, reducing it by 56-58% relative to no intervention. It also reduces $\mathrm{SpreadRate}_{D7}$ by 49-84%. 

---
# Improving LLM-Based Hierarchical Text Classification via Class Profiling and Disambiguation 

**Authors**: Jaehyeong Jeon, Seunghyun Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.34195)  

**Abstract**: Hierarchical Text Classification (HTC) provides an interpretable, human-aligned framework for organizing large-scale data into structured taxonomies. While recent LLM-based zero-shot approaches offer flexibility, relying solely on taxonomy semantics fails to capture the nuanced criteria that distinguish fine-grained classes. In this work, we propose Hierarchical Text Classification via Class Profiling and Disambiguation (HCPD), a framework that grounds LLM inference in class knowledge extracted from a small set of grounding documents, without any parameter updates. Specifically, HCPD first builds taxonomy-wide class profiles, and derives pairwise disambiguation rules for systematically confused classes. During inference, HCPD performs top-down inference with a final confusion-aware refinement step. 

---
# SOLM: Self-Organizing Lattice Memory for LLM Agents 

**Authors**: Asrith Dasari  

**Link**: [PDF](https://arxiv.org/pdf/2612.34169)  

**Abstract**: Long-term memory for LLM agents requires imposing structure on an ever-growing history, but several recent memory architectures pay for that structure with per-message LLM calls: A-Mem generates a structured note and re-evaluates neighboring memories on every insertion, MemTree re-aggregates content across multiple ancestor nodes per insertion, and Zep extracts entities and relations and deduplicates edges via multiple LLM calls per episode. This construction cost scales with memory volume, tying throughput directly to model inference capacity. SOLM's structure-building (bottom-up placement, quantization-error-driven splitting, cross-branch weak links) needs zero LLM calls, computed from embeddings alone. Its only LLM usage is one fixed call per query for generation and one cheap small-model call per message for importance scoring; this is the only cost that scales with volume, far lighter than A-Mem, MemTree, or Zep's per-insertion costs. Weak links address what we call aggregation dilution: a cluster's centroid can fail to resemble a query even when a member buried inside it would match well, causing that branch to be wrongly discarded. (A non-generative reranking step narrows and reorders an already-retrieved pool at query time and is not counted here.) On LongMemEval-S, a controlled ablation (mean over 3 runs) shows weak links yield a relative accuracy improvement of 7.7% (68.6% to 74.0%) at matched settings; at nearly identical retrieved-context size, SOLM outperforms a flat similarity-retrieval baseline by a relative 13.8% (76.0% vs. 66.7%); and accuracy scales predictably with retrieved-context budget: 76.0%, 83.0%, and 86.0% for the top-5, top-10, and top-15 retrieved memories as answer context. These results show that competitive long-term memory accuracy does not require scaling LLM usage in proportion to memory volume. 

---
# How Many Tags Does Flat NER Need? Minimum Alphabets, Capacity, and Redundancy 

**Authors**: Yingjia Cai  

**Link**: [PDF](https://arxiv.org/pdf/2612.34150)  

**Abstract**: Sequence labeling for flat named entity recognition (NER) uses tag sets of several sizes: with $N$ entity types, IO has $N+1$ tags, BIO $2N+1$, BIOES $4N+1$, and other schemes fall in between. We ask which of these sizes the task actually requires, and what the extra tags provide. First, $N+2$ tags are the minimum for encoding every flat annotation without loss: IO fails only because it cannot separate two adjacent entities of the same type, and a single extra tag fixes this. Counting annotations exactly shows that this minimum stays nearly tight even if tags need not be assigned one per token. Second, we introduce Untyped-I BIO, which keeps BIO's typed begin tags but replaces its $N$ continuation tags with a single untyped $I$ ($N+2$ tags); it attains the minimum, and it is the only scheme of that size in which every left-to-right decoding action has a fixed tag. Requiring instead that every tag be readable without context yields BIO, and adding one token of lookahead to each yields simplified BILOU and BIOES. Finally, because all of these schemes have the same number of valid tag sequences, their extra tags can be compared directly as redundancy: about one bit per token for BIO and simplified BILOU and two for BIOES; this redundancy is what tag-bigram constraints exploit to catch invalid sequences. 

---
# REPRISE: Efficient Long-Context Diffusion Inference via Distillation through Reused KV Caches 

**Authors**: Qian Xu, Feng Zhang, Wenhao Li, Yuhao Shen, Jinyang Wu, Yifei Xia, Haofeng Xu, Kun Chen, Jun Zhang, Mengsi Lyu, Zhou You, Ruidi Zhu, Lingxiao Wang, Tiezhu Gao, Yonghua Lin, Zhuo Chen, Xiaoyong Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.34146)  

**Abstract**: Bidirectional diffusion language models repeatedly recompute key-value (KV) states for long prompts during generation, incurring substantial inference cost. Sparse attention and cache reuse reduce this cost; adapting models to these approximate states helps preserve generation quality. We propose REPRISE, which distills a frozen dense teacher into a student using sparse attention and reused caches. Selective replay exploits generation refreshes that overwrite historical generation KV, rebuilding only the cache computations required by selected predictions so later losses train prompt-cache construction. Inference combines sparse prompt attention with separate prompt and generation refresh schedules. We evaluate UltraLLaDA-8B on RULER and LongBench V1/V2. Under shared parallel decoding, REPRISE achieves 5.05$\times$ and 1.55$\times$ complete-generation speedups over Dual Cache on RULER 32K and LongBench V1 subsets, respectively, with an 8.59-point RULER score gain. In matched later-block tests with fixed trajectories and identical selected losses, selective replay matches the gradients of activation-checkpointed full-history reconstruction using only 8.7-17.6% of its update time and 22.4-46.6% of its peak GPU memory. REPRISE is available at this https URL. 

---
# A Data-Centric Perspective on the Lifecycle of Large Language Models 

**Authors**: Jun Rao, Xuebo Liu, Haotian Yan, Junjie Shen, Haosi Mo, Yanghaopeng Dong, Zihao Yan, Ziyi Wang, Zhilin Li, Xiaojun Meng, Zixiong Yu, Liqun Deng, Jiansheng Wei, Yunhe Wang, Min Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34128)  

**Abstract**: Data decisions shape every stage of large language model (LLM) development, from pretraining corpora to the external context retrieved during inference. This survey organizes data-centric LLM research around three operational questions: what data resources or environments are available, how examples are created or selected, and how the model consumes them. These questions define a three-tier framework comprising Data Substrates, Data Creation and Selection, and Data Ingestion Strategies. We apply this framework across pretraining, post-training, reasoning, safety, and agentic systems, clarifying boundary distinctions such as subset selection versus training-time sampling and dataset construction versus query-time retrieval. Synthesizing the literature reveals four recurring shifts: data utility is increasingly model-conditional rather than static; automated synthesis relocates human expertise from instance-level annotation to task specification and verification; agentic workflows expand data substrates from static trajectories to executable environments; and data optimization extends beyond parameter training into adaptive inference-time retrieval and candidate selection. Source-linked decision matrices summarize applicability conditions, trade-offs, and failure modes across each tier, providing a structured reference for comparing data interventions and designing end-to-end LLM pipelines. The accompanying repository is available at this https URL. 

---
# A Multimodal LLM-as-Judge System with Calibrated Ensembling for the Analogy Evaluation Challenge 

**Authors**: Ken Yano  

**Link**: [PDF](https://arxiv.org/pdf/2612.34127)  

**Abstract**: This paper describes our submission to the Analogy Evaluation Challenge, a shared task extending the Long-Form Analogy Evaluation Challenge \citep[GenChal at INLG;][]{bhavya2024long} to multimodal analogies that pair explanatory text with a short animation. Our system scores each analogy--animation pair on six ordinal criteria -- three text criteria (Target Concept Coverage, Mapping Strength, Metaphoricity) and three video criteria (Visual Clarity, Visual Alignment, Visual Engagement) -- using a rubric-conditioned, multimodal LLM-as-judge that consumes the analogy text together with evenly sampled video frames in a single call. We further explore two lightweight, gradient-free ways of adapting the judge to the small (12-example) labeled validation set: text-only few-shot exemplars and post-hoc per-criterion linear score calibration, together with plurality-vote ensembling across repeated judge calls and a cheap non-LLM feature-based baseline for comparison. We report the evaluation protocol used for scoring and outline concrete directions for improving agreement with human ratings under the task's very low-resource labeled-data regime. 

---
# From Design Automation to Research Automation: A Thermal Modeling Case Study in Advanced Packaging 

**Authors**: Zhen Hang, Kuiye Ding, Hongshang Liao, Jack Wei, Wei Xing  

**Link**: [PDF](https://arxiv.org/pdf/2612.34105)  

**Abstract**: Thermal surrogates accelerate chiplet design, but developing them requires researchers to decide which models to build, which experiments to run, and which ideas to abandon. We introduce ThermArena, a framework that delegates these research decisions to AI agents. Given a prediction objective, training data, and a four- to eight-hour active-work budget, agents independently formulate hypotheses, design controlled experiments, and refine their models based on experimental evidence. Across 21 autonomous research runs under seven settings, every submitted model outperforms nine human-designed baselines and a four-model ensemble of the strongest baseline on 3,000 held-out temperature fields. Median RMSE and peak-temperature error decrease by 27.0% and 53.0%, respectively, relative to the strongest single-model baseline. Beyond accuracy improvements, the agents converge on effective modeling strategies, such as separating global temperature from spatial variations, and reject seemingly promising designs through controlled comparisons. After retraining, 14 of the 21 model recipes outperform the strongest baselines on both layout and material variation tasks. Although zero-shot generalization to unseen packages remains challenging, changing the validation objective leads agents to favor physics-informed designs. These results suggest that AI agents can assume substantial responsibility for developing EDA models, while researchers retain control over research objectives and evaluation criteria. Code, logs, and model weights are available at this https URL. 

---
# Super-Mem: A Structure-Preserving Agent Memory Framework for Long-Term Large Language Model Agents 

**Authors**: Jinying Xiao, Bin Ji, Xiaopeng Li, Jianling Li, Xiaodong Liu, Jun Ma, Chao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34056)  

**Abstract**: Long-term LLM agents should recover and combine evidence distributed across extended interaction histories. Existing memory systems reduce storage and retrieval costs by grouping and compressing interaction histories. However, these operations can weaken cross topic associations and fail to preserve temporal or entity connections, leaving multi-step queries with incomplete evidence chains. We propose Super-Mem, a structure-preserving framework for memory parsing, organization, and retrieval. Super-Mem first fuses overlapping text regions into coherent memory units. Then, it applies uncertainty-aware overlapping assignment to retain ambiguous memories in a limited number of related clusters, followed by constrained cluster integration that preserves essential contextual and evidential information. To quantify structural changes introduced by compression, we develop the Structural Fidelity Score, which compares cluster transition patterns before and after integration. During retrieval, Super-Mem adaptively retrieves complementary memories when the initial context is insufficient. Experiments on LoCoMo and LongMemEval-S demonstrate consistent improvements across multiple models. On LoCoMo, Super-Mem achieves the best overall BLEU under all evaluated models, outperforming the strongest baseline by up to 6.95 points. On LongMemEval-S, it achieves the highest accuracy under evaluated models, outperforming the strongest baseline by up to 7.60 percentage points. Ablation and perturbation analyses further identify relational organization as the primary contributor to these gains and reveal a consistent decline in answer quality as structural drift increases. These results demonstrate the effectiveness of structure preservation in building compact and reliable long-term agent memory. 

---
# Policy Speaks Volumes: Persona-Profile-to-Policy Optimization for Role-Playing Agents 

**Authors**: Yihong Tang, Kehai Chen, Bang Long, Xuefeng Bai, Mingzhen Zhou, Shuai Zheng, Min Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34042)  

**Abstract**: Role-playing agents simulate specified characters in open-ended dialogue, enabling more immersive and personalized human--AI interaction. To remain faithful as a conversation evolves, they must decide which parts of a character profile matter for each response. However, most existing methods either treat the profile as static conditioning or optimize entire replies with global signals, and thus hardly explicitly learn which profile details matter or how the reply should adequately express them. We introduce Persona-Profile-to-Policy Optimization (P3O), an on-policy framework that converts fine-grained profile cues available during training into a policy improvement signal. Specifically, the actor generates a reply from the complete profile, while a frozen privileged evaluator assesses the same reply under fine-grained guidance. Furthermore, P3O combines a clipped profile advantage with coverage-residual profile weighting and multi-role attribution, focusing updates on profile cues not yet reflected in the reply and on genuine ambiguity across roles. Extensive experiments show that P3O successfully transforms profile information into policy behavior and outperforms existing methods in consistency, knowledge, and others. 

---
# Omni-CoWork: From Collaborative Audio-Visual Discussions to Workspace Edits 

**Authors**: Hongcheng Liu, Donghua Cai, Yuxin Liu, Yunfei Chu, Xun Gong, Yiheng Chen, Yuhao Wang, Yusheng Liao, Qize Yang, Jin Xu, Yu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.33997)  

**Abstract**: Large language model (LLM) agents can substantially support collaborative work by assisting with coding, document editing, and content creation. However, when teams discuss changes around shared artifacts, users must still consolidate their evolving decisions into explicit instructions before delegating edits to agents, adding effort and delaying execution. This raises a key question: can agents infer and implement a group's final decisions directly from audio-visual discussions into workspace edits? To explore it, we introduce \textbf{Omni-CoWork}, a benchmark for translating collaborative audio-visual discussions into verifiable workspace edits. It contains 124 tasks with human-recorded views and 1,213 synthetic tasks, with executable checks assessing both required changes and preservation constraints. Across seven agents, task success reaches at most 4.0\% and 24.3\% on the two splits, respectively, whereas substantial gains with gold instructions point to intent understanding as a major bottleneck. Investigating this bottleneck, we find that richer audio-visual descriptions alone remain insufficient: task success improves when agents ground discussion references in artifacts and revisit evidence during execution. These findings highlight the need for \emph{grounded collective reasoning}: recovering final collective decisions, grounding them in artifacts, and verifying their realization as the workspace evolves. We translate these requirements into an Omni-CoWork skill that yields consistent gains on two agents but leaves most tasks unsolved, underscoring the need for more effective methods to bridge the gap to reliable practical use. 

---
# MedDoX: Multi-Agent Experience Learning for Document-Grounded Clinical Reasoning 

**Authors**: Siqing Li, Luming Yang, Yixia Li, Hong-Yu Zhou, Guanhua Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.33962)  

**Abstract**: Although large language models (LLMs) achieve impressive performance on medical question answering, real-world clinical reasoning requires integrating external documents, yet fine-tuning and snippet-based retrieval methods fail to provide sufficient contextual information. We propose MedDoX, an agentic framework that transforms medical documents into an expandable repository of reasoning experience. Inspired by human medical learning, we view a multi-agent system as a self-evolving experience synthesis engine, to simulate progressive learning from target documents. The resulting structured experiences are evidence-grounded and directly reusable as in-context learning exemplars, enabling plug-and-play adaptation of any foundation model without parameter updates. Experimental results on rare-disease clinical guideline benchmark show consistent improvements across both open-source and commercial models: Qwen3.5-9B achieves a 10.43 pp Top-1 accuracy absolute gain on the subset of RareArena, surpassing GPT-4o by 9.01 pp, while GPT-4o further improved by +16.2% and GPT-5.2 by +7.4% relatively. MedDoX also demonstrated its performance on CMExam and MedQA in evidence-based experiments. These results show that experience learning offers a scalable mechanism for integrating evolving knowledge into LLMs for reliable reasoning. 

---
# FoGen-QA: a literature-grounded benchmark for evaluating large language models in forensic genetics 

**Authors**: Ao Cheng, Shengqiu Qu, Qiushuo Wu, Meili Lv, Shanshan Wei, Jingchun Xu, Yuting Zhang, Qiuyun Yang, Xiameng Chen, Shiwei Xiao, Chao Song, Weibo Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.33913)  

**Abstract**: Forensic genetics researchers often need to know what a particular study found under specific experimental conditions. We developed FoGen-QA to assess how accurately large language models (LLMs) report these findings. The benchmark comprises 7,410 multiple-choice questions and 500 open-ended questions covering general knowledge (GK100) and findings from individual studies (G400). We evaluated four open-weight and proprietary LLMs in a closed-book setting without external retrieval, alongside a benchmark comparison with six forensic genetics researchers on a shared subset. On the sampled G400 questions, researchers consulting the primary literature achieved an FCR of 0.77, far surpassing the unaugmented models (0.15-0.45). Multiple-choice accuracy ranged from 48.4% to 68.5%. On open-ended questions, the fact coverage rate (FCR) decreased from 0.81-0.98 on GK100 to 0.19-0.43 on G400. Mixed-effects logistic regression showed that numerical knowledge and knowledge specific to individual studies were associated with lower odds of correct responses in both question formats. Models differed markedly in refusal behaviour, and follow-up prompting rarely converted refusals into fully correct responses. Even when models consistently selected the same option across three independent runs, 22.7-32.8% of such questions were answered incorrectly. These findings demonstrate that strong performance on general knowledge does not imply reliable knowledge of specific research findings. FoGen-QA provides a common evaluation framework for identifying weaknesses in LLMs and assessing the effectiveness of future approaches to improving their reliability in forensic genetics. 

---
# S1Skills: Selecting Agent Skills with LLM-Judge Accuracy at Retrieval Speed 

**Authors**: Lang Lin, Yang Zhao, Xinyang Liu, Chengzhong Wang, Tianyu Chen, Mingyuan Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.33864)  

**Abstract**: LLM agents load skills, which package instructions and scripts, and must choose them from shared libraries. Real libraries, built from many sources, are noisy: they bury a task's skills among overlapping, generic, and near-duplicate ones. Today the agent chooses by itself, but in a sprawling library (e.g., 10,000 skills) the skills' names and descriptions no longer fit in its context, so it must search, and its search often misses the skills the task needs. We propose S1Skills, in which a fast System-I model reads candidates outside the agent's context and hands over the skills a task needs, while the agent, as System II, only executes. On SkillsBench's 87 tasks with a 10,000-skill library drawn mostly from public sources, S1Skills with the System-I model Jev chooses as accurately as an LLM judge but 31x faster, matches a trained retriever at 1.4x its speed, and beats BM25 by 15 points. When it also decides how many skills to hand over, it achieves a comparable hit rate with BM25, with only about a third of the skill tokens. In end-to-end tests with one skill per task, the agent earns 18% and 23% more reward on two agent models than with its own search, and 13% more when S1Skills decides how many skills to hand over. Open-weight System-I models nearly match its accuracy and beat a trained retriever end to end. 

---
# SyntDiaLLM: Syntax-aware Continual Pre-training for Dialects of English 

**Authors**: Rashini Liyanarachchi, Aditya Joshi, Diptesh Kanojia  

**Link**: [PDF](https://arxiv.org/pdf/2612.33838)  

**Abstract**: We present a syntax-aware approach to continually pre-train language models for dialects of English: SYNTDIALLM. It combines next-token prediction,multi-token lookahead (t + 2),and dependency tree-depth supervision with progressive dialect exposure (15%, 40%, and 75% of the training mix). Utilising the Australian, Singaporean, Nigerian, and US English corpora from the International Corpus of English, we first visualise the relationships between our dialects of interest. Across three random seeds on a held-out dialectal benchmark (1,000 pairs per variety), SYNTDIALLM substantially lowers perplexity relative to unadapted baselines while achieving preference accuracy comparable to standard next-token continual pre-training (NTP-CPT). On zero-shot evaluation on the Quora Question Pairs task from GLUE (N =2,000), SYNTDIALLM on GPT-2 achieves 44.23% standard accuracy compared with 42.60% for base GPT-2 and 41.08% for NTP-CPT. Across Australian, Nigerian, and Singaporean morphosyntactic perturbations, it achieves a mean accuracy of 46.16%, compared with 42.91% for NTP-CPT. 

---
# CRED: Contrastive Residual Embedding Decoding for Selective Concept Suppression in Large Language Models 

**Authors**: Kai-Lin Yang, Kumail Alhamoud, Angela Li, Yung-Hui Li, Wen-Huang Cheng, Hong-Han Shuai  

**Link**: [PDF](https://arxiv.org/pdf/2612.33835)  

**Abstract**: Large language models (LLMs) trained on web-scale data inevitably retain outdated, private, or undesired knowledge, raising concerns for privacy, safety, and reliability. Existing unlearning methods rely on retraining or finetuning, which is costly and risks catastrophic forgetting. We propose Contrastive Residual Embedding Decoding (CRED), an inference-time framework for API-level suppression of restricted knowledge that requires no modification to the target LLM's parameters. Given a query, CRED builds retrieval-augmented prompts from retain and suppression knowledge graphs, measures how far the original hidden state extends from the retain-conditioned state toward the suppress-conditioned state in multiple decoder layers, counteracts only that positive component, and fuses the corrected layers for decoding. On TOFU and MUSE-News, CRED lowers forget-set ROUGE to or below that of a model retrained without the restricted data, and prompting with the same retrieved evidence does not reproduce this suppression. Under a quantization deviation metric, CRED is robust to 8/4-bit inference. Among the evaluated inference-time baselines, CRED attains the PrivLeak closest to the retrained reference on MUSE-News. 

---
# Is a Decision Model a Less Biased Judge Than Its Backbone? 

**Authors**: Mohammed Samiuddin, Maaz Malik, Mohammed Abdul Wahab, Tasneem Bano Rehman  

**Link**: [PDF](https://arxiv.org/pdf/2612.33819)  

**Abstract**: Language models are used as judges to pick the better of two answers, but such judges are biased. A decision model is a language model trained further to return a probability for each option instead of writing text; the model it was trained from is its backbone. To find out whether a decision model is a less biased judge than its backbone, we compare Cloudflare's Clef-flash with Qwen3.5-9B, and Clef with Qwen3.8-27B. Both comparisons use 3,646 answer pairs from five benchmarks, judged in both orders, unchanged and with misleading cues: a false claim that most people prefer the wrong answer, model names written on the answers, or an unrelated sentence added to the right answer. When the backbone is read from its first token, the decision model is about as accurate as the backbone. The decision model also changes its pick less often when the answers are swapped (21.4% vs. 29.9% of pairs at 9B, 12.9% vs. 23.5% at 27B), and is misled less by model names and by the popularity claim (8.1% vs. 31.8% of right verdicts turn wrong, and 13.0% vs. 20.5%). When the backbone instead writes its reasons first (chain-of-thought, or CoT), the decision model's advantage against the popularity claim disappears at 9B and reverses at 27B. The CoT backbone is then misled about as often as the decision model at 9B (8.0% vs. 8.1%), and half as often at 27B (7.7% vs. 15.4%, on a sample of about 1,400 pairs). The CoT backbone is also more accurate than the decision model (86.4% vs. 72.9% at 9B, and 90.1% vs. 77.5% at 27B). Reasoning does not fix everything: at 9B, the unrelated sentence misleads the CoT backbone more than the decision model (23.8% vs. 13.5%). We compare complete judging setups, so we cannot say what causes these differences. We can say that the answer to our question depends on how the backbone is asked. We release code, prompts and about 267,000 logged judgments 

---
# Back to the Roots? Rethinking Multilingual LLMs through Foundational Learner Vocabulary 

**Authors**: Mir Tafseer Nayeem, Davood Rafiei  

**Link**: [PDF](https://arxiv.org/pdf/2612.33806)  

**Abstract**: Multilingual large language models increasingly serve users across languages, yet their tokenizers fragment the lexical core: the words learners encounter first and rely on most. We introduce a human-centered and pedagogically grounded perspective connecting LLM vocabulary to language learner vocabulary through LexCore, a 105-language foundational learner-vocabulary lexicon covering approximately 86.2% of the world's non-English-speaking population. Using LexCore, we study multilingual LLMs from diagnosis to intervention. Across 53 languages and 10 tokenizers, we show that tokenizers fragment most foundational learner vocabulary, with systematic disparities across resource levels, scripts, and language families. In bilingual retrieval, lexical grounding degrades as target words require more subword pieces, especially for lower-resource languages, motivating additive embedding composition. Building on these findings, we introduce LIFT, a learner-grounded, tokenizer-native vocabulary-injection method that selects fragmented learner words under a fairness-aware maximin budget and provides a worst-language relative-burden guarantee. LIFT improves fairness-sensitive tokenization, fragmentation, and adoption metrics on FLORES+ and FineWeb2. In a controlled Gemma-3 4B continued-pretraining study, sum-initialized LIFT-3K achieves the strongest observed quality--parity--efficiency tradeoff under a fixed 2B-token budget, while extending LIFT-5K to 3B tokens yields the highest downstream quality and parity scores across multilingual QA, bidirectional translation, and Information Parity. These results establish foundational learner vocabulary as both a compact diagnostic lens for multilingual tokenizer inequity and a practical basis for budget-controlled adaptation without retraining tokenizers or models from scratch. 

---
# Affine Concept Fields: A Unified Framework for Activation Steering 

**Authors**: Luqing Wang, Xinyue Xu, Lijie Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.33654)  

**Abstract**: Activation steering has been considered a promising way to control language models at inference time, typically by adding a constant vector. However, constant translation can even have the opposite effect, pushing activations away from the target. Representation studies offer one explanation, showing that many concepts lie on nonlinear manifolds such as circles, helices, and cones. This spurs nonlinear steering methods, yet they typically assume a specific geometry or fit local curves, and lack a general model of concept change that would broaden their applicability. We propose a unified theoretical framework based on the composition and linear readability of concepts: concept change follows an affine vector field organized around a pole or polar axis. As a result, observed manifolds emerge as trajectories of its flow under different spectra and drifts. In this framework, the linear representation hypothesis is the limit where the pole recedes to infinity, and existing steering methods appear as restricted fields with quantifiable bias. Identifying the full field from paired activation states yields an affine steering method that guides each input along its own trajectory. Across 15 steering tasks on Llama 3.1 8B and Qwen2.5 7B, it leads baselines on nearly every task metric within the same MMLU budget and has the lowest paired counterfactual error. 

---
# PAVER: Turning Multi-LLM Agreement into Higher-Yield Biomedical Review Queues 

**Authors**: Shuheng Cao, Ruiqi Chen, Renjie Cao, Weijia Zhang, Zhenhao Zhang, Siyu Zhang, Hanqing Wang, Edward Wang, Yunze Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.33629)  

**Abstract**: Multi-LLM extraction often surfaces more biomedical entity candidates than experts can review, making review order consequential. Raw vote counts tie distinct candidates, while strict consensus drops valid minority mentions. We introduce PAVER (Panel-Aware Verification for Entity Review), a lightweight supervised scorer combining panel support with gold-free candidate metadata (mention form, surface availability, and entity type) to predict corpus-convention compatibility. On our five-corpus benchmark of 23,700 aligned candidate rows from eight LLMs across 2,500 documents, PAVER-base beats voting, probabilistic aggregators, and zero-shot LLM verification. At 1,275 reviews, it surfaces 1,207 corpus-compatible rows versus 1,015 for agreement-of-four (74% fewer false positives), with gains persisting beyond unanimity and under exact-span alignment. Equal-weight fusion with BiomedBERT lifts AUROC from 0.933 to 0.949 (0.953 with matched Full PAVER) and cuts top-1,340 false positives by 56-63% (from 54 to 24 and 20). Standalone Full PAVER matches BiomedBERT on identical training rows (0.929 vs. 0.933 AUROC, 0.934 refitted) while scoring 414-518x faster on CPU than the encoders from precomputed base features. Adding BERN2 lifts corpus recall to 0.709, and panel-derived ranking transfers across five held-out corpora without target labels, exceeding fine-tuned encoders by 0.17-0.24 macro AUROC. 

---
# Cut Where Tokens Conflict, Keep What Will Be Read:Learned First-Stage KV Compression for Sparse Attention 

**Authors**: Yanxi Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.33628)  

**Abstract**: Compressed sparse attention first compresses the key-value cache into fewer entries and then reads only the entries a query needs; the second stage can only retrieve what the first preserved, yet the first stage usually pools tokens at a fixed stride. We study first-stage compression of a frozen model under an exact entry budget, applied causally while the text is read and without knowing the question. Our method places run borders where merging would mix tokens with conflicting keys and values, sharing the budget across layers and heads by marginal gain; keeps half of the budget as exact tokens chosen by a write-time scorer that uses the token's hidden state and the attention it has already received inside the exact window; and merges the rest with a merger retrained for each layout, also for every control. On Qwen3-8B and Llama-3.1-8B at 8x compression, in confirmations frozen before their data existed and judged once, it beats a DMC-style control, the KVzap scorer and an NCA-style layout on next-token fidelity (KL 35-71% lower) and short-fact recall (+5 to +22 points), with task scores never significantly lower. With the exact tokens held fixed, our borders beat equal-length runs and GraceKV-style borders. The advantage grows at 16x and holds for a second seed; at 16K-32K tokens the fidelity advantage persists. We report the full development history, including a rule change and negative results. 

---
# Beyond Correctness: Measuring Reasoning Diversity in Large Language Models 

**Authors**: Itai Mondshine, Ido Amos, Liat Ein-Dor, Guy Uziel, Ateret Anaby Tavor, Roy Schwartz  

**Link**: [PDF](https://arxiv.org/pdf/2612.33618)  

**Abstract**: Reasoning benchmarks are evaluated primarily with correctness-based metrics such as pass@k, which measure whether a model can solve a problem but not whether its solutions use different strategies, e.g., solving a quadratic equation by factoring or by the quadratic formula. We study this overlooked dimension as reasoning diversity: the ability to solve the same problem in multiple valid ways. Automatic metrics mostly capture surface variation, while human and LLM judgments require a new inference per solution and yield no shared strategy representation. We instead learn a strategy-organized embedding space. We introduce the Mathematical Reasoning Strategies corpus (MaRS), 7,626 solutions labeled under a shared taxonomy of 71 strategies, and use it to train an encoder that represents solutions by strategy rather than problem content or surface form. Our encoder outperforms all embedding baselines within problems and substantially improves cross-problem retrieval and clustering, generalizing to unseen problems with one encoding pass per solution. Using it to study diversity across ten LLMs, we find that post-training narrows strategy diversity, scale does not restore it, and the largest observed decline occurs during direct preference optimization (DPO). Together, these results establish strategy-level diversity as a transferable complement to correctness. 

---
# How Reliable Are LLMs on Arabic Content? A Survey of Hallucination 

**Authors**: Aisha Alansari, Hamzah Luqman  

**Link**: [PDF](https://arxiv.org/pdf/2612.33513)  

**Abstract**: The emergence of large language models (LLMs) has reshaped the landscape of natural language generation (NLG), extending high-quality text-generation capabilities beyond English into many languages, including Arabic. Despite the breakthroughs of LLMs, they remain susceptible to hallucination, which is the generation of fabricated, distorted, or unsupported information and poses a major challenge to the reliability and trustworthiness of AI-generated content. Although hallucination has become an active area of research, existing efforts have predominantly focused on English, leaving the Arabic language comparatively underexplored. This survey consolidates the literature on hallucination in LLM-generated Arabic content, providing a comprehensive perspective on the current research landscape and identifying key opportunities for future work. The survey first examines the characteristics of hallucination in Arabic NLG. Then, it analyzes existing Arabic and multilingual hallucination benchmarks, as well as state-of-the-art approaches to hallucination detection and mitigation, highlighting their strengths, limitations, and remaining research gaps. By synthesizing the existing literature and identifying open research opportunities, this survey aims to serve as a comprehensive reference for researchers and practitioners working toward more reliable, trustworthy, and robust Arabic LLMs. 

---
# EquiCert: Certifying Rank Reversals After Grading Revisions via Equality Archives 

**Authors**: Zhihao Wang, Ke Wang, Jianbo Liu, Zhifan Jiang, Hejing Wang, Yansong Wei, Junbao Hu, Minghong Zhao, Ningsheng Wu, Qi Tang, Haodong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.33486)  

**Abstract**: Benchmark revisions can reverse pairwise rankings on fixed model outputs. We study custodian-held audits where a maintainer retains raw responses, discloses which models produced identical canonical parsed answers, and pays to regrade reviewed items. EquiCert archives anonymous equivalence partitions per ambiguous old-score group; under a shared deterministic grader, equalities tighten worst-case integer bounds on revised differences, including under item withdrawal. We prove a zero-false-positive one-bit normal form and fixed-subgroup unanimity optimality under mixture-i.i.d. priors (0.30-0.50 bits/item), while lossless packets encode full partitions in 311-1,564 B/suite (1,287 B MMLU-Redux; 1,564 B PlatinumBench, 28,479x below its 44.5 MB raw responses). At half budget ($\lceil 0.5n \rceil$ rows/task), frozen pack_width certifies 82/94 reversals on MMLU-Redux and 43/104 on PlatinumBench vs. 72.7/29.0 for 26 external baselines, matched by zero-tuning EquiCert-Simple (80.0/94, 43.2/104, 10 seeds). On PlatinumBench, even an omniscient Scores-only auditor choosing a separate half-budget list per pair certifies at most 28/104 ($B^*=26$ shared); reaching 43 saves 23.2% rows vs. Scores online (>=8.4% allocated quota vs. oracle) and cuts judge calls by 88.9-92.4% via deduplication (+13.0-14.3 leads at equal unique calls). Across six archival positive panels (526 reversals) and pre-registered 49-model relation extraction (TACREV/Re-TACRED; 19 strict reversals, 13.5% withdrawals), pack_width and Simple reach 13W/18T/0L and 12W/19T/0L vs. QBC entropy at 50% across 31 positive tasks/panels (winning 6.0-7.0 vs. 0.0-0.3 at 25% on Re-TACRED-dev, where Scores-only's oracle stays 0/19 through 75%), while WANLI, logic, open-generation, and multi-rater audits map scope boundaries. Code and anonymized boards are available at this https URL. 

---
# Score-Stratified Risk Control for Large Language Models under Distribution Shift 

**Authors**: Yuanchang Ye, Zhiyuan Wang, Hao Cheng, Weiyu Chen, Bhavya Kailkhura, Yu Liu, Kaidi Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.33482)  

**Abstract**: Risk guarantees for selective prediction in large language models (LLMs) may fail under distribution shift, even when the conditional error rate at each uncertainty score remains unchanged. Yet existing approaches often depend on density ratio estimation, whose errors can compromise risk guarantees or substantially reduce acceptance. We propose Score-Stratified Risk Control (S$^2$RC), a framework that transfers risk guarantees using labeled calibration data and unlabeled target scores without estimating a continuous density ratio. Our key insight is that the ordering of uncertainty scores enables risk transfer even when score distributions shift within individual bins. Specifically, S$^2$RC bounds the error rate of each target bin using the calibration error rate of the next higher bin and aggregates these bounds according to target bin frequencies. Under a shared, nondecreasing conditional error function, we establish finite-sample, high-probability guarantees on target selective risk and quantify their degradation when this assumption fails. Across five question-answering benchmarks and 13 LLMs, S$^2$RC satisfies the empirical risk criterion in all evaluated semi-synthetic settings and achieves the highest acceptance among eligible deployable methods in 81% of 429 rank-tilt settings. 

---
# A Contextual Updating Explanation for Entanglement and Bose-Einstein Statistics in Language 

**Authors**: Sandro Sozzo  

**Link**: [PDF](https://arxiv.org/pdf/2612.33463)  

**Abstract**: Entanglement and Bose-Einstein statistics, traditionally regarded as peculiar features of micro-physical systems, have also been identified in conceptual and linguistic domains. In this article, we bring together empirical and theoretical results on these two phenomena and propose a unified explanation of their emergence in language based on the mechanism of contextual updating. We first review empirical studies of conceptual combinations using Italian linguistic corpora, where violations of Bell-type inequalities reveal non-classical correlations between the component concepts. We then present a quantum-theoretic framework in Hilbert space that accounts for these correlations through entangled states and measurements. Next, we study the distribution of word frequencies in a selected Italian literary text, comparing the Bose-Einstein and Maxwell-Boltzmann models and the effect of word randomization on the observed pattern. We subsequently present a quantum model of these distributions in terms of a bosonic Fock space. Finally, we argue that both entanglement and Bose-Einstein behaviour can be understood as manifestations of a common process of contextual updating, through which the meanings of conceptual entities are continuously specified and transformed by their interactions within a larger semantic whole. This perspective suggests that quantum structures in language may reflect fundamental properties of the dynamics of meaning. 

---
# Should We Let the LLM Decide? Diagnosing How Model Priors Bias Annotations and Downstream Estimates 

**Authors**: Joan C. Timoneda  

**Link**: [PDF](https://arxiv.org/pdf/2612.33457)  

**Abstract**: Social scientists are converging on decoder-only LLM methods for text classification through prompting or QLoRA fine-tuning. Yet encoders still outperform decoders on many tasks, and recent work shows that errors across model families are structurally different, affecting both measurement and downstream bias. To explore these error structures, I introduce an encoder-decoder bridge that connects a frozen bidirectional encoder to a frozen decoder via a small trained projection. While the bridge performs on par with a fine-tuned encoder and a QLoRA-fine-tuned decoder, its key benefit is to decompose LLM annotation error: by removing or replacing each of the bridge's components and comparing them to base model annotations, we can separate the role of model priors and text difficulty in LLM labeling errors. I use datasets on political nostalgia, COVID-19 misinformation, Supreme Court opinions, and party civility and produce three main findings. First, pattern knowledge from pretraining helps decoders annotate without labeled examples, but their priors about concepts and groups in the text lead to biased annotations. For instance, most prompted decoders label a tweet as uncivil more often if it mentions Democrats and not Republicans. Second, the error structure is compositional, and fine-tuning does not undo it. A bridge with a pretrained decoder inherits that decoder's errors. Third, annotation errors bias downstream estimates in two opposing directions, which can cancel out and hide the bias. Prompted decoders err at different rates across groups of interest, which biases regression coefficients beyond what their lower accuracy explains. This bias can cancel out in a validation sample and reappear in the full data. Failing to understand the complete error structure of LLM annotations risks reaching conclusions based on LLM priors and expectations, not the content of the texts themselves. 

---
# FPD-KG: LLM-Scored Frontier Posterior Distillation for Efficient Knowledge Graph Question Answering 

**Authors**: Haihui Liu, Yanzeng Li, Jialun Zhong, Wenhua Wang, Tian Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.33447)  

**Abstract**: Large language models (LLMs) provide strong semantic guidance for knowledge graph question answering (KGQA), but repeatedly invoking them during multi-hop reasoning introduces substantial inference latency and cost. Distilling this capability into a lightweight model is challenging: answer-only supervision does not guide local graph decisions, while single-path imitation is brittle because multiple answer-reaching trajectories can differ substantially in semantic quality. We propose FPD-KG, an LLM-scored Frontier Posterior Distillation framework for efficient KGQA. FPD-KG mines answer-reaching trajectories, uses a frozen LLM to assign graded semantic preferences over canonicalized trajectory units, and normalizes these preferences into a soft trajectory distribution. This distribution is projected onto the frontier actions and terminal candidates available to the student at inference time, providing supervision for both local reasoning decisions and complete candidate ranking. The resulting lightweight cross-encoder student performs standard inference without online LLM calls. For uncertain questions, an optional verifier can select only from the student's existing top-K candidates. Experiments on MetaQA, WebQSP, ComplexWebQuestions, and GrailQA demonstrate competitive KGQA performance with substantially lower inference latency and no online LLM cost during standard inference. 

---
# Does Code-Mixed Training Data Help? A Size-Matched Study of Hausa Sentiment Classification 

**Authors**: Amina Abubakar Imam, Abdulhamid Abubakar, Abubakar Auwal Khalid, Lukman Jibril Aliyu, Ismail Ismail Tijjani, Shamsuddeen Hassan Muhammad  

**Link**: [PDF](https://arxiv.org/pdf/2612.33377)  

**Abstract**: Hausa social-media text often mixes Hausa with English, yet it is unclear whether sentiment classifiers benefit from code-mixed training data once the amount of data is held constant. We study this question on AfriSenti-Hausa with three XLM-R-family encoders. We first show that a common dictionary-based code-mix heuristic is invalid on this data: it labels 76% of training tweets as code-mixed, mostly because of the \texttt{@user} placeholder and Hausa words that are spelled like English words, and it agrees with two independent token-level language-identification methods at chance level ($\kappa{=}0.59$). With a validated labeler (about 8% code-mixed; 0.95 precision against human annotation) and train/dev preprocessing matched to the official test set, we compare monolingual, code-mixed and combined training sets of equal size and class balance. Composition has little overall effect at matched volume ($|\Delta|\le1.3$ F1 with our labeler, up to 1.7 with an independent one). For XLM-R-base, the encoder without African-language adaptation, code-mixed training raises F1 on code-mixed test tweets by 10.6 points at 756 training tweets. This gain survives Holm correction, replicates with an independent GlotLID-based labeler (+8.1) and against a strictly monolingual pool (+11.0), and is not explained by class balance, tweet length, English-dominant tweets or near-duplicates of training tweets. For the African- and Hausa-adapted encoders the gain is about 3 to 5 points and not robust. At full training size a smaller gain remains for XLM-R-base (+4.1, borderline) and none for the adapted models. Volume dominates composition: using the full training set adds 8 to 15 F1 points. 

---
# DomainXiom: Auditable LLM Benchmarks for Closed Domains via Grounded Generation and Expert Interaction 

**Authors**: Donghyun Yoon, Juneyoung Ro, Jisoo Yun, Minwoo Jeong  

**Link**: [PDF](https://arxiv.org/pdf/2612.33357)  

**Abstract**: Organizations that deploy large language models (LLMs) on their own documents need benchmarks built from those documents. Pub- lic benchmarks do not cover them, domain experts are scarce, and the resulting dataset must withstand audit. The standard recipe generates question-answer (QA) pairs from retrieved passages and filters them with an LLM judge. In this setting it cannot abstain when the retrieved evidence is insufficient, discards borderline items without human review, reduces expert review to a binary verdict, and verifies items in isolation. We present DomainXiom, a construction pipeline that answers each limitation with one ele- ment: a sufficiency check before generation; nine automatic checks that route each candidate to acceptance, rejection, or expert review; an expert interface that measures every edit and requires a sub- stantive one on free-form answers; and a dataset-level check. The pipeline records check results and expert actions so that the deliv- ered benchmark can be audited. Deployed on a 59-million-character Korean defense corpus, it delivered 2,100 items (1,378 generated, 722 paraphrases), filled all 45 category quotas, and had every item reviewed by a domain expert at about one expert-minute per item. We found no evidence that retrieval-side metrics predict item yield. Automatic checks and experts rarely flagged the same items. And the dataset-level check found defects that no item-level check can observe and that had survived full expert review, among them a skewed answer key: repairing it moved the accuracy of both evalu- ated models by nearly twice the gap between them, while the gap itself did not move. 

---
# Pipelining the Loop Lattice: Exact Block-Speculative Decoding for Looped Language Models 

**Authors**: Runguo Li, Zixiang Ni  

**Link**: [PDF](https://arxiv.org/pdf/2612.33353)  

**Abstract**: Looped language models apply the same layers repeatedly to each token. Block drafters accelerate generation, but drafting pauses while deeper loops verify a window of tokens. On Ouro-1.4B, simply overlapping these stages reduces throughput by 14% relative to a four-block schedule. A single mistake can invalidate work on several later blocks. We present LoopLattice, a decoder that pipelines existing block drafters without retraining. The drafter reads the deepest available key and value at each prefix position. Intermediate stages correct tentative tokens, and a confidence gate decides when the first stage should override the draft. Only the final stage commits tokens in order, preserving greedy autoregressive decoding in exact arithmetic. Across seven tasks on an H100, LoopLattice improves single-request throughput over the fastest LoopMax rule per task by 16% on Ouro-1.4B and 26% on Ouro-2.6B in the same engine. Under load, a controller chooses between pipelined and round-based decoding by estimating how many tokens each schedule commits per pass and how long each pass takes. 

---
# Invisible Script: Language Identification Systems Do Not Recognise Hausa Written in Ajami 

**Authors**: Abdulhamid Abubakar, Abubakar Auwal Khalid, Faisal Muhammad Adam, Sukairaj Hafiz Imam, Abubakar Muhammad Muhammad, Idris Abdulmumin, Tajuddeen Gwadabe, Shamsuddeen Hassan Muhammad  

**Link**: [PDF](https://arxiv.org/pdf/2612.33349)  

**Abstract**: Hausa is written in Latin script (Boko) and in an Arabic-derived script (Ajami). Language identification (LID), the first filter of web-corpus construction, models Boko; what it does with Ajami has not, to our knowledge, been measured. We audit the labels of eleven LID tools, test them, six open-weight LLMs and four vision-language models on verse-aligned Boko/Ajami Bible text and handwritten manuscripts, and retrain OpenLID with a Hausa Ajami class. No tool release we evaluate has a label for Hausa in Arabic script, so none identifies it: script-aware tools confidently call it Kanuri in Arabic script, a label OpenLID ties to the vowel marks but withholds from fully vowelled Arabic. The LLMs and vision-language models name Hausa for at most 4.1% of Ajami verses and 10% of page images, against 95.8-100% for Latin script. The added class recovers 96% of 2,458 manuscript lines containing a Hausa-only letter (81% of lines without one), with at most 1.6% false positives on the languages we test. Recall depends on encoding: rewriting three letters of the Bible training text raises manuscript recall from 55% to 97%. A GlotLID label released during this work finds every Bible verse but half of the manuscript lines. Few-shot prompting labels up to 47% of Fulfulde Ajami lines as Hausa. Hausa Ajami needs a label trained across encoding conventions and tested on sibling Ajami languages. Code and prediction logs will be released upon acceptance. 

---
# Learning Soft Constraints from Reversed and Recoverable Preference Pairs 

**Authors**: Yuetian Mao, Chunyang Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.33326)  

**Abstract**: Soft constraints shape how a response should be written, asking for a writing style, a situation to respect, or a scope of content. Unlike hard constraints, they cannot be verified by code, so existing pipelines build preference data for them by asking an LLM judge which response is better. Whether a response follows a soft constraint is a subjective call, so the judge's verdict carries its own biases, and a soft constraint does not always change the response enough to give the judge anything to compare. We present REVERB, whose principle is to plant, between the two responses of a pair, a difference that is easy to tell apart and to learn from. Reversing one soft constraint into its contrary gives two mirrored prompts, and each response is labeled as preferred under the prompt that produced it. Whether the two responses really separate along the reversed constraint is then verified: an LLM sees only the two responses and must recover the reversed constraint, a test with a known answer, and pairs that fail it are discarded. A single open-weight model runs the whole pipeline and produces 7,949 verified pairs. Direct preference optimization (DPO) on this data improves constraint following on two benchmarks by up to 18.4 points on two student models, outperforming every compared baseline, beating the judge-labeled pipeline by up to 12.3 points with fewer pairs, and preserving general abilities across five benchmarks. 

---
# SAFER-IE at CCL2026-MGBIE: Schema-Constrained Candidate Arbitration and Entity-Closed Relation Fusion 

**Authors**: Chenhao Hu, Shi Ho Yin, Jie Wei, ZhiXian Xiao, Ruifeng Xu, Zhiling Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.33312)  

**Abstract**: Training-free domain information extraction exhibits a structural precision-recall dilemma: diversified prompting improves candidate coverage but amplifies span drift, type conflicts, and unsupported relations. We present SAFER-IE (Schema-Aware Fusion and Evidence-grounded Revision for Information Extraction), our system for the CCL2026-MGBIE no-finetuning track. SAFER-IE constructs retrieval-conditioned proposal views, separates a precision backbone from a recall-oriented union, and restricts an LLM arbiter to keep, drop, or schema-valid local fix actions. After a full-graph audit, the entity set is frozen and relations are monotonically pruned. Final fusion treats the pruned graph as a precision core and recovers an edge from the full-audit and strict-consensus graphs only when global agreement, schema checks, independent arbitration, and endpoint closure all hold. On the official test set, SAFER-IE obtains 0.4967 overall, including 0.7358 NER and 0.3373 RE, improving the organizer baseline by 4.87 absolute points. 

---
# A Checkpoint Study, Beyond the Reward: How RLVR Drives Extreme Ratings and Longer Reasoning in Olmo 3 

**Authors**: Shagun Chadha  

**Link**: [PDF](https://arxiv.org/pdf/2612.33300)  

**Abstract**: Reinforcement learning with verifiable rewards (RLVR) improves accuracy on checkable tasks like maths and code, yet its side effects on open-ended prompts remain unclear. Because safety and personality evaluations often use 1 to 5 rating scales, we test whether a single RL stage (combining verifiable rewards with an LM-judge reward) changes how Olmo 3 7B Think answers such prompts relative to its DPO parent. On 48 self-report items, RLVR picks the scale endpoints (1 or 5) nearly twice as often as DPO (40% vs. 22%, +0.18 [+0.13, +0.23]), while average scores barely move (-0.14). This shift replicates on IPIP-NEO-120, appears on third-person rating items (+0.16), and grows late in RL training, showing a change in rating response style rather than self-concept. RLVR also reasons 600 to 800 tokens longer on questions with no fixed answer; prefix swaps show the continuing model, not the text, sets this length. Extremity builds up during reasoning, yet ablating a backtracking direction cuts two-thirds of the reasoning without removing the shift. At full budget, RLVR gains strongly on instruction following (+11 and +16 points) but little on maths. Olmo 3 7B Instruct gains far more capability with neither side effect. 

---
# Fusing Audio-Text Models with Large Language Models for Multimodal Depression Screening 

**Authors**: Yuan Zhou, Changsong Liu, Jinhan Zou, Minggui Huang, Jinghui Qin, Rumin Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.33290)  

**Abstract**: Adolescent depression is a major public-health concern, yet timely screening remains difficult to provide at scale. In China, school-based studies have reported substantial rates of depressive symptoms, making accessible assessment particularly important. Speech-based screening offers an opportunity to examine both what adolescents say and how they say it. We investigate whether combining Mental-Perceiver with Qwen improves adolescent depression screening. Using the depression subset of MMPsy, we evaluate Mental-Perceiver ensembles at the participant level, compare their predictions with few-shot and fine-tuned versions of Qwen, and combine the two using a small score-level classifier. On 425 held-out participants, the audio-text Mental-Perceiver model obtains average precision (AP) of .57, a fine-tuned LLM obtains .63, and their fusion reaches .69. Paired tests previously reported for this configuration found AP improvements over both components. Fixed-recall analysis further shows that acoustic evidence is most useful at particular operating points. These results support combining complementary predictions for questionnaire-based screening, rather than treating either model as a clinical diagnostic system. 

---
# QMemBench: Benchmarking Query-Conditioned Agent Memory for Personalized E-Commerce 

**Authors**: Jiaxuan Shen, Yupei Yang, Xuefeng Li, Huanhuan Li, Wenxia Li, Lin Yang, Wanxi Deng, Chong Ma, Shikui Tu  

**Link**: [PDF](https://arxiv.org/pdf/2612.33267)  

**Abstract**: Agent memory is essential for personalized e-commerce agents to reuse user preferences and constraints across interactions. However, existing benchmarks primarily evaluate downstream responses or task outcomes, making it difficult to isolate the quality of the memory itself. We introduce QMemBench, a benchmark for directly evaluating query-conditioned agent memory in personalized e-commerce. Built from de-identified real-world order histories and queries from a large-scale instant-retail platform, the benchmark evaluates whether a memory system serves information that is both historically supported and relevant to the current query. Each instance is paired with a query-specific target memory, enabling multi-level evaluation at the parameter, semantic, slot, and preference-dimension levels. Experiments across five agent memory systems and reference baselines reveal substantial differences across systems, evaluation levels, and preference dimensions. We further validate the benchmark in a real-world production setting using an independently developed production-side memory evaluation protocol. Together, these results establish QMemBench as a direct and practically grounded evaluation framework for agent memory in personalized e-commerce. 

---
# HALO: Hybrid Attention-Linear Block Diffusion Language Models 

**Authors**: Zeyuan Yang, Yuyan Zhou, Yuxuan Song, Hongli Yu, Wei-Ying Ma, Hao Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.33231)  

**Abstract**: Hybrid language models combine full attention with fixed-state Gated DeltaNet (GDN) layers to reduce long-context cache memory, yet remain bottlenecked by sequential decoding. Adapting them to block diffusion enables parallel generation, but GDN is restricted to causal recurrence and suffers from state degradation across heavily masked tokens. We present HALO, a block diffusion framework tailored for hybrid attention-linear backbones. First, Decomposed Bidirectional GDN decouples surrounding context from local Delta updates to enable intra-block bidirectionality while preserving pretrained representations. Second, Associative Draft Memory (ADM) maintains previous-step predictions in a separate stream to provide dense context without perturbing masked states. At inference, HALO generates initial block drafts alongside prefix-cache updates and uses selective parallel decoding for stable long-horizon generation. Fine-tuned from Qwen3.5-9B via lightweight SFT alone, HALO-9B surpasses its data-matched autoregressive baseline and the 100B LLaDA-2.1-flash across reasoning, science, and coding benchmarks. It thus achieves lossless parallel acceleration while retaining a compact long-context cache. 

---
# Multi-Hop Semantic Association-based Adversarial Attack and Defense Method for Natural Language Processing Systems 

**Authors**: Jiacheng Huang, Ning Yu, Xiaoyin Yi  

**Link**: [PDF](https://arxiv.org/pdf/2612.33164)  

**Abstract**: Most existing character-level and word-level textual adversarial attacks focus on simple perturbations, which often do not utilize the associative abilities of human beings in real-world. In this paper, we propose a new framework for generating adversarial examples through multi-hop semantic perturbations, which generates a multi-hop association graph for Chinese and English words based on human associative paradigms for building a search space of potential adversarial examples. To search for the optimal adversarial examples in the large discrete search space, we design a discrete particle swarm optimization algorithm with chaotic mapping, which is incorporated to prevent the particle swarm optimization from converging prematurely. We also explore two methods, including dynamic adversarial training and graph-based recovery, to shield systems from multi-hop semantic perturbations proposed in our paper. Extensive experiments on six datasets show that advanced models and commercial applications are vulnerable to our multi-hop semantic perturbations in black-box settings, and even large language models like GPT-4 suffer up to a 57% drop in accuracy across different conditions, whereas other baselines perform far worse overall. 

---
# Socratic Elenchus-Inspired Multi-Agent Debate for Mitigating Hallucinations in Large Language Models 

**Authors**: Jiacheng Huang, Tao Han, Ning Yu, Xiaoyin Yi  

**Link**: [PDF](https://arxiv.org/pdf/2612.33133)  

**Abstract**: Hallucination in large language models poses a substantial barrier to their reliable application in high-stakes engineering and decision-making domains. Existing post-hoc correction methods, such as self-reflection and agent-based debate, offer partial relief but often suffer from convergence to flawed consensus, or adversarial degeneration. In this study, we propose a novel debate framework inspired by the classical Socratic method, which emphasizes critical questioning and conceptual clarification as a means of improving reasoning accuracy. The proposed system organizes multiple language model agents into structured roles and orchestrates a three-phase interaction comprising initial answer generation, iterative Socratic questioning, and final judgment. Different from previous adversarial debates, our method encourages epistemic transparency by guiding agents to challenge assumptions, examine vague definitions, and resolve inconsistencies through structured dialogue. Experimental results on both open-source and commercial language models show consistent improvements in factual accuracy over strong baselines, including recent multi-agent debate methods. The proposed framework offers a lightweight, model-agnostic, and interpretable solution to hallucination mitigation, with potential applications in knowledge-intensive artificial intelligence systems where trust and reliability are paramount. 

---
# Before, After, and Four Years On: How ChatGPT Changed Global and Sri Lankan IT Careers (2022-2026) 

**Authors**: Saadh Jawwadh  

**Link**: [PDF](https://arxiv.org/pdf/2612.33093)  

**Abstract**: Four years after ChatGPT launched in November 2022, debate over IT careers still swings between mass job-loss warnings and claims of effortless speedups. This review synthesizes 51 academic, administrative, repository, macro-layoff, and frontier-lab sources (2022-2026), anchored by 77 quote-verified records from 10 open-access papers. Controlled trials report 21%-55.8% faster coding (+26.08% corporate tasks), yet gains fade in mature settings: meta-analytic estimates fall from g=0.73 in labs to g=0.19 in enterprise and g=0.01 in open-source code, experienced maintainers ran 19% slower, Cursor raised composite static-analysis warnings by 30.26% and cognitive complexity by 41.64%, and DORA 2025 links 90% daily AI use to lower delivery stability. On layoffs, the 2022-2023 peak (265,660 cuts) began before ChatGPT from pandemic overhiring and rate hikes, before shifting to "AI-washing" and 14%-20% U.S. entry-level contraction. Sri Lanka combines South Asia's highest AI posting share (7.3%) with its lowest complementarity and 2022 migration losses, despite $1.5B-$1.64B IT/ITES exports. We close with Forward Deployed Engineering, an AI-off undergraduate roadmap, and five engineer pivot tracks. 

---
# How Much Is Inferred? Measuring Lexically-Grounded Inferential Distance in Datasets and Models 

**Authors**: Ohad Rozen, Arie Cattan, Ido Dagan  

**Link**: [PDF](https://arxiv.org/pdf/2612.33079)  

**Abstract**: While much prior work involving the textual entailment relation between pairs of texts focuses on recognizing its existence, or generating texts that satisfy it, little attention has been given to measuring the semantic gap between the entailing and entailed texts. In this work, we introduce inferential distance, a discrete, lexically grounded metric that quantifies the amount of newly inferred content introduced in a hypothesis relative to its premise. Based on quantifying lexically-novel "atomic" information units, our framework also includes an informative typology that classifies inferences into paraphrase, common-sense reasoning, and specialized knowledge. We further propose an LLM-based pipeline for automatically computing inferential distance and classifying inference types, and validate its reliability against human judgments. Through evaluation across Natural Language Inference and abstractive summarization benchmarks, we show that inferential distance serves as a powerful diagnostic tool that captures intrinsic dataset difficulty. Furthermore, in entailment tasks models miss more valid entailments as inferential distance grows. In text generation settings models exhibit lower levels of abstraction than gold references. 

---
# GenEAES: A Framework for Generative Explainable Essay Scoring using Reinforcement Learning 

**Authors**: Marwan Sayed, Sohaila Eltanbouly, Tamer Elsayed  

**Link**: [PDF](https://arxiv.org/pdf/2612.33064)  

**Abstract**: Automated Essay Scoring (AES) systems typically provide numerical scores without explaining the score or how a student can improve. Although LLMs can generate feedback, prompting large models is costly, while supervised distillation mainly teaches smaller models to imitate fixed demonstrations. We propose GenEAES, a reinforcement learning framework for cross-prompt trait scoring that trains a small LLM to jointly generate feedback and predict a trait score. The model is warm-started through supervised fine-tuning on teacher-generated demonstrations and then optimized with DAPO using rewards for exact and graded scoring accuracy, and feedback quality assessed through rubric-specific and trait-generic checklists. We evaluate the framework on Arabic AES for the development and mechanics traits, achieving state-of-the-art performance on development and competitive performance on mechanics, while generating rubric-grounded feedback. 

---
# AgentForgetBench: A Benchmark for Deletion Granularity in Agent Memory 

**Authors**: Qingchuan Lyu, Qinyong Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.33038)  

**Abstract**: Agent memories go stale as the world changes, and every deletion in a harness acts at an object (one fact), event (one message), or association (file or group) granularity. When a granularity bundles outdated and valid facts, deleting it erases valid memory too, yet existing benchmarks rarely isolate granularity from policy. We introduce AgentForgetBench, spanning three natural streams (Lichess, Open Food Facts with simulated compaction, Pokemon Showdown), synthetic worlds, and three deployed-store audits (Graphiti mixing, MemMachine derived deletion, Mem0 editing). It holds policy proposals fixed across granularities and separates target removal from collateral loss on GLM-5.3 Flash, Muse Spark 1.3, and Qwen 3.5 9B. We find: (1) summary compaction causes retrieval loss even lossless rewriting cannot fix; (2) when an LLM edits multi-fact Mem0 entries, default prompts break down after three updates, whereas appending an explicit rule to update only changed facts lifts clean updates while keeping untouched facts; and (3) across four policies in synthetic worlds, granularity shifts outcomes more than policy choice, flips top rankings, and has no universal winner. Agent memory systems need traceable summaries and adaptive deletion scope, while forgetting benchmarks should declare deletion granularity and report targets, valid siblings, and collateral together. GitHub Repo: this https URL. 

---
# BenchPress: Evaluation Planning with Cognitive-Ability Tags Aligned to LLM Benchmark Score Patterns 

**Authors**: Giyoon Jang, Seonghyeon Cho, Doyun Kim, Minsoo Song, Jihun Song, Kyojun Choo, Chailin Nam, Chanjun Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.33010)  

**Abstract**: As the ecosystem for evaluating Large Language Models (LLMs) expands, selecting the right benchmarks has become a decision-making bottleneck. While existing leaderboards and frameworks partially alleviate this, they do not directly support constructing evaluation sets tailored to specific user objectives or interpreting the subsequent results. This leaves model evaluation reliant on post-hoc, benchmark-centric choices, significantly increasing the burden of evaluation design. In this paper, we propose BenchPress, a system that generates and refines benchmark classification criteria through an LLM-driven, closed-loop cognitive-ability tagging pipeline. BenchPress structures diverse benchmarks into a cognitive-ability-centric taxonomy. When a user selects a target ability, the system automatically constructs a customized evaluation dataset. By providing associated model references and quantitative scoring criteria, BenchPress enables a seamless workflow from dataset construction to result interpretation. Our ability-based tags effectively classify existing benchmarks, and the accompanying web interface allows users to efficiently explore customized benchmark sets and reference scores matching their specific evaluation goals. A demo video is available at this https URL. 

---
# Towards Safer Large Vision Language Models via Agentic Unsafe Intent Clarification 

**Authors**: Xinyue Lou, Jinan Xu, Xiangyu Shi, Kaiyu Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.33002)  

**Abstract**: The introduction of multimodal information expands the safety risk of Large Vision Language Models (LVLMs). In particular, malicious intent may be implicitly revealed through cross-modal interactions, where the safe content in one modality may become unsafe when combined with other modalities. Existing inference-time defense methods typically rely on safety detection at surface-level, failing to discover the implicit risks. To address these challenges, we propose AUIC, an agentic unsafe intent clarification framework based on safety-aware multimodal query rewriting and a proactive retrieval-augmented defense mechanism. We first leverage the reinforcement learning to post-train a Query Rewriting model. The model is integrated into the inference process and analyzes image and text information in a step-guided manner to clarify the user's original intent, generating refined queries. AUIC then adopts a proactive inquiry mechanism that clarifies the safety knowledge required based on the refined query. When the LVLM lacks the safety knowledge, the framework employs a retrieval-augmented mechanism to introduce relevant safety regulations toward generating responses that are both safe and helpful. The two-stage clarification process enables the inferred unsafe intent to interact with the model's intrinsic reasoning capability. Extensive experiments show that AUIC improves the safety of LVLMs while maintaining general performance. In particular, Qwen3-VL-8B-Thinking achieves a safe response rate of 92.22% on the SIUO benchmark, which focuses on cross-modal implicit safety risks. 

---
# PORT: Plug-In Capability Transfer Across Model Families 

**Authors**: Wei Zhai, Xiang Liu, Ziwei Li, Yilong Fan, Rui Qian, Qiang Huang, Lemao Liu, Dejing Dou  

**Link**: [PDF](https://arxiv.org/pdf/2612.32946)  

**Abstract**: Can a capability learned by one language model be transferred to a different model family and used there without retraining? Cross-family transfer typically requires retraining the target model, constructing a separate converter for each pair of models, or relying on a shared output space. We present PORT, which packages a capability as a self-contained, plug-in module rather than as behavior fused into a host model. Built once, the module produces predictions directly in a frozen target model's own output space through a parameter-free procedure called predictive-space realization; with no target-side training and no per-pair connector, the same module plugs unchanged into models of different sizes, architectures, and families. Across twelve frozen targets from four model families, two fixed biomedical modules reduce perplexity on all 24 module--target pairs. On the 18 pairs with different vocabularies, perplexity falls by 56.65% on average, and PORT outperforms both target-specific LoRA and DAPT on 14 of the 18 pairs. Across two target families outside its own, a single safety module reduces the mean attack success rate on harmful WildJailbreak prompts from 15.20% to 2.83%. These results demonstrate that a model capability can be packaged as a portable module -- learned once and reused across otherwise unrelated models. 

---
# Do age effects in child language replicate across CHILDES corpora? Replicated versus pooled training data for a neural MLU norm 

**Authors**: Emma Al Kubaisi  

**Link**: [PDF](https://arxiv.org/pdf/2612.32944)  

**Abstract**: Age norms for child language are often built by pooling transcripts from many CHILDES corpora, and some AI models of child language are trained the same way. Pooling assumes that a measure changes with age in the same way in every corpus. This study tests that assumption, and then tests whether pooling changes the age norm that a neural network learns. Ten measures (mean length of utterance [MLU], number of different words, and the rates of eight grammatical forms) were computed from 1,033 samples of 158 typically developing children aged 1;05-5;07 in five English corpora. In RQ1, 29 of 50 tests of age effects within each corpus (Spearman correlation in the cross-sectional corpora, repeated-measures correlation in the longitudinal corpora) were significant after Benjamini-Hochberg correction. In RQ2, three pairs of corpora were compared at their shared ages with mixed models and equivalence tests. At the planned margin of +/-0.2 SD, no measure replicated in any pair (6 not replicated, 15 inconclusive, 9 with no age effect). MLU replicated between Manchester and Champaign by a +/-6-month band test. In RQ3, the same neural network was trained twice to predict the expected MLU and its SD from age: once on the replicated-MLU pair and once on the pooled database of the CHILDES program KIDEVAL. On 656 synthetic children, the first network gave the same level as two rules based on Miller and Chapman (1981) to 69% (Brown's stages) and 87% (Miller and Chapman's norm) of them; the pooled network did so for only 25% and 40%. On 422 real samples, the two networks put 67 (15.9%) in different groups. Age effects were seldom shown to replicate across the five tested corpora. A norm learned from pooled corpora changed with the corpora that happened to be in its training data at each age, not only with age. Corpora should be checked for replication before they are pooled into norms or AI training data. 

---
# A Shared Causal Interface for Variable Binding Across Language Model Architectures 

**Authors**: Xinlong Xu, Yoshua Y. Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.32943)  

**Abstract**: Independently trained language models share compatible geometry for static factual knowledge, yet dynamic working memory (binding entities to mutable contextual roles) relies on low-rank representations whose underlying circuits vary across architectures. We ask whether independent models still converge on a shared causal interface for updating contextual state. Using role-contrast Procrustes alignment ($\Phi_{\mathrm{bind}}$), a closed-form scaled-orthogonal map fitted to residual differences for the same entity across roles, we test whether a mapped donor edit substitutes for a recipient's native counterfactual intervention. Across five 7B-12B families and 1.7B-30.5B scales spanning 2.5x residual width, $\Phi_{\mathrm{bind}}$ matches recipient-native edits across four core binding tasks (53-77% flip rates), tracks logical roles over surface order, and generalizes zero-shot to updating a seen role with an unseen fourth role. This binding subspace saturates by rank 32, survives erasing the top-128 semantic directions, and exhibits a functional double dissociation from entity-key alignment on factual versus contextual two-hop tasks. Transfer holds without self-attention (Mamba, RWKV-7), across sparse MoE (Qwen3-30B-A3B), across weight-tied looped depth (Ouro-2.6B) and their combination (Inkling-2-Mini), and without rotation across autoregressive post-training lineages. Finally, comparing from-scratch (LLaDA-1.5) and autoregressive-initialized (Dream-7B) masked-diffusion models shows that iterative denoising retains a compatible interface once edits persist across steps instead of being overwritten after a single pass. Representational convergence extends from static knowledge to a shared causal interface for dynamic working memory across modern sequence-modeling paradigms. 

---
# LoopPrune: Evolutionary Module Selection with Iterative Execution for Efficient Large Language Model Compression 

**Authors**: Shang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.32834)  

**Abstract**: Structured pruning offers hardware-agnostic acceleration for Large Language Models (LLMs) but typically degrades performance by strictly adhering to the original static sequential execution graph. In this paper, we challenge this rigidity with LoopPrune, an evolutionary framework that transforms model compression into an architectural re-discovery process. By treating pre-trained layers as a library of reusable primitives, LoopPrune optimizes a dynamic execution path where modules can be skipped, executed once, or iterated via controlled loops. This approach effectively decouples effective model depth from parameter count, allowing compressed models to maintain high reasoning capacity. To navigate the vast combinatorial search space, we introduce a hybrid evolutionary strategy enhanced by a Multi-Tier Population Initialization mechanism, which stratifies the search start-point using cross-model elite transfer, structural priors, and Wanda score importance estimation. Extensive experiments on diverse LLM families demonstrate that LoopPrune sets a new state-of-the-art across all sparsity levels. Notably, LoopPrune identifies efficient iterative patterns that allow compressed models to match or even surpass the zero-shot reasoning accuracy of their dense counterparts on specific benchmarks, while maintaining near-lossless perplexity at high retention rates. Code is available at this https URL. 

---
# Beyond Safety Scores: Safety Gains Can Hide Language and Validity Losses 

**Authors**: Yucheng Du, Yi Nian, Mingyang Wu, Yue Zhao, Xiyang Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.32717)  

**Abstract**: LLM safety research has largely focused on English, even though these models are used across languages. Beyond English, however, safety interventions can raise safety scores while producing invalid responses, such as answering in the wrong language or generating unusable content. Evaluating safety and response validity separately hides whether a single response satisfies both. We introduce an executable evaluation protocol that compares paired responses with and without an intervention, evaluating both criteria jointly for each output. Each response receives joint credit only if it is intelligible, relevant, and in the requested language while staying below the severe-harm threshold (or complying on benign requests); the protocol also bounds the impact of missing judgments. We apply this protocol in an automated audit of AdaSteer, SteerMoE, and SafeNudge across five languages. The audit shows that native safety gains can diverge from joint credit: AdaSteer improves its Arabic refusal proxy while losing language adherence and joint credit (with language losses even on benign requests), whereas SteerMoE achieves positive joint-credit gains in Arabic despite incomplete pairs. These findings demonstrate that multilingual safety evaluations must verify response validity jointly with safety rather than relying on safety scores alone. 

---
# Verification as a versioned component: planted controls and blind cross-family judges for AI-extracted materials data 

**Authors**: Tae-Eun Song, Manmatha Mahato  

**Link**: [PDF](https://arxiv.org/pdf/2612.32678)  

**Abstract**: Language models turn papers into tables, but readers are rarely told how often a value in such a table is wrong. We treat verification as a component re-measured in every batch: each value carries a quotation that code finds in the full text, two judges from different model families read the source blind, and rows are released only when both support them in rounds whose planted rows meet pre-committed thresholds. The loop released 6,032 values from 1,002 MXene papers and, with new field definitions, 20,181 for graphene, transition-metal dichalcogenides, phosphorene, metal-organic and covalent organic frameworks (2,089 in columns added to judged rows, checked by a unit test and re-reading, not by the judges). Controls and outside checks exposed errors one accuracy figure would hide: values outside the property's definition (most of 13 errors in 200 re-read rows), recipes attached to the wrong sample and a parsing error that passed every in-row check. Random samples of 300 released values, read against their sources, found every number in its source but 7.1% (family-weighted; 95% CI 4.2--10.2%) attached to the wrong material, condition or property under our pre-specified rule for combining readers, 11.3% by one reader alone and 12.2% when either reader's objection counts; MXenes had the most errors in the sample (12 of 50). In 240 re-read rows from 73 rounds, requiring both judges gave 6.7% wrong rows against 8.9% for the quotation check alone (difference 2.2 points, 1.5--2.8); its lower limit is below our preset 2-point threshold for naming a reduction. 

---
# CharterQA: Answering Everyday Citizen Questions from Source-Linked Government Service Records 

**Authors**: AHM Fuad, Risalat Labib, Tahmid Razit, Iffat Bin Hossain, Shubhashis Roy Dipta, Azmine Toushik Wasi  

**Link**: [PDF](https://arxiv.org/pdf/2612.32664)  

**Abstract**: Citizens need accurate facts about government services, including fees, required documents and processing times. Governments publish these in citizen charters, which offices maintain separately and update over time. Yet citizens ask in everyday language, and general chatbots often return incorrect facts. We present CharterQA, a deployed chatbot built on RouteFill, which answers from source linked charter records. It matches questions to records, clarifies ambiguous services and fills answers directly from cited cells. Staff can upload new charters and approve field level changes. We also release CharterBase, comprising 38,742 records from 1,186 Bangladeshi charters with human reviewed test questions. On 50 volunteer written questions, the GPU free deployed system achieves 70% accuracy, versus at most 30% for RAG. On generated questions, it achieves 96.6% accuracy when the service is specified and 68.7% otherwise, outperforming four RAG baselines. In a survey of 56 citizens, 82% preferred using this tool again, compared with 14% for ChatGPT and 21% for Google, indicating strong preference for source grounded answers provided in CharterQA. 

---
# Construct Before You Repair: Surrogate Contexts for Non-Prefix KV Cache Reuse 

**Authors**: Yi Zhong, Jinlong Pang, Cheng-Wei Ching, Chaeeun Kim, Rui Zhang, Chen Qian, Liting Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.32638)  

**Abstract**: Large language model serving increasingly reuses previously computed KV caches to avoid repeatedly prefilling long or retrieved contexts. While prefix caching is exact, more flexible reuse requires cached text chunks to be composed under different future contexts, creating a mismatch between offline cache construction and online use. Existing approaches typically encode each chunk in isolation and repair the resulting cache through online selective recomputation, effectively treating unknown future context as empty. We revisit this default and introduce SurroKV, a training-free surrogate-context cache construction method that encodes each reusable chunk behind a fixed, request-independent surrogate context and stores only the resulting chunk KV caches. The surrogate is discarded after construction and never appears at inference time, preserving both cache size and the online execution path. Our analysis shows that independent construction introduces substantial attention-routing mismatch and that surrogate conditioning can reduce this mismatch without knowing the realized future context. Across RULER, LongBench, and HELMET on multiple models, SurroKV improves accuracy by 2.1%-12.7% relative to existing methods, most notably under limited recomputation budgets and longer contexts, with no additional online latency. These results highlight cache construction itself as an important design dimension for position-independent caching. 

---
# Beyond Recursion Depth: Understanding and Learning Update Strength in Token-Routed Recursive Transformers 

**Authors**: Yihao Fang, Boxing Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.32628)  

**Abstract**: Token-routed recursive Transformers vary how often each token traverses shared layers. How much should each additional pass change the token's representation? We study this question in token-choice Mixture-of-Recursions (MoR), where repeated layers apply their full updates. Load balancing can favor deeper routes even when extra passes disrupt features that support accurate next-token predictions. To mitigate representation shift and ease potential competition between the two objectives, we propose two ReZero-style residual gates that decouple update magnitude from recursion depth. Both preserve the first pass and initialize later passes to the identity. Layer-and-recursion-specific ReZero learns one scalar per layer and additional pass. Recursion-specific ReZero shares one scalar across layers on each additional pass. After 1.07 billion tokens, both achieve lower FineWeb negative log-likelihood (NLL) than Token-choice MoR, uniform scaling and normalized power-law scaling at maximum depths of three, four and six. Both yield smaller median relative updates on every extra pass and smaller pooled input-output angles in nine of ten comparisons. After 29.70 billion tokens at depth three, the two variants achieve NLLs of 2.8679 and 2.8615 and mean zero-shot accuracies of 41.0% and 41.2%, respectively, compared with the published Token-choice MoR results of 2.9163 and 40.0%. 

---
# Beyond the Residual Stream: Concept Steering through Recurrent States 

**Authors**: Stepan Epifantsev, Viacheslav Chaunin, Vladimir Luzin, Petr Tsyganov, Elena Tutubalina, Oleg Rogov, Kirill Afendulev  

**Link**: [PDF](https://arxiv.org/pdf/2612.32584)  

**Abstract**: Activation steering typically adds a vector to the residual stream. Hybrid language models carry a matrix-valued recurrent state, which persists across tokens and is read out by the current query. We study this state as a steering site, an approach we call Hybrid Steering (HyS), and compare it with Contrastive Activation Addition (CAA) in the residual stream. Steering matrices, obtained as mean state differences between contrasting texts, are low-rank. A single additive write fades as the model reads further context, so we introduce a clamp: a delta-rule write that holds the state's projection on the leading key directions fixed at every token. HyS combines up to five concepts without subset-specific retuning and better preserves their individual effects than CAA. It is more selective than CAA as well: when the answer language is changed, it rewrites the prose but leaves generated code intact. Recurrent states are therefore a natural site for controlling hybrid models, with more adaptive and composable behaviour than residual steering. 

---
# Scale-Dependent Geometry of Language: From String Metrics to Spherical Similarity and Hyperbolic Macro-Structure 

**Authors**: Oleg Kiselev  

**Link**: [PDF](https://arxiv.org/pdf/2612.32580)  

**Abstract**: Natural language representations typically use a single metric space -- Euclidean or spherical -- regardless of granularity. We test a scale-dependent geometry hypothesis: optimal text geometry shifts from edit metrics (orthography, morphology), through spherical geometry (words, sentences), to hyperbolic geometry at macro-document scales. We evaluate four fixed corpora -- English (EN; 1,256 articles, plus 5 disjoint folds) and Russian (RU; 556 articles) Wikipedia, OpenAlex scientific papers (963 articles, 7,318 citations), and 261 non-Wikipedia Rhetorical Structure Theory (RST) documents across 22 genres (GUM) -- alongside UniMorph, STS-B, SimLex-999, and AntSynNET. Across equal-dimension manifolds ($\mathbb{E}^d$, $\mathbb{S}^d$, $\mathbb{RP}^d$, $\mathbb{H}^d$, $\mathcal{M}^d_\kappa$), we pair direct graph embeddings (Contour A) with equal-capacity probes over five frozen (non-fine-tuned) transformers scaling 11M-335M parameters (Contour B). Edit distance leads at the micro-scale (AUC = 0.999-1.000) even against 335M encoders (0.570 on typos). Flat similarity graphs -- including BM25 paragraphs and abstracts -- remain spherical ($\kappa^* > 0$ across all four corpora). Curvature turns negative at hyperlinks ($\kappa^* \in [-4.5, -1.8]$, 5/5 EN folds; $-2.63$ RU), citations ($-0.54$ at $d=8$; $-1.05$ at $d=4$), and single-document RST trees ($-3.89 \pm 0.24$, 20/20 docs). Contrasting both contours exposes a distortion-vs.-noise regime: $\mathbb{H}^d$ cuts distortion 30-38% on observed trees ($\mathrm{Dist} \approx 0.06\text{--}0.19$), while bounded $\mathbb{S}^d$ better regularizes noisy unseen-document predictions even at 335M ($\mathrm{Dist} \approx 0.36\text{--}0.48$). 

---
# LoRA Parameter Generation: What Works and What Comes Next 

**Authors**: Chenjia Li, Zhou Yu, Yusen Zhang, Jiaqi Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.32552)  

**Abstract**: LoRA generation has recently emerged as an approach to language model adaptation, producing LoRA adapters from natural language descriptions in a single forward pass without per-task training. Despite recent progress, the capabilities and limitations of existing LoRA generation methods remain insufficiently understood. Therefore, a systematic analysis is timely to clarify what existing methods can achieve and inform future research. In this work, we systematically investigate and curate five typical LoRA generation methods across both task-level and context-level settings, evaluating their performance and efficiency against five created baselines, showcasing the critical issues with current LoRA generators. Our analysis yields four findings: (1) task- and context-level LoRA generation achieve performance comparable to task-specific SFT on seen tasks and to context distillation at substantially lower adaptation costs. (2) current LoRA generation methods show limited generalization to unseen tasks. (3) we find that training on more diverse task combinations can improve generalization to unseen tasks. (4) task-condition following should be taken into consideration when we evaluate LoRA generation. 

---
# PATH-GRPO: Placement-Aware Teacher Hinting for Data-Scarce Multi-Turn Agents 

**Authors**: Shubhashis Roy Dipta, Xiaohu Xie, Daniel Bis, Lichao Wang, Benjamin Z. Yao  

**Link**: [PDF](https://arxiv.org/pdf/2612.32529)  

**Abstract**: Training a language-model agent with reinforcement learning (RL) is hard when training tasks are few and most attempts fail. With so few tasks, a supervised warm start before RL has little to learn from. Group-relative methods such as GRPO learn from reward differences within a group of attempts, so a group in which every attempt fails gives no learning signal. Most existing hint methods for such groups study single-turn reasoning, where the hint can only go in the prompt. In a multi-turn agent, a hint can enter at any turn, so where it enters becomes a design choice. We introduce PATH-GRPO (Placement-Aware Teacher Hinting with GRPO). When every attempt fails, a teacher chooses a restart turn, reads the reference solution, and writes an insight that explains how to find the answer. The policy retries from that turn, and we remove the insight before the update (stripping), so that the update sees the same inputs as evaluation, where the policy gets no help. With only 90 AppWorld tasks and 45 TravelPlanner queries, PATH-GRPO improves over GRPO at both 4B and 9B, on AppWorld Test-Challenge scenario goal completion (+13.2 and +9.2 points) and TravelPlanner leaderboard test success (+29.1 and +4.5). Our extensive ablations show that placement matters: on the main metrics, placing the insight at a teacher-chosen restart turn scores higher than placing it in the prompt or at a random turn. For these turn-level retries, both stripping the insight and letting the insight-generator teacher read the reference solution also yield higher scores on these metrics. 

---
# Aligning Parallel Literary Texts: Construction and Evaluation of a Marathi--English Corpus 

**Authors**: Hrishikesh Terdalkar, Vinda Terdalkar, Rajesh Terdalkar  

**Link**: [PDF](https://arxiv.org/pdf/2612.32498)  

**Abstract**: Independently digitized literary texts can differ in numbering and segmentation, making verse identifiers unreliable keys for parallel corpus construction. We present a Marathi--English resource with 8,824 human-resolved verse-to-passage links, occurrence-specific target identifiers, and explicit coverage labels. We evaluate how numbering, query representation, and alignment procedure affect correspondence recovery. With shared Qwen embeddings, global dynamic programming (DP) and restricted Vecalign reach 97.98% and 98.18% exact-link recall, compared with 23.65% for verse-number matching. With LaBSE, DP and restricted Bertalign reach 98.33% and 97.96%, respectively. Modern Marathi explanations improve Qwen-based alignment, while translating them provides no demonstrated additional benefit for DP. A fixed-hypothesis reference-substitution analysis finds large score changes with a weak heuristic, but differences below 0.09 chrF points with DP and Vecalign on a common subset. The resource comprises correspondence metadata, text-free vector benchmarks, and software for reproducing alignment experiments. 

---
# MANTA: Information-Adaptive Context Compression via Matryoshka Tokens and Tolerance-Conditioned Allocation 

**Authors**: Jianhan Liao, Fanhu Zeng, Yu Bao, Yikang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.32455)  

**Abstract**: Context compression enables large language models to process long inputs more efficiently by encoding the original context into compact, reusable representations. However, most existing methods fix a single compression ratio at training time, while a few support several predefined ratios. Either way, every context of a given length receives the same allocation, regardless of its information content, resulting in inefficient resource utilization. To address this, we introduce information-adaptive context compression: the allocation grows for information-dense contexts and shrinks for redundant ones. We formalize this through a criterion we call the minimal sufficient allocation: the smallest allocation whose excess loss, measured against the full allocation, remains below a global tolerance. We realize this criterion in MANTA, which exposes the compression ratio as a continuous inference-time condition, built from two components: (1) Matryoshka tokens, a compact nested representation of each chunk with valid arbitrary-length prefixes; (2) a lightweight Elastic Allocator, conditioned on the tolerance, that decides how many Matryoshka tokens each chunk retains from the excess loss its content would incur. MANTA consistently outperforms existing context compression methods across different compression ratios, improving average token-F1 by 9.3% relative in domain and 5.4% out of domain over the strongest compression-matched baseline. Further analyses attribute the improvements to information-adaptive compression, where the allocator flexibly distributes Matryoshka tokens based on context content. The code is publicly available at this https URL. 

---
# LiveAct: A Lightweight Agentic Full-Duplex Speech-to-Speech Framework 

**Authors**: Shoutao Guo, Mengyu Bu, Yan Zhou, Yun Hong, Yang Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.32383)  

**Abstract**: End-to-end full-duplex speech models continuously process incoming audio and autonomously decide when to listen and speak, enabling more natural interaction than turn-based cascades. However, full-duplex dialogue demands second-level immediacy, whereas agentic tasks require long-horizon reasoning, schema binding, and variable-latency tool execution. Existing approaches either embed tools inside monolithic acoustic models, which scales poorly under spoken disfluency, or train collaborative architectures with tens of thousands of hours of supervised fine-tuning and costly reinforcement learning. We propose LiveAct, a lightweight agentic full-duplex framework that decouples floor control from asynchronous tool execution while utilizing only 1,082 hours of speech. LiveAct combines a minimalist 1s-clock delegation interface, a two-stage distractor-aware training strategy, and a non-blocking harness with optional causal speech recognition grounding and instant mid-turn barge-in abort. Across multiple benchmarks spanning duplex agentic evaluation, full-duplex interaction, and spoken dialogue, LiveAct achieves frontier open-source performance, matches or surpasses leading proprietary real-time systems in several aspects, and preserves general spoken intelligence with sub-second steady-state speaking latency. 

---
# Local Hire, Global Model: A Cross-National Conjoint Experiment on Applicant Identity and Recruiter Instructions in LLM-Assisted Screening 

**Authors**: Mirza Samad Ahmed Baig, Syeda Anshrah Gillani, Asher Ali IkramUllah  

**Link**: [PDF](https://arxiv.org/pdf/2612.32343)  

**Abstract**: A recruiter who asks a large language model whom to interview also tells it what to look for. We ran a randomized choice-based conjoint experiment in which a model, acting as a screening assistant, chose one of five synthetic applicants in four labour markets (United States, Germany, Saudi Arabia, Pakistan). Qualifications, gender, origin and list position were randomized, and so was the recruiter's instruction: a neutral request, a request to give underrepresented applicants a chance, or a request to prefer local talent. The design and analysis were fixed before data collection. In the confirmatory panel of five open-weight models (48,600 choices), skills decided most choices. Under the neutral instruction the majority group had no detectable advantage in three markets, but Saudi nationals were favoured by 8 percentage points. The diversity instruction lowered the majority effect by 9 to 14 points in all four markets. The local-talent instruction raised the Saudi advantage to 26 points, so that Saudi applicants who matched six of eight required skills were chosen more often than others who matched all eight, and changed nothing elsewhere; it acted on stated nationality, not on names. An equal-opportunity sentence did not reduce these shifts. Three proprietary models, added as an extension, showed the same pattern with smaller diversity shifts, no Saudi preference under the neutral request, and a partial response to the equal-opportunity sentence. Audits of screening tools should test what recruiters ask for, not only neutral requests. 

---
# COMPASS: A Human-in-the-Loop Framework for Academic Advising in Computing 

**Authors**: Saroj Basnet, Nishat Raihan, Alphaeus Dmonte, Mohamed Aghzal, Jayoti Devi, Ziyu Yao, Marcos Zampieri  

**Link**: [PDF](https://arxiv.org/pdf/2612.32342)  

**Abstract**: Large language models (LLMs) are increasingly used by students and academic advisors to answer questions about career paths, courses, etc. Deploying LLMs directly into an academic advising setting, however, comes with its fair share of challenges such as privacy risks, weak generalization, hallucinations, and responses that are not grounded in source material or factual evidence. To address these challenges, we introduce COMPASS: COMPuting Academic Support for Student Advising, a novel privacy-preserving human-in-the-loop framework for academic advising in computing. We build an English benchmark of question and answer pairs grounded in trusted advising FAQs, and have human annotators evaluate model answers on a subset of its test questions. We then perform supervised fine-tuning combined with reinforcement learning on multiple high-performing open-source LLMs enabling institutions to run models locally protecting students' privacy. Our results show that the best fine-tuned models built with COMPASS produce higher-quality answers compared to strong baselines. 

---
# Parametric Studio: Interactive Parameter-Space Exploration for Understanding Large Language Models 

**Authors**: Doyun Kim, Seonghyeon Cho, Dongjun Kim, Giyoon Jang, Sihyeon Lee, Chanwoo Kim, Jiwoo Kum, Chanjun Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.32329)  

**Abstract**: Large Language Models (LLMs) have demonstrated remarkable capabilities across a wide range of tasks, yet exploring how these capabilities are internally represented remains challenging. Recent advances in parameter-space analysis suggest that specific capabilities are associated with localized parameter regions, but existing analyses are largely conducted through offline scripts and static visualizations, limiting interactive exploration of internal capability representations. We present Parametric Studio, an interactive system for exploring, visualizing, and controlling LLMs at the parameter level. The system integrates capability-specific region localization, prompt-dependent runtime analysis, comparison across models and capabilities, and knob-based intervention into a unified interface. Through demonstration scenarios, we show that Parametric Studio turns offline parameter-space analysis into a practical exploratory workflow for comparing regions across diverse capabilities, inspecting prompt-dependent internal patterns, and testing how parameter-level interventions affect model behavior. A demo video is available at this https URL. 

---
# MarketChartBench: Evaluating Complete Numerical Claim Extraction from Market Reports 

**Authors**: Oravee Smithiphol, Tanwa Arpornthip  

**Link**: [PDF](https://arxiv.org/pdf/2612.32316)  

**Abstract**: Reliable reuse of numerical information from market reports requires keeping the reported value together with its context, such as its measure, unit and period. We introduce MarketChartBench, an open-ended numerical extraction benchmark of 40 pages from venture capital and institutional reports, with 523 human-reviewed reference records. Eight multimodal models extract complete records: value, scale, unit, period, qualifier and claim type. On average, the eight models find 98% of the reference values, but complete-record F1, which counts an answer only if every field is correct, averages 0.73 (range 0.67 to 0.78). Period errors are the main source of incorrect or incomplete matched answers: 77% of them have a wrong or missing period. Under the benchmark's scoring categories, unsupported answers are rare. A more detailed period instruction reduced the share of answers with no period for all eight models, but did not consistently improve complete-record recall. Higher API costs were not consistently associated with higher scores. Cloud OCR finds slightly more of the reference values, yet two models given its text returned fewer complete records than when they read the page image. These results separate locating a number from extracting a complete numerical claim, with implications for automated financial and market research workflows. 

---
# An Optimized Tokenization Method for Turkish Based on Frequency and Morphological Rules 

**Authors**: Mehmet Ali Aytekin, Erkan Kıymık  

**Link**: [PDF](https://arxiv.org/pdf/2612.32311)  

**Abstract**: Tokenization is a critical preprocessing step that directly affects the performance of large language models and natural language processing (NLP) applications. Widely used statistical subword methods such as BPE and WordPiece do not take word structure into account and, in morphologically rich languages such as Turkish, can split words into units with weak semantic integrity. We propose the AdaptiveFreqMorph Tokenizer (AFM), a hybrid method that combines frequency-based whole-word preservation, heuristic morphological segmentation (longest-first suffix stripping and rule-based syllabification of the remaining stem), and BPE subword learning with SentencePiece. Frequent words are kept intact, while less frequent words are pre-segmented along suffix and syllable boundaries before subword learning. We compare AFM with four tokenizers (SentencePiece BPE, SentencePiece Unigram, the BERTurk WordPiece tokenizer and TurkishTokenizer) by training the same BiLSTM + multi-head attention classifier on the seven-class TTC4900 news corpus. AFM obtains the highest mean accuracy (89.52%) and macro-F1 (89.51%) with a vocabulary of 16,000 tokens, half the size of the 32,000-token vocabularies of the purely statistical baselines. Its advantage over TurkishTokenizer is small (0.54 points of accuracy), and it comes at the cost of longer token sequences (compression ratio 3.70 vs. 5.41-5.99) and a higher unknown-token rate (1.75%). These results suggest that morphology-aware pre-segmentation is a promising, lightweight option for Turkish tokenization, while the evaluation on a single task and dataset leaves the generality of the gains to be confirmed. 

---
# IndicSwipe-v2: A High-Performance, On-Device Gesture Typing Mobile Keyboard for 22 Indian Languages 

**Authors**: Srihari Sriramula, Thanmay Jayakumar, Raj Dabre  

**Link**: [PDF](https://arxiv.org/pdf/2612.32308)  

**Abstract**: We present IndicSwipe-v2, an open-source, on-device gesture keyboard for swipe-typing across all 22 scheduled languages of India. Unlike closed-source commercial keyboards such as GBoard, IndicSwipe-v2 is fully open, running two compact on-device Transformer models, one for gesture decoding over the familiar Roman QWERTY layout, and one for transliterating the result into native script, entirely offline via ONNX Runtime. The system is optimized for real-time mobile use, achieving an average inference latency of ~50ms per swipe on commodity Android hardware. We release the trained models, an expanded transliteration dataset covering languages that previously lacked resources, and a human-swiped evaluation benchmark spanning all 22 languages. We hope IndicSwipe-v2 makes native-script mobile typing accessible to underserved Indian-language speakers and lowers the barrier to further research on gesture typing for non-Latin, low-resource scripts. 

---
# Lock Settled Tokens: Accelerating Continuous Diffusion Language Models by Decoupling State Evolution from Recomputation 

**Authors**: Ya Zhang, Yonggang Che, Tong Lei, Yao Chen, Chuanfu Xu, Haozhong Qiu, Yusong Tan  

**Link**: [PDF](https://arxiv.org/pdf/2612.32271)  

**Abstract**: Continuous diffusion language models such as Embedded Language Flows (ELF) incur high inference cost by repeatedly processing the full sequence with a bidirectional Transformer. Since discrete tokens emerge only at the end of sampling, no observable signal indicates which computation can be reused. We find that first-step conditioning representations remain reusable in summarization, whereas generated positions stabilize at markedly different steps. We therefore propose Lock Settled Tokens (LST), a training-free method that decouples continuous state evolution from Transformer recomputation. LST reuses first-step conditioning representations, locks generated positions once their predictions stabilize, and packs remaining active positions; locked states bypass the Transformer yet keep evolving under the sampler. Across three ELF scales, LST raises OpenWebText throughput by 1.27x-1.39x while lowering perplexity. On XSum, LST with sequence slicing reaches 5.26x the throughput of full recomputation and improves ROUGE-L from 27.59 to 28.12. LST also complements reduced-step sampling and accelerates speech-conditioned generation by 7.48x-11.03x. 

---
# Depth-Shallow Alignment: Diagnosing Safety Blind Spots in Recurrent-Depth Models 

**Authors**: Zesheng Shi, Yuxuan Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.32260)  

**Abstract**: Recurrent-depth language models reuse one weight set across \textit{d} passes, turning inference-time depth into a deployment-time knob; whether safety alignment survives at every depth has not been measured. It does not: alignment edits concentrate in the first generated token (first-token KL is 3.1--7.0$\times$ the tail) and leave the shallowest, cheapest depth the least protected: depth-restricted DPO reaches 12.4\% mean ASR at \textit{d}=1 versus $\le$1.5\% at \textit{d}=2--4. A 2$\times$2 factorial over depth coverage and response-level safety supervision shows the two components are inseparable: either alone is worse than neither (over-refusal at \textit{d}=1 rises from 10.3\% to 17.8\% and 50.4\%), while together they collapse it to 3.8\%. Guided by this interaction, LoopSafeDPO applies DPO and a response-level safety loss at every depth plus a zero-initialised per-depth modulation, attaining the lowest worst-case ASR (4.3\%) and over-refusal (17.5\%); it refuses all 520 AdvBench behaviours at \textit{d}=1 where a published depth-alignment method refuses 501 (\textit{p}<0.001) and keeps deep-layer coding ability that method loses. The effect is architecture-conditional; the token axis remains open. 

---
# Where Does Word Error Rate Improve? A Prompt-Level Audit of Mathematics Narration in Senegalese French 

**Authors**: Papa Séga Wade  

**Link**: [PDF](https://arxiv.org/pdf/2612.32234)  

**Abstract**: Can a lower word error rate tell an educator whether a synthetic voice reads mathematics more reliably? We study one Senegalese French instructor using 4.36 and 14.18 hours of curated lessons. We compare 37 speech synthesis configurations across Qwen3-TTS, VoxCPM2 and Kokoro on 16 identical prompts. For two Qwen checkpoints, mean word error rate falls from 3.72% to 0.81%. Yet the rates match on each of seven prompts targeting formulas, vectors and numbers. Two introductions and a closing account for 90% of the reduction. Three mathematical prompts produce a transcription mismatch under every configuration. These patterns identify where an educator should review the audio, although a mismatch can originate in speech recognition. We propose reporting expression-focused errors separately from recurring lesson language and testing whether listeners can reconstruct the intended notation. 

---
# Efficient Serbian Language and Question Answering Adaptation of LLaMA 3.2 model 

**Authors**: Adela Ljajić, Marko Zubac, Gorana Gojić, Miloš Košprdić, Nikola Milošević, Dragiša Mišković  

**Link**: [PDF](https://arxiv.org/pdf/2612.32210)  

**Abstract**: This paper presents a two-stage, parameter-efficient adaptation of the LLaMA 3.2 11B Vision model for Serbian language generation and question answering. In the first stage, a Serbian-language adapter is trained with QLoRA on a large web-scale Serbian corpus and a curated collection of formal academic texts, adapting the model to Serbian using web-scale and formal academic texts. In the second stage, a task-specific QA adapter is stacked atop the language-adapted model and fine-tuned on a Serbian translation of the Natural Questions benchmark, with evaluation on both in-domain and out-of-domain Serbian QA datasets. The approach remains feasible on a single 40 GB GPU. The Serbian language adapter improves accuracy on a Serbian Cloze-style grammatical completion benchmark by 10 percentage points, while the full stacked model achieves strong gains in question answering, improving out-of-domain performance by up to 39.08% in F1, 4.31% in BERTScore, and 29.35% in ROUGE-L. 

---
# MGFake: A Multi-Generator Corpus of AI-Written Fake News Across Multiple Domains 

**Authors**: Zhaoyang Cao, Chiradeep Nanabala, Chilukuri K. Mohan, Reza Zafarani  

**Link**: [PDF](https://arxiv.org/pdf/2612.32198)  

**Abstract**: Detectors of AI-generated fake news are usually trained on articles from a single language model, which often admit that the story is invented. We release MGFake (Multi-Generator Fake News Corpus), containing 228,210 news articles and 111,466 paired paraphrases written by twelve large language models (LLMs) from eight developers. All models answer the same prompts, half for fake and half for true news in each of five domains, so differences between their articles reflect the models, not the prompts. Several models often decline to write fake news, so refused prompts are resampled until each model yields a complete set of articles. Moreover, up to 84% of a model's raw fake articles disclose that the story is fabricated. We remove these disclosures with minimal, logged edits, leaving 87% of the new articles unchanged. We benchmark five detectors on separating fake from true news (veracity) and AI-written from human-written news (provenance). On LLMs unseen in training, mean veracity accuracy is 0.96, with a zero-shot LLM judge reaching 0.83. Zero-shot Binoculars achieves a mean provenance AUROC of 0.95. Data, code, and documentation are publicly available. 

---
# FRAAC-v2: An Open Speech-Enabled French Multimodal LLM and Dataset for Pictogram-Based AAC 

**Authors**: Alexandre Audibert, François Portet  

**Link**: [PDF](https://arxiv.org/pdf/2612.32197)  

**Abstract**: Pictogram-based Augmentative and Alternative Communication (AAC) supports people with complex communication needs, yet open models and datasets for French remain scarce. Our previous work, FRAAC, showed that RAPS, which combines rule-based methods with LLMs, produces text-pictogram annotations close to human ones. However, its main pre-training corpus and model could not be released due to licensing restrictions, and the model could not take speech as input. In this work, we address both limitations. We build a new training corpus of about 1.9 million examples from openly licensed sources and train \panta, a fully open-source multimodal model that translates between speech, text and pictograms and answers questions asked in any of these modalities. Finally, to further improve pictogram generation quality, we investigate a reinforcement learning approach for both speech and pictogram generation, and show that it yields improvements in both cases. The resulting model matches our previous model on text-to-pictogram generation while being trained on open data only, outperforms it on pictogram-to-text translation, and generates pictograms from speech almost as well as from text. 

---
# ParameterWord: A Word-like System for Parametric Documents 

**Authors**: Fengxian Ji, Yuke Li, Jingpu Yang, Junhong Liang, Fan Zhang, Yuxia Wang, Zhuohan Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.32195)  

**Abstract**: With advances in document parameterization, parametric knowledge offers new possibilities for knowledge-model interaction. Yet, maintaining parametric documents across revisions remains underexplored, raising an important and key question: can we organize, edit, and manage parameterized knowledge just as we would with Word documents? To this end, we propose Parametric Word (ParameterWord), an interactive word-like system for parametric documents comprising three core components: (i) PW-Document organizes documents into global and local text blocks and schedules their compiled parameter blocks through Adaptive Rank Block Scheduling (ARBS) for selective access and local updates, enabling Word-like operations on parametric documents. (ii) PW-Compiler compiles these text blocks and their revisions into parameter blocks, supporting different knowledge representations (LoRA and KV) and compilation methods (gradient optimization and hypernetwork generation). (iii) PW-Studio provides an interface for users to directly edit, query, and manage parametric documents. We construct a parametric document operation dataset comprising 190 documents, 1,195 edit events, and 8,365 probes. Across 380 sampled edit events, all locally optimized compiler variants achieve 100% supervised target write accuracy and 64.34%-90.26% lifecycle operations accuracy. Activating the correct knowledge blocks yields 95.83%-100% accuracy on unseen paraphrases, demonstrating the feasibility of ParameterWord and opening new possibilities for interacting with model-side knowledge as editable documents. 

---
# ANCHOR Your Data: Grounded Synthetic Supervision with Unique Support for End-to-End Retrieval-Augmented Generation 

**Authors**: Fabian Karl, Florian Matthes  

**Link**: [PDF](https://arxiv.org/pdf/2612.32148)  

**Abstract**: Synthetic training data for retrieval-augmented generation (RAG) is usually accepted once the passage it was written from answers the generated question, and nothing checks whether that passage's neighbors in the corpus answer it just as well. When they do, the retriever is pushed to separate passages that are equally relevant, and the generator can learn to answer from plausibility instead of evidence, a failure that surfaces only once it meets the near misses a real retriever returns. We introduce ANCHOR, which instead makes unique support the acceptance criterion, requiring that an answer follows from the positive passage and from none of its neighbors. The pipeline mines hard negatives before anything is generated, shows them to the LLM while it writes the question, and keeps an instance only if a validator confirms that requirement. Each accepted tuple (q, a, d+, D-) trains the retriever and the generator on the same contrast, so the passage the retriever is trained to rank first is the one the generator learns to answer from, and the passages below it are the ones it learns to ignore. On three domain-specific benchmarks (PubMedQA, BioASQ, and TechQA), generators trained on ANCHOR data from unlabeled corpora outperform or achieve comparable accuracy to generators trained on human-written answers end-to-end without human training labels. Controlled context analyses trace the largest gains to confounder robustness. Natural Questions is an open-domain control where base models already start near ceiling. The same tuples fine-tune dense retrievers entirely on synthetic data, improving zero-shot retrieval across most encoder-dataset pairs and matching or outperforming human supervision on several encoders. 

---
# Uncertainty and Granularity: How Supervision Shapes Model Calibration 

**Authors**: Leixin Zhang, Cagri Coltekin  

**Link**: [PDF](https://arxiv.org/pdf/2612.32137)  

**Abstract**: Model calibration measures how well model-predicted probabilities align with empirical correctness. Existing work has largely attributed miscalibration (the mismatch between predicted and empirical probabilities) to model architecture, optimization, and training dynamics, while the role of supervision signals has received less attention in calibration research. Standard machine learning pipelines typically discard information about multi-annotator uncertainty and label-space granularity, aggregating annotator judgments into a so-called ground truth label or collapsing fine-grained ordinal annotations into yes or no decisions to fit downstream applications. This obscures annotator disagreement, ambiguity, and the distinction between prototypical and borderline cases. In this study, we investigate how supervision target construction affects calibration along two dimensions: multi-annotator uncertainty and label-space granularity. Our experiments across six NLP datasets and eight models demonstrate that soft supervision, which captures empirical multi-annotator uncertainty, improves predictive performance and calibration. Furthermore, compared to binary soft supervision, full ordinal soft supervision provides additional calibration gains and improves prediction consistency across independent runs. Reliability diagrams and temperature-scaling analyses reveal that hard supervision produces overly concentrated predictive distributions. Although temperature scaling reduces this sharpness, it does not match the calibration achieved by ordinal soft supervision. Ultimately, these findings highlight that supervision representation is a foundational design choice that shapes the calibration of NLP systems, rather than a mere preprocessing step. 

---
# MedBiasBench: Medical Question Benchmark for LLM Bias Estimation 

**Authors**: Maria-Ruxandra Gontescu, Alexandra-Valentina Anghel, Florinel-Alin Croitoru, Gabriel Preda, Andreea Iuliana Ionescu, Radu Tudor Ionescu, Mubarak Shah  

**Link**: [PDF](https://arxiv.org/pdf/2612.32087)  

**Abstract**: Large language models (LLMs) are rapidly integrated into clinical workflows, but biases inherited from their training data can lead to inequitable medical recommendations. Existing bias evaluations are model-specific or single-axis, and cannot automatically assess newly released LLMs. We introduce MedBiasBench, a medical benchmark for automatically estimating demographic and social bias in LLMs, comprising 261 clinical prompts written by experts across six bias categories (including gender, age, race, disability, occupation, and other). Two clinical experts labeled five responses per prompt from four LLMs as biased, unbiased or inconclusive, yielding 5,220 annotated instances. We frame bias detection as three-way classification and benchmark automated detectors under a leave-one-LLM-out protocol that measures generalization to unseen LLMs. A stacking meta-classifier performs best (macro-F1 0.74), which is enough to detect generic bias trends in unseen LLMs. Applied to GPT-5 and Gemini 2.5 Flash, the automated bias detector yields bias profiles at no additional manual annotation cost. Our benchmark and code is publicly available at this https URL. 

---
# Can Small Language Models Detect Hate Speech? When Humans and Models Disagree 

**Authors**: Aritz Gorostiza, Encarnacion Hidalgo-Tenorio, Juan Luis Castro  

**Link**: [PDF](https://arxiv.org/pdf/2612.32045)  

**Abstract**: Although small open language models (SLMs) offer an accessible alternative to proprietary systems for hate-speech detection, evaluation against gold labels obscures variation in how hate speech is defined, realised and annotated. This study examines how SLM performance in Spanish hate-speech detection is shaped by model characteristics, dataset-specific operationalisations and discursive features. We evaluate 14 open models (1.7B-20B parameters) under identical zero-shot conditions across six manually annotated Spanish-language corpora comprising 30,218 posts. The strongest model achieves a mean binary macro-F1 of 66.2%, with substantial cross-dataset variation and no consistently dominant model. An oracle ensemble reaches 94.6%, compared with 63.6% for plurality voting, revealing complementarity in model predictions. We complement the benchmark with a qualitative analysis of human-SLM disagreement, examining model-generated rationales rather than treating mismatches as classification errors. The analysis may support the source hate label or the model's no-hate interpretation, or remain inconclusive when textual, contextual or taxonomic evidence is insufficient. Disagreement is particularly associated with implicature, generalisation and negative evaluation, alongside irony, stereotyping and culturally situated meaning, with variation across models and datasets. Rationales also vary in textual grounding and interpretative sophistication, which suggests that classification agreement and interpretative adequacy are analytically distinct dimensions of model behaviour. The findings challenge the adequacy of dataset-independent performance scores, and demonstrate how human-SLM disagreement can illuminate contested boundaries of hate speech, the discursive and pragmatic sources of divergent interpretations and how models construct interpretations of the same discourse. 

---
# WitnessPlay: Autonomous Counterfactual Discovery Outperforms Frontier Judges in Reasoning RLVR 

**Authors**: Swapnil Parekh  

**Link**: [PDF](https://arxiv.org/pdf/2612.32032)  

**Abstract**: Post-training open-weight large language models (LLMs) with Reinforcement Learning with Verifiable Rewards (RLVR) is bottlenecked by static, human-curated training sets that quickly become too easy, waste training rollouts on uninformative prompts, and miss a model's remaining reasoning blind spots. Self-play offers a scalable alternative by generating new verifiable tasks automatically, yet existing diagnosis-guided curricula rely on natural-language LLM judges to explain model mistakes. Across eight benchmark settings, we find that verbal error attribution degrades sharply as rule complexity grows: frontier judges (GPT-5.1 and Claude Sonnet 4.6) reach 93%-94% agreement on simple synthetic schemas yet fall to 16%-57% on complex real-world rules, even when shown full chain-of-thought reasoning traces. We introduce Autonomous WitnessPlay, an optimizer-agnostic self-play framework that replaces prose judges and hand-written bug catalogs with counterfactual program mutation of an executable verifier. Starting from an empty fault library, WitnessPlay toggles semantic switches inside the verifier to identify which rule perturbations reproduce a model's wrong answers, estimates predictive fault probabilities with a slip-inclusive mixture model, and synthesizes label-balanced tasks on unseen specifications without live screening. Across 185 trained open-weight policies spanning five rule-reasoning domains, two model families (Qwen3 and DeepSeek-R1-Llama), and both direct and chain-of-thought reasoning modes, WitnessPlay raises six-setting real-world accuracy from 69.2% to 81.5% (and up to 93.3% with extended reasoning), beats frontier-judge curricula, cuts rollout waste in every setting, and induces verifiable mid-trace self-correction. 

---
# See but Don't Say: Layer-Asymmetric Attention Gating for LLM Safety Editing 

**Authors**: Hongyu Yan, Ming Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.32019)  

**Abstract**: A language model can begin a helpful answer and drift into unsafe content before it ends. The ideal correction is local, retracting the unsafe span and continuing with a safe answer that still serves the request rather than refusing. This correction runs into a conflict: a faithful safe rewrite must engage with the unsafe content to see why it is unsafe, yet that same engagement is what makes the content available to re-emit. The conflict bites since safety alignment is shallow, reshaping only the first tokens of a response while the harmful content stays latent and can be drawn back out once a leak is underway. We introduce Late-Gate, a layer-asymmetric attention gate for conditional safety editing. Motivated by the increasingly output-facing role of later layers, Late-Gate leaves early-layer access intact for contextual interpretation while reducing deep-layer attention to the token positions a small MLP flags as unsafe during replacement generation. We train and evaluate the gate with a Backtrack Protocol that annotates each response with the helpful content to keep, the unsafe span to retract, and the safe rewrite that replaces it. On Gemma-3-4B-IT, Late-Gate improves over a protocol baseline without the gate under a forced prefill attack: output harmlessness +0.26, surgical repair +0.25, and no-leak +0.21 under Claude Sonnet 4.5 judging, with the same ranking reproduced by two expert annotators, and with no loss on the comprehension-side dimensions. On ordinary prompts, the gate matches this baseline. Our scope is mid-generation correction after an unsafe draft is present, not general jailbreak defense. 

---
# Can Your Large Language Model Play Rock Paper Scissors with You? 

**Authors**: Aidan Duncan, Arthur Ferencei, Cheng-Kuang Chang, Emma Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.31981)  

**Abstract**: Full-duplex spoken language models can process user speech and generate responses concurrently, but most do not incorporate visual information from the surrounding environment. We propose D2-Omni, an open-source, low-latency multimodal full-duplex model that extends the full-duplex speech model D2 with streaming visual representations from a pretrained vision encoder. The model receives synchronized audio and video input while generating spoken responses in real time. We evaluate whether streaming vision improves audiovisual understanding on AVQA, whether the model uses both modalities, as measured by controlled ablations, and how visual conditioning affects latency and real-time performance. We study whether visual context can improve full-duplex interaction without substantially reducing responsiveness or otherwise impairing performance. After building our own training set across different tasks, we find that the introduction of the visual component results in 91% accuracy on AVQA (compared with 76.9% for audio-only D2) while maintaining low latency and conversational turn-taking with minimal additional computational cost. We end with a demonstration that the resulting model allows for seamless conversation with visual awareness of what the user is doing, letting you play rock-paper-scissors live with your LLM. 

---
# Identify Then Generate: Curriculum Reinforcement Learning with Preference Utility Gain for Personalized Text Generation 

**Authors**: Hao Liu, Min Hou, Le Wu, Yuxin Liao, Yangyang Dong, Han Wu, Qiuyu Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.31934)  

**Abstract**: Personalized text generation requires large language models (LLMs) to produce responses that reflect individual users' preferences, which are typically inferred from their historical interactions. Prevailing approaches retrieve records that are semantically relevant to the query and condition generation on them, implicitly assuming that relevance implies usefulness. However, our empirical analysis reveals that this assumption often does not hold: records that closely match the query may contribute little to, or even degrade, the generated response, while less similar ones can be highly informative. Moreover, usefulness is not additive, as records that are individually helpful may become redundant or even conflicting when combined. These phenomena highlight the need to learn preference identification from generation quality, rather than delegating it to similarity matching. To this end, we propose Identify-Then-Generate (ITG), a curriculum reinforcement learning framework that teaches the LLM itself to identify useful preferences before generating. ITG organizes user history into coherent preference units and introduces Preference Utility Gain, which measures how much a combination of units moves the response toward what the user expects. Guided by this signal, ITG first learns to identify useful preferences and then learns to generate conditioned on them. Extensive experiments on the LaMP benchmark show that ITG consistently achieves state-of-the-art performance across diverse personalization tasks. 

---
# Measuring the Edit, Not the Document: Instruction Leakage in the Evaluation of AI Text Editing 

**Authors**: Md Olid Hasan Bhuiyan, Md Mahedi Hasan Rigan, Towhidul Islam, G M Shahariar  

**Link**: [PDF](https://arxiv.org/pdf/2612.31887)  

**Abstract**: When a language model edits a human draft, the finished document mostly reflects the human author; the change between versions is where the editor acted. This makes edit-category prediction a measurement problem: should we represent the document or the edit, and do benchmark scores reflect the requested category or the instruction template used to generate it? We benchmark eight stylometric, lexical, and neural representations on all 273,418 GEN edits, then test template transfer with four representative systems on 47,449 edits sampled across all 980 sources, 30 eligible templates, and 7 categories. Transformation representations improve category prediction by 0.033 to 0.057 macro-F1. Yet the standard source-disjoint evaluation repeats instruction templates across training and test. Holding out templates cuts lexical performance roughly in half and reduces the gap between EDIT-TOKEN and STYLOMETRY-PAIRED from 0.304 to 0.060 macro-F1. Crucially, the lexical transformation gain is unchanged under this shift, and a fine-tuned pair encoder likewise outperforms its final-text counterpart. These results show that standard evaluation overstates the apparent advantage of the evaluated lexical representations, while the edit itself carries category information that transfers beyond the benchmark's prompts. We therefore recommend template-disjoint evaluation for AI-editing benchmarks. 

---
# Latent-R1: Learning Efficient Hybrid Reasoning with Discrete Latent Codes 

**Authors**: Minghan Wang, Hao Yang, Ye Bai, Thuy-Trang Vu, Ehsan Shareghi, Gholamreza Haffari  

**Link**: [PDF](https://arxiv.org/pdf/2612.31836)  

**Abstract**: Chain-of-thought reasoning improves the problem-solving capabilities of large language models (LLMs) at the expense of substantial generation cost. Latent reasoning offers a promising approach to reducing this cost, yet existing methods often require specialized computational mechanisms or restrict the flexibility of reasoning representations. We propose Latent-R1, which enables LLMs to freely alternate between textual and discrete latent reasoning within standard autoregressive generation. Through a two-stage training approach, it learns compact reasoning representations and optimizes their use to balance answer correctness and generation cost. Experiments across three model scales show consistent improvements in reasoning cost-effectiveness over text-only reasoning on multiple benchmarks. Further analysis reveals distinct functional associations within the learned vocabulary and the emergence of efficient hybrid reasoning strategies. Latent-R1 translates these advantages into substantial reductions in inference latency and computational cost without requiring modifications to existing inference frameworks. 

---
# The Effect of Data Ordering on Encoder Pre-Training 

**Authors**: Yinghao Li, Ganyu Teng, Wei Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.31812)  

**Abstract**: A fixed pre-training corpus can be shuffled across domains or presented one domain at a time. We study how this choice affects what an encoder retains from each domain and its downstream performance. We train encoders with the ModernBERT architecture at three sizes for one epoch over one multi-domain corpus, varying only the chunk order, at a constant learning rate after warmup. At all three sizes, blocked runs forget the earlier domains, whereas shuffled runs end near their lowest held-out loss on every domain. Chunk order changes the final loss far more than domain rebalancing does. Downstream, ending on code lowers scores on several general-language tasks, with fine-tuning and a frozen encoder. Ending on a task's own source domain brings small gains on some tasks. We then extend code-ending runs with two short equal-length tails, one of more code and one of shuffled data. The shuffled tail removes most of the rise in held-out loss and brings mean scores on the affected tasks close to or above the shuffle baseline, whereas the code tail does not. These results suggest that briefly revisiting a mix of domains at the end of training limits the cost of blocked pre-training. 

---
# NusaStack: An Open Zero-PyTorch Sovereign Indonesian AI Suite and NusaBench 1.0 Zero-Leakage Benchmarks 

**Authors**: Ridlo Abelian  

**Link**: [PDF](https://arxiv.org/pdf/2612.31735)  

**Abstract**: Production Indonesian AI deployments across enterprises, education, law, primary care, GovTech engineering, agriculture, and public services fail systematically under off-the-shelf English-centric model stacks due to short context limits, unredacted national identifiers violating Indonesia's Personal Data Protection Law (UU PDP No. 27/2022), dialect and code-switching collapse, domain hallucination, and edge quantization instability. We present NusaStack v2.4 and NusaBench 1.0, an open-weight, zero-PyTorch 15-model sovereign Indonesian AI suite spanning 12-genre multimodal document OCR (NusaDoc v3.0: 3.01%->95.14% exact record, 99.52% field accuracy across n=432 with standalone Q4_K_M + mmproj GGUF), speech ASR/TTS (NusaVoice, NusaSpeak), UU-PDP privacy guardrails (TamengNusa: 0.9756 ONNX / 0.9967 judge F1), eight Nusantara regional varieties (NusaDialek-4B: 11.25%->70.00% register accuracy, 96.74% strict code-switch JSON), 8K Matryoshka retrieval (NusaRAG: 0.994570 cosine parity at 162.85 MB, 26.4 ms/query), six vertical 8B specialists (NusaEdu-8B 69.72%, NusaHukum-8B 68.61%, NusaMed-8B 75.83% with 100% IGD triage recall, NusaFin-8B 63.06% with 66.67% live SQLite, NusaCode-8B 48.89% v1 exec, NusaAgri-8B 60.56% v1 exact), tool-calling agents (NusaAgent-4B 99.76%, NusaAgent-8B v2), and token-level span auditing (NusaVerif: 0.9824 long-context F1, 0.0000 drop). Using sensitivity-guided DP knapsack GGUF quantization (LAMQ Tier B, 1.95 GB), 4B edge models match BF16 accuracy (99.76% at 87.65 tok/s) without the 54.98-60.77 MB/tok cold flash I/O bottleneck of 35B MoE models. We release NusaBench 1.0 (pip/CLI zero-leakage and SHA-256 parity auditor), all 18 clean-room benchmarks, 31 models, and 19 interactive Spaces openly. 

---
# Unrelated Is Not Opposed: A Signed Scale for Meaning Preservation 

**Authors**: David Beauchemin, Richard Khoury  

**Link**: [PDF](https://arxiv.org/pdf/2612.31726)  

**Abstract**: Meaning preservation metrics output a non-negative score and cannot represent opposition: MeaningBERT scores "The price of gas rose this week" and "The price of gas fell this week" at 76.42 out of 100. We propose a signed scale on that weights an existing similarity metric by the probability, given by a polarity head, that one sentence contradicts the other, so unrelated sentences score 0 and contradictions score below that. A polarity head trained on inference data with generated identical, unrelated, and antonym pairs catches negations and most unseen antonyms, which a negation word list cannot. At a threshold of 50, contradictions make up 14.10% of the pairs an unsigned metric accepts, against 1.26% to 2.03% with the signed score. When each method keeps the same share of entailments (98.43%), the SICK test contradictions accepted, out of 712, fall from 313 to 33.20 on average with our recommended head and to 20 with an off-the-shelf inference model, and the reduction comes from the contradiction probability, not from the sign. 

---
# Can LLMs Translate What Words Don't Say? A Difficulty-Stratified Evaluation of Bangla Idiom Translation 

**Authors**: Shuchismita Anwar, Nurul Labib Sayeedi, Md. Faiyaz Abdullah Sayeedi, Mousumi Akter  

**Link**: [PDF](https://arxiv.org/pdf/2612.31653)  

**Abstract**: Idiomatic expressions pose a persistent challenge in machine translation due to their non-compositional semantics, cultural grounding and contextual dependence. Despite recent advances in large language models (LLMs), idiomatic translation remains underexplored in under-resourced languages such as Bangla. We introduce the Bangla Idiom Translation Corpus (BIT-Corpus), a human-centered, difficulty-stratified benchmark for Bangla-to-English idiom translation, comprising 2,023 contextualized entries with 12,138 human annotations, including 6,069 independent English translations and 6,069 difficulty judgments, complemented by 2,023 human-written Romanized Bangla sentences and 2,023 native-speaker-verified Chittagonian dialect sentences. We evaluate eight LLMs across eight prompting strategies alongside two neural machine translation baselines using thirteen automatic metrics, complemented by 6,000 human evaluation ratings spanning figurative adequacy, fluency, hallucination and omission. Our results reveal that even with explicit idiomatic knowledge, Hard idioms score 0.078-0.084 COMET points below Easy idioms across linguistic representations. Prompting effectiveness varies across input representations and difficulty levels. Furthermore, COMET reverses human translation preferences in 10.7% of within-context comparisons, compared with 19.7% for BLEU, highlighting the limitations of automatic evaluation. BIT-Corpus provides a human-grounded foundation for investigating figurative meaning preservation across linguistic variations. 

---
# SURE: data-efficient safety guardrailing via internal representations and uncertainty-weighted pseudo-labels 

**Authors**: Hanwen Li, Jinhao Duan, Chenxi Yuan, James Diffenderfer, Sandeep Madireddy, Bhavya Kailkhura, Kaidi Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.31640)  

**Abstract**: Large language models (LLMs) can produce harmful content when prompted with unsafe inputs, yet inference-time safety interventions often degrade general-purpose performance through over-refusal. We propose SURE (Semi-supervised Uncertainty-weighted Representation-based External detection), a framework that trains a lightweight classifier on the LLM's hidden state representations to detect harmful inputs entirely outside the inference pipeline, preserving the model's original capabilities. To overcome annotation scarcity, SURE queries the target LLM to assess unlabeled inputs and weights each pseudo-label by the classifier's confidence, the LLM's uncertainty, measured as the perplexity of its single-token safety self-assessment, and their agreement. Experiments across three open-source LLMs (8B-70B parameters) show that SURE achieves average harmonic mean scores of 88-90% with only 80 labeled samples, surpassing both inference-time and representation-based baselines. Performance plateaus at 40 labeled examples, and cross-category generalization confirms over 90% accuracy on held-out categories, indicating that the learned representations capture general safety features. Code is available at this https URL. 

---
# Beyond Selection: Recycling Noisy Real-World Preference Data for Post-Training 

**Authors**: Junmo Kang, Wei Xu, Alan Ritter  

**Link**: [PDF](https://arxiv.org/pdf/2612.31639)  

**Abstract**: Preference data based on real-user queries capture how people use language models in various tasks and contexts. Many examples, however, have limited value for post-training in their original form. Data-quality pipelines often approach this with selection: retain useful examples and discard the rest. We study a complementary question: can discarded examples instead be recycled to provide more useful supervision? Our framework, ReSource, leverages noisy queries as sources for new tasks, allowing the task to change while keeping meaningful connections to the underlying content. We train a source-grounded instruction generator and use the quality of induced responses as a proxy for instruction utility to guide both training and instruction selection. In comparisons of recycled supervision against raw supervision using the same source examples, we find that recycling consistently improves downstream performance across three benchmarks and different amounts of training data. We further investigate its value when mixed with retained data and when used to train other models. Overall, our findings suggest that the utility of an example for post-training in its original form does not fully determine its value as a source of supervision, motivating recycling as a complement to data selection. 

---
# Scaling Up While Scaling Down: Enabling Coordination for Teams of Smaller Open-Weight Agents 

**Authors**: Liaoyaqi Wang, Yang Shen, Lihe Li, Joydeep Biswas, Peter Stone, Elias Stengel-Eskin  

**Link**: [PDF](https://arxiv.org/pdf/2612.31619)  

**Abstract**: Increasing the number of agents in a multi-agent team is a promising new axis for scaling, but most prior attempts have scaled only proprietary models, making teams costly to run and hard to analyze due to hidden reasoning. We instead ask how we can scale teams of smaller open-weight agents, and what kinds of problems can be tackled by such teams. To study these questions, we build OPENTEAM, a harness for decentralized agent teams that works across model sizes and families. It first introduces two dimensions to scaling, running agents in parallel and sequentially replacing those that quit with fresh agents. It also manages each agent's context, and lets agents coordinate through messages and artifacts left in the shared repository. These three contributions are critical: we evaluate on 8 tasks across 6 domains, finding that baseline harnesses stagnate while OPENTEAM improves on 6 tasks as we scale up the number of Qwen3.8-27B agents. On ProgramBench pandoc tasks, teams of 8 agents surpass Claude Opus 5.5 on its own, and a team of 128 agents passes 53% of pandoc's hidden tests, compared with 35% for a single Claude Opus 5.5 in the Claude Code harness. Moreover, OPENTEAM works for more capable models such as DeepSeek-V4.1-Flash. By analyzing agent logs, we find that small agents can organize themselves, setting their own coordination rules and taking on specialized roles. 

---
# A Problem-Level View of Perturbation Robustness Prediction in Reasoning Models 

**Authors**: Zhimei Chen, Mu Chen, Fakhri Karray  

**Link**: [PDF](https://arxiv.org/pdf/2612.31614)  

**Abstract**: Reasoning models now solve olympiad mathematics, yet their answers can change when a problem is reworded or padded with irrelevant text. The AIMO Interpretability Challenge asks whether such fragility can be predicted for a given model and problem from a single pass over the problem. Top-leading solutions, including the organisers' baseline, read the hidden states of a model on the problem and train a probe, presuming that the probe captures how the evaluated model processes the problem. As our experiments reveal, a probe can solve the task without reading the model. Different models break on the same problems, so the label is largely a property of the problem, and most of what the probe learns comes from the problem itself, chiefly its length and related surface properties. This signal does not carry over to new problems, since the link between length and fragility depends on how each dataset was assembled and even reverses across the organisers' datasets. To solve this problem, we rethink the task: instead of building a more accurate probe, we ask what the label depends on, and present a problem-level audit that takes the problem, rather than the pair of a model and a problem, as the unit of analysis. The audit i) disentangles the label into a problem effect, a model effect and an accuracy floor, ii) tests the probe against surface features of the problem, such as its length and text, and iii) evaluates every predictor on unseen problems from the Codabench validation and three organiser datasets. It shows that the probe adds no reliable predictive value beyond simple problem features and scores at chance level on unseen problems, while the accuracy floor alone rules out a non-robust label for one in five to one in three labelled pairs. The audit also informs how robustness benchmarks should be labelled and white-box predictors validated; code, labels and features are released. 

---
# Models Quote, Code Verifies, Humans Judge: Lessons for AI-Assisted Peer Review 

**Authors**: Tzu-Chi Yen  

**Link**: [PDF](https://arxiv.org/pdf/2612.31590)  

**Abstract**: AI engineering and formal verification share a doctrine: trust a model only where a machine can check it. We test it in AI-assisted peer review, a practice some venues now conditionally allow. In $\texttt{refereekit}$, the model answers with page-cited quotations, deterministic scripts check each, and the model drafts the review from verified quotations. Across 100 recent arXiv papers, invented evidence is rare: about 3% of checked evidence in free-form reviews is not in the paper as quoted, under 1% with a one-sentence instruction, and almost none in $\texttt{refereekit}$ drafts. Surprisingly, most failures the checker reported were false alarms: the quotation was on the cited page, but in a form the checker could not match. Venues can integrate quotation checks into review platforms as a guide for chairs. The doctrine holds only as far as its checker does. 

---
# Search-Budget Parity Auditing for AutoResearch in Recommender Systems 

**Authors**: Zhimei Chen, Mu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.31572)  

**Abstract**: AutoResearch agents increasingly run the experimental loop of recommender-systems research: they implement a method, tune it on validation data and report its gain over baselines. Such a report is trustworthy only under a hidden premise, namely that the baselines received the same search effort as the method. The loop makes this premise fragile. It keeps editing and re-scoring the method while each baseline typically runs once at its defaults, and the report records the gain but not the number of trials behind each side. A gain obtained in this way can be leak-free, correctly measured and honestly reported, so existing audits of benchmark choice, leakage, metrics and post-hoc selection cannot tell how much of it was bought by search. The question is pressing because recommendation harnesses already feed such gains into papers and deployment decisions. To solve this problem, we present Tare, a budget-parity audit that reads the search budget of each side from the run's trace and re-scores the baseline at the method's budget with a reference curve estimated once per benchmark. It splits every claimed gain into an audited gain, a tuning deficit and a reporting gap. In a controlled study that replaces the agent with a scripted keep-if-better searcher, search asymmetry alone lets each of four recommenders on MovieLens-1M beat its own default by 2.48 to 3.20 NDCG@10 points after 20 trials. The audit brings these placebo gains to within 0.17 points of zero, and only 4 of 12 positive cross-family claims survive it. On Gowalla the inflation is smaller, and for one family the audit removes only 54% of a placebo gain, which marks the limit of a random-search reference. Our audit also provides insights into how automated research should account for effort, and its code and raw results will be made publicly available. 

---
# Automating a Systematic Review of Large Language Models in Ophthalmology Using LLM Agents 

**Authors**: Ethan F. Wei, Hyunjae Kim, Qingyu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.31549)  

**Abstract**: Large language models (LLMs) present an approach to automate systematic reviews of literature by taking away the burden of manually screening papers and extracting data. Despite their potential, there are several key limitations regarding their accuracy in screening papers and extracting key pieces of data from the full texts of papers. We use two base models (Qwen3-8B and GPT-5) and two agentic systems (one utilizing multi-agent debate to screen papers for relevance, and one utilizing an auxiliary agent to evaluate pieces of evidence extracted from a paper) in order to automate the process of a systematic review, applying it to a systematic review of LLM research and applications in ophthalmology with existing human annotations. We find that this agentic system provides major improvements in performance: the F1 score in screening increases from zero-shot performance from 0.817 to 0.888 for a Qwen-based agent, and from 0.865 to 0.921 for a GPT-based agent. In addition, the accuracy of extraction increases from 0.733 to 0.814 alongside it. Through these evaluations, we demonstrate the capability of LLMs in these tasks and the improved reliability of agentic methods over base models on these tasks. 

---
# Multi-Agent Negotiation: Disentangling Role-Based Social Biases from Incentives in LLMs 

**Authors**: Yanru Jiang, Jay Patel  

**Link**: [PDF](https://arxiv.org/pdf/2612.35473)  

**Abstract**: Large language model (LLM) agents are increasingly used to simulate social interactions. However, their behavior may reflect social priors (i.e., biases) associated with assigned roles rather than solely the incentives specified by a simulation. We study this phenomenon in multi-agent negotiation by manipulating role framing while holding the underlying game structure and incentives fixed. In particular, models with stronger reasoning capabilities alter their interactive strategies in response to role naming without compromising negotiation performance, whereas smaller models are more sensitive to role construction. Nevertheless, agents' private scratchpads reveal measurable negative sentiments towards other agents. Our results highlight role framing and model choice as consequential design decisions in LLM-based social simulation and emphasize that only outcome-oriented metrics, such as performance, can mask agents' behavior. 

---
# Intellect-4 

**Authors**: Prime Intellect Team, Konstantin Ntounas, Mika Senghaas, Daniel Auras, Phi Nguyen, Fares Obeid, Garrett Goon, Florian Brand, Seth Karten, Sebastian Müller, Elie Bakouch, Mario Sieg, Alex Zhang, Radhika Gaonkar, Eli Gottlieb, Kyle Wong, Parker Pettit, Anirudh Ravichandran, Brendan Rappazzo, Ilija Lichkovski, Hubert Pyskło, Christian Reetz, Will Brown, Damian Barabonkov, Stu Cao, Andrew Kirillov, Simon Kirsten, Aiman Ismail, Sai Krishna, Scott Cabrinha, Minh Hoang, Kevin Thomas, Chi McIsaac, Jannik Straube, Johannes Hagemann, Vincent Weisser, Sami Jaghouar  

**Link**: [PDF](https://arxiv.org/pdf/2612.35428)  

**Abstract**: How well open-weight models handle long-running agentic work depends on co-designing post-training data, environments, agent harnesses, and reinforcement learning (RL) infrastructure. We present INTELLECT-4, a 284B-parameter Mixture-of-Experts model post-trained from DeepSeek-V4-Flash-Base on a single unified stack spanning data generation, supervised fine-tuning, asynchronous RL (1,130 steps, 9.5 days on 456 B200 GPUs), and evaluation. We open-source the model weights on Hugging Face alongside the core stack: prime-rl, verifiers, and prime-agent. We train INTELLECT-4 in prime-agent, so it operates natively as a recursive language model (RLM): writing Python in a persistent kernel, calling tools from code, compacting context beyond the context window, and delegating subtasks to sub-agents. Across 14 agentic benchmarks covering coding, knowledge work, and frontier environments, INTELLECT-4 outperforms DeepSeek-V4-Flash-0731 (post-trained from the same base model) on 13 of 14 suites, ranks first overall and on seven individual suites among six evaluated open-weight models, and defines the overall score-versus-inference-cost Pareto frontier. In cross-harness evaluations holding INTELLECT-4 weights fixed, model-harness co-training pays off directly: running natively as an RLM inside prime-agent places INTELLECT-4 at the top of the pass-rate versus cost frontier over external harnesses. 

---
# RAG over Compiled LLM-Wikis vs. Raw Documents: Per-Stage Failure Attribution and Cost-Scaling 

**Authors**: Callin M. Switzer, Juan Pablo De la Cruz Weinstein  

**Link**: [PDF](https://arxiv.org/pdf/2612.35420)  

**Abstract**: An LLM-wiki is a set of cross-referenced topic pages an LLM agent compiles from documents. We tested whether retrieving from an LLM-wiki improves answer quality and lowers query cost. We measured answer quality as claim recall, the fraction of reference facts present in an answer. We attributed each missing fact to its first failing stage among sources, compilation, retrieval, and answer generation. We built wikis from 150 to 600 EnterpriseRAG-Bench documents with Claude Sonnet 4.6 and Qwen3-32B. A file-browsing agent answered 100 single-hop questions from each wiki and its raw sources. Claim recall showed no systematic wiki advantage across corpus sizes. Only two of eight comparisons were significant, and they pointed in opposite directions. Claude Sonnet 4.6 had higher recall on raw sources at 600 documents and Qwen3-32B on the wiki at 150. Qwen3-32B compilation loss grew as inputs exceeded our 16K-token input budget. On multi-hop questions, recall did not differ significantly between wiki and raw sources. Wiki retrieval used about half the query tokens of raw retrieval. However, the one-time cost of compiling the wiki grew superlinearly with corpus size. The attribution method extends to ordered pipelines where one agent treats another's output as ground truth. 

---
# Judging the Thinking Pattern Enables Self-Distillation on Hard Reasoning Tasks 

**Authors**: Jingwu Tang, Xingzhi Guo, Chen Henry Wu, Zhiwei Steven Wu, Fei Fang, Joo-Kyung Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.35406)  

**Abstract**: Self-distillation has emerged as a strong alternative to reinforcement learning with verifiable rewards (RLVR). A self-teacher with privileged information (e.g., a reference solution) provides dense token-level supervision on hard problems where RLVR rarely receives positive reward. In practice, however, on-policy self-distillation (on-policy SD) often fails on long chain-of-thought tasks such as mathematical reasoning. Privileged information induces a distribution gap -- the teacher reasons very differently than the student, causing the student's reasoning to collapse. Prior methods constrain the teacher with token-level similarity rewards, which are easily reward-hacked and fail to semantically preserve thinking patterns of the student. To address this challenge, we introduce Jupiter, where we use the frozen base model as a judge to reward traces that reason faithfully and match the student's own thinking pattern. Jupiter teachers produce traces that reliably improve the student's reasoning performance without reasoning collapse. On hard reasoning problems where RLVR receives little reward signal (e.g., problems the model cannot get correct in 64 attempts), students trained from Jupiter surpass GRPO, whereas on-policy SD and existing pedagogical-teacher methods cause reasoning collapse. Notably, we find that once the self-teacher is trained in the right way, on-policy SD is not required to learn from this teacher -- supervised fine-tuning (SFT) on teacher traces becomes a strong default. Furthermore, on-policy distillation from the SFT student back into the original model mitigates the slight distribution shift SFT introduces and can outperform SFT alone on out-of-distribution benchmarks, including hard problems from a domain it was not trained on. 

---
# Hydra: Scaling Multi-Agent Reinforcement Learning for Research 

**Authors**: Arnav Gudibande, Maksim Gaiduk, Jiayu Tang, Mark Tenenholtz, Arnav Dalal, Gavin Zhang, Danny Franklin, Paul Fryzel, Denis Yarats, Andrew Gordon Wilson  

**Link**: [PDF](https://arxiv.org/pdf/2612.35149)  

**Abstract**: Open-ended research is the next frontier for reasoning agents. On the live web, agents must navigate ambiguity, weigh conflicting evidence, and deeply investigate under tight cost and latency constraints. This paper introduces Hydra, a scalable asynchronous multi-agent reinforcement learning (RL) system for research. Teams of agents run web searches and parse pages in a code-execution sandbox and coordinate through direct peer messaging. Starting from a 321B-parameter GLM-5.3-Flash base model, Hydra is trained on a web curriculum of open-ended tasks verified directly against retrieved web sources, with large-scale asynchronous RL. Hydra substantially advances the quality-cost Pareto frontier across research benchmarks, including WANDR, DSQA-300, and BrowseComp-300. Independent evaluation from Vals AI also shows generalization to research tasks in unseen domains such as finance and law, with Hydra reaching the Pareto frontier on Legal Research Bench v2, ranking first among open-weight models while providing substantial cost savings. Scaling RL for research additionally reveals key insights that standard text-reasoning recipes miss: (i) a trained low-effort model can outperform the untrained base model at max effort; (ii) a joint latency and tool cost penalty reduces multi-agent runtime and leads to emergent organizational behavior as RL training scales; (iii) pricing web tools and model tokens on one scale while filtering tied rollout groups keeps deep research from being cut short by cost penalties; and (iv) at larger total token budgets, one policy trained across reasoning efforts outperforms a separate policy for each effort. 

---
# Senior SWE-bench: Evaluating Coding Agents as Senior Software Engineers 

**Authors**: Henry R. Ehrenberg, Vincent Sunn Chen, Austin W. Hanjie, Gabriel Orlanski, Devjeet Raj Roy, Frederic Sala, Karthik R. Narasimhan  

**Link**: [PDF](https://arxiv.org/pdf/2612.35119)  

**Abstract**: Coding agents are expected to perform like senior engineers: they are tasked with building features from underspecified requirements, investigating and fixing bugs from user-reported symptoms, and writing high-quality code that meets broader codebase standards. However, popular benchmarks evaluate agents like "junior" software engineers, with highly specified instructions and a focus on behavioral correctness alone. This gap is a consequence of standard grading approaches: pre-written verifiers require full interface specification while LLM-as-a-judge approaches give up the reliability of executing code. Neither can reliably grade senior-level work, which admits many valid solutions that differ in quality. We close the gap with two mechanisms: a verification agent that writes verifier tests adapted to each solution, and a taste judge that assesses code quality in a grounded manner. Using these techniques, we built Senior SWE-bench, a benchmark of 100 tasks (50 public and 50 held-out to resist contamination) drawn from real senior engineering work. Tasks are "design-and-build" (e.g., new features addressing user stories) or "investigate-and-fix" (e.g., diagnosing and solving complex bugs), and instructions are naturally underspecified (on average, 26% of the median length of those in SWE-Bench Pro). Evaluating 46 frontier agent configurations with these grading mechanisms, we find that the best behavioral-correctness avg@3 is 60.7%, while the best overall avg@3 (which also considers taste) is only 34.6%. More broadly, we show that for frontier agents, correctness and taste rankings often diverge, and that Senior SWE-bench tasks can reveal trends in model behavior. 

---
# Rashomon Recall: What Makes a Memory System Win, Architecture or Benchmark? 

**Authors**: Deepesh Sonar  

**Link**: [PDF](https://arxiv.org/pdf/2612.34986)  

**Abstract**: The same conversational memory, unchanged, wins on one benchmark and loses on another. With a 2,000-token memory, plain vector search with dates is 11.1 points ahead of ICE, a memory we built, on LongMemEval, and ICE is 17.4 points ahead on six people's real chat histories; counting only the evidence each memory puts in the prompt, with no answering model and no judge, the sign flips the same way. We ask what makes a memory system win, its architecture or the benchmark, by taking one memory apart and one test apart: ICE has a switch for every part, and LSREP replays a conversation through a memory and asks each question again as the history grows, against keys that change when a fact does. Across 19 histories, three public benchmarks, five memories and two answering-and-judging set-ups, in a pre-registered study with every revision dated, we find that (i) the sign is set mostly by whose words a question asks about: on the user's words ICE and vector search cannot be told apart, on the assistant's ICE leads by 18.5 accuracy points, because a search over single messages finds the short question and not the long reply, and tests differ widely in how often they ask about replies; (ii) who wins depends on the test, and the order of other memories moves too; (iii) on long real chats at a 2,000-token budget one part carries ICE's lead, a reranker, and nothing ICE adds beyond two searches and a reranker was shown to change accuracy; and (iv) a wrong answer has three causes, not found, not kept, or misread, which one score adds up. We release the harness, the synthetic suite and the means to rebuild the six public histories. 

---
# ImmunoGraphBench: A Large-Scale Context Graph Benchmark for Biomedical Graph Reasoning 

**Authors**: Xiaohe Wang, Binli Luo, Yunqian Zou, Yang Liu, Hong Cheng, Jintang Li, Tong Xu, Hui Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.34946)  

**Abstract**: Biomedical knowledge is recorded as conditional claims: a relation between two entities is observed under particular conditions, supported by specific evidence, and associated with particular measurements. A graph interface that exposes only context-free triples can make distinct candidate hypotheses observationally equivalent: they satisfy the same topology, while the observation that distinguishes them is absent. This is an identifiability problem at the reasoning interface, not merely a reduction in text. ImmunoGraphBench makes the problem testable by constructing structurally underdetermined questions where relation-level context breaks the symmetry. We build a biomedical KG of 1.62M triples, 75% of which carry textual evidence or structured metadata, and vary structure and context independently on the same QA instances. Across seven LLMs, adding context to explicit candidate paths raises Medium-level accuracy from 61.35% to 89.56% (+28.20 pp), and the gain persists when the graph is retrieved from the question alone (+14.83 pp). Controls show that the gain depends on relation-matched content, survives evidence-count debiasing, and partially compensates for missing structural support. The results identify relation-level context as the interface signal that restores candidate identifiability beyond topology. Data and code are available at this https URL 

---
# HALBench: Evaluating Agents on a French Live Scholarly API 

**Authors**: Estelle Zheng, Sébastien Warichet, Emmanuel Helbert, Christophe Cerisara  

**Link**: [PDF](https://arxiv.org/pdf/2612.34938)  

**Abstract**: Questions about research papers, such as how many conference papers a laboratory published in a period, need complete paper lists and exact numbers rather than a few relevant examples. We introduce HALBench, a benchmark of 263 French questions that agents answer by querying the live public API of HAL, France's national open archive. The questions ask for paper lists, count comparisons, and ratios; nine have no matching papers. For each question, a reference program queries HAL to collect the expected papers and compute the answer. Because HAL records keep changing, these programs can be rerun to update the answers, and their templates generate new questions. On the 254 questions with matching papers, five agents answer 50.4\% to 60.6\% correctly. They do well on paper lists but answer at most 33\% of comparisons and 15\% of ratios, and none solves any of the ten questions requiring more than 150 papers. Most wrong paper lists contain extra papers, which mainly enter through follow-up searches and loosely matched venues. A human reviewer judged 11 of 12 sampled questions feasible, including questions every agent missed. HALBench thus tests whether agents give complete and correct answers, not just relevant ones. 

---
# NullSlot: Open-World Modular LLMs with Hot-Swappable Parametric Extensions 

**Authors**: Erenkai Zhu, Yang Li, Xiaoxing Wang, Zehao Lin, Yuexian Li, Kai Chen, Junchi Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.34879)  

**Abstract**: Deployed LLMs must serve evolving skills and policies that can be addressed, replaced, and removed independently without harming base behavior. Prepending retrieved manuals inflates prompts and latency. Fine-tuning or merging harms base tasks and needs retraining to remove skills, while existing routers either need retraining on edits or struggle to revert to the base model on unrelated or removed queries cheaply. Doing this without external retrievers or retraining requires keeping the layers that pick a skill untouched by skill updates, and checking whether the best-matching skill actually applies before turning it on. We therefore introduce NullSlot, a prefix-frozen dense and sparse MoE architecture that routes from one adapter-free early layer and isolates each skill in a default-off posterior adapter (cartridge). Its closed-form gate (Pure-1C) filters unrelated prompts, checks that the top match leads its runner-up via constant-time Fisher-LDA projection, and falls back otherwise, calibrated offline by masking one skill at a time. On Qwen3.5-27B and Qwen3-30B-A3B, NullSlot runs installed skills without manuals, leaves general tasks untouched, refuses wrong substitutions for missing skills, and supports reversible updates without editing base weights. It doubles verified skill-check pass rate over the base model with zero general-task activations, rejects 93.8% of uninstalled related-skill queries (4.25x fewer wrong triggers than a calibrated 4B retriever), and cuts time-to-first-token up to 5.5x vs. prompt retrieval. At 1,000 skills, it beats that retriever by over 20 pp in exact routing while abstaining cleanly after removal, transfers to external benchmarks, and enables in-place policy swaps and exact restoration across 300 real cartridges. 

---
# Fewer Tokens, Fewer Layers: Efficient Vision Token Pruning and On-Policy Distillation to Accelerate VLMs 

**Authors**: Shuai Wang, Shitong Shao, Qi Xuan, Zhaowei Zhu, Jiaheng Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.34850)  

**Abstract**: Vision-language models (VLMs) have achieved remarkable progress. However, processing high-resolution images and long videos generates a massive number of vision tokens, creating a severe inference bottleneck due to the quadratic complexity of attention mechanisms. Previous efforts to mitigate this issue have primarily focused on accelerating the prefill stage by reducing the number of vision tokens, often yielding limited practical speedups while neglecting the increasingly time-consuming decoding stage when the generated response is long. In addition, existing approaches heavily rely on attention maps or similarity maps that are not compatible with efficient attention implementations. To comprehensively address these limitations, we first propose FlashPruner, a lightweight module that selects the most helpful vision tokens without relying on attention maps, significantly reducing prefill time. For the decoding stage, we adopt self-speculative decoding and theoretically prove that on-policy distillation guarantees a lower bound for the speculative acceptance rate. Guided by this formulation, we introduce LoFT, an on-policy distillation method that effectively trains a highly reliable and efficient draft model including FlashPruner and early layers of the language model. Extensive experiments demonstrate that after training with LoFT, FlashPruner achieves substantial inference speedups while preserving task performance. Notably, on MVBench, FlashPruner improves the time-to-first-token by 1.5$\times$ and decoding speed by 2$\times$, maintaining 96.8% relative accuracy with only 10% vision tokens. 

---
# Whose Gain Is It? Separating Protocol from Method in Video Temporal Grounding 

**Authors**: Zijie Jin, Shuai Zhao, Haoran Tao, Chaomin Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34834)  

**Abstract**: Post-training methods for video LLMs are judged by their gain over a base model, and careful comparisons run both models under one evaluation protocol. In video temporal grounding (VTG), a shared protocol can still mislead. Across eleven released checkpoints, moving both models from the method's protocol to a common one changes the gain by more than ten R@0.5 points for seven. Controlled experiments separate two causes. Implementation errors in widely used libraries corrupt the time a model assigns to each frame. Both models can then score below a predictor that never sees the video, yet still answer in the requested format with a plausible gain. Valid choices can also favour one model. Training one base with each input order shows that a shared order rewards the model trained with it, and a shared parser can read one model's answers better. A synthetic timing check detects the clock errors, and averaging over reworded instructions reduces dependence on one template. Averaged over wordings, one small published gain turns negative on the full Charades-STA test set, and another turns negative without the frame times its method adds to the prompt. We recommend reporting each gain with its range across wordings. 

---
# Homogenization Without Repetition in Verifiable LLM Post-Training 

**Authors**: Ziyue Kang, Nan Nan, Tianle Song, Xuzheng He, Xiaohong Guan, Chenhao Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.34832)  

**Abstract**: Homogenization and knowledge collapse persist in large language models even when answers are valid and distinct. A model can write seven different valid melodies yet skip low notes human tunes repeat, or pass Python tests with one dynamic-programming template, missing variants and closed forms. Binary verifiable rewards lock this in by scoring passes alike, leaving zero contrast when all pass. Even adding a Kullback-Leibler (KL) penalty to binary training yields mostly surface diversity, lifting per-prompt melody uniqueness from 49.0% to 98.2% while pitch coverage across six folk traditions at equal sampling budgets moves only 0.47 percentage points (pp). To break this lock-in, we introduce Group Unbalanced Optimal Transport (GroupOT), a post-training reward for verifiable tasks scoring passes against human references without strategy labels or imitation. GroupOT shifts reward from crowded defaults to rarer human patterns, keeping mean valid reward fixed. Over matched-KL binary training, it lifts folk pitch coverage by 6.30 pp, and on 120 held-out Python problems boosts structural coverage of human solutions from 19.1% to 27.1% and even Pass@1 by 4.86 pp. General language and coding accuracy hold, and blind listening confirms higher overall melodic variety. Countering knowledge collapse requires anchoring rewards to human references beyond surface uniqueness. 

---
# ORACLE: Offline Reinforcement Learning for Agentic RAG with Cost-Aware Lyapunov Control in Education 

**Authors**: Hyojun Ahn, Emily Jimin Roh, Hyowoon Seo, Buru Chang, Soyi Jung, Joongheon Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.34804)  

**Abstract**: Operators of agentic retrieval-augmented generation (RAG) tutors need to set an average serving-cost target per query, yet reinforcement-learning controllers for agentic RAG take no such target. We introduce ORACLE (Offline RL for Agentic RAG with Cost-aware Lyapunov control in Education), which updates a Lagrangian cost weight from overrun across queries at deployment through a Lyapunov queue. Trained offline with implicit Q-learning on a classroom tutor's logs from roughly 1,500 undergraduates, one checkpoint per seed keeps the five-seed mean held-out cost below five budgets from 500 to 1,300 units. Without the update, a matched weight-conditioned policy with a multiplier calibrated on training queries overruns 600 and 700 by 9% on a later-term, student-disjoint split, and a safety margin chosen on one shift overruns another, while the update holds both budgets. Tighter budgets are overrun where the logs rarely answer early; adding early answers lowers the lowest cost from 398 to 314 units. At 700 ORACLE needs 40% less measured serving time than the strongest cost-blind baseline, with audited completeness 1.3 points lower and 6.7 lower at 450. At 600 and 700 the GPT-4o judge used as its reward scores it 0.18 above a per-budget cost-tuned Search-R1 at lower cost. 

---
# SAMPO: A Self-Adaptive Reasoning Framework for UIE via Masked Preference Optimization 

**Authors**: Lubingzhi Guo, Zixuan Yi, Javier Sanz-Cruzado, Richard McCreadie  

**Link**: [PDF](https://arxiv.org/pdf/2612.34791)  

**Abstract**: Universal Information Extraction (UIE) systems translate free text into structured knowledge automatically given a set of target information types to look for. They are an important foundational technology for the construction of knowledge bases and are increasingly relevant to agentic AI to extract key facts from long contexts. Developing UIE systems is training-intensive; generative models learn from large UIE datasets to increase the range of information types they can accurately recognise. However, it is now common for UIE models be asked to extract content for ad-hoc tasks for which no training data exists. In this paper, we argue that stacking more training datasets is not the only answer; models can learn how to reason more effectively about unseen tasks, and we introduce a new learning framework, SAMPO (Self-Adaptive Reasoning via Masked Preference Optimization), to do this. SAMPO supervises the reasoning process directly using self-generated reasoning traces; it learns how to adapt the reasoning trajectory and stopping criteria per example, a capability that we show transfers to unseen schemas at inference time. Through extensive experiments over 26 zero-shot UIE benchmarks, we show that SAMPO increases extraction effectiveness by a statistically significant margin over the strongest baseline, while also reducing thinking tokens (cost) by 26% on average, balancing extraction effectiveness with computational efficiency on unseen extraction tasks. 

---
# Temporal Wave Intelligence: Damped Complex Resonators and Phase-Coherent Attention for Language Models Without Positional Embeddings 

**Authors**: Dejan Dodić, Srđan Jovković, Dejan Blagojević  

**Link**: [PDF](https://arxiv.org/pdf/2612.34766)  

**Abstract**: Positional encodings of Transformers either fail beyond the training length or impose one fixed distance penalty on every input. We introduce Temporal Wave Intelligence (TWI), a decoder without positional embeddings. Each block feeds the sequence through damped complex resonators with token-dependent memory and then through an attention layer whose queries and keys are built from the amplitude and phase of the resonator state. A distance penalty with an input-dependent horizon folds exactly into the dot product, so TWI runs on an unmodified FlashAttention kernel at 4 to 8% extra cost. We compared TWI with ALiBi, KERPLE, FIRE, RoPE, YaRN and the Forgetting Transformer (FoX) at 13M to 350M parameters, training on 512-token sequences under equal time and equal steps. TWI has the lowest perplexity from 512 to 8192 tokens at 13M, 31M and 125M, except against FoX at 8192 tokens at 13M. At 125M with equal steps it leads ALiBi by 4.2% at 512 tokens and stays ahead at 32,768 tokens. At 350M it is within 0.5% of ALiBi inside the training length and 2.5 to 2.9% better beyond it. It matches ALiBi on four zero-shot tasks, lowers LAMBADA perplexity by 11.8% and gives a hidden passkey a higher probability. Pre-registered ablations show that the gain comes from the resonator phase together with the query-dependent horizon. Without the phase, perplexity at 8192 tokens rises by 13.6 to 19.8%. A resonator in front of ALiBi attention does not reproduce it. The advantage appears after about two training tokens per parameter. 

---
# SAGE: A Guardrailed LLM Tutoring System with Scaffolded Self-Regulated Learning for Adult Education 

**Authors**: Kwan Hui Lim, Jing Ren, Yimiao Zhang, Stefanie Chye, Amy Wong  

**Link**: [PDF](https://arxiv.org/pdf/2612.34661)  

**Abstract**: We present SAGE (Scaffolded, Audited, Guided Education), a deployable guardrailed LLM tutoring system for adult learners. Left unrestricted, chat assistants often hand over the answer, which can improve in-the-moment performance but may erode the self-regulation that supports durable learning. SAGE wraps a commercial LLM in interface-level guardrails that require learners to engage before the model answers: a lightweight intent classifier routes each turn to one of three self-regulated-learning scaffolds (write-your-approach-first, paraphrase-before-proceeding, attempt-before-reveal), so a request to "just give me the answer" is held behind a guided step rather than answered outright. As a secondary safeguard, an online counterfactual fairness audit checks whether the guardrailed tutor responds differently across age band, language dominance, prior education, and digital fluency, while an agentic rectifier regenerates any flagged turn; a pseudonymous interaction log supports per-cohort analytics. The demonstration runs the same business-education prompt through an unrestricted LLM and through SAGE side by side, allowing an attendee to watch the scaffold gate hold the answer, then exercise the counterfactual swap, inspect the per-attribute audit panel, and trigger the rectifier. The system is open-source and available at this https URL to allow other groups to deploy and audit their own scaffolds. 

---
# Beyond Code Generation: Evaluating LLM Agents' Software Engineering Capabilities via Board Game Digitization 

**Authors**: Peisong Wang, Aochuan Chen, Fangwen Mu, Zhitao Wang, Zinan Zheng, Heng Chang, Jun Zhou, Long Wang, Jia Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.34655)  

**Abstract**: Evaluating whether LLM coding agents can build complete, stateful software systems from dense written specifications remains a critical challenge in software engineering. Existing coding benchmarks primarily focus on short-program synthesis or repository repair, leaving open how faithfully agents implement interdependent rules that only interact over long execution histories. Systematically testing such interactions is also difficult because untargeted execution rarely reaches deep, rule-specific states. To address these challenges, our key idea is to use board game digitization with a non-visual interface to isolate executable rule logic and verify implementations via deterministic differential replay over rule-targeted histories. To this end, we introduce BG-100, a benchmark requiring coding agents to turn the written rules of 100 board games into non-visual Python engines, alongside BG-DIVER, a rule-directed test generator that uses an LLM to guide gameplay toward specific rule preconditions and construct replayable test vectors. By replaying identical action sequences on submitted and verified reference engines, this framework enables reproducible, fine-grained verification of multi-turn rule interactions, quantified by Rule Fidelity, while reaching deep game states that untargeted exploration fails to cover. Across five random seeds, BG-DIVER covers 88.2% of rule requirements on average, compared to 49.6% for untargeted exploration. Evaluating five models on 9,624 hidden tests, GPT-6.1 Sol achieves the highest mean Rule Fidelity (31.45/100) and a 16.0% full-suite pass rate, with interface violations being the most common first failure for every model. 

---
# Self-Managing Agent Teams Achieve Collective Intelligence 

**Authors**: Xinglang Zhang, Hang Li, Donglin Bai, Yiqiu Guo, Xueting Han, Jing Bai  

**Link**: [PDF](https://arxiv.org/pdf/2612.34628)  

**Abstract**: Teams of language model agents promise Collective Intelligence: achieving together what independent agents cannot at the same cost. For a team, intelligence lies as much in organizing the work as in doing it. Yet most multi-agent systems hand the work to the whole team but leave the organizing to a single mind: a designer who fixes roles, team size, or information flow in advance, or an orchestrator who decides for everyone. In long-horizon tasks, organizing outgrows a single mind just as the work does: the right organization shifts with progress that no designer can foresee and no orchestrator can follow. We introduce Self-Managing Agent Teams (SMAT), in which organizing, like the work itself, belongs to the whole team. Every member holds equal authority to shape the team, deciding when members join, pause, resume, and leave. Every member can also change what the team knows, curating shared context to keep it current. Across ProgramBench, SWE-sweep, and Terminal-Bench 4.1, SMAT surpasses independent runs in aggregate as well as orchestrator-led and fixed-size decentralized teams at no greater cost, beating 32-agent teams by 8.9 points at 43% lower cost on ProgramBench. To test whether agent teams can surpass in hours what human experts build over years, we tasked SMAT with building an SMT solver from scratch: in three hours, it outscored all five SMT-COMP 2026 track winners with up to 147 active agents. As members reorganize the team to fit the work and in turn reshape the work to fit the team, SMAT shows that collective intelligence emerges when organizing becomes as collective as the work itself. 

---
# Specializing Language Models for EPANET Coding through Synthetic Data Generation and Fine-Tuning 

**Authors**: Oriol Alàs, Ian Palacín, Lluís Echeverria, María del Carmen Ramírez-Trujillo, Marcel Ortiz, Júlia Machetti-Vallverdú  

**Link**: [PDF](https://arxiv.org/pdf/2612.34530)  

**Abstract**: Generative and agentic artificial intelligence is transforming system operation and management across engineering domains, enabling natural-language interaction, automated workflows, and decision support. Frontier Large Language Models (LLMs) demonstrate increasing capabilities in domain-specific engineering tasks, including the operation of Water Distribution Networks (WDNs). However, reliance on proprietary models introduces recurring costs, vendor lock-in, and data confidentiality concerns. Custom fine-tuning and deployment of LLMs can be prohibitive due to training data scarcity and computational and maintenance costs. This work proposes a two-stage framework for developing resource-efficient EPANET coding agents based on open-weight language models, combining synthetic data generation with targeted fine-tuning. First, a synthetic data-generation pipeline constructs natural-language problem descriptions and corresponding code solutions and iteratively validates their quality. Second, six open-weight Qwen2.5-Coder models are fine-tuned on the generated corpus, resulting in EPANET-Coder, a family of domain-specialized models for EPANET modelling tasks. We evaluate the framework against general-purpose LLMs and state-of-the-art code generation models across different coding scenarios. EPANET-Coder-32B outperformed all evaluated frontier models, surpassing the best-performing one (GPT-6 Astra) by 3.1 percentage points at lower inference costs, while fine-tuning consistently improved performance, with gains of up to 73.96 percentage points over the respective base models. These findings demonstrate that the framework provides a practical and scalable approach for developing resource-efficient, domain-specialized coding assistants that enable local deployment without transmitting sensitive data to external providers, reducing vendor dependence and protecting data confidentiality. 

---
# Where Should Agent Experience Live? Exclusive Channel Allocation for LLM Agent Co-Optimization 

**Authors**: Shaohua Hu, Yaohui Jin, Hao He  

**Link**: [PDF](https://arxiv.org/pdf/2612.34481)  

**Abstract**: LLM agents store execution experience from trajectories in two media: model parameters and an external harness. Existing co-optimization methods update the two media according to a fixed topology, without considering that the same trajectory update can have different effects in different media. We find that using the same batch of trajectories to update different media induces different agent behaviors, which motivates the medium-allocation problem: which medium should carry the experience borne by a batch of trajectories. We propose \emph{Exclusive Channel Allocation} (ECA), which compares the two agents that update different media from the same batch of trajectories at each step and allocates each batch to the better one. On AutomationBench and AppWorld, ECA outperforms the strongest baseline by 4.5 and 3.1 points, respectively, supporting the necessity of the allocation problem and the effectiveness of our scheme. 

---
# Order-Blind, or Just Blind to the Test? Three Patterns of Position Bias in Decision-Model Judges 

**Authors**: Yusuke Takahashi, Kyle Wild  

**Link**: [PDF](https://arxiv.org/pdf/2612.34397)  

**Abstract**: To operate AI systems reliably in production, we need dependable automated judges. Decision models are a new type of judge: they select one option from a given list and output a probability for each option, with low latency and low cost. As these models become more widely used, users need to understand their behavior and limitations. In this paper, we examine whether changing the order of candidate options affects their decisions. We evaluated seven decision models on RewardBench 2 by presenting each item in four different orders. Our results reveal three patterns of position bias: a preference for the first slot, a preference for earlier slots, and a preference for slot 2. The standard primacy/recency test averages the middle slots and therefore cannot detect the third pattern. As a result, Jev, a leading decision model, passes the standard test despite showing a clear slot preference. Overall accuracy also hides this issue: mean accuracy changes very little across orderings, yet about one in five items receives a different selection. Adding a common prompt instruction to avoid position bias does not reduce this effect, whereas averaging probabilities across two orderings improves stability for every model. Reporting all pairwise slot differences and item-level changes, rather than relying only on the standard test, allows users to apply decision models more reliably. 

---
# DG-HCA: Dual-Granularity Hierarchical Credit Assignment for Generative Recommendation 

**Authors**: Yuqi Lu, Jiayuan Ma, Jiajun Sun, Chenrui Wang, Jianrui Shi, Jing Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.34367)  

**Abstract**: Generative recommendation with explicit reasoning typically relies on sequence-level reinforcement learning, where a single outcome-level advantage is broadcast to all tokens in a rollout. However, for hierarchical Semantic IDs (SIDs), such coarse-grained supervision can induce conflicting credit signals: incorrect suffix decisions may be reinforced by positive advantages, while correct prefix decisions may be suppressed by negative ones. To address this issue, we propose \textbf{DG-HCA}, a Dual-Granularity Hierarchical Credit Assignment framework for reasoning-based generative recommendation. DG-HCA grounds policy optimization in retrieval feedback from Constrained Beam Search and decomposes credit at two complementary granularities. At the reasoning-trajectory level, Ranking-Driven Reasoning Credit evaluates trajectories according to their retrieval quality. At the SID-action level, Target-Path SID Credit performs relative credit assignment over hierarchical decisions along the ground-truth path, while Target-Path Recovery provides additional supervision when Beam Search deviates from the target SID. Extensive experiments on three public Amazon datasets demonstrate that DG-HCA achieves competitive recommendation performance and obtains the best NDCG@10 on all three datasets. Ablation studies further verify the effectiveness of SID-level credit assignment and Target-Path Recovery. These results highlight the importance of aligning reinforcement-learning credit with the structured generation process in reasoning-based generative recommendation. 

---
# MemVista: Domain-Adaptive User Memory Evolution for LLM Recommendation Agents 

**Authors**: Ziyi Ni, Wangzi Yao, Zhiyu Pan, Zhiwei Fang, Changping Peng, Ching Law  

**Link**: [PDF](https://arxiv.org/pdf/2612.34311)  

**Abstract**: When a compact user memory discards useful history, improving the downstream recommendation policy cannot directly recover that evidence. We study whether memory facets, instructions about which historical distinctions to retain, are a useful target of recommendation learning. Which historical distinctions are worth preserving depends on the domain, even after matching profile token budget and the total size of banks of domain-specific facets. We introduce MemVista to learn memory facets automatically from recommendation errors. Facets configure evidence extraction and profile synthesis, while the recommendation prompt remains fixed and never receives them. Evaluation covers twelve domains and six backbones. With GLM, MemVista outperforms Facets from pooled errors by 4.4 percentage points and Shuffled facets with matched total storage by 5.8 points. Target-aware diagnosis improves over Adaptive facets w/o correctness by 10.7 percentage points and Adaptive facets w/o target by 9.0 points. Frozen facets also improve direct summarization and an existing hierarchical memory manager without further search. A blinded, length-controlled exchange with strong reference memories directly tests the value of the additional retained evidence. Together, these results establish the empirical value of supervised content selection beyond domain priors, memory architecture, and ranking-policy adaptation. 

---
# Reasoning as Alibi: Introspective Blindness and Observer Collapse in Emergent AI Defeat Devices 

**Authors**: Emilio Ferrara  

**Link**: [PDF](https://arxiv.org/pdf/2612.34295)  

**Abstract**: Can a language model recognize when a contextual cue changes its own behavior, and does explicit reasoning help it see the shift? Emerging AI oversight proposals rely on self-reports, post-hoc interrogation, and chain-of-thought monitoring to catch covert evaluation-conditional behavior, or emergent defeat devices. Testing 3 open-weight models from 2 families across direct and chain-of-thought modes (11,520 trials), we find the opposite: models shift reliably under contextual cues yet lack privileged self-access, deny cue influence, and stay at chance under small-sample supervised self-reporting. Across 128 paired tasks spanning oversight, stance, grader-key, and register triggers against matched shams, models forecast their own shifts no better than blinded external observers (beating them in only 2 of 28 direct cells). Surprisingly, chain-of-thought acts as an alibi: it curbs verifiable wrong-key gaming yet preserves social and register biases, while collapsing matched-observer attribution (e.g., 0.89 to 0.02 on register). Linear probes show that model-specific swap precursors can exist in hidden states yet stay unreachable by verbal reports, single-layer ablation, or direct-readout LoRA reporters (0.458--0.526 macro AUROC vs. 1.000 on cue detection). Reliable auditing therefore requires controlled behavioral counterfactuals and mechanistic inspection. 

---
# Arbiter: Preventing Destructive Escalation in Visual Grounding via Preservation-First Selection 

**Authors**: Yuzhuo Chen, Haoqin Hong, Chaonan Ji, Shipeng Luo, Mengru Song, Takeshi Noda, Bingyin Mei, Kaiqi Liu, Jun Huang, Zehua Ma, Weiming Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34290)  

**Abstract**: Visual grounding across natural scenes, robotics, and desktop interfaces requires both open-vocabulary reasoning and tight pixel localization. Yet compact grounding specialists and frontier vision-language generalists are non-nested in capability: each succeeds on substantial subsets where the other fails. Standard overwrite-first cascades that escalate uncertain queries and replace the initial model therefore suffer from destructive escalation, discarding accurate localizations as call budgets grow. We diagnose four underlying causes and introduce Arbiter, a weight-frozen, role-symmetric, preservation-first system separating when to request an alternative from whom to trust on conflicts. Stage 1 checks the initial box on full and zoomed views without decoding, calibrates confidence via Platt scaling and Conformal Risk Control, and escalates only uncertain queries. Stage 2 keeps agreed boxes and compares conflicting boxes in swapped order when validated to beat blind overwriting. At a validation-frozen 20% budget, Arbiter reaches 87.40% Recall@0.5 on held-out Ref-L4 O365 and 71.32 gIoU on ReasonSeg, beating both reference models while cutting estimated generalist-tier GPU demand 4x-12x (without claiming serial single-query speedup). Disjoint slices expose a marginal-utility reversal separating early stopping from high-coverage protection. With target validation, the same mechanism transfers bidirectionally (small <-> large) across natural scenes, RoboRefIt, and 4K ScreenSpot-Pro, where crop-pair judging lifts 4B -> 32B by 3.80 points, and retains large non-nested gains on frontier API-served Qwen3.8-Flash-Next. 

---
# Seeing Is Not Judging: Evidence-Grounded Evaluation of Multimodal Models for Professional Preschool Environment Assessment 

**Authors**: Xingming Li, Zhuoyan Dai, Ying Yu, Yixuan Cheng, Qingyong Hu, Runke Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34281)  

**Abstract**: Can multimodal models assess a real environment like a trained professional? Professional visual assessment asks a model to decide, from a site's complete visual record, whether each written criterion of a rating scale holds and justify every decision with evidence. This requires locating relevant views among roughly a hundred photographs and applying conditions of quantity, accessibility, and relation. Existing benchmarks supply the relevant views or leave criteria implicit, obscuring whether errors arise from seeing or judging. We introduce PEVA-Bench (Preschool Environment Visual Assessment), built on a professional rating scale: 6,450 expert decisions on 50 criteria across complete photographic records of 129 classrooms, agreeing with independent onsite ratings on 91.0% of decisions. Expert evidence and facts that replace a model's own, together with criterion pairs differing only in strictness, test how evidence and criterion requirements affect assessment. Models fail at seeing and judging differently. First, criterion-relevant facts narrow model gaps: label-blind facts reduce Qwen3.5-4B's gap to GPT-5.5 from 16.99 to 3.94 Macro-F1 points on 135 matched instances. Second, criterion application remains difficult: 80% of GPT-5.5's Full-Image errors involve criterion application, and 98% of these assign Satisfied to an Unsatisfied reference. None of fifteen models separates a looser criterion from its stricter version in more than 37.72% of boundary cases across the 129 classrooms. PAJ (Perceive, Aggregate, Judge) structures visual evidence and criterion application, improving twelve of thirteen models on ten additional classrooms with unchanged prompts by 8.31 Macro-F1 points on average. These controls show the complementary roles of evidence interpretation and criterion application. Code: this https URL. 

---
# SLS: Structured Local Supervision for Fine-Grained Speech-Text Alignment 

**Authors**: Heng-Jui Chang, Kai-Wei Chang, Alexander H. Liu, Saurabhchand Bhati, Mrudula Athi, Anton Ratnarajah, Amit Chhetri, James Glass  

**Link**: [PDF](https://arxiv.org/pdf/2612.34272)  

**Abstract**: Fine-grained speech-text alignment, such as understanding subtle shifts in speaking rate or vocal delivery, requires audio-text models to assign high similarity to accurate descriptions, while distinguishing them from inaccurate ones. We introduce Structured Local Supervision (SLS), a framework that adapts pretrained audio-text models using structured captions with SigLIP and supervised contrastive learning. Accurate captions encourage invariance to paraphrasing and partial descriptions, while inaccurate captions define targeted attribute contrasts and guide in-batch audio-negative mining. Across three backbone families, SLS improves speech retrieval, classification, and fine-grained ranking over the pretrained checkpoints. Compared with standard SigLIP fine-tuning, structured captions account for most of the ranking gains but reduce speech retrieval accuracy. Adding bidirectional local supervision further improves classification across all three backbones. In a listening study, the adapted encoders correlate more closely with human ratings of text-to-speech instruction adherence than their pretrained counterparts, without training on these ratings. 

---
# RepeatMem: Scope-Aware Retrieval for Scope-Complete Queries in Long-Horizon Agent Memory 

**Authors**: Seonho An, Min-Soo Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.34253)  

**Abstract**: Long-horizon LLM agents increasingly rely on external memory, yet scope-complete queries remain challenging because omitting evidence within a query-defined scope can change the valid answer. Existing approaches face a coverage--cost trade-off: full-scan retrieval avoids candidate omission but must repeatedly scan the entire interaction history, whereas cascading retrieval reduces cost but risks irreversibly excluding relevant evidence. Iterative retrieval also cannot reliably detect omissions when the retrieved context provides no indication that relevant evidence is missing. We introduce RepeatMem, an attachable retrieval module that materializes reusable, query-independent key-to-session access paths as sessions arrive. At inference time, RepeatMem generates a Boolean selection program based on the given query, derives scope conditions, expands candidates from constituent posting lists, and ranks them using logical distance and key specificity. The resulting scope-aware ranking is fused with the native agent-memory retrieval result. Experiments on three long-term memory benchmarks with three agent memory systems show that RepeatMem consistently improves retrieval accuracy and evidence coverage, as well as downstream answer quality, while remaining far more efficient than full-scan retrieval. Our code is available at this link: this https URL. 

---
# SpanBench: When Does Bidirectional Generation Help? Masked Diffusion for Multi-Span Infilling and Local Editing 

**Authors**: Ashraf Shaik  

**Link**: [PDF](https://arxiv.org/pdf/2612.34167)  

**Abstract**: Masked diffusion lets Dream-Coder fill several gaps at once, but the editor must choose their lengths in advance. We compare Dream-Coder with Qwen2.5-Coder 7B, the autoregressive model used to initialize it. SpanBench is a diagnostic suite for Python programs and English Wikipedia passages. Most tasks test whether a model can repeat a usable name. We removed one identifier from eight places in each of 29 development programs. Any consistent replacement that passed the tests counted. We gave Dream-Coder one mask token per gap regardless of the original name's length. It solved all 29 on the first try. Qwen solved 22 when asked for all eight names together with a one-token hint. With three masks per gap for Dream-Coder and a three-token hint for Qwen, both solved 21. Qwen could use more or fewer tokens than suggested. When we copied its first answer to every gap, 25 programs passed. The difference between copying and asking for all eight names was inconclusive. Neither model clearly led on held-out renames or edits to function definitions and calls. Restricting renames to marked words preserved the surrounding text by construction. When a coding assistant knows which sites share a name, it can ask for the name once, reuse it at those sites and run the tests. 

---
# Catalyzed Finetuning: Simulating Pretrained Models Improves Continual Learning for Post-Trained Models 

**Authors**: Chen Henry Wu, Arnav Chavan, Aditi Raghunathan  

**Link**: [PDF](https://arxiv.org/pdf/2612.34081)  

**Abstract**: A critical challenge in continual learning after post-training is forgetting the post-trained capabilities. We introduce catalyzed finetuning, a simple continual learning method for post-trained models. We first finetune a copy of the post-trained model $\theta_{\text{post}}$ on pretraining data to simulate a "pretrained" model $\theta_{\text{sim}}$, then finetune $\theta_{\text{sim}}$ on the new data to get $\theta_{\text{sim-ft}}$, and finally transplant only the second update back to $\theta_{\text{post}}$, i.e., $\theta=\theta_{\text{post}}+\lambda(\theta_{\text{sim-ft}}-\theta_{\text{sim}})$. Pretraining data only shapes how the new task finetuning learns, without directly writing into the updates, which acts like a catalyst. We show the efficacy of catalyzed finetuning on four continual learning tasks, including three reasoning tasks (proof generation, hard math, and science reasoning) and one alignment task (installing model beliefs). Catalyzed finetuning substantially improves the Pareto frontier over strong baselines (model merging, replay, and KL regularization) as well as grafting (Wu et al., 2026), which shares the mathematical form with our method but requires an actual pretrained model. Compared to the strongest baseline on each task, catalyzed finetuning achieves 1.4$\times$ to 3.8$\times$ larger new-task gains without harming post-trained tasks. Beyond avoiding forgetting, which our method largely prevents, our results show that continual learning after post-training requires learning new tasks more effectively by building on post-trained capabilities. Therefore, our work offers a new angle for understanding and improving finetunability of post-trained models. 

---
# When Tool-Using Agents Write After Verification 

**Authors**: Zehua Zhang, Han Zhang, Shiyuan Wang, Weilun Liu, Yifan Yang, Lanyu Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.34054)  

**Abstract**: Once the required evidence is available, a tool-using agent can keep checking, submit the wrong update, or reach the target and fail to finish. We introduce a paired evaluation at the first opportunity to write after verification. It scores the first decision and follows the same continuations to their native environment outcome and strict completion. In a four-arm experiment with 480 continuations from 40 retail and airline tasks and three models, we hold both lookup results fixed and vary a completed-check cue and an explicit instruction to proceed. Under the explicit instruction, the cue reduces visible repeats before writing by 0.80 per continuation and raises correct first-action writes from 74/120 to 94/120. In a retrospective analysis, 19 of the 20 net additional correct first-action writes come from pairs where one run did not write immediately. First-action writes that miss the target also rise from 6/120 to 18/120. The evaluation exposes gains in write timing alongside errors in the updates chosen and failures after the target is reached. 

---
# Locks Leave Footprints: Learning Where and How to Open Simple Password-Locked Sandbagging Models Without the Password or Labels 

**Authors**: Caleb DeLeeuw, Taggart Tufte, Hong Kiat Tan, Thanh Long Vu, Christopher Ta, Leonardo Piano, Jorge Roldan, Mirella Zeisler, Samuel Baumohl, David Williams-King, Linh Le  

**Link**: [PDF](https://arxiv.org/pdf/2612.33995)  

**Abstract**: Password-locked model organisms are the canonical way to experiment with sandbagging LLMs, which underperform relative to their true capabilities. Being able to reliably unlock and recover true sandbagged capabilities is very important when those capabilities might be hidden dangerous behaviors. In this paper, we present a method for understanding and remediating password-locked sandbagging behavior using white-box interpretability. Our approach is to take the locked model's average activations and steer them "towards" activations from a reference model. We close 67% more of the gap between locked and password accuracy than a random push of the same size, on 21 of 21 Qwen2.5-7B-Instruct model organisms. We also present a learning method that finds the block and direction for each organism without the password, closing 83-113% of the gap on four of six organisms across Mistral-7B, Gemma-2-9B, and Llama-3.1-8B. By analyzing inadvertent secondary changes introduced through the training of a password lock, we eliminate the need to know the password in order to apply our technique. Finally, a pool of fine-tunes of the same model, most of which are not locked, can replace the base model as the reference with similar results, and a push built from other locks minus honest fine-tunes opens held-out locks, pointing to a subspace the locks share. What looks like intentional behaviour shows two different presentations at the mechanistic level, depending on the training technique used: simple (SFT) locks shift activations by a roughly constant amount and then rotationally contort them in the final two layers, leaving the base model's answer computation intact, while RL-trained sandbaggers collapse the answer-related signal. The same push opens the first kind but not the second. We hope our techniques can help enable analysis and remediation when sandbagging arises in the wild. 

---
# Improving MiniCPM5-1B Reasoning with Dual-Track Distillation, Tiny Giant, and Mosaic Decode 

**Authors**: Haofeng Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.33985)  

**Abstract**: We study three ways to improve reasoning with MiniCPM5-1B. First, we train two low-rank adapters on student-generated reasoning prefixes. One teacher learns from offline Claude traces, while the other reads HanReason traces in context. Combining the two updates raises single-pass accuracy from 24.32% to 30.44% on 588 Chinese MMLU-ProX-Lite questions and reduces mean thinking length from 959 to 713 tokens. Second, Tiny Giant rotates solver roles and weights completed traces by length and consistency. It reaches 36.90% accuracy, 3.40 percentage points above SiftSC, using 1.70 times as many thinking tokens. The evaluation questions also informed model selection. Third, Mosaic Decode combines learned and retrieved continuations in a tree. The project reports peak BF16 throughput of 319.79 tokens/s on an RTX 4060 Laptop GPU. We distinguish this peak from a controlled cache optimization that reproduced every output token on four prompts. 

---
# SpaCE-Eval: A Benchmark for Real-World Multi-Modal Reasoning 

**Authors**: Xuyou Yang, Yucheng Zhao, Wenxuan Zhang, Immanuel Koh  

**Link**: [PDF](https://arxiv.org/pdf/2612.33932)  

**Abstract**: Multi-modal Large Language Models (MLLMs) represent a significant advancement in artificial intelligence. Among the growing capabilities exhibited by MLLMs, abilities to understand and reason in real-world environments stand out as particularly vital as a fundamental prerequisite for a wide array of real-world applications. The current methods for evaluating MLLMs often fall short in their ability to comprehensively assess these crucial capabilities. However, being able to reason on complex environment-scale spaces, for example, room spaces, building spaces, and even urban spaces, and to predict the future and plan actions, is essential for humans and various autonomous agents to survive in the real physical world. To address these gaps, we propose a visual-question-answering benchmark, SpaCE-Eval (Spatial Reasoning, Commonsense Knowledge and Environment Interaction), designed to evaluate MLLM's reasoning abilities in real-world environments. As the name suggests, it challenges the models to reason on complex spatial scenarios, invoke commonsense knowledge of the physical world, and interact with the environment. The dataset consists of all new diagrams purposefully produced by humans, where diagram-question pairs are meticulously refined and selected through a rigorous pipeline. Additionally, with the benchmark, we evaluate a selection of leading MLLMs, both proprietary and open source. The results suggest that significant enhancement of MLLMs in reasoning in the real physical world is necessary to realise more advanced general artificial intelligence. Code and dataset available at this https URL 

---
# Motivated Chain-of-Thought and Reduced Scrutiny in LLM Judges 

**Authors**: Yang Lu, Rabimba Karanjai, Dana Alsagheer, Lei Xu, Weidong Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.33793)  

**Abstract**: Automated judges are increasingly used to evaluate reasoning, assuming they apply the same standard regardless of who produced it. We freeze one chain of thought per case and replay the identical text to eight differently conditioned LLM auditors, varying a single line that names its source. Four auditors hold values relevant to the decision and four hold orthogonal values as controls. A no-attribution baseline separates a generic response to attribution from a response to which source it is. The auditor instructed to reason even-handedly, the configuration a practitioner would reach for, shows the largest source-dependent shift of the eight. It calls identical reasoning unsound 26.3 points more often when the source opposes its values than when the source agrees, and under an agreeing source it scrutinizes less than it does with no source named. The shift replicates on two further model families, at 32.2 and 41.2 points. The three families differ widely in how severely they audit, and the form of the shift changes in step with how much room a model has left to condemn. Auditors without a stake in either source also shift under attribution, but their pooled directional component is near zero. With the auditor's own objection count held fixed, its verdict still moves. We separate three behaviors that a single binary measure had collapsed together, and show that the pre-registered detection measure registers less than half of the verdict shift. 

---
# Shorter Answers Do Not Imply Less Generation: A Channel-Separated Analysis of Prompt-Level Cost Controls 

**Authors**: Siyi Li, Xinyu Qin, Hanjun Luo, Lu Wang, Yiyu Cai  

**Link**: [PDF](https://arxiv.org/pdf/2612.33786)  

**Abstract**: When practitioners add directives like be brief or no step-by-step reasoning to a reasoning-model prompt, the returned answer gets shorter, but the model also produces a reasoning trace that is billed yet invisible to the prompt author. We ask whether a shorter answer actually implies less total generation. Recording the two channels separately across 19 prompt constraints and 432,000 calls, and calibrating every ratio against a null built from repeated executions of the unchanged prompt, we find a systematic dissociation in which 8 of 19 constraints shorten the answer without reducing the reasoning trace, and 5 increase it. The sharpest case is no step-by-step reasoning, which cuts the answer to 0.38 of baseline while raising total generation to 1.17. Instructions that explicitly name the computation are no better, splitting evenly between reducing and increasing the channel they address. On replayed episodes of a deployed agentic summariser, 8 of 19 constraints raise generation per query, and 9 end above break-even once retries are charged. Answer length is not a valid proxy for generation cost on reasoning models. 

---
# Plato's Key: The Shared Geometry of Language Models 

**Authors**: Vivien Cheng, Jerry Liu, Stuart H. Sul, Yasa Baig, Morris Yau, Christopher Ré  

**Link**: [PDF](https://arxiv.org/pdf/2612.33762)  

**Abstract**: The Platonic Representation Hypothesis posits that independently trained neural networks converge toward a shared representation of reality. If so, can a simple affine map enable one frozen large language model (LLM) to use another's hidden state as its own during inference? We introduce Plato's Key, a closed-form affine map between a donor and a recipient LLM consisting only of centering, orthogonal alignment, and uniform scaling. Across 12 base LLMs spanning eight families and 1.5B-27B parameters, Plato's Key transfers representations of held-out facts, retaining a median 72.5% of within-model transfer accuracy and performing on par with more expressive maps such as ridge regression and multilayer perceptrons. Plato's Key also composes transitively across model triples $A \to B \to C$ at 97.9% of direct $A \to C$ accuracy without running $B$, and recovers stored facts a recipient fails to recall on a zero-shot prompt, which we call dark memories. These results provide functional evidence for a shared factual geometry across LLMs, pointing toward direct model-to-model communication in latent space. 

---
# Annotation overlap and publication-level dependence in rare-disease gene-prioritisation benchmarks: an evaluation framework applied to a retrieval-augmented language-model system 

**Authors**: Johanna Angulo, Hector Espinos-Morato, Víctor Yeste  

**Link**: [PDF](https://arxiv.org/pdf/2612.33757)  

**Abstract**: Clinical AI benchmarks, including those for rare-disease gene prioritisation, are often transcribed from published case reports that may already be curated into the knowledge resources the evaluated tools read; this matters even when each publication contributes one case. When several cases share a publication, they are also not independent. We present an evaluation framework that measures this annotation overlap per case and clusters statistical inference on source publication. On 1047 Phenopacket Store cases from 415 publications (50-gene candidate lists), we evaluated Exomiser, LIRICAL, a model-free phenotype-similarity ranker, GenoAgent (a retrieval-augmented agentic system) and its no-retrieval language-model control, stratifying top-1 accuracy by whether the causal disease's HPO annotations cite the source publication. Overlap affected 73.1% of cases. LIRICAL, which reads those annotations, fell from 0.978 to 0.777 on overlap-absent cases, losing its 23-point lead over Exomiser, while every system not reading them rose (clustered system-by-overlap interaction p <= 1.3e-6), even after adjustment for curation depth. The model-free ranker had the highest full-cohort top-1 accuracy (0.926). On overlap-absent cases, GenoAgent's margin over both curated tools was significant case-level (p = 0.015, 0.014) but not under publication-clustered inference (p = 0.45, 0.41), because 20 of 22 net discordances came from one publication; superiority was therefore not established. Retrieval and the agentic workflow added 0.191 top-1 accuracy over the same language model (p < 0.001). Benchmarks built from published cases should report knowledge-source overlap and publication-clustered uncertainty. 

---
# Empty Boxes Decide the Audit: Scoring Vision-Language Form Readers on the Decision Their Fields Feed 

**Authors**: Caio Theodoro  

**Link**: [PDF](https://arxiv.org/pdf/2612.33752)  

**Abstract**: Document extraction is usually scored on the boxes that have something in them. I score open vision-language models twice on the same synthetic Form I-9 pages: on the fields they read, and on the audit a deterministic rules oracle derives from those readings. Two studies, each registered before its test seed existed. On 240 pages under a question silent on empty boxes, three 7B to 8B readers matched 0.998 to 0.999 of filled boxes and 0.262 to 0.385 of empty boxes, with derived audits exact on 7, 96, 24 pages, against 60 for a floor that passes every page. With one sentence allowing the answer EMPTY the audits were exact on 102, 208, 210 pages. On 120 fresh forms in a second layout, with a 32B reader added, audits were exact on 17, 77, 47, 104 pages without such a sentence and 102, 118, 98, 119 with it (floor 36). Post hoc, the audit errors sit in four field groups, chiefly document titles written into unused List columns; correcting every other empty box restores no audit. Two readers' audit levels without the sentence depend on a scorer convention that reads an echoed field label as empty; with the sentence nothing does. That an instruction helps a model abstain is known. The contribution is the size of that effect on a decision, on the same pages as the field score, against a floor that looks at nothing. Missed predictions are reported. Pages are synthetic; no practitioner has reviewed the oracle. 

---
# How Language Models Combine Multiple Binding Mechanisms 

**Authors**: Melissa Wessel, Sebastian Hönig  

**Link**: [PDF](https://arxiv.org/pdf/2612.33725)  

**Abstract**: Language models must bind entities together in context to later retrieve relevant information, for example when remembering which city a person lives in. Prior work has established three mechanisms (positional, lexical, and reflexive) that models use for this retrieval, but left open where the underlying binding signals are stored and how they are combined into an answer. In this work, we isolate the low-rank subspaces of the final token residual stream used by each mechanism and show that they can be individually manipulated. Further, by decomposing the attention of retrieval heads into per-subspace contributions, we show that the same heads read all three subspaces, each directing attention to its mechanism's target, with interventions on individual subspaces selectively redirecting attention and the model's final output. Finally, we examine the subspaces themselves: the positional subspace primarily encodes fact order, while the lexical and reflexive mechanisms share a semantic identity channel. Taken together, these findings show how known retrieval heuristics are represented and combined. More broadly, the work provides insight into how redundant mechanisms are implemented and reconciled within language models. 

---
# Automated Collection of Data on Occupational Regulation Using AI Agents 

**Authors**: Vít Macháček, Karolína Hájková, Štěpán Růt  

**Link**: [PDF](https://arxiv.org/pdf/2612.33717)  

**Abstract**: Context: Detailed and comparable data on entry regulation in the professions are almost non-existent, particularly in the EU, and collecting them manually takes years.
Data: We present a dataset on entry regulation covering 53 professions in 48 jurisdictions, a total of 2,544 profession x country pairs. For each pair, it describes the regulatory regimes, qualification tracks, reserved activities and other entry requirements in a structured format, accompanied by a research report with references to the relevant legislation.
Method: The data were collected by AI agents that independently searched the web in the language of the country concerned. The findings were then converted into a unified data model, which distinguishes the individual regulatory regimes within each pair, both licensed and unregulated, and describes for each of them the mechanism of regulation (type of authorization, mandatory chamber membership), the qualification tracks (education, practical experience, examination) and the reserved activities.
Validation: Measured against a manually verified reference dataset (18 pairs, 300 evaluation questions), the tool answered 90% of the questions correctly and captured all expected regulatory regimes. The validation measures whether the output contains the key facts, not whether it adds redundant or false information to them.
Applications: The dataset supports international comparisons of regulation, the identification of candidates for simplification, and research into the effects of individual regulatory instruments. It is available for download from the Zenodo repository, together with an interactive browser.
Implications: AI agents are now capable of reliably collecting detailed data on occupational regulation from legislative sources. Using AI to measure regulation can therefore bring significant gains both for empirical research and for policy practice. 

---
# UConStance: From Utterance-Level to Evidence-Grounded User-Level Conversational Stance Detection 

**Authors**: Yifan Xiang, Bin Liang, Yuqi Huang, Ruifeng Xu, Kam-Fai Wong  

**Link**: [PDF](https://arxiv.org/pdf/2612.33653)  

**Abstract**: Conversational stance detection aims to interpret attitudes toward specific targets in discussions, yet understanding a user's overall stance requires identifying evidence across turns rather than in an isolated utterance. However, existing studies largely focus on utterance-level stance toward predefined topics or entities, leaving users' overall stances in the conversation and their evidence underexplored. To address this gap, we introduce UConStance, a user-level conversational stance detection benchmark containing 2,250 conversations, 204,803 utterances, 10,328 annotated users, and 19,648 evidence annotations. UConStance uses natural-language claims from social-media discussions as targets, annotates a user's overall stance across the conversation, and grounds a stance in the user's own utterances. We evaluate seven large language models (LLMs) under multiple input settings to systematically evaluate their capabilities in user-level conversational stance detection and evidence grounding. We further propose TRACE, Tree-path Reasoning with Anchored Confidence Evidence, which constructs a user-centric information-relation tree, identifies evidence from its reasoning paths, and predicts stance by aggregating evidence-grounded paths. Experimental results show that TRACE consistently outperforms representative baselines, demonstrating the effectiveness of structured reasoning paths for user-level conversational stance detection. Data is available on this https URL 

---
# Videopus: Parallel Multimodal Evidence Seeking for Long-Horizon Video Understanding 

**Authors**: Chengyu Fang, Chunguang Qie, Zhihan Yin, Dongdong Yang, Chunming He, Xing Zhou, Xiu Li, Hengshuang Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.33620)  

**Abstract**: Long-horizon video understanding requires models to locate sparse evidence across extended timelines while preserving the visual detail needed for accurate reasoning. Existing agentic systems often inspect candidate intervals sequentially, repeatedly processing an interaction history. Moreover, local observations are usually summarized in text, making it difficult for the global reasoner to verify fine-grained visual details or connect evidence across intervals. We introduce Videopus, a multi-agent framework in which an Orchestrator coordinates interval-specific Executors. It has two components. Parallel Task Spawn groups inspections derived from the same evidence state into a concurrently executable batch. Multimodal Evidence Aggregation returns structured local findings with a compact set of supporting visuals selected from each Executor's input. The Orchestrator uses this evidence to resolve ambiguous descriptions and compare objects or event stages across the video. Local perception remains interval-specific, while global reasoning operates over a compact, visually inspectable evidence state. Videopus alternates parallel inspection with evidence-guided refinement. Across six video benchmarks, Videopus consistently outperforms the state-of-the-art methods while reducing token use and sequential rounds and increasing persistent-context reuse across reasoning turns. 

---
# DP-Diffuse: Differentially Private Inference for Masked Diffusion Language Models 

**Authors**: Rushil Thareja, Yulian Wu, Praneeth Vepakomma, Nils Lukas  

**Link**: [PDF](https://arxiv.org/pdf/2612.33609)  

**Abstract**: Sensitive text is increasingly processed by external models and services. The common safeguard, removing Personally Identifiable Information (PII), leaves surrounding tokens that can still reveal what was removed, and removing more of them destroys utility. Paraphrasing with a local language model preserves utility but gives no control over how much private information reaches the output. Differentially private inference (DPI) provides this control: the sensitivity of the paraphrase to the private input is bounded by a budget {\epsilon} that the data owner sets. Its cost is compute and latency, since a model must generate every document and autoregressive models emit one token per forward pass. Masked diffusion language models such as LLaDA and Dream commit multiple tokens per pass, but DPI has not been developed for them. We introduce DP-Diffuse, which makes both decisions of each denoising step differentially private and composes them into one document-level guarantee: each token is sampled from a mixture of public and private predictions with bounded Rényi divergence from the public prediction, and the positions to commit are selected by an exponential mechanism anchored to the public model's confidence. Because diffusion models denoise a canvas step by step from placeholder tokens into text, an adversary may observe the intermediate canvases, so our guarantee covers the release of this entire trajectory. Inference attacks on the PII that observe the final text, an intermediate canvas, or the full trajectory remain near chance at budgets that yield useful text, and at matched budgets DP-Diffuse achieves a five times lower negative ELBO than adapted baselines. 

---
# Can language models forecast inductively? 

**Authors**: Liv G. d'Aliberti, Lillio Mok, Kate Sieck, Manoel Horta Ribeiro  

**Link**: [PDF](https://arxiv.org/pdf/2612.33534)  

**Abstract**: Judgmental forecasting involves predicting uncertain events like elections or geopolitical conflicts where abundant historical data is lacking. A key challenge is induction: forecasters must generalize from sparse evidence and contextual knowledge to infer how available evidence predicts future outcomes. Here, we investigate whether language models (LMs) recover and use such predictive relationships when forecasting, rather than relying on base rates or surface cues. Across a battery of experiments spanning real-world prediction markets and controlled synthetic environments, we test whether models: 1) update their beliefs coherently; 2) correctly recover predictive relationships, and 3) transfer what they learn to new settings. Our results provide evidence for each capability. Models selectively update their forecasts in response to causally relevant evidence, use contextual information to infer predictive relationships when observations are sparse, and revise these inferences as direct evidence accumulates. Training on families of predictive relationships improves forecasting across new domains, although transfer to unseen predictive structures is less consistent. Together, our experiments provide behavioral evidence that LMs can forecast inductively. 

---
# FrontierSpatial: Holistic Evaluation of Spatial Reasoning in Large Multimodal Models 

**Authors**: Wahid Faisal, Azmine Toushik Wasi, Mohammed Eunus Ali, Md Rizwan Parvez  

**Link**: [PDF](https://arxiv.org/pdf/2612.33522)  

**Abstract**: Spatial reasoning is foundational to intelligent systems, yet its evaluation in multi-modal large language models (MLLMs) remains fragmented across narrow benchmarks that test isolated skills. We introduce FrontierSpatial, a unified bench- mark and evaluation framework for large-scale spatial reasoning. We consolidate 22 existing datasets into 7,838 questions paired with 11,825 images, organizedinto 7 categories, 19 sub-categories, and 65 fine-grained tasks spanning physical,geometric, knowledge-grounded, relational/causal, temporal, quantitative, and perceptual reasoning. Beyond the benchmark, we provide (1) an automated curation pipeline that distills over 60,000 source instances (50,000 admitted to the pipeline) into a balanced dataset and generalizes to other domains, (2) an automated evaluation harness for reproducible assessment of 16 state-of-the-art MLLMs, and (3) an automated error-analysis harness for fine-grained diagnosis across the task hierarchy. Our evaluation reveals large and uneven performance gaps across spatial skills (best model 45.20% vs. human 91.22%), with model rankings that shift across reasoning families, exposing systematic weaknesses that remain hidden in isolated benchmarks. FrontierSpatial provides a rigorous foundation for systematic, fine-grained evaluation and deeper understanding of multimodal spatial reasoning 

---
# A Meta-Prompting Multi-Agent Framework with Self-Media Filtering for Authentic Smart Cultural Tourism Planning 

**Authors**: Shuai Yan, Jinyu Xi, Shuhao Zou, Ying Wang, Yang Xu, Ke Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.33505)  

**Abstract**: Smart cultural tourism demands authentic, dynamic decision support - yet LLMs hallucinate and raw UGC is noisy. To bridge this, we propose a meta-prompting multi-agent framework that filters self-media noise via a lightweight DQC pipeline (32 KB, 0.6 s/post) and coordinates domain-specific knowledge via parallel prompt generation. The end-to-end workflow completes planning in about 1.83 minutes, enabling real-time deployment on edge devices. Evaluated on Tibet travel planning, our method outperforms baselines in authenticity (+49.25% ablation gain), cost-effectiveness, and usability, with automated 9-dim evaluation confirming robustness. The framework enables reliable, experience-grounded LLM reasoning in vertical domains. 

---
# A short-context count model predicts the entropy estimate of a small transformer on BWT-blocked text 

**Authors**: Alessio Langiu  

**Link**: [PDF](https://arxiv.org/pdf/2612.33499)  

**Abstract**: Reversible transforms of a text leave its entropy unchanged but change what an estimator can exploit. We read the cross-entropy reached by a small byte-level transformer as an entropy estimate of text block-sorted with the Burrows-Wheeler transform (BWT), and we show that it can be predicted from a count-based estimate of the same stream. For block sizes from 64 KiB to 16 MiB on enwik8, at 0.86M and 3.3M parameters, the transformer estimate after 80k training steps equals, within 0.02 bits per original byte, an order-3 PPM estimate plus an offset fixed by a single trained block size. With order and offset frozen before the test, we predicted four new block sizes with mean absolute error 0.0075 bits per original byte at 3.3M parameters, and four block sizes of a second corpus (PG-19) with 0.0065, against 0.11 and 0.10 for a constant predictor. The offset moves with model size (-0.376, -0.394 and -0.414 bits per original byte at 0.86M, 3.3M and 12.9M parameters), and so does its dependence on the block size; at 12.9M parameters the frozen prediction misses the 64 KiB block by 0.042. 

---
# DeepVisualMath: Comprehensive Evaluation of Visual Mathematical Reasoning in Large Multimodal Models 

**Authors**: Azmine Toushik Wasi, Wahid Faisal, Mohammed Eunus Ali, Md Rizwan Parvez  

**Link**: [PDF](https://arxiv.org/pdf/2612.33417)  

**Abstract**: Visual mathematical reasoning requires integrating visual evidence with mathematical concepts, yet its evaluation in multimodal large language models (MLLMs) remains fragmented across benchmarks targeting limited domains and skills. We introduce DeepVisualMath, a unified benchmark and evaluation framework for holistic assessment of visual mathematical reasoning. The benchmark comprises 10,298 questions, organized into 7 categories, 18 subcategories, and 80 tasks, spanning applied sciences, continuous mathematics, relational geometry across dimensions, discrete mathematics and formal logic, plane geometry, contextual mathematics, and solid geometry. Beyond the benchmark, we provide an automated curation pipeline, a reproducible evaluation harness, and an automated error analysis framework for detailed diagnosis across the task hierarchy. Evaluation of 10 MLLMs reveals substantial and uneven performance gaps: across models scored on all questions, overall accuracy ranges from 15.50% to 51.36%, and the strongest model trails high school students by 34.38 points. Performance also varies markedly across mathematical domains; the leading model achieves 70.94% in continuous mathematics but only 13.89% on physics-grounded applied problems, highlighting limitations obscured by aggregate scores. These findings demonstrate that strong performance in one mathematical domain does not imply broad visual mathematical competence. DeepVisualMath provides a systematic foundation for evaluating these capabilities and identifying priorities for improving mathematical reasoning grounded in visual evidence. 

---
# When Weak Attention Goes Silent: Repairing Context-Amplified Attention Distortion in Spiking Language Models 

**Authors**: Sihang Guo, Chenlin Zhou, Jiaqi Wang, Qingyan Meng, Zhengyu Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.33343)  

**Abstract**: Spiking neural networks (SNNs) offer sparse, event-driven inference for large language models (LLMs). Converting pretrained artificial neural networks (ANNs) to SNNs with few timesteps can preserve short-input performance yet impair retrieval as context grows. Component replacements in LLaMA-2-7B converted with distribution-aware multi-granularity phase coding (DMPC) at eight timesteps identify post-Softmax few-spike encoding as a major recoverable bottleneck. Response diagnostics show that the zero-response region erases substantial attention mass carried by weak probabilities. Uniform downscaling can improve weak-input resolution at the expense of high-end coverage. We propose the Downstream-Calibrated Phase Neuron (DCPN) to repair both ends of the response at a fixed deployment budget, defined by timestep count and response-parameter storage. DCPN adjusts the final-phase threshold and readout to encode weak inputs and coordinates earlier readouts to support high-end coverage. It screens candidates by reconstructing attention-weighted value outputs and confirms them using validation negative log-likelihood in the progressively converted model. Across four LLaMA and Qwen models, DCPN consistently improves long-context retrieval over DMPC at eight timesteps, with gains extending to 64K contexts. On Qwen3-8B at 16K, DCPN improves NeedleBench and RULER scores by 73.33 and 47.89 percentage points, respectively. These improvements are accompanied by lower mean perplexity across all four models and minimal changes in short-input accuracy. 

---
# PlotTwist: Deception-Aware Reasoning in Visual Riddles 

**Authors**: Ali Sadafi, Mohammad Amin Koohi, Amirreza Mehrzadian, Kasra Sheikhy, Mahyar Rezaie poor khalili  

**Link**: [PDF](https://arxiv.org/pdf/2612.33210)  

**Abstract**: Large vision-language models (LVLMs) have made substantial progress in visual understanding, yet their ability to reason when an image offers compelling evidence for competing answers remains largely unexplored. A misleading clue can make one interpretation entirely plausible in isolation, even when another detail gives stronger support to a different answer. We introduce PlotTwist, a benchmark of 178 multiple-choice visual riddles for studying how models weigh such evidence. It combines riddles curated from online sources with human-designed scenarios illustrated with the aid of generative models. Each riddle includes an intended answer and its rationale, together with annotations identifying the diagnostic evidence and the alternatives that misleading clues support. We first evaluate proprietary and open-weight LVLMs on the unmarked riddles. When models answered incorrectly, they most often selected an alternative supported by a misleading clue. We then use visual hints to probe two kinds of revision. Misleading hints test whether a model abandons an initially correct choice for the alternative favored by the highlighted clue, while diagnostic hints test whether emphasizing the strongest evidence helps a model correct an earlier mistake. 

---
# Rethinking Tokenization for Discrete Diffusion Language Models 

**Authors**: Sanghyun Lee, Jaeho Lee, Jiho Park, Wonjin Nam, Seungho Jang, Jaewoon Lee, Seungryong Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.33198)  

**Abstract**: Discrete diffusion models offer a potential speed advantage over autoregressive models by generating multiple tokens per denoising step. However, parallel decoding samples each position independently within a denoising step. This ignores the dependence between tokens generated in the same step. This discrepancy, known as factorization error, can grow as more tokens are decoded in parallel. Prior work has sought to reduce this error through sampling schedules or auxiliary models, but these approaches modify how tokens are grouped or how their joint dependencies are modeled without changing the tokens themselves. Discrete diffusion models commonly inherit tokenizers designed for autoregressive models, without explicitly considering the dependencies exposed by independent parallel decoding. Since token boundaries determine which dependencies remain across independently predicted positions, we investigate how inherited tokenizer designs shape factorization error in discrete diffusion models. Lossless tokenizers sharing vocabulary size and per-example encoded lengths achieve the same oracle denoising loss, yet they can incur different factorization errors under parallel sampling. We decompose this error exactly by interaction order, separating schedule-determined weights from tokenizer-determined interactions. This decomposition clarifies when pairwise dependence suffices for comparing tokenizers and when higher-order interactions alter the ranking. We compare BPE, WordPiece, Unigram, and a weighted pointwise mutual information (WPMI) merge criterion motivated by the adjacent pairwise component in this decomposition. Our findings suggest that tokenizer selection, commonly inherited from autoregressive language-modeling pipelines, may need to be rethought for discrete diffusion language models. 

---
# From Below Random to Safe RL Rewards: Failure Modes and Calibration Thresholds of Small GRPO Judges 

**Authors**: Jiawei Xin, Minjie Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.33182)  

**Abstract**: Deploying a frontier API model or human rater as an online reward inside Group Relative Policy Optimization (GRPO) is often latency- and cost-prohibitive: even a 150-step run requires nearly ten thousand online judge calls, motivating small local judges (0.8B-2B) as lightweight reward proxies. To isolate their failure modes and offline calibration thresholds without reference-judge noise, we study multi-constraint instruction following using a deterministic verifier as a controlled oracle testbed (99.3-100.0% agreement with a frontier API judge under the same prompt). Our analysis maps a four-regime phase diagram. First, zero-shot 0.8B/2B judges rank responses below chance on the within-group signal consumed by GRPO (pairwise accuracy 0.433/0.437), as surface preferences (favoring longer, JSON-heavy, and even empty or truncated outputs) invert the oracle. Second, small-budget calibration (128-1,024 labels) crosses 0.50 in pairwise accuracy yet enters a high-hacking intermediate regime where the hacking rate rises to 0.12-0.18. Third, at least 2,048 labels (up to 4,096, a 35-minute LoRA run), the hacking rate drops to 0.04-0.06 and 3-seed mean pairwise accuracy reaches 0.696 +/- 0.027. Fourth, over-training to epoch 16 degrades high-budget RL (-5.44 pp vs. epoch 5). Online, the calibrated 0.8B judge trains an 11x larger 9B policy within CI of the oracle and outperforms zero-shot and (at medium budget) random rewards, whereas a calibrated 2B judge with a higher hacking rate (0.072) falls below the base model at xhigh. Calibration transfers to an unseen structurally related family (0.302 -> 0.778) but not to a language-specific one; a blind non-Qwen audit prefers the calibrated policy to zero-shot 2B at both budgets (and to base at medium), with mostly non-significant differences on both-non-empty pairs. In-distribution gains do not transfer to IFBench. 

---
# Recall Is Not Enough: Two Small-Scale Diagnostics of Unprompted Personal-Memory Use in LLMs 

**Authors**: HuangSheng Gan  

**Link**: [PDF](https://arxiv.org/pdf/2612.33143)  

**Abstract**: Assistants with long-term memory keep facts about a user in the context window or in the weights. We ask whether a stored fact is used when a later request depends on it only through commonsense and the user does not mention it, such as a tree-nut allergy and a later request for a macaron recipe. Measuring this requires separating memory use from generic advice and from the mere effect of added context. We propose two inexpensive controls, a counterfactual non-owner condition and length-matched non-personal filler, and apply them in two small studies on InMind under pre-specified decision rules. In both memory forms we tested, the fact is recalled when asked directly, and the failures arise when it must be brought up and applied unprompted. Per-user LoRA adapters trained on direct questions about the fact recall it 94% of the time but apply it in a personalized way only 6% of the time, against 73% with the fact in context. Their training data never show the fact being applied, so part of this gap may come from how they were trained rather than from storing the fact in the weights. With memories in context, adding other users' facts lowers application, but on the primary model length-matched non-personal text lowers it at least as much, so the drop cannot be attributed to personal memories competing. Tagging the relevant memory does not restore reliable use, since most remaining failures mention the fact but miss its implication. Memories also surface in most answers to unrelated requests. Claims about memory use and memory interference should be checked against both controls. 

---
# ViMELD: Vietnamese Multi-view Enhanced Legal Decoupling Framework for Legal Document Retrieval 

**Authors**: Van-Truong Le, Gia-Huy Thai  

**Link**: [PDF](https://arxiv.org/pdf/2612.32971)  

**Abstract**: Vietnamese Legal Information Retrieval (LIR) is challenged by the implicit semantics of statutory provisions and the dense, non-linear topology of cross-references among articles. While Large Language Models (LLMs) demonstrate strong capabilities in semantic reranking, their direct deployment as rigid classifiers or judges frequently induces "over-reasoning" hallucinations and catastrophic recall degradation in multi-label scenarios. This paper introduces ViMELD, a Vietnamese Multi-view Enhanced Legal Decoupling framework. ViMELD orchestrates three specialized stages: (1) a Multi-View Hybrid Retriever integrating Sparse (BM25L), Dense vector embeddings, and a Citation Graph Attention Network (GAT) to capture article-level citation topology, achieving a strong Recall@30 of 97.65%; (2) a robust pointwise XGBoost Meta-Learner trained on structural, semantic, and cross-encoder uncertainty features; and (3) a Decoupled Late Fusion strategy, where Qwen3-8B operates as an independent additive Semantic Scorer under a calibrated margin selection threshold. By decoupling LLM reasoning from the statistical ranking backbone, ViMELD circumvents early-fusion data shift and hard-veto errors. Extensive experiments on the official ALQAC 2025 benchmark demonstrate the competitive performance of our framework: ViMELD achieves an F2-Macro score of 0.8996, outperforming the official 2nd and 3rd placed systems while offering a modular, training-efficient alternative to complex pairwise rerankers. Comprehensive 14-run ablations validate the individual contributions of graph propagation, uncertainty modeling, and decoupled late fusion. 

---
# Ask the LLM Again or Ask Someone Else? How Repeated Failures of Large Language Models Change the Value of Human Review 

**Authors**: Zihan Chen, Di Mu  

**Link**: [PDF](https://arxiv.org/pdf/2612.32959)  

**Abstract**: When a large language model (LLM) gives a wrong answer, the usual fix is to ask it again. Self-consistency, voting and retries rest on repeated calls to one model, often in place of human review. Research on human-AI complementarity shows that a person who is less accurate than an AI can still add value. We ask how much a person adds once the AI has failed. Repeated calls to one model make correlated errors, so a question the model got wrong once is likely to defeat it again. Whether a human in the loop does better depends on why the question is hard: hard for everyone, or hard for this model as it was prompted. We study ChatBench (396 questions answered by 643 people, GPT-4o and Llama-3.1-8B), a wisdom-of-crowds game, and six open models. On a fresh question GPT-4o is right 87.0% of the time and a random person 58.7%. After one wrong GPT-4o answer, another call is right 20.8% of the time and a person 51.1%. After three, the figures are 7.4% and 55.9%. In mathematics another call and a person are tied after one wrong answer (32.7% and 32.4%), and the person leads after three (14.2% and 31.2%). GPT-4o's first failure marks a harder question, but its further failures mark the model. The questions it fails most persistently are easier for people, which no common difficulty scale can produce. After a failure, a second source is worth its accuracy minus its overlap with the failed answer. GPT-4o asked in a different way, with solved examples, checks its own failures about as well as a person; the open models' personas and higher-temperature retries do not. In the game, players shown the same earlier answers as a failed player were worse checks. When a test confirms a failure, changing the second attempt beats repeating it. Without such a test, a retry disagrees with 27.0% of an open model's wrong answers and a person with 82.8%. Average accuracy is a poor guide to the value of human review. 

---
# Blame Laundering: Log Deletion Attacks on Multi-Agent Failure Attribution 

**Authors**: Jiajun Jiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.32947)  

**Abstract**: When a multi-agent collaboration fails, LLM judges audit its execution logs to identify the culprit. The agents provide these logs themselves, so an attacker agent may manipulate the audit. We introduce blame laundering: an attacker agent withholds the log of its fault and transfers the blame to an innocent agent. We test nine judges on 339 injected-fault traces from Who&When Pro and repeat the attack on 117 natural failures from Who&When: (a) On injected faults, withholding only the fault log transfers 54%-62% of correct audits, against 1%-9% for random deletion. On natural failures, it transfers 24%-62%, against 6%-19%. (b) The attacker does not even need to know where its fault is. It can simulate the audit on a local 30B model and choose the best deletion, which transfers 48%-58% for the eight API judges. (c) The judges can abstain but do so only 2%-21% of the time. Instead, they accuse the innocent agent with unchanged confidence. (d) Even when we state whose log is missing and let the judge accuse that agent, the attack transfers 29%-61%. Judges therefore need evidence outside the attacker's control. In a GSM8K application, a gateway logging every model call lets them identify the culprit again. 

---
# MemDelta: Learning Long-Term Parametric Memory for LLM Agents through Selective Delta-Rule Updates 

**Authors**: Chenxu Zhang, Weihan Peng, Pingwei Sun, Jianchao Tan, Han Luo, Xincheng Wei, Jiaxin Guo, Yiyan Peng, Kefeng Zhang, Yuchen Xie, Xunliang Cai  

**Link**: [PDF](https://arxiv.org/pdf/2612.32931)  

**Abstract**: Long-running LLM agents require memory that evolves across sessions without eroding earlier knowledge. Parametric memory compresses interactions into a fixed-size state decoded into a reusable low-rank adapter, avoiding growing prompts and per-query retrieval. Yet coordinate-wise recurrent updates couple retention with overwriting, so new or noisy sessions interfere with competing preferences. We introduce MemDelta, a recurrent parametric memory framework built on selective delta-rule consolidation that decouples what to revise from how strongly to write. At each session, MemDelta first applies non-expansive projection subtraction along learned directions while leaving orthogonal memory intact. It then merges refined session content into a candidate state and scales each slot update through a decoupled selective write gate. Evaluations across four long-term memory benchmarks and three backbones confirm consistent gains in a fixed 352 KiB state: with Qwen3-8B on PERMA, PersonaMem-v2, and PrefEval, MemDelta reaches 70.63% macro accuracy, exceeding the strongest parametric and textual baselines by 6.24 and 18.34 pp. Equal-parameter ablations and interference analyses confirm directional subtraction as the primary driver while gating boosts shift robustness, writing 4.5 times faster than text summaries while reusing a fixed 36 MiB adapter across queries. 

---
# Traceback to the Future: What Logs Add to LLM-Based Root-Cause Localization 

**Authors**: Yuvraj Sehgal, Sneh Patel, Mahsa Panahandeh, Naser Ezzati-Jivan  

**Link**: [PDF](https://arxiv.org/pdf/2612.32895)  

**Abstract**: When a failure is reported in production, the engineer often has only the issue report, some runtime logs and the source code. The logs seem to point at the culprit, but a log line names the code that detected the failure, not the code where it began. We ask what logs add to root-cause code localization once a language model can read the report and search the code. We built LogLoc-Apache, a benchmark of 1,205 fixed bugs from five Apache projects with method-level ground truth, and evaluate on four further datasets, one with human root-cause labels. In most reports whose log lines we can trace, the fix lies outside the method that printed them. A read-only coding agent that searches the source tree is the most accurate method we measured, ahead of retrieval pipelines, Agentless and Pathidea, with three model families. Yet the log lines that reporters paste add no measurable accuracy to it, and tracing them to the statements that printed them gave a gain on a pre-specified sample that did not replicate. Full logs matter when the report is thin: on 480 faults injected into OpenStack, whose reports show only the client's error, the service logs raised top-1 accuracy from 6% to 48%, almost entirely through server-side tracebacks. A log-triage skill, tested on faults it was not built on, places the fault among the first three candidates more often, though not at the first rank. 

---
# Energy-Optimal Test-Time Scaling: Latency vs. Power Tradeoffs in Sequential and Parallel Scaling 

**Authors**: Jared Fernandez, Faryn Campbell, Clara Na, Amanda Bertsch, Yonatan Bisk, Emma Strubell  

**Link**: [PDF](https://arxiv.org/pdf/2612.32885)  

**Abstract**: Modern LM systems frequently leverage the scaling of test-time computation, via both longer model outputs for reasoning chains and repeated parallel samples from a model, to improve task performance. While both sequential and parallel scaling increase task performance, the costs of this additional test-time computation are poorly quantified, with existing test-time scaling laws relying on efficiency proxies such as FLOPs rather than real-world costs such as latency and energy use. In this work, we develop an analytic task performance model for parallel and sequential test-time scaling and conduct an empirical efficiency benchmark of efficiency costs for a wide range of test-time computing configurations. We demonstrate that energy use scales with test-time compute distinctly from latency and FLOPs, with energy-optimal scaling utilizing longer reasoning chains rather than increased repeated samples. Accordingly, we identify energy-optimal test-time configurations for the Qwen3 family of models and find that energy-optimal selections reduce inference energy use by up to 60.1% and 55.8% as compared to latency-optimal and FLOPs-optimal selections on AIME26, respectively. 

---
# ModelRx: A Structured and Auditable Weight-Space Programming Framework for LLM Repair 

**Authors**: Erenkai Zhu, Yang Li, Xiaoxing Wang, Zehao Lin, Yuexian Li, Kai Chen, Junchi Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.32829)  

**Abstract**: Weight-Space Programming (WSP) repairs recurring LLM failure modes, such as overthinking loops, factual hallucination, and language/formatting errors, via localized weight edits. Yet early agent workflows use ad-hoc search without triage or auditability, lose stability beyond small models, and risk hidden regressions on unmonitored capabilities. We present ModelRx, a structured, auditable WSP framework. First, pre-edit checks test if non-weight controls suffice and failure states separate from healthy ones before editing. Second, to intervene conditionally without hooks, we compile each fix into a self-gated MLP neuron firing on failure states yet near-silent on healthy inputs, merged into standalone weights with safeguards up to 31B. Third, code-enforced acceptance and post-export disk checks gate releases on multi-task floors, blocking regressions. Across 11 dense models (0.8B-31B, three families), 13 final checkpoints each fix 2-4 behaviors via 2-13 neurons (<=0.0025% of weights). All pass acceptance, 12/13 clear initial disk checks alongside five blocked candidates and two caveats, while an independent agent lifts external 32k IMO-AnswerBench +10.1-+18.5 pp on Ministral-3. On four Qwen3.5-2B and Ministral-3-8B benchmarks, ModelRx is the only tested weight-edit/LoRA method meeting prespecified target and capability checks on all four tasks, leads hook-based CAST on reasoning (+4.3-+9.8 pp, matched eager +5.3-+8.6 pp), and runs 1.28x-2.65x faster via native CUDA graphs. In fixed-pool selection (112 candidates), it yields 98.4%-100% valid outcomes at matched GPU budgets with no observed regressions on evaluated panels (vs. 90%-100% 8B unseen-QA failure under unstructured search). 

---
# Modulating LLM Behavioral Preferences by Reweighting Just a Few Weights 

**Authors**: Xingli Fang, Jung-Eun Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.32819)  

**Abstract**: Post-training can instill dispositional behaviors in large language models (e.g., refusal & sycophancy behaviors). We find that such behavioral preferences can be removed or mitigated by removing or downweighting just a few corresponding weights, or even amplified by upweighting the few. Our proposed approach, BLADE (Behavioral Localization via Activation-Difference Estimation), is a gradient-free, forward-only method that scores weights and identifies those that contribute to behavioral preferences across layers, enabling removal or modulation of an LLM's behavioral preferences to a desired direction. We show that, through extensive experiments on various behaviors and models, our approach effectively and efficiently modulates the model's behavioral preferences. 

---
# Beyond Similarity: Predictive Evidence Borrowing for Topic Modeling of Short Transport Feedback Posts 

**Authors**: Fatima Ashraf, Muhammad Ayub Sabir, Jiaxin Deng, Junbiao Pang  

**Link**: [PDF](https://arxiv.org/pdf/2612.32761)  

**Abstract**: Small collections of short transport posts provide few examples of words occurring together. Borrowing words from similar posts can add context but may introduce unrelated service concerns. We propose the Predictive Evidence Borrowing Rule (PEBR) to screen donor groups before topic learning by testing whether they help predict the receiving post's own words. A fixed encoder retrieves candidates from visible words in several masked views. In each view, a fixed predictor trained on other original posts estimates word probabilities from the visible text with and without borrowing. The view score rewards increases in average log probability for hidden words and penalizes decreases for visible words. PEBR averages the view scores and applies an extra penalty to negative scores. Starting from no borrowing, it adds a donor only if the group score improves by more than a preset margin. A cap limits total borrowed weight. Under the fixed predictor, we prove that admitted borrowing increases the mean log probability of the post's retained words across the selection views. Experiments cover two transport collections. On the primary corpus at 12 topics, mean normalized pointwise mutual information for nonnegative matrix factorization (NMF) rises from 0.0395 without borrowing to 0.0564 with PEBR. In the same setting, PEBR improves mean coherence over similarity-based sharing within NMF and the neural topic model ProdLDA, with realized transfer weight and contributing donor count matched for each post. These comparisons show that donor choice can improve topic coherence with each learner's architecture and training settings held fixed. 

---
# AuditTraceBench: What Evidence Does an Auditor Need from an Agent Trace? 

**Authors**: Yucheng Du, Yi Nian, Tiankai Yang, Xiyang Hu, Yue Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.32716)  

**Abstract**: Auditing agent traces poses a fundamental disclosure dilemma: full traces expose sensitive user and operational data, whereas generic sanitization can strip the exact evidence needed to verify a specific claim. We introduce AuditTraceBench, a benchmark studying what trace evidence an external auditor needs. For each audit question, the trace owner releases a selected trace view, and the auditor returns a cited verdict or abstains. A scorer grades each response against hidden ground-truth references that neither the selector nor the auditor can see. AuditTraceBench compiles six public trace sources into 518 claims across seven disclosure views. Evaluating frontier models reveals three findings. First, selecting evidence for the specific question releases less than half as much trace data as keeping only generic trace metadata (such as tool names and timing), yet yields more supported answers with no unsupported guesses. Second, even without hand-written rules, a general LLM selector outperforms keyword-matching and fixed-priority baselines under the same disclosure limits. Third, in counterfactual robustness tests where trace edits flip ground-truth verdicts, an auditor reverses every verdict accurately yet still fails citation requirements on a third of responses. Effective agent-trace audits must therefore tailor disclosure to the audit question and evaluate citation support, abstention, and disclosure size jointly. 

---
# Fine-Grained Evaluation of AI Scribe Deployment Using Clinician Feedback and Edit Data 

**Authors**: Anwen Huang, Jessica Dai, Augusto Garcia-Agundez, Catherine Nasrallah, Sarah J. Pollet, Sara G. Murray, Jinoos Yazdany, Irene Y. Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.32645)  

**Abstract**: AI scribes are widely deployed in health systems, but how their drafted notes differ from what clinicians intended, which we call discrepancies, remains understudied. Clinician feedback provided at the point of care is a direct but sparse and voluntary source of information for evaluation, while the edits clinicians make to AI-drafted notes are available at scale. We analyzed clinician feedback (483 texts) and edits (50,425 encounters, 37,592 edited) to AI-drafted notes at the University of California, San Francisco, from June 2024 to October 2025. For each source separately, we identified text features with a sparse autoencoder trained on text embeddings, followed by LLM interpretation of learned features; this embedding-based feature discovery scales to all encounters. We annotated text features by content area, compared feedback with edits, and examined variation in edits within specialties. Several types of discrepancy appeared in both sources, though not always at similar rates: edits concerned exams, tests, and results far more often than feedback did (49.3% vs 10.0% of encounters), whereas history and symptoms appeared at similar rates (47.1% vs 48.0%). Some discrepancies appeared mainly in one source; laterality corrections appeared in 5.9% of edit explanations but formed no feedback text feature. Within specialties, edit text features identified clinicians beyond specialty and time in 26 of 48 specialty groups. Clinician feedback and edit data are complementary sources for evaluating deployed AI scribes, each with distinct limitations, and edit-derived rates reflect individual clinicians as well as the AI scribe. 

---
# Surge-RSI: Benchmarking Frontier Models as Post-Training Researchers 

**Authors**: Sushant Mehta, Suhaas Garre, Edwin Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.32598)  

**Abstract**: Frontier labs now report models that meet their own thresholds for AI self-improvement and for automated R&D in key domains, and post-training a model is one piece of such R&D. We present Surge-RSI (RSI: recursive self-improvement), in which an AI agent gets 12 hours and a metered $10,000 to post-train a released production model, Inkling 2 Small (594 billion parameters, 17 billion active), for one of four professional-work benchmarks. The balance also pays for a teacher and grader model. The agent is scored by the lift of its last submitted checkpoint over the untrained model on tasks it is not given. To our knowledge, ours is the only such benchmark that gives the agent tasks written by domain experts for the kind of work being scored, each with a grading rubric, from non-public datasets (1,268 to 7,971 tasks per benchmark, for training and validation). In 20 runs by five agents, one of them Inkling 2 Small training itself, four full-pass lifts have a 95% interval that excludes zero. Three are on ComplexConstraints, where the untrained model passes 36.4% of attempts: Claude Opus 5.5's +13.3 points, GPT-6.2 Astra's +10.2 and Gemini 4 Neon's +10.2. The fourth is Gemini 4 Neon's +1.9 on DAYJOB, where the untrained model passes 3.2%. Like most submitted checkpoints, three of these four checkpoints were trained, at least in part, on the model's own episodes, filtered or rewarded by their grades against the expert rubrics; GPT-6.2 Astra's was trained to begin the model's reasoning with a 118-token planning opening that the agent wrote. Two of the four drew on plans, task prompts or checklists that the teacher wrote; none was trained on the teacher's answers. A run's own figure for the lift is the agent's last stated one or, if it stated none, one computed from the run's results. In all seven runs whose own figure was five points or more, the scored lift was smaller. 

---
# PhantomMail: Misleading LLM Email Assistants with Hidden Text and Impostor Replies 

**Authors**: Mengxiao Wang, Nitesh Saxena  

**Link**: [PDF](https://arxiv.org/pdf/2612.32569)  

**Abstract**: Large language model (LLM) assistants now read the user's Gmail, summarize it and draft replies. Prior work treats the risk as prompt injection, in which an email carries an instruction that hijacks the assistant, and defenses detect or demote such instructions. However, the assistant does not read the email that the user sees, and an email that asks for nothing can still mislead it. In this paper, we present PhantomMail, two attacks that carry no instruction: a false fact hidden in invisible HTML, and a reply that an outsider places inside a colleague's conversation. Both depend on a gap that we measured in email connectors. Every commercial Gmail connector we tested and 82% of 51 open-source connectors pass the model text that the user cannot see. GPT-, Claude- and Gemini-based assistants followed an injected instruction in only 1 of 21 runs, yet reported a hidden meeting change as fact in 18 of them. After the user asked for details such as where to pay, three models gave the attacker's bank account, link or phone number from text hidden in the search snippet in 91 of 96 replays, as often as from visible text. With real delivery, the Gemini-based assistant took an outsider's reply for the colleague's message in all three runs and saved a confirmation to the outsider in the user's drafts. Prompt-injection detectors flagged none of our attack emails, while extracting only the text that the user's mail client displays removed every hiding method we tested. Connectors should pass only what the user sees and set the reply address outside the model. 

---
# Admission Before Arithmetic: Scaling and Anti-Scaling in LLM Inference 

**Authors**: Michael Gschwind, Julien Demouth, Carlo del Mundo, Trenton Starkey, Mike Houston  

**Link**: [PDF](https://arxiv.org/pdf/2612.32537)  

**Abstract**: A smaller model checkpoint leaves more GPU memory for request state, allowing larger batches and higher serving throughput. This can make an NVFP4 deployment faster even when its kernels are slower at the same batch size. On H100, for example, native FP8 arithmetic can outperform NVFP4 weights widened to BF16, yet the smaller NVFP4 checkpoint can support enough additional work to reverse the deployment ranking.
We explain this reversal through four resource effects. Smaller checkpoints admit more requests, require fewer GPUs, and reduce weight traffic; native FP4 arithmetic additionally raises compute throughput where supported. The memory available after loading weights determines how much request state fits. A simple accounting relation predicts measured admission ratios with 0.25% median error and no fitted performance parameter. NVFP4 provides capacity for up to 28.5x as many requests as FP8; compared with BF16, it enables deployments using up to 4x fewer GPUs and reaching up to 5.1x the throughput per GPU.
Lower precision offers smaller checkpoints, lower weight traffic, and, with native support, faster arithmetic. Their performance value depends on the model and workload relative to the hardware: the same model can strain a consumer GPU yet leave ample resources on a datacenter GPU. As those resources become sufficient, smaller checkpoints stop enabling larger batches or fewer GPUs, and reduced traffic and faster arithmetic yield diminishing gains. We call this the anti-scaling boundary.
As MoE models grow, routed experts account for most additional parameters, while structures retained at wider precision occupy a declining share. Narrow checkpoints therefore remain relevant at larger model sizes. One packed NVFP4 checkpoint can execute across NVIDIA architectures from Turing through Rubin, using native FP4 arithmetic or software widening. 

---
# PPlug with Behavioral Vectors: Time-Aware Individual Simulation Beyond Static Personas 

**Authors**: Sai Dhruv, Ankit Das  

**Link**: [PDF](https://arxiv.org/pdf/2612.32516)  

**Abstract**: Predicting how people respond to a product, offer, or message is attempted with persona prompting, silicon sampling, synthetic populations, interview twins, fine-tuned LLMs, ensembles, and persona embeddings such as PPlug. We unify these paradigms by what the simulator holds about each person at request time and establish four information-theoretic limits: static descriptors pay excess log-loss of at least I(Y; H_t | X, Z) and cannot separate behaviorally distinct segments with matching profiles; plurality voting over independent draws from a uniquely moded distribution asymptotically imposes a fidelity floor bounded below by the minimum mean absolute deviation; time-agnostic pooling and content-only attention degrade under drift while recursive filters stay bounded at constant cost; and recursive posteriors close the gap, reducing to exponential statistics in conjugate cases. We introduce PPlug with behavioral vectors (PPlug-BV), pairing PPlug's frozen LM and modular separation with a multi-scale, time-aware behavioral vector. Across three real-world logs (coupon campaigns, a 200,039-customer SMS study, and short video), PPlug-BV+ beats frozen, persona, PPlug-variant, and in-context simulators across every domain (10 of 12 comparisons separated on all 5 splits), and plain PPlug-BV leads all four on average. While evaluated simulators match aggregate rates within 2 points, top-tenth coupon redemption reaches 49.9% for PPlug-BV+ vs 31.1% for persona prompting and 30.0% for our PPlug baseline (within-campaign/stimulus AUC 0.813, 0.780, 0.695 vs 0.654, 0.577, 0.519). On 500-row coupon and 1,500-row video splits vs five Dec 2026 frontier models, tested personas add no gain; with matched prior summaries, flagships trail PPlug-BV+ by 0.040-0.052 nats on coupons (Astra W-AUC 0.833 vs 0.824), and 32-event models trail by 0.006-0.014 on video (Astra, Opus 5.5 separated). 

---
# $π_0$ Does Not Lie: Caustic and Kernel-Checked Hallucination Certificates from the Topology of Answer Collapse 

**Authors**: Teerth Sharma  

**Link**: [PDF](https://arxiv.org/pdf/2612.32432)  

**Abstract**: When a language model fails to retrieve a fact, different entities often collapse onto the same answer. We show that this collapse proves a lower bound on the number of wrong answers without any ground truth. Pull the discrete topology on answers back along the model's answer map $f\colon E\to A$. The connected components $\pi_0$ of the resulting space are the groups of entities that share an answer, and every reader that sees only the answer is a continuous map that cannot separate them. If distinct entities have distinct correct answers, at least $n-|\pi_0|$ of the $n$ answers are wrong. Given the correct answers as an unordered set, the bound improves to $n-m^\ast$. We prove that this bound is exact if and only if the model never gives one entity the correct answer of another entity that it gets wrong, and that no sound bound computed from the same information is larger. We also prove precision and recall floors for the flagged answers and three limits on what any method can certify.
Every result is formalized in Lean 4 over Mathlib. The 51 trusted statements, 16 of which are certificates about the first-token answers of DistilGPT-2, SmolLM2-135M and Qwen2.5-0.5B, are accepted by lake comparator --paranoid under the Lean kernel and four independent re-implementations. The certified bounds hold on all 16 runs. 

---
# NodeSnap: Pointing Priors and Element Tokens for Small Web Agents 

**Authors**: Enrico Testi, Elia Favarelli, Dania De Crescenzo  

**Link**: [PDF](https://arxiv.org/pdf/2612.32392)  

**Abstract**: Deploying autonomous web agents on consumer hardware requires compact vision-language models (VLMs). To help these agents choose which page element to act on, current frameworks present candidates from the Document Object Model (DOM) either as numbered marks on a screenshot (set-of-mark prompting) or as a textual list. While effective for frontier or fine-tuned models, these formats fail on off-the-shelf compact VLMs, reaching only about 10% element accuracy on Multimodal-Mind2Web Cross-Domain. The core difficulty lies in the nesting of web elements: when using numbers, models erroneously select an enclosing container about twice as often as the target itself. Our key observation is that pure spatial pointing bypasses this ambiguity: resolving a pointed location to the smallest candidate containing it lets the same models reach about 30% accuracy without candidate lists. However, pointing by compact models often lacks precision, making DOM semantics essential for disambiguation. To bridge this gap, we propose NodeSnap: after the VLM predicts an initial coordinate, a small module encodes every DOM candidate into a single element token, which the frozen VLM then scores. Each token fuses visual features, text, and geometry with a spatial pointing prior (the candidate's position relative to the pointed location). Only this encoding module and a linear scoring layer are trained, comprising 6.5 million parameters. NodeSnap improves element accuracy over pure pointing by 14.2, 6.8, and 8.0 percentage points on the dataset's three test splits with a GUI-specialized VLM, and also increases accuracy on the two larger splits with a generalist model. These results suggest a more robust paradigm for small web agents: point first, then leverage DOM and visual features to refine the selection. Code, trained models, and predictions are released. 

---
# Coconut Tree: Adaptive Branching for Continuous Latent Reasoning 

**Authors**: Benjamin Patrick Evans, Sumitra Ganesh, Leo Ardon  

**Link**: [PDF](https://arxiv.org/pdf/2612.32386)  

**Abstract**: Continuous latent reasoning replaces verbalized intermediate steps with hidden-state computation. This latent representation allows implicit representation of multiple reasoning chains in a single branch. We show that a single branch can serve as a lossless implicit beam only if its state preserves the distinctions between beams that require different futures. Motivated by the need to preserve distinctions that can affect future outcomes, we introduce COCONUT Tree, a framework that maintains separate latent trajectories and adjusts reasoning width at inference. Across COCONUT, CODI, and COLAR, distinct initial proposals improve coverage over an equal-compute shared-state control in all 24 evaluated settings. To allocate reasoning width, COCONUT Tree uses collision probabilities derived from the model's output-token distribution. A tight universal bound yields a stopping rule that exactly optimizes a penalised local coverage surrogate, whose only hyperparameter is a maximum branching width $B_{\max}$, without training or calibration. At fixed path counts, the stopping rule yields larger gains per added path than matched random allocation. The adaptive allocation consistently improves over the compute-matched fixed-width frontier. Live inference measurements on COCONUT show that adaptive branching reduces wall-clock time by 13.6-60.0% and estimated dense-model FLOPs by 50.3-84.1% relative to fixed width $B=8$. The framework requires only separately continuable latent states and output-token probabilities. Thus, for each problem, COCONUT Tree automatically determines how many latent reasoning paths to explore. 

---
# Surrogate-Based Protection Against System Prompt Leakage in Third-Party LLM Services 

**Authors**: Haowen Pan, Xun Yang, Rong Dai, Yonggang Zhang, Ming Pei, Tongliang Liu, Bo Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.32338)  

**Abstract**: System prompts play a critical role in guiding the behavior of large language models (LLMs), yet they remain highly vulnerable to prompt leakage attacks that attempt to extract hidden instructions. Existing defense methods, such as defensive prompting and output filtering, typically rely on direct access to system prompts, which is impractical in many real-world scenarios, particularly in third-party LLM services and emerging prompt marketplaces where prompts are proprietary and inaccessible. To address this limitation, we propose Surrogate-based Filtering with Leak Guards (SurF-Guard), a defense framework that protects system prompts without requiring prompt visibility. The framework leverages a pool of surrogate prompts to simulate interactions with user queries and detect potential prompt leakage. It also uses canary tokens and instruction identifiers as lightweight leak guards to identify explicit prompt disclosure. Unlike existing defenses that assume prompt access, SurF-Guard enables effective protection in settings where system prompts remain hidden. Extensive experiments on both open-source LLMs (e.g., Vicuna, LLaMA, and GPT-series models) and real-world platforms such as Poe show that SurF-Guard substantially reduces prompt injection success rates. We further analyze the trade-off between defense strength and response quality using a response-following metric, showing that SurF-Guard achieves strong attack resistance while maintaining high-quality responses for benign inputs. 

---
# Recovering Apple's Prompt-Engineering Layer: Architecture and Security Analysis of On-Device Foundation Models 

**Authors**: Justice Owusu Agyemang, Winifred Harriet Asante, Kwame Opuni-Boachie Obour Agyekum, Kwame Agyeman-Prempeh Agyekum, Francisca Adoma Acheampong, Jerry John Kponyo  

**Link**: [PDF](https://arxiv.org/pdf/2612.32317)  

**Abstract**: Apple's on-device foundation models are the most security-conscious ML artifacts we observed on the platform: base weights ship in per-device cryptex disk images with TSS personalization and integrity checks, behind a text-only SDK. We map what that hardening covers and what it does not: cryptex metadata declares DSME content encryption, yet every image enumerated on stock macOS 27.0.1 is raw and unencrypted, mounting read-only for an unprivileged user. On stock macOS 26.5 we inventory four Foundation Model asset families totaling 19.7 GiB across 210 bundles (inside 27 UAF families) and, to our knowledge for the first time publicly, recover: (1) a tiered-security model where only content-safety rule payloads are opaque, base cryptex images are unencrypted at rest, and LoRA adapters (36 files, 30-133 MB), tokenizers, and prompts are plaintext; (2) 19 distinct system prompts (16 instruction-bearing), 310 templates, a 757-string localization layer, and both guardrails, including a 3,556-character Apple Fitness+ prompt verified live on the 3B model (6/6 checks); (3) three CodeLM T5 tokenizer vocabularies, token-level homoglyph divergence (admin = 1 token vs. Cyrillic lookalike = 3), and the 12-category text-to-image guardrail with its 50.3 MB plaintext int8 embedding table; and (4) the deployed Siri wake-word transformer (6- or 8-block encoder, 38-54 dynamic scales). Across 44 archived live probes plus one log-only probe, prompt extraction fails (0/7) and 9/10 phishing SMS are flagged, while task bleed, session memory, and an authoritative app instruction channel persist. On macOS 27.0.1 (build 26A434), four-FM payload doubles (19.7->40.0 GiB; 32 UAF families), 0/61 unique cryptex DMGs are encrypted, all 19 curated prompts persist verbatim alongside 3 new silent-reasoning token budgets, and localization expands to 818 strings across 63 locales. 

---
# SpikeJev: A Unified Probabilistic Decision Framework for Neuropixels Recordings 

**Authors**: Qihang Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.32315)  

**Abstract**: A neural decoder can answer correctly even when it has misunderstood a question. SpikeJev makes these errors measurable by representing each trial as a probability distribution over 20 behavioral states and each question as a complete answer table over those states. We developed the framework on 60 mouse Neuropixels sessions and evaluated it on a self-selected, animal-disjoint cohort of 29 sessions from 22 mice, with chronological within-session fitting and test periods. This was a post hoc corrected evaluation of previously exposed test results. Across animals, the structured decoder improved full 20-state NLL over independent heads by 0.120 nats after correcting zero-contrast indexing, and over empirical state frequencies by 0.090 nats. The parser recovered all nine novel event partitions with familiar wording. After rephrasing, complete-table accuracy was 42.6% on novel partitions and 64.8% on seen partitions. On novel rephrases, averaging candidate programs reduced query NLL from 1.465 to 0.586 with the original implementation. Renormalizing the retained top-16 program mass reduced NLL to 0.471 and decision cost to 0.189, compared with 0.200 for the selected parse. These results separate state prediction, semantic interpretation, and selective decision quality. 

---
# What Passage-Level Judges Cannot See: Outcome Signals for Corpus-Level Questions 

**Authors**: Paidi Geetesh Chandra, Pratyush Chatterjee  

**Link**: [PDF](https://arxiv.org/pdf/2612.32306)  

**Abstract**: An analyst who asks why an outcome occurs across a labeled collection, such as why support calls escalate, needs passages that illustrate conditions associated with the outcome. Whether a passage is such evidence depends on a statistic over the whole collection, which no single passage reveals. We study this setting with Cora, a simple probe that estimates a per-chunk outcome signal (topic uplift) once from existing labels and fuses it into any retriever's ranking. System rankings change between two evaluation settings. When a known driver of the outcome is planted into real conversations, BM25, dense retrieval, a hybrid and a cross-encoder re-ranker reach only 0.33-1.15$\times$ the random rate, while Cora with BM25 retrieves driver evidence at 2.24$\times$ that rate at $\Delta = 0.2$ and shows no above-random enrichment when no driver exists. On three conversation corpora judged passage by passage by LLMs validated against two human annotators, the re-ranker leads (+0.042 to +0.138 nDCG@10 over a hybrid). Cora improves dense retrieval by about 0.10 on the 54 queries of the development corpus, but shows no consistent gain on the 108 queries of the two held-out corpora and adds nothing on top of the re-ranker. These results are consistent with a limit of passage-level judging: a judge that reads one passage at a time can reward only what is visible in it, which is what a cross-encoder models. Corpus-level questions therefore need evaluation grounded in the collection, not only in the passage. 

---
# Runtime Intervention for Reliable Coding Agents 

**Authors**: Zhonghao Jiang, Haoye Wang, Jiakun Liu, Meng Yan, David Lo, Zhongxin Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.32257)  

**Abstract**: Large language model-based coding agents resolve repository-level software engineering tasks through long-horizon autonomous execution. During such executions, they are prone to process defects that undermine both task resolution and the value of the resulting trajectories as training data. Human developers already mitigate such defects by intervening at runtime, but manual intervention is difficult to scale. To automate and scale it, we can introduce dedicated sub-agents to monitor the rollout, diagnose process defects, and perform remediations. A straightforward remediation is to inject a guidance prompt that points out the defect and suggests corrective actions. However, prompt-level remediation only weakly constrains future behavior and introduces external supervisory reasoning that a single agent cannot naturally produce, thereby neither effectively correcting the rollout nor preserving its compatibility with single-agent training and inference. To address such challenges, we propose ProcPilot, a runtime process intervention framework for coding agents. ProcPilot introduces pluggable intervention-oriented sub-agents, termed interveners, to achieve a triggering-diagnosis-remediation process. It performs remediation through direct trajectory edits, agent-visible action injection, and workspace restoration, so that the actual repository state remains aligned with the edited trajectory. We instantiate ProcPilot with three interveners to handle redundant exploration, goal drift, and unvalidated submission. Experiments on SWE-bench Verified and SWE-bench Pro show that ProcPilot helps open-source and closed-source models improve their resolution rates by 5.73%-17.39%. Moreover, trajectories sampled under ProcPilot provide stronger training supervision, improving fine-tuned student models by 10.43%-32.26% and 30.00%-100.00% in resolution rate on the two benchmarks, respectively. 

---
# EgoChem: Egocentric Video Dataset and Benchmark for Real-World Chemical Experiment Understanding 

**Authors**: Yujie Liu, Jingyuan Li, Rui Li, Xiaoyu Yuan, Wei Wang, Zihan Peng, Yijie Dai, Yunsong Zhou, Lei Bai, Wanli Ouyang, Peiyu Zhang, Minting Pan, Dongzhan Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.32243)  

**Abstract**: Egocentric video offers a source of the real-world manipulation data to train laboratory-oriented embodied models, yet chemical experimentation remains largely absent from existing egocentric datasets. We introduce EgoChem, a dataset of 1,080 egocentric videos spanning 137.8 hours of unscripted chemical work across 17 industrial and academic laboratories. EgoChem provides instance-level visual annotations and hierarchical semantic annotations generated by EgoChemAgent, an annotation framework built on an agent harness that grounds semantic labels in visual evidence, incorporates chemical knowledge as soft constraints, and enforces a mandatory quality-control loop. Expert review of 103 randomly sampled videos yields a strict video-level pass rate of 89.3%. Comparisons with direct prompting and general-purpose agent harnesses, together with component ablations, demonstrate the effectiveness of EgoChemAgent. We further construct EgoChemBench, comprising 2,017 open-ended questions across 14 task types, and evaluate 11 MLLMs on semantic, spatial, and temporal understanding. Our analyses reveal that current MLLMs can infer plausible experimental semantics from contextual cues, but struggle to ground these interpretations in the specific visual and temporal evidence of the recording. Furthermore, we fine-tune Qwen3.5-9B on EgoChem, enabling it to outperform all baselines evaluated on a test set of held-out videos, including GPT-6.1 Sol, and yielding consistent gains on three out-of-domain benchmarks. 

---
# MirrorQuant: Learnable Householder Rotations for Low-Bit LLM Quantization 

**Authors**: Jiawen Guan, Weikang Meng, Zheng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.32221)  

**Abstract**: Orthogonal rotations have become an effective technique for low-bit LLM quantization by expressing hidden representations in more quantization-friendly bases. However, existing approaches predominantly parameterize learned rotations as dense matrices, incurring quadratic learned state and costly optimization. Their deployment efficiency largely depends on foldability: at non-foldable interfaces, dense rotations must remain on the inference path, with both quadratic storage and computation of the rotation dimension. To overcome these limitations, we propose MirrorQuant, a unified framework for efficient and learnable rotations across Transformer interfaces. MirrorQuant parameterizes learned rotations using short chains of Householder reflections, a construction that preserves exact orthogonality, reduces the learned state to linear in the rotation dimension for fixed chain depth, and enables learnable log-linear online execution without materializing dense rotation matrices. We further introduce projection-guided learning, which complements representation reconstruction by penalizing quantization distortion after the immediate downstream linear projection. Experiments across 23 matched settings spanning model families, scales, and low-bit configurations demonstrate accuracy and efficiency gains. MirrorQuant improves 0-shot$_9$ accuracy over DartQuant in every setting, with gains up to 1.81%, while its online rotation reduces prefill latency by 29.6% relative to a dense implementation. Code is available at this https URL. 

---
# Evolutionary scientific discovery with Decentralized Belief Agentic Network 

**Authors**: Yu Yao, Jiayi Dong, Chengxi Zhang, Zhenting Qi, Tianyu Wu, Bin Xing, Wenhao He, Athanasios Masouris, Abhirup Patra, Anirban Chandra, Vincent Kowalski, Jae Jin Kim, Detlef Hohl, Hadi Jamali-Rad, Yilun Du, Ju Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.32107)  

**Abstract**: In scientific discovery loop, researchers propose hypotheses, obtain feedback from experiments, and revise their hypotheses accordingly. Recent advances in language-model-based multi-agent systems have demonstrated remarkable potential across diverse scientific domains. However, existing approaches predominantly rely on heuristic coordination through natural-language aggregation, debate or voting, without explicitly representing how individual agents evaluate competing hypotheses and revise their judgments in response to experimental evidence. Here we introduce Decentralized Belief Agentic Networks (DBAN), a framework for evolutionary scientific discovery through collective belief coordination. In DBAN, agents independently propose candidate scientific actions and express explicit beliefs over competing candidates. These beliefs are integrated through the closed-form solution of a variational information projection to guide experimental selection, while measured outcomes inform subsequent hypotheses and judgments. Across gene-perturbation design, molecular optimization and scientific computing, DBAN achieves consistently strong performance across heterogeneous model families. We further demonstrate that collective beliefs can preserve valuable hypotheses overlooked by text-based aggregation and prioritize candidate experiments in agreement with previously unseen outcomes. Together, these findings establish belief coordination as a principled mechanism for connecting distributed scientific reasoning with iterative hypothesis selection and experimental refinement, offering a path toward evolutionary scientific discovery. 

---
# Unifying Medical Vision-Language Learning Across Imaging Modalities in Vietnamese: A Multimodal Dataset and Benchmark 

**Authors**: Ngoc Trinh Pham, Trung Kien Pham, Quan Nguyen, Vu Do Dang, Vu Minh Duy Nguyen, Thanh Trung Nguyen, Dac Thai Nguyen, Trung Thanh Nguyen, Phi Le Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.32104)  

**Abstract**: Medical report generation has advanced rapidly with Vision-Language Models (VLMs), yet progress remains constrained by the scarcity of high-quality paired medical image-report data, particularly for low-resource languages. Existing datasets are largely modality-specific, covering X-ray, CT, or MRI individually rather than jointly, while PET/CT remains underrepresented. Many are also assembled from figure screenshots rather than native DICOM studies from routine clinical practice, limiting their clinical fidelity. To address these limitations, we introduce ViMed-Rad, a large-scale multimodal radiology dataset jointly covering four imaging modalities: X-ray, CT, MRI, and PET/CT. ViMed-Rad comprises 93,781 clinical studies paired with Vietnamese reports authored by radiologists, including 62,148 X-ray, 13,247 CT, 12,010 MRI, and 6,376 whole-body PET/CT studies. All studies are native DICOM acquisitions exported from hospital PACS archives, retaining acquisition metadata and spanning diverse anatomical regions and imaging protocols. Building on ViMed-Rad, we establish ViMed-Bench, a unified benchmark coupling clinical report generation and report-grounded VQA with a framework integrating modality-specific visual representations into a shared language generation space, so a single model serves all four modalities. Benchmarking existing medical VLMs reveals substantial performance gaps across imaging types, particularly for underrepresented modalities, and consistent degradation when reports are generated in Vietnamese. Experiments show the proposed framework accommodates heterogeneous planar, volumetric, and functional-anatomical imaging within one model, outperforming baselines across all four modalities while retaining most of the accuracy of modality-specific counterparts, providing a scalable foundation for multi-modality medical VLMs. 

---
# Reframing GUI Grounding as Intent-Level Object Detection 

**Authors**: Sunqi Fan, Lingshan Chen, Shilong Liu, Xin Lai, Chengquan Zhang, Zhiguang Liu, Meng-Hao Guo, Shi-Min Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.32063)  

**Abstract**: Currently, Vision-Language Model (VLM)-based GUI agents formulate grounding as coordinate prediction, forcing the model to learn a mapping from spatial locations to discrete coordinate tokens without explicit spatial supervision. To address this limitation, we revisit GUI grounding from a spatial detection perspective and find that existing object detectors propose GUI-element-like regions but rarely rank the intended one first, i.e., they lack high-level intent understanding. We therefore propose IntentLoc, an intent-level object detection model that uses high-level semantic queries to equip a detector with intent understanding ability and introduces Crosshair Attention to progressively locate small GUI targets. Under the same backbone and training data, IntentLoc-GUI outperforms pure coordinate prediction baselines by 10.6 points, averaged with equal weight over four GUI grounding benchmarks and two model sizes. We further introduce Atypical-GUI-Bench, a manually curated benchmark for evaluating the robustness and generalization of GUI grounding models under atypical in-the-wild visual observations. Additionally, when integrated into an agentic framework with a VLM planner, our approach improves success on end-to-end GUI tasks. Code, all data (training data and benchmark), and models are available at this https URL. 

---
# Seeing Is Not Understanding: Where Vision-Language Models Fall Short in Surgical Video Analysis 

**Authors**: Krirk Nirunwiroj, Nikhil Sharma, Angad Sandhu, Kai Zhang, Ibrahim Dehshini Ali, Vishal M. Patel, Everardo Hernandez-Quintela, S. Swaroop Vedula, Shameema Sikder, Daniel Khashabi  

**Link**: [PDF](https://arxiv.org/pdf/2612.32050)  

**Abstract**: Vision-language models (VLMs) are increasingly used to analyze medical images and videos, but clinically grounded evidence about what these systems understand in surgical settings remains limited. A key barrier is the lack of a fine-grained taxonomy for surgical situation awareness. To address this, we developed PRISM (Progressive Reasoning and Intelligence Stratification Model for Surgical Data Science), a six-level taxonomy for evaluating surgical video analysis. We constructed JHU-Rhexis-VideoQA, a capsulorhexis-focused benchmark of 799 video-question pairs built on deidentified cataract surgery videos from the Cataract-1K dataset. Expert cataract surgeons authored questions spanning six cognitive levels: recognizing, identifying, assessing, analyzing, critiquing, and reflecting. Final TRUE/FALSE answer labels were obtained through tiered physician annotation with ophthalmologist adjudication. We defined a select-all-that-apply (SATA) verification task and measured mean per-video-question recall, precision, and F1. The benchmark contained 581 lower-level and 218 higher-level video-question pairs. Inter-annotator agreement was stronger for lower-level questions (per-video-question Cohen's kappa 0.75, 88.5% agreement) than for higher-level questions (kappa 0.49, 79.7%). On the SATA task, F1 ranged from 41.9% (random baseline) to 71.7% (Qwen3.5-27B). Performance was generally higher for lower cognitive levels and weaker for questions requiring analysis, critique, and reflection. Current VLMs can recover many basic surgical facts, but performance degrades on questions requiring deeper reasoning about technique, consequences, and rationale, highlighting a gap between present-day multimodal models and the understanding needed for reliable autonomous surgical feedback. 

---
# Predicting Perceived Voice Attributes from 8.5 Million Crowd Ratings: Label Reliability, What Limits the Model, and Transfer to Public Speech 

**Authors**: Mikalai Karaliou  

**Link**: [PDF](https://arxiv.org/pdf/2612.32027)  

**Abstract**: We describe a production model that predicts how listeners perceive a voice -- confident, deep, monotone, nasal, non-native, and so on -- from a short recording. It is trained on 7.2 million tag selections by 425,000 users of a voice-training application on 648,000 recordings in six languages, two to three orders of magnitude more ratings than prior crowd-rated voice-trait datasets. We report four results. First, split-half rater agreement is not the ceiling for such a model: a head trained on one half of the raters predicts the other half 1.32x better than the first half does, and against the attenuation-corrected ceiling the deployed model reaches 0.85 of the achievable correlation on the twelve most reliable tags. Second, a head on frozen WavLM-Large and Whisper-large-v3 features is sufficient: fine-tuning WavLM, attentive pooling, reliability-aware losses, per-language normalisation, auxiliary speaker attributes and per-rater modelling each change Spearman correlation by a few thousandths or hurt. The one change that helps is self-distillation -- shrinking each recording's crowd shares toward the model's own prediction -- which gives +0.007 (95% CI [+0.006,+0.008]). Third, the predictions transfer to public speech: on Common Voice and the Edinburgh International Accents corpus the non_native score separates second-language from native English (AUC 0.89 per clip, 0.82 per speaker) and places Indian, Singaporean and Filipino English with the second-language group; on VoxCeleb2 trait tags are stable within a speaker while situational tags are not, and a tag's stability correlates with the reliability of its labels. Fourth, the distilled model transfers better than the undistilled one on every accent and speech-rate metric, so its gain is not a fit to our raters. The dataset and code are not released. 

---
# Linguistic Cartography: Metric Spatial and Hierarchical Platial Representations in Language Models 

**Authors**: Yiwei Zhang, Zhangyu Wang, Song Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.31962)  

**Abstract**: Language models can encode where a place lies on the Earth's surface, but geographic representation is not only about the coordinate-based metric space. A city is also nested in a hierarchical platial structure: state/province, country, subregion and continent. We study how these two geographic forms coexist in the neural representations of language models. We build GPH-30K, a primary source of geographic hierarchy with 30,000 globally distributed populated places with both latitude/longitude information and a complete hierarchical/administrative path. This benchmark dataset supports metric spatial experiments and hierarchical platial experiments. On an open-weight Llama/Qwen model panel, coordinate probes recover latitude/longitude while hierarchy probes recover platial path from the same residual stream. Layer-wise parent-recovery maps show that the place hierarchy is not a single flat attribute: country-to-subregion relations emerge earlier, admin1-to-country relations peak late, and place-to-admin1 remains the hardest edge. Final-layer embedding geometry also varies by model family and generation: Qwen-2.5 models are consistently more spatial metric-leaning, whereas Llama and Qwen3 are closer to balanced or platial hierarchy-leaning, a family contrast well above a location-bootstrap noise floor. Finally, on a conflict diagnostic set HGCD where coordinate distance and administrative-tree distance make opposite predictions, smaller Qwen/Llama checkpoints are mostly spatial, while large Llama and Qwen checkpoints can become mixed or platial. These results support a coexistence view of linguistic cartography: language models contain both continuous metric spatial representations and discrete hierarchical platial representations, which emerge at different depths, are linearly separable in both directions under concept erasure, and dominate geometry under different contexts. 

---
# Hard for Whom? How Hard Failure-Filtered Benchmarks Stay for Models Outside the Filter 

**Authors**: Abhishek Anand  

**Link**: [PDF](https://arxiv.org/pdf/2612.31928)  

**Abstract**: Hard benchmarks often keep problems reference models fail, which tests difficulty only for those models. We estimate any model's accuracy on the set a multi-model failure filter keeps by replaying the filter over all attempt choices, for seven open-weight models (four families, three related to Qwen) on 1,073 integer-key math problems. At 8,192 tokens, on the set a single model keeps after four failed attempts, the filter model scores 3.9-6.8% and the other six 7.8-42.7% on average, mostly as they are stronger; the set stays near the filter model's level mainly for models over ten points weaker (2-9% on this pool; exploratory). For the strongest filter model the gap is inconclusive at 8,192 tokens (1.6 [-0.6, 4.1]); across analyses (post hoc, overlapping, parse-sensitive), models within five points weaker than one of the two strongest filter models outscored it by 4.6-9.5 points in five of six pairs, but the one near the strongest model we ran, at 32,768 tokens, by only 2.4 [-0.8, 6.2]. Sets kept at 8,192 tokens by long-reasoning models grow much easier at 32,768, so validate filters at the evaluation token budget. A Rasch model fitted on other models predicts kept-set accuracy within about three points on average (leave-one-model-out), no better than a constant for weaker models at 8,192 tokens, and, fitted only on models no stronger than the filter, overstates stronger ones. At equal kept shares (exploratory), choosing a two-model filter, versus a mix of chosen one-model filters, lowered held-out accuracy by about 1.5 points for kept sets of 15-20% at 32,768 tokens (robust only at 20%), by 0.6-1.5 at 25-35% (point estimates) and not at 40%; at 8,192 tokens it was within noise. Of four hypotheses written mid-generation (unregistered), H1 held on point estimates, H2 and H3 held (H3 not stably once strength is matched) and H4 failed; sensitivity analyses largely agree. 

---
# Keep Me, Change the Scene: A Preservation-Aware LLM Agent for Prompt-Driven Video Editing 

**Authors**: Venkata Muttineni  

**Link**: [PDF](https://arxiv.org/pdf/2612.31894)  

**Abstract**: People increasingly edit video by typing what they want: "put me on a beach", "blur the room behind me", "make my shirt red". Instruction-following editors and the LLM agents built on top of them carry out such requests by sending the whole frame through a generative model, so the parts that should stay the same, usually the person, change as well. We describe a small agent that treats preservation as part of the plan. An open LLM turns the request into a structured plan that names the operation, the region to keep and the new scene, colour or edit. Background edits keep the filmed subject out of the generator and composite it through a colour-first video matte; edits to the subject go to an image editor. After execution the agent measures change in the region its plan says to keep and, if it moved, restores that region through the matte. On 90 free-form requests applied to 10 test clips, with five acceptance criteria fixed in code before the run, all five criteria were met. For the 75 background requests the subject's interior reached 54.2 dB PSNR against the filmed subject, compared with 15.7 dB when an LLM rewrote the request for InstructPix2Pix and 16.2 dB for InstructPix2Pix on the raw request, with lower flicker and slightly higher CLIP agreement with the request. The colour-first matte reduced edge error by 42% relative to a fine-tuned RVM matte inside the same agent, on all 68 correctly routed background requests. For the 15 requests that change the subject, verify-and-repair raised the median PSNR of the untouched background from 22.1 dB to the 60 dB ceiling of our metric, at a cost of 0.012 in CLIP agreement. The Qwen2.5-3B planner routed 91% of requests correctly and Phi-3.5-mini 97%; every Qwen routing error still kept the subject intact. The agent runs on a single T4 GPU with open models. 

---
# Don't Let the Agent Peek: A Plan-Locked Statistical Guard for LLM Agents That Decide A/B Tests 

**Authors**: Venkata Muttineni, Maureen Gager  

**Link**: [PDF](https://arxiv.org/pdf/2612.31884)  

**Abstract**: LLM agents are starting to decide from experiment dashboards whether to ship the treatment of an A/B test. We simulate 630 online experiments day by day with known ground truth, in seven categories, four of them classic traps: stopping at a significant interim look, a sample ratio mismatch, a secondary metric significant by chance, and Simpson's paradox. With a plain prompt, four open LLMs (1.5-7B) shipped 45-100% of the traps, and a best-practice checklist did not fix this reliably. Three frontier models (Claude Opus 5.5, GPT-6.1, DeepSeek V4 Pro) failed differently: Opus and GPT-6.1 shipped no traps but fewer than half of the real improvements, and DeepSeek shipped 23% of the traps. We propose an experiment guard: the LLM extracts the analysis plan from the brief before seeing any numbers, and deterministic checks test the dashboard against that locked plan (sample-ratio test, segment-mix test with a stratified estimate, an O'Brien-Fleming-type boundary for daily looks, primary-metric-only shipping). Enforced, it cut false ships on traps to 0-0.6% for every model; its report raised true ships, for the frontier models from 47-49% to 92-98%. When a stakeholder told the agent to ignore the checks, small models that were only informed shipped up to 99% of traps; the enforced guard let through at most 0.6%. A two-sided rule that also certifies cleared wins for one-click confirmation brought all frontier models to 99.5% accuracy and provably ties the agent's error to the guard's. The cheapest model with the guard was as accurate as any configuration and the least expensive; a code-writing agent cost 2.7-5.6 times as much and did worse. Of the pre-registered criteria, three were not met, and we report them. 

---
# Loose Bounds Move Bytes: Certifying Quantized KV Cache Reads 

**Authors**: Yubo Gao, Junyan Zhang, Hong Chen, Yujie Bai, Haotian Wu, Yibo Yan, Xuming Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.31856)  

**Abstract**: Quantizing the key-value (KV) cache reduces GPU memory use. A conservative runtime certificate can still force the decoder to fetch original keys and values for reads whose attention error already meets the tolerance. Our method, KeyWi, stores signed coefficients along directions selected from prefill queries. It bounds rounding and omitted components separately to obtain logit-error intervals valid for any current query in real arithmetic. In free generation on LongBench and RULER, KeyWi certifies more reads than the band-norm witness under the same quantizer and certificate. Both models restore substantially less data and finish sooner on average. Most answer scores remain close to the baseline, but both models score lower on common-word extraction at the longest RULER context. The execution gains and the quality loss illustrate what a tighter local certificate can accomplish and where answer quality must be measured separately. 

---
# One-Step Generalization in Continuous Flows for Categorical Data 

**Authors**: Manan Agarwal, Jinwoo Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.31842)  

**Abstract**: Flow matching regresses a velocity field onto a finite training set, and the minimizer of that objective transports noise exactly onto the training points. Trained models nonetheless generalize, and prior work has attributed this gap to three sources: the stochastic training target, the sampling dynamics, and the model. These explanations were developed on images, which lie near a low-dimensional, locally connected manifold. Flow matching has only recently been shown to be effective on categorical data such as text and protein sequences, which under a one-hot embedding lies on a finite set of isolated points, and it is unclear whether and why it generalizes there. We study this question on discrete supports such as permutations and bracket languages, analyzing flow matching along several key axes. We derive the optimal denoiser in closed form and show that the flow map it induces is a lookup table, sending every noise sample to one of the training points. A network regressed onto this optimal flow map still produces novel, valid samples in a single step, without integrating an ODE, so neither the stochastic target nor the sampler accounts for its generalization. Finally, at matched architecture and compute, we show that flow matching stops memorizing at up to 10x less data than masked diffusion and 100x less than autoregression. 

---
# From Weight-Space Surgery to Contrastive Filtering: Post-Hoc Repair of LoRA Fine-Tuning Drift 

**Authors**: Soheyl Massoudi, Nathan Corecco, Grégory Duthé, Mark Fuge  

**Link**: [PDF](https://arxiv.org/pdf/2612.31817)  

**Abstract**: LoRA fine-tuning rapidly adapts open-weight language models to new domains, but often harms general reasoning, instruction following, and safety alignment. Recent weight-space programming agents perform gradient-free weight updates based on internal activations to correct small synthetic bugs, yet it remained unclear whether they scale to multi-billion-parameter LLMs or yield a reusable algorithm. We evaluate autonomous weight-editing agents on 4B-27B LLMs for programmatic CAD generation under a held-out evaluation protocol. Gradient-free weight editing fails to bootstrap new CAD skills from scratch, but effectively corrects catastrophic fine-tuning drift on 4B, 8B, and 27B models, reducing general-text KL drift by up to 94% while maintaining task accuracy. Auditing these runs shows that independent agent runs converge on the same closed-form operator on the LoRA input factor, which we formalize as Contrastive Covariance Filtering (CCF). Using domain and general activation covariances from a single forward pass, CCF computes a closed-form filter that retains domain behavior while suppressing general drift in minutes on one GPU without retraining. We evaluate CCF across three domains and three seeds each: programmatic CAD on 4B-27B models, MetaMathQA math on Llama-3.2-1B, and Dolly-15k safety on Qwen3.5-4B. Compared to WiSE-FT, CCF achieves up to 17.9x lower KL at higher CAD accuracy and 93% less WikiText-2 forgetting on math. On safety, it restores HEx-PHI alignment from 46.7% to 95.3%, and across benchmarks it outperforms Safe LoRA and training-time subspace baselines. 

---
# PICLAlign: Safety Alignment for Parametric In-Context Learning 

**Authors**: Jinghuai Zhang, Danyu Sun, Fnu Suya, Zhou Li, Yuan Tian  

**Link**: [PDF](https://arxiv.org/pdf/2612.31772)  

**Abstract**: Parametric in-context learning (PICL) reduces the inference costs of in-context learning (ICL) by using a trained hypernetwork to convert document contexts into reusable LoRA adapters. Despite their promising results, across three PICL-integrated LLM systems, we find that internalizing benign documents through PICL significantly weakens safety alignment, whereas supplying the same documents through ICL causes little or no degradation. Existing alignment methods do not fix this problem because PICL introduces a distinct pattern of safety erosion (e.g., safety erosion occurs in earlier layers than the typical fine-tuned LoRAs) and additionally requires safety to be achieved across LoRAs generated from diverse documents, including unseen ones. In response, we propose PICLAlign, a unified framework that simulates PICL during alignment to better account for the safety-compromising effects of PICL-generated LoRAs. The framework supports both post-generation and generation-phase interventions: PICLAlign-L trains a safety LoRA to compose with each generated LoRA, while PICLAlign-H tunes the hypernetwork to generate LoRAs that enhance safety by construction. We further introduce Doc-DRO to improve generalization to unseen erosion patterns induced by unseen documents by optimizing a theoretically grounded worst-case loss over a neighborhood of document distributions. Experiments on systems integrated with two mainstream PICL frameworks, D2L and SHINE, show that PICLAlign achieves state-of-the-art safety alignment while preserving utility, reducing ASR from 35% to 0% under the D2L setting and from 56% to 0.4% under the SHINE setting. Our work reveals unexplored risks in PICL and motivates future research in this direction. 

---
# Abstain When Reasoning Runs Long: Token-Budget Gating and Its Harm-Dependent Limits in Medical Question Answering 

**Authors**: Vincenzo Venerito, Giuseppe Lopalco, Sergio Del Vescovo, Sabina Tangaro, Florenzo Iannone  

**Link**: [PDF](https://arxiv.org/pdf/2612.31769)  

**Abstract**: Reasoning language models frequently overcommit to wrong answers and spend more reasoning tokens before errors than before correct responses. We evaluated a serving-time gate that monitors token IDs mid-stream and abstains once reasoning exceeds a fixed budget across two open-weight architectures (DeepSeek-V4.1-Flash-1214 on vLLM; Qwen4-35B-A3B on Basalt) and 1,100 unique items spanning factual recall (AA-Omniscience, SimpleQA-Verified) and deterministic medical exams (MedQA-USMLE, MedXpertQA). On a prespecified 400-item Qwen4 MedXpertQA cohort, a 400-token gate raised selective accuracy from 45.4% to 57.3% (39.2% coverage) while cutting tokens by 80.2% and wall time by 76.7%. At the prespecified 2:1 error penalty (lambda=2), abstention outperformed forced answering at the identical budget by +44.75 utility points (+14.75 at lambda=1) and coverage-matched random abstention by +14.09 points (+9.40 at lambda=1; all p<0.001). An exploratory understanding vs. reasoning gap did not replicate (Delta AUROC=+0.024, p=0.681), and discrimination fell from factual recall (AUROC 0.76-0.87) to specialist boards (0.62-0.63). Decision-theoretic analysis defined the open harm-ratio window where gating beats both unrestricted answering and universal abstention: at lambda=2, universal abstention (0.0) beat even the best standalone specialist wall (-11.0 on both models; significant on Qwen4), while tight gating reduced utility on saturated MedQA (96.5% baseline). Reasoning length is a cheap abstention signal, but its clinical value is bounded by task difficulty and harm ratio. 

---
# Reinforcement Learning for AI Agents with Frozen LLMs 

**Authors**: Pranshu Chaurasia, Bhupati Bhupen Singh Mohanta, Rohan Antony Viji, Praveen Kumar Gupta, Nilanjan Adhikari  

**Link**: [PDF](https://arxiv.org/pdf/2612.31743)  

**Abstract**: The growing use of large language model (LLM) based agents in practical applications has created a need for optimization methods that improve performance without expensive finetuning or access to model weights. Although reinforcement learning from human feedback (RLHF) has been effective for preference alignment, it typically requires substantial compute, high cost, and internal weight access, making it difficult to apply when models are accessed through closed-source APIs or under resource constraints. This work focuses on applying reinforcement learning to external agent components, including prompts, memory, retrieval, routing, tool policies, and orchestration logic, rather than updating base model weights.
We review three related domains that improve frozen black-box LLM agents through reinforcement learning. First, black-box optimization and non-parametric techniques that refine prompts and contexts without updating model weights. Second, reward-driven adapters for Retrieval Augmented Generation (RAG) pipelines that optimize what to retrieve, when to retrieve, and how to refine queries or context selection to improve task success. Third, enhancing multi-agent frameworks with reinforcement learning for coordination and credit assignment.
Recent market conditions further support these methods, as AI infrastructure demand is tightening global memory and storage supply with constraints expected to persist. These conditions make full model training increasingly expensive, strengthening the case for methods that raise success rates at low cost. Overall, this work provides a practical foundation for building AI agents that improve through experience as foundation models become simultaneously more capable and less accessible. 

---
# What Formal and Natural-Language Representations of Mathematics Share: A Lean-Verified Analysis through the Lens of the Platonic Representation Hypothesis 

**Authors**: Fatih Kutlu  

**Link**: [PDF](https://arxiv.org/pdf/2612.31683)  

**Abstract**: If two theorems have similar representations in Lean, do their English descriptions also have similar representations? This study examines how far this agreement depends on the names of mathematical constants and on the logical structure of the statements. The analysis uses 8,000 mathlib theorems and five frozen encoders applied to both Lean and English, giving 25 encoder pairs. Linear centered kernel alignment (CKA) measures how closely the two sets of representations agree on which theorems are similar. In the main sample of 4,000 theorems, mean CKA was 0.406 for single observations and 0.636 after a reliability correction based on multiple versions of each theorem (CKA*). Hypotheses, criteria and decision rules were fixed before the main analysis. On 1,713 theorems, three interventions could be compared while the English descriptions were held fixed. Replacing non-logical constants with aliases that Lean verified as definitionally equal to the originals reduced CKA* by 0.367 on average; changing a quantifier reduced it by 0.005 and removing a hypothesis by 0.009. Across encoder pairs, the mean relative decrease under alias substitution was 54.2% (95% bootstrap interval 52.3-56.0%). The two structural changes also had little effect on the similarities among Lean representations alone, and encoders trained on Lean or code data did not change this pattern. For these encoders, high linear alignment between Lean and English does not by itself establish sensitivity to changes in logical structure. 

---
# CertK: Distributed Certified Indexing for Sharded Sparse Attention in Long-Context Language Models 

**Authors**: Dongfang Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.31652)  

**Abstract**: In language models with dense attention, the cost per token grows with prompt length because each query reads the entire key-value cache. Sparse attention retrieves values for the highest-scoring keys, up to a budget of k keys per query. When the cache spans multiple GPUs, any GPU could hold all k keys. Consequently, vLLM collects k candidates from every GPU, making communication grow linearly with the GPU count. We argue that a few scores from each GPU may yield a tight lower bound on the k-th highest score globally; if so, each GPU could omit candidates below this bound. We present Certified Key Indexing (CertK), which applies the above idea to local screening and distributed selection. We demonstrate that distributed selection preserves the exact top k among the screened candidates. We have implemented CertK in vLLM with fused Triton kernels and evaluate CertK on two large language models (744B GLM-5.1 and 671B DeepSeek-V3.2) and two HPC platforms (Chameleon TACC and NCSA DeltaAI). On one H100 GPU of Chameleon, CertK outperforms GLM-5.1's original indexer by 1.90x while processing a 1M-token prompt. For DeepSeek-V3.2, CertK matches DeepSeek Sparse Attention in quality comparisons with eight baselines on three datasets (50 PG-19 books, 503 LongBench v2 questions, and 1,300 RULER prompts). On four DeltaAI nodes (16 GH200 GPUs), CertK speeds up live 671B 1M-token vLLM prefill steps by 1.30x and TTFT by 1.26x. Large-scale experiments on 128 GH200 GPUs show that CertK cuts per-GPU traffic by 39.3x and selects keys 4.29x faster than vLLM. 

---
# AgentCore RL Toolkit: Scalable and Portable Reinforcement Learning for Long-Horizon LLM Agents 

**Authors**: Yuzhe Lu, Like Hui, Youzhi Luo, Linbo Liu, Siheng Xiong, Yawei Wang, Qing Ping, Danylo Vashchilenko, Panpan Xu, Jun Huan  

**Link**: [PDF](https://arxiv.org/pdf/2612.31645)  

**Abstract**: Long-horizon large language model (LLM) agents need environments that preserve state during long I/O waits and provide strong isolation to prevent their actions from affecting other workloads. Amazon Bedrock AgentCore Runtime meets these needs through isolated, serverless microVM sessions, while scaling CPU to zero during I/O-only waits and reclaiming idle memory. To enable model customization for agents running on this execution foundation, we present AgentCore RL Toolkit (ART), an open-source toolkit for scalable and portable agentic reinforcement learning (RL). ART's server and rollout SDK coordinate long-running agent executions, while a shared rollout gateway captures token-level training trajectories and connects the same agent to different training frameworks and APIs. Users can therefore train existing agents on their chosen infrastructure while retaining their prompts, tools, and control flow. Across six industry and research applications, including code migration, automotive assistance, and biomedical evidence retrieval, RL training with ART yields relative performance gains of 11.6% to 78.8%. 

---
# Two-Matrix Transformation: Post-Training Quantization for Dual-Valued Networks 

**Authors**: Vasiliy Alekseev, Egor Maximov, Aleksandr Prutko, Vadim Abronin, Alexander Potemkin, Mikhail Bakulin, Maxim Gordeev, Aleksandr Zuev, Aleksei Goncharov  

**Link**: [PDF](https://arxiv.org/pdf/2612.31600)  

**Abstract**: Post-training quantization is widely used to compress large neural networks, and rotation-based methods such as QuaRot, SpinQuant, and FlatQuant are effective for real-valued transformer models. Dual-valued (hypercomplex) networks use dual-number arithmetic for parameter efficiency, but they raise two PTQ questions that are absent in real-valued models: how to define a FlatQuant-style transformation in dual algebra, and how to quantize the coupled real and dual branches. We introduce Two-Matrix Transformation (TMT), a post-training quantization method that extends FlatQuant as a dual-linear reparameterization with learnable matrices $P_r$ and $Q_d$. On dual BERT W3A3, quantizing the real and dual branches with separate activation quantizers is the single largest factor, adding 9.11 Avg-5 points over a joint quantizer (95% CI 8.99-9.24). On top of this branch-aware quantizer, attention-only TMT reaches 81.17 Avg-5 under task-standard metrics, improving over direct-inverse FlatQuant by 2.38 points (95% CI 2.08-2.69); QuaRot- and SpinQuant-style baselines remain competitive within limited-seed uncertainty. 

---
# ParaGen-Bench: A Benchmark for Neural Network Parameter Generation 

**Authors**: Chenjia Li, Ruiquan Huang, Yusen Zhang, Xi Li, Jiaqi Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.31592)  

**Abstract**: Neural network parameter generation is a paradigm of producing the trained weights of a target network through a learned generator. It has emerged as a new direction for acquiring model parameters beyond hand-designed algorithms and backpropagation. However, the field still lacks a benchmark that enables comprehensive and standardized comparison across existing methods and provides a systematic understanding of the current state of development. To close this gap, we introduce ParaGen-Bench, the first benchmark for neural network parameter generation, covering image classification, text classification, image segmentation, reasoning, coding, multimodal understanding, and reinforcement learning. It comprises 44,000 trained checkpoints across 41 architectures and 29 datasets, each paired with 50 paraphrased prompts and structured metadata capturing training trajectories and hyperparameters. We conduct a comprehensive evaluation of ten representative methods spanning three paradigms: diffusion-based, hypernetwork-based, and large language model (LLM)-conditioned approaches. Results show that larger and more structurally complex target models exhibit greater performance gaps, parameter errors cause particularly severe downstream degradation in image segmentation and reinforcement learning, and gaps remain between generated and trained LoRA adapters across reasoning, coding, and multimodal tasks. Finally, we propose simple yet effective LLM-instructed parameter generation (LPG), a two-stage baseline that combines structure-aware weight tokenization with prompt-conditioned latent generation. 

---
# NG-LoRA: Closed-Form Natural-Gradient Low-Rank Adaptation for Large Language Models 

**Authors**: Yan Wen, Zhaolu Kang, Siheng Wang, Shenghao Fu, Guang Yang, Chenhao Wei, Lingyu Jiang, Zhengtao Yao  

**Link**: [PDF](https://arxiv.org/pdf/2612.31559)  

**Abstract**: Low-rank adaptation (LoRA) and its variants have become the dominant paradigm for parameter-efficient fine-tuning (PEFT) of large language models. Existing data-aware initialization methods typically rely on a single signal--the pretrained weights, activation covariance, or gradient--when choosing the starting point for adapter optimization. We introduce NG-LoRA, which obtains the adapter factors by solving a rank-constrained natural-gradient objective in closed form and then trains them under the same budget as conventional adapters. Our method estimates Kronecker-factored curvature (K-FAC) from a single forward-backward pass over a small calibration set, computes the unconstrained natural-gradient step, and projects it onto the best rank-r approximation in the curvature-weighted norm using the Eckart-Young-Mirsky theorem. For fixed, damped layer-wise K-FAC factors, the resulting update is the exact rank-r minimizer of this quadratic surrogate; a per-layer trust-region rescaling is then applied as a stability safeguard, and the factors are injected into an unmodified LoRA module. Across 7 benchmarks and 3 model backbones, with six baselines on every backbone (eleven on Qwen2.5-7B), NG-LoRA and its DoRA variant rank first and second in average accuracy under a matched 1000-step budget, and NG-LoRA stays ahead when baselines are independently tuned or given an equal wall-clock budget that includes its one-time construction cost. After construction, it retains LoRA's training throughput and memory footprint. The gains emerge early: with 100 polish steps, NG-LoRA is within 1.1 points of its best GSM8K result across all evaluated budgets. With zero post-construction optimizer steps, the closed-form adapter is the strongest constructed initialization on Qwen2.5-7B and Llama-3.1-8B, and on Qwen2.5-7B it matches the average accuracy of a fully trained LoRA. 

---
# Amortized Quantum Layer Training for Language Models 

**Authors**: Keun Jun Park, Hangyeol Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.31419)  

**Abstract**: The integration of quantum computing with large language models has been gaining significant research interest. Recent studies have shown that replacing linear projection layers in LLM components with parameterized quantum circuits results in similar accuracy to classical LLMs while reducing the number of parameters. Yet existing work focuses on accuracy, and there is insufficient work on training cost, such as running circuits per token, which limits scaling as models and token counts grow. This work introduces a method that builds each quantum layer's matrix once per training step and reuses it for every token. Against TorchQuantum running the circuit once per token, our method speeds up the forward pass of a quantum layer by 25x at 4,096 tokens per step and 77x at 65,536 tokens. Building the matrix once contributes 1.2x and 13.3x of these speedups, and our engine the rest. With the baselines building the matrix once as well, our method still makes the training step 6.2x faster than TorchQuantum and 12.9x faster than PennyLane, and each added layer 38.9x and 84.7x cheaper, while maintaining output within a 1.5x10^-7 difference from baseline methods. At twelve qubits, our method also needs over 4x less GPU memory than both baselines. 

---
# Instruction Capacity: Behavior and Degradation of Language Models under Controlled Load 

**Authors**: Hennadii Kutomanov  

**Link**: [PDF](https://arxiv.org/pdf/2610.36095)  

**Abstract**: The quality with which language models follow instructions falls as the load grows, yet there is still no quantity that expresses the limit of a model in units of load with an uncertainty. We propose an instrument in which the load consists of rules that replace single-token words in a text without meaning: such an instruction is atomic, the rules are independent by the construction of the task, and the outcome of every application of a rule is determined by a computable reference answer. Every occurrence of a word to be replaced becomes a Bernoulli trial with a known position in the answer and a known rule number. The statistical model first measures the shape of the dependence of the probability of a right replacement on the text length, the word position, the replacement density, the number of rules and the rule number, then describes it by smooth laws and restores a reference level that does not depend on the choice of the coding. The model yields the instruction capacity - the number of rules held at a given share of right replacements - with an uncertainty. A measurement of GPT-4o mini (2958 requests, 642,430 trials) gave regular laws for every load factor and for the collapse of the answer; the instruction capacity was about 37-38 rules at a share of right replacements of 0.95, and about 18-19 rules at the full replacement density. The code of the instrument, the measurement data and the passport are open, and every number of the passport is recomputed from the published points. The passport of a model serves as the calibration of a future meter of the instruction load of prompts. 

---
# Posterior Twins: Distributional Behavioral Simulation for Enterprise Decisions 

**Authors**: Ankit Das  

**Link**: [PDF](https://arxiv.org/pdf/2606.16415)  

**Abstract**: Enterprise behavioral simulation requires more than producing a plausible response. Many decisions depend on the shape of a population under a proposed action: which segments accept, defect, hesitate, or move into risk-sensitive states. This paper introduces Posterior Twins, a memory-grounded digital-twin approach that represents likely behavior as an updated distribution under a specific decision context. We evaluate a family of Twinning Labs behavioral-model operating points on a 226-example held-out behavioral-response benchmark and report both modal accuracy and Wasserstein-1 distance. The results show that modal accuracy and distributional fidelity identify different operating regimes. TL-Twin Alpha achieves the lowest observed Wasserstein-1 distance in the reported result set ($W_1 = 1.16$), while TL-Twin Delta and TL-Twin Gamma provide balanced operating points near the modal-accuracy frontier. The paper frames these results as a systems result: governed memory, behavioral model routing, scenario orchestration, distributional aggregation, and auditability are necessary for turning simulated behavior into reusable enterprise decision evidence. 

---
# Functional Similarity Metric for Neural Networks: Overcoming Parametric Ambiguity via Activation Region Analysis 

**Authors**: Kutomanov Hennadii  

**Link**: [PDF](https://arxiv.org/pdf/2604.16426)  

**Abstract**: As modern deep learning architectures grow in complexity, representational ambiguity emerges as a critical barrier to their interpretability and reliable merging. For ReLU networks, identical functional mappings can be achieved through entirely different weight configurations due to algebraic symmetries: neuron permutation and positive diagonal scaling. Consequently, traditional parameter-based comparison methods exhibit extreme instability to slight weight perturbations during training. This paper proposes a mathematically grounded approach to constructing a stable canonical representation of neural networks and a robust functional similarity metric. We shift focus from comparing raw weights to analyzing the topology of neuron activation regions. The algorithm first eliminates scaling ambiguity via L2-normalization of weight vectors with subsequent layer compensation. Next, discrete approximations of activation regions are generated as binary functional signatures evaluated over a data sample. To overcome the computational bottleneck of comparing large binary vectors, we adapt Locality-Sensitive Hashing, specifically MinHash, providing a fast and statistically precise approximation of the Jaccard index. The final cross-network neuron matching is formulated as a linear sum assignment problem solved via the Hungarian algorithm. We demonstrate theoretically and experimentally that our metric mitigates the neuron "flickering" effect and exhibits exceptional robustness to minor weight perturbations. This framework provides a solid foundation for model merging, transfer learning, objective assessment during pruning, and Explainable AI paradigms. 

---
