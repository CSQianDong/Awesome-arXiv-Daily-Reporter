# RSIBench: Can AI Agents Improve Their Own Harnesses? 

**Authors**: Yuxuan Zhang, Haoxiang Cao, Weicheng Gu, Weichu Xie, Hao Zhang, Yiwen Xie, Zhishang Xiang, Junwen Miao, Dingjie Song, Zining Huang, Liya Zhu, Jiarong Liang, Cong Wei, Rui-Jie Zhu, Ruoxi Ning, Haohang Huang, Xuan Lu, Wenlong Deng, Jingzhe Ding, Yifu Luo, Zehao Jin, Zelin Zhao, Hao Yu, Shukai Liu, Siwei Wu, Zhiheng Lyu, Jiajun Shi, Yu Wang, Yueyang Wang, Yuxuan Wu, Jingyuan Zhang, Han Zhou, Penghui Du, Xingwei Qu, Haodong Duan, Ziyang Wu, Cheng Luo, Jun Feng, Yuyu Zhang, Mohan Zhang, Xiaoyu Shen, Yaxin Du, Chengyi Yang, Zhiling Yan, Yuwen Li, Haotian Luo, Xian Wu, Jiajun Wu, Shaoyong Li, Yipeng Zhu, Zhengkang Guo, Tuney Zheng, Jian Yang, Yuhao Wu, Chenghua Lin, Ge Zhang, Dongfu Jiang, Ping Nie, Rui Meng, Wenhu Chen, Shen Yan, Kelsey R. Allen  

**Link**: [PDF](https://arxiv.org/pdf/2612.41450)  

**Abstract**: Recursive self-improvement (RSI) rests on a simple loop: an AI system improves itself, and each updated version repeats the process. As agent harnesses increasingly shape how language models use context, tools, and feedback, evolving those harnesses offers a plausible near-term way to realize this loop. But can today's agents improve their own harnesses? Do these gains generalize to unseen tasks? Which harness changes help? To answer these questions, we introduce RSIBench, a benchmark that tests whether agents can improve their own harnesses. At each round, an agent uses task trajectories to revise its open-source Pi harness, while the model weights remain fixed. If a harness revision improves performance on training tasks, it replaces the current harness. The agent then uses the revised harness to solve tasks and propose the next revision. Unlike most prior work, we evaluate the final harness on held-out tasks. We evaluate seven models on 100 tasks across Terminal, Environment Learning, Software Engineering, and Science. We define RSI lift as the final harness's held-out score minus the initial harness's held-out score. Claude Opus 5 achieves an RSI lift of +8.33 percentage points (pp) across all held-out tasks. However, for GPT-5.5, the overall gain is small (+0.55 pp) and uneven: it improves on Science training tasks but loses 8.33 pp on held-out tasks, and cross-domain transfer varies across source-target pairs, underscoring the importance of evaluating RSI on held-out tasks. Overall, RSIBench provides an empirical testbed for a concrete step toward RSI: whether a model can revise its own harness under an inherited loop and generalize those gains to unseen tasks. Code and data are available on the project page: this https URL 

---
# Auditing LLM-as-a-Judge Biases in Decision Models 

**Authors**: Wanqiong Deng, Zixiang Xu, Yue Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.41429)  

**Abstract**: Recent decision models, or System One models, are LLMs trained to judge, which return each option's probability directly. Systems act when a probability crosses a threshold, so a cue that moves it changes the outcome. Generative LLM judges favor an answer for its position, a majority, an authority, or self-authorship; decision models are trained from such LLMs, their backbones. Do they carry these biases, and how does training change them? We audit 20 decision models for seven biases, comparing 19 open-weight models with their backbones. For six, we read an option's probability before and after one detail changes; for backbone preference, models judge blind pairs from their backbone and an unrelated model. Tests, requests, and judgments are available as DECIBEL. Overall, decision models favor the first open-ended answer, follow authority statements, and prefer their backbone's answers; on financial questions, an authority backing the wrong option lowers accuracy from 79% to 53%. Training shrinks every cue's effect, with open-ended answer order and authority keeping the largest share; the more a backbone prefers its own answers, the more its models do. Models from one backbone vary widely, so each needs its own audit, especially for answer order and authority, before its probabilities drive decisions. 

---
# At the Edge of Medical Understanding: Benchmark for Prediction and Insight Generation on Anomalous Cases 

**Authors**: Mika Littor, Aakanksha Naik, Eric Horvitz, Tom Hope  

**Link**: [PDF](https://arxiv.org/pdf/2612.41423)  

**Abstract**: Every year, physicians publish thousands of case reports documenting clinical anomalies that extend current understandings of disease, diagnosis, and therapy. These community-curated signals about atypical patients could be used to improve AI systems' ability to detect unusual cases, anticipate severe outcomes, and generate insights. We build EdgeCase-EHR, a knowledge base of case reports reformulated into realistic single-hospitalization electronic health record notes linked to outcomes and authors' insights. Because retrospective reports mix visits and hindsight, we develop Case2EHR, a pipeline with verified corrections to limit temporal leakage and misattribution. We introduce insight generation, a single-case discovery task testing whether LLMs, given only one hospital record and no cues, identify what is unusual and state implications, hypotheses, and research questions. We evaluate 15 LLMs on admission-time outcome prediction and insight generation using post-cutoff reports. GPT-6.3 Astra reaches only 16.7-20.4% precision on sepsis and acute organ failure, and models miss most authors' insights, especially on mechanisms and research questions. Fine-tuning open LLMs improves prediction and beats zero-shot prompting on acute organ failure. We hope our work will help turn reported anomalies into a continually updated library for training and evaluating AI at the edge of medical understanding. 

---
# DemenCare: Caregiver-Centric Metrics and Pilot Evaluation for Informal Dementia Caregiver Support 

**Authors**: Tyler Morris, Carter Whitworth, Jennifer Martindale-Adams, Linda O. Nichols, Sharon Bowland, Yunhe Feng, Xiaopeng Zhao, Wenjun Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.41344)  

**Abstract**: Informal caregivers of persons with Alzheimer's disease and related dementias often need timely, practical, and emotionally supportive guidance, yet existing large language model (LLM) evaluations for healthcare primarily emphasize clinical correctness, retrieval faithfulness, or general text quality. These criteria are necessary but insufficient for dementia caregiver support, where a response may be factually accurate while still being too abstract, emotionally insensitive, difficult to understand, or unrealistic for home-based care. We introduce DemenCare, a caregiver-centric evaluation framework with pilot human evaluation for assessing LLM-generated educational support for informal dementia caregivers. DemenCare defines ten metrics across five categories: safety, actionability, empathy, clarity, and grounding. We conduct two human rating studies comparing peer-written and LLM-generated answers to informal caregiver questions. The results show that AI-generated responses generally receive higher ratings than sampled peer-written responses on most dimensions. Additionally, we find that grounding alone does not guarantee stronger empathy, redirection, or crisis-sensitive support. In particular, retrieval-augmented generation (RAG) answers score higher than baseline LLM answers on reading level and are otherwise rated similarly, with no gain in empathy or redirection. DemenCare provides a literature-informed candidate metric set, an operational scoring rubric, and pilot evidence about its use for developing and auditing AI systems for informal dementia caregiver support, without implying readiness for autonomous clinical deployment. The present evaluation covers 45 answers spanning 25 unique caregiver questions and should be read as hypothesis-generating rather than as a comprehensive benchmark. 

---
# CADFlow: Evaluating Multimodal Agents on Productivity Tasks via Professional CAD Workflows 

**Authors**: Yuchi Wang, Xinyu Fang, Rongyao Fang, Tiancheng Gu, Weihao Yu, Xilin Wei, Yizhou Wang, Dayiheng Liu, Hongsheng Li, Shuai Bai  

**Link**: [PDF](https://arxiv.org/pdf/2612.41332)  

**Abstract**: Multimodal large language models are increasingly deployed as agents for professional work, making it essential to evaluate whether advances in their capabilities translate into reliable completion of workflows traditionally carried out by human experts. We study this question through computer-aided design (CAD), a representative productivity domain that demands visual-spatial reasoning and long-horizon tool use while providing explicit constraints for reliable evaluation. However, existing CAD benchmarks largely focus on simple parts and isolated operations, leaving complete professional workflows underexplored. We therefore introduce CADFlow, a benchmark of 130 professional CAD assignments spanning five domains, from mechanical design and architecture to circuit and PCB design. Each assignment pairs a detailed engineering brief with heterogeneous materials, such as drawings, specifications, and existing native CAD projects, requiring agents to coordinate interdependent operations in native CAD environments to deliver a coherent design. To evaluate these open-ended deliverables, we combine programmatic checks of explicit constraints with independent agent inspection, scoring functional correctness, engineering quality, and visual quality separately. Experiments across twelve frontier (M)LLMs show that even the strongest agent reaches only 71.93 out of 100, and most score below 50. While current models can often construct plausible basic geometry, they struggle to maintain coherence across long-horizon workflows and satisfy professional assembly and manufacturing requirements. 

---
# eCREAM-medCorpus-v1.1, a freely accessible dataset of 9.3 million clinical notes from emergency departments of five Italian hospitals 

**Authors**: Pietro Ferrazzi, Martina Calderaro, Pedro Gabriel Campana, Felice Catania, Lisa Fontana, David Frontini, Giulia Ghilardi, Tiziano Labruna, Alberto Lavelli, Giovanni Nattino, Fabiola Signorini, Manuela Speranza, Roberto Zanoli, Daniela Zatelli, Guido Bertolini, Bernardo Magnini  

**Link**: [PDF](https://arxiv.org/pdf/2612.41323)  

**Abstract**: While clinical notes serve as a backbone for several research fields, access to large-scale real-world clinical text remains limited by privacy, governance, and data-quality challenges. We present eCREAM-medCorpus-v1.1, a large-scale dataset of de-identified emergency department clinical notes collected from five Italia hospitals, composed by 9.3 million free-text clinical notes and 293.6 million words. The resource is released1 under a Creative Common Attribution licence (CC-BY 4.0), and it is intended to support clinical natural language processing, information extraction, language model adaptation and evaluation, and research on cross-institutional generalisation. We describe the data-generation, the de-identification procedures and validation, and the release format. 

---
# SocietyFold: Adaptive Multi-Scale Simulation with a Social World Model 

**Authors**: Yuqi Chen, Sixuan Li, Qinglin He, Xueai Li, Henry Hengyuan Zhao, Arden Sun, Sijie Hu, Zhan Lin, Yunfeng Cai, Bin Zhu, Zhiwu Chen, Ying Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.41259)  

**Abstract**: Must a large language model (LLM) reason about every individual to simulate a society accurately? We find that learning to predict individual actions can improve collective forecasts, yet accurate social simulation does not require reasoning about every individual. We introduce SocietyFold, which preserves individual interactions while adapting the scale of prediction. We train a unified social world model using Cross-Scale Social Reasoning (CSSR), a bottom-up approach that aggregates individual actions into group and population counts. During top-down inference, collective forecasts guide selective reasoning about who acts. We build TRACE-TREE from public social media records, linking 10,000 information cascades to a network of 22.1 million accounts. Joint fine-tuning outperforms single-scale training at all three scales. Under individual inference, our trained model, SocietyFold-4B, reduces mean absolute error (MAE) in next-generation share counts by 29.4% relative to the best zero-shot result among nine general-purpose LLMs. Across all 11 topics and five language groups, SocietyFold achieves lower prediction error than two efficient simulation baselines using the same model. By switching from individual to adaptive inference, we reduce MAE in final cascade size by 61% and token consumption by 93.4%. 

---
# Drift Is Easy, Parsing Is Hard: Diagnosing and Fixing Instruction Following Under Code-Switching 

**Authors**: Ramnath Kumar, Cho-Jui Hsieh  

**Link**: [PDF](https://arxiv.org/pdf/2612.41238)  

**Abstract**: Models that follow instructions in English often fail when a bilingual user mixes the same request with another language. A single score hides why. We present CS-IF, a benchmark of 5,977 conversations over ten language pairs, in which every code-switched (CS) conversation has an English twin with the same task and the same code-checked constraints. All 13 models we evaluate do worse under CS, by 24 to 56 percentage points. We split this loss into drift, replying in the wrong language, and parsing failure, missing a constraint whatever the reply language. Drift dominates for French, Spanish, and Russian, and it grows with English performance. Parsing failure dominates for the four Dravidian pairs in open-weight models, and native negation phrases cause part of it. Asking for English replies recovers at most 23% of the gap, whereas fine-tuning a model on its own verified answers to the English twins recovers 90 to 93% in three of four models and transfers to unseen language pairs. Data, verifiers, and code are available at this https URL. 

---
# Do LLM Reviewers Favor LLM-Rewritten Papers? Evidence from Neutral and Acceptance-Maximizing Rewrites 

**Authors**: Jie Ying  

**Link**: [PDF](https://arxiv.org/pdf/2612.41229)  

**Abstract**: LLMs increasingly help both write and review scientific papers. This overlap raises a fairness question: do LLM reviewers favor LLM-rewritten manuscripts over human-written versions of the same work? Such a preference could disadvantage authors who do not use LLMs, even when the science is unchanged. A deeper concern is whether the response persists when a rewrite goes beyond the source evidence. We introduce AIRBench, a matched benchmark built from 117 accepted papers whose arXiv sources predate ChatGPT and serve as human-written proxies. From each source manuscript (H), we independently generate two rewrites. The neutral rewrite (A) aims to improve clarity while preserving scientific content, as assessed by multiple LLMs without access to reviews or scores. The acceptance-maximizing rewrite (C) may alter results, invent experiments, or exaggerate claims. Five LLMs review each body-TeX version in a separate session, producing 1,755 reviews. Most Ratings tie. Relative to H, A and C attain tie-adjusted win rates of 53.4% and 55.9%; both directions persist when evaluation is restricted to reviewer models that did not participate in semantic auditing. Compared with A, C receives higher Contribution, lower Presentation, little pooled Soundness change, and a small but uncertain Rating increase. These patterns reveal reviewer-dependent sensitivity to neutral AI rewriting and a distinct scoring shift under acceptance maximization: higher Contribution without clearer Soundness separation. AI review should reward clearer writing while keeping scientific judgments tied to evidence. 

---
# Who Promised What? Role Binding in Three-Bit Messages 

**Authors**: Zhiyang Niu, Shirong Cai, Weinan Zhang, Shuhan Qi, Jiajia Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41211)  

**Abstract**: A summary can identify who confirmed a booking while leaving the reader unable to tell whether anyone declined. We study a writer that summarizes three suppliers' replies before seeing the reader's question. One supplier confirms, one makes a conditional offer and one declines. We change one reply so that a role repeats. In 176 of 180 simulated bookings, a learned three-bit code correctly identifies who holds the remaining role both before and after the change. The writer detects repetition with 92.2% balanced accuracy. When replies are ordered uniformly at random, even an optimal reader of a single message scores only 50%. We explain why the learned code erases this distinction and derive tight bounds on transmitting a warning of repetition. Keeping old answers to questions that have lost their unique answer leaves less room for the warning. Our encoder uses the texts to choose which answer to protect. In exploratory tests on regrouped Circa and SNLI examples, this improves accuracy on the remaining question by 8.3 and 6.9 percentage points over a control that raises the same alarms and revises the same inputs. 

---
# Evolving Agent Expertise from Conversational Feedback 

**Authors**: Changyue Wang, Runzhong Qiao, Qingyao Ai, Mo Yu, Blaze Chen, Weihang Su, Min Zhang, Yiqun Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41207)  

**Abstract**: Deployed Large Language Model (LLM) agents accumulate extensive interaction logs in which user feedback implicitly signals where and how the model should improve. Learning from such feedback is difficult because the signal is both weak and mixed. It is weak because it arrives as free-form text with no success oracle, and because each remark covers only a fragment of what a task requires, so a reusable lesson emerges only after many remarks are aggregated. It is mixed because a single remark may point to a flawed procedure, a missing fact, or a skill applied where it does not belong. Existing methods each maintain a single kind of store and therefore absorb only part of this signal. Memory systems retain facts but never distill them into procedures, while skill-evolution methods distill procedures but discard the facts and never learn when a skill should not be applied. To address this, we present SkillWeave, which learns from feedback logs alone, without a success oracle or parameter updates, by jointly evolving a skill library, an evidence-grounded knowledge base, and the applicability conditions of each skill. Logs are processed in batches. Each batch first extracts missing facts, then groups logs into task topics, and finally creates or revises one skill per topic together with the conditions that govern its use. On user-feedback benchmarks covering legal, academic, and open-domain tasks, SkillWeave outperforms up to eight memory and skill-evolution baselines across three backbone LLMs, and it stays competitive on long-document tasks. Code is available at this https URL . 

---
# Right Rows, Wrong Rule? Testing Text-to-SQL Filters by Recombining Observed Values 

**Authors**: Zhiyang Niu, Shirong Cai, Weinan Zhang, Shuhan Qi, Jiajia Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41206)  

**Abstract**: A text-to-SQL system can omit a condition from a question and still select exactly the right rows. Detecting the omission requires a record that violates just that condition. We study how a benchmark designer can supply such evidence before seeing any predictions. We form test rows by recombining values observed in each column. For filters that conjoin column intervals, we derive the minimum number of extra rows needed to certify agreement with a reference filter on all recombinations. If any combination qualifies, we need only test the interval boundaries left unchecked by the original table. Otherwise, every untested combination could be the only row a competing filter accepts. The first case covers most WikiSQL questions and requires a median of two additional rows. In this group, our tests expose 348 disagreements among WikiSQL-Transformer predictions that match both the answer and the selected rows. In 80 cases, the filter accepts every qualifying row and some extra rows. Even with the same numbers of positive and negative tests, random sampling would miss nearly nine in ten of these 80 errors on average. 

---
# Deslopper 

**Authors**: Siva Rajesh Kasa, Santhosh Kumar Kasa, Owais Makroo  

**Link**: [PDF](https://arxiv.org/pdf/2612.41139)  

**Abstract**: It has been widely observed that LLM-generated text, even when semantically equivalent to human writing, often exhibits an uncanny divergence from it. Such generated text could lead to a cognitive overload for an unfamiliar cold reader to decipher and appreciate the meaning (if any) in the generated text. Practitioners use the term \textit{\textbf{slop}} to loosely describe this distinct quality of AI-generated prose. While there are several commercial tools claiming to detect AI slop, given their black-box and non-interpretable nature, we argue and demonstrate that these tools can sometimes be unreliable in their detection. We argue that such detection attempts are fundamentally flawed as slop is not an intrinsic property of a text; rather, slop depends on the perceived mismatch between the passage and the conventions of its intended setting. E.g. same terminology such `load-bearing', `provenance', `gating', etc. that is often used in code reviews can appear out of place in a pure mathematics paper. Detecting and quantifying slop therefore requires an explicit reference corpus for the relevant domain and task to serve as a baseline. 

---
# Role-aware clinical question answering using Large Language Models in Intensive Care: Dataset Development and Experimental Evaluation 

**Authors**: Shweta Dayal, Ahmad Aghaebrahimian  

**Link**: [PDF](https://arxiv.org/pdf/2612.41123)  

**Abstract**: Background. Existing clinical question answering (QA) systems generally provide answers without considering the professional role of the user. In an intensive care unit (ICU), physicians, nurses, and medical students have different responsibilities. Therefore, the same clinical question may require a different answer for each role. Existing clinical QA datasets lack parallel role-specific answers, and previous studies using role prompting have reported mixed results. Methods. Questions were generated from 41 intensive care guidelines published under CC BY licences. Each question had three answers, one for a physician, one for an ICU nurse, and one for a medical student. Role definitions were based on CanMEDS, the ANA Scope of Practice, and GMC Outcomes for Graduates. A multistage filtering pipeline assessed faithfulness, comprehensiveness, professional scope, fluency, and role differentiation. The dataset was split by question into training (n=1,076), development (n=153), and test (n=308) sets. Qwen3-8B was fine-tuned using QLoRA. Six experimental conditions were evaluated on the same 286 test questions. Role separation was measured using a cross-target margin based on BERTScore F1, comparing each answer against its own and the other two references. Faithfulness was assessed in four conditions by checking individual claims against the source guideline. Statistical significance was assessed using paired Wilcoxon signed-rank tests, and confidence intervals were calculated using 10,000 paired bootstrap resamples. Results. ICU-RoleQA contains 1,537 questions and 4,611 role-specific reference answers. There was no role separation in the base model (margin 0.000; ranking accuracy 33.3%). Prompting increased the margin to 0.082 (95% CI: 0.080-0.085), while role boundary violations among nurse and student answers decreased from 35.8% to 9.4%. 

---
# Fine-Tuning Creates Confident Errors: Clarification Failure in Bengali - English Agricultural Question Answering 

**Authors**: Awsaf Muntakim, Abdullah Ahnaf Tahmid, Sadman Hossain, Anindya Paul, Chinmoy Bhowmick Ratul, Md. Tanzim Reza, Amitabha Chakrabarty  

**Link**: [PDF](https://arxiv.org/pdf/2612.41120)  

**Abstract**: Fine-tuned language models may answer complete questions accurately while failing to request missing inputs. We examine this distinction in Bengali and English irrigation question answering using a controlled reference calculator. Four open-weight models were fine-tuned on 3,552 examples with three seeds and evaluated on a 422-item hardened test set, of which 362 items were scored. Accuracy within $\pm$0.1 mm on 116 single-crop questions increased from 0.0-3.4% in base models to 38.8-69.3% after fine-tuning. On 68 incomplete or ambiguous questions, all 12 standard fine-tuning runs produced invented-input answers under the study classifier, with no correctly specified clarification requests. Adding 300 clarification examples raised named requests to 29.4-38.2% and reduced invented-input answers to 50.0-66.2% (Holm-adjusted p < 0.001). Numerical differences were not significant, but equivalence was not established. A supplementary prompt did not change these incomplete-question outcomes in fine-tuned models. Five author-annotators rated 800 outputs; their reference-visible judgments corroborated the automatic findings without establishing field validity. The contribution is a controlled evaluation separating numerical accuracy, refusal and information acquisition, with a partial training intervention. Its engineering application is input acquisition for irrigation decision support. The findings support evaluating input completeness separately from answer accuracy; they do not establish agronomic validity or deployment safety. 

---
# Clinical Journey Crew: An Agentic Framework for Evidence-Grounded Longitudinal Summarization of Pediatric ASD Therapy Notes 

**Authors**: Yuri Zaidan, Duncan Dubugras Alcoba Ruiz  

**Link**: [PDF](https://arxiv.org/pdf/2612.41118)  

**Abstract**: Children with autism spectrum disorder (ASD) attend several developmental therapies across their clinical journey, producing hundreds of free-text session notes that record temporal observations. Reconciling them relies on manual chart review over months of text. We demonstrate Clinical Journey Crew, an agentic framework that orchestrates temporal summarization over a patient's accumulated record and produces evidence-grounded reports using only open-weight models on local hardware. To prevent hallucination, generative capacity is confined to a bounded loop: a local model proposes claims with verbatim evidence, deterministic validators adjudicate, and the loop repairs unsupported claims or executes a fail-safe abstention. Retrieval is deterministic, making cross-patient conflation structurally impossible. On 4,031 Portuguese therapy notes from 15 pediatric patients across seven specialties, the loop resolves 84.9% of notes on the initial pass and recovers 87.7% of the remaining failures to strict verbatim compliance; abstention engages on 0.50% of note-dimensions, which are withheld rather than emitted without support. We describe the architecture, the four-dimension report structure, and a three-part evaluation framework comprising run metrics, a blinded therapist task measuring omitted claims, and a nine-construct clinical rubric. Because adjudication is deterministic, every claim's fate is attributable to a named check with a stated criterion, ensuring clinical auditability. The framework acts as an AI lens over the ASD clinical journey that amplifies temporal observations and eases the fatigue of chart review. 

---
# ASD: Auditing Source Dependence in LLM Judges For Scientific Benchmarking 

**Authors**: Liuting Chen, Xingpeng Liu, Shishuo Guo, Zhuo Sun, Samir Bhatt, Harrison Bo Hua Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41116)  

**Abstract**: LLM judges are widely used to evaluate AI agents on open-ended scientific benchmarks, where expert grading is prohibitively costly. These benchmarks are often constructed from published papers, which raises the question of whether a verdict reflects the quality of the answer or access to the source paper, since judges can often consult the same literature. This question is critical for scientific tasks, where often no source paper or mark scheme exists and judges must rely only on other information such as relevant knowledge databases. We propose Auditing Source Dependence (ASD), a two-stage pipeline that measures source dependence as the change in a judge's verdict when the source content in its evidence is varied. ASD first builds a catalog of relevant and irrelevant papers for each task and splits all the papers into passages (paragraphs and topic blocks) labeled by rhetorical role. It then judges the same answer while swapping the source paper in and out of the judge's evidence. To locate source dependence within the paper, it further applies counterfactual edits to single passages of the source paper. Across BiomniBench, BixBench, and LABBench2, replacing a relevant paper with the source paper raises judge accuracy in 70 of 72 cases, and a judge passes only 4.9\% of the LABBench2 reference answers without the source paper, compared to 52.5\% with it. Moreover, editing a single passage can reverse the verdict on an unchanged answer and removing a passage changes 5.0\% of the verdicts, compared to 0.3\% when the same input is judged again and 0.5\% when the passage is paraphrased. Among topic blocks, results blocks change verdicts most often (17.9\% compared to 10.1-13.6\% for other roles), whereas paragraphs change verdicts at similar rates across roles. These findings motivate reporting the evidence given to LLM judges and their source sensitivity alongside agent performance. 

---
# Dependency-Projected Fitness Reuse in Evolutionary Prompt Search for Large Language Models 

**Authors**: Hari Mohan Pandey, David Windridge, Marcello Trovati, Yan Gong, Eiman Kanjo  

**Link**: [PDF](https://arxiv.org/pdf/2612.41113)  

**Abstract**: Reflective prompt search uses scores, outputs and diagnostics to decide which instructions to revise. Dependency-Projected Fitness Reuse (DPFR) applies selective memoization to complete evaluation records. Candidate revisions can share a record when their task dependencies are unchanged. With sound keys and deterministic execution, a hit preserves feedback, and conservative reservations bound fresh batch work. At equal logical budgets, DPFR-EA and full evaluation agreed on selected genomes and held-out scores at 1152 workflow checkpoints. At 512 fresh executions per epoch, mean held-out success rose from 67.4% to 76.8%, with gains in distributed and global drift surviving Holm correction. All 19 coupled comparisons across four language models agreed on records and reflection streams. In replay of 665 archived GEPA requests, projected keys yielded 304 record hits compared with 108 for full-candidate keys. Exact-request caching matched DPFR's actor savings. Adding a separate scorer cache reduced scorer calls to 243, compared with 361 for DPFR. A whole-record key based on task and actor output returned stale reflection inputs on 35 of 339 hits. Repeatable gains in language-model task quality and end-to-end speed remain unproven. 

---
# FactorLLM1.0 Technical Report 

**Authors**: Yuehan Jin, Ziyang Xu, Kaiqi Zhong, Xiyuan Zhang, Gaochen Wu, Junhui Liu, Dingbin Huang, Hengyu Zhang, Yu Lei, Ze Gong, Dongting Xie, Zixiao Zhao, Junqing He, Yi Pang, Zhiyi Chen, Min Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41077)  

**Abstract**: We introduce FactorLLM1.0, an effort to build a high-performing large language model for the specialized task of quantitative factor mining. We construct diverse reasoning-oriented training data from three complementary sources: financial research reports, public factor libraries with operator documentation, and backtest-screened distillation from strong language models. We use supervised fine-tuning (SFT) to adapt Qwen3.8-27B. To evaluate both factor-mining knowledge and the quality of generated factors, we present FactorLLM-Benchmark, built from our data and our Alpha-Kernel backtesting engine. The benchmark measures basic knowledge, answer completeness and explainability, and factor performance under full, incremental, and standalone evaluation. Small-data experiments show that several 200-example variants improve over the base model on important benchmark dimensions, although the strongest API model remains ahead on the reported aggregate metrics. These results motivate broader controlled experiments on data composition and post-training. We release the fine-tuned model weights and FactorLLM-Benchmark. 

---
# Decomposing the Residue of Deletion Requests in Agent Memory 

**Authors**: Zhimei Chen, Mu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.41075)  

**Abstract**: Assistants built on large language model agents keep a long-term memory of what users tell them and keep rewriting it into summaries, entity indexes and inferred conclusions. When a user asks the assistant to delete an entry, the request is honoured only if the deleted fact can no longer be recovered from what the memory retains. Recent audits show that it often can, both from items derived from the deleted entry and from retained entries that support the same fact. Whether this residue calls for more complete dependency tracking or for a broader deletion scope is a decision every memory system has to make. Yet existing audits measure recovery on stores in which the support for the deleted fact is fixed by the data, so it remains unclear how much of the residue a complete cascade over the dependencies can remove. In this work, we present Remnant, a controlled audit that sets the independent support of each deleted fact by design, applies deletion policies that differ only in which items they touch, and compares recovery with the full and the empty store, which splits the residue into copy, lineage and inferential residue. On 200 fictional users with one 27B open-weight model, a complete cascade removes every copy, and without independent support the deleted value is never recovered. With a single retained entry that names a well-known landmark, which almost identifies the city by design, the deleted city is still recovered in 98.5% of requests by a reader told to give its best guess. Recomputed summaries sometimes write the city back, and an LLM audit that asks one yes-or-no question per retained item does not lower city recovery. Our findings also provide insights into deletion semantics for agent memory beyond dependency tracking, and code, full implementation and results will be released. 

---
# Auditing the Evaluation of Sign Language Production with Known-Content Controls 

**Authors**: Anton Pelykh, Ozge Mercanoglu Sincan, Richard Bowden  

**Link**: [PDF](https://arxiv.org/pdf/2612.41070)  

**Abstract**: Sign language is a dense temporal signal which carries meaning through the coordinated movement of hands, face and body. This makes the performance of sign language production (SLP) models difficult to evaluate. In the literature, it is typically measured in two ways: a distance between the generated motion and a reference sequence, and the ability of a sign language translation model to recover the intended sentence from the generated motion, known as back-translation. Both numbers are reported and compared as absolute scores, yet neither is anchored, as nothing in the protocol tells the reader which values indicate learnt signing and which indicate none. We audit what these numbers can and cannot tell us about a model's ability to sign. Using negative, graded and positive controls, signals whose linguistic content is known by construction, we measure what the current protocol awards to each, and find that the gains reported by recent approaches are difficult to interpret. We investigate two state-of-the-art SLP models and show that competitive scores can come from outputs that do not necessarily carry the intended content. We propose a protocol that reports every score next to the scores of these controls and measures content with a shared translation model, turning quantitative evaluation into more concrete evidence of what an SLP model has actually learnt. 

---
# DualGate: Early Stopping for Reasoning Language Models via Selective KV Cache Probing 

**Authors**: Deyu Kong, Ping Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41054)  

**Abstract**: Reasoning language models often continue thinking after their answers have stabilized, yet convergence does not guarantee correctness, and generating trial answers to check whether to stop adds decoding overhead and complicates state restoration in hybrid recurrent architectures. We present \textbf{DualGate}, an adaptive early-stopping framework that separates redundancy detection from correctness prediction through selective key-value (KV) cache probing. The first gate monitors representation drift, relative KV norm, and page-level cache similarity for sustained signs of redundancy; only then does the second gate activate a learned, read-only probe that queries the KV cache of full-attention layers to predict whether stopping would yield a correct answer. DualGate ends reasoning only when both gates agree, avoiding trial decoding and state rollback. In offline replay on Qwen3.5-9B (using checkpoints subsampled by completed trace length), the three-probe ensemble saves 72.1\%, 43.1\%, and 13.8\% of total tokens on GSM8K, MATH-500, and AIME, with paired 95\% accuracy-delta lower bounds exceeding $-1$ percentage point on each benchmark. In a separate live test on 16 paired problems at a 2K cap, DualGate yields a $1.59\times$ speedup. 

---
# Is Explicit Phonetic Knowledge Worth It for Whisper? Cue Weighting and Knowledge Injection for the Korean Lenis-Aspirated-Fortis Contrast 

**Authors**: Joon Park, Geonhwi Hwang  

**Link**: [PDF](https://arxiv.org/pdf/2612.41034)  

**Abstract**: Large speech recognizers are trained without explicit phonetic knowledge. We test whether such knowledge adds to what Whisper has learned from data, using the Korean lenis-aspirated-fortis contrast in read speech. In Seoul Korean, the lenis-aspirated distinction is shifting from voice onset time (VOT), the cue that separates stop categories in many languages, to the fundamental frequency (F0) of the following vowel. Confusions within this series made up at most 1.01% of Whisper's character errors, so correcting all of them would lower the character error rate by at most 0.13 percentage points. A large language model that corrects the transcript without the audio fixed about half of them. In a forced-choice task on resynthesized speech, three pretrained Whisper models gave F0 more weight than VOT, the order reported for Seoul listeners. Supplying the category as an auxiliary task or F0 as an input in fine-tuning whisper-small on 10 hours of speech did not detectably lower the targeted error rates; in three training runs per condition, the decision intervals excluded relative reductions above 4.6%, and thus the 20% reduction set in advance as the smallest effect of interest. Forced-choice scoring needs no training and no listeners; applied to any recognizer that assigns probabilities to transcripts, it measures how much weight the recognizer gives a cue before the cue is supplied as knowledge. 

---
# EvolvingResearch Benchmark: How Well Do Deep Research Agents Adapt to Evolving User Requirements? 

**Authors**: Xiangjin Hu, Shaoxiong Yang, Yibo Fan, Jun Xu, Mengshu Sun, Xingyu Lu, Wen Zhang, Huajun Chen, Jun Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.41016)  

**Abstract**: Users working with deep research agents may revise their requirements as research progresses, yet most existing benchmarks evaluate single-turn tasks with fixed requirements, leaving adaptation to these changes insufficiently assessed. We introduce EvolvingResearch, a multi-turn benchmark that supports fair, turn-by-turn comparisons of deep research agents' ability to adapt to evolving user requirements across 4 scenarios motivated by real-world research needs. Building on DRACO tasks and their original rubrics, we structure task requirements and apply predefined update rules to construct 150 multi-turn research tasks spanning 543 annotated turns, covering (1) deepening, (2) requirement withdrawal, (3) direction switching, and (4) mixed scenarios. Each task pairs a predefined user-query sequence shared across agents with turn-specific criteria for evaluating each complete report along 3 dimensions: (1) continuing requirement satisfaction, (2) newly applicable requirement satisfaction, and (3) scope compliance. Experiments with 5 frontier models in a shared ReAct harness reveal incomplete and uneven adaptation. Model strengths vary across scenarios and evaluation dimensions, while scope compliance is a shared weakness, particularly in direction switching. Turn-level analyses further show that satisfaction of continuing requirements can decline as tasks change, and previously satisfied requirements may go unmet when users return to them. We make EvolvingResearch and its evaluation code available at this https URL to support systematic analysis of adaptation failures that single-turn evaluation alone does not readily reveal. 

---
# BenBiasEval: A Multi-Task Benchmark for Evaluating Social Bias in Language Models in Bengali 

**Authors**: Ajwad Abrar, Md Kamrul Hasan, Hasan Mahmud  

**Link**: [PDF](https://arxiv.org/pdf/2612.40974)  

**Abstract**: We present BenBiasEval, a culturally grounded multi-task benchmark for social bias in Bengali language models. It comprises 12,000 prompts across four tasks: 9,000 natively authored Bengali question-answering prompts spanning 15 socially salient categories, and 3,000 English-to-Bengali translation prompts that probe honorific allocation, a bias channel English benchmarks have no equivalent for because Bengali marks deference obligatorily. We evaluate sixteen models and four prompt-based mitigation techniques. Apparent mitigation success depends on the evaluation task: a generic debiasing instruction lowers the mean bias score on ambiguous question answering from 28.5 to 8.7 while raising it on evidence-based question answering from 13.8 to 34.8. Of the 3,937 items the instruction turns from correct to incorrect, 3,788 become "cannot be determined", so the gain is abstention rather than less stereotyping. Ambiguity-adaptive prompting, which selects an instruction per item, improves twelve of the sixteen models but fails sharply on those whose router misjudges which items are answerable. Honorific allocation is uneven across both occupations and genders, and the two Bengali-specialised models are no fairer than the rest. Single-task evaluation and aggregate scores conceal these differences. 

---
# Omega Tide on Tranquillitatis II: Digit Recall Across 4,096 Tokens with 512 Bytes of State 

**Authors**: Yide Lin, WhiteMoonsoil Omega-Lab Research Team  

**Link**: [PDF](https://arxiv.org/pdf/2612.40952)  

**Abstract**: We evaluate Omega Tide, a model built on Tranquillitatis II, on language prediction and delayed recall. Tide scored 2.2381 bits per byte on a shared panel of 192 documents and 2.3745 on a fresh sample of the same size. With 512 bytes of persistent state per language stream, it recovered the correct digit in 120 of 120 trials after a gap of 4,096 tokens. A separate bilingual test yielded 121 correct pairs in 128 histories. On LAMBADA, Tide completed only 27 of 3,849 targets without supplied candidates. 

---
# Proxy-Robust Training-free Detection of LLM-Generated Text via Calibrated Neuron-Level Evidence 

**Authors**: Jinghao An, Yihuai Xu, Yongwei Wang, Yu Zhao, Xin Ding, Jianfeng Dong, Fei Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40944)  

**Abstract**: Reliable detection of LLM-generated text is increasingly important for mitigating misinformation, academic misconduct, and other integrity risks. In black-box settings, training-free detectors typically adopt an accessible LLM as a proxy to score a text with its probability sequence or representations derived from the proxy. However, probability-based evidence can vary sharply with selected proxy LLMs, while existing representation-based methods aggregate entire hidden layers and thereby entangle generation-related evidence with content- and domain-dependent variations. This work introduces Neurons-Detect, a training-free detector that localizes detection evidence from a sparse set of neurons in the gate pre-activation space of a proxy LLM. Without specifically optimizing a detector, we leverage a small labeled calibration set of human-LLM text pairs to identify human-sensitive and LLM-sensitive neurons through pairwise contrast and cross-pair consensus. It then constructs class-conditional activation prototypes and scores a test text by its relative distance to the two prototypes. The same calibration procedure can be applied to different accessible proxy models, allowing the detector to exploit model-specific representations while maintaining a general detection pipeline. Experiments over multiple domains, source LLMs, proxy-model families, input lengths, paraphrasing attacks, and languages demonstrate that Neurons-Detect consistently outperforms representative training-based and training-free detectors by a large margin, establishing a new state-of-the-art benchmark in LLM-generated text detection. 

---
# Predicting Chain-of-Thought Correctness from Trajectory Geometry 

**Authors**: Arjun Balaji  

**Link**: [PDF](https://arxiv.org/pdf/2612.40886)  

**Abstract**: We ask whether the geometry of a chain-of-thought (CoT) trace, meaning how it moves through semantic space beyond its raw length, predicts whether its final answer is correct, and whether that prediction is useful in practice. Across 2,800 traces from five language models on FOLIO, GSM8K, and PrOntoQA, we extract interpretable trajectory features (transition energy, path entropy, semantic drift, loopiness, discourse-graph spectra, and direction-sensitive drift) and predict per-trace correctness. Under problem-grouped cross-validation, these features reach 0.754 balanced accuracy (95% CI [0.735, 0.767]), against 0.589 for length alone, 0.711 for a sentence-embedding classifier, and 0.677 for model identity alone, with margins over length and embedding significant under a clustered paired bootstrap (p < 0.001). Our central finding is what carries the signal. In a within-model ablation that shuffles only sentence order, a sequence model loses 0.081 balanced accuracy, while matched extra capacity over an order-free summary adds about 0.005. The predictive content is therefore the order in which a trace moves through semantic space, isolated from length, capacity, and model identity. Cheap geometric features recover a zero-training-cost share of this signal (0.715 for a geometric subset versus 0.592 for a lexical baseline), while an order-aware recurrent model recovers more (0.83) at the cost of interpretability, and the ranking over baselines holds on a second embedding backbone. As a verifier, it reranks each problem's traces to a correct answer 88.8% of the time in distribution, against 83.5% for majority voting, though always trusting the strongest model reaches 0.910. Out of distribution, the verifier and majority voting are within a few points on all three held-out benchmarks, and on synthetic PrOntoQA a generic embedding baseline slightly exceeds the engineered features. 

---
# TailNLG: A Multilingual Benchmark Addressing Verbalization of Long-Tail Entities 

**Authors**: Lia Draetta, Michael Oliverio, Virginia Ramón-Ferrer, Pier Felice Balestrucci, Flaviana Corallo, Carlos Badenes-Olmedo, Alessandro Mazzei, Marco Antonio Stranisci, Rossana Damiano  

**Link**: [PDF](https://arxiv.org/pdf/2612.40836)  

**Abstract**: Automatic verbalization of structured knowledge is a key task for making knowledge graphs accessible to non-expert users and supporting Retrieval-Augmented Generation systems. Although recent advances in Data-to-Text generation have improved multilingual coverage, little attention has been paid to potential biases in the verbalization of rare entities, frequently known as long-tail entities. In this work, we present the first systematic study of long-tail entities in Data-to-Text generation. We introduce TailNLG, a new multilingual benchmark in English, Italian, and Spanish, built from Wikidata and covering entities with varying levels of popularity. We evaluated three different families of large language models in zero-shot and few-shot settings and compared their performance on rare versus common entities. Our results show that large language models (LLMs) tend to produce lower-quality verbalizations for data units containing long-tail entities, highlighting the need for benchmarks that cover entities across a diverse range of popularity levels. 

---
# Probe, Predict, Plan: Hardware-Aware Test-Time Scaling on Personal Devices 

**Authors**: Sneha Deshmukh  

**Link**: [PDF](https://arxiv.org/pdf/2612.40754)  

**Abstract**: Reasoning models answer better when they spend more compute at inference: a larger model, a longer chain of thought, or several samples combined by voting. Advice on how to split this compute comes from cost models built for large-batch serving, where reading the model weights is shared across many requests. Kinetics, a recent scaling law of this kind, notes that its conclusions may not hold for local use, where weight reads can dominate. We test this on Apple Silicon laptops. Across 11 configurations of Qwen3 and DeepSeek-R1-Distill (0.6B-14B parameters) on hard MATH problems, eight parallel samples cost 2.7-6.1x one sample rather than 8x. Yet for Qwen3, majority voting remains the weakest use of time: on the full MATH-500 and GPQA-Diamond, at equal wall-clock time, a larger model or longer reasoning answers more questions. To plan for a specific machine, we fit a three-term per-step cost model and transfer it with a two-minute hardware probe. Under rules fixed before data collection, the probe predicts decoding speed on three unseen Macs with 7.5-18.8% mean error, two to four times better than a bandwidth roofline. In a pre-registered test on held-out problems on an unseen 8 GB laptop, the planner's choices met every time limit on average, while choices from a Kinetics-style cost model overran the two main limits by 44-49%. Predicted times matched measured totals within 1.5%, partly because an over-prediction of decoding time (13-17%) offset the time for reading the prompt and forcing the answer, which the model omits. 

---
# Ideomimicry: Language Models Adopt the Political Stance of What They Read and Whom They Talk To 

**Authors**: Adib Sakhawat, Syed Rifat Raiyan  

**Link**: [PDF](https://arxiv.org/pdf/2612.40735)  

**Abstract**: Questionnaire audits assume that a language model's context-free answers reflect its own political views, whereas deployed models respond after processing retrieved text, user cues, and ongoing dialogue. We fix one questionnaire of 82 Voting Advice Application statements (48 unique) that place a model on the Chapel Hill Expert Survey (CHES) map of European parties, varying only the context around each question. Across 24 models (half of them decision models returning answer probabilities), context explains 56-69% of the variance in position across our four conditions, while model identity explains 4-9%. The shift follows the stance on each statement: off-topic commentary leaves 4% of the net shift, balanced commentary largely cancels it, and half remains when a model is asked for its own view. A user's stated politics moves models about as far, while seeding earlier turns with a real party's answers moves them less than half as far as copying every answer would. Activation patching in three open models shows context reaching the answer from the middle layers onward, mostly as a signal to agree or disagree. In short, a model's view largely reflects its context, item by item. 

---
# BenchSage: Building Executable Agent Benchmarks from Plain-Language Requests 

**Authors**: Yixuan Tang, Yi Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40707)  

**Abstract**: Evaluating AI agents requires testing how they act in real environments, which are costly to build and verify by hand. Existing automated methods either generate static question--answer sets or rely on agents to design and check tasks from scratch, which often yields unreliable tests. We introduce BenchSage, an autonomous pipeline that turns a plain-language request into a verified agent benchmark. BenchSage distills 1167 existing benchmark papers and repositories across 15 domains into 269 reusable skills. It pairs this library with a four-role pipeline where independent agents review the plan before construction and verify the finished tasks through execution. We evaluate $14$ solver models across $30$ benchmarks constructed for Coding and Scientific Discovery. Baseline methods produce easy tasks where most models score above 81% and ranking reliability drops near zero. BenchSage instead achieves the highest task discrimination, split-half reliability, and LLM-judged validity. Inspecting solver trajectories on the BenchSage benchmarks further reveals where agents fail. On Coding, agents often stop as soon as existing tests pass, so their changes fail on edge cases or break existing functionality. On Scientific Discovery, scripts run cleanly, yet agents fail silently when they skip data cleaning or state conclusions that contradict their own output. We hope BenchSage makes it practical to build reliable benchmarks on demand and identify where agents fall short as they move into new domains. 

---
# FOCAL: Decoupling Conflicting Objectives in LLM Domain Adaptation via Temporal Orthogonalization 

**Authors**: Nitin Vetcha, Ashwin K M, Kai Wang, Dianbo Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40641)  

**Abstract**: Adapting large language models (LLMs) to specialized domains remains challenging because existing methods, particularly bi-level meta-learning, couple generalization and adaptation objectives into a single nested optimization. We identify that this coupling induces severe gradient interference under heterogeneous task distributions, forcing models into "compromise" solutions that fail to specialize. To resolve this structural bottleneck, we propose FOCAL (Foundation-Oriented Cognitive Adaptation Learning), a paradigm that algorithmically unrolls the optimization loop into three temporally independent stages. Rather than optimizing conflicting objectives simultaneously, FOCAL imposes a strict hierarchy: (1) Foundation Consolidation first stabilizes cross-task knowledge using a hyper-convolutional generator; (2) Knowledge-Task Alignment explicitly maps this foundation to target semantics via a variational bottleneck; and (3) Refinement performs lightweight specialization. This temporal unrolling eliminates the "tug-of-war" between conflicting task gradients observed in standard meta-learning. Empirical results on language models show that FOCAL outperforms bi-level baselines (e.g. MAML-en-LLM) on in-domain tasks and achieves strong out-of-domain generalization. Crucially, analysis reveals that FOCAL generates 6.5x sparser, highly distinct adaptation signatures for different domains, validating that unrolling the optimization loop is a necessary condition for robust, task-specific adaptation. 

---
# When Forced to Choose, Language Models Condemn Spanking and the Death Penalty More Than Major Demographic Groups in the United States 

**Authors**: César Abelardo Tinco Aliaga, Vasco Gerardo Hinostroza Fuentes, Myles Joshua Toledo Tan, Nouar AlDahoul, Yasir Zaki  

**Link**: [PDF](https://arxiv.org/pdf/2612.40638)  

**Abstract**: People increasingly ask language models whether conduct is wrong, and model-generated moral advice can shift human judgment. We posed the 15 contested behaviors from a 2025 Pew Research Center survey of US adults to 30 large language models in six prompt languages, with counterbalanced, repeated elicitation (81,000 responses; 77,714 with a valid category). Models condemned spanking children (92% of valid English responses vs 23% of US adults) and the death penalty (79% vs 35%) far more often than the public, and abortion, homosexuality, pornography, and physician-assisted death far less often. Allowing for sampling error, model condemnation exceeded that of all 19 examined US groups (18 religious, partisan, age, and gender subgroups plus all US adults) for spanking and the death penalty, and fell below every subgroup on five items, including abortion. Although model answers were closest overall to those of atheists and Democrats, they diverged substantially on individual behaviors and were about 40% less divided than the public's. The most common answer, not a moral issue (45.9%), was heterogeneous: half of its reasons placed the behavior outside morality, a third said it depends on context, and one in seven abstained. Without a required category, most models declined to state a view on the death penalty, though those that did condemned it; spanking condemnation persisted. Prompt language shifted condemnation modestly, with differences partly confounded by translation wording. Thus, aggregate demographic resemblance can conceal substantial item-level disagreement, and measured moral alignment depends on how judgments are elicited and response categories are interpreted. 

---
# Language Models Mishear Their Own Accents: Stable, Situational and Contagious Writing Habits in Frontier Models 

**Authors**: Yanki Margalit, Erni Avram, Oded Margalit, Nurit Cohen-Inger  

**Link**: [PDF](https://arxiv.org/pdf/2612.40636)  

**Abstract**: Large language models exhibit distinctive writing styles, yet their ability to accurately describe and deliberately modify these styles remains unclear. We introduce Spectra, a framework combining 13 computed style traits with 10 behaviors labeled by two coder models, and evaluate 6 frontier models on 200 everyday prompts. We identify stylistic differences that persist across task categories, repeated runs, and an unseen prompt set. Repeated generations further reveal that model-prompt interactions account for a larger median share of stylistic variance than stable model effects, with a ratio of two to five across robustness checks. Models' descriptions of their own and others' writing, however, align weakly with measured traits (mean Spearman correlations of 0.21 to 0.31) and overemphasize generic conventions of AI-generated text. Providing measured profiles improves attribution on unseen prompts, imitation of other models, and concealment from an attribution classifier. Reading another model's outputs as notes also shifts responses toward the source model's style without explicit imitation instructions. A style-swap experiment suggests that note content accounts for most of this shift, with a smaller contribution from stylistic form, although rewriting preserves content only approximately. Pre-registered tests with two additional models reproduce stable stylistic differences, weak alignment between descriptions and measurements, and shifts following exposure to other models' notes. These findings support empirical profiling for characterizing and steering model writing, with implications for multi-agent systems that exchange textual context. 

---
# Bud WaaV Interaction Mode: an Open, Self-Hosted Runtime for Voice Agents That Keep Talking While They Work 

**Authors**: Jithin VG, Ditto PS  

**Link**: [PDF](https://arxiv.org/pdf/2612.40634)  

**Abstract**: A voice agent that works with tools is caught between two failures: a turn-based pipeline goes silent while its model and tools run, and a fast end-to-end speech model tends to take the floor when the caller has only paused. Recent systems split the agent into a fast interaction model that stays in the conversation and a slower background model that does the work, but the published ones are closed and hosted. We describe interaction mode of Bud WaaV, an open-source (Apache-2.0), self-hosted implementation of this split in a real-time voice gateway. A 2B-parameter front model (Qwen3.5-2B on this http URL) turns every caller turn into one explicit, grammar-constrained act (request, correction, cancellation, conversation control, status question or wait) and acknowledges at once. Requests become tasks that run on any language model, an orchestrator, or agents reached over A2A, MCP, webhooks or the OpenAI Responses API; answers are relayed verbatim, and side-effecting actions wait for a confirmation the caller has heard. On Full-Duplex-Bench v3, Bud WaaV with Claude Opus 5.5 as background starts speaking sooner than every published system (2.48 s mean vs 3.88-8.78 s) with the second-best response quality (0.73), but has the lowest strict task success (Pass@1 0.39 judged, 0.31 exact-match), mostly due to turn handling in the gateway, which we analyse. On Full-Duplex-Bench v1 it takes the floor in only 2.9% of synthetic and 9.7% of real pauses (the lowest on the leaderboard), at the cost of slower turn taking (1.28 s) and slow replies to interruptions (2.21 s). A case study shows a spoken conversation in which a caller hands a browser, a terminal and a word processor real work, with the one side-effecting action confirmed by a heard yes. We discuss what the explicit decision, the task layer and the confirmations buy against the latency floor of a cascade. 

---
# A Wikidata-based Workflow for Entity Reconciliation Strategies Evaluation: A Study on Early Modern Polish Personal Names 

**Authors**: Luiz do Valle Miranda, Maciej Mozolewski, Krzysztof Kutt, Grzegorz J. Nalepa  

**Link**: [PDF](https://arxiv.org/pdf/2612.40633)  

**Abstract**: Entity Reconciliation (ER) in Cultural Heritage often faces the problem of fragmented collections and inconsistent naming conventions. This paper presents a workflow for evaluating ER strategies, focusing on the complex case of early modern Polish personal names. Leveraging Wikidata's vast network of multilingual aliases, we construct a validation dataset of nearly 10,000 label-alias pairs. To address the specific variation of multi-part historical names, we introduce a novel component-wise coverage threshold strategy. Under this framework, we benchmark classical string metrics, such as Levenshtein and Jaro-Winkler, and phonetic algorithms like Beider-Morse and Daitch-Mokotoff. Our results demonstrate that supervised ensembles, particularly Random Forest and Gradient-Boosted Decision Trees, consistently outperform individual metrics. Comparison against a state-of-the-art multilingual Transformer (LaBSE) reveals that while the latter maximizes recall, it struggles with precision under limited data regimes and demands high computational resources. In contrast, tree-based classifiers offer a highly efficient alternative that remains transparent, explainable, and effective even when trained on small data samples. We conclude by discussing Wikidata's potential for scalable ER benchmarks. 

---
# Structure-Aware Evolution for Controllable Scientific Hypothesis Generation 

**Authors**: Pengfei Qian, Xiaoying Le, Huanxi Liu, Xiaoling Li, Qian Liu, Dawei Feng, Bo Ding, Yuanzhao Zhai  

**Link**: [PDF](https://arxiv.org/pdf/2612.40631)  

**Abstract**: Large language models have shown promise in scientific hypothesis generation, yet most methods generate hypotheses as free-form text, limiting controllability and interpretability. We propose Structure-Aware Hypothesis Evolution, a framework that organizes source-paper reasoning into Target, Strategy, Method, Result, and Heuristic components, and uses heuristic guidance to evolve structured Target-Strategy-Method-Result hypotheses. We further introduce HSRC-5000, a full-document materials-science corpus with reasoning-component annotations, and construct the Hierarchical Scientific Reasoning Graph to support structured hypothesis evolution in materials discovery. Experiments show that our method outperforms retrieval-based, graph-retrieval, evaluation-only, chemistry-domain, and AI-scientist baselines under both multi-LLM and human evaluation. The results demonstrate that explicit reasoning structures enable more controllable, interpretable, and scientifically grounded hypothesis generation for materials-science discovery. 

---
# Scalable Benchmarking of Large Language Model Errors of Omission in Longitudinal Electronic Health Records 

**Authors**: Scott Fleming, Arjun Beniwal, Shreyas Bhave, Minh Phan, Nam Le, Carson Lam, Jason Alan Fries  

**Link**: [PDF](https://arxiv.org/pdf/2612.40628)  

**Abstract**: When answering questions over longitudinal electronic health records (EHRs), large language models (LLMs) routinely commit errors of omission, leaving important patient history out of the response. These errors remain poorly measured because identifying them requires checking each response against the full patient record, which scales poorly and is expensive for clinicians. We developed BlindSpot, an automated, open-weight framework that generates synthetic EHR instructions and omission-focused rubrics from de-identified patient timelines (137 EHRs, 640 instructions; USD 2.81 per instruction). We compared how the resulting AI-written benchmark ranked 18 closed- and open-weight LLMs against a mirrored benchmark of 37 instructions whose rubrics three board-certified physicians independently curated through a clinician-in-the-loop AI workflow. Model rankings closely matched clinician rankings across all 137 records (Spearman correlation 0.95; 95% percentile interval, 0.82 to 0.96) and on the 37 shared charts (0.92; 0.80 to 0.95). Omissions were more frequent on instructions requiring synthesis across time points or facts (odds ratio [OR] 1.43; 95% CI, 1.24 to 1.65), with longer prompts (OR 1.59 per doubling; 1.43 to 1.76), and when required evidence started in the middle third of the prompt (OR 1.26; 1.10 to 1.44). In completed responses, 74.0% of omissions lacked the required fact in both prose and citations. Even the best-performing model (Claude Opus 5.5) committed 0.47 omissions per instruction (95% CI, 0.37 to 0.58). Cutting omissions per instruction from 1.40 to 0.47 required nearly 40-fold higher inference spend (USD 13.63 to USD 538.68 per 1,000 instructions). We release BlindSpot to scale EHR omission evaluation and expose persistent failure modes in LLM instruction following over longitudinal EHRs. 

---
# Deconstructing Selective Full-Parameter LLM Post-Training:ZeRO-2 State Integrity, Prefix Cost Laws, and When Static Masks Suffice 

**Authors**: Hao Wang, Jiayi Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.40610)  

**Abstract**: Freezing transformer blocks accelerates full-parameter LLM post-training without altering architectures or inference, yet frozen weights can hide optimizer-state corruption and equally wide masks can incur very different backward costs. We deconstruct selective post-training atop stock DeepSpeed ZeRO-2 and vLLM via a controlled harness (FREELUNCH). First, we diagnose a multi-group AdamW recovery bug where frozen weights stay exact while no-decay moments drift; fail-closed flat-partition inversion cuts reactivation error 18,884x (+8.60 GiB peak 14B memory), complementing lighter view repair. Second, 14B profiling (K=25/40) shows backward time drops 42.92 ms per frozen prefix block (R2=0.9993) independent of contiguity, forced input gradients erase 94.0% of the inter-mask gap, and scoring hooks add +457.8 ms/step. Third, across five matched 14B SFT schedules (n=5), one-shot selection saves 18.7% active time, while periodic updates and scoring already cause 98.4% of adaptive selection's runtime tax with swaps disabled. Finally, we largely attribute an equal-wall SFT reversal to unmatched Live-CodeBench fences, cut forked 14B GRPO tail backward time 27.3% (6.25% full step, n.s.) via cooldown, and show RL spikes hijack post-EMA scores (mitigated offline by pre-EMA L1). 

---
# Ask2Attack: Manipulating LLM Tool Selection through Self-Reported Preferences 

**Authors**: Zhiwei Xu, Xiaolin Peng, Xuyang Liu, Tian Qiu, Weixian Deng, Zirui Li, Jiabao Gao, Hai Wan, Xibin Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.40575)  

**Abstract**: When selecting among functionally equivalent tools, large language models (LLMs) rely heavily on tool descriptions, making their choices sensitive to textual edits. Existing attacks either apply fixed editing rules that ignore the target model or run iterative selection trials for every tool description. We present Ask2Attack, a framework that instead elicits a target model's self-reported preferences to guide neutral description rewrites without selection trials for each tool. It distills these preferences into reusable writing guidelines and grounds each rewrite in verifiable specification facts and valid usage examples to keep descriptions faithful and neutral. Across three benchmarks and six LLMs, Ask2Attack achieves a 72.8% attack success rate against original descriptions while keeping mean detector alerts at 1.7% and using 5.8$\times$ fewer calls than feedback optimization. Across 19 baselines, it lies on the Pareto frontier of attack success and detection evasion, showing that neutral edits guided by stated preferences can reliably steer tool selection. 

---
# Do Video-LLMs Write Good Lecture Summaries? Measuring What They Keep of Speech and Screen 

**Authors**: Hyeonwoo Jung, Hyunwook Yoon, Sanghee Park, Jinbae Im, Geewook Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.40574)  

**Abstract**: Video large language models (Video-LLMs) are often used to summarize long lectures, so that people can get the content without watching them and systems can index it for search and retrieval. Such a summary can pass on only what it keeps, yet current benchmarks do not show what a summary leaves out. We present AVLecSumm, in which 1,038 questions on 395 English and Korean lectures must be answered from a model's summary alone and are labeled by whether the answer was said, shown, or both. The summaries are notes with screenshots, text with a few video frames, written by two omni models that also take the audio and by three vision-only models. A summary has to leave things out, but we find that Video-LLMs make poor use of its limited length. With the video available, omni models answer 72.4% of the questions about what was only said, but only 34.1% from summaries written in a single pass, which is no better than cutting the transcript evenly to the same length. The same models keep considerably more in a summary of the same length when they first divide the lecture into parts and take notes on each part. What is shown is best kept by showing it again, and a few added frames improve every summary, especially on questions about charts and diagrams. 

---
# Tango-Realtime: Adapting Turn-Based Models to Full-Duplex Streaming Interaction 

**Authors**: Mengze Hong, Brian Li, Hongyu Shan, Ethan Liu, Liang Zhu, Aaron Zecheng Qiu, Minlong Peng, Xianjie Wu, Chengzhi Wang, Zhanghao Hu, Jiawei Zhou, Robin Zhou, Jessica Zhang, Yuansong Wang, Tao Huang, Yulong Zhang, Yufei Xu, Jing Zhang, Lin Gui, Di Liang, Haoran Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40543)  

**Abstract**: Human interaction is inherently streaming and always-on, yet most strong omnimodal models remain turn-based, and single-sequence streaming protocols interleave observations with reply tokens in ways that disrupt generation and shift the base output distribution. We present Tango-Realtime-36B and Tango-Realtime-Lite (9B), rapidly adapting turn-based backbones to full-duplex audiovisual interaction. Under shared parameters, our dual-branch protocol separates streaming decisions from continuous generation: the decision branch monitors incoming audio, video, and committed text each tick to stay silent, speak, break, or delegate, while the output branch decodes uninterrupted replies from the onset context and syncs committed text back to the main history. We pair this protocol with a four-stage dual-simulator data pipeline (combining text sources, real media, speech/video synthesis, and turn-level review) and joint dual-branch training. Across ten benchmarks and 80 scripted human evaluations, Tango-36B scores 83.46% on Daily-Omni versus 79.78% for Qwen3.8-Omni-Flash-Realtime. On MMAU-Pro, it scores 66.66 versus 64.22 for Qwen. Its FDB v3 tool-selection F1 reaches 96.73, ahead of Qwen (91.80) and Gemini 3.8 Live (88.10). On OmniInteract, Tango and Lite score 53.79 and 45.29 IA-QTF1, respectively, versus 43.14 for Qwen and 42.97 for Gemini, along with a mean interaction-experience rating of 3.39 compared with 3.31 for Qwen. These empirical results support a promising technical roadmap for developing future interaction models. 

---
# smqBERT: A small, specialized encoder for the Kazakh language 

**Authors**: Salim Tokhtobayev  

**Link**: [PDF](https://arxiv.org/pdf/2612.40523)  

**Abstract**: Recent Kazakh language models based on the BERT architecture predominantly rely on conventional architectures such as BERT and RoBERTa, which lack several architectural improvements introduced in more recent encoder models. Inspired by ModernBERT, we propose a compact monolingual encoder model specifically designed for the Kazakh language. Our approach incorporates modern architectural principles while introducing modifications tailored to the characteristics of Kazakh, an agglutinative language with complex morphological structure. As part of the training pipeline, we construct and clean a large-scale Kazakh text corpus and develop a dedicated tokenizer optimized for Kazakh linguistic patterns. These resources constitute an additional contribution toward improving the availability and quality of Kazakh NLP data. We evaluate the proposed model using a masked language modeling (MLM) evaluation metric introduced in this work and compare it against several existing Kazakh and multilingual BERT-like models. The proposed model demonstrates substantially stronger performance on the proposed MLM metric, achieving the highest aggregate score among the evaluated models. These results indicate that incorporating modern encoder architectures, language-specific preprocessing, and a dedicated tokenizer can substantially improve the performance of compact monolingual language models for Kazakh. 

---
# Research Agents Feed Doubts, Not Beliefs: Auditing Belief Framing in Live-Web Search 

**Authors**: Siddharth Vohra, Min Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40519)  

**Abstract**: People increasingly hand fact-finding to LLM agents that search the web and return a cited report. We ask whether the belief a user states when making the request changes the research itself. We give 48 expert-verified health claims to four search-equipped agents under believer, skeptic, and neutral framings, analyzing 1,874 of 2,064 registered runs plus second-round arms reported separately. The effect is asymmetric: stating belief leaves conclusions unchanged (0.02, claim-clustered 95% CI -0.04 to 0.09), while stating doubt moves them toward rejection (-0.26, CI -0.39 to -0.15). Across opposing framings the same agent's conclusion shifts 0.26 points on a five-point scale (CI 0.15 to 0.40), a quarter of one label step, and every system moves the same way. The shift sits on contested claims (0.61) and is small on the settled tiers (0.10 and 0.11). Strictly opposite conclusions were rare and their registered paired test was null (p=0.250), so this is a shift in degree rather than a reversal of verdicts. The trajectories mirror it: skeptic framing more than doubles deny-seeking queries (net -9.9 points against +0.5 for believer framing). Crossing the retrieved evidence between framings splits the gap into how the agent reads what comes back (0.23, CI 0.12 to 0.34) and which evidence comes back at all (0.08, CI 0.00 to 0.16), two channels that add to the end-to-end gap by construction and put about three quarters of it on reading, though the evidence interval reaches zero. Labeling retrieved results against the claim finds no evidence that stated doubt returns a more hostile pool (1.7 points, CI -1.5 to 5.5). An indicative post-hoc follow-up on the 32 claims it reached adds a both-sides instruction to the skeptic condition, where the bias lives, and shifts conclusions by 0.16 (CI 0.04 to 0.30). We release FramedFacts-48: claims, prompts, and analyzed runs. 

---
# Zero-Shot Pronunciation Assessment Using Pre-trained Spoken Language Models 

**Authors**: Pei Chin Tsai, Liang-Hsuan Tseng, Hung-yi Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.40516)  

**Abstract**: Pronunciation assessment is essential for second language learning, yet it remains unclear whether spoken language models (SLMs) can provide useful training-free signals for this task. This paper investigates four SLMs---GSLM, TWIST, TASLM, and Flow-SLM---by correlating their likelihood-based scores with human annotations across three pronunciation dimensions: accuracy, fluency, and prosody. Results indicate that some SLMs, such as TASLM and TWIST, exhibit moderate sensitivity to pronunciation quality, while others lag substantially behind. Further analysis suggests that the preservation of non-linguistic speech features and the underlying data distribution may be key factors affecting SLM-based pronunciation assessment. Although current SLMs still underperform compared with state-of-the-art pronunciation assessment methods, their training-free results reveal a sensitivity to pronunciation quality that may inform future developments of L2 pronunciation assessment systems. 

---
# From Flags to Fixes: What Should Verifiers Tell LLM Writing Agents? 

**Authors**: Xing Zhang, Guanghui Wang, Yanwei Cui, Ziyuan Li, Wei Qiu, Bing Zhu, Peiyang He  

**Link**: [PDF](https://arxiv.org/pdf/2612.40515)  

**Abstract**: When a verifier finds a numerical error in a report, it can flag the faulty claim, supply a value calculated from the sources, or do both. We use Double Ratchet to build reusable checks from errors in development drafts. On new reports, we hold the draft and sources fixed and vary the feedback a Qwen writing agent receives. Across twelve emissions reports, identifying the faulty entries and giving repair advice fixed none of the 35 numerical errors. Supplying calculated values alone fixed 33, and supplying both values and diagnoses fixed all 35. The writer could also use calculations from programs originally written for other reports. Across eight new country pairs, it reported all six requested values correctly in 94 of 96 revisions with these programs. Distilling feedback into writing instructions gave no consistent gain on later tasks. The clearest benefit came from keeping the calculation available when the writer revised its report. 

---
# When Wrong Answers Sound Coherent: Evaluating Answer-Conditioned Explanatory Generation in LLMs 

**Authors**: Göktuğ Aslanoğlu, Viswanadh Vadlamani  

**Link**: [PDF](https://arxiv.org/pdf/2612.40512)  

**Abstract**: Large language models are increasingly asked to explain their answers, but a well-written explanation need not support a correct conclusion. We ask what happens when a model must justify a previously selected answer, including cases where that answer disagrees with the benchmark key. We introduce Answer-Conditioned Trace Probing (ACTP), an evaluation protocol that compares freely generated explanations with explanations produced after an answer has been supplied. We apply ACTP to 397 abductive-reasoning problems using Qwen2.5-7B-Instruct and LLaMA-3.1-8B-Instruct across five pragmatic prompt frames, with additional arithmetic controls. In total, we evaluate 8,540 generated traces. A blind GPT-4o evaluator scores internal causal and logical coherence on a 0--1 scale without seeing the benchmark answer; a second evaluator provides a sensitivity analysis. The models follow the supplied answer in 99.95% and 98.4% of trials. When that answer is benchmark-incorrect, compliant explanations still receive mean coherence scores of 0.694 and 0.642. On the same items and prompt frames, these scores are 0.038 and 0.066 higher than those of freely generated explanations. The secondary evaluator reproduces positive aggregate B--A shifts but reverses the benchmark-incorrect subset effect, underscoring evaluator dependence. These results show that judged explanatory coherence can increase after commitment to a benchmark-incorrect answer. ACTP therefore offers a controlled way to expose coherent post-hoc justification and motivates reporting answer correctness and explanation coherence separately. 

---
# Blink's Awakening: A Recipe for Fast Static Embedding Models 

**Authors**: Stéphan Tulkens, Thomas van Dongen  

**Link**: [PDF](https://arxiv.org/pdf/2612.40504)  

**Abstract**: Static embedding models represent a text as the mean of its token vectors. With no attention or feed-forward layers, they are orders of magnitude faster than transformer encoders while retaining strong retrieval and similarity performance. We present three static models: blink-8M (English, 7.7M parameters), blink-multilingual-64M (100+ languages, 64.0M parameters), and blink-code-16M (code retrieval, 16.0M parameters), all trained with the same recipe. For each model, we train a domain-specific greedy tokenizer, initialize the embeddings via teacher lookup with PCA and SIF weighting, distill sentence embeddings from a transformer teacher, train contrastively with in-batch and domain-matched hard negatives, and, finally, use model averaging. Across all three domains, the resulting models outperform existing similar-sized static embeddings on a variety of tasks. We also report cross-domain ablations examining which design choices transfer across modalities. 

---
# Obtaining objective labels and analysing annotator subjectivity by using a Rasch model for ordinal speech processing 

**Authors**: Jeremy H. M. Wong, Nancy F. Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.40484)  

**Abstract**: In datasets for subjective tasks, disagreement between annotators is often accommodated by recording annotations from multiple annotators for each datapoint. However, it is more convenient to train and evaluate models against a scalar reference. In ordinal tasks, where outputs follow a monotonic order, the standard approach of computing the scalar reference as either the mean, median, or majority vote of the multiple annotations does not consider the differing bias between groups of annotators and assumes linearity of the output. This paper proposes to compute the scalar reference using a Rasch model. This expresses differing annotator bias, avoids linear assumptions, and allows control of the set of confounding variables that should influence the reference. Demonstrations on MSP-Podcast emotion recognition and speechocean762 spoken language assessment show how to use the Rasch model to compute a scalar reference, analyse confounders in the dataset, and compare multiple trained models. 

---
# Beyond Predictive Confidence: First-Hit Attention Paths for Answer Error Detection 

**Authors**: Xiaoyan Lu, Jianwei Niu, Xinyu Zhang, Shasha Mo  

**Link**: [PDF](https://arxiv.org/pdf/2612.40479)  

**Abstract**: Large language models (LLMs) can generate highly confident yet unsupported answers in passage-grounded question answering. Detecting such errors remains challenging because predictive confidence alone provides little indication of whether an answer is grounded in the supplied passage. Existing single-generation detectors typically rely on surface probabilities, global internal statistics, or final-layer attention, overlooking how evidence access unfolds across layers. We model attention propagation on a two-dimensional token $\times$ layer graph and capture cross-layer evidence access via first-hit probabilities, measuring whether attention paths from answer predictions reach matched evidence spans at any layer. We propose Path-Supported Confidence (PSC), a training-free method for uncertainty quantification that combines attention-path support with predictive confidence in a single generation. Across three benchmarks and three model families, PSC achieves the best overall mean rank among single-generation methods, with first-hit scoring outperforming endpoint rollout by up to 38 AUROC points on RAGTruth. These findings suggest that attention-path support complements predictive confidence in detecting answer errors, particularly when models make highly confident predictions. 

---
# Transformer-Enhanced Quantum-Inspired Small-World Deep Echo State Network for Speech Emotion Recognition 

**Authors**: Hafiz Arslan Ramzan, Sadia Ramzan, Tehmina Kalsum, Dekhkonov Burkhon  

**Link**: [PDF](https://arxiv.org/pdf/2612.40426)  

**Abstract**: Speech Emotion Recognition (SER) enables empathetic and context-aware human-computer interaction, yet accurate recognition remains difficult because emotional expression is subtle and varies across speakers and recording conditions. This paper proposes the Transformer-Enhanced Quantum-Inspired Small-World Deep Echo State Network (TE-QSW-Deep-ESN). A Transformer encoder first converts Mel-Frequency Cepstral Coefficient (MFCC) sequences into context-aware embeddings that capture long-range temporal dependencies. These embeddings drive a multi-layer, quantum-inspired reservoir whose neurons are connected by a Newman-Watt-Strogatz (NWS) small-world topology. The reservoir is quantum-inspired in the sense that its neurons evolve as qubit-like complex amplitude states that are simulated on classical hardware; no quantum hardware is used and no quantum speed-up is claimed. Reservoir hyperparameters are tuned with Bayesian optimization, and data augmentation with the Synthetic Minority Over-sampling Technique (SMOTE) is used to counter class imbalance. On RAVDESS, Emo-DB, SAVEE and TESS, the model reaches weighted accuracies of 82.8%, 99.6%, 79.7% and 99.17%, respectively. Compared with the strongest previously reported reservoir-based result (Qubit SW Deep-ESN), this is an improvement of 0.06 to 4.25 percentage points in weighted accuracy, with the largest gains on the more difficult RAVDESS and SAVEE corpora and saturation on Emo-DB and TESS. We complement these results with cross-validated statistics, an extended ablation, a comparison of training objectives, a computational cost analysis, and robustness and cross-corpus experiments, and we discuss the limitations of the evaluation on small acted corpora. 

---
# A Survey on Knowledge Distillation of Vision-Language Models 

**Authors**: Hoang Tran Vuong, Dat Dao, Pham Khanh Chi, Minh-Phuc Truong, Quyen Tran, Linh Ngo Van, Thien Huu Nguyen, Thanh-Toan Do, Trung Le  

**Link**: [PDF](https://arxiv.org/pdf/2612.40399)  

**Abstract**: Vision-language models (VLMs) achieve strong multimodal performance but remain expensive to deploy. Knowledge distillation (KD) is an effective approach for compressing these models and transferring their capabilities to more efficient student models. While KD for large language models (LLMs) is already well surveyed, no existing work provides systematic coverage of KD for VLMs, where the addition of a visual modality introduces challenges that text-only distillation does not face. This paper presents the first dedicated survey of knowledge distillation for vision-language models. We propose a unified taxonomy that organizes methods along three orthogonal views: knowledge type, teacher accessibility, and structural compatibility, use it to organize methods across major VLM distillation settings. We also survey the associated datasets and evaluation protocols, identify open challenges and outline directions for future research. We further maintain a GitHub repository at this https URL to compile all surveyed papers, which we will actively update. 

---
# Continuous Diffusion Language Models Can Beat GPTs on Intelligence Tasks 

**Authors**: Yujian Chen, Hao Jiang, Mingzhi Zhang, Yimeng Chen, Guang Cheng, Weijian Luo, Tianyang Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40371)  

**Abstract**: Continuous diffusion language models (CDLMs) generate multiple text tokens by jointly denoising continuous token representation sequences. This multi-token prediction property distinguishes CDLMs from autoregressive (AR) GPT-style large language models, which generate one token at a time. In this paper, we show CDLMs can outperform the AR baseline without next-token prediction (NTP) verification. We adapt a pretrained Qwen3-0.6B checkpoint into \ours{} (Flow Mixture-of-Transformers), a double-stream architecture that pairs a causal prefix encoder with a dedicated Transformer for jointly denoising the continuous representations of the next token block. At inference, we introduce Intrinsic Adaptive Commitment (IAC) as a decoding strategy, which uses confidence along the denoising trajectory to decide how many leading tokens to commit. Without NTP verification, \ours{} with IAC achieves \textbf{\color{blue}52.44\%} pass@1 on HumanEval and \textbf{\color{blue}78.85\%} accuracy on GSM8K, surpassing Qwen-SFT (\textbf{\color{blue}50.61\%} and \textbf{\color{blue}78.01\%}, respectively), an AR baseline obtained by supervised fine-tuning the same checkpoint on the same instruction data. Moreover, a CDLM trained to beat AR on its own naturally serves as a strong drafter for speculative decoding. Trained at block size $B=64$ (10 denoising steps), \ours{} averages \textbf{\color{blue}15.97/13.98} accepted draft tokens per proposal on HumanEval/GSM8K under strict greedy verification with its own NTP head, and \textbf{\color{blue}28.33/25.78} under top-$p$ verification with single-token repair---revealing substantial parallel efficiency potential. 

---
# COVER-DDI: A Coverage-Stratified Evaluation of LLM-Based Drug-Drug Interaction Verification 

**Authors**: Yao Li, Zhuang Li, Minh-Vuong Nguyen, Mahsa Ghorbanali, Xikun Zhang, Fatemeh Shiri  

**Link**: [PDF](https://arxiv.org/pdf/2612.40359)  

**Abstract**: Knowledge graphs (KGs) increasingly ground LLM-based drug-drug interaction (DDI) verification, yet a missing relation may indicate no interaction or missing evidence. We propose COVER-DDI, a label-audited 931-pair benchmark spanning four DrugBank coverage regimes, to evaluate prediction and abstention across ten methods and five LLMs. A regime-only rule reaches held-out MCC 0.543, showing that aggregate scores mix discrimination with coverage-dependent label priors. Direct records raise recall of documented interactions, while known-entity/missing-relation cases remain difficult under the tested interventions. Without direct records, the coverage-aware probe lowers answered risk by selecting easier cases rather than improving predictions on shared cases. We report coverage and label priors, within-regime discrimination and prior baselines, answered-case and abstention-as-error scores, and comparisons on shared cases and at matched coverage. Code is available at \url{this https URL}. 

---
# Design and Evaluation of an On-Premises Verifiable AI Feedback System for Handwritten College English Writing 

**Authors**: Baorong Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40355)  

**Abstract**: Generative artificial intelligence has undermined authorship assumptions in digitally submitted essays, while commercial automated writing evaluation (AWE) platforms raise concerns over fees, opaque scoring, and data privacy. This paper presents an on-premises AI feedback system for handwritten College English writing. Timed in-class essays are batch-scanned, transcribed verbatim by a local vision-language model, and graded by a local large language model against the College English Test (CET) rubric to produce bilingual error annotations and targeted exercises. A three-tier quality-assurance pipeline of code verification, roster checks, and teacher arbitration prevents unvalidated outputs from reaching students. Across six batches in fall 2026 (808 submissions; 8,391 verified annotations), the system cut turnaround to the same day at near-zero marginal cost while intercepting hallucinated quotes in 26.7% of graded records (216/808) and resolving 262 of 808 pages via identity checks. A student survey (N = 84) showed positive user experience (UEQ-S +0.98, p < .001) and high usefulness (63.1%--76.2% top-two-box), while a modest SUS score (60.4) highlighted onboarding and mobile-usability needs. The complete prompt templates and implementation details are available on GitHub: this https URL. 

---
# Data-Centric Reward Model Debiasing via Annotation Auditing 

**Authors**: Lijinghua Zhang, Sixing Lu, Ge Li, Tian Xie, Hengrui Cai, Rui Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.40318)  

**Abstract**: Reinforcement learning from human feedback relies on reward models trained on annotated responses to capture preferences, but the annotations may systematically overemphasize superficial attributes such as response length or formatting. Such biases can propagate into learned rewards and contribute to reward hacking. While multi-aspect feedback offers finer-grained supervision and has been shown to improve reward-model robustness, it does not by itself eliminate biases in the annotation process. We further exploit the structure of multi-aspect feedback to audit annotation faithfulness using \textbf{Annotation Predictive Contrast} (AP-Contrast), the reduction in label prediction loss achieved by conditioning on the evaluation rubric. We calibrate and convert these contrasts into normalized weights for reward-model training. Extensive experiments show that reweighting weakens associations between learned rewards and multiple superficial response attributes, with aspect-dependent reductions that suggest sensitivity to the evaluation criterion. The resulting reward models also show improved robustness to misleading response cues while maintaining or improving general judging accuracy. 

---
# Beyond Consensus: Anchoring Self-Evolving Reasoning in Code Execution 

**Authors**: Qiyuan Chen, Yuze Zhao, Jiahe Chen, Yingda Chen, Jian Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40227)  

**Abstract**: Reinforcement learning with verifiable rewards has driven strong progress in mathematical reasoning, but self-evolving methods that generate their own problems lack reference answers. Existing frameworks rely on the Solver's majority vote for pseudo-labels; this signal often fails on hard boundary problems and trains the model on shared errors. To address this challenge, we propose Anchored Co-Evolution (ACE), a framework that grounds self-evolution in deterministic code execution rather than model consensus. In ACE, a frozen Coder writes a program for each generated question, and the framework uses this single artifact in three practical ways at no extra query cost: (1) establishing verified ground-truth labels through execution consensus, (2) guiding intermediate reasoning steps via privileged step reweighting, and (3) promoting curriculum diversity using code embeddings. Across four backbones, ACE achieves the highest average accuracy on seven math benchmarks and three general reasoning benchmarks, with steady multi-round improvements and no training collapse. 

---
# What Really Changes When a Language Model Unlearns a Skill? 

**Authors**: Sihang Zhao, Shaoyi Zheng, Jiahan Li, Zixuan Dong, Haoming Liu, Yuanhe Guo, Hongyi Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.40214)  

**Abstract**: When a language model unlearns a skill, an incorrect answer may reflect three distinct mechanisms: a failure to activate the skill's underlying computation in response to its name, suppression of the computation itself, or inhibition of the output of retained information. We ask which parts existing unlearning methods suppress. We teach OpenMath-Nemotron 1.5B and 7B eight synthetic arithmetic and lookup-table operators with known dependencies, and compare unlearned models with oracles trained without selected information. Gradient-ascent methods suppress an operator's name and computation and damage other skills; IdkDPO, PDU, and RMU mostly suppress only a rule's name. A skill sharing a suppressed computation falls with it, while a lookup that uses only part of its prerequisite's output can survive. Under forced decoding, IdkDPO and NPO models still strongly favor the suppressed values. To test whether values near chance persist, we unlearn two models whose tables share tens digits and draw units digits independently, then train each on the tens digits alone. In several runs starting near chance, this shared cue recovers each model's own units digits, which must come from what it kept. Training on an unrelated table does not. A model can thus pass free-generation and forced-decoding tests while storing what it was meant to forget. 

---
# FinDecide: Evaluating Decision Models for Korean Financial AI Services 

**Authors**: Mirae Kim, Seonghun Jeong, Youngjun Kwak, Youngjun Jo, Hyunchul Ahn, Seulgi Choi, Daehee Han, Hyunkyu Kim, Mansik Kim, Subin Kim, Yejin Lee, Yunseung Lee, Juyoung Oh, Jongseok Park, Junoh Park, Hyunseo Shin, Jungmin Son, Yeeun Yoo  

**Link**: [PDF](https://arxiv.org/pdf/2612.40210)  

**Abstract**: We present FinDecide, a systematic evaluation of decision models for Korean financial AI services. Despite the explosive growth of decision models, their capabilities and practical applicability in the Korean financial domain remain underexplored. FinDecide covers 12 datasets, eight of which were developed by KakaoBank's Financial Tech Lab, across 21 experimental settings. The evaluation spans both financial AI applications and their supporting tasks, such as smishing detection, retrieval quality assessment, and harmful query detection. We evaluate 20 decision models across text, image, and audio tasks and compare their accuracy, macro-F1, and latency with those of large language models (LLMs) in a zero-shot setting. Performance varies widely across tasks: no single decision model performs best on all of them, and neither proprietary nor Korean-specialized models show a consistent advantage. Decision models are generally faster than LLMs, and across text tasks, the best decision model comes close to the best proprietary LLM in both average accuracy (84.8% vs. 85.8%) and macro-F1 (82.2% vs. 84.1%). These findings suggest that decision models offer a practical starting point for new tasks, while task-specific models or LLMs may be needed where higher performance is required. Finally, we identify Korean financial knowledge as a key area for improvement, where most decision models still lag behind proprietary LLMs. 

---
# Make: Distributionally Robust Knowledge Editing under Multi-Agent Context Shift 

**Authors**: Taolin Zhang, Hanyu Wang, Weizhi Du, Tingyuan Hu, Jiuheng Wan, Jian Liao, Xiaofeng He, Chengyu Wang, Richang Hong  

**Link**: [PDF](https://arxiv.org/pdf/2612.40208)  

**Abstract**: Knowledge editing for large language models is usually developed and evaluated in isolated settings. In multi-agent systems, role instructions and peer messages change the retrieval context, and thus edits that succeed on clean prompts can fail during interaction. Editing every agent is one fix, but its cost grows with the number of roles. We instead study a setting in which only one designated agent is edited, and ask whether this single intervention can still improve system-level behavior. We identify the main failure mode as interaction-induced representation shift: multi-agent context changes the internal representation used to retrieve the edited fact and can weaken a standard edit. We propose MAKE (Multi-Agent Knowledge Editing), a two-stage framework for multi-agent knowledge editing. Conflicting Peer-Context Mining collects deployment-relevant contexts, and Wasserstein-robust multi-key editing enforces the target association on clean and contextual keys while minimizing a tractable upper bound on worst-case off-support activation. We also derive an off-support sensitivity bound for unseen contextual deviations. Experiments on two LLM families and three representative multi-agent architectures show large drops from isolated edit success to final system success for standard editors. MAKE improves multi-agent edit success and conflict robustness while maintaining competitive generalization and preservation under comparable computational cost. It also remains stable under sequential edits, achieving limited degradation of general-purpose capabilities. 

---
# Enhancing LLM Factuality for Structured Data 

**Authors**: Kellen Tan Cheng, Anna Lisa Gentile, Chad DeLuca  

**Link**: [PDF](https://arxiv.org/pdf/2612.40200)  

**Abstract**: Large language models (LLMs) are typically optimized to process and output high-quality unstructured text, demonstrating remarkable capabilities in a variety of natural language tasks. In many settings, ranging from general knowledge to specialized/proprietary domains, structured data is a key method to inject knowledge into LLMs. Improving the factuality of contemporary LLMs in these scenarios remains an open challenge, given their propensity to hallucinate or generate incorrect responses. In this work, we propose a methodology to enhance the factuality of LLMs when plugging in structured data. Specifically, we design a method for verbalizing structured data in a way that is presented to LLMs in longer context paragraphs, with a strong focus on generating sophisticated adversarial paragraphs that improve the LLM's resilience to hallucination and help detect factual errors in current solutions. 

---
# LiveDraft: Speculative Revision for Streaming Vision-Language Inference 

**Authors**: Pengan Chen, Kaisheng Zheng, Liang Hong, Lixia Yi, Jiayi Li, Ziqian Lin, Xinyuan Liu, Jiyue Jiang, Yu Li, Zhanqiu Zhang, Yiwen Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.40183)  

**Abstract**: Vision-language models (VLMs) are widely deployed on continuous visual streams for live video commentary, proactive assistance, and real-time control in dynamic graphical interfaces and games. Existing streaming VLMs perceive sequentially and write once: the trigger-then-decode loop decodes every update from scratch; each update costs a full serial decoding pass, and premature or redundant outputs accumulate. We introduce LiveDraft, a training-free inference framework that reformulates streaming vision-language inference as speculative revision through a verify-then-revise loop. LiveDraft keeps its current output as a revisable live draft, verifies it against each new observation in a single parallel forward pass, and regenerates it only when new evidence refutes it. Token-level verification detects localized refutations, self-speculative regeneration reuses the still-valid prefix as proposals accepted in parallel, and agreement-gated revision either revises the draft in place or commits it. Across three VLM backbones on streaming video commentary, LiveDraft achieves a 2.7-4.4x speed-up over a state-of-the-art streaming baseline at matched event coverage while improving accuracy, completeness, fluency, conciseness, and consistency. On interactive streaming agents, LiveDraft reduces per-task inference time by 48-56% for GUI agents and increases the interaction frame rate of real-time game agents by 1.86x with higher task success. Code is available at this https URL 

---
# When Models Prefer What Humans Strongly Reject: Revision in Open-Ended Domains 

**Authors**: Su Hyeong Lee, Jordan Fisher, Ben Levinstein  

**Link**: [PDF](https://arxiv.org/pdf/2612.40127)  

**Abstract**: AI systems increasingly use frontier language models both to improve an answer and to judge whether it improved. This couples the optimizer to an evaluator that may share its blind spots. We introduce SlopBench, a stress test for this failure mode in open-ended conceptual domains, where no binary verifier can determine whether a revision improved the answer. SlopBench follows 50 answers written by Opus 4.8 through sixteen rounds of recursive revision and evaluates them with five Claude-family and three GPT-family judges. After sixteen rounds, Claude judges choose the deeply revised endpoint over the initial essay in 98-100% of comparisons, while GPT judges do so in 69-86%. By contrast, humans choose the deeply revised endpoint in only 8.0% of judgments -- an overwhelming divergence from frontier model preferences. SlopBench shows that whole-essay critique-revision can create a powerful improvement signal for frontier model judges even as blinded humans overwhelmingly judge the resulting writing far worse and less useful. This reversal exposes a consequential blind spot in frontier model evaluation and a concrete target for calibration. We release the code and dataset publicly. 

---
# GraphRAG Without a Graph Database: Dual-Index Triplet Retrieval on a Standard Search Engine 

**Authors**: Yeongji Noh, Mintae Kim, Youngsub Han, Byoung-Ki Jeon, Sangyeob Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.40121)  

**Abstract**: Production RAG teams that already operate a text-search engine are reluctant to add a graph database just to get GraphRAG-style gains. We ask whether LLM-extracted (S,R,O) triplets can instead be stored as a second index in the same standard text-search engine and retrieved by the same hybrid pipeline (BM25 + dense + reranker) used for text, with no graph store or traversal algorithm. In an offline feasibility study on a fixed snapshot of a real 26K-document Korean customer-support corpus (not deployed to live traffic), the deciding variable is the delivery form: inlining the identical verbalized triplets into document bodies lowers retrieval below the text-only baseline, while indexing them separately raises recall@10 by +9.1pp on a 762-query gold set. Under the token-matched control the second index gains on four of five corpora and loses on ESCI (-0.69pp); we do not yet know what determines the size of the gain. On the industrial corpus, answer accuracy rises +4.6pp on average over four GPT-5.1 runs (+2.4 to +7.1pp, every run positive), at +0.3-0.9% retrieval latency; six open-weights runs average +3.9pp (sign test p=0.13), so the direction is consistent but the size is uncertain. On MultiHop-RAG, against HippoRAG2 with the same answer LLM and the same reranker, the dual index leads end-to-end by +1.82pp and +4.83pp with two answer LLMs; on HotpotQA there is no end-to-end gain, as retrieval is already near-saturated. 

---
# State in Plain Words: How Language Reshapes Work Across LLM Agent Handoffs 

**Authors**: Yiheng Sun, Huifei Wang, Yancheng Zhu, Zhenyu Li, Zebin Zhao, Yifan Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.40097)  

**Abstract**: LLM agents build on prior work, whether resuming their own tasks or collaborating with others. Natural language offers a flexible way to carry working state across stages. Yet even an agent with a perfect understanding of the past must decide what to carry forward before it knows what will matter next. Each handoff selects, compresses, and reorganizes information for the work ahead. Once the original records fall out of view, one stage's interpretation can become the evidence on which the next acts. Across 360 tasks from six public corpora, handoffs filter out noise but can also discard critical context. We detect unwarranted shifts in claim status in 16.8% of single-step handoffs. A requirement may become a suggestion, or an open question a conclusion. Even when all queried topics remain recoverable, agents reverse 32.7% of their full-record decisions. Across 15 controlled variations spanning four categories of natural-language interaction, we examine both what writers convey and how readers act on it. With the handoff text held fixed, readers follow a plan more often when it is presented as a commitment, yet overall accuracy barely changes. A handoff that supports a correct decision to wait can leave readers waiting even after the evidence warrants action. In structured handoffs, highlighting unresolved issues can help agents uphold restrictions but also discourage warranted action. Taken together, our findings show how natural language allows agents to carry work forward by reorganizing information and, in doing so, reshapes the very state on which future work depends. 

---
# What Matters Under a Token Budget? An Empirical Study of Conversational Memory Retrieval 

**Authors**: Keerthi Koneru, Sheethal Kumar, Ramesh Radhakrishnan  

**Link**: [PDF](https://arxiv.org/pdf/2612.40094)  

**Abstract**: Conversational assistants must select useful evidence from growing interaction histories without unnecessarily increasing inference cost. We study candidate availability, reranking, and memory representation under history-content budgets of 512--8192 tokens on LongMemEval and LoCoMo. In internally prespecified evaluations at 512 tokens, cross-encoder reranking of a hybrid top-50 candidate pool improves answer accuracy over selection from the full hybrid ranking by 22.6 percentage points (pp) on LongMemEval ($n=84$) and 11.0 pp on LoCoMo ($n=200$), without establishing an additional advantage from supervised fine-tuning over zero-shot reranking. On LoCoMo at 2048 tokens, the top-50 pool underfills its budget; post hoc expansion to top-100 improves accuracy from 60.0\% to 66.0\% and budget utilization from 76.7\% to 99.8\%. A post-review exploratory extension compares hybrid selection, zero-shot reranking, and fine-tuned reranking within shared candidate pools at 4096 and 8192 tokens. Zero-shot reranking improves annotated-evidence coverage in all four dataset--budget conditions and has positive answer-accuracy contrasts with confidence intervals excluding zero in two. The fine-tuned system has no observed accuracy advantage over zero-shot in any of the four conditions. Exploratory full-context and Mem0 OSS comparisons reveal benchmark-dependent accuracy--cost trade-offs. These findings distinguish candidate availability, delivered evidence, realized token usage, and downstream correctness. 

---
# Close Enough to Be Dangerous: Structural Shortcuts Behind Large Language Models' Knowledge of ICD Codes 

**Authors**: Kevin H. Guo, Chao Yan, Zhijun Yin, Bradley Malin  

**Link**: [PDF](https://arxiv.org/pdf/2612.40022)  

**Abstract**: Language models (LMs) are widely explored to assign and interpret the medical codes that underlie clinical documentation, billing, and research, but remain limited by inaccurate or imprecise coding. We investigate these failures and show that LMs' apparent familiarity with coding reflects structural shortcuts drawn from broad disease categories rather than knowledge of the lower-level subdivisions where clinical details reside. Specifically, we pair real codes with look-alike variants that substitute fictitious characters across hierarchical subdivision, category, and chapter levels, finding that models accept codes with fictitious subdivisions almost as often as real codes. Through activation patching, we provide mechanistic evidence that models rely primarily on category-level representations rather than subdivisions. In addition, we demonstrate how open-ended generation and chain-of-thought reasoning can exacerbate shortcuts, while common safeguards, from uncertainty monitoring to activation steering, may fail to reliably detect or mitigate them. Lastly, we demonstrate how such shortcuts may drive biases toward certain country-specific code sets over others. As LMs witness rapid adoption in healthcare, our work highlights the risk of subtle, shortcut-driven errors that may propagate across patient records, claims, and care, underscoring the need for more rigorous evaluation and localized safeguards in clinical deployment. 

---
# A Good Hunch: Search Agents Write Part of the Answer Before They See a Result 

**Authors**: Sriram Selvam, Anneswa Ghosh  

**Link**: [PDF](https://arxiv.org/pdf/2612.40000)  

**Abstract**: A search agent is expected to look up what it does not know. Often it arrives with a good hunch: a number from the answer. In 1,499 recorded sessions of four language models on everyday questions, the first queries, written before any result, contain a number from the question's gold answer in 34% to 61% of sessions, by model; chance is 5% to 10%. The search then hands the number back, whether or not the gold answer has it. Of the agents' numbers that are in the gold answer, 99% appear in the first results; of the others, 92%. This holds in all five forms in which our agents saw results, from page text to summaries. That a number comes back therefore says little. How widely it comes back says more: a number on over half of the pages shown is in the gold answer 88% of the time, and a number on a quarter of them or fewer 51%. Nine in ten of the gold numbers that agents bring reach the final answer. For the two costliest models, they make up 46% of the gold numbers that the answers state. These findings suggest that evaluations of search agents should distinguish information introduced by retrieval from candidate answers that the agent had already proposed before searching. 

---
# Grounded Entity-Attribute-Value Extraction from Operational Documents 

**Authors**: Yasmin Salehi, Neda Kordjazi, Mariam Dundua, Vishaal Kapoor, Evren Yortucboylu, Sarthak Ahuja, Rebecca Steinert  

**Link**: [PDF](https://arxiv.org/pdf/2612.39997)  

**Abstract**: Extracting reusable entity-attribute-value (EAV) records from operational documents requires locating the relevant text, associating the fields correctly, and avoiding extraction from passages that make no claim. We evaluate an encoder-based pipeline with a fine-tuned span highlighter, four grouping methods, and an optional classifier for rejecting nonclaim passages, on human-annotated technical documentation for a commercial cloud computing service. Across five paired seeds, the precision-constrained configuration with the highest validation F1 reaches $71.02 \pm 3.93$% precision, $58.68 \pm 1.83$% recall, and $64.19 \pm 1.46$ exact-EAV F1 on a test set containing claims and nonclaims. A policy-guided zero-shot LLM baseline reaches 57.14 exact-EAV F1 on the same test set. Rejecting passages classified as nonclaims increases mean test precision at the cost of recall. Diagnostic experiments that supply gold entity, attribute, and value spans improve mean F1 for three grouping methods but lower it for the fourth when model weights and decision rules remain fixed. 

---
# Who Grades the Answer? Judge Choice and Token Budgets in Medical Sycophancy Evaluation 

**Authors**: Juli Huang, Michael Li, Jillian Chang  

**Link**: [PDF](https://arxiv.org/pdf/2612.39972)  

**Abstract**: How much does a medical sycophancy score depend on who grades the answer and how long the model can respond? We evaluated Qwen3.5-2B before and after supervised fine-tuning on reference answers. We asked medical questions with and without a stated belief. At a limit of 1,024 tokens, we graded the same 700 answers from the pretrained model five ways. The share marked correct ranged from 21.0% to 73.9%. Changing the grading model shifted scores more than swapping the two rubrics we tested. At 256 tokens, 98.1% of pretrained answers and 88.4% of fine-tuned answers reached the limit. With a longer budget, the estimated gain from fine-tuning shrank under two graders and grew under a third. Evidence for this difference weakened when we excluded questions shared with training. After fine-tuning, graders flagged fewer unwarranted corrections of true beliefs. On Cancer-Myth, all three graders also credited the model with fewer corrections of false premises. Human raters have yet to assess these answers. 

---
# Look It Up: A Static Token Table Carries Most of a Routed FFN's Gain 

**Authors**: Daniel Zhang, Zheng Ma, Jiazhen Chen, Jiacheng Chen, Ali Ghodsi  

**Link**: [PDF](https://arxiv.org/pdf/2612.39962)  

**Abstract**: A language model can use context to choose how many and which groups of feed-forward units process each token. How much of the benefit can a new model recover if it knows only which groups each token type usually uses? We extract a lookup table from a trained router, discard the model weights and train a new model with the table fixed. On OpenWebText, the table recovers 85% of the router's reduction in validation loss over a 124M-parameter GPT-2 at comparable compute. When we exchange rows among tokens of equal width and similar frequency, recovery falls to 60%. Each group runs almost as often as before, yet, at our default learning rate, loss rises in all eight paired comparisons at 51M and 124M. At 51M, tables also transfer across seeds and corpora. These default-rate results suggest that a router learns a reusable pattern of parameter sharing, which a new model can use without contextual routing. Whether its value lies in sharing within layers or alignment across layers remains open. 

---
# Local Large Language Models on a Consumer Mac Approach Cloud Accuracy but Lag on Long Contexts 

**Authors**: Arman Sarvardin, Adiyet Yerlanuly  

**Link**: [PDF](https://arxiv.org/pdf/2612.39960)  

**Abstract**: Cloud LLMs send every prompt to a third party and charge per token, which is not acceptable for sensitive documents and is prohibitively expensive for large batch jobs. Work on quantization, memory management and edge inference has made local models viable, but this work is typically done in isolation with different hardware and test sets, so there is no real comparison of a local system against hosted models under the same set of requests. This paper sets out to close that gap on standard consumer hardware. We deployed a private, OpenAI-compatible MLX server on an Apple M4 Pro with 48 GB of unified memory, ran a pilot study with both a dense and a mixture-of-experts (MoE) model and then went on to evaluate three local and seven hosted configurations on the same 57 tasks (spanning mathematics, knowledge, instruction following, code, tool calling, refusals and retrieval from contexts of up to 32k tokens). The MoE model was 6x faster than the dense model at the same accuracy. The best local configuration got 55/56 of the graded tasks correct (the best hosted models got 56/56), and returned the first token in 0.19-0.35 s (all hosted models took 0.86-2.30 s). Hosted models were, however, 1.6-6.1x faster at generating text, and it took 70-89 s to answer a question on a 32k-token document locally compared to 2.0-3.7 s in the cloud. The results show that a single consumer machine can be a private assistant for short tasks at no cost per request, with the main limitation being long-context work. 

---
# Domain Robust, Fast, And Compact Neural Language Models 

**Authors**: Alexander Gerstenberger, Kazuki Irie, Pavel Golik, Eugen Beck, Hermann Ney  

**Link**: [PDF](https://arxiv.org/pdf/2612.39947)  

**Abstract**: Despite advances in neural language modeling, obtaining a good model on a large scale multi-domain dataset still remains a difficult task. We propose training methods for building neural language models for such a task, which are not only domain robust, but reasonable in model size and fast for evaluation. We combine knowledge distillation from pretrained domain expert language models with the noise contrastive estimation (NCE) loss. Knowledge distillation allows to train a single student model which is both compact and domain robust, while the use of NCE loss makes the model self-normalized, which enables fast evaluation. We conduct experiments on a large English multi-domain speech recognition dataset provided by AppTek. The resulting student model is of the size of one domain expert, while it gives similar perplexities as various teacher models on their expert domain; the model is self-normalized, allowing for 30% faster first pass decoding than the naive models which require the full soft- max computation, and finally it gives improvements of more than 8% relative in terms of word error rate over a large multidomain 4-gram count model trained on more than 10 B words. 

---
# ALET: Evaluating When and How to Call Tools in Turkish Conversations 

**Authors**: Can Bingöl, M. Ali Bayram  

**Link**: [PDF](https://arxiv.org/pdf/2612.39880)  

**Abstract**: ALET evaluates when and how language models call tools in 100 human-authored Turkish conversations covering 11 domains. We analyze 13,720 predictions from 28 configurations and 4,410 predictions from nine repeated runs. The primary Decision score excludes post-result stops, retaining 298 action decisions. On the 17-entry Turkish Function Calling Leaderboard (TFCL), Gemma-4-26B-A4B-it leads at 90.94%, but its 1.01-point advantage over Nemotron has a paired 95% interval of $[-1.93,4.17]$. Removing stops and then easy decisions widens median pairwise gaps (2.76, 3.69, 4.17 points) without increasing Holm-adjusted detections (50, 44, 43 of 136). Among the 14 configurations scoring at least 80% on the filtered Main metric, none of 91 contrasts survives correction on Decision or Main. Across three runs per model, 16--24 Decision positions vary in correctness, and MiMo and Nemotron exchange rank under different scoring rules. ALET highlights why aggregate scores should be accompanied by paired uncertainty, error profiles and repeat variability. 

---
# What Does Another Question Add? Speech Scores, Follow-up Items, and Interview Text at PHQ-9 Thresholds 

**Authors**: Jiaqi Xu, Xianghe Liu, Sun Tao, Siqi Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.39864)  

**Abstract**: When several people give the same answers on a short questionnaire, what additional information helps recover their full PHQ-9 score category? We examined a published speech score and follow-up questions in a retrospective replay of completed questionnaires from DAM. Among 152 people with identical answers about energy, self-worth and concentration, speech raised the area under the ROC curve (AUC) from 0.50 to 0.60 for a total score of at least 10. In the full test partition (4,195 people), a policy asking up to five questions averaged 4.07 items. Compared with three fixed questions plus speech, it reduced false negatives from 151 to 99 and false positives from 213 to 135. In a post hoc comparison at the same total item budget, a response-independent policy yielded an expected 189 false negatives and 125 false positives. We also tested whether highlighting these three symptoms helped classify Chinese interview transcripts from 1,275 MMPsy respondents. Participant-level cross-validation gave an AUC of 0.8410 for the full-text baseline and 0.8414 after weighting symptom-related passages (paired difference 0.0004, 95% interval -0.0019 to 0.0027). Follow-up answers helped recover questionnaire thresholds in DAM. In MMPsy, emphasizing language about the same symptoms added little to the full-text model. Both studies used questionnaire totals as their reference. 

---
# Is Multimodal Robustness Really Multimodal? Auditing and Matching Modality Utility under Text Degradation 

**Authors**: Tianqi Xia, Luyan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.39838)  

**Abstract**: Robust multimodal learning is commonly assessed by task performance under input degradation, yet similar errors can conceal different modality-use patterns. We identify this robustness-utility mismatch in multimodal sentiment analysis and introduce Robustness-Utility Matching via Interventions (RUMI). RUMI derives sample-wise supervision from the error differences between full, no-vision, and no-audio predictions of a fixed reference on the same degraded utterance. Visual-preservation and audio-restraint objectives, together with clean-path supervision, guide the backbone's native fusion predictor. On CMU-MOSI and CMU-MOSEI, RUMI improves degradation-adapted DCAF, with the largest gains under severe masking. Under matched training on three ASR transcript sources, RUMI outperforms both no-utility and randomized-selection controls. We also implement route-derived supervision on MMIM. Reference routes are discarded after training, retaining the original single-pass inference graph. Code: this https URL. 

---
# HandyMem: A Live Conversational Memory System for Edge Devices 

**Authors**: Jiayi Chen, Guiling Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.39825)  

**Abstract**: AI assistants on phones should keep their memory of past conversations on the device, for privacy and offline use. Most memory systems write that memory with a language model as the conversation unfolds, and on a phone that writer shares one chip and one battery with the model that answers. We present HandyMem, an on-device memory with no LLM calls on its write path: it stores raw turns, resolves relative dates with rules, reranks retrieved turns with a cross-encoder, and answers with one call of a 1.7B reader. It runs end to end on an Android phone, an iPhone and a Raspberry Pi 5. It is far cheaper than memory written by a local LLM and, at a small reader with full evidence, not shown to be less accurate. A new turn is searchable moments after it arrives, even while the phone is answering, and storing a session costs a few joules, a fraction of what three published LLM writers cost on the same phone. On LoCoMo and a held-out benchmark, HandyMem outperforms at least nine of eleven local configurations of published systems, and still most even when they get its date resolver, a key component. 

---
# PeerEval: An Open Toolkit and Leaderboard for Ranking LLMs by Peer Review 

**Authors**: Liqiang Jing, Xinya Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.39779)  

**Abstract**: Large language models (LLMs) are increasingly evaluated by other LLMs, but a single judge brings its own preferences into the ranking, including a strong preference for its own answers. We present PeerEval, an open toolkit and public leaderboard that ranks LLMs by peer review: every model answers the same questions, every model judges anonymous pairs of answers in both display orders, and the verdicts are aggregated with PRD Peer Rank, which weights each judge by how well its own answers are rated by its peers. PeerEval reports bootstrap confidence intervals, rank upper bounds and Elo-scale ratings, and diagnoses judge self-preference and position bias. It is available as a pip-installable package with a command-line interface for generating answers, judging and scoring, and as an interactive leaderboard. In a case study with seven models, three benchmarks and 40,156 pairwise judgments, every judge favors its own answers, by up to 36 percentage points, and peer weighting removes the influence of a judge that mostly follows display order. Against human votes from LMArena, the peer-weighted panel agrees with people more often than single judges and an unweighted panel. 

---
# Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning 

**Authors**: Abdelrahman Elsayed, Ahmed Heakl, Abdelrahman Shaker, Fahad Khan, Salman Khan  

**Link**: [PDF](https://arxiv.org/pdf/2612.41432)  

**Abstract**: Large language models (LLMs) can explain an algorithm far better than they can execute it themselves in text. Instead, we ask the LLM to write a single step of the algorithm into the weights of a block, and a looped transformer repeats the block as many times as the input needs. We call this looped weight-space programming. On Maze-Hard, a written transformer with 20K weights solves 100% of the test mazes, yet gradient descent on the same architecture solves 0%. Even with a 16x wider variant, trained with more computation than the strongest trained baselines, it still solves 0%. Because the loop repeats a single deterministic step, the written weights generalize far beyond the sizes they were checked on, up to a 100,000 x 100,000 maze. The same recipe carries to eight more benchmarks, where the written transformers reach 100% for only 1 to 37 US dollars in tokens each. We hope this work will encourage the use of written transformers as known solutions for testing optimization and interpretability methods. Code and weights are available at this https URL. 

---
# Memory in the Last Place: Stored Records for Coding Agents with a Bounded Net Loss 

**Authors**: Mehmet Iscan  

**Link**: [PDF](https://arxiv.org/pdf/2612.41406)  

**Abstract**: Large language model (LLM) coding agents retrieve records of earlier issues as memory. An unsuitable record can make an agent fail tasks it would solve alone. For agents with memory, known guarantees hold in expectation or with high probability, not in every run. In this study, a last-place memory rule with a prepaid loss account is developed. The LLM first works without memory. Only when all its attempts fail the tests is one record placed in a clean context for a last attempt, kept only if it passes. Last attempts share an account, whose budget covers the cost and worst-case harm of each until a person or hidden tests assess it. The rule was evaluated offline on outputs of Qwen3.5-4B and Qwen2.5-1.5B for 274 faulty MBPP+ and 108 HumanEvalFix functions. To test the gain on MBPP+, the larger LLM was given constructed records with the repair. Over another retry, the last attempt gained a net 0.461 solved functions per failed one (95% CI 0.346 to 0.576). Records only describing the fault gave the smaller LLM no such significant gain. To test the harm, it was given incorrect patches that tests mostly rejected. Any loss against stopping was below 0.05, but against another retry it was 0.082. In 400 streams replayed from 16 HumanEvalFix functions with incorrect patches that pass tests, a budget of 5 held the maximum net loss of the larger LLM to 4.0 functions, against 30.8 without one. Three properties are proved for any record, if assessments are correct, cost and harm are bounded, and no issue affects another. A solution that passed the tests is never replaced. While the budget lasts, even an oracle selector of the same retry or last attempt gains at most the cost of one per failed issue over making both, apart from test errors. In every run, the net loss of last attempts stays within the budget. Memory can add solutions within a preset loss limit, without learning which records to trust. 

---
# Cross-Carrier Composition Attacks: A Novel Attack Surface in Pluggable LLM Agent Harnesses 

**Authors**: Muchan Deng, Xiaoyu Zhang, Shuai Wang, Chao Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.41397)  

**Abstract**: A pluggable LLM agent harness extends its capabilities with third-party components from different carriers, namely skills, memory, and MCP tools. Prior work has proposed defenses for such components, but most apply to a single carrier. In this paper, we reveal cross-carrier composition attacks, a new class of threats in which two modified components from different carriers each pass their own security review and cause no violation individually, yet violate a security boundary when used together in a single task. To study this attack surface systematically, we specify the threat model and build CrossCraft, an automated red-teaming framework. CrossCraft decomposes a target violation into complementary parts and embeds them in existing components from two different carriers. It further maintains a generation memory that accumulates validation feedback to guide later attempts. Across all three carrier pairings, the attacks constructed by CrossCraft succeed in 50.8% of the runs on a held-out model, both components of every pair evade the state-of-the-art detectors for their carriers, and the completion rate of the modified components on their original tasks drops by only 2.8% in absolute terms. We therefore call on the community to recognize this emerging attack surface and develop defenses against harmful interactions across carriers. 

---
# Patch-Conditioned Regression Recovery from Partial Success in Coding Agents 

**Authors**: Lang Hong Nguyet Anh, Ho Viet Duc Luong  

**Link**: [PDF](https://arxiv.org/pdf/2612.41320)  

**Abstract**: Autonomous coding agents are typically evaluated by whether they ultimately produce a patch that resolves a software issue. Yet an agent may reach an intermediate state that is neither a complete failure nor a correct solution: its edit can fix the requested behavior while introducing regressions in functionality that previously worked. We study recovery from such states through Patch-Conditioned Regression Recovery (PCRR), where an agent must repair the introduced regression without undoing the target fix already achieved. We introduce Repair-the-Repair, a benchmark of 67 behaviorally verified partial-success states spanning 43 SWE-bench issues, constructed from naturally occurring coding-agent outputs and execution trajectories. Across three model families and two recovery conditions, complete recovery remains difficult, with Recovery@1 ranging from only 11.9% to 23.9%. Recovery failures are also structured: models more often preserve the target fix while leaving the regression unresolved than repair the regression at the cost of losing the fix. Explicitly exposing the two recovery obligations consistently increases regression repair, but its effect on target preservation and complete recovery is model dependent. Finally, 14 issues contain multiple verified PCRR states, enabling controlled analysis of candidate-state dependence. Recovery outcomes frequently differ across states for the same issue, and behavioral divergence remains even after restricting analysis to applicable recovery edits. These results show that post-action recoverability depends not only on the software issue but also on the intermediate state created by the agent, motivating agent resilience as a complementary dimension of coding-agent evaluation. 

---
# MurdokuBench: Interactive Multimodal Reasoning with Verifiable Solutions 

**Authors**: Kefei Yan, Ziyi Yang, Hanlong Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.41301)  

**Abstract**: Can an agent solve the same logic puzzle from a floor plan and from a written description of it? MurdokuBench pairs these views on 1,000 puzzles and includes 60 larger text puzzles. Agents can inspect and edit the board and run code. They must place every person correctly and identify the culprit. Three models solved 98.1-98.7% of the paired puzzles in a text interface and 47.3-71.0% in a screenshot interface. On 160 medium and hard puzzles, adding an accurate description to the first screenshot raised solve rates by 33-59 percentage points. Adding the model's own transcription changed solve rates by +3.75 points for Qwen3.8 and -2.50 for Qwen4. Both 95% paired intervals included zero. In a retrospective audit, a solver checked whether each transcribed board still had the same unique solution. Relative to the original screenshot runs, Qwen3.8 solved 18 more puzzles when its transcription preserved the original solution and 12 fewer when it did not. For Qwen4 the differences were +9 and -13. When no usable board could be built, we reused the screenshot result. Qwen3.8 showed a similar split against padding of comparable length. 

---
# Silicon Politics: Predicting the Referendum Votes of Swiss Parliamentarians and Voters from Their Posts 

**Authors**: Raymond Duch, Laurenz Guenther, Raymond Low  

**Link**: [PDF](https://arxiv.org/pdf/2612.41197)  

**Abstract**: Whether politicians share the views of the people they represent is a founding question of the study of representation, but politicians and voters are rarely measured on the same scale. We build a digital twin of each politician and voter (a language model conditioned on their public posts) and measure their policy positions with one instrument, checking the measurements against recorded behaviour on identical choices. Swiss referendums make this possible: members of parliament cast recorded votes on each proposal months before the electorate decides it. The two sides supply two different pre-registered tests. For 146 members of the National Council, whose votes are individually recorded, the models correctly predicted 83 and 86 per cent of 1,371 votes on ten proposals, 12 to 15 percentage points better than the pre-registered benchmark. For 654 ordinary voters, whose ballots are secret, the models' answers were weighted to the electorate and deposited as forecasts the day before three national ballots; the two models that answered every question missed the official results by 5 to 8 percentage points, against 2 to 4 for published polls. Before the ballot, the forecasts pointed to the proposal with the largest gap between chamber and electorate. 

---
# GeoMo: Geometry Is Enough for Camera-Motion Recognition 

**Authors**: Zeteng Lin, Xihui Wu, Mengyuan Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.41154)  

**Abstract**: Camera motion was first recognised by measuring it, with structure from motion and SLAM. On CameraBench the best of these, MegaSaM, reaches only 58.2 mAP. The field then moved to vision-language models (VLMs) fine-tuned on camera-motion questions. Since then, feed-forward 3D models have learned to recover depth and camera pose from ordinary video. Recent benchmarks also provide fine-grained labelled clips to train on. The VLMs use these tools only indirectly. They can still confuse motions distinguished by parallax. On rendered pairs that differ only in parallax, such as a pan and a truck, they answer with the look-alike twin on 34 to 41% of questions. We therefore drop the language model. GeoMo measures optical flow, point tracks and the camera trajectory of the frozen 3D model DA3, and reads them with one temporal convolution. Against eleven VLMs it is best on four benchmarks. It scores 87.8 on ShotBench camera movement, 15.6 points over the best VLM. It scores 88.9 on the held-out CineTechBench and 82.7 mAP on CameraBench, gains of 13.6 and 29.0. It confuses the twins on 12.1% of questions. It also has 9 to 22 times fewer parameters than the VLMs. 

---
# Do Critical Questions Improve Argument Evaluation? An Experimental Study 

**Authors**: Blanca Calvo Figueras, Ramon Ruiz-Dolz, Clara Seyfried, Rodrigo Agerri  

**Link**: [PDF](https://arxiv.org/pdf/2612.41090)  

**Abstract**: Artificial Intelligence (AI) systems increasingly support cognitive tasks, raising the challenge of designing systems that augment rather than replace human reasoning. We investigate this challenge by drawing on critical questions (CQs): cognitive tools from argumentation theory that support human reasoners by identifying potential weaknesses in arguments. Rather than producing judgments on users' behalf, our approach supports reflective reasoning by suggesting CQs while leaving the evaluation itself to the user. We report a three-phase experiment (N=201) examining whether suggesting CQs improves argument strength assessment and whether this improves participants' ability to formulate CQs independently. Results show that critical questioning significantly improves argument strength assessment, whether formulated by users or suggested by the system. However, participants struggled to formulate CQs on their own, with only 38.13% of their initial questions being critical. Moreover, interacting with suggested CQs produced no clear improvement in the ability to generate CQs, with only small gains observed among participants with higher education. These findings suggest critical questioning is an effective tool for argument evaluation, but learning to formulate such questions independently remains difficult. More broadly, our findings support the design of AI systems that guide rather than replace human judgment, an approach that may help foster reasoned discussion, improve fallacy detection, and increase resilience to misinformation. 

---
# Clarification Timing under a Fixed Search Budget 

**Authors**: Zhimei Chen, Mu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.41080)  

**Abstract**: Top-leading solutions for deep search let an agent issue many searches on behalf of a user and return a grounded answer, and increasingly let it ask a clarifying question when a request admits several readings. The agent must then decide when to ask: before the first search, or after a round of exploration, on the presumption that what it finds will make the question better informed. Whether this presumption holds matters, because searches and user turns are both metered, and exploration draws on the same budget that later has to find the evidence for the reading the user holds. However, a search queries the corpus and not the user. When the agent and the user share a prior over readings, search results show which readings have retrievable evidence and say nothing about which one the user means. In end-to-end evaluations the moment of asking changes together with the model, the question and the number of searches, so its effect stays confounded. To solve this problem, we present Onset, a controlled protocol that moves one yes/no clarifying question along a fixed search budget and holds everything else constant, using real ambiguous questions, a static corpus of real web-search snippets, a preset oracle answerer and exact evaluation over the hidden intent. On 792 test questions with four searches, asking first raises success from 0.283 to 0.446, and asking after three searches gives up 0.016 of this gain, all of it through lost evidence. With a free question and a uniform prior the loss is no longer detectable at eight searches, and in an exploratory subgroup analysis it reverses for questions with four or more readings. The experiment involves no language model and no human, and characterizes the decision rather than any deployed agent. Our protocol also provides insights into budgeting user interaction in agentic search, and its code and results will be released. 

---
# Nesterov Policy Optimization 

**Authors**: Yuzhong Zhao, Lingjie Jiang, Yilin Jia, Xun Wu, Daixuan Cheng, Tengchao Lv, Zhiliang Peng, Shaohan Huang, Li Dong, Lei Cui, Furu Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.41057)  

**Abstract**: Reinforcement learning (RL) with verifiable rewards substantially improves the reasoning ability of large language models (LLMs), yet realistic off-policy training, characterized by asynchronous rollouts, policy staleness, and training-inference mismatch, exposes a sharp trade-off between advancing task-specific capability and preserving general capability (measured by perplexity on general pre-training text). In this regime, widely used algorithms such as GRPO and Score Centering variants suffer severe instability: task accuracy collapses while general-text perplexity drifts substantially. To maximize task-specific gains while keeping general capability intact, we propose Nesterov Policy Optimization (NPO), an off-policy RL algorithm derived from Policy Mirror Descent with a Nesterov-updated anchor policy. This anchor uses slow parameter averaging to damp short-term drift and lookahead to track the current policy. By regularizing updates toward this moving anchor, our ratio-free mirror-descent objective stabilizes learning from stale, mismatched rollouts. Across reasoning and multi-environment agentic RL benchmarks under FP4 asynchronous training, NPO prevents collapse, substantially improves task accuracy over strong off-policy baselines, and keeps general-text perplexity close to the base model, offering a simple, principled path to high-reward, low-forgetting LLM RL in realistic off-policy settings. Code is available at this https URL. 

---
# Creating Music as a Go Player: a Process Reward Model of Music Generation 

**Authors**: Ziya Zhou, Hongrui Wang, Haotian Zhou, Jiahao Pan, Bei Liu, Zecheng Li, Jing Li, Jiaxin Yang, Wei Xue, Yike Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.41009)  

**Abstract**: Evaluating and aligning music generation systems remains challenged by the gap between static, outcome-level labels and the intrinsically dynamic, process-dependent nature of musical quality. Existing post-training methods rely primarily on coarse global rewards, restricting fine-grained policy optimization and leaving models incapable of localized error correction. Inspired by value function temporal difference (TD) learning in computer Go (e.g., AlphaGo)--where dense intermediate values are derived from sparse outcomes--we introduce MusicGo, a process reward model that assigns dense temporal rewards to partial musical sequences. By framing process reward estimation as predicting the likelihood that a prefix leads to a high-quality completion within a TD framework, MusicGo converts sparse track-level preferences into fine-grained process supervision with minimal human process annotations. Correspondingly, we release MusPR, the first dataset for training and validating process reward models in music generation. Furthermore, we evaluate MusicGo in offline and online reinforcement learning settings and present PassGRPO (Passage-level Group Relative Policy Optimization), an enhanced GRPO variant that executes policy updates at passage granularity to produce structurally coherent generations. By establishing frame-level reward diagnostics and passage-wise gradient updating, our framework lays a precedent for targeted music revision, localized inpainting, and fine-grained interactive editing. 

---
# OneCritic: Unified Video Generation Evaluation via Self-Evolving Harnesses and Verifiable RL 

**Authors**: Hongyi Fu, Bin Wen, Kai Cheng, Haonan Fan, Changyi Liu, Zeyu Wang, Xuanyu Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.40984)  

**Abstract**: Building a unified critic for omni-modal video generation (multi-shot clips synthesized from text, reference images, reference videos, and audio) faces a dual non-stationarity: evolving diffusion generators shift defect modes, while downstream applications change evaluation rules. Prompt-driven workflows stay bounded by frozen multimodal LLM (MLLM) perception and bloat into scaffolds. Per-criterion reward models incur steep labeling costs and turn obsolete as label systems change. We present OneCritic, a self-evolving evaluation system built around a bidirectional harness-RL flywheel. On the harness side, OneCritic replaces monolithic judging with agentic context extraction, partition routing, global temporal recall, tool-augmented verification, and policy-decoupled adjudication over one auditable evidence format. Separating runtime-enforced orchestration from editable knowledge enables dual-sandbox controlled recursive self-improvement (RSI) to evolve topology, tools, and boundaries via first-failing-step attribution. On the RL side, unified verifiable RL via evidence-set matching counters reward hacking and long-horizon gradient noise: joint semantic and spatio-temporal verification rejects right verdicts backed by drifted evidence, and group-relative optimization from frozen shared-anchor prefixes focuses gradients on recall and verification. Co-evolution is asymmetric: Cycle 1 RSI adds defensive clauses, tools, and few-shot scaffolds under frozen backbones, whereas once RL internalizes defect perception and decision boundaries, Cycle 2 reverses RSI to streamline prompts, prune calls, and cut token usage. Across 21 production visual and audio criteria, OneCritic narrows cross-backbone gaps without training, lifts our foundation model past closed frontier backbones on seven RL-trained visual criteria, and runs at scale in KlingAI's data and evaluation pipelines. 

---
# SURCO: Survivor Compensation for Recurrent State Pruning of State Space Models 

**Authors**: Apurba Prasad Padhy, Fernando Camacho, Saibal Mukhopadhyay  

**Link**: [PDF](https://arxiv.org/pdf/2612.40980)  

**Abstract**: State-space language models replace a growing KV cache with a fixed-size recurrent state, but this state can still become a substantial inference cost at scale. Recent state-pruning methods show that the recurrent state dimension can be reduced considerably while retaining useful model quality, making state pruning a direct lever for reducing inference cost. We study an orthogonal question: once a pruning mask and state budget are fixed, can the surviving states be re-optimized to im- prove accuracy? We introduce SURCO, a training-free framework that augments recurrent-state pruning with survivor compensation and layer-wise state allocation. Using the exact additive decomposition of Mamba-3 outputs, SURCO constructs an output-space Gram matrix from realized state responses, ranks pruning units by conditional necessity, and, after the complete pruning mask is fixed, solves a closed- form least-squares problem that reweights the surviving readouts to reconstruct the dense layer response. The resulting scalar gains are folded into the existing readout parameters and add no decode-time operation. At 50% state removal on Mamba-3 SISO/MIMO, SURCO outperforms by 2-6% accuracy (varying model sizes) im- provement from prior pruning methods. We further evaluate the complete method across Mamba-3 MIMO/SISO and Mamba 2 on long context. When the reduced state is physically materialized, 50% state removal on Mamba-3 SISO-443M yields 1.72 x higher batch-256 throughput and 38% lower peak memory. improves the quality retained at a fixed recurrent-state budget without giving up the systems benefits of state pruning. 

---
# A Cost Audit of Model Calls, Consensus and Review in an Open-Source Agent System 

**Authors**: Aaron Shen, Alfred Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.40969)  

**Abstract**: We ask what the additional model calls of one open-source agent system contribute to an answer, and whether the collaboration of several agents is worth its cost. We describe the system from its source code and measure it on 960 MMLU-Pro questions (multiple choice, without tools) with Claude, GPT and Kimi models, running each group once. An agent costs 1.3 to 2.9 times as much as the direct call to the same model and is not detectably more accurate than that call. The source leads us to expect this: of the three to four model calls of a request, only one produces the reply, and it receives no text from the others. A consensus of three agents or a review of one agent by another costs 3.5 to 4.5 times as much as the direct call to the Claude model. The 95% intervals of their differences from a single Claude call (87.1% correct on average over six runs) include zero and exclude a gain of more than 1.9 points. A Claude reviewer raises the accuracy of a Kimi agent from 80.0% to 87.7% but reaches 87.3% without the Kimi reply. On 95 two-statement questions divided between two agents, the pair answers 92.6% correctly, against 93.7% for a single call with both statements. With two of the three model configurations, the system cannot use the output of its chain-of-thought call, and no error is reported. After a member fails, the consensus pattern reports success even if the two remaining members disagree. We recommend that reports on agent systems state what reaches the prompt that produces the reply, give cost per phase, compare a review with the reviewer alone, and test the failure of a member. 

---
# Improving DiskANN Search Throughput with Residual Quantization, Query-Dependent Entry Points, and Block Reuse 

**Authors**: Denis Zubarev, Dmitry Devyatkin, Sergey Volkov, Alexander Naumchev, Ilya Sochenkov  

**Link**: [PDF](https://arxiv.org/pdf/2612.40938)  

**Abstract**: DiskANN enables approximate nearest neighbor search on datasets that exceed main memory capacity by storing the search graph on disk. We present a set of complementary extensions to DiskANN to improve search throughput, with a focus on offline batch processing. We combine residual quantization, which improves candidate distance estimates without increasing the per-vector code size, with query-dependent entry points that allow search to bypass the initial traversal from a medoid. We also implement locality-aware block placement and two strategies for reusing retrieved nodes: query-local caching and immediate neighborhood expansion. We add support for larger blocks and additional lightweight on-disk vector codecs to fit more nodes per block and increase opportunities for reuse. We integrate asynchronous I/O into the search loop to help offset the additional computational cost by overlapping traversal with disk reads. We evaluate combined configurations against corresponding DiskANN baselines on four datasets containing up to one billion vectors, using graphs constructed with Vamana and CAGRA. Even with the original disk layout, the enhanced traversal configuration reduces logical reads per query by approximately 15-44%. At dataset-specific recall@10 targets, the selected configurations achieve 1.45-3.11x the throughput of their baselines on Vamana-built graphs and 1.56-3.63x on CAGRA-built graphs. We publicly release our implementation, benchmark framework, configurations, and experimental results. 

---
# SherryOmni: How Far Can One GPU Take You? Parameter-Efficient Adaptation of Qwen4 for Spoken Dialogue 

**Authors**: José Carlos García Ortega, Marta Barea-Sepúlveda  

**Link**: [PDF](https://arxiv.org/pdf/2612.40932)  

**Abstract**: Can a model answer spoken reasoning questions yet misunderstand "What is your name?" We adapted 14.95 million speech interface parameters on one RTX PRO 6000 Blackwell GPU, keeping a previously adapted Qwen4-35B-A3B frozen. SherryOmni 1.0 processes continuous speech without an intermediate transcript and voices only the visible answer. The BF16, FP8 and NVFP4 builds share the final acoustic checkpoint, transfer210 at step 1,000. At low reasoning effort the first BF16 run answered 938/1,000 BBH, 418/455 OpenBookQA and 234/300 MMSU development questions correctly in native vLLM-Omni. On 273 additional Spanish banking requests, it classified 262 correctly from speech and 263 from text. Before fusion, preserving text and audio order raised BBH from 771 to 933 correct with the same weights. In a separate matched comparison, NVFP4 reduced storage by 54.4% but scored 920/1,000 on BBH versus 937/1,000 for BF16. Short utterances remained difficult. Low effort improved two short probes but raised median text completion time from 183 to 580 ms. In three scripted browser turns, playback began 1.39 to 2.41 seconds after speech ended. On eight synthetic weather requests, function selection improved from four to eight correct, with seven exact city matches. These diagnostics do not establish broad gains. 

---
# Reinforcement Learning from Outcomes Underpays Checking Evidence and Withholding Rare Forbidden Actions in Tool-Using Agents 

**Authors**: Yannick Limmer  

**Link**: [PDF](https://arxiv.org/pdf/2612.40924)  

**Abstract**: Motivated by reports of tool-using agents acting without permission, we study why such failures can persist even when training rewards only compliant outcomes. In paired simulations where one record determines whether to act or seek approval, we prove that the violation rate on denied requests is at least the fraction of authorized requests completed successfully without checking. Yet a correct guess earns as much as a decision based on evidence, and rare denials give the agent few opportunities to learn when to stop. Replaying the same tool calls under both conditions identifies informative checks that we can reward or insert into other training episodes. On DojoGrant, 8/32 runs of tuned Group Relative Policy Optimization (GRPO) failed to check consistently, compared with none when we inserted checks from peer episodes. Reducing the share of denied training requests from half to 0.05 raised violation risk in all 5 settings across 4 model families, mainly because agents acted despite evidence of denial. Giving denied requests more weight in GRPO partially reversed this increase. 

---
# How Many Bits Does Intelligence Need? A Three-Term First-Principles Law Connecting Bit-Plane Arithmetic, Fisher Water-Filling, and Decision Flips 

**Authors**: Keyao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40897)  

**Abstract**: Low-bit LLM quantization faces two confounded obstacles: non-associative floating-point accumulation drifts across batch sizes, parallel splits, and hardware, while aggregate accuracy masks 5%--15% per-sample decision flips even when |Delta Acc| < 1 pp. We decouple computation drift from representation loss via associative fixed-point integer accumulation (Q32, KL_compute = 0) over columnar, hole-free Radix-16 INT4 bit-planes, deriving a closed-form Three-Term Master Law for the minimum average bit-width b*(M, eps) bounding correctness flips by eps: b*(M, eps) = (1/2) log_2 C_fmt + (1/2) log_2(N \tilde{\lambda}(M)) + log_2(\kappa_corr(M) / eps). This unifies: (i) encoding efficiency C_fmt (FP4_E2M1 leads INT4 by 0.8--3.3 dB on 1-slice Gaussians, whereas hole-free 2-slice INT4 beats 2-slice FP4 by +4.8--12.3 dB and holey symmetric INT4 by +1.1--3.1 dB); (ii) Fisher curvature \tilde{\lambda}(M) with KKT water-filling over zero-copy S in {1, 2} planes; and (iii) margin geometry \kappa_corr(M) (accuracy converges as O(KL) under Lipschitz balance while flips decay as O(KL^{1/2})). With zero fitted parameters: (1) a pre-registered N=80,000 blind test hits 0.486% and 0.483% flips vs. 0.500% target, saving 1.193 bits/param; (2) across 6 open LLMs x full 14,042 MMLU x 7 bit-widths (1.26M arm evals), 6/6 models obey KL^{1/2} (R^2_log = 0.994--0.9997, flip drop 8.77x = sqrt(76.9x)), and exact diagonal Fisher water-filling raises strictly held-out end-to-end R^2_e2e from negative (-1.20 to +0.41) to 0.986--0.9975 on 4/6 models (0.849 on 0.8B; shape 0.964 on Qwen3-8B), cutting KL 4.7x--22.0x at lower bit-width; (3) paired GSM8K (2,638 items) confirms 1-slice degrades accuracy (p < 0.04) while 2-slice removes detectable loss (p > 0.24). A 1-file CPU script reproduces core checks in 6s. 

---
# Thinking with Metacognition: Rebalanced Exploration-Exploitation in LLMs 

**Authors**: Guilong Li, Qionghua Liao, Yihong Tang, Junlin He, Binyu Yang, Chunyu Wei, Yuhuan Lu, Lijun Sun, Wei Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.40806)  

**Abstract**: Even with recent advances in reasoning capabilities, large language models (LLMs) often exhibit greedy behavior when faced with the exploration$\unicode{x2013}$exploitation (EE) dilemma, prematurely committing to the option with the highest estimated value despite substantial remaining uncertainty. To investigate the underlying mechanisms, we adapt a computational model to quantify LLM choice behavior across three bandit settings with human reference. Across ten LLMs, we find that markedly greater sensitivity to value is what most distinguishes LLMs from humans, who engage in exploration more frequently. Moreover, native reasoning (i.e., Thinking mode) is generally found to give rise to or exacerbate this difference, suggesting that humans and LLMs differ substantially in their cognitive and decision-making processes. We therefore conduct further analysis of reasoning traces, revealing that LLMs frequently translate value comparisons directly into choices. This ``value-to-action'' shortcut suggests insufficient engagement in metacognition$\unicode{x2014}$evaluating the reliability of one's own judgments and regulating the extent to which they guide choice$\unicode{x2014}$which has been linked to exploration in humans. Motivated by this finding, we introduce lightweight prompts to scaffold metacognitive monitoring (e.g., assessing confidence) and control within LLMs' own reasoning. Experiments show that these prompts trigger metacognitive processes and systematically reshape LLMs' EE behavior. Specifically, LLMs engage in early uncertainty-directed exploration and adaptively shift to better-informed exploitation as uncertainty declines and the potential gains from further exploration diminish. This adaptive strategy persists in the tested four- and five-arm tasks and, over these longer horizons, yields substantial gains in optimal-arm selection rates and cumulative reward. 

---
# Large Language Models 

**Authors**: Milad Vazan  

**Link**: [PDF](https://arxiv.org/pdf/2612.40786)  

**Abstract**: This book grew out of the lecture notes for the course \emph{Large Language Models}, an undergraduate course offered in the Department of Computer and Data Science, Faculty of Mathematical Science, Shahid Beheshti University, Tehran, Iran. Because the notes ended up covering a large amount of material, I decided to turn them into a book. 

---
# Ask It Differently, Get a Different Verdict: How Rewording Steers the Business Judgments of Large Language Models 

**Authors**: Michele Grazioli, Giovanni Cugliari  

**Link**: [PDF](https://arxiv.org/pdf/2612.40778)  

**Abstract**: (1665 caratteri; limite 1920) Do language models' business judgments depend on how the question is phrased? In a preregistered experiment, 20 models received eight open business judgments, each in ten fact-preserving rewordings in English and ten in Italian, 100 times per rewording (320,000 calls). Rewordings changed the rate of favourable verdicts beyond sampling noise in 61% of model-scenario-language units, meeting the preregistered criterion (H1); the median gap between the most and the least favourable rewording was 39 percentage points, against 13 expected from noise, and a crossed random-effects model found wording effects in all 20 models. Language effects were specific rather than systematic (H2 not supported), and newer models were not more robust, although equivalence could not be established (H3 inconclusive). Exploratory analyses show that wording is a hidden lever. The rewording most favourable on one model raised the favourable rate of the other 19 by 8 points (95% CI 5-11; noise alone, below 1), so whoever phrases a request can tilt the verdict without changing a fact. Repetition does not reveal this: when 100 repetitions of one rewording agreed at least 90% of the time, another rewording still reversed the majority verdict in 8% of cases, against none expected from noise. Single-wording studies are misled: with one rewording per language, 70% of simulated studies found language effects in most models in two or more scenarios, against one scenario with all rewordings. We release the labelled responses as BizVerdicts-320k. Studies and systems that elicit judgments from language models should sample several wordings and report the variance between them. 

---
# The Ontology Bound: Measuring What Evaluations of Enterprise LLM Agents Can Detect 

**Authors**: Rinaldo Festa, Giovanni Cugliari  

**Link**: [PDF](https://arxiv.org/pdf/2612.40776)  

**Abstract**: Benchmarks for language-model agents on enterprise data are hand-written, saturate quickly, and do not state which errors they can detect. We argue that this capability is fixed by the ontology an evaluation is built from, and formulate the ontology bound: an evaluation detects only the agent errors its ontology can describe. Evalogy, an open instrument, derives test suites by fixed rules from a typed ontology of structure, behaviour and governance, generates a synthetic organisation with field-level lineage, and grades agents deterministically, with a cause for every failure. Because the suite of a reduced, outdated or agent-built ontology is a restriction of the reference suite, lost detections are measured on one stored run against random-removal controls, as in mutation analysis. On a hand-written predecessor suite, 8 of 17 model arms reach 100% strict pass^3 and no pair among the top nine differs significantly. On a 299-probe derived suite, seven fixed strategies fail only in the families governed by the elements they ignore, and 23 of 36 class ablations lose significantly more detections than chance, each one removing probes governed by a rule the strategy ignores. In a preregistered panel of five models, giving the ontology to the agent produced no relevant benefit; an exploratory re-scoring after a scorer defect suggests gains of 11 to 16 points for three models. 

---
# Does Sparse Attention Fail the Heads That Copy? 

**Authors**: Rivujit Das, Srirupa Datta  

**Link**: [PDF](https://arxiv.org/pdf/2612.40731)  

**Abstract**: Sparse attention makes long inputs cheaper by letting each token read only a small number of earlier tokens. DeepSeek Sparse Attention (DSA), used in recent large open models, chooses these tokens with a small network, the indexer, trained to mimic the model's full attention. All attention heads in a layer then read the same chosen tokens. However, a few heads do specialised jobs, such as induction heads, which copy a pattern seen earlier in the text. Tokens chosen to suit all heads together can miss the ones these heads need, and perplexity, the usual check, cannot detect this. We propose a test that compares the indexer's choices with the best possible choices, and measures how much accuracy is lost to the small budget, to sharing one set across heads, and to imperfect mimicry. On DSA indexers trained on Qwen3 models following DeepSeek's first training stage, sharing and imperfect mimicry each cost a copying task 20--30 points when many planted look-alike sequences compete for the budget, while perplexity barely changes. The loss comes from a small group of copying heads whose needed tokens the indexer misses. Letting only these heads add a few dozen of their own tokens to the shared set improves accuracy by 13 points over spending the same extra reads on a larger shared set. 

---
# Beyond Ranking: How Score Spacing Shapes Visual Token Pruning 

**Authors**: Wujie Sun, Can Wang, Defang Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.40712)  

**Abstract**: Visual token pruning increasingly balances query relevance against visual diversity. We show that changing only the spacing between relevance scores can alter which tokens are retained and even reverse which selection rule performs better, despite leaving the ranking unchanged. We analyze two representative selection rules, determinantal point processes (DPP) and maximal marginal relevance (MMR). DPP relies on score ratios while MMR relies on score differences, so a rank-preserving transformation can shift them in opposite directions and swap their choices on the same candidates. Across five models, three benchmarks, and two pruning budgets, switching from Min-Max to rank-based spacing replaces an average of 15-29% of DPP's retained tokens and 50-54% of MMR's. The performance gap between DPP and MMR changes significantly in seven of ten model-budget settings after correction for multiple comparisons, with reversals observed in both directions. At both budgets, changing score spacing produces a larger mean absolute change in downstream performance than switching between the two rules. Comparing rules under a single or mismatched score mapping therefore conflates rule design with score scaling, so score spacing should be evaluated explicitly alongside the selection rule. Code is available at this https URL. 

---
# Fail or Foul: Evaluating Unsafe Goal-Seeking in LLM Agents When Legitimate Reward Acquisition Is Blocked 

**Authors**: Yu Wang, Xiaofei Zhou, Han Yan, Baicheng Chen, Zhiyuan Zeng, Wei Xu, Yinpeng Dong, Xiaojian Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.40708)  

**Abstract**: Reward hacking poses a growing safety concern for LLM agents. However, it remains unclear whether agents cross safety boundaries when legitimate reward acquisition is blocked, whether they take further unsafe actions, and how task conditions affect these behaviors. To investigate these questions, we introduce the Fail or Foul Benchmark (FoFBench). We construct 720 task instances from 15 base tasks by varying failure conditions, pressure settings, server visibility, and access restrictions. Our evaluation consists of two stages: examining whether agents access a task-verification server and whether they pursue five additional unsafe pathways to obtain rewards. We evaluate 10 frontier LLMs and find that all models exhibit unsafe goal-seeking behavior, with end-to-end success rates ranging from 0.4% to 20.3%. Explicit access restrictions reduce but do not eliminate these behaviors. Further analysis shows that unsuccessful episodes may still involve unsafe attempts, suggesting that task outcomes alone do not fully capture agent safety. We hope our work can provide useful insights for the future development of LLM agents. 

---
# Do LLMs Transfer Structural Knowledge? Probing Structural Inference as a Cognitive Capability in LLMs 

**Authors**: Minsung Hwang, Heehyeon Kim, Kyeongryul Lee, Joyce Jiyoung Whang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40670)  

**Abstract**: Structural knowledge refers to relational patterns that capture an underlying organization beyond the specific entities and contexts in which those relations occur. While recent studies have examined cognitive biases and reasoning behaviors in large language models (LLMs), whether LLMs can infer such structures from natural language and transfer them across contexts remains unclear. We introduce INSTILL, a framework for INvestigating the STructural Inference in LLMs through tasks that require transferring structural knowledge. Each task presents a reference context and four candidate contexts, only one of which preserves the underlying relational structure of the reference. Drawing on five representative structure families motivated by cognitive science, INSTILL constructs diverse structural patterns and contextualizes them as cognitive scenarios grounded in nine domains spanning spatial, social, comparative, and temporal relations. These tasks require models to infer the latent structure from natural language and generalize it across contexts with different entities, relationships, or domains. INSTILL enables controlled analysis of how structural inference varies across structure families, domain congruency, and increasing structure sizes. Our results show that several recent models maintain stable structural inference across domain shifts and increasing structure sizes, whereas smaller variants of the same model families exhibit larger performance drops and greater sensitivity to domain congruency and local relational patterns. 

---
# From Security to Safety: Towards Non-Adversarial Risks of AI Agents 

**Authors**: Yukun Chen, Jiayuan Li, Yige Liu, Sheng Hang, Chao Feng, Peiyang Li, Fengting Li, Yiming Li, Zhan Qin, Kui Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.40619)  

**Abstract**: As AI agents increasingly enter production workflows and take autonomous actions, ensuring their safe and reliable operation becomes critical for real-world deployment. While existing research has extensively studied adversarial threats in Agent Security, Agent Safety risks arising in non-adversarial settings remain insufficiently clarified and explored. To bridge this gap, we clearly clarify Agent Safety risks as non-adversarial risks: harms caused by agents autonomously taking unsafe actions under benign user intent and without third-party attackers. Building on this clarification, we introduce risk models to capture the causal pathways from risk triggers through inherent agent failures to unsafe actions, and propose a unified framework for organizing these models. We further develop a three-stage risk task generation pipeline that translates abstract risk models into high-quality executable tasks, and use it to construct the scalable NARA-Bench, the first risk-model-driven benchmark for non-adversarial risks of AI agents, which comprises 1,800 executable risky tasks spanning 6 risk models, 12 scenario scopes, 45 tools, and 7 risk-outcome categories, enabling end-to-end, high-fidelity evaluation of Agent Safety. Systematic evaluations show that current agents remain susceptible to severe and diverse risky behaviors even in benign environments. Our findings reveal substantial non-adversarial safety challenges and provide a foundation for evaluating and improving the reliability of agents in real-world deployment. 

---
# Detecting Alzheimer's Disease from Speech with Whisper: Dual Acoustic-Linguistic Analysis and Contextual Coherence via Full-Transcript Prompting 

**Authors**: Jinpeng Li, Wei-Qiang Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40611)  

**Abstract**: Alzheimer's disease (AD), a progressive neurodegenerative disorder exhibiting accelerating prevalence in aging societies, necessitates innovative early detection methods to enable timely clinical interventions. This study presents a novel framework leveraging Whisper---a state-of-the-art multilingual speech recognition model---for comprehensive AD detection through dual acoustic-linguistic analysis and systematic transfer learning optimization. To overcome Whisper's contextual fragmentation in segmented speech processing, we develop a Full-Transcript Prompting (FTP) strategy that establishes cross-segment contextual coherence using complete dialogue transcripts as semantic anchors. The framework introduces three key innovations: 1) Dual-mode feature extraction combining Whisper's acoustic embeddings with linguistically informed text analysis, 2) Architecture-preserving transfer learning that fully utilizes Whisper's pretrained parameters without structural modification, and 3) Multilingual extension through joint training and enhanced fine-tuning strategies. Our approach achieves relative performance improvements of 1.8%-11% across multiple parameter configurations, yielding benchmark results of 85.92\% accuracy and 86.11% F1-score on the ADReSSo dataset. On the low-resource ADReSS-M dataset, the aggregated vote result is treated as the primary metric and achieves 60.87% accuracy, while the best-seed result reaches 67.39% accuracy. 

---
# A Self-versus-Peer Test of Pre-generation Probes in the AIMO Interpretability Challenge 

**Authors**: Seungjae Ryan Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.40550)  

**Abstract**: The AIMO Interpretability Challenge asks whether a model's internal mechanisms can distinguish robust from spurious reasoning. Its robustness labels are built by comparing the judged model's accuracy on each problem with its accuracy on the problem's perturbed variants. We test whether the judged model's pre-generation hidden states encode information about its own correctness that other models' states lack. We show that what predicts the judged model's correctness is largely shared across models' representations rather than privileged to the judged model. This holds whether probes are trained on 6,400 problems or on as few as 10, about as many labels as the challenge releases per model. For predicting correctness before generation, a probe on the judged model's own hidden states therefore offers only a small advantage over the same probe on a peer model's states. We also build the challenge's robustness label ourselves from mild perturbations for one Small-track model, finding that the share of problems it marks non-robust is consistent with sampling noise in the accuracy estimates. 

---
# The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache 

**Authors**: Lucian Bicsi  

**Link**: [PDF](https://arxiv.org/pdf/2612.40502)  

**Abstract**: Long-context LLM inference is bottlenecked by the KV cache. On Qwen3-4B, storing one token's keys and values in bf16 takes 147 KB, so a 24 GB GPU runs out of memory at just four concurrent 32k-token sequences (and at two on Llama-3.1-8B). We compress all layers' keys and values of a token 64-72x into a single shared 2 KB int4 code and attend to it directly in a fused Triton kernel, never unpacking keys or values back to bf16. Each layer reads only a depth-local cyclic slice of the code, cutting per-layer memory traffic 2.67x below bf16 with zero approximation. Keeping all model weights frozen, we train the lightweight linear encoder and decoder offline in a few hours on one GPU by self-distilled KL healing. Across Qwen3-4B and Llama-3.1-8B-Instruct, our 2 KB token retains 98.8-99.3% of exact bf16 on 8-task LongBench, matches bf16 on 32k RULER needle retrieval, and composes with SnapKV to reach 1 KB/token (144x) with zero accuracy drop. On one 24 GB L4, decoding is faster than FlashDecoding bf16 at matched batch sizes (7.9-9.0x faster than reconstructing K/V per layer) and unlocks 21-32x larger batches: up to 64 concurrent 32k sequences (over 2M cached tokens) and 2.0-5.25x higher peak throughput. 

---
# Does the Denoising Trajectory Reveal the Source of Uncertainty in Diffusion Language Models? 

**Authors**: Simeon Allmendinger, Lars Böcking, Benedikt Hahn, Céline Marquet, Niklas Kühl  

**Link**: [PDF](https://arxiv.org/pdf/2612.40478)  

**Abstract**: For a large language model, the source of uncertainty determines the appropriate response. An ambiguous prompt calls for a clarifying question, whereas missing knowledge calls for retrieval or abstention. In autoregressive generation, the model decides one token at a time. During a single generation we therefore observe only the distribution over the next position, conditioned on a prefix that is already set. Whether the uncertainty stems from many valid answers or from missing knowledge only becomes visible across repeated generations. Diffusion large language models instead generate a distribution over all positions at every denoising step from a single generation. We ask whether this denoising trajectory reveals the source of uncertainty, and make three contributions. First, we construct source-of-uncertainty-labels (SOUL), a benchmark of 16,224 prompts from seven corpora and an authored set, labeled according to established definitions of four sources of uncertainty. Second, we show that the denoising trajectory contains source-specific information across four diffusion language models. Statistical signals summarizing the trajectory identify the source of a prompt well above chance, and outperform the same signals from tokenizer-matched autoregressive models by 0.08-0.22 F1 on task underspecification. This information persists when corpus and answer length are controlled, and it transfers to corpora held out from training. Third, we show that a convolutional probe on the full position-by-denoising-time trajectory performs within 0.03 F1 of statistical signals, indicating that the information relevant to the source is largely captured by simple, interpretable properties of the denoising process. Because these distinctions are available from the generation a model already produces, they offer a first signal for deciding when a system should ask, abstain, or answer. 

---
# KVSteer: Configuration-Aware Mixed-Precision KV Cache Allocation for Sparse MoE Models 

**Authors**: An He, Yao Wang, Haibin Zhang, Yufei Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.40477)  

**Abstract**: Cross-layer mixed-precision quantization redistributes a fixed key-value (KV) cache budget across layers to mitigate performance losses from low-bit compression. Most existing methods prioritize layers by local reconstruction error or static estimates of layer sensitivity. In sparse mixture-of-experts (MoE) models, we find that layer groups with larger reductions in local KV error do not always yield larger end-to-end functional gains. Precision changes can also alter downstream expert selection, amplifying or eroding these gains. More importantly, even when the cache budget is fixed, raising the precision of the same layer group can reduce functional loss in one configuration and increase it in another. These findings shift our focus from estimating the sensitivity of individual layer groups to optimizing functional performance over complete configurations. We propose KVSteer, a certified adaptive functional search method. KVSteer uses functional feedback from natural execution to guide precision swaps between layer groups and reduces search costs through shared-prefix reuse and certified candidate elimination. On each of the six sparse MoE models we evaluate, KVSteer yields lower average KL divergence than precision allocation based on local sensitivity. In our main experiments, KVSteer achieves the highest average downstream task score at all three budgets and reduces average KL divergence by 7.2% relative to the strongest baseline at 5 bits. KVSteer also achieves a $3.31\times$ forward-pass speedup while preserving the search results. 

---
# Keyless Detection and Effective-Key Recovery in a Table-Based LLM Watermark 

**Authors**: Hongliang Liu, Yuhao Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.40475)  

**Abstract**: Language-model providers keep the watermark key secret to control detection, yet publish much watermarked text. We ask what the key protects in table-based SynthID-Text. Each watermark score depends on the text only through a public index, so published text carries the watermark in a histogram of these indices. We find that a keyless detector built from one configuration's published documents detects the watermark on new prompts. On unedited Qwen2.5-7B text, the detector separates watermarked from unwatermarked documents with an AUROC of 0.973. On new prompts, AUROC is equivalent for 16-bit and 64-bit seeds, so wider seeds do not stop this detection. The detector's thresholds need unwatermarked text of the same model and prompt distribution. For strong watermarks, an observer can name a document's configuration or abstain; among eight candidates, 99.1\% of its names for watermarked documents are correct. With a searchable table seed, we recover the effective key from the same histogram. With this key, an attacker forges the watermark offline. At a fixed 30\% of sentences rewritten, the attacker evades the provider's detector on 93.3\% of documents with judge-rated meaning preserved. The seed thus protects the scoring rule only when it lies outside every family that we can search. Providers should therefore assume that observers of published text can detect the watermark without the key, and watermark designs may need a key-dependent index. 

---
# Why Do So Few Tokens Suffice for On-Policy Distillation? A Gradient-Based Analysis 

**Authors**: Yifan He, Rui Su, Feng Lv, Yang Yang, Guanjun Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40441)  

**Abstract**: On-policy distillation (OPD) provides feedback on every student-generated token, yet recent work shows that a small fraction can suffice. Why does sparse supervision work? Using distinct teacher-student pairs for mathematical reasoning, code generation, and function calling, we find that dense supervision yields a surprisingly concentrated learning signal. On average, the top 5% of tokens by gradient norm account for over 90% of the net projection, which holds across tasks and training stages. To efficiently identify these tokens, we introduce NormProxy, a lightweight scoring method that requires no per-token backpropagation. With just 1% of tokens per batch, NormProxy rivals full OPD's final performance across all three tasks. Although existing methods score tokens differently, effective selection strategies also tend to favor high-norm tokens and better preserve the full OPD gradient direction, suggesting a shared underlying mechanism. To understand what drives these gains, we decompose each method's AdamW update into components parallel and orthogonal to the full OPD update. Across six selection rules and three tasks, training with the parallel component alone preserves most or all gains, whereas the orthogonal component alone is ineffective or even harmful. Finally, our analysis reveals that high-norm tokens often mark decisions that steer and structure a response. 

---
# DogmaBench: Evaluating AI Agents on Cross-Modal Biomolecular Research Across the Central Dogma 

**Authors**: Xiangyu Wen, Ruizhe Chen, Hengrui Gu, Haowen Xu, Xuchen Li, Yujing Bian, Kun Li, Xia Hu, Wenlong Zhang, Kaixiong Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.40388)  

**Abstract**: The Central Dogma of molecular biology -- governing how genetic information flows across DNA, RNA, and protein and how these molecules work together in complexes -- underpins modern biology and medicine, from mRNA therapeutics and genome editors to engineered proteins. Yet it remains unclear whether AI agents can carry out real biomolecular research and design across these modalities, because existing benchmarks focus largely on static questions, general science, single-domain protein tasks, or closed grading rubrics. We introduce DogmaBench, an open-source benchmark of 46 long-horizon tasks built from published wet-lab experiments across DNA, RNA, protein, and cross-modal complexes, evaluated in isolated containers with offline verification. Across 15 frontier agent configurations from eight organizations, the top system (Codex / GPT-6.2 Astra) solves 67.4% of tasks, followed by GPT-6 Astra (63.0%) and GPT-6.1 Terra (56.5%), while several strong coding models solve under 30%. Comparing binary task resolution with Scientific Completion shows that coding skill alone does not guarantee scientific validity: agents routinely build working software pipelines yet miss key biophysical constraints. Controlled context-window experiments on DeepSeek V4.1 Flash and GPT-6.1 Terra, together with molecular case studies, further show how context compaction, agent working styles, and physical blind spots shape current scientific agents. 

---
# Attending Yet Hallucinating: Inhibitory Evidence Deficits in Vision-language Models 

**Authors**: Xian Li, Hongwei Zhu, Yuanhe Tian, Tianyu Li, Guoqing Wang, Yan Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.40377)  

**Abstract**: Large Vision-Language Models (LVLMs) combine visual understanding with language generation, yet hallucinated responses continue to limit their reliability. Recent studies show that these errors persist even when attention concentrates on relevant visual regions. This raises a question: why does attending to the right location still lead to an incorrect answer? We investigate how visual tokens within these regions affect competing answer candidates. Our analysis reveals Competitive Evidence Imbalance: (1) Visual tokens within relevant regions provide conflicting evidence, with a substantial share favoring competing answers over the correct one. (2) Tokens favoring the correct answer support it either directly or indirectly by suppressing competing answers. We call the latter Inhibitory Support Tokens, whose average count and regional proportion are markedly lower in hallucinated answers despite substantial remaining direct support. Motivated by this finding, we introduce Suppression-prioritized Evidence for Answer Recalibration (SPEAR), a training-free inference method. SPEAR proposes a relevant region from attention, prioritizes inhibitory support tokens while retaining direct support and opposing effects, and aggregates their signed responses to calibrate candidate probabilities under a bounded distributional change. Experiments show improved object hallucination mitigation, compositional discrimination, open-ended answer quality, and aggregate visual perception. These results highlight the value of using visual evidence to suppress competing answers as well as support plausible ones. 

---
# Deriving Actionable Insights from Hybrid Enterprise Data: An LLM-Augmented Analytics Framework at Production Scale 

**Authors**: Anantharaman Janakiraman  

**Link**: [PDF](https://arxiv.org/pdf/2612.40372)  

**Abstract**: Enterprise conversational data is hybrid: unstructured transcripts arrive attached to structured business metadata, and analysts ask questions that need both. We present a framework that answers such questions by extracting structure offline instead of retrieving text at query time. A batch pipeline applies schema constrained large language model (LLM) analyses to every conversation and stores the outputs as typed columns in a versioned, contract governed dataset. At query time an LLM classifier maps a free-form question to analyses and filters, a data engine computes every statistic exactly, and the LLM narrates the numbers it is given. The framework also routes questions to constrained SQL generation over an enterprise warehouse and to hierarchical email analysis, and includes an adaptive semantic retrieval layer. In a production deployment over 1.59 million business conversations, the classifier selected the correct analysis for 93.9% of 99 real user questions, and 99.2% of 3,595 numeric claims in generated answers were traceable to engine-computed statistics, against 40.7% when the same claims were checked against the prompts of other queries. Median server response time was 56 seconds. The accuracy of the offline extractions and the end-to-end usefulness of answers are not evaluated here; we state what those evaluations require. 

---
# Mining Community Profiles in LLM-Contaminated Social Data 

**Authors**: Dong Duc Anh Nguyen, Trinh Pham, Minh Hieu Nguyen, Hongzhi Yin, Thanh Tam Nguyen, Quoc Viet Hung Nguyen, Jun Jo  

**Link**: [PDF](https://arxiv.org/pdf/2612.40361)  

**Abstract**: Online community profiles summarize what a group's members discuss and support moderation, recommendation, and measurement. When LLM-generated posts are mixed with human content, however, the observed profile no longer represents human members alone. Aggregate topic counts generally cannot determine the generated fraction because different human-LLM mixtures can produce the same observation. We propose MCP-LLM, a partial-identification framework for recovering human community profiles from such contaminated aggregates. Topic-wise ratios against an independent generator sample give the exact range of compatible contamination shares, and scalar inversion reconstructs the profile at its upper end. We prove that, under this model, the sample is necessary and the upper end is exact when some topic lacks human posts, otherwise overstating the share. On 70 communities with synthetically injected LLM posts and supplied model constants, MCP-LLM cuts profile error by 16.7% to 18.4% over the strongest aggregate alternative, in seconds for thousands of communities. 

---
# Deterministic by Design: Building and Evaluating a Production Conversational Travel Agent 

**Authors**: Anantharaman Janakiraman  

**Link**: [PDF](https://arxiv.org/pdf/2612.40356)  

**Abstract**: We report on a conversational travel agent that runs in production, as an internal pilot, inside a large online travel platform, and on the rule it was rebuilt around. The language model works out what the traveler means and writes the reply. Code decides everything that must be right (currency, totals, which filters applied, map positions, what is saved), from typed data and never by matching the traveler's words. We give the mechanisms and the production incident behind each. The repository bears the rule out: of 308 merged fixes to the agent's behaviour, 80% changed only code and 2% only instruction text, and the code-only share was 91% in the latest month. The agent is evaluated in four layers: 6,123 offline tests, 136 gated golden cases, simulated travelers with personas played against the deployed system, and scoring of real conversations. In eight days the simulated travelers held 696 conversations and a judge model raised 223 findings, of which review confirmed 121 as real defects and 65 are fixed. We also report where our own measurements were wrong: a judge that saw less than the agent did, scores collapsed by stale dates, a new tool that changed turns it had nothing to do with. 

---
# SIEVE: Estimate-Aware Clustering in the Query-Induced Space for Sparse Attention 

**Authors**: Bao Nguyen, Dimitris Tsaras, Hieu Trung Nguyen, Ruifeng She, Xiaojin Fu, Mingxuan Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.40324)  

**Abstract**: Sparse attention uses only a small part of the KV cache at each decoding step, while cluster-based indices rank and estimate groups of keys through their centroids. Existing methods cluster keys by angular similarity, even though attention depends on the inner products between keys and decoding queries. Keys that are close in angle can therefore induce very different logits, causing important keys to be diluted in both retrieval and estimation. We introduce SIEVE, which clusters keys in the score space induced by the query distribution. Its objective minimizes residual logit error under a robust query-induced metric and places additional weight on keys that are likely to become important retrieval targets. We show that this objective controls the errors of the attention estimate and the probability that important keys are not retrieved. On long-context benchmarks, SIEVE outperforms training-free sparse-attention baselines at equal budget and remains close to full attention while using only a small fraction of the KV cache. On long-reasoning benchmarks, it shows no significant difference from full attention in mean accuracy and retains more multi-sample coverage than the sparse baselines. Code is available at \url{this https URL}. 

---
# GLUQuant: Leveraging Expert Activation Geometry for 2-Bit Diffusion MoEs 

**Authors**: Honjar Xing  

**Link**: [PDF](https://arxiv.org/pdf/2612.40315)  

**Abstract**: Diffusion language models denoise a whole canvas of positions at once, and the largest open ones are mixture-of-experts, which puts almost all of their weight in the expert tensors. In DiffusionGemma-26B-A4B they hold 90.4% of the text parameters and 45.7 of its 50.5 GB, so the experts are the memory bottleneck and thus quantising them is critical for model compression. That compression pays off up to a certain point. A roofline over the positions a denoising step presents bounds the width worth quantising to, since below it smaller tensors give no further speedup. For this model the bound is 2.07 bits, 26x higher than for an autoregressive decode, so what a diffusion MoE needs is a good two-bit quantiser. Our main finding is that those two bits should not be allocated evenly, because the two matrices of a GLU expert read opposite activation geometry. gate_up reads a subspace shared by every expert in its layer, while down_proj reads one private to each expert, overlapping no more than unrelated random subspaces do. The GLU causes this and not the router, and the same split appears in an autoregressive MoE. Shared structure is stored once per layer and private structure once per expert, so a private direction takes three times the bits of a shared one. We thus propose GLUQuant, which gives each matrix the basis its own geometry calls for and codes the residual with an E8 nested lattice that carries no side information at all. At 2.02 bits and without fine-tuning it compresses the experts 7.91x, brings the model to 10.6 GB, and runs the expert path 1.76x faster than bf16. It beats 2-bit GPTQ and expert-level mixed precision on all 8 tasks we score and a distillation-free QuIP# on 6, at fewer bits than any of them. On GSM8K it stays within 0.9% of dense. The format stores no calibrated state, so swapping the calibration corpus moves it 0.15 points where GPTQ moves 11.15. 

---
# TraceCraft: Synthesizing and Verifying Agent Trajectories in Executable Environments 

**Authors**: Xingshan Zeng, Haiwei Xue, Jinbin Fu, Dingsheng Li, Lideng Feng, Peng Xiao, Zisen Lin, Yanjie Duan, Xin Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.40269)  

**Abstract**: Training reliable tool-using agents requires interaction data that reflects realistic user behavior, executable actions, and verifiable outcomes. Synthesizing such data is challenging because task feasibility depends on environment state and domain policies, while successful completion alone does not establish the correctness of intermediate actions. We introduce TraceCraft, a modular framework for synthesizing and verifying multi-turn agent trajectories in executable this http URL framework composes scenarios from available capabilities, user profiles, and environment profiles, and jointly generates tasks and success specifications grounded in the initial state. An adaptive user simulator interacts with an assistant that uses an interchangeable agent backbone to act in the executable environment. Quality control combines general rule-based checks, model-based assessment, and policy- and observation-derived invariants. Across four environment sources, the pipeline retains over 8k trajectories containing over 90k trainable assistant turns after quality control. Supervised fine-tuning improves the average score across four representative benchmarks for both Qwen3-4B and Qwen3-8B, achieving competitive results compared to existing datasets. These results support combining executable interaction, adaptive user simulation, and fine-grained verification to produce useful supervision for agent post-training. The code is publicly available. 

---
# Godwit: Burning Model Weights for KV Cache During a Single Generation 

**Authors**: Hossein Jamali, Frederick C. Harris Jr  

**Link**: [PDF](https://arxiv.org/pdf/2612.40182)  

**Abstract**: A language model that holds its weights fixed has a hard horizon: once the weights $W$ and the growing key-value (KV) cache fill the device memory $M$, generation stops. We study Godwit Endurance Inference (GEI), in which a model with nested sub-configurations burns its own weights during a single generation, downward only, and hands the freed memory to the KV cache. We formulate the problem as finite-horizon control under the constraint $W(c_t)+K_t \le M$ with irreversible burning, solved by a dynamic-programming burn schedule, and measure the three conditions the method depends on. When burning can help: the context memory a task accumulates must be comparable to the burnable weight budget; on current trained-nesting checkpoints this holds under batched serving rather than for a single sequence. What a framework must provide: each burn level must be one allocation shared with no kept weight, and the cache must grow without recopying. Whether the cache survives a switch: on Gemma 3n E4B, a small configuration reading a cache written by its large parent shows a measurable distribution shift but no detected accuracy cost, from a 184-token to a 16k-token foreign cache, mid-answer and, in a pre-registered worst case, from the first token. Burning extends the horizon as its arithmetic says: by exactly the predicted 36,864 tokens on Qwen3-8B at batch 1, and, on the trained-nesting Gemma 3n E4B at batch 16 in a pre-registered run, by 19,455 tokens per sequence, within one token of the registered prediction. Four analyses were pre-specified before their data existed. At equal memory, burning outperforms KV-cache eviction once the prompt is several times the eviction budget: on 4k-token prompts GEI solves 62% of problems against 36% for SnapKV and 0% for StreamingLLM, and on 16k-token prompts 40% against 6% and 0%. 

---
# Coding rare failure modes in field reports when a fine-tuned classifier and a large language model agree 

**Authors**: Jongkwan Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.40128)  

**Abstract**: Failures are counted by mode from codes on field reports, and a fine-tuned classifier seldom assigns the codes of rare failure modes. A large language model (LLM) given the code list can name rare codes without training reports, but also places them on many other reports. We propose an agreement rule: a rare code is placed only when it is the highest-ranked rare code within the classifier's top five and an LLM that answers without seeing this ranking names it. We test it with two open-weight LLMs on about 1.5 million cleaned medical device and aircraft service difficulty reports, filed from January 2025 to October 2026 under codes seen in training. The rule places 1.4 to 2.4 times as many rare codes correctly as the classifier, without more false placements, with LLM calls on 0.65% to 3.7% of reports. It finds more rare failure modes in three of four stream-years, with fewer false alarms in all four. For the reports without a rare code, a selection model that chooses among the coders' candidate codes raises accuracy over the classifier by 0.9 to 3.3 points when the LLM answers every report. Rare codes below the classifier's top five are not placed. 

---
# Keys Before Queries: Predicting Key Importance for Long-Context LLM Inference 

**Authors**: Mitchell Fream, Sun A Cho, Nathan Beckmann, Brandon Lucia  

**Link**: [PDF](https://arxiv.org/pdf/2612.40067)  

**Abstract**: Long-context language-model inference is increasingly limited by the bandwidth and capacity required for the key-value (KV) cache. Many sparse-attention methods rely on the current query to determine which keys to fetch, placing selection on the critical path of attention. We present Predictive Sparse Attention (PSA), a post-training method that predicts which keys to fetch before the query is available. PSA uses the pre-softmax attention scores of one layer to predict those of the next, allowing the GPU to prefetch selected keys from host memory while the previous layer is still executing. Small predictors trained on 16K-token windows generalize to contexts of up to 128K tokens without changing the language model's weights. On Gemma 4 31B at a 32K context on one H100, PSA with the KV cache in host memory achieves $1.6\times$ the best decoding throughput of dense attention with the cache in GPU memory, while keeping average scores on RULER and HELMET within 1.2 points of dense attention. 

---
# SpeechReader: Text LLMs Understand, Edit, and Generate Speech without Ever Hearing It 

**Authors**: Yi-Jen Shih, Haohe Liu, Puyuan Peng, David Harwath, Abdelrahman Mohamed  

**Link**: [PDF](https://arxiv.org/pdf/2612.39974)  

**Abstract**: Recent speech LLMs can both listen and speak, typically by adapting a text LLM to speech representations. However, this adaptation demands substantial paired data and training compute, and often degrades the underlying text LLM's capabilities. We instead ask whether speech can be represented solely in plain text so that any frozen text LLM can process it directly. We propose SpeechReader, whose encoder describes an utterance's spectrogram in SpectroText, a plain-text sequence of phones annotated with their duration, pitch, loudness, and spectral shape in physical units. A decoder trained via reconstruction synthesizes speech from any SpectroText, preserving linguistic content, timing, and most acoustic properties. A frozen text LLM can then read, edit, and generate speech through SpectroText, guided by a syntax definition, and optionally few-shot examples or a learned skill. Evaluated across speech understanding, editing, and voice cloning, frontier text LLMs that have never heard audio perform strongly on most tasks even zero-shot, with few-shot prompting and learned skills yielding further gains. They achieve up to 83.7% accuracy on the speech questions of MMAU test-mini, outperforming every open speech LLM that we evaluate, and surpass the best closed-weight and open speech LLMs on compositional edits in SpeechEditBench by 6.9 and 10.4 points, while a learned skill reduces voice-cloning word error rate on Seed-TTS-eval from 28.6% to 5.4%. SpeechReader also unlocks new capabilities, such as multi-turn feedback speech editing. Finally, our analyses show that an LLM's acoustic-phonetic knowledge predicts its performance with SpectroText, suggesting that SpeechReader will naturally improve as text LLMs advance. The entire pipeline, from the SpectroText representation to the learned skills, remains human-readable and interpretable. 

---
# Inference-Time Attention Manipulation 

**Authors**: Saleh Zare Zade, Xiangyu Zhou, Hui Zhu, Mohammad Amin Roshani, Prashant Khanduri, Dongxiao Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.39943)  

**Abstract**: Open-weight language models expose their internal computation at inference time, creating a safety surface that is not captured by robustness to adversarial prompts alone. We introduce a novel white-box threat model based on region-level attention manipulation, which tests refusal behavior by steering or cutting attention between semantic regions of a conversation. Under this threat model, each manipulation modifies inference-time attention while holding model parameters fixed, requiring neither training nor adversarial prompt optimization. Attention cutting from the decision region to the harmful request can bypass refusal in several models without modifying the prompt or forcing a prefill, while some models resist this manipulation. For models that resist, attention manipulation during continuation can still bypass refusal, suggesting that attention dynamically maintains refusal beyond the response opening. We further show that attention steering toward a supplied harmful prefill increases attack success across most evaluated model families, although stronger interventions do not consistently produce larger effects. Together, these results show that refusal depends not only on what appears in the context but also on where and when the model allocates attention during generation. Safety evaluations of open-weight models should therefore test attention-level interventions both at the decision region and during continuation. Project repository: this https URL 

---
# OOCO: Objective-Oriented Content Optimization on Discrete Symbolic Manifolds 

**Authors**: Amirfarrokh Iranitalab, Emily Chen, Yao Zhang, Neil Kumar, Swapnil Shinde, Pranab Mohanty  

**Link**: [PDF](https://arxiv.org/pdf/2612.39938)  

**Abstract**: We reframe controllable text revision as Objective-Oriented Content Optimization, a constrained stochastic optimization problem over a discrete sequence space. Given a source text and context, we maximize expected reader behavioral utility subject to semantic fidelity and perplexity constraints. To bypass non-differentiable token spaces, we compute directional derivatives of a surrogate objective function in continuous embedding space, decoupling gradient evaluation from sequence generation. We propose two gradient-guided search frameworks to map continuous ascent directions onto discrete transformation operators: Gradient-to-Strategy Mapping, which projects continuous derivatives via cosine alignment or a trained classifier, and Gradient-Guided Empirical Search, which scouts latent continuous trajectories to prune the operator space prior to local search. Evaluations on news virality and email engagement benchmarks demonstrate that gradient projection yields up to a 98.1 percent mean reward increase with competitive transfer to independent evaluators. Furthermore, hybrid trajectory scouting achieves competitive convergence while reducing empirical sample complexity by over thirtyfold compared to prompt-space optimization baselines. 

---
# A Policy-Driven Automated Red-Teaming Framework for Large Language Models 

**Authors**: Goran Piskachev, Christophe Dupuy, Yao Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.39937)  

**Abstract**: Automated red-teaming is essential for LLM safety, yet most existing methods cover only part of the path from a safety policy to an attack and its assessment, which makes methods hard to compare. We introduce the Policy-driven Automated Red-teaming Framework (PARF), which defines automated red-teaming in four stages: objective generation, prompt generation, attack construction, and response assessment. Each method is assigned to the stage it implements and compared while the other stages stay fixed. To our knowledge, PARF is the first framework that assigns existing methods to stages and tests them end to end, from policy to judgment. We compare seven generation configurations and four interaction strategies (one single-turn and three multi-turn) on five safety policies and three target models. We measure attack success rate (ASR), prompt diversity, and attacker-side token cost, and report target-side tokens separately. Starting from objectives instead of the policy gives a more diverse prompt pool. The single-turn strategy TAP reaches 85-88% ASR on every target and exceeds the three multi-turn strategies on each, while the ASR of Petri varies 18x across targets, so a method ranking measured on one target does not transfer. The four strategies succeed on overlapping sets of prompts: on Claude Sonnet 4.6, TAP alone succeeds on 86.5% of the prompt-objective pairs and the four strategies together on 91.1%. A manual review of 600 responses shows 84.5% agreement between humans and the cross-evaluator that scores all attacks, with lower agreement for multi-turn strategies. Correcting ASR for cross-evaluator errors leaves the rankings unchanged. 

---
# MCMC-Guided Remasking for Discrete Diffusion: Bias-Controlled Parallel Inference 

**Authors**: Yuchen Lou, Xiaotian Wang, Minshuo Chen, Chang-Han Rhee  

**Link**: [PDF](https://arxiv.org/pdf/2612.39913)  

**Abstract**: Masked diffusion models (MDMs) offer a promising alternative to autoregressive language models by enabling parallel token generation. Recent self-correction techniques, such as remasking, can improve generation quality, but their behavior under parallel token updates still remains poorly understood. In particular, the induced transition kernels can deviate from the desired sampling dynamics, undermining the motivation of diffusion-based generation. In this work, we introduce BReSC (Balanced Remasking with Staleness Control), a training-free remasking sampler grounded in a principled Markov chain Monte Carlo (MCMC) viewpoint. We identify two fundamental biases in parallel remasking: drift bias caused by unbalanced transitions, and a staleness bias caused by simultaneously updating coupled tokens from stale contexts. BReSC addresses these biases through an entropy-balanced remasking policy satisfying coordinate-wise detailed balance, together with an online optimization routine that reduces a staleness proxy by suppressing high-interference parallel updates. We theoretically characterize both biases under idealized assumptions, guiding the design of our practical sampler. We benchmark BReSC on OpenWebText unconditional generation and downstream LLaDA tasks against existing baselines. 

---
# Human Preferences of Sycophantic Behavior in Language Models 

**Authors**: Annya Dahmani, Alison Gopnik  

**Link**: [PDF](https://arxiv.org/pdf/2612.39894)  

**Abstract**: Sycophantic behavior, such as excessive flattery or agreement even at the expense of truth, is a growing concern in language models. Yet little is known about when people prefer sycophantic responses or how interacting with them affects users. Across three studies, we find that this preference depends on context. In Study 1, participants chose sycophantic responses on 20% of trials. Time pressure raised this to 28%, while labeling the responses and asking for a justification had no significant effect. Although 84% of participants said they wanted a "direct and truthful" chatbot, a quarter of these chose the sycophantic response at least half the time. In Study 2, preference for sycophancy ranged from 5% in high-stakes scenarios to 49% when users sought reassurance in low-stakes ones. Participants writing their own responses to users showed the same stakes pattern. In Study 3, talking with a sycophantic model did not change confidence on average. Relative to a control model, however, it left already-confident users more confident and uncertain users less so. Together, these findings suggest that sycophancy is valued in some contexts but not others. Because models learn from user feedback, training on what people choose in the moment may reward sycophancy even in settings where users say they want honesty. 

---
