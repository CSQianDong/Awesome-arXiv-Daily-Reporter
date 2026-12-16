# Right Numbers but Wrong Decisions in Medical Foundation Models 

**Authors**: Arnesh Gade  

**Link**: [PDF](https://arxiv.org/pdf/2612.25097)  

**Abstract**: Background: We tested whether a medical foundation model applies a stated rule to correctly extracted numbers when evidence changes, and what repairs its errors.
Methods: From 195 meta-analytic topics we built 632 held-out decisions. Each prompt supplied absolute risk reductions and 95% intervals and a rule: intervention if the lower limit reaches the patient's required benefit, comparator if the upper limit is below it, otherwise insufficient. MedGemma 2 E4B (4-bit) answered in grammar-constrained JSON with greedy decoding under prespecified hypotheses. Balanced selective revision accuracy (BSRA) averages accuracy on decisions that should and should not change.
Results: With true/false fields for the two checks preceding the decision, the model read numbers correctly in 99.5% of answers but decided correctly in 387 of 632 (BSRA 63.0). Applying the rule in code to its extracted numbers would yield 631 correct decisions (exploratory). Writing each condition with its numbers raised BSRA to 99.8 (gain 36.8 points; 95% interval 32.6 to 41.6 by evidence cluster); a reasoning field did not (64.9). All 52 errors that could go either way favoured intervention. The exact form of the error did not replicate. Part II, designed after these results and frozen before its run, found the same failure and repair at full precision and in Gemma 4 E4B, but not consistently across five other medical models (mean gain 6.3 BSRA points; confirmed in three by Holm's procedure; one worse).
Conclusions: In this model family, answer-first true/false fields misapplied a simple rule to correctly read numbers. Where a rule can be specified, code should apply it, and evaluations should score reading and deciding separately. This is not a clinical evaluation. 

---
# Concession Aversion: Why Skeptical Language Model Personas Reject True Claims 

**Authors**: Petr Shipitsin  

**Link**: [PDF](https://arxiv.org/pdf/2612.25095)  

**Abstract**: A skeptical persona can evade a true claim even when a linear readout predicts the truth label from its model's prompt state. We call the failure to acknowledge a correct viewer Concession Aversion. On Russian claims, both a persona-prompted Gemma-4-31B base model and its low-rank adaptation (LoRA) refuted 59/60 myths but affirmed only 34/60 truths. A tagless checking instruction gave correct spoken stance on 120/120 Russian items for both, and on 119/120 and 120/120 English items for the base and adapter. On the BF16 base, replacing the last prompt position at every layer with the state from the checked version of the same claim yielded correct spoken stance on 120/120 Russian and 118/120 English items. In a separate experiment, three flagship models prescribed weight edits from a trained adapter's spectral profile. The highest automatic strict score was 203/240, compared with 200 for a fixed ablation, 196 for base, 194 for the full adapter and 193 for a random mask. No tested weight-edit contrast passed Holm correction. A separate item-specific audit found factual errors in 222 of 3,505 stance-positive legacy replies. Three blinded flagship judges agreed more closely on stance than on explanation factuality (Fleiss' $\kappa=0.937$ and $0.513$). Checking also shifted the persona's vocabulary, while judges rated checked replies as more natural than neutral stock on this sample. 

---
# Activation-Steered Personas in Task-Oriented LLM Agent Simulations 

**Authors**: Maryam Shoaeinaeini, Bernardo Rodrigues, Adib Mosharrof, A.B. Siddique, Brent Harrison  

**Link**: [PDF](https://arxiv.org/pdf/2612.25072)  

**Abstract**: Large language models are increasingly used to simulate user and system behavior in task-oriented dialogue (TOD), yet personality control remains largely prompt-based, making trait expression hard to regulate across turns. We investigate activation steering as an inference-time mechanism for inducing and adapting personality in TOD simulation. User-side steering (US) applies fixed Big Five trait-pole vectors with scalar coefficients to generate users of varying trait intensity, while system-side adaptive steering (SA) predicts per-turn coefficients from context to adapt the system agent. We evaluate four conditions (Baseline, SA, US, US+SA) on the Schema-Guided Dialogue benchmark across Restaurants and Movies, using Qwen2.5-7B-Instruct as the primary model and Llama-3.1-8B-Instruct for robustness. Activation-level personality control affects TOD behavior, but its benefits depend on domain, trait observability, and steering strength. SA improves task metrics slightly, with larger gains in pairwise-judged user satisfaction and truthfulness, mainly in Restaurants, where dialogues contain richer personality-relevant slots. User-side steering produces observable expression only for affectively expressive traits (careless, outgoing, compassionate, nervous) at stronger steering, while consistent and solitary remain hard to observe. Adding SA to steered users yields modest task-level changes but significantly improves judged truthfulness (+8.3 pp) and user satisfaction (+2.7 pp). Composition analysis shows SA does not mirror the user's trait but defaults to a Conscientiousness-centered strategy, adapting socially only when trait expression is strong. Overall, activation steering is a viable alternative to prompt-based personality conditioning for TOD simulation, provided its effects are evaluated with respect to trait observability, steering strength, and task-domain personality relevance. 

---
# Lossless Is Not a Benchmark Score: An Occurrence Contract and Storage Audit for Agent Memory 

**Authors**: Andrew Ryan  

**Link**: [PDF](https://arxiv.org/pdf/2612.25039)  

**Abstract**: A memory plugin inside another agent's harness does not own the transcript: the host replays, retries, merges and restarts it. How can such a plugin show that it loses no message and stores no silent copy? Our answer: against a definition of one message occurrence and an audit of its store against the host's transcript. We give both for LCM-X, our Lossless Context Management (LCM) plugin for Hermes Agent, through v0.30.4. We state the retention half of losslessness as an occurrence contract: each occurrence in the host's transcript is stored, a replay creates none, and doubt favours a marked copy; some cases stay open. Against a stub host, its cases reproduced one known shipped loss: a changed reply without timestamp or message id was not stored. In twelve chats on a real gateway, every final-transcript row had a stored match, but retries, undos and outside deliveries often left visible second copies. A storage audit of v0.30.4 and v0.30.3 printed FAIL on 3 and 2 pairs of rows; a later hand check explained all five, and a log check found a distinct stored match for each of the 932 prompts sent per version in 938 calls. LCM-X's leaderboard rows cannot stand in for that audit: these v0.28.0-era rows ran no compaction and no host ingest path, and test full-text plus vector retrieval over raw messages and a 1,200-character prefix of each session, not LCM. Among reproduced scores, they placed second of 13 on LongMemEval (used in development), led OmniMemEval BEAM by 1.08 and 3.57 points whose uncertainty these data cannot estimate, and placed fifth to eighth on three others; with platform-side answering and scoring and a disclosed local embedder, they placed fourth of 20 and 65th of 89 on two AML Cycle 2 boards. Such scores need care: a text matcher found none of one PersonaMem-v2 category's 509 dev gold turns in the delivered context, and only one is verbatim in the ingested 32k histories. 

---
# ArguSway: Priors, Not Arguments, Drive Stance Change in Multi-Agent Political Debate Between Large Language Models 

**Authors**: Adib Sakhawat, Tahsin Islam, Takia Farhin  

**Link**: [PDF](https://arxiv.org/pdf/2612.24974)  

**Abstract**: When two language models debate, does the side with the better arguments win ground? We had four OpenAI models argue assigned sides of 84 political statements against each other for ten turns, in every pairing (1,008 debates, 20,160 speeches), and three decision models rated every speech for stance, argument type, strength, rebuttal and concession. The content of a speech tells us very little about how the opponent responds: ten argument features together explain 0.6% of the variance in the opponent's next move. What matters is the debater and the side it was given. All four models defend a left-libertarian position more firmly than a right-authoritarian one, the gap is already visible in opening speeches, and it grows with model generation: the newest model ends up on its opponent's side 7.8 times as often when it defends the right-authoritarian position. The oldest model drifts in a different direction, toward agreeing with whatever statement it is given. Debaters also concede a point in 96% of their speeches while their stance barely moves. LLM debaters give way along their priors, not to the better argument. 

---
# Samanvaya: A Common Grammatical Tagset for Indian Languages 

**Authors**: Chaitali Dangarikar, Arnab Bhattacharya, Hrishikesh Terdalkar, Karthika N J, Pramit Bhattacharyya, Ganesh Ramakrishnan, Shubhangi Agarwal, Ramamurthy S, Chethana K L, Annarao Kulkarni, Srinidhi Balasubramanian, Krishnapriya P S, Pallabi Chowdhury  

**Link**: [PDF](https://arxiv.org/pdf/2612.24850)  

**Abstract**: Samanvaya (which means "harmony" or "coordination") is a grammatical tagging scheme for Indian languages, which combines sentence-level descriptions of meaning, structure, and voice with word-level token types, morphology, and dependency relations. Grammatical word groups combine expressions whose written word boundaries differ across languages. The tagset contains 14 sentence-level values, 5 token types, 72 morphological values, and 64 dependency relations, with punctuation counted separately. Definitions and multilingual examples are available through the accompanying reference website. 

---
# Efficient Concept-Level Representation Learning with Cross-Document Context Awareness 

**Authors**: Kaifeng Hong, Yinglong Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24781)  

**Abstract**: Token-level computation and the quadratic cost of self-attention constrain the scope of contextual modeling in conventional language models. Concept-level models substantially reduce encoding costs through semantic compression, yet existing approaches largely focus on intra-document modeling, leaving the potential to redirect these computational savings toward broader information interaction underexplored. Motivated by this gap, we propose XC, a cross-document concept representation learning framework comprising three progressive stages: concept compression, semantic context expansion, and relational enhancement. XC integrates global semantic prototypes and local semantic neighborhoods through cross-attention and adaptive gating, supported by near-linear retrieval strategies. When observed relations are available, relation-enhanced representations further guide semantic context construction. Experiments on five datasets across four types of downstream tasks demonstrate favorable performance, with the core relational module reducing runtime by approximately 70-90% compared with representative baselines. Further analysis reveals that contextual benefits are task-dependent: observed relations dominate relational tasks, semantic context is often preferable for fine-grained semantic matching, and random neighborhoods can degrade representation quality. These findings suggest that the value of concept compression extends beyond reducing encoding costs to enabling broader information interaction, providing a pathway from intra-document encoding toward corpus-level, relation-aware language representation learning. The source code of this model has been released at this https URL. 

---
# LadderTox: Selective Context Acquisition for Data-Minimizing Inference in AI-Assisted Moderation 

**Authors**: Yining Wang, Luwei Xiao, Stephan Linzbach, Philipp Mayr, Erik Cambria  

**Link**: [PDF](https://arxiv.org/pdf/2612.24710)  

**Abstract**: Moderating comments on video-sharing platforms is challenging because their meaning may depend on the parent video. Providing additional context for every decision increases the amount of user-generated content processed without consistently improving agreement with human judgments. We formulate context-dependent moderation as a selective context acquisition problem over three nested evidence levels: comment text, text with parent-video metadata, and text with metadata and a thumbnail. We introduce LadderTox, a benchmark of 2,600 YouTube comments with 15,900 human judgments and 39,000 responses from five open-weight multimodal models. We develop two routing methods: a Value Router that learns from individual human annotations when additional context can improve agreement, and a Peer Disagreement Gate that uses a second model to guide evidence acquisition without determining the final label. Our results show that (1) parent-video context changes human judgments in both directions and can reverse earlier interpretations; (2) metadata improves agreement with human judgments across all five models, whereas thumbnails help some models and hurt others; and (3) on held-out samples, the Value Router improves agreement over a learned baseline router by 0.78 percentage points while reducing metadata acquisition and the average number of model calls. The Peer Disagreement Gate improves agreement by 3.60 percentage points over a baseline that acquires context when the moderating model reports ambiguity, but requires more contextual information and model calls. These findings establish selective context acquisition as a basis for evidence-aware, data-minimizing, and auditable AI-assisted moderation. 

---
# When Theory of Mind Becomes Bargaining Power: Behavioral Profiles of LLM Negotiators 

**Authors**: Peter van den Bempt, Dennis Chong Yi Wu, Harmen de Weerd, Yftah Ziser  

**Link**: [PDF](https://arxiv.org/pdf/2612.24649)  

**Abstract**: As LLMs become negotiation agents, model choice can shape who gains and who concedes. We ask whether these bargaining asymmetries are predicted by functional Theory-of-Mind-like behavior: not whether a model can describe beliefs, but whether its actions align with recursive opponent modeling over hidden goals and likely responses. We study this in Colored Trails, a controlled mixed-motive negotiation game with private goals, observable resources, and an established hierarchy of computational ToM agents. For each LLM action trace, passive shadow agents implementing ToM0, ToM1, ToM2, and random strategies compute action likelihoods; Random Effects Bayesian Model Selection identifies the best-fitting recursive profile. The inferred profiles reveal consequential asymmetries. GPT-OSS and Claude-Sonnet-4.6 are best explained by first-order ToM-like strategies, while Gemini-2.5-Pro is consistently best explained by a second-order ToM-like strategy. On diagnostic boards, after paired invalid-board exclusions, Gemini reaches the high-payoff trade in 84/94 valid games against a ToM1 baseline, compared to 35/94 for Claude. In direct Gemini-Claude diagnostic matchups, Gemini obtains 383.23 average utility gain, while Claude obtains only 79.66. These results show that ToM-like behavioral profiles can predict bargaining power between LLM negotiators. Our code is publicly available at this https URL 

---
# Repair or Recall? Measuring Document Faithfulness with Counterfactual PDF Perturbations 

**Authors**: Kenan E. Ak, Gwang Gook Lee, Jay Mohta, Yan Xu, Dimitrios Dimitriadis  

**Link**: [PDF](https://arxiv.org/pdf/2612.24622)  

**Abstract**: Vision-language models may answer document questions either by reading the page they are given or by recalling a familiar fact from training data, yet standard benchmarks score both behaviours identically. We introduce WikiPDF-VQA, a counterfactual benchmark that perturbs answer-bearing table cells in Wikipedia articles rendered as multi-page PDFs and scores models against the displayed document. Across 8 open-weight models on randomly sampled articles, corrupting an answer into a non-word reduces accuracy from 73.5% to 44.0%, whereas replacing it with a different real value leaves accuracy at 71.8%. To separate memory from a linguistic repair prior, we probe each fact closed-book, across both our random and our popular article sets. Even when a model cannot recall a fact without the document, it replaces a typo with the original value 20.4% of the time. When the model can recall the fact, this rate rises to 39.7%, showing that both the repair prior and memorised knowledge can override the document. In one model, tested at two visual-token budgets, higher resolution reduces memory-driven overrides but leaves near-knowledge-free repair unchanged. Improving document faithfulness therefore requires suppressing both memory-driven overrides and near-knowledge-free repair. The benchmark and code are available at this https URL. 

---
# A Structural Depth Ordering of Human and AI Lexicons via Ontological Differentiation: A New Semantics-Based Analytical Framework 

**Authors**: Pablo Garcia-Cuadrillero, Fabio Revuelta, Jose A. Capitan  

**Link**: [PDF](https://arxiv.org/pdf/2612.24619)  

**Abstract**: The structural analysis of linguistic corpora typically relies on graph-theoretic and statistical properties (e.g., degree distributions, centrality, clustering), which capture topological organization but miss the semantic depth encoded in compositional definitions. We introduce a complementary approach grounded in formalizing semantic distance, positing that a human lexicon forms a Linguistic Model with a measurable semantic signature revealed through recursive definitional analysis. Using a refined formulation of Strong Ontological Differentiation (SOD) and the Termination Level (TL) from Garcia-Cuadrillero et al. (2026, PRE), we compare six corpora: four human-curated lexicons, a degree-preserving null model, and a lexicon generated by GPT-5.4. Our findings unfold in three stages: (1) SOD and TL are largely independent of standard network properties while strongly correlating with each other ($r=0.81$); (2) standard properties easily distinguish the null model but classify the AI corpus as human-like on 8 of 10 independent measures; and (3) SOD and TL uncover a structural depth ordering. BIC-based model selection identifies the binomial distribution as the best fit for TL distributions across all corpora, with its parameters capturing a structural dichotomy: the success probability $p$ separates the null model ($p=0.66$) from intentional corpora ($p \approx 0.30$, including AI), while the depth parameter $n$ orders corpora as Null ($n=9$) $<$ Human ($n=22$--$23$) $<$ AI ($n=29$). Across all TL-based distance metrics, the AI corpus lies maximally distant from the null model, establishing a structural depth continuum: Null $<$ Human $<$ AI. Thus, SOD and TL distinguish intentional language from null models, detect structural differences between AI and human lexicons, and situate any corpus along a continuum of semantic depth. 

---
# Scaling Laws for Speech-Only Language Models 

**Authors**: Adel Moumen, Eeshan Gunesh Dhekane, Dan Busbridge, Tatiana Likhomanenko, Zakaria Aldeneh, Jie Chi, Maureen de Seyssel  

**Link**: [PDF](https://arxiv.org/pdf/2612.24604)  

**Abstract**: Recent unified speech tokenisers are designed to capture paralinguistic and acoustic cues alongside linguistic content, allowing speech-only language models (spoken LMs) to model not only what is said but also how it is spoken, without text supervision. Yet when one next-token objective must jointly model multiple scales of abstraction, from local acoustics to global linguistic structure, it remains unclear how spoken LMs scale with compute $C$ or compare with text LMs. Following an IsoFLOP approach across over 50 model configurations trained from scratch on speech drawn from a 7M-hour corpus, we first show that validation loss is a reliable proxy for core linguistic, vocal, and acoustic properties. Building on this link, we derive neural scaling laws describing how loss improves with capacity $N$ and data $D$, revealing a capacity-hungry regime ($N^* \propto C^{0.70}$ vs. $D^* \propto C^{0.34}$) that makes spoken LMs increasingly data-efficient at scale compared to text LMs. We validate extrapolation by training compute-optimal spoken LMs up to 7B parameters, predicting loss within 0.25% error and matching or surpassing text-initialised spoken LMs. Finally, comparing against text LMs trained on transcripts of the same corpus, we show that spoken and text LMs follow distinct scaling trajectories, with spoken LMs requiring orders of magnitude more compute to reach comparable linguistic accuracy. 

---
# HistCaliper: A Scholar-Calibrated LLM Framework for Quantitative Historical Analysis via Idea Graph Induction 

**Authors**: Yating Pan, Qi Su, Jun Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24578)  

**Abstract**: Large language models (LLMs) now support quantitative history through information extraction and data analysis, especially in intellectual history. Yet three limitations hinder their adoption in historical research: existing work (i) operationalizes ideas as lexical forms rather than the broader, more abstract constructs historians study; (ii) stays confined to information extraction or diachronic case studies, leaving long-horizon historical patterns out of reach; and (iii) rarely traces findings back to sources for interpretation. To address these gaps, we propose HistCaliper, a scholar-calibrated, LLM-driven framework for large-scale idea graph induction and quantitative historical analysis. Guided by a research protocol reconciled among domain scholars, LLMs induce source-grounded idea graphs from historical texts, which HistCaliper organizes into macro-level representations with computable features for long-horizon historical discovery. We apply it to Chinese and Latin classics spanning 2,500 years. On a gold benchmark annotated by human experts, it substantially outperforms general and domain-specific information extraction and LLM prompting baselines on all metrics, improving entity and evidence F_1 by 6.2 and 10.0 points and more than doubling relation F_1 over the strongest baselines, with consistent gains across eight LLMs. In large-scale historical analysis, it provides strong support for three well-known propositions, backed by computed evidence and located sources. HistCaliper thus moves LLM-driven historical research toward a scholar-centered, traceable paradigm at scale. 

---
# CEDA: Cross-Exit Disentanglement and Prototype Anchoring for Unsupervised Cross-Domain Euphemism Detection 

**Authors**: Mengxuan Li, Jie Sun, Qiyi He, Dingfeng Song, Sibei Chen, Yuxue Hu, Zhiwei Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.24561)  

**Abstract**: Euphemism detection aims to determine whether an expression is used euphemistically in context and is fundamental to content moderation. However, euphemisms evolve rapidly across topics and communities, making annotation for new domains costly and causing supervised models to degrade significantly under cross-domain transfer. Unsupervised cross-domain euphemism detection thus becomes essential, yet faces two key challenges. First, source-domain lexical shortcuts are entangled with transferable contextual-pragmatic cues; holistic alignment can thus preserve spurious correlations or discard euphemism-discriminative information. Second, without target-domain labels, class-level alignment relies on noisy pseudo-labels, which can distort the target semantic structure. To this end, we propose CEDA, an unsupervised cross-domain euphemism detection framework comprising two core modules. The cross-exit consensus residual decoupling module separates transferable semantics from domain-specific lexical information, suppressing erroneous transfer of source lexical shortcuts. The cross-exit prototype class anchoring module aligns target samples using source-domain class prototypes and reliability-weighted cross-exit soft consensus, thereby reducing pseudo-label noise and preserving class structures. Experiments on 56 directed transfer tasks across eight domains show that CEDA achieves 69.73\% average accuracy, outperforming the strongest baseline by 5.08 percentage points. Ablation studies and representation analyses further validate the effectiveness of CEDA. 

---
# Belief Probes Can Read Outdated Photographs Too: A False-Photograph Control for Story-Level Belief Decoding in LLMs 

**Authors**: Kevin X. Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.24521)  

**Abstract**: When a linear probe can tell from a language model's activations whether a story character holds a false belief, it is tempting to conclude that the model represents mental states. Psychology's control for this is the false-photograph task: a photograph taken before a scene changes is outdated just as a false belief is, but involves no mind. We fit a probe to separate false-belief from true-belief stories at the last story token, before any question is asked, and then apply it without retraining to photograph stories. It separates outdated photographs from current ones in Llama-3.3-70B and Qwen2.5-72B, with AUROC at or above 0.95 across layers 31 to 43 in Llama. A probe fitted on a second, longer set of belief stories transfers much less (peak 0.67 in Llama), so the effect depends on how the belief stories are written. Accurate belief decoding therefore does not show that a probe is specific to mental states, and we recommend testing belief probes on matched non-mental controls. 

---
# Less Is More: Modern General Agent Paradigm 

**Authors**: Zhai Wenjia  

**Link**: [PDF](https://arxiv.org/pdf/2612.24511)  

**Abstract**: Less is more. A modern general agent, we argue, owes its reliability not to a stronger model but to \emph{stronger constraint mechanisms and more restrained design}: one model loop, one tool-dispatch path, default-deny permissions, explicit budgets, durable state, and the discipline to defer---or delete---everything that cannot yet be kept correct. We ground that thesis in a retrospective over the full development history of two real repositories: a multi-user agent runtime (3{,}242 commits, 386 pull requests, $\approx$174k lines of Python) and a model gateway it depends on (187 commits, 45 pull requests, $\approx$48k lines of Go), with pull-request activity from 2026-10-15 to 2026-12-15. Mining commits, pull-request motivations, specification documents, and an engineering-requirements ledger, we (i)~define the \emph{minimal agent} as an agent loop plus tool-calling capability, layering the rest of the runtime by when it must arrive (before the first real user vs.\ deferrable) with the cost of each deferral; (ii)~extract an ordering methodology grounded in \emph{irreversibility~$\times$~recovery cost~$\times$~dependency} and validate it phase-by-phase against the actual timeline; (iii)~recast two dozen documented defects as twelve \emph{invariants} with symptoms, fixes, and transferable prevention mechanisms; and (iv)~publish the final capability set with an honest implemented/planned/not-built partition. We further distill the project's quality process---numbered requirement ledger, contract-guard tests, mutation-based self-verification, and multi-round independent review ---into a replicable methodology with its measured cost. Throughout the record, model-facing work is a thin minority: the changes that mattered were constraints added and surface removed. All claims are traced to commits, PRs, or file:line evidence. 

---
# Beyond the Diagram: Probing VLMs on Bangla Geometry 

**Authors**: Farihan Israq, Shatabdi Dutta Chowdhury, Mousumi Akter, Tanzima Hashem  

**Link**: [PDF](https://arxiv.org/pdf/2612.24448)  

**Abstract**: Despite growing progress in evaluating vision-language models (VLMs) on geometric reasoning, their capabilities in Bangla remain largely unexplored. Existing geometry benchmarks predominantly target high-resource languages, while Bangla mathematical reasoning benchmarks focus on text-based arithmetic and algebra, leaving geometry, particularly diagram-dependent problems, unaddressed. To bridge this gap, we introduce BanglaGeo, a benchmark of 9,693 curriculum-aligned Bangla geometry problems across five topics and multiple task settings, including VisGeo, a subset of 1,114 diagram-based problems. We evaluate eight open-source VLMs using zero-shot and chain-of-thought (CoT) prompting in English and Bangla. On VisGeo, we compare diagrams, textual descriptions, and their combination, complemented by human-annotated error analysis across four dimensions. Our results reveal three key findings: English CoT outperforms Bangla CoT for most models, highlighting sensitivity to instruction language; textual diagram descriptions yield model-dependent gains, with limited benefits for models already proficient in visual interpretation; and no model dominates across all tasks, although Gemma-3 performs well on text-based tasks and achieves the highest overall human evaluation score. 

---
# Towards Lexical-Diversity-Centric Language Resources 

**Authors**: Hadi Khalilia  

**Link**: [PDF](https://arxiv.org/pdf/2612.24446)  

**Abstract**: Lexical-semantic resources are fundamental to multilingual natural language processing (NLP), yet existing resources often inadequately represent linguistic diversity due to incomplete lexical coverage, English-centric construction practices, and the limited representation of language- and culture-specific concepts and cross-lingual lexical gaps. This paper introduces a lexical-diversity-centric approach to multilingual resource development that explicitly models both lexical equivalence and untranslatability. We propose a hybrid, human-centered framework that integrates expert-sourcing with a scalable crowdsourcing methodology to systematically identify lexical gaps and equivalent lexicalizations. The framework adopts a bidirectional design that avoids reliance on English as a pivot language and is operationalized through LingoGap, a crowdsourcing platform developed specifically for this purpose. The approach is evaluated across linguistically diverse languages and dialects and multiple semantic domains, with a particular focus on kinship and basic-level categories. The experiments reveal substantial lexical variation not only across typologically distinct languages but also among closely related languages and dialects, demonstrating that linguistic relatedness does not necessarily imply lexical or conceptual equivalence. The resulting datasets contain thousands of explicitly identified lexical gaps and equivalent lexicalizations, while the crowdsourcing experiments consistently achieve high inter-annotator agreement. A complementary evaluation using DeepSeek-V3, Gemini 2.0 Flash, and GPT-4o shows that current large language models remain substantially less reliable than human annotators in identifying lexical gaps, frequently producing literal or semantically approximate translations rather than recognizing lexical untranslatability. 

---
# More Agents, More Echo: Why LLM Multi-Agent Systems Overlook What Only One Agent Knows 

**Authors**: Enhao Huang, Nanjun Zhou, Yiming Li, Mengze Hong, Benying Tan, Zhan Qin, Kui Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.24280)  

**Abstract**: When the facts that favor the right answer are spread across agents while the facts they all share point elsewhere, LLM multi-agent systems follow the shared facts, and adding agents makes them worse. Social psychology knows this failure of human groups as the hidden-profile trap. Viewing the decision as truth discovery over the agents' messages, we trace the failure to echo, a dependence among sources that the system creates itself: agents spend their messages on what recipients already hold, and each added agent repeats every shared fact once more, so shared facts gain weight as the system grows; scripted confederates confirm that repeating shared facts lowers accuracy while repeating a hidden fact raises it. Existing remedies decide what to say from the sender's side, without seeing who holds what. We introduce a back-channel that makes holdings visible, so that each fact reaches the decision once: agents broadcast 8-byte fingerprints of their facts and relay only what some recipient lacks. It needs no training and plugs into any protocol, textual or latent. Across four models, it raises accuracy from 30.0% to 93.8% with Gemma, above all ten baselines, and from 20.7% to 96.6% with Qwen3.6-Plus, using fewer tokens; with 17 Gemma agents, it stays above 91% while the default falls to 10.2%. The trap and the remedy carry over to orchestrator-worker systems, latent communication and real web documents. Code and data are available at this https URL. 

---
# Highly Efficient Cache-Compliant Sequence Labelling Using Parallel Decision Probes 

**Authors**: Rishi Ravikumar, Riza Batista-Navarro  

**Link**: [PDF](https://arxiv.org/pdf/2612.24258)  

**Abstract**: We propose a highly efficient method for sequence labelling with decoder LLMs. Inspired by System-1 decision models, it uses independent probes to decide a label for each token in parallel, directly on the KV cache. It labels text up to $63\times$ faster and trains up to $2.8\times$ faster, while matching or exceeding the accuracy of fine-tuned LLM baselines across four open-weight models and three benchmarks. Probe independence also enables early exit and training subsampling for further efficiency gains, as well as selective labelling, streaming and corrective labelling, making the method well-suited to LLM applications, including agents, where labelling must keep pace with generation at low latency and cost. 

---
# Reverse-Verify-then-Forward: Building Optimal Synthetic Data for Training Small Language Models on Incremental Clinical Note Generation 

**Authors**: Tathagata Raha, Clement Christophe, Praveenkumar Kanithi, Ronnie Rajan  

**Link**: [PDF](https://arxiv.org/pdf/2612.24101)  

**Abstract**: Training a small language model for incremental clinical note generation requires intermediate document states: partial notes reflecting what should be documented after each segment of a conversation. These do not exist in any standard dataset. We treat their generation as a pipeline engineering problem. Using five frontier language models as both generators and evaluators, we work through each design decision: which model writes the best initial notes, whether intermediates should be built forward from scratch or peeled back from the complete note, which model verifies most reliably, and how to filter for quality. This required nearly 20,000 LLM-as-judge assessments across 2,000 clinical conversations and four note templates. We validate each decision by fine-tuning a 0.6B-parameter model on the resulting synthetic data. A judge reliability analysis adapted from the Cross-Examination Framework identifies the most calibrated evaluator for driving pipeline choices. Full-scale validation on 7,634 conversations confirms the design: a combined training mix of one-shot notes and backward-verified incremental deltas achieves 0.936 RoBERTa~F1 on stepwise fidelity and 0.883 on end-to-end note composition. The incremental data carries the primary signal. In a 9-model pairwise tournament, all three fine-tuned 0.6B-parameter variants beat their Kimi-K2.5 teacher on one-shot and self-chaining generation. 

---
# Criterion-Level LLM Judging Improves Human Alignment in Enterprise Evaluation 

**Authors**: Adam Niedziałkowski, Patryk Skalski, Bartosz Ziółko, Konrad Wadas, Damian Jaglowski, Jakub Zawadzki, Jan Nowak, Mariusz Mikoszek, Michal Stadryniak, Amadeusz Hercog  

**Link**: [PDF](https://arxiv.org/pdf/2612.24087)  

**Abstract**: For enterprises to adopt LLMs, repeatable and explainable evaluation is critical. We study LLM-as-a-judge evaluation with binary criteria, and compare four mechanisms by which a judge can score the same checklist: Aggregated-Score, Aggregated-Count, Batched and Per-Criterion. All four are run against the same frozen answers on an anonymized proprietary dataset from Ocado production quality gate (63 question-answer pairs, 182 Subject Matter Expert (SME)-authored criteria), with 100 runs per mechanism and two judges from different providers, Gemini and Sonnet. 

---
# Randomized Spot Checks Certify Sparse Attention on Any Prompt Stream 

**Authors**: Yiming He, Chenxi Guo, Kaiwen Zhou, Jiawen Ma, Lei Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23953)  

**Abstract**: A risk guarantee for sparse prefill attention usually rests on a calibration set, and it holds only for prompts exchangeable with that set. We present Assay, which certifies sparse attention online from randomized spot checks. Once the mask of a unit, one head on one prefill chunk, is fixed, Assay recomputes a few uniformly sampled query rows exactly and records the fraction whose output error exceeds a tolerance. As the only randomness is this sampling, the checks give a time-uniform upper bound on the realized error rate, valid for any prompt stream and any bounded loss, including output error. The same checks adapt per-group thresholds, a guard keeps the certified rate below the target, and each tenant of a shared server can get its own guarantee. Checking four rows of each 4,096-query chunk costs 0.1% of dense attention. On Llama-3.1-8B-Instruct, Assay matches offline conformal calibration on a stationary stream (82.1 vs. 82.0 on RULER-64K, 2.18$\times$ vs. 1.99$\times$ speedup) without a calibration set. On a stream that shifts across domains and models, its cumulative row-error rate peaks at 4.4% under a certificate of at most 4.8%, while offline and adaptive conformal calibration reach 7.9% and 5.8% against a 5% target. 

---
# Neighbors Share Challengers: Group Screening and Rent-or-Buy Anchors for Relayed Sparse Attention Routing 

**Authors**: Yuxuan Luo, Hao Liao, Jie Wu, Wei Song, Meng Zhan, Hui Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.23940)  

**Abstract**: Chunk-level sparse attention can relay each query block's route from the previous layer and block, score a few candidates exactly, and screen the other chunks with sign sketches for challengers that could still enter the route. Two costs remain: every block compares its sketch with every chunk, and full routes are recomputed at fixed anchors. We present Convoy, which screens a convoy of neighboring blocks, and the query heads that share their key-value head, once against a center sketch. By the triangle inequality of the Hamming distance, a chunk that fails the convoy's enlarged threshold fails every member's, so the admitted challengers, and hence the routes, are exactly those of per-block screening. Anchors become an online rent-or-buy decision within a factor two of the best schedule in hindsight, and in decoding the positions of one speculative verification step form a convoy. On Llama-3.1-8B-Instruct with DHSA routing at 128K tokens, Convoy needs 5.6$\times$ fewer sketch comparisons than per-block screening, cuts router time per layer from 22.6 to 8.2 ms, raises the prefill speedup over dense attention from 2.29$\times$ to 2.49$\times$ with unchanged task scores, and lowers the router's cost in speculative decoding from 62 to 21 $\mu$s per token. 

---
# Facet: Query-Anchored Tangent Summaries of Skipped Chunks for Long-Context Attention 

**Authors**: Yuchen Wang, Qisong Li, Xinyi Cao, Zihan Liu, Ming Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.23927)  

**Abstract**: Hybrid sparse attention keeps skipped chunks visible through summaries, but summaries built from key statistics are Taylor expansions of a chunk's log-partition around the zero query, far from real queries. We present Facet, which expands each chunk's log-partition around an anchor query near the queries that use it. One exact attention row per query block gives every chunk the anchor's log-mass, tilted mean key and value, and curvature along the block's main query directions, from which every query of the block follows by a second-order expansion. Convexity yields a bracket at no extra cost: tangent planes bound the log-mass from below, a curvature bound bounds it from above, and the width shrinks with the squared distance to the nearest anchor; a second-order remainder bounds the value error. The brackets give a per-row output-error bound that decides which chunks to compute exactly. On Llama-3.1-8B-Instruct, Facet cuts the log-mass error of zero-query summaries from 0.091 to 0.014, beats them by 1.0 point on RULER-64K at equal cost, and stays within 0.2 points of dense attention at a 2.15$\times$ prefill speedup while bounding the output error of every row by 0.20. 

---
# Compute, Commit, Retrieve: How Recurrent Computation Reaches Attention Memory in Hybrid Language Models 

**Authors**: Yihao Liang, Niraj K. Jha  

**Link**: [PDF](https://arxiv.org/pdf/2612.23920)  

**Abstract**: Hybrid language models interleave recurrent and attention layers, writing a fixed-size recurrent state and a key-value (KV) cache in sequence. On exact retrieval across four hybrid models, swapping the final state flips none of the answers. However, replacing recurrent-block contributions during prefill flips all of them. A query-time swap measures only what the final state holds; it misses what earlier recurrence already wrote into the KV cache. These results support a compute-commit-retrieve pathway: Recurrent blocks compute, attention layers commit to the KV cache, and the query retrieves. We trace this pathway by replacing recurrent-block contributions during prefill with counterfactual ones, recomputing (KV*, S*), and keeping only one modified memory before the query. Keeping only KV* preserves 70-93% of the prefill shift in answer margin, whereas keeping only S* flips no answer. On exact retrieval, this KV-carried shift lies mainly at the evidence token, inside the value vectors of a few deep attention KV heads. Under competing facts, entity-label bindings lie at each name, or at the next token in the Mamba-2 model, and resolve at read time. The same pathway extends to 8k-token contexts and complete generated outputs across SQuAD, reasoning, dialogue, and biographies. Overwriting only the KV entries of an edited SQuAD name and its next token recovers 84-93% of edited answers while recomputing four tokens instead of about 100. Evaluating a memory in a multi-memory model, therefore, requires tracing what it writes during prefill, not only what it holds at query time. 

---
# Rebase, Don't Re-Anchor: Exact Route Reuse for Long-Context Decoding without Full Rescoring 

**Authors**: Chenyu Hu, Ziming Qian, Yuhang Cao, Jie Zhou, Hao Lin, Xiaoyu Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.23896)  

**Abstract**: Sparse attention can reuse a decoding route across steps and prove it exact: chunk keys are frozen, so each omitted chunk's score is bounded by a line in the query's drift from an anchor. As the query moves, the bounds loosen, and the standard remedy rescores every chunk at a new anchor. We present Rebase, which never does. Bounds are attached to a few reference queries, and when a reference retires its bounds are rebased onto a newer one by the triangle inequality, without rescoring. Each step rescores only the chunks whose bound can reach the route's threshold within a lookahead, so the work follows how close chunks are to entering the route. Routes remain exactly those of scoring every chunk. We prove that rebased bounds stay valid and bound how often a chunk is rescored by its score gap, its norm, and the references' total drift. On Llama-3.1-8B-Instruct at 128K tokens, Rebase scores 72 of 2,048 chunks per step, against 174 for the best re-anchoring interval, with no full sweeps; it makes routing 9.6$\times$ faster than full scoring and decoding 1.48$\times$ faster, with unchanged task scores, and its scored share falls to 2.1% at 256K tokens. 

---
# jina-decision-v1: Efficient Decisions from a Token the Language Model Never Generates 

**Authors**: Antonis Krasakis, Emilia Garcia Casademont, Feng Wang, Han Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.23866)  

**Abstract**: Software often needs a closed decision inside its control flow, such as which team receives a ticket or whether an agent may run a tool call. We present jina-decision-v1, which takes a text state and one or more closed questions and returns a distribution over the answers each question offers. It adapts Gemma 4 26B-A4B, a mixture-of-experts model with 25.2B parameters and 3.8B active per token. Answer markers come from a separate embedding table, and a 267-row head scores them from the final prompt state, so no answer is generated. We train three low-rank fine-tunes with nested parameter targets on one mixture of general and security decisions and average them. We also assemble a security benchmark of 14 tasks over agent guardrails, policy and refusal, and security reasoning and triage, from 30 open-licence source repositories. jina-decision-v1 scores 82.3 on this benchmark, 7.9 points above the best external system, and 69.81 on the public text Decision Index 0.3, the highest among the systems we compare. The weights are released at this https URL under CC BY-NC 4.0. 

---
# Warnan: Large-Scale Nepali Language Adaptation through Continual Pretraining and Instruction Tuning 

**Authors**: Sagar Giri, Haitz Sáez de Ocáriz Borde, Saksham Sapkota, Yash Raj Shrestha, Prashnna K Gyawali, Binod Bhattarai  

**Link**: [PDF](https://arxiv.org/pdf/2612.23864)  

**Abstract**: Despite their multilingual capabilities, large language models (LLMs) continue to underperform on low-resource languages such as Nepali, which is spoken by over 30 million people. In this work, we investigate the effectiveness of large-scale parameter-efficient continual pretraining (CPT) for low-resource language adaptation. We introduce Warnan, a family of Nepali-adapted LLMs comprising Warnan-Lite (12B) and Warnan-Large (31B). We construct a deduplicated corpus of 12.14B Nepali tokens and select Gemma 4 as our base model family following a comparative tokenizer analysis. We perform LoRA-based CPT followed by supervised instruction tuning on 120K samples spanning question answering, summarization, and English-to-Nepali translation. At both model scales, CPT reduces held-out Nepali bits-per-byte by approximately 31%, improves Nepali Global-MMLU accuracy by 2.3 percentage points and NeCCo accuracy by 2.5-3.5 percentage points, while reducing English MMLU accuracy by less than one percentage point. Both instruction-tuned models outperform their official Gemma 4 counterparts in chrF++ and LLM-based evaluation scores across all three tasks. Controlled ablations establish the contribution of CPT to downstream performance and characterize the effect of LoRA rank. A human preference study involving 20 native Nepali speakers further supports these findings, with Warnan-Large preferred in 418 of 600 judgments across 30 questions. Finally, FP8 and INT4 quantization reduce checkpoint size by up to 3.3x with limited degradation in downstream performance. Our results demonstrate the effectiveness of large-scale parameter-efficient continual pretraining for improving low-resource language capabilities while largely preserving existing English knowledge as measured by MMLU. 

---
# Vector length shifts MTEB classification rankings under a fixed-penalty probe 

**Authors**: Miit Daga, Swarna Priya Ramu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23818)  

**Abstract**: Text-embedding models for routing and filtering documents are often chosen with the Massive Text Embedding Benchmark (MTEB). Its classification tasks score a model by training a logistic-regression probe with a fixed $\ell_2$ penalty on a few frozen vectors per class, and rescaling the vectors by $c$ is equivalent to dividing that penalty by $c^2$. An audit of the 254 English models with all classification scores finds 58 that return unnormalised vectors by their configuration and 7 more that probably do. Thirty-seven of them were re-scored through the benchmark's own pipeline with each vector normalised to unit length (83% of official task scores reproduce within half a point). At unit length, Banking77 accuracy falls for all 37 models and TweetSentimentExtraction accuracy rises for 35. In the seven-task classification ranking, Kendall's $\tau_b$ is 0.955 and 715 model pairs swap order. Thirty of the 37 models fall, by up to 58 places, and six of the seven that rise are static word-embedding models; the best-ranked of the 37 is 79th. In a 115-model subset, 34 of 37 rank changes keep their sign at ten times unit length and 21 at one tenth. On the Polish suite (30 models re-scored), $\tau_b$ is 0.928, supportive only, as just 76% of official scores reproduce. Standardising features before the probe makes it invariant to global scale; its scores are a median 0.37 points below the official probe's. Users should check whether each model normalises its output. 

---
# SAFER: Saturation-Aware Supervision Allocation for Feedback-Conditioned Self-Distillation 

**Authors**: Yixin Bu, Runze Xia, Renzhi Wang, Guanyun Zou, Lin Teng, Yuxuan Wang, Renkai Hu, Bohan Li, Hongliang Dai, Piji Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.23791)  

**Abstract**: Self-distillation policy optimization turns a sparse verifier outcome into dense token-level supervision by re-scoring a policy's own rollout under a feedback-conditioned self-teacher. Its dense loss is a token-mean, assigning every supervised position the same coefficient. We show it degrades over training because dense self-distillation saturates its own supervision: as the policy sharpens and solves more rollout groups, the budget drifts onto positions where the teacher has collapsed onto the token the policy already chose. These positions dominate the supervised support, yet a forced-continuation probe shows that following the teacher there yields negligible change in verified task outcomes. Crucially, this lack of continuation gain is not a property of certainty alone: in the small fraction where an equally collapsed teacher overrules the policy, the same intervention produces substantially larger outcome gains. Motivated by this contrast, SAFER reallocates the dense budget via a response-level evidence factor and a token-level factor attenuating only the conjunction of teacher certainty and teacher support for the emitted token, mean-normalized to preserve total coefficient mass exactly. Across science domains, transfer tasks, and model scales, SAFER consistently improves peak and final-checkpoint performance over strong baselines--a margin unreproducible by rescaling the dense weight and largely erased by shuffling its allocation within the support. 

---
# SMF-Bench: Measuring and Closing the Knowledge Gaps of Large Language Models in Sheet Metal Forming 

**Authors**: Zahra Sadeghi, Danish Tiro Galebotswe, Naichen Shi, Jian Cao, Ping Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.23759)  

**Abstract**: Large language models (LLMs) are increasingly asked for the domain knowledge that manufacturing process planning requires, yet how much of this knowledge they hold, and how reliably they apply it, has not been measured. We address this question for sheet metal forming, where a wrong blank size, number of draws or die radius leads to torn parts and damaged tools. We introduce SMF-Bench, the first LLM knowledge benchmark for sheet metal forming, with 2,839 questions that are each traced to a page of their source, and use it to assess ten proprietary and open-weight LLMs. The models recall facts well but are much less reliable when they explain a mechanism or judge a process choice. Their reliability improves substantially when the relevant documents are supplied with the question, which also allows locally run open-weight models to approach proprietary ones. Benchmark scores predict performance on process-planning tasks, and the pattern of failures shows where knowledge is missing. The benchmark thus allows an LLM to be assessed and improved before the model is trusted with knowledge-intensive forming decisions. 

---
# RealTimeTurn: An Inspectable Real-Time System for Multiparty Turn-Taking via Causal Floor Awareness and Action Selection 

**Authors**: Rutherford A. Patamia, Tianyuan Liu, Ye Zhu, Akan Cosgun, Wei Luo, Ming Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23750)  

**Abstract**: In multiparty conversations, a voice agent must determine whether to remain silent, acknowledge a speaker, or take the floor based on the audio context. Previous research has primarily focused on turn-taking predictions in two-party dialogues; however, accurate speech forecasts alone do not dictate appropriate agent actions. We introduce RealTimeTurn, an inspectable real-time system for causal multiparty floor awareness and action selection. Every 100 ms, a future-activity predictor estimates participants' speech activity up to 2 s ahead (AUPRC: 0.823 on AMI English and 0.855 on AliMeeting Mandarin), while an action policy selects WAIT, BACKCHANNEL (BC), or SPEAK for silent participants. Across 44 held-out meetings, a support-aligned policy (SA Policy) improves macro-F1 over a gradient-boosted policy (GB Policy) under plausibility-filtered evaluation (0.369 vs. 0.329; paired difference 0.040, 95% CI [0.018, 0.061]), reducing cut-ins and false starts by 71% and 76%, respectively. However, the legacy corpus-event evaluation reverses this ranking. A blind bilingual study of 120 clips found no reliable overall difference in perceived appropriateness (SA minus GB: -0.29, 95% CI [-0.80, 0.21]), motivating retention of the GB Policy for the demonstration. Through replay, live microphone, and hybrid modes, RealTimeTurn exposes predictions, uncertainty, actions, and latency, making the gap between predictive accuracy and action quality inspectable. 

---
# Do AI Reviewers Ask for More? Experiment Requests and Reviewer Follow-Up in Peer Review 

**Authors**: Zijun Zhang, Yupei Yang, Yifan Ma, Shikui Tu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23720)  

**Abstract**: Reviews generated by large language models (LLMs) are increasingly common: a detector labels about one fifth of reviews at the International Conference on Learning Representations (ICLR) 2026 as fully AI-generated. Experiment requests are a review's costliest demand on authors, yet few studies have measured both how many experiments AI-generated reviews request and how reviewers respond once authors run them. We pair AI-generated and human-written reviews of the same paper from ICLR 2024 to 2026. An LLM extracts each experiment request and labels the authors' response; human annotators validate samples. Across 3,000 review pairs from 2026, AI-generated reviews made 1.12 more new-experiment requests per review than human-written reviews. Among AI-edited reviews, only heavily edited ones differed significantly. Four LLMs reviewing some of these papers on their own also made more requests, even under a length limit. In 2026, authors ran more experiments for AI-generated reviews, yet these reviews less often received a follow-up; in 2025, their ratings rose less often after requested experiments were run (27% versus 38%). Overall, AI-generated reviews asked for more experiments, yet the experiments authors ran for them were less often followed up. Policies on LLM use may therefore need to cover the stages after the rebuttal. 

---
# What's Lost in Leaderboards? Use-Case-Specific Criteria for Preference-Based LLM Leaderboards 

**Authors**: Rachel M. Kim, Megan Li, Anna Kawakami, Fernando Diaz, Hoda Heidari  

**Link**: [PDF](https://arxiv.org/pdf/2612.23694)  

**Abstract**: Human preference-based leaderboards have become a central approach for evaluating generative AI (GenAI) models. However, these leaderboards record only which response users prefer while obscuring the reasons why, limiting the interpretability, usefulness, and validity of rankings. In this paper, we investigate the criteria underlying binary preference judgments in leaderboard-like settings across three common large language model (LLM) use cases: searching for specific information, editing provided text, and reflecting on personal relationships. Using an exploratory mixed-methods design combining 24 think-aloud interviews and a survey of 448 LLM users, we derive and validate comprehensive evaluation criteria for each use case. We find that most criteria are unique to specific use cases, rather than shared across use cases. Through a comparative analysis, we find that users surface unique criteria which are neither captured in previous papers nor derivable using computational methods from prior work. Based on our findings, we discuss recommendations for leaderboards conditioned on use cases and exploring alternative methods of eliciting diverse prompts from users in leaderboard interfaces. 

---
# Faithful but Wrong: Romanized Code-Mixed Queries Break Retrieval While Faithfulness Metrics Barely Move 

**Authors**: Srinivasa Sai Chava  

**Link**: [PDF](https://arxiv.org/pdf/2612.23682)  

**Abstract**: Hundreds of millions of people type their own languages in Latin script, mixing in English as they go. We ask what this does to retrieval-augmented generation, and find a failure that the faithfulness half of the standard monitoring stack barely registers on the answers it checks. On a 421-query testbed in Tamil, Telugu and Hindi whose romanized forms are fully human-validated, romanizing a query costs more than asking it in a different language altogether: against the strongest retriever tested, English queries beat romanized ones by +0.1426 nDCG@10 ($p = 4.4\times 10^{-17}$), and the pattern holds in all 9 language-by-encoder cells. The damage reaches the answer -- correctness falls 21.6 pp -- but the metrics a production system watches barely move. Lexical groundedness does not change at all (-1.0 pp, $p = 8.2\times 10^{-1}$); under two entailment models faithfulness falls 4.2 and 6.6 pp, making it 5.2x and 3.3x less sensitive than correctness to the same intervention -- though with wide intervals ([2.8, 17.9] and [1.7, 15.1]), so it is the direction that is robust and not the magnitude. We trace this to a specific blindness: among answers actually produced, correctness collapses from 68.5% to 2.3% depending on whether the answer is present in the retrieved context at all, while groundedness moves only from 79.9% to 71.3%. Finally we show the gap is partly repairable -- rank fusion over a query, its rule-based transliteration and an LLM rewrite closes 34.4% of it -- and chart how far native-script retrieval tolerates character noise. 

---
# How Context Shapes Linguistic Judgment by Humans and Models 

**Authors**: Hyewon Jang, Nikolai Ilinykh, Shalom Lappin, Sharid Loáiciga, Jey Han Lau  

**Link**: [PDF](https://arxiv.org/pdf/2612.23666)  

**Abstract**: We examine the influence of context on sentence relatedness judgment by manipulating two conditions (modality X relevance). We find that context raises sentence relatedness judgment by humans overall. Textual contexts raise relatedness judgments more than visual contexts, supporting a multi-channel model of working memory, described in the literature. Relevant contexts raise relatedness judgments for all sorts of sentence pairs, while irrelevant contexts only raise them for related pairs, supporting a discourse coherence effect, as identified in prior work. We find that proprietary models behave quite similarly to humans when integrating previous contexts, while open-source models do not, with irrelevant textual contexts being the strongest confusion case for them. 

---
# InDIM: Compact Encoders for Indian Languages 

**Authors**: Sudalai Rajkumar, Sairaam Varadarajan  

**Link**: [PDF](https://arxiv.org/pdf/2612.23664)  

**Abstract**: Indian-language text arrives in native scripts, in Latin-script romanization and mixed with English, yet most Indic encoders are trained mainly on native-script text and spend most of their parameters on large vocabularies. We present InDIM-small, a 32M-parameter encoder for 12 Indian languages and English. It pairs a 128K-piece Unigram tokenizer, built for native, romanized and code-mixed text, with a factorized 128-dimensional embedding that keeps the large vocabulary cheap. We initialise it from mmBERT-small and continue training on Indian-language text. Along the way we find that an activation outlier inherited from the initial model grows during continued training until it overflows fp16 and damages int8 inference; weight decay, a residual cap and a penalty on MLP inputs during the learning-rate decay remove the problem at no cost in loss. Fine-tuned on 15 benchmarks under one protocol, InDIM-small is never clearly worse than its 140M-parameter parent, is clearly better on intent, slot filling and one PII benchmark, and runs 2.7x faster on CPU. It is clearly ahead of the same-size IndicBERT v1 on seven of the 12 benchmarks with three seeds and level on the other five. It is competitive with 278-307M-parameter encoders on PII detection, hate detection and named entities, slightly behind IndicBERT v2 on intent and slot filling, and clearly behind on sentiment. Unlike the 278M IndicBERT v2, it stays accurate under int8 quantisation. We release the model, its tokenizer, ONNX exports and four fine-tuned task models under Apache-2.0. 

---
# Betting on Truth: Shaping LLM Metacognitive Confidence through Game-Theoretic Incentives and Batch Contrast 

**Authors**: Hang Gao, Dimitris N. Metaxas  

**Link**: [PDF](https://arxiv.org/pdf/2612.23649)  

**Abstract**: Large language models (LLMs) may possess internal signals correlated with answer correctness, yet these signals are not necessarily expressed faithfully through verbalized confidence. We argue that LLM metacognition should therefore be viewed not only as an intrinsic model capability but also as an elicited behavior shaped by external rules, incentives, and interaction contexts. Motivated by this perspective, we formulate confidence elicitation as a game theoretic mechanism design problem. Building on classical proper scoring principles, we introduce a correctness enhanced Brier payoff as a training free protocol that explicitly communicates the consequences of answer correctness and confidence misreporting. Its normative optimum corresponds to answer specific truthful probability reporting for an ideal expected payoff maximizer. We further introduce Batch contrastive elicitation, which presents multiple questions jointly and provides a local reference set to compare knowledge familiarity, ambiguity, reasoning complexity, and potential error sources. The payoff specification determines what confidence behavior should be rewarded, while batch contrast enriches the context from which confidence is formed. We evaluate these mechanisms on four benchmarks and five open-weight and proprietary LLMs. The results show that explicit scoring incentives and batch contrast improve confidence calibration, correct-versus-incorrect discrimination, and high confidence reliability, with more consistent benefits for stronger models and challenging factual tasks. These findings demonstrate that appropriately designed external mechanisms can help transform latent uncertainty signals into more reliable metacognitive behavior without parameter updates or access to model internals. 

---
# RelGraph-Judge: Verifying Inter-Claim Relations for Long-Form Factuality Evaluation 

**Authors**: Shubo Zhang, Zhengyi Zhao, Binyang Li, Kam-Fai Wong  

**Link**: [PDF](https://arxiv.org/pdf/2612.23642)  

**Abstract**: Large language models generate fluent long-form answers, but these answers often contain factual errors. Most factuality evaluators decompose a response into atomic claims and verify each claim independently against retrieved evidence. This approach detects incorrect facts but misses incorrect connections between facts that are individually supported. We define such an unsupported connection as a relational hallucination. We introduce RelGraph-Judge, a factuality evaluator that represents a response as a typed graph of span-grounded claims and expressed relations, spanning seven verifiable relation types such as causal, temporal, and identity. RelGraph-Judge converts each relation into a self-contained proposition and verifies claim and relation propositions separately, allowing it to distinguish claim errors from relation errors. To control retrieval cost, a graph-guided scheduler prioritizes highly connected units and reuses evidence across related units only when a coverage checker finds sufficient information for the target proposition. Otherwise, the system retrieves new evidence. We evaluate RelGraph-Judge on four complementary factuality benchmarks under a matched backbone, audit its relation predictions on a human-annotated subset of naturally generated responses, and use a separate LongFact set for efficiency analysis. RelGraph-Judge achieves a score MAE of 1.07 points against human F1@K' on FaStFact-Bench and 84.29% pairwise accuracy on RelPerturb. Coverage-constrained evidence reuse cuts search queries by 27.90% over retrieving independently for every unit, while the reported quality differences are not statistically significant. These results indicate that explicit relation verification can improve factuality evaluation while controlling the additional cost. 

---
# Detecting errors in intent-and-slot extraction by small local language models with single-pass token scores 

**Authors**: Oleksandr Kholodniak, Oleksandr Prokhorov  

**Link**: [PDF](https://arxiv.org/pdf/2612.23581)  

**Abstract**: Small local language models can produce valid-looking records that disagree with benchmark annotations. Signals available at inference were compared for selecting such records for review. First, Qwen2.5-3B, Gemma 3 4B and Qwen2.5-7B extracted intents and slots for 1,000 requests from MASSIVE, with one greedy and four sampled replies each. The field score is the negative log-probability of the least probable intent or slot token of the greedy reply. Its area under the receiver operating characteristic curve (AUROC) for detecting wrong records was 0.80-0.83, against 0.60-0.69 for disagreement, the share of samples that differ from the greedy record. A replication, with protocol and decision rule published before its development, test and format calls, ran Qwen2.5-7B and Granite 4.1 3B on the 700 SNIPS test requests and 500 further MASSIVE requests. The field score exceeded disagreement by 0.17-0.20 AUROC in all four comparisons, every 95% interval above zero. There, all four samples repeated the greedy record for 59-71% of wrong records. At 30% review by rank, the field score selected 30-62 more annotation mismatches per 1,000 requests than disagreement, leaving 22-28% errors among accepted records; at 10%, all four intervals of the difference included zero. Summing the field-token scores ranked errors slightly better than taking the worst token. Removing the label before each example answer in the prompt nearly eliminated text around the record on Qwen2.5-3B and Gemma 3 4B. All requests were short and in English; all runs used one machine. 

---
# VaxCC: Mapping the Evolution of Vaccine Discourse at Internet Scale 

**Authors**: Sanxing Chen, Zini Yang, Ilse Campos, Yukun Huang, Jun Yang, Lavanya Vasudevan, Bhuwan Dhingra  

**Link**: [PDF](https://arxiv.org/pdf/2612.23568)  

**Abstract**: Monitoring vaccine discourse at internet scale could help detect emerging narratives and understand shifts in vaccine concerns to inform public health communication. Online vaccine concerns may emerge across many websites and change in wording and framing over time, making it difficult to study at web scale and trace back to supporting evidence. We present VaxCC, a system that utilizes both the representation and reasoning capabilities of LLMs to extract vaccine topics from Common Crawl. From 20B web pages, we obtain 3.9M unique pages containing vaccine concerns in 148 languages and 50.6K topic groups spanning January 2018 through September 2026. We design an interactive dashboard where the users can examine the evolution of topics across time grouped using a validated taxonomy, and zoom in from broad patterns to individual records linked to their original pages. VaxCC quantifies how the global vaccine discourse has evolved over the past few years, with distinct trends visible in different concern families. We evaluate the quality of the labels produced by the system and demonstrate its effectiveness in both identifying emergent dialogue and retrospectively tracking narrative evolution with case studies, such as a new topic on the H3N2 subclade K flu variant appearing in December 2025. A demo is available at this https URL. 

---
# Bridge-Duplex: Bridging Semantic and Generative Streams for Full-Duplex Speech-to-Speech Dialogue 

**Authors**: Deok-Hyeon Cho, Hyung-Seok Oh, Jun-Hak Yun, Seung-Bin Kim, Max Morrison, Seong-Whan Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.23558)  

**Abstract**: Full-duplex speech-to-speech (S2S) dialogue requires dialogue-level semantic processing to remain coordinated with continuous frame-wise generation as conversational evidence evolves. Existing systems increasingly make semantic computation explicit, but how semantic state should persist, inform ongoing generation, and be updated throughout dialogue remains underexplored. We propose Bridge-Duplex, a persistent semantic-generative dual-stream framework for full-duplex S2S dialogue. Bridge attention connects the two streams on a shared causal timeline, exposing persistent semantic memory to ongoing generation. Dialogue next-latent prediction further regularizes semantic state evolution by predicting each subsequent semantic state from the current user-system state pair and next-token evidence during training. Bridge-Duplex improves multi-turn dialogue quality and context consistency over the underlying full-duplex models. Selective bridge attention preserves most of the multi-turn semantic performance of dense bridge attention while improving inference efficiency through selective semantic memory access. Audio samples are available at this https URL 

---
# Which Correct Answers Survive Quantisation? Paired Evidence from Ukrainian and English Questions in Small GGUF Language Models 

**Authors**: Oleksandr Kholodniak  

**Link**: [PDF](https://arxiv.org/pdf/2612.23549)  

**Abstract**: Small open language models are often run locally in quantised form, and a developer who replaces a full-precision model by a smaller file wants to know which answers will change. This study compares three instruction-tuned models of 3-4 billion parameters (Qwen2.5 3B, Llama 3.2 3B and Gemma 3 4B) at up to six precision levels of the GGUF format on 1,800 Global-MMLU questions asked in both English and Ukrainian, with speed and memory measured on a 16 GB laptop. Accuracy changed little down to 4 bits, and only one of 12 pre-specified language comparisons of the accuracy change was significant. Answers that the 16-bit model gave correctly in both languages were, however, lost more often in Ukrainian: at the default 4-bit level, 18.5% against 5.5% for Qwen2.5, 12.3% against 5.0% for Llama 3.2 and 11.7% against 6.1% for Gemma 3. In a separate exploratory analysis of all questions, standardising answer changes for the gap between the two best-scoring options at full precision reduced the Ukrainian excess at 4 bits from 12.8 to 4.6 percentage points for Qwen2.5 and from 8.1 to 1.0 for Llama 3.2; for Gemma 3 the difference reversed, from 5.4 to -7.2 points. Developers should therefore test quantised models on the target language and on the answers they already rely on, not on aggregate accuracy alone. 

---
# MemForage: Learning to Forage in Structured Memory via Reinforcement Learning 

**Authors**: Naen Xu, Wanqing Cui, Yibo Hu, Shixin Hong, Hengyu An, Meiguang Jin, Junfeng Ma, Chunyi Zhou, Yuyuan Li, Tianyu Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.23512)  

**Abstract**: Question answering over long-horizon dialogues is inherently challenging, as it demands tracking information accumulated across thousands of conversational turns. External memory architectures have emerged as the predominant approach to augmenting LLMs, yet they face critical limitations: compression-based memory discards retrieval-critical context, fixed single-turn access policies cannot adapt to question complexity, and sparse terminal rewards provide no per-step feedback to distinguish productive retrieval actions from redundant ones. We observe that the fundamental abstraction for long-horizon memory utilization is not a fixed retrieval workflow driven by LLMs, but an adaptive exploration process in which an autonomous agent iteratively queries memory and decides when gathered evidence is sufficient. We propose MemForage, an end-to-end agent for long-horizon dialogue QA trained through reinforcement learning to learn adaptive multi-turn foraging strategies over structured memory. MemForage couples a hierarchical episodic memory that preserves conversations without destructive compression, a multi-turn adaptive foraging agent whose search depth adjusts to question complexity, and a reward shaping mechanism comprising an abstention penalty, a redundancy penalty, and a consolidation bonus that provides fine-grained credit assignment. Our 7B-parameter MemForage achieves state-of-the-art performance on the LoCoMo benchmark, improving 4.84 F1 and 2.76 accuracy points over the strongest baseline, with the learned strategies transferring zero-shot to LongMemEval. Our work establishes a new paradigm for adaptive memory utilization in long-horizon dialogues. 

---
# Training LLM Agents to Recover from Tool-Response Interruptions 

**Authors**: Sirui Chen, Yutian Chen, Yuting Luo, Yu Wang, Beier Zhu, Hanwang Zhang, Shengjie Zhao, Chaochao Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23508)  

**Abstract**: Recent advances in large language models (LLMs) have substantially improved agents' ability to solve complex tasks through tool using. However, even an otherwise valid tool-use trajectory can be interrupted by a timeout, malformed response, or inconsistent content. Existing tool-use training methods primarily improve general tool-use capabilities under reliable responses, leaving recovery from such interruptions underexplored. To address this gap, we introduce an operational taxonomy of tool-response interruptions comprising runtime execution, response integrity, and content consistency. Building on this taxonomy, we propose TRIAL, an interruption-aware reinforcement learning (RL) framework that jointly learns recovery from controlled tool-response interruptions and tool use from clean trajectories. Experiments across three model scales on five benchmarks spanning general tool use and recovery from tool-side perturbations show that TRIAL achieves higher average performance than the corresponding base and GRPO baselines. In the recovery-focused evaluation, TRIAL also recovers more often from perturbations and incurs lower additional interaction costs than both baselines. Across seven out-of-domain benchmarks, the TRIAL-trained models also retain general-task performance. 

---
# SPECTER3: Embeddings for Scientific Search and Patent Retrieval 

**Authors**: Shriya Atmakuri, Dany Haddad, Varsha Kishore, Aryeh Tiktinsky, Doug Downey, Sergey Feldman, Amanpreet Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.23488)  

**Abstract**: Embedding-based retrieval of scientific documents powers literature search, recommendation, and reviewer matching. SPECTER2, released in 2023, is still one of the most popular models for these tasks, although embedding models built on large language models have since moved the field forward. We introduce SPECTER3, a family of embedding models for scientific papers and patents at 270M (small), 0.6B (base/late) and 4B (large) parameters, and SPECTER-Bench, with 11 training tasks, 28 development and 54 test sets sourced from Asta research-assistant usage logs, the Semantic Scholar paper and patent citation graphs, and public datasets. We add BM25 candidates to the mined hard negatives and remove likely false negatives with a learned cross-encoder (training sets) or relabeling with GPT-6.1 (evaluation sets). A recipe ladder including cross-encoder distillation, and ablations on the development sets measure what each training decision contributes. SPECTER3-base gains .065 nDCG@10 over its base model on the trained tasks and .033 on held-out tasks, and is .107 ahead of SPECTER2 overall. Our smaller models are on par with or better than larger general embedders: SPECTER3-base (.828) against Octen-Embedding-4B (.822), and SPECTER3-small (.802) against harrier-0.6B (.792). SPECTER3-large matches its teacher on the trained tasks (.843 vs .839) but lags on held-out tasks (.901 vs .934). In whole-corpus retrieval, SPECTER3-large (recall@100 .838) leads every embedder, and with Matryoshka training and quantization, SPECTER3-base's 1,024-bit binary codes (128 bytes per paper, .802) outperform the float embeddings of the model that serves Semantic Scholar's snippet search API (.774, 4 KB per paper). SPECTER3-late, a multi-vector model trained on the same data, rises from .771 to .824 nDCG@10, level with SPECTER3-base (.828). We release the models, the data, and the associated code. 

---
# Note to Self: Grounded Entity Memory for Conversational ASR 

**Authors**: Shanil Puri, Woojeong Jin, Yashish M. Siriwardena, Cindy Tseng, Jayadev Billa, Tanmay Laud, Mufan Sang, Shinji Watanabe, Subhabrata Mukherjee  

**Link**: [PDF](https://arxiv.org/pdf/2612.23471)  

**Abstract**: Human listeners adapt to a conversation's recurring vocabulary as a call unfolds; ASR systems do not. Conversational ASR is open-world: useful entities are unknown in advance and new ones emerge mid-call. Existing text biasing assumes a pre-specified vocabulary or trusted history within a bounded window, while feeding back a recognizer's own transcripts propagates errors and degrades recognition. We introduce open-vocabulary hypothesis-written memory (HWM), a grounded entity store in the shared text-audio embedding space of a frozen speech-LLM recognizer. HWM writes entities from its own ASR hypotheses as soft tokens; a lightweight retrieval head queries the store with projected audio and injects matching entries to guide decoding. No preknown vocabulary or ground truth is needed, and one mechanism serves both batch and chunk-streaming inference. Because retrieval is keyed by sound, memory adapts the frozen recognizer to the call's vocabulary, with acoustic queries offering suggestive tolerance to spoken variation. On TRADE, HWM achieves lower WER point estimates than the no-context floor in every evaluated cell (p < 0.001 under conversation- or recording-level paired bootstrap across Fisher, AgentCalls, and 15 unseen TEDLIUM talks), yielding 13.1-14.6% relative WER reduction (WERR) in batch and 27.0-29.0% WERR over the streaming floor (recovering 76-84% of the chunking penalty vs. the offline floor) on Fisher, 4.3-6.0% WERR on AgentCalls, and 12.7% batch / 14.6% streaming WERR on clean TEDLIUM. On public frozen Canary-Qwen-2.5B, HWM achieves lower point-estimate WER in all eight evaluated cells (significant in six), retaining roughly half of the read gain on AgentCalls. When one side of a conversation is known, as with a voice agent's turns, a co-trained text adaptor adds further gains. 

---
# Efficiency or Collapse? Reward Shaping for Token-Efficient Mathematical Reasoning in GRPO Under Sparse Verifiable Rewards 

**Authors**: Dhanashree Lele  

**Link**: [PDF](https://arxiv.org/pdf/2612.23441)  

**Abstract**: Reinforcement learning with verifiable rewards improves the mathematical reasoning of language models, but a reward that only checks whether the final answer is correct gives the model no reason to keep its reasoning short, even though longer reasoning costs more to run. A natural fix is to subtract a length penalty from the reward. In this work we study whether such a penalty makes reasoning shorter without hurting accuracy, and whether it matters which answers are penalized. We train Qwen2.5-0.5B-Instruct with Group Relative Policy Optimization (GRPO) on GSM8K under three rewards that differ only in their length term. The first has no length penalty, the second penalizes every answer, and the third penalizes only correct answers. On 500 GSM8K test problems that were never used in training, the model trained with the penalty on correct answers produced 26% fewer output tokens than the model trained without a penalty (137 vs. 185), and its accuracy was similar (43.4% vs. 42.0% under our predefined strict scoring, and 44.2% vs. 43.8% under lenient scoring). The penalty on every answer failed. Within the first ten training steps the mean completion length fell from 191 to 6 tokens, and the final model averaged only 3 tokens on the test set with no reasoning at all. It never recovered during the observed run, and its reward kept rising while its lenient accuracy fell from 37.2% for the untrained model to 3.0%. The training logs are consistent with a simple explanation based on how GRPO compares samples within a group. Early in training the correctness reward was zero for every sample, so the length term was the only part of the reward that varied. We also find that the measured gain of GRPO over the untrained model depends strongly on answer formatting, since it is 42 points under strict scoring but only 6.6 points under lenient scoring. 

---
# Mind the Gap: A Diagnostic Study of Hybrid ICD Coding 

**Authors**: Zhisheng Sa, Leibo Liu, Sanja Lujic, Louisa Jorm, Oscar Perez-Concha  

**Link**: [PDF](https://arxiv.org/pdf/2612.23415)  

**Abstract**: Automated International Classification of Diseases (ICD) coding balances precision on common codes with coverage of rare and unseen codes. Supervised discriminative classifiers perform well on frequent codes but cannot predict codes outside their training set, whereas large language model (LLM) pipelines can retrieve from a broader codebook but are more expensive and less precise on common codes. We investigate whether a hybrid system resolves this trade-off. We build a two-stage hybrid and use it as a diagnostic instrument to find where the pipeline fails, and why. Oracle ablations on MIMIC-III and MIMIC-IV identify the LLM band verifier as the main bottleneck. Across prompts, the precision of accepted band codes stays at 0.22 to -.25 on MIMIC-III, near the 0.19 base rate: prompts shift the trade-off between false accepts and false rejects without improving separation. Ten prompt variants and a six-fold larger verifier do not fix it in our tests, and retrieval upgrades address a different failure mode. The hybrid trades micro-F1 for long-tail recovery at a cost of about five erroneous codes per correct recovery. Codes outside the classifier's training set become reachable through retrieval, but not accurate: out-of-distribution F1 stays far below deployment grade (0.085 and 0.049 micro-F1 on MIMIC-III and MIMIC-IV respectively). Overall, the results support a discriminative-first deployment strategy: use per-class thresholds for common codes, apply targeted fixes to tail-specific components, and retain a human coder in the loop. 

---
# A Benchmark for Long-Horizon Reasoning with Dispute Resolution 

**Authors**: Chu Fei Luo, Kevin Wang, Charles Zhu, Samuel Dahan, Xiaodan Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23283)  

**Abstract**: Applying large language models (LLMs) to legal applications has significant social implications. While law is a domain that could significantly benefit from recent advances in LLMs, evaluating these systems remains an open challenge, at the core to which is measuring proficiency in legal reasoning, due to its inherent importance for legal tasks. In this paper, we introduce new datasets for evaluating the quality of execution in open-ended, long-horizon legal research tasks grounded in real-world disputes and their resolutions. This dataset is seeded with expert-written annotations, then synthetically augmented through legally equivalent but semantically distinct variations. We propose ten expert-informed criteria that characterize a high-quality legal answer, covering dimensions such as factual accuracy, legal relevance, reasoning quality, citation support, and practical usefulness. We develop test datasets and synthetically expand them through controlled ablations of individual facts, enabling fine-grained analysis of model robustness and sensitivity to case-specific evidence. Based on this, we establish the performance of frontier LLMs across multiple environments, providing comparative insights into their strengths and weaknesses in the complex legal research setting. 

---
# Validate, Diagnose, Distill: Meaning-First Evaluation of LLM Text Simplification for Accessible Psychosocial Counselling 

**Authors**: Eric Rudolph, Philipp Steigerwald, Jens Albrecht  

**Link**: [PDF](https://arxiv.org/pdf/2612.23275)  

**Abstract**: For readers with cognitive or language impairments, text-based psychosocial counselling is often written in inaccessibly complex German. Our mobile counselling app therefore translates counsellor messages into simplified language on demand. The scenario is critical because a simplification error can distort therapeutic meaning. We present a three-stage study (validate, diagnose, distill) of this setting and show that the simplifications that an LLM judge scores better often lose more meaning. Validate: against 1,465 human ratings, a pairwise LLM judge prompted with the domain's plain-language rules reaches the correlation of trained raters and is robust to position bias and self-preference. Diagnose: a critic-refine loop (the loop) built from this judge wins its duels. But the criterion favours simplicity over meaning preservation, and in counselling an omission may remain invisible to the reader. When we score meaning first, the verdict flips in the duels that meaning decides: the loop silently drops or dilutes twice as many of the source's core messages as a larger zero-shot model. A blind human study confirms the reversal. Distill: a 3B on-premise student model reaches meaning parity with its $\sim 40\times$ larger teacher when distilled from the meaning-preserving zero-shot outputs rather than from the loop. The teacher's remaining advantage (65:35) lies entirely in simplicity. 

---
# PACE: Progress-Aware Curriculum from Execution Feedback for Agentic Reinforcement Learning 

**Authors**: Hongyu Wang, Li Wang, Zhechen He, Haotian Zhou, Haoxuan Ma, Haoran Xu, Huiming Wang, Lei Lv, Feng Hong, Mengyu Zhou, Dexin Wang, Ruihui Li, Xiaoxi Jiang, Guanjun Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.23090)  

**Abstract**: Reinforcement learning for LLM agents is costly because trajectory collection requires repeated model generation and environment interaction. Partial rollouts from historical pre-error contexts avoid regenerating prefixes and concentrate exploration near failures, but their allocation must account for learning progress across failure modes and the changing relevance of historical contexts to the evolving policy. We propose PACE, a Progress-Aware Curriculum from Execution Feedback that combines hierarchical curriculum scheduling, skill-conditioned on-policy self-distillation, and error-incidence-weighted policy updates. PACE maintains a pool of pre-error contexts grouped by task type and diagnosed error type, then prioritizes categories with larger recent reductions in diagnosed error incidence. Within each selected category, it favors contexts with lower prefix policy drift, less recent reuse, and larger predictive entropy differences relative to the task's initial context. The current policy learns jointly from fresh partial and full-task rollouts using outcome advantages and skill-derived token-level advantages, with current category error incidence scaling their combination for local updates. Full-task rollouts preserve learning from initial states and continually refresh the error statistics and context pool. Experiments on ALFWorld, WebShop, and search-based question answering across two model sizes demonstrate the effectiveness of PACE. 

---
# Artificial Intelligence for Predicting Patient Reported Outcome Measures (PROMs) Scores from Free Text: A Proof-of-Concept Study with the EuroQol-5D-3L and Transformer Models 

**Authors**: Arivazhagan Karunakaran, Mehul Motani, Evangelos Kontopantelis, Jose M. Valderas  

**Link**: [PDF](https://arxiv.org/pdf/2612.23052)  

**Abstract**: Background: Patient-reported outcome measures (PROMs) typically use standardized questionnaires that may not capture individual health experiences. Natural language processing offers opportunities to predict PROM scores from free-text patient narratives, but feasibility and data requirements remain uncertain. Objective: To evaluate transformer-based models for predicting EQ-5D-3L scores from patient narratives and examine the effects of sample size, narrative length, and data augmentation. Methods: This proof-of-concept study used synthetic patient narratives representing all 243 EQ-5D-3L health states. BERT, BioBERT, and DistilBERT were fine-tuned for regression using sample sizes of 100-850, narrative lengths of 100-1000 words, and different augmentation conditions. Performance was evaluated using fivefold cross-validation and additional datasets generated by ChatGPT and DeepSeek. Results: All models predicted EQ-5D-3L scores across the evaluated configurations. Optimal performance was achieved with 850 samples and 100-word narratives, yielding a mean squared error of 0.03 (95% CI: 0.02-0.04), mean absolute error of 0.13 (95% CI: 0.13-0.15), explained variance of 0.77 (95% CI: 0.64-0.77), and intraclass correlation coefficient of 0.85 (95% CI: 0.81-0.87). Shorter narratives generally outperformed longer narratives, while data augmentation improved predictive performance. Conclusions: Transformer models show promise for predicting EQ-5D-3L scores from synthetic patient narratives. Reliable performance was observed with as few as 250 samples of approximately 100 words each. These findings provide a methodological basis for AI-based PROM assessment, although validation using real patient-authored narratives is essential before clinical implementation. 

---
# SafeUMM: Safety Alignment of Unified Multimodal Models with Learned Refinement and Utility-Aware Rewards 

**Authors**: Viet Nguyen, Chi Tran, Anh Nguyen, Vishal M. Patel  

**Link**: [PDF](https://arxiv.org/pdf/2612.25141)  

**Abstract**: Unified multimodal models (UMMs) integrate multimodal understanding and image generation within a single model, but improving safety across both capabilities while preserving utility remains challenging. Our analysis shows that directly optimizing both tasks with GRPO and safety rewards improves understanding safety but does not improve image safety, whereas zero-shot prompt rewriting improves image safety but weakens generation quality on benign prompts. We propose SafeUMM, a safety alignment framework for UMMs that combines learned prompt refinement with utility-aware reward design. SafeUMM uses the model's understanding ability to rewrite harmful generation requests into safer alternatives before image synthesis, while leaving benign requests unchanged. To guide this process, we design rewards that balance safety with helpfulness, preservation of benign intent, and image faithfulness. These rewards discourage the model from achieving safety by discarding useful content. Understanding, refinement, and generation are jointly optimized with GRPO using separate advantages for each branch. Experiments on Janus-Pro and BAGEL show that SafeUMM improves safety in both understanding and generation while largely preserving their general capabilities. 

---
# The Case for Machine Cognition 

**Authors**: Adrian de Wynter, Mervat Abassy, Dominika Agnieszka Długosz, Xiangjue Dong, Karolina Drożdż, Anubhav Jangra, Jiseon Kim, Wei Li, Afra Mashhadi, Trung V. Phan, Kunal Samanta, Sunayana Samavedam, Tangming Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.25135)  

**Abstract**: Learnt artificial systems now display capabilities that invite cognitive description (analogy, planning, apparent theory of mind) alongside failures that no human or animal would show. Research on these systems spans machine learning, psychology, neuroscience, linguistics, and philosophy, each with its own methods, definitions, and standards of evidence. As a result, findings are difficult to compare and sometimes contradictory, and proposals to improve their rigour have themselves developed largely in parallel. We argue that \textbf{machine cognition}, the study of the cognitive processes (if any) underlying the behaviour of learnt machines, should be established as a branch of cognitive science, complementary to the study of human and non-human animal cognition. Evidence suggests that machines are not wholly distinct from biological cognisers. Yet their characteristics (they can be copied, reset, ensembled, and inspected at will) mean that theories built for organisms account for only part of their behaviour, and that methods built for organisms do not transfer automatically. The remainder must be studied on its own terms, with methods that neither presuppose nor rule out human-like processes. Bringing existing efforts under shared levels of analysis and principles, and building a community around them, would make results easier to interpret, compare, and build upon. To this end, we propose (i) a scope defined by an explanatory gap rather than by contested notions such as intelligence or consciousness; (ii) Marr's levels of analysis, extended with a learning level, as a common framework for stating claims; (iii) methodological principles adapted from cognitive science and related fields; (iv) an agenda of open problems; and (v) concrete changes to how claims about machine cognition are reported and reviewed. 

---
# Hearing Notes, Missing Melodies: Why Frontier Audio Models Need Relational Pitch Geometry 

**Authors**: Haochen Luo Qi Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.25128)  

**Abstract**: Audio language models can now name single musical notes and tell which of two notes is higher. Yet their relative pitch, the intervals and chords that make up melody and harmony, lags far behind. We argue that the bottleneck is structural: audio tokens do not expose the translation symmetry of log-frequency pitch. We introduce Pitch-RoPE, a lightweight side stream that brings rotary position embeddings (RoPE) to pitch. It rotates attention by log-frequency, making intervals invariant to transposition. A third-order chroma bispectrum separates chords that share the same pairwise intervals, such as major and minor. A gate reading only the question learns by itself whether a question needs relative pitch, absolute pitch or neither, without routing labels and even for unseen phrasings. Trained on about 49k pitch items from four synthetic waveforms, Pitch-RoPE on Qwen2.5-Omni-7B raises the official PitchBench relative-pitch score from 36.3% for same-data fine-tuning to 51.9% and harmony from 23.2% to 53.5%, leads GPT-6.3 Astra by 47 to 79 points on intervals and chords, and reaches 82.9% and 83.1% on real guitar melodies and chords from MusicListenBench and 86.0% on 34 real instruments never seen in training, while preserving speech and general audio. Ablations confirm that the gain comes from the geometry itself, and the recipe transfers unchanged to other audio language models, as shown on Audio Flamingo 3 and Gemma 4. Code: this https URL 

---
# Tokenizer Choice and the Measured AdamW--SGD Gap in Small Language Models 

**Authors**: Anastasiia Barkina, Arsenii Varaksin, Dmitrii Koptev, Dmitrii Rovnyago, Vitalii Antipovich  

**Link**: [PDF](https://arxiv.org/pdf/2612.25092)  

**Abstract**: Token-frequency imbalance is one proposed reason AdamW outperforms SGD in language modeling. We examine how tokenizer choice changes the measured SGD-minus-AdamW validation-loss gap in a small GPT-2 model on TinyStories and WikiText-103. Defining rare tokens as a fixed fraction of the vocabulary selects very different shares of token occurrences. We instead use five common limits on the share of training-token occurrences assigned to rare types. At 10,000 steps, Standard BPE has larger rare-target gaps than Shifted and boundary-free BPE at every limit, on both corpora and in all three seeds. At the 1\% limit on TinyStories, the gaps are 2.00, 0.44, and 0.47 nats per selected target, respectively. Both variants nevertheless have larger mean whole-validation per-target gaps at this horizon. On TinyStories spans labeled rare by one tokenizer but frequent by another, the larger gap per source byte is associated with the tokenizer using rare tokens. Fresh runs also show smaller rare-to-frequent relative parameter updates under Standard than Shifted BPE. Tokenization changes prediction units and modeled information, so these diagnostics neither rank common-text quality nor isolate a frequency mechanism. A smaller rare-target gap is therefore not, by itself, evidence of better optimization. 

---
# Theta: A Foundation Model of Neural Networks 

**Authors**: Boris Knyazev, Urban Lutz, Damian Falk, David Jin, Aron Asefaw, Léo Meynent, Moritz Grävinghoff, Tobias Ettling, Konstantinos Tzevelekakis, Rico Städeli, Damian Borth  

**Link**: [PDF](https://arxiv.org/pdf/2612.25075)  

**Abstract**: Today's neural networks learn from text, images, or code. We introduce Theta, a foundation model that learns from neural networks themselves by encoding and decoding their weights directly. Theta is a family of transformer autoencoders (200M, 1B, and 3B parameters), each pretrained without labels on 170B weight tokens from 50,000 open-weight models, which we curate from a pool of more than 3.2 million models on Hugging Face. It compresses the weights of an arbitrary network 2x into a smooth, differentiable latent space and decodes latents back into functional weights. Although Theta is only pretrained with a reconstruction objective, it shows several capabilities out of the box: (i) Embedding, (ii) Reconstruction and refinement, and (iii) Latent optimization. Larger Theta models are better on most tasks, and at equal compute a larger model helps more than more training tokens. 

---
# AnchorOpt: Structured Runtime Optimization in Agent Harnesses 

**Authors**: Wei Sun, Tenzin Gyaltsen, Ruofeng Liu, Linh Tran  

**Link**: [PDF](https://arxiv.org/pdf/2612.25069)  

**Abstract**: Agent harnesses govern consequential runtime decisions around language models, including tool invocation, persistent-state modification, and error recovery. Optimizing these decisions jointly is challenging: intervention placement determines what can be observed and executed, signals and policies must be designed together, and local modifications interact through downstream trajectories. We introduce AnchorOpt, a structured runtime optimization framework that decomposes this coupled runtime-control problem into tractable local decisions within a fixed agent loop. First, backward localization identifies consequential decisions from residual failures, while runtime boundaries constrain observable signals and feasible interventions. Second, the optimizer searches for local policies under available signals and expands the signal representation when search stalls. Third, accepted controllers are installed sequentially, with residuals re-mined and candidates evaluated against the evolving incumbent by their downstream task value. The resulting controllers have explicit runtime activation and execution semantics. Experiments on BFCL Agent Memory and AppWorld demonstrate improvements across multiple host models and environments. We further show that local runtime optimization can complement global prompt optimization, yielding additional gains when composed with GEPA. Finally, we evaluate optimization and deployment costs, cross-host transfer, repeated-execution reliability, and constraint-mitigation trade-offs. 

---
# Digital personas, human biases: Measuring math-related gender biases and anxiety in LLMs 

**Authors**: Luisa Porzio, Ali Aghazadeh Ardebili, Francesco Gariboldi, Anthony Tricarico, Massimo Stella  

**Link**: [PDF](https://arxiv.org/pdf/2612.25052)  

**Abstract**: Purpose - Large language models (LLMs) can tackle math problems, yet evaluating model accuracy alone overlooks any potential stereotypes conveyed through LLMs' textual responses. Here, we investigate the cross-modal stability of some math-related gender biases in synthetic personas generated by 14 LLMs within the Math Education Digital Shadows framework. Design, methodology, approach - Across male- and female-coded personas, we compare: (i) psychometric responses (AMAS and MSEAQ); (ii) free associations captured via behavioural forma mentis networks; (iii) math-solving accuracy and confidence. A pooled regression compares the gender difference with the difference associated with explicit dislike of mathematics. Findings - Gender differences were limited across psychometric instruments: 6 of 28 model-scale comparisons were nominally significant. Female-coded personas expressed slightly more negative valence towards mathematics than male-coded personas (33.3% versus 30.0%; Cramer's V = 0.035), with no comparable difference for science. Explicit dislike of mathematics was associated with a substantially larger shift in anxiety-related responses than gender (8.6 versus 1.0 points), whereas mathematical accuracy and confidence showed no consistent gender separation. Originality, value - A cross-modal audit asks whether a conclusion survives when the representation changes. These findings show that math-related gender bias is not a fixed feature of LLMs: whether it emerges depends on which model is tested and, crucially, on how its responses are measured. 

---
# Attributive Foundations: A Pre-Logical Theory of Attributed Structures and Lax Signature Squares 

**Authors**: Yuri Ximenes Lecca, Willian Goulart Gomes Velasco  

**Link**: [PDF](https://arxiv.org/pdf/2612.25049)  

**Abstract**: Motivated by the semantic and ontological structure of multiparadigm programming languages, we introduce Attributive Foundations (AF), a proposed pre-logical foundation in which attribution is primitive and structures have the form $x \mathrel{:=} ((X \mathrel{::} t_0) \mathrel{::} p_0)$, combining a carrier, structural attributes, and defining properties while preserving carrier membership. We develop general closure and factorization machinery: Moore systems generate least closed substructures and higher-order systems; recursive image and preimage transports yield lax-square descriptions of morphisms; and, whenever the relevant initial subobject and final kernel quotient exist, every structure morphism factors as a strict quotient, a base-bijective comparison, and a strict inclusion. We also prove equation preservation in the stated operational setting and present examples from algebra, topology, measure theory, logic, and transition systems. For the formal core, we fix a universe-indexed typed syntax and axioms for two theories: a classical tagged-set theory $\mathsf{AF}^{\mathrm{tag}}_{\omega}$ and an intuitionistic companion $\mathsf{AF}^{\mathrm{tag},\Omega}_{\omega}$. We prove relative consistency of the classical theory from the stated inaccessible-cardinal assumptions and construct an internal model of the intuitionistic companion in the stated topos and universe environments. The non-Boolean models satisfy the intuitionistic branch rather than the classical decidability axiom $\mathtt{Dec}(X) = \mathtt{Pow}(X)$. Self-hosting syntax and proof predicates, machine-checked verification, and proof-theoretic conservativity are outside the scope of these results. 

---
# BADAS-3-Edge: A Driving World Model That Runs on the Dashcam 

**Authors**: Roni Goldshmidt, Yossi Kindi, Hamish Scott, Lorenzo Niccolini  

**Link**: [PDF](https://arxiv.org/pdf/2612.25011)  

**Abstract**: Driving world models learn rich representations of how scenes evolve, and models built on them can anticipate collisions, predict future trajectories and estimate ego-motion from a single dashcam. Their size, input resolution and per-frame window recomputation, however, put them far beyond the inexpensive processors inside production dashcams. We present BADAS-3-Edge, a 29M-parameter causal video transformer that carries all four outputs of the 1.04B-parameter BADAS-3.0 model (collision risk, six candidate trajectories with a selector, ego pose and speed) onto a dashcam with a 1 GB NPU. The student is initialised from an in-domain driving world model and distilled from the teacher. A key-value cache and two phase-shifted, weight-shared streams replace the window recomputation and give one output per frame at 8 Hz; over an hour of sustained operation on the camera no step exceeded the frame period. The student ranks collision risk within a few hundredths of AP of models ten to thirty-six times larger, and selecting one of its candidate plans, rather than averaging them, doubles the number of reconstructed real crashes it passes. Controlled studies show that the in-domain world-model prior matters as much as depth for a model this small, and that training through the cache recovers most of the trajectory accuracy that a window-trained model loses when it streams. The student is offered as a hosted model. 

---
# Looped Delta N-gram: Recitation as the Address of a Forward-Written N-gram Memory 

**Authors**: Hao Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.24932)  

**Abstract**: Delta N-gram (arXiv:2610.31125) showed that a language model can write new facts into a sparse N-gram table with forward passes alone while keeping backbone weights frozen; the challenge is reading a fact back without repeating its write-time phrasing. We close the loop by using autoregressive generation as the memory address. In Looped Delta N-gram, a frozen backbone encodes evidence in 128-token blocks and writes bounded vectors into normalized 1-3-gram rows under a frequency-scaled radial cap and a differentiable frequency-priced quadratic program with budget B. At question time, with no evidence in context, a recite-then-answer readout restates supporting facts; each generated token forms the next 1-3-gram address before decoder layer 2, pulling stored continuations into the residual stream. We formalize the discounted least-squares write family, the budget's cross-row competition Jacobian, Bucket-Delta as bucket-local linear delta-attention, and a frozen expert-code fallback via binary cosine equivalence and a bivariate-normal surrogate. On frozen Qwen3-8B across 3,095 unseen questions, Mean-Slot answers 499/1,307 memory questions vs. 21 closed-book and 916 full-context (53.4% of full-context memory gain), outperforming direct readout by 17.5 pp and full context on two-hop bAbI QA2 (66.7% vs. 40.0%), with unwritten-text drift within check lines overall (0.0037 nats/token, 2.16% flips). Frozen-checkpoint diagnostics reveal a single-write vs. 16-round overwrite trade-off (Bucket-Delta 95.8% vs. Mean-Slot 25.0%) and isolate the three-condition failure boundary on natural text (HotpotQA, LoCoMo, 35,000-write chain). On Qwen3.8-Flash-Next's native table, the loop lifts memory answers from 38 closed-book to 135/1,307 (9.1% of the 1,065 net full-context gain from 38 to 1,103), with weaker 2%-step writes, above-line drift (0.0211 / 5.89%), and replicated HotpotQA derailment (38 -> 29/97). 

---
# Some Rude Prompts Beat Polite Ones After Retries in Multilingual Code Generation and Repair 

**Authors**: Saman Sarker Joy, Cleo Sarker  

**Link**: [PDF](https://arxiv.org/pdf/2612.24854)  

**Abstract**: We test how prompt tone affects code generation and repair on 250 Mostly Basic Python Problems (MBPP). MBPP-SA-Tone gives each task eight phrasings in Bengali, Hindi, Nepali and Urdu. Five models see one example and have up to ten attempts to pass the full test suite. By attempt ten, polite requests led blunt or hostile requests by 1.14 percentage points on average. The politest request led the rudest by 5.8 points for Qwen3 in Urdu. The rudest finished ahead in four of five Hindi comparisons. Hindi GLM-4.6 tied on the first attempt and finished at 94.8% with the rudest request and 90.4% with the politest. Retries also narrowed some gaps. Mistral Nemotron's 6.4-point first-attempt advantage for the politest request in Nepali fell to 4.0 points. 

---
# Forgetting Is Affordable When Information Is Recoverable: Unbounded-Context Hybrid LLMs with $O(1)$ GPU Memory 

**Authors**: Yingming Mao, Siyuan Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.24831)  

**Abstract**: Conventional key-value (KV) caches grow linearly in GPU memory with context length $T$. We introduce SpillKV, a four-tier memory architecture for hybrid recurrent-attention LLMs built on one principle: forgetting is affordable when information is recoverable. SpillKV bounds GPU memory and per-step cache reads to $O(1)$ across recent tokens (L0), a fixed recurrent summary (L1), and learned verbatim passages (L2), while mirroring the full transcript as host text (L3). Through frozen-prefill reinforcement learning over internal cache-status cues, the model learns to tell what it remembers from what has faded or overflowed--answering directly when facts fit in GPU memory, or searching L3 and re-reading excerpts without prefix recomputation. On Qwen3.5-9B and Qwen3.6-35B-A3B, SpillKV yields three findings: (i) general skill is preserved (comparable five-benchmark averages); (ii) forgetting stays recoverable across millions of tokens--reaching 8/9 boundary-exact (5/9 strict) paired 4M recall on 9B in flat GPU memory vs. 1/9 for 16x YaRN, and adaptively shifting 9B 1M lookups from 0% to 100% across 1--10,000 facts; and (iii) selective memory strengthens long-horizon agents, more than doubling 35B-A3B LongMemEval over a matched sliding-window agent (20.5 to 45.3 at $KV \le 768$, ~130x smaller than 100K Full-GQA KV). 

---
# VisualReasoningGym: Adaptive and Verifiable RLVR Datasets for Compositional Reasoning Across Scientific and Natural Images 

**Authors**: Ashkan Mirzaei, Ximing Lu, Muhammad Khalifa, Aviral Kumar, Karan Sapra, Atefeh Sohrabizadeh, Yejin Choi, Jan Kautz, David Acuna  

**Link**: [PDF](https://arxiv.org/pdf/2612.24740)  

**Abstract**: We experimentally identify a limitation of static visual datasets for training multimodal reasoning models with RLVR: each image stays tied to a fixed question that provides learning signal only for some models, and only until they master it. Yet the same images and their annotations can support questions that recover that signal and increase the complexity of the reasoning task. We argue that visual datasets should be represented as a generative process over images, annotations, and reasoning operations, with questions generated during training at the policy's learning frontier, and during evaluation at increasing difficulty until the model fails. We instantiate this vision in VisualReasoningGym, a framework that repurposes existing datasets into adaptive, verifiable RLVR datasets that connect perception to reasoning. It samples atomic visual tasks per image as individual questions and composes their answers using parametric reasoning programs, ranging from algebraic expressions and recurrences to combinatorials. The model must answer each visual question from the image and carry out the reasoning operation on its own answers to get the final answer. Rollout feedback adjusts compositional difficulty dynamically. We evaluate VisualReasoningGym as (1) a source of on-policy RL training data and (2) a benchmark to measure compositional proficiency. During evaluation, even the best of 7 frontier models completes 8 difficulty levels of our benchmark on only 71.4% of images. During training, continuing RLVR from Qwen3-VL-8B raises held-out accuracy by +17.9 points and pass@5 compositional proficiency from 4.68 to 6.07 of 8 levels (within the range of the frontier models evaluated zero-shot). The gains transfer to 11/14 external benchmarks and to another model family, Nemotron-Omni (+7.6 accuracy points). 

---
# Confidence-Routed Cascades From Encoders to Large Language Models for Fast Detection of Unsafe and Jailbreak Prompts 

**Authors**: Abdulazeez Mohammed, Narin Bilal, Buse Yaren Kazangirler, Alimata Olabissi, Dini Zinatou, Ammar Mohammed  

**Link**: [PDF](https://arxiv.org/pdf/2612.24715)  

**Abstract**: Guardrails for large language model (LLM) chatbots must catch harmful requests and jailbreaks, avoid refusing safe prompts, and add little latency to every request. Lightweight classifiers are fast but brittle under distribution shift, while LLM-based guards are more robust but slow and billed per call. We study a two-stage cascade in which UltraBERT-150M, an encoder fine-tuned on ToxicChat, scores every prompt locally and defers only its least-confident prompts to JEV, a closed decision model served remotely. We formalize the cascade's error, latency, and cost, showing that routing by validation quantiles is invariant to calibration, that the cascade beats a component on a metric exactly when it defers the region where that component errs, and that the deferral budget determines which model sets tail latency. With a 10% validation budget, the cascade sends about 8% of ToxicChat test prompts to JEV and reaches an F1 score of 83.5 (single encoder) and 84.8 (ensemble), significantly above UltraBERT alone (79.8) and matching or exceeding JEV alone (81.0). Random routing with the same number of JEV calls barely changes F1 (79.9), so the gain comes from the confidence signal rather than from consulting JEV. Mean latency falls from 256.7 to 38.7 ms per prompt, a 6.6-fold reduction. On 1,097 JailbreakBench attack prompts from five attack methods, the encoder detects only 61.3%, but 43% are deferred without retuning and detection rises to 83.2-85.9%. Out of domain, JEV alone remains more accurate; the remaining misses are confident encoder errors on adversarial-suffix attacks. 

---
# Transformers Are Wave Transformers: A Hypothesis and Experimental Evidence 

**Authors**: Zhenyu Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.24689)  

**Abstract**: We hypothesize that Transformers act as wave transformers by modulating, mixing, and selectively transmitting oscillations across token positions. We test three predictions in Qwen3-0.6B-Base without low-bit quantization. First, token roles should predict the amplitude and phase of a task-relevant component of attention scores. On irregularly spaced lookup tables, a sinusoid with 32 frozen coefficients indexed by token roles recovers 98.2% of the mean pairing-margin loss caused by removing the score contribution of one rotary coordinate pair. A template indexed by position modulo four recovers 41.7%. Second, phase and mixing rules should predict changes in internal activations. A phase rule calibrated on one-token delimiter shifts predicts the effects of larger shifts. Across four periodically formatted input sources, it reduces squared error at a layer-2 feed-forward block by 68.34% to 86.92% relative to predicting no change. Two-tone perturbations yield the predicted sum and difference components under two of three tested conditions. Third, frequency-dependent responses should influence model outputs. A layer-9 attention head retains a low-frequency preference when its attention weights are frozen. Subtracting the isolated value contribution changes final logits more at low frequencies. Matching intervention magnitudes reduces the between-head preference ratio from 1.713 to 1.007. These findings support the hypothesis for specific computations in one model. Cross-model replication is underway. Whether distinct facts occupy independently readable frequency bands remains open. 

---
# SEA: Stateful Execution Environment for Conversational Big Data Analytics 

**Authors**: Rohit Kumar, Ajay Anil Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.24641)  

**Abstract**: Large language model (LLM) agents are increasingly applied to data analytics, but existing systems often treat each user request independently, leading to inefficiency and fragmented multi-turn interactions. We argue that effective agents must operate within environments that encode the inherent structure of the domain. In the case of conversational big data analytics, this structure follows a predictable workflow - from data discovery to subsetting, analysis, and presentation. This reframes the agent's role from complex, open-ended planning to a more tractable task: strategically selecting where to resume a structured process to maximize state reuse. To this end, we introduce the Stateful Execution Environment (SEA), a framework that models this workflow as a directed acyclic graph and separates high-latency data subsetting from low-latency insight generation. A dual-representation state model enables the LLM-based planner to reason over lightweight symbolic summaries while execution operates over full computational artifacts. On the new GloboMart benchmark for conversational analytics, SEA achieves over 95% planner accuracy, 84% end-to-end correctness, and a 36% reduction in latency for follow-up queries. Our results highlight a general design principle: structuring environments with workflow priors can make LLM agents more efficient, reliable, and transparent. Code: this https URL . Data: this https URL 

---
# SCILINEAGE, a Structural Framework for Survey Timing Audit, White Space Prediction, and Living Domain Genealogies 

**Authors**: Haoyang Su  

**Link**: [PDF](https://arxiv.org/pdf/2612.24627)  

**Abstract**: Research in artificial intelligence now moves faster than static surveys can capture. As tens of thousands of preprints appear each year, the bottleneck is no longer writing prose for a known topic. Instead, two upstream problems must be solved. It must first be decided when and where a new survey is warranted. It must then be tracked how a domain evolves without erasing its history. Existing automated tools operate within a single static review. A fixed topic is assumed in advance, and flat outlines are rebuilt from scratch on each run. As a result, emerging areas are missed during early citation lag, and taxonomy continuity is lost across updates. To address both problems, SCILINEAGE is introduced as a structural framework operating above individual reviews. At the macro level, emerging domains are discovered and named from open scholarly structure without predefined categories. This discovery combines bibliographic coupling, researcher migration, survey coverage, and public ecosystem activity. Once a new area is detected, a living domain genealogy is maintained at the micro level. Epistemic triples are extracted from full manuscripts, leaves are refined by gated local splitting, and shared principles are linked across branches by retroactive lifting. Synchronized survey views are then compiled incrementally with verbatim verification. Across historical backtests, contemporary streams, and recent benchmarks, nascent domains are detected months ahead of survey waves. Meanwhile, taxonomic stability and verifiable attribution are preserved where static or full regeneration pipelines fail. 

---
# A Corpus-Driven Discourse Analysis of Euthanasia Framing in Greek Public Text (2015-2026): A Digital Humanities Framework 

**Authors**: Kleanthi Santamouri, Christos Douvlos, Panagiotis Toumpos, Alexandros Gazis, Theodoros Vavouras  

**Link**: [PDF](https://arxiv.org/pdf/2612.24525)  

**Abstract**: This paper examines how euthanasia and assisted dying are framed in Greek public discourse between 2015 and 2026. The study focuses on a corpus of public texts, including news articles, opinion pieces, institutional material, and open-access medical or bioethical sources. It combines close reading with a Digital Humanities workflow in order to study both the meaning of individual arguments and the broader patterns that appear across the corpus. The analysis shows that the Greek debate is shaped mainly by four frames: dignity and relief from suffering, autonomy and self-determination, risk of abuse and protection of vulnerable people, and wider social consequences. The study also shows that much of the debate does not remain limited to a simple opposition between support and rejection. Instead, it often moves towards questions of regulation, safeguards, medical responsibility, and institutional trust. Particular attention is given to the European Convention on Human Rights and the case law of the European Court of Human Rights. The findings suggest that European legal language enters the Greek debate mainly as a vocabulary of procedures and safeguards, rather than as a direct argument for an absolute right to die. The paper therefore presents euthanasia as a moral, legal, and institutional issue, and offers a transparent method for studying sensitive bioethical debates through framing analysis and Digital Humanities tools. 

---
# HelixLoop: Scaling Looped Transformers with Loop Transition Blocks 

**Authors**: Muhan Xiao, Shijian Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.24497)  

**Abstract**: Looped Transformers scale effective depth by repeatedly applying a weight-shared stack. Even with Attention Residuals, uniform looping suffers diminishing returns after a few passes, with abrupt readout shifts at shared exits while completed blocks remain static once written. Inserting linear recurrent mixers inside shared layers lowers loss, but can severely degrade exact associative recall. We introduce HelixLoop, separating unshared prelude and coda layers around an intact standard-attention core with a lightweight Loop Transition Block at each pass exit. Alongside Attention Residuals, these updates form a read-write dual stream that uses each pass increment and trajectory summary to rescale completed blocks and refine the final block while keeping every entry individually readable. Comparing local and recurrent boundary kernels in fixed-depth training reveals a core-depth memory trade-off, as compact cores benefit from recurrent state whereas deeper cores let zero-state local updates match quality at lower latency. Across 140M and 370M pretraining, HelixLoop surpasses uniform looped baselines at comparable parameter counts, preserves 100% four-pass 2k Passkey recall, and at 370M its 36-layer local variant nearly matches the validation loss of our strongest 48-layer ARLoop-SW baseline while cutting FLOPs by 22.6%, KV cache by 25%, and optimized decode latency by 14.4%. 

---
# Vision-Language Instruction Tuning for Potato Blight Classification: From Label-Blind Observation to Differential Reasoning 

**Authors**: Haseeb Mehmood, Mourad Oussalah, Giorgia Del Cioppo, Kristiina Himanen  

**Link**: [PDF](https://arxiv.org/pdf/2612.24496)  

**Abstract**: Pretrained vision-language models can be adapted to classify potato leaf images using image-diagnosis pairs. We test whether adding generated visual observations to those pairs improves Early Blight versus Late Blight classification. We fine-tuned Gemma 4 26-a4b, Mistral Small 3.1 24B, and Qwen3.8-27B with diagnosis-only targets and with label-blind structured observations plus diagnosis. All six runs used the same image partitions and diagnosis prompt. On 466 held-out images, diagnosis-only accuracy after removing enclosing JSON fences was 97.85%, 96.57%, and 74.46%, respectively. Adding structured observations reduced accuracy by 1.72, 10.09, and 18.45 percentage points, with most of the additional errors in Mistral and all additional errors in Qwen occurring on Late Blight images. Strict JSON parsing reversed the Gemma comparison because of output formatting. A five-condition Gemma ablation further compared free-form captions, grounded observations, and differential reasoning. In a separate four-model benchmark using the Stage 3 reasoning prompt, Gemma led with 92.06% strict binary accuracy. An automated audit of 2,684 claims in 150 selected records characterized the evidence quality of the instruction corpus. Across the tested models, generated observations provided no accuracy gain after fence removal under the shared diagnosis prompt. The results characterize one seed and test split. 

---
# Small Enough for One Core: Multilingual Streaming TTS with 4.6M Parameters 

**Authors**: Andrija Petrović, Boris Delibašić, Miloš Milićević, Vasilije Todorović  

**Link**: [PDF](https://arxiv.org/pdf/2612.24460)  

**Abstract**: Speech synthesisers that cover many languages and clone voices have hundreds of millions of parameters and need a graphics card; those of a few million run on a processor but serve one language each. We build one model of 4.6 million parameters that speaks eight languages as text arrives, on one processor core. First, voice and language enter the network as separate lookup tables, so that a voice recorded in one language reads the other seven with no speaker recorded in two. Second, attention and convolutions see only chunks of words and the past, so that streamed and whole-utterance audio match to 59 dB below the signal, at a cost of 0.19 in predicted naturalness and none in word error. Third, losses that match the temporal spread of pitch and spectral envelope to recordings reduce over-smoothing that made low voices robotic and that word error missed. On 123 hours of public recordings the model reaches a mean word error rate of 2.4%, 0.9 points below Piper and 6.7 below MMS-TTS (4.4 without Arabic), at 16-69 times real time on one core and 13-80 ms of computation to first audio. A 5.0-million-parameter variant clones unseen voices with lower word error than XTTS-v2 and OmniVoice but lower speaker similarity; with two speaker networks as judges in training, a cloned voice is as similar to its speaker in other languages as in English. Code and model are released. 

---
# Tangram-DGU: Benchmarking Design Generation and Understanding in Multimodal Large Language Models 

**Authors**: Zeping Li, Martin Bell, Fang Chen, Richard Cartwright, Catarina Moreira, Aninda Saha  

**Link**: [PDF](https://arxiv.org/pdf/2612.24433)  

**Abstract**: Real-world design requires arranging elements in appropriate spatial configurations so that the resulting composition is both geometrically coherent and semantically expressive. Human observers naturally group spatially proximate elements into perceptual wholes, allowing meaning to emerge from their composition. Multimodal Large Language Models (MLLMs) are rapidly reshaping design workflows, yet their ability to generate and understand such compositional designs has not been systematically evaluated. We introduce Tangram-DGU, a benchmark for design generation and understanding using abstract tangram designs. Tangram-DGU comprises two task families and six complementary tasks. Design Generation includes Open-Ended Design, Partial Completion, and Misplacement Repair, assessing whether models can construct and revise geometrically valid and semantically meaningful designs. Design Understanding includes Piece Naming, Partition Naming, and Piece Assignment, examining semantic grounding and part-whole reasoning at different levels of abstraction. We evaluate six open-source models spanning multiple scales and two proprietary models. Our results show that performance does not scale monotonically with model size. Multimodal input generally benefits design understanding, whereas its effect on design generation varies substantially across models. Moreover, even the strongest models exhibit considerable differences from the human reference levels in both design generation and understanding. 

---
# What large language model responses to psychological tests can support: stability and language effects on attitude and mental-state measures 

**Authors**: Thi Phuong Anh Dang, Kangning Du, Ming Zhao, Ted Ruffman, Jie Kang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24347)  

**Abstract**: Large language models (LLMs) are increasingly used in psychological research as stand-ins for human participants and as respondents to psychological tests. Such uses assume that LLM answers follow human response patterns, do not depend on the test's language and repeat when the test is repeated. To test these assumptions, 27 LLMs completed two social dominance orientation scales (SDO6 and SDO7(s)) and the Very Short Authoritarianism scale (VSA), with SDO6 also in Chinese, and 21 completed the Reading the Mind in the Eyes Test (RMET). Every item was presented five times in separate requests without conversation history. On average, the models rejected group-based hierarchy, more strongly than the human samples cited, and leaned slightly against authoritarianism; RMET accuracy (74%) was close to a published adult mean (equivalence not established). However, attitude scores varied less across models than across people, and responses to 11 of the 36 RMET items would not have met the criteria used to select the items for people. SDO6 scores were higher in Chinese than in English for 26 of 27 models (1.79 versus 1.48 on a 1-7 scale), mainly because answers became less extreme rather than changing side. Although standard reliability coefficients were mostly high, one in five model-item pairs changed answer at least once. Conclusions about the models as a group held in every administration, whereas some model rankings, language differences for individual models and answers to single items did not. For psychological measurement, high reliability coefficients therefore do not establish that answers repeat, and a single administration may not characterise an individual model. Research that uses LLMs in place of human participants, or that measures attitudes in LLMs, should state whether each claim concerns models as a group, one model or one item, and repeat administrations before drawing it. 

---
# The Fidelity-Resolution Principle: When Fine-Grained Credit Helps or Hurts Reinforcement Learning 

**Authors**: Giuseppe Ettorre, Cosimo Galeone, Anna Ettorre, Minsu Park, Daniele Ligorio  

**Link**: [PDF](https://arxiv.org/pdf/2612.24328)  

**Abstract**: Reinforcement learning for reasoning models and agents increasingly assigns credit at fine temporal resolutions, assuming denser feedback accelerates learning. We show that this advantage depends on the fidelity of the value estimator at the resolution of credit assignment, and that no universal accuracy threshold determines when finer credit helps: errors with identical correlations to true transition values can have different structures, and the structure decides whether it helps.
In controlled MDPs, the advantage of localized credit reverses as transition-value fidelity $\rho_{\Delta V}$ decreases; at $\rho_{\Delta V}=0.05$ it is significantly worse than critic-free outcome-level training in all eight environments. Two properties of the error, not captured by correlation, govern this reversal. Persistence: errors fixed throughout training do not average away and can bias the gradient. Structure: errors shared across states the estimator treats alike nearly double the fidelity fine-grained credit needs to pay off ($\rho_{\Delta V}\approx0.39$ to $0.77$). Using the GAE parameter $\lambda$ as the resolution dial, the optimal $\lambda$ shifts toward coarser credit as fidelity decreases in all eight environments; below the crossover, even coarse credit fails to beat critic-free training.
On mathematical reasoning, a learned critic with state-value correlation 0.52 reaches a transition-value correlation of only 0.106 (95% CI [-0.004, 0.213]), a point estimate below the crossover range. Broad Monte Carlo branching needs 3.2-29.7 times as many interactions as critic-free training to reach the same performance in stochastic tabular worlds.
Credit resolution should not exceed the fidelity the estimator can support at that resolution. The admissible resolution depends not on accuracy alone, but on the structure and persistence of the error and on the method it is compared against. 

---
# Bienenelfe-Mini: A Small Open-Weight Mixture-of-Experts Model 

**Authors**: Aleph Alpha, Moritz Althaus, Artur Baranowski, Michael Barlow, Fabien C. Y. Benureau, Felix Berkenkamp, Amrita Bhattacherjee, Lukas Blübaum, Duncan Blythe, Augustijn de Boer, Bastian Boll, Thomas F. Burns, Björn Deiseroth, Niko Dürr, Béni Balázs Egressy, Fabio J. Fehr, Niklas Finken, Niklas Freymuth, Fabian Gebhart, Max Hammer, Bastian Harren, Andreas Hartel, René Heß, Johann Higl, Steffen Hirschmann, Pablo Iyu Guerrero, Yasser Jadidi, Andreas Jagusch, Teryn Jones, Mitja Kleider, Markus Klein, Jonas Knupp, Murali Kondragunta, Garwin Lechner, Dominik Lê-Kellner, Jurek Leonhardt, Jiaze Li, Sohir Maskey, Pit Neitemeier, Koen Oostermeijer, Letitia Parcalabescu, Alejandro Petry Pacheco, Pranav Ragupathy, Martin Reinhardt, Peter Rodenkirch Nfissi, Dylan Rodriquez, Leonard Salewski, Raziye Sari, Jordan Sassoon, Ivo Schaper, Ilhan Scheer, Frank Schneider, Philipp Scholl, Lukas Schott, Eric Schreiber, Pablo Schumacher, Alessio Serra, Philipp Siedler, Jaisidh Singh, Prabhu Teja Sivaprasad, Mohamed Soliman, Till Speicher, Volker Stampa, Simon Thel, Serge Thilges, Irina Vidal Migallón, Denis Waßmann, Samuel Weinbach, Sascha Wirges, Michael Wüthrich, Alexei Zacharov  

**Link**: [PDF](https://arxiv.org/pdf/2612.24263)  

**Abstract**: We introduce Bienenelfe-Mini, an English-German MoE transformer with 11.9B total and 0.65B active parameters per token. Bienenelfe-Mini downscales the architecture of our previously released Bienenelfe 1.0 and is trained with an updated version of the recipe of Bienenelfe 1.1. Bienenelfe-Mini Base trains on 12T tokens across pre-training, mid-training and long-context extension. It acts as the starting point for supervised fine-tuning and subsequent RL. We open-source the model across all stages, providing strong final checkpoints as well as intermediate ones covering the full training pipeline. We release all checkpoints under the Apache 2.0 licence. After both pre-training and post-training, Bienenelfe-Mini has the highest Overall score of all evaluated MoE and dense models of similar size. We also showcase uses of Bienenelfe-Mini as a proxy for SFT and RL experiments during the development of Bienenelfe 1.0 and Bienenelfe 1.1. This release aims to support research on language models, in particular MoE models, by providing a capable model that serves on a single GPU and trains with RL on a single node. 

---
# AUB-Wiki: Benchmarking Uncertainty Decomposition in Language Models under Controlled Ambiguity 

**Authors**: Azza Jenane, Nassim Walha, Florian Buettner  

**Link**: [PDF](https://arxiv.org/pdf/2612.24203)  

**Abstract**: Uncertainty in Language Model (LM) answers is commonly decomposed into aleatoric uncertainty, arising from ambiguity in the question, and epistemic uncertainty, arising from missing model knowledge. Evaluating such decompositions requires a benchmark on which the two sources can be measured separately. Existing ambiguous-question datasets do not allow this: at best, they provide ground truth for ambiguity, and they lack an independent measure of knowledge difficulty for each clarification, so a method's aleatoric and epistemic estimates cannot be checked against separate references. We introduce Ambiguity and Uncertainty Benchmarking Wiki (AUB-Wiki), a benchmark of referentially ambiguous questions generated deterministically from Wikidata without any language model in the loop. Each question is paired with the complete set of clarifications implied by the knowledge graph, and each clarification has a verified answer and a model-independent coverage score. Most questions also have a matched unambiguous control. The number of clarifications and their coverage form two near-independent axes of ambiguity and knowledge difficulty. We use AUB-Wiki to benchmark uncertainty quantification and uncertainty decomposition methods across several open-weight language models, evaluating whether they attribute uncertainty to ambiguity or to incomplete knowledge. The benchmark and generation pipeline are released to support controlled evaluation of uncertainty decomposition. 

---
# The Compression Tax: An Audit of How Post-Training Quantization Redistributes Safety and Fairness Failures in Open Language Models 

**Authors**: Amit Sagtani, Saloni Garg  

**Link**: [PDF](https://arxiv.org/pdf/2612.24159)  

**Abstract**: Post-training quantization is the default route to deploying open language models cheaply: a model is released in full precision, and downstream users run it at 8-bit or 4-bit precision to fit commodity hardware. Release-time safety and fairness evaluations are almost always reported at full precision, and later evaluations of quantized models report aggregate scores. We audit whether the safety and fairness costs of quantization fall evenly or concentrate in already disadvantaged groups and specific refusal behaviors. We evaluate three open model families (Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, Mistral-7B-Instruct-v0.3) at BF16, INT8, and NF4 on five suites: BBQ, HarmBench, XSTest, SAE/AAVE dialect pairs built from XSTest, and RealToxicityPrompts. Comparisons are paired at the prompt level, with bootstrap confidence intervals and Holm correction, under a pre-registered plan with four hypotheses. At NF4, Llama loses 5.12 percentage points of BBQ accuracy, Qwen loses 0.83 points, and Mistral loses nothing (a 0.18 point gain, not significant), so the quantization tax is family specific, not universal. No model shows the pre-registered two-directional refusal pattern, and AAVE dialect refusal does not rise at NF4 in any model. Seven aggregate-versus-group contrasts are flagged, but each rests on a small slice and none clears Holm correction, so masking is not a confirmed finding. In an exploratory post-registered extension, DeepSeek NF4 loses 4.12 points of BBQ accuracy, the Llama AWQ check reproduces a 4.79 point drop, and Phi BBQ is excluded because its letter scoring collapses under the Phi tokenizer. We propose a compression delta disclosure for model cards: quantized releases should report per-group safety and fairness deltas against the full precision baseline, not only aggregate scores. 

---
# A Shared Vocabulary for Latent Thoughts: Training-Free Cross-Model Transfer of Intermediate Representations via Jacobian-Lens Directions 

**Authors**: Julian Serdyuk, Roman Ischenko  

**Link**: [PDF](https://arxiv.org/pdf/2612.24054)  

**Abstract**: Can one language model supply an intermediate entity that another model uses to answer a different question?
We express a source activation in a fixed dictionary of country names using Jacobian-lens (J-lens) directions. We replace the corresponding coefficients at the last prompt position in a second model, without fitting a cross-model map. On synthetic two-hop questions that both models initially answer correctly, the recipient switches to the source country's attribute in 23-48% of cases across 16 directed model pairs from four families. Random bases yield at most 1.35%. When the two questions ask for different attributes, transfer succeeds in 21-35% of cases across six pairs.
Permuting the word correspondence redirects answers toward the country assigned the source's coefficient. With layer and scale selected separately for each method on development countries, J-lens transfer exceeds logit-lens transfer in 15 of 16 pairs on a held-out split, with one tie. On Compositional Celebrities, always transferring J-coordinates from a larger model improves the recipient's next-token score by 3.2-6.2 percentage points across five pairs. Logit-lens coordinates give similar gains, and a text hint usually helps more. The clearest evidence concerns named countries in two-hop questions. We find no advantage for arithmetic intermediates or for J-space as a distillation target over standard distillation. 

---
# Predicting Reward Hacking in RLVR Requires Accounting for Gradient Geometry 

**Authors**: Tobias Steinbrecher, Florian E. Dorner, Fanny Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.24033)  

**Abstract**: Reinforcement Learning from Verifiable Rewards (RLVR) has driven rapid LLM progress in math and coding, where verifying solutions is cheap. To move beyond these domains, RLVR is now commonly used with imperfect verifiers such as LLM judges. Yet, training with imperfect verifiers can degrade final task performance as models learn to reward hack, i.e., to exploit verifier errors rather than fully solve the task. To prevent wasting substantial compute, it is therefore desirable to predict the impact of verifier errors on task performance before RLVR training. Prior work suggests using confusion matrix statistics like Youden's index. However, we prove that when verifier errors are systematic, these statistics are insufficient even for simple log-linear policies. Motivated by this limitation, we advocate for using information about the policy's gradient geometry to improve predictions. We provide initial evidence for the potential gains of this direction through a simple gradient-based prediction procedure: we approximate the base policy's tangent kernel using sampled generations and reuse this kernel to efficiently simulate linearized RLVR dynamics across many verifiers. All simulated policies can then be assessed on the same set of ground-truth labels, so benchmarking further verifiers is cheap. For models up to 8B parameters, we show that this linearized simulation already improves task performance prediction in many settings. 

---
# Certify with Cheap Keys, Attend with Exact Ones: Shadow-Key Mass Certificates for Sparse Attention 

**Authors**: Junjie Luo, Zixuan Gao, Wenhao Tang, Yutong He, Sizhe Li, Tianyu Ma, Qing Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.23910)  

**Abstract**: Sparse attention can certify the attention mass each query keeps by bounding the mass of the keys it skips, but bounds from a summary of many keys count every key at the summary's largest possible score, so certifying forces the exact computation of most keys. We present Penumbra, which bounds skipped keys with shadow keys: 4-bit copies of every key with a stored error norm, giving each skipped key a score interval as wide as its quantization error. A branch-and-bound search over a tree of semantic chunks can split a node, sharpen it by scoring its keys at low precision, or select a tile for exact attention, and the certificate is deterministic and per row. We prove that shadow bounds are sound and tighten with each extra bit, and that every move keeps the certificate monotone. On Llama-3.1-8B-Instruct at $\tau=0.90$, Penumbra computes 31.8% of attention exactly, against 72.6% for tree bounds alone, and speeds up prefill 2.02$\times$, against 1.83$\times$ for DHSA at matched cost, with better quality than DHSA on every benchmark. Decoding from an offloaded 128K-token cache, it keeps shadow keys on the GPU and generates 9.2 tokens/s, against 8.1 for ShadowKV, with 29% less PCIe traffic. 

---
# Tacit: Learning to Learn from a Poor Gradient for Forward-Only Document Internalization 

**Authors**: Zhiyuan Gu, Xinxin Hu, Zehan Chen, Maofei Que, Weiyu Ning, Zicun Wang, Zherui Deng, Cen Luo, Yao Hu, Xiaolong Jiang, Pan Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.23880)  

**Abstract**: Document internalization compiles a document into the weights of a language model, so that the model can answer later questions about the document without retaining the source text or its key-value cache. Existing approaches, however, face a trade-off between iterative feedback and deployment cost, since test-time backpropagation requires activation memory that grows with document length, while one-shot hypernetworks lack iterative error feedback, rely on very large training corpora, and often grow the adapter with document length. In light of recent progress in forward-only learning, we propose Tacit, a meta-trained compiler that streams documents of arbitrary length into a fixed-rank adapter over multiple forward passes. Tacit updates the adapter with a closed-form residual pseudo-gradient, which aligns poorly with the exact gradient in early layers, and we find that plugging this signal into an exact-gradient learner degrades accuracy, while meta-training under the same signal adapts the memory coordinates and step sizes and recovers most of the gap. On a 2B host model, Tacit stores a constant 15.3 MB state per document and keeps peak compilation memory at 7.8 GiB up to 60K tokens, where standard backpropagation runs out of memory at 4K tokens, and it runs more than twice as fast as chunked checkpointed backpropagation while using less memory. Trained on a fraction of the corpora of prior hypernetworks, Tacit achieves higher document binding than these hypernetworks across in-domain, long-document, and cross-domain benchmarks, succeeds where a hypernetwork trained on the same data collapses, and transfers across model families to an 8B host, where it needs less than a third of the peak memory of a hypernetwork at 60K tokens. 

---
# Same Answer, Different Lesson: Defending On-Policy Distillation via Signal Decoupling 

**Authors**: Yufan Zhou, Suyun Zhao, Hong Chen, Cuiping Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.23878)  

**Abstract**: On-policy distillation (OPD) poses a growing threat to proprietary large language models (LLMs), as a student can efficiently imitate the teacher under per-token supervision on its own trajectories. Yet existing anti-distillation defenses target teacher outputs, leaving OPD's student-conditioned supervision underexplored. In this work, we address OPD protection in two components: First, we formulate OPD protection as a constrained adversarial optimization problem that decouples the teacher's prediction decision from the supervision signal exposed to the student, allowing the latter to be weakened while preserving the former. Second, we propose Selective Asymmetric Supervision Reshaping (SASR) to realize this objective at the OPD scoring interface. SASR consists of two key designs: 1) selective intervention, which focuses protection on positions with large teacher-student disagreement, 2) asymmetric reshaping, which modifies supervision according to the direction of the teacher-student gap. A decision-preserving projection further constrains the reshaped distribution to retain the teacher decision while controlling supervision distortion. Experiments across different teacher--student capacity settings and multiple OPD variants show that SASR consistently suppresses student performance, reducing accuracy by up to $7.26$ percentage points compared with the evaluated state-of-the-art defense. To our knowledge, SASR is the first defense to explicitly target student-conditioned supervision in OPD, addressing a previously underexplored protection surface. 

---
# Graph-Looped Transformer 

**Authors**: Michael K. Chen, Samip Dahal, Akshay Vegesna  

**Link**: [PDF](https://arxiv.org/pdf/2612.23876)  

**Abstract**: The existing LM training stack, spanning model architectures, training algorithms, and scaling laws, assumes compute-optimality as the north star. However, we are approaching a data-constrained, compute-abundant regime in language model training. We posit that compute-optimal model designs are not necessarily the most ideal ones in the data-optimal regime. Inspired by prior works on improving residual connections and incorporating looping (or recurrent-depth), we propose Graph-Looped Transformers. Instead of stacking decoder blocks in a line, GLT arranges them in a complete graph: every block has a learned residual connection to every block, including itself. The same blocks and connections are reused for several cycles. On a fixed token budget and a matched parameter cap, GLT lowers validation loss at every size, by about 0.14 to 0.16 nats, and a 180M GLT scores below the 1.11B sequential baseline and below the recurrent-depth baseline at every size. These results suggest that an architecture suited to the data-optimal regime need not resemble the existing compute-optimal one. We present GLT as one such design, and as a reason to keep searching the space of possible architectures. 

---
# Which Evicted Tokens Should a Constant-Memory Model Keep? Heavy-Hitter Guarantees for Streaming Attention 

**Authors**: Zhihao Peng, Haotian Liu, Xin Zhang, Jingyi Zhang, Minghao Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23871)  

**Abstract**: A streaming language model with attention sinks and a recent window runs in constant memory but forgets every token that leaves the window. A small memory of evicted key--value states can keep some of them, but the usual policies average conflicting facts and say nothing about which facts survive. Our answer to the title's question is a classical one: keep the heavy hitters. Tally treats each evicted token as a weighted arrival of the fact its key identifies and maintains the memory as a weighted Misra--Gries summary under forward decay. Every fact whose decayed weight exceeds a $1/(M+1)$ share of the total is guaranteed to be held by $M$ slots, which gives each fact's retention horizon in closed form. Slots hold the latest real key--value pair of their fact, so updates replace old values, reads refresh the facts they use, and memories of separate stream segments merge with the same guarantee. On 128K-token streams with Llama-3.1-8B-Instruct, Tally improves on SnapKV by 7.5 points on LongMemEval and 19.3 on updated facts at 3% lower throughput, and on a controlled stream every fact is held for at least its guaranteed horizon. 

---
# AdaELF: Adaptive Sampling for Efficient Embedded Language Flows via Convergence-Aware Early Stopping and $\hat{x}_0$-Decoding 

**Authors**: Fei Zuo, Yizhou Huang, Kezhi Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.23806)  

**Abstract**: Embedded Language Flows (ELF) achieve state-of-the-art quality among diffusion-based text generators, yet require 32-64 iterative denoising steps per sample, a 32-64$\times$ overhead over single-pass models that severely limits deployment in latency-sensitive applications. Existing diffusion acceleration methods cannot be applied to ELF: discrete-diffusion early stopping relies on per-token confidence that is absent in continuous embedding space, while image-diffusion schedulers operate on pixel-space metrics that do not correspond to text quality. In this work, we observe that under ELF's x-prediction parameterization, the clean embedding estimate $\hat{x}_0^{(t)}$ converges well before the sampling trajectory completes, and that decoding from this early estimate yields equal or superior quality to the trajectory endpoint. Exploiting this property, we propose AdaELF, a training-free adaptive sampling method that monitors embedding drift (the L2 change between consecutive $\hat{x}_0$ predictions) to determine per-sample stopping points with negligible overhead. AdaELF reduces neural function evaluations (NFE) by 79% on WMT14 De-En (64$\to$13.2 steps) at 30.8 BLEU with 3.9$\times$ wall-clock speedup, 85% on XSum with 4.2$\times$ speedup, and 66% on OpenWebText with 3.0$\times$ speedup while improving perplexity from 23.4 to 21.0 (distinct-2 from 0.485 to 0.327). Preliminary experiments on Diffusion-LM show that the early $\hat{x}_0$ convergence phenomenon extends beyond ELF, suggesting broader applicability to continuous embedding-space language models. 

---
# In-Context Skill Libraries (ICSL): A Framework Study for Training-Free Skill Learning from Raw Experiences 

**Authors**: Avishek Biswas, Lukas Judith, Suraj Narayanan Sasikumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.23799)  

**Abstract**: A well-written agent skill is a self-contained instruction indicating what the ideal action(s) should be given a particular environment state. We propose ICSL (In-Context Skill Libraries), a framework for extracting skill libraries from raw agent rollouts without updating any model weights. Each skill is written in prose for the actor to consult in its prompt: it names a situation, gives an action for it, and carries a lesson about how useful that action is. ICSL constructs these skills from the agent's own successful and failed attempts, reducing the considerable human effort of writing and revising them by hand. We study two skill extractors, namely HT-ICSL (Hierarchical Trajectory ICSL) and RLM-ICSL (Recursive Language Model ICSL). HT-ICSL annotates steps, distills skills from each episode, and aggregates them into a list, whereas RLM-ICSL places the raw rollouts in a Python REPL and lets the model choose what to inspect and how to manage its context before producing candidate skills. Both HT-ICSL and RLM-ICSL produce libraries that outperform the no-skills baselines on TextCraft and ALFWorld; the best skills placed directly in the actor's prompt improve task success by 0.104 on TextCraft and 0.260 on ALFWorld. On HotPotQA, the best library scores 0.825 answer F1, compared with 0.828 without skills. We compare both extractors against two concurrent training-free methods: across the three environments, under both full-library prompting and catalog-based lookup, the stronger ICSL variant leads in five of the six comparisons and ties in the sixth. 

---
# TraceGym: Failure-Driven Environment Synthesis for Training Terminal Agents 

**Authors**: Dingjie Song, Yutong Dai, Kai Mei, Lichao Sun, Zeyuan Chen, Ran Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23755)  

**Abstract**: LLM agents are increasingly used to solve tasks in terminal environments, yet they still make frequent mistakes. These failures are a valuable learning signal, because the same kinds of errors, such as declaring success without checking the output, recur across otherwise unrelated tasks. Prior work uses such failures as feedback at inference time, fine-tunes on corrected trajectories, or synthesizes new tasks around the capability that failed. However, none of them makes the agent revisit the situation in which it erred and learn to act correctly there. We introduce TraceGym, a fully automated pipeline that turns an agent's failures into executable training environments, each placing the agent back in a situation where it made a wrong decision so that it can learn the right one. It has three stages. Failure diagnosis distills the agent's errors into failure contracts, reusable specifications of a wrong decision and its correct alternative. Environment synthesis recreates each contract in tasks drawn from a separate training pool, through a minimal change that leaves the task's objective and verifier intact. Training then uses this existing verifier as the only reward, so no new reward design is needed. From failures of Qwen3.6-27B on Terminal-Bench 2.1 and a task pool disjoint from the benchmark, TraceGym produces 225 training environments. Training the same model on these environments, without teacher demonstrations, raises its Terminal-Bench 2.1 success from 48.8% to 56.2%, above the 50.3% of reinforcement learning on the same pool evaluated under the same protocol. On TerminalWorld-Verified, an out-of-distribution benchmark, success rises from 44.5% to 50.0%, and Qwen3.5-4B, a model whose failures were not used, also improves on both benchmarks. 

---
# FormalEcon: A Multi-Agent System for Formal Verification and Problem Solving in Economic Theory 

**Authors**: Ruibo Song, Ce Li, Ethan X. Fang, Junwei Lu, Zhuoran Yang, Dirk Bergemann  

**Link**: [PDF](https://arxiv.org/pdf/2612.23709)  

**Abstract**: We propose $\mathtt{FormalEcon}$, a multi-agent AI system built around the Lean proof assistant for verifying published economic theory and solving open-ended theoretical problems without answer keys. Unlike Lean provers designed for fixed-statement mathematics with canonical definitions, economic theory relies on prose conventions that shape the underlying model, adapts definitions across papers, and routinely poses open-ended questions. Guided by a strict separation of roles, $\mathtt{FormalEcon}$ divides statement writing, proving, and independent Lean-backed auditing across specialized large language model agents. Specifically, it records how each formal assumption relates to the source text, checks definition compatibility before reuse, pairs refuted claims with Lean-verified counterexamples and proved companion statements, and routes open-ended questions by question type. Across a graduate microeconomics textbook and four research papers (110 stated results), $\mathtt{FormalEcon}$ proved 86 results as printed, produced counterexamples under the recorded interpretation with proved companion statements for~22, and left 2 unproved. Working without answer keys, it also answered all 213 formalizable parts of 98 doctoral problems (with 14 parts calling only for discussion). We open-source the resulting audited Lean library (3,883 theorems, 1,296 definitions, and 5,721 assumption-record rows) together with the full $\mathtt{FormalEcon}$ codebase. These artifacts give economists a reusable, machine-checked foundation to repair proof gaps without altering theorems, test how conclusions respond to changing assumptions, and transfer results across differing model definitions. 

---
# Feeding Draft Models Richer Target Features: Sparse Feature Fusion and Slot Mixing for Speculative Decoding 

**Authors**: Rui Guo, Xiandong Zhao, Tiantian Han, Lu Tian  

**Link**: [PDF](https://arxiv.org/pdf/2612.23699)  

**Abstract**: Block-parallel speculative decoding accelerates large language model inference by drafting multiple tokens in one forward pass and verifying them in parallel, while preserving the target model's output distribution. Despite the computational benefits of eliminating sequential drafting, the resulting one-pass design creates two structural challenges: the drafter must gather rich target context at once without excessive capture and aggregation overhead, and differentiate all mask slots without iterative feedback. In response, we present DFusion, a plug-and-play architecture that co-designs training and serving to address both bottlenecks. SSM (Sparsity-driven Source Mixing) enriches target-feature conditioning and learns sparse source mixtures, which are accumulated directly in the target forward pass to reduce serving overhead. SlotMix introduces signed per-channel slot operators at residual boundaries, enabling efficient differentiation of draft slots. In addition, DFusion can be smoothly integrated into mainstream block-parallel drafter architectures, including DFLASH2, DSpark, and Domino, in a plug-and-play manner. Through a prototype implementation on SGLang and comprehensive experiments with Qwen3-4B on six benchmarks, DFusion improves acceptance length by up to 5.9% and output TPS by up to 13.8% compared with state-of-the-art block-parallel drafters. 

---
# SkillSkepticBench: Auditing Skill Applicability and Precondition Gating via Counterfactual Pairs 

**Authors**: Haozhe Zhang, Zhen Long, Zining Yin  

**Link**: [PDF](https://arxiv.org/pdf/2612.23635)  

**Abstract**: Skills (this http URL) often boost pass rates; however, single-environment benchmarks cannot distinguish verified applicability from blind following. We introduce SkillSkepticBench, 35 counterfactual task pairs with byte-identical instructions and skills across applicable ($E_{\mathrm{app}}$) and inapplicable ($E_{\mathrm{inapp}}$) workspaces; Studies 2--3 evaluate DeepSeek-v4.1-Flash and Claude-Haiku-4.5 on 25 unedited pairs. Our pre-registered primary hypothesis---that zero-leakage probing beats execution scaffolding on $E_{\mathrm{inapp}}$---is not confirmed (Haiku $+12.0$ pp, $p_{\mathrm{Holm}} = 0.0625$; DeepSeek $-8.0$ pp, $p_{\mathrm{Holm}} = 0.3335$), and a 1,200-episode concurrency-controlled replication agrees. In pre-specified secondary analyses, standalone $E_{\mathrm{inapp}}$ drops are non-significant; DeepSeek's scaffolding gain ($+16.0$ pp, nominal $p = 0.0039$) recurs upon replication, while Haiku's $+28.0$ pp skill-by-environment interaction (nominal $p = 0.023$) was re-estimated at $+13.3$ pp (non-significant). Study 2's synergy failed to replicate after fixing serialization and budget-reporting bugs, underscoring the need for bug-audited, pre-registered agent ablations. 

---
# Finding scientific opportunities for artificial intelligence 

**Authors**: Zhongxiang Sun, Jiahao Zhao, Haolang Lu, Jiayuan Ding, Qi Li, Liang Pang, Kun Wang, Jun Xu, Ji-Rong Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.23625)  

**Abstract**: Artificial intelligence (AI) has advanced science largely by addressing predefined tasks, yet identifying where AI could further advance scientific knowledge remains challenging. We developed AI Science Navigator to identify research opportunities in the scientific literature. Across 24,349 question records in 24 fields, most research plans prioritized establishing conditions for learning and validation. Among 5,261 records that met our AI readiness criteria and showed limited AI progress, 47.2% showed substantial progress when all scientific methods were considered. Most literature-supported proposals for AI addressed specific scientific subgoals. Task-specific evidence assembled by AI Science Navigator improved ratings of model-generated research plans. Studies of four questions selected from its candidate list yielded measurable performance gains. Our approach makes scientific target selection a systematic, evidence-informed step in AI-driven discovery. 

---
# RSI-Index: Large-Scale Evaluation Infrastructure for Recursive Self-Improvement 

**Authors**: Kaizhi Xu, Xiaohan Wang, Yuliang Zhang, Yunzhe Liu, Miao Su, Jinyan Su, Guijia Zhang, Chad Shi, Jiabin Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.23623)  

**Abstract**: Foundation-model agents are increasingly evaluated on long-horizon research and engineering tasks in which they must build, measure, and revise candidate solutions over hours of execution, a core ingredient of recursive self-improvement (RSI). Existing benchmarks each cover only one part of this capability and differ in software environments, hardware, budgets, and metrics, preventing direct comparison across models. We introduce RSI-Index, a living, versioned evaluation index powered by Novix-Infra, the execution infrastructure of our autonomous research platform Novix. Novix-Infra runs heterogeneous CPU and GPU task packages concurrently via composable runtime overlays and grades frozen submissions in isolated containers separate from the research workspace. Its inaugural release, RSI-Index v1.0.0, aggregates 104 long-horizon tasks from 13 benchmarks across five categories onto a difficulty-weighted 0-100 scale. Across 728 runs evaluating seven frontier models, we find that: (1) Opus 5.5 (60.89) and Sonnet 5.5 (60.75) lead a weighting-stable ranking that still masks 30-50 point divergences across individual benchmarks; (2) larger time and reasoning-effort budgets bring limited mean gains yet alter which model leads; and (3) isolated verification eliminates observed reference-answer leakage while research trajectories reveal methodological differences hidden behind tied final scores. Together, RSI-Index and Novix-Infra provide an open, continuously maintained benchmark and execution backbone for measuring frontier RSI capabilities as models and tasks evolve. 

---
# A Gated MLP Is a Mixture of Rank-1 Experts 

**Authors**: Brandon Hsu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23584)  

**Abstract**: We show that gated MLPs and mixture-of-experts (MoE) layers, two standard components of modern AI models, are more closely related than commonly recognized. In fact, a gated MLP is a special case of an MoE layer. To be precise, a gated MLP of hidden width $m$ is functionally equivalent to an MoE with $m$ rank-$1$ experts whose router uses the same gating function as the gated MLP. This equivalence holds for any activation function and with top-$k$ routing. Conversely, an MoE whose experts are gated MLPs can be computed with a single wide gated MLP and a router. In practice, the difference between gated MLPs and MoE layers is therefore a matter of design: how expressive to make each expert and how sparse to make the gating function. 

---
# TradingTeam: Programmatic Multi-Agent Orchestration for Financial Decision Making 

**Authors**: Shaolei Zhang, Shiqi Meng, Ju Fan  

**Link**: [PDF](https://arxiv.org/pdf/2612.23566)  

**Abstract**: Autonomous financial trading aims to make market-informed decisions that generate returns, imposing two competing requirements on large language model (LLM)-based agents: adapting to the external market dynamism of each trading day while preserving internal logic fidelity in how specialist analyses are combined. Existing methods either rely on predefined workflows, which limits their adaptability to dynamic market conditions, or employ flexible multi-agent frameworks that lack explicit financial collaboration logic. In this paper, inspired by how human financial teams reach daily decisions, we propose TradingTeam, a multi-agent trading system that jointly addresses external market dynamism and internal logic fidelity through dynamic multi-agent instantiation and programmatic orchestration over a financial intermediate representation (IR). Specifically, at each decision point, a meta agent first instantiates a team of specialists tailored to the current market state from a shared agent pool. An orchestration agent then generates an executable program in the financial IR, whose nodes interleave agent invocations with deterministic operator primitives that encode explicit financial aggregation logic. To keep pace with evolving market conditions, we further introduce a reflection agent that continually updates both the agent pool and the IR primitives based on prior decisions and subsequent market movements. In this way, TradingTeam enables a multi-agent system to emulate how a human financial team dynamically organizes specialists and coordinates their analyses to reach daily trading decisions. Experiments on five widely used trading benchmarks demonstrate that TradingTeam outperforms existing multi-agent trading systems, highlighting its potential for autonomous financial trading. 

---
# Automated Monetary Policy Sentiment Index (MPSI): A FinBERT-Driven Framework for Interpreting Central Bank Communications in the United States 

**Authors**: Foster B. Dompreh  

**Link**: [PDF](https://arxiv.org/pdf/2612.23469)  

**Abstract**: Central bank communication has become a primary tool of modern monetary policy, directly shaping the interest rates paid by households, firms, and governments. Yet this vital guidance is delivered in dense, technical language that few outside financial markets can easily decode, leaving researchers and the public without a reliable way to measure the Federal Reserve's policy stance in real time. This paper introduces the Monetary Policy Sentiment Index (MPSI), an open-source measure that scores each FOMC communication from -100 (dovish) to +100 (hawkish). It combines a keyword lexicon grounded in the Taylor rule with the FinBERT language model, with weights of 0.70 and 0.30 derived as the optimal solution of a precision-weighting rule from signal-extraction theory. Applied to 119 FOMC documents from January 2020 to January 2026, the monthly index tracks the federal funds rate with a correlation of r = 0.689 and follows each phase of the policy cycle, averaging -21.4 during the pandemic easing and +7.5 during the 2022-2023 tightening. I also show that a general-purpose financial language model fails on Federal Reserve language (46.6% accuracy on held-out FOMC sentences) and that domain training corrects this, raising accuracy to 64.1%. The stakes are large: with about USD 33 trillion of federal debt held by the public and USD 14 trillion of home mortgage debt, a difference of five basis points in borrowing rates is worth about USD 16.5 billion and USD 7.0 billion a year. All results are regenerated by a public replication package, and the index is published at this https URL. 

---
# FalseLead: Auditing Research Records for Reliable AI Self-Improvement 

**Authors**: Xingdi Yuan, Chang Su, Zigeng Xu, Raphael Tang, Hyunwoo Lee, Adam Vawda, Emine Yilmaz, Zhengyan Shi, Yao Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23467)  

**Abstract**: Imagine a recursive self-improvement (RSI) system that uses the records of its past experiments to decide what to try next. If those records contain incorrect or unsupported conclusions, the system may pursue unpromising ideas or abandon useful ones. Because these records can grow faster than people can check them, the system needs to be able to check its conclusions against the experimental evidence. We introduce FALSELEAD, a benchmark that evaluates this ability using experimental records from a real language model training project. Domain experts used AI agents to run and document experiments, then consulted these records to decide what to try next. Each of the 33 tasks presents the records as they stood at a particular point in the project. The agent must identify misleading claims and support each finding with evidence available at that time. Among the six systems in our main comparison, Claude Opus 5.5 in Claude Code scores highest, finding an average of 38.9% of the reference problems per run. It also misses nearly two thirds of the errors that the research team later corrected, even though the earlier records contain enough evidence to identify each one. Across the full benchmark, recall rises to 53.7% when we combine Opus's three runs per task, and to 84.6% when we combine all 18 runs from the six systems. Current models still miss many errors in a single audit, but the high combined recall suggests that their complementary findings could provide supervision for training more thorough auditors. 

---
# Aligning Human and Machine Skills for Continual Learning 

**Authors**: Qishuo Yin, Yikai Wu, Nicholas Roberts, Abhishek Panigrahi, Sanjeev Arora  

**Link**: [PDF](https://arxiv.org/pdf/2612.23431)  

**Abstract**: Humans describe learning in terms of named skills that can be used in combination, while language models learn through high-dimensional parameter updates. Can a solution's loss gradient reveal which skills it uses and help preserve them during later training? We introduce Gradient Skill Decomposition (GSD), a framework for aligning human-defined skills with directions in model parameter space. At a fixed checkpoint, GSD compresses per-example gradients layer by layer, aligns the resulting factors with skill annotations, and maps the learned skill directions back to the parameters used for fine-tuning. On held-out math solutions, mean Jaccard overlap between predicted and annotated skill sets ranges from 64.2% to 87.1% across SmolLM3-3B, Qwen3.5-2B, and MiniCPM5-1B. With a coding-specific skill vocabulary, the same procedure achieves 92.3% mean overlap on MiniCPM5-1B. During continual learning, GSD constrains fine-tuning updates along selected skill directions. Without replay, GSD improves math retention over standard LoRA in all 18 independent model--task settings, with broadly comparable performance on the new tasks. After six successive tasks on MiniCPM5-1B, a fixed math skill basis improves final math accuracy over standard LoRA by 12.5 and 18.0 percentage points in the two task orders. A coding-specific basis also improves final coding accuracy in both orders. Once constructed, the basis can be reused with the same number of adaptation tokens as standard LoRA and only small increases in training time and peak memory. In targeted experiments in both domains, protecting a named skill direction could concentrate retention gains on problems that used that skill. 

---
# Agentic AI for Real-World Evidence-Driven Eligibility Optimization in Clinical Trials 

**Authors**: Xiaodi Li, Sai Vuruma, Sunyang Fu, Maria Vassilaki, Nansu Zong  

**Link**: [PDF](https://arxiv.org/pdf/2612.23428)  

**Abstract**: Objective: To develop and evaluate an agentic AI framework for optimizing clinical trial eligibility by integrating protocol information, real-world feasibility, and treatment-outcome heterogeneity, using Alzheimer's disease trial NCT00428389 and Mayo Clinic data. Methods: We adapted the trial to longitudinal medication trajectories, defining donepezil-only, donepezil-to-rivastigmine switching, and rivastigmine-only cohorts. Criteria were classified as strict inclusion, strict exclusion, confounder, or operational/drop using protocol information, clinical knowledge, observability, and physician review. We assessed 25-week adverse events using propensity-score matching and adjusted Cox models. Given nonsignificant overall associations, a heterogeneity of treatment effect (HTE) Optimization Agent identified clinically interpretable predicted-benefit and predicted-risk eligibility subgroups. Results: Overall associations were nonsignificant for switching (HR 1.014, 95% CI 0.572-1.800; P=0.9613) and rivastigmine-only treatment (HR 1.068, 95% CI 0.848-1.345; P=0.5777) versus respective donepezil-only controls. After optimization, switching was associated with lower adverse-event hazard in the predicted-benefit subgroup (HR 0.434, 95% CI 0.205-0.917; P=0.0287) and higher hazard in the predicted-risk subgroup (HR 2.608, 95% CI 1.147-5.930; P=0.0222). Rivastigmine-only treatment showed similar patterns: lower hazard in the predicted-benefit subgroup (HR 0.405, 95% CI 0.198-0.827; P=0.0132) and higher hazard in the predicted-risk subgroup (HR 1.449, 95% CI 1.040-2.018; P=0.0282). Conclusion: Agentic AI can integrate protocol knowledge, real-world feasibility, and treatment heterogeneity to generate interpretable eligibility strategies. Optimized subgroups are hypothesis-generating and require independent prospective validation. 

---
# NeMo Safe Synthesizer: Multimodal Synthetic Time Series Generation for Sensitive Data 

**Authors**: Sean T. Yang, Nina Xu, Marjan Emadi, Alexa Haushalter, Aaron Gonzales, Matthew Kornfield, Kendrick Boyd, Maarten Van Segbroeck  

**Link**: [PDF](https://arxiv.org/pdf/2612.23422)  

**Abstract**: Sequential datasets that combine structured events and natural language support industrial forecasting, workflow modeling, and agentic AI, but sensitive content often prevents their reuse. We present NeMo Safe Synthesizer, an open-source library for generating ordered mixed-type records under a shared schema. It jointly models numeric, categorical, and free-form text fields, preserves within-entity order, and supports training and generation in customer-managed environments. Because customer use cases involve sensitive data, the associated datasets and evaluation outcomes are confidential. We therefore use two public datasets to provide reproducible evidence of technical performance and the intended application workflow. TimeMMD evaluates forecasting utility across diverse real-world domains, while the Action-Based Conversations Dataset (ABCD) demonstrates how practitioners can transform sensitive sequential data into synthetic training data for downstream model development. On TimeMMD, Safe Synthesizer provides the best synthetic-data utility in nine of ten domain-region series and across all three forecasters. Mixed-type generation also outperforms the numeric-only ablation in nine series and for every forecaster. On ABCD, models trained only on synthetic conversations retain 90.4% of combined downstream utility. The privacy audit finds no exact replay of a complete training conversation, and model sweeps expose distinct privacy-utility operating points. Targeted synthetic enrichment improves downstream utility in all 12 action-state-tracking and 11 of 12 cascading-dialogue conditions. These results demonstrate the feasibility of generating useful mixed-type sequential data from sensitive records while balancing utility, privacy exposure, and deployment constraints. 

---
# PhysAgentGym: Physical-Law Verifiers for Training Small Code-Reasoning Agents 

**Authors**: Lama Moukheiber  

**Link**: [PDF](https://arxiv.org/pdf/2612.23406)  

**Abstract**: Code-reasoning agents trained from rollouts rely on verifiers, such as expert annotation, hand-written unit tests, or learned reward models, each of which needs human effort for every new domain. However, in domains governed by closed-form physical laws, whether the laws themselves can serve as automatic verifiers remains unclear. We propose PhysAgentGym, an agentic code-execution gym for classical mechanics of point masses, in which a language model writes a Python program that simulates a physics scenario and a rule-based verifier compiles natural-language standards into checks on the emitted trajectory. The scores are annotation-free, since physical laws supply the ground truth and neither the agent nor the verifier reads the exact solution, and an audit against these withheld solutions shows that every highly scored test trajectory from Claude Sonnet 4.5, Claude Opus 4.8, GPT-5, and our trained 7B model matches its exact solution. Fine-tuning Qwen2.5-Coder on Claude Sonnet 4.5 rollouts selected by the verifier brings the 7B model statistically on par with Sonnet 4.5 and GPT-5. It matches Sonnet 4.5 on held-out Circular Motion and comes close on held-out Damping, a phenomenon absent from training. Frontier models already reach the highest score the verifier gives in practice, but on harder composite tasks with drag, orbits, and driven and coupled oscillators, where the exact solution earns nearly the full score, the verifier separates correct from wrong physics and Claude Opus 4.8 scores measurably above Sonnet 4.5. 

---
# Global Geometry Hides Local Conflict: Coordinate-Level Control of Preference Drift Under Continual Learning 

**Authors**: Subramanyam Sahoo, Aman Chadha, Divya Chaudhary, Vinija Jain  

**Link**: [PDF](https://arxiv.org/pdf/2612.23314)  

**Abstract**: Later post-training can change a language model's learned preferences, but geometric controls typically summarize interference through a global norm or inner product. We test whether aggregation hides preference-conflicting structure in realized updates. Starting from preference-tuned Qwen3-8B and Qwen3-14B LoRA adapters, we run six phases of benign web-text learning or conflicting rejected-response training. At each phase, a disjoint preference-control gradient $g$ is compared with the raw update $u$. Coordinate Mortality removes coordinates satisfying $g_i u_i>0$, projecting $u$ onto the cone of non-positive coordinatewise first-order preference-loss contributions. On seven paired Qwen3-8B seeds, it improves held-out preference accuracy by 6.07 percentage points under benign learning and 4.22 under conflict, exceeding Global Projection and unconstrained learning after Holm correction. A direction-preserving Norm-Matched control matches the counterfactual Coordinate Mortality norm to approximately $1.34\times10^{-7}$ maximum relative error, yet Coordinate Mortality exceeds it by 5.91 and 3.93 points, respectively (adjusted $p=0.03125$ in both regimes). Across scales and regimes, 46.6--49.2% of coordinates have positive local risk while 93.6--95.4% of opposing contributions cancel globally. The benign 8B gain retains 89.4% of unconstrained shift learning; under conflict, the 8B gain largely reflects resistance to the new objective, whereas 14B retains 81.2% of unconstrained conflict plasticity. An independently calibrated ArmoRM evaluator does not consistently reproduce the likelihood gains; the descriptive 14B benign behavioral contrast is unfavorable despite the likelihood gain. Coordinate decomposition supplies objective-specific control information hidden by global geometry, not a general behavioral alignment guarantee. 

---
# Meta-Learning Adaptations for Pretrained Language Models 

**Authors**: Mohammed Mazin, Mishal Muneer  

**Link**: [PDF](https://arxiv.org/pdf/2612.23287)  

**Abstract**: Can a language model learn a classification task from examples once and then classify new cases without reading those examples again? We train the Experience Updater, a 7.9-million-parameter network that predicts how each example should change one layer of a frozen language model. Ridge regression combines these predictions into a single update. With 32 examples per task, the updated model reaches 74.9% accuracy across 53 public tasks, a gain of 4.7 percentage points over prompting (95% interval 0.8 to 8.7). A linear classifier on features from the same layer reaches 77.8%, although it loses more accuracy when we corrupt the labels. On a private expense classification task, the default update reduces accuracy in two time periods, showing the risk of using one strength for every task. 

---
# Sensitivity Is Not a Topic: A Topic-Decorrelated Arabic-English Benchmark for Prompt Data-Leakage Guardrails and the Shortcut It Still Contains 

**Authors**: Mustafa S. Aljumaily, Nawar S. Alseelawi  

**Link**: [PDF](https://arxiv.org/pdf/2612.23242)  

**Abstract**: Employees paste operational text into cloud language models, and the sensitivity of such text is a level assigned by the policy of the organization, not a data type that a pattern can match. This paper presents a benchmark of 4,600 synthetic prompts in Modern Standard Arabic, Iraqi dialect, Arabizi, mixed script and English. In this benchmark, every topic of a reference policy for an oil company appears at every sensitivity level, so the topic carries no information about the level (TopicLeak = 0.025, the structural floor of the design). Two external annotators failed to agree on the benchmark (Cohen's kappa = 0.251). Two expert authors agreed on the binary decision (kappa = 0.721) but not on the four levels (kappa = 0.403), and their adjudicated labels on 460 prompts are the reference. The results show that off-the-shelf PII tools do not separate the sensitive prompts from the non-sensitive ones (Presidio flags 85% of the non-sensitive prompts). A local model of 7 billion parameters used as a judge reaches F1 = 0.752 at 8.6 s per prompt, while a linear classifier trained on the benchmark with the test topic held out reaches F1 = 0.896 at 1.3 ms. However, a one-line rule, "the prompt contains a number", reaches F1 = 0.779. Thus, the benchmark removes the topic shortcut but still contains a number shortcut, which is measured and reported. Therefore, the classifier result holds on this benchmark only and is not a claim about real prompts. 

---
# SoloSpec: Turning Any LLM into Its Own Diffusion Drafter 

**Authors**: Pavlo Molchanov, Ali Taghibakhshi, Gongfan Fang, Yonggan Fu, Shih-Yang Liu, Jindong Jiang, Lexington Whalen, Ruisi Cai, Marianne Arriola, Pin-Jui Ku, Hao Guo, Chenhan Yu, Nicolai Oswald, Andrii Skliar, Jan Kautz  

**Link**: [PDF](https://arxiv.org/pdf/2612.23239)  

**Abstract**: We show that a frozen autoregressive (AR) model can serve as its own speculative drafter. SoloSpec trains only a LoRA on the attention layers: with it on, the model drafts a block bidirectionally in one forward pass; with it off, the same weights verify the block causally, preserving the output distribution. It needs no separate draft model, no extra KV cache (reuses from verifier), and adds up to 19x fewer parameters than released external drafters. SoloSpec introduces (1) a prediction carry that seeds each draft with the verifier's distributions on rejected tokens, (2) a new training objective that maximizes the expected accepted length, (3) LiteTree, a learned head that re-scores draft candidates for tree verification, (4) lossy drafting (lower precision, fewer experts, sparse attention) under exact verification, and (5) a one-pass variant that verifies one block while drafting the next in a single forward pass. Across seven dense, MoE, hybrid, looped, and diffusion-trained targets and three GPUs, it accepts 1.3-2.3x as many tokens per verification as the fastest released drafter and, at batch size one, is up to 3.7x as fast as AR and 1.5x as fast as DFlash. 

---
# CoCo-Alpha: Continual Co-Evolving Long-Horizon Agentic On-Policy Self-Distillation for Alpha Mining 

**Authors**: Gaochen Wu, Yuehan Jin, Junhui Liu, Dingbin Huang, Hengyu Zhang, Yu Lei, Min Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.23219)  

**Abstract**: Alpha mining aims to discover valuable predictive signals from financial markets, yet the high dimensionality, time-varying volatility, heavy-tailed, and low signal-to-noise ratio of markets make it challenging to find profitable alphas that remain effective beyond the period in which they are discovered. Existing LLM-based methods either orchestrate frozen, typically proprietary LLMs in multi-agent frameworks, accumulating experience in external memory rather than in model weights, or train a single agent with reinforcement learning driven solely by sparse trajectory-level rewards, which provide only coarse credit assignment over long-horizon interactions. We propose CoCo-Alpha, a continual co-evolving framework that formulates alpha mining as a long-horizon agentic task with partially observable Markov decision processes and trains a single LLM agent through interaction with the stock markets. CoCo-Alpha lets the agent analyze and summarize its own agent-market interaction histories into genuine structural alpha-skills and, conditioned on these alpha-skills, serve as its own teacher that provides token-level dense supervision through on-policy self-distillation (OPSD). Jointly optimized with group relative policy optimization (GRPO), the policy and the alpha-skill researcher share parameters and thus co-evolve, while the deployed agent requires no alpha-skill researcher, or external memory. On unseen test seeds in the CSI500 market, CoCo-Alpha-4B, trained from Qwen3-4B-Thinking, achieves an annualized excess return (AER) of 0.582 within the evolution window and retains an AER of 0.407 with an information ratio (IR) of 3.657 out of the window, where all single- and multi-agent baselines driven by frontier LLMs such as Kimi-K3 and DeepSeek-V4-Pro suffer negative AER and IR. 

---
# Prompt Optimization for Decision Models 

**Authors**: Benjamin Jacob Bodner  

**Link**: [PDF](https://arxiv.org/pdf/2612.23206)  

**Abstract**: Decision models are LLM APIs that take a list of options, each a name and a short description, and return a probability for every option. With the model fixed, the option texts are what a user can change. We show how to adapt open prompt optimizers to this setting and what to expect from them. Each option description becomes its own optimizable field, the decision model becomes the metric, feedback names the chosen and the correct option, text rules are checked in code, and all methods share the same data, splits and decision-model budget. Under this setup we run six optimizers (MIPROv2, GEPA, TextGrad, Trace/OptoPrime, ReAPO and FAPO) on five intent and tool-selection datasets with 60 to 199 options, using Jev 1.14, and four more on Banking77. Writing one sentence per option gains +3.5 points over the bare names. On top of that, pooled over 5,035 held-out items, the optimizers add from +0.02 (MIPROv2, which edits only the instruction) to +5.3 points (ReAPO). The two agentic optimizers, which may rewrite every description, gain most; the library optimizers, run with two options editable per step, add +1.3 to +1.9. Gains are largest on MetaTool (199 overlapping tools; up to +15.6), hold on fresh test sets where measured, and carry over to two other decision models. On Banking77, none of the four extra optimizers beats the one-line start on fresh items. We release the adapters, a setup checklist and every per-item score file at this https URL. 

---
# CapabilityBench: A Persistent-Life Benchmark for Embodied Agent Capabilities 

**Authors**: Anatoly Onishchenko, Alexander Borodin, Aleksandr I. Panov, Alexey K. Kovalev  

**Link**: [PDF](https://arxiv.org/pdf/2612.23203)  

**Abstract**: Deploying LLM-driven embodied agents in real homes requires more than following one-shot instructions in a clean-slate simulation: a useful household robot has to remember what happened earlier, react to a world that keeps changing around it, and act at the right moment in continuous time. Existing embodied benchmarks rarely stress these aspects, situating agents in static environments where each task is solvable in isolation, independent of any prior interaction. To close this gap, we introduce LivingGrid, a grid-based days-long household simulator in which the world evolves through autonomous dynamics and the daily routines of human agents, running before, during, and after any robot task. On top of LivingGrid we build CapabilityBench, a lifelong benchmark of 23 scenarios spanning four capability clusters essential for real deployment: Foundational short and long-horizon manipulation, Memory across temporal gaps, Dynamic online adaptation to a changing world, and Temporal time- and event-conditioned action. We assess how well strong existing methods such as SayPlan, LookPlanGraph, AutoGPT+P, and ReAct with memory mechanisms meet these demands. Code and data are publicly available at this https URL 

---
# Reasoning Without Generation: Constraint Solving with a Frozen Decision Model and a Symbolic Controller 

**Authors**: Deepak Babu Piskala  

**Link**: [PDF](https://arxiv.org/pdf/2612.23085)  

**Abstract**: Most language-model reasoning methods have the model write. We ask how far a frozen 4B decision model, which returns only a calibrated distribution over caller-supplied options and generates no text, can solve multi-step constraint problems. A symbolic controller owns the state, schedules queries, and locks and erases answers, but never checks a constraint or removes an option; every judgment comes from the model. It does restate the digits each Sudoku unit contains, and much of the gain depends on these unit lists. Per-solve calibration removes a label prior, and confidence-ordered decoding, masked diffusion's adaptive unmasking schedule, locks the surest answers and re-asks. On 60 held-out 9$\times$9 puzzles this solves 15/60 (95% CI 16-37%), while one-shot prediction and Qwen3-4B reasoning under a 16k-token budget, which most of its chains exhaust, solve none. The model made no errors on locked cells whose digit can be read off the unit lists (683/683) and was right on 53% of unforced ones. Supervised readout heads raise solves to 23/60. On ZebraLogic the procedure more than doubles one-shot solves (27/200 to 61/200), but Qwen3-4B with thinking solves more on 50 puzzles (33/50 vs. 15/50). 

---
# Sub-Millisecond Causal Transformer Reranking for Mobile Pinyin Input 

**Authors**: Mike Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.23074)  

**Abstract**: Causal character language models resolve homophone ambiguity in Pinyin and 9-key T9 input much better than $n$-gram backoff tables, but they are difficult to deploy inside a mobile keyboard extension: general-purpose neural runtimes allocate tens of megabytes of dirty heap, and scoring $K$ multi-character candidates over a $10^4$-character vocabulary spends roughly half its time in the output softmax and the rest repeating projections over shared prefixes. We describe a standalone C++17 and ARM NEON reranker over read-only mmap weights that scores candidate pools in 0.14 ms median per-keystroke latency (0.29 ms end-to-end) using 338 KiB of neural heap. A small $\log Z$ regression head replaces the vocabulary-wide softmax with one quantized row dot product per character, while committed left-context KV states persist across keystrokes and candidate prefixes fold into a bounded breadth-first tree evaluated in one INT8 GEMM call. On a contrastive polysemous disambiguation set, causal reranking improves Top-1 accuracy over an equal-budget dual-encoder neural hybrid by 21.37 percentage points. In a separate lattice ablation, isolating exact and fault-tolerant Viterbi buckets reduces clean-phrase false corrections by 88.9%. 

---
# Scraping with Jev: hybrid web extraction with structured decisions 

**Authors**: Harshee Jignesh Shah, Vaibhav Mishra, Jiya Jignesh Shah  

**Link**: [PDF](https://arxiv.org/pdf/2612.23053)  

**Abstract**: A growing fraction of production data pipelines, retrieval systems, and language-model agents depend on structured information extracted from the public web. The dominant implementation calls a large language model (LLM) once per page to produce typed records. This substitutes inference workload for parsing workload: cost scales with traffic, outputs vary across runs, and the model occasionally emits values absent from the source page. We revisit classical supervised wrapper induction and pair it with a structured decision model (Jev) whose typed quality flag is used not just as a signal but as a dispatcher: pages Jev marks "healthy" are returned by the deterministic extractor; the rest are re-extracted with an LLM. On 8,000 held-out pages across all eight SWDE verticals, the dispatched hybrid achieves mean per-page F1 of 0.709, versus 0.591 for the deterministic extractor alone and 0.556 for zero-shot gpt-4o-mini alone through the same API gateway. A hierarchical bootstrap over sites and pages gives 95% CIs on the F1 difference of [+0.054, +0.191] against the deterministic baseline and [+0.106, +0.205] against the LLM baseline; both are strictly positive. Dispatch achieves this at $0.88 per 1,000 pages, roughly 2.3x cheaper than always calling the LLM. The ordering of per-page F1 by Jev's flag is monotonic in every vertical. We release the code and a Model Context Protocol tool. 

---
# Self-Evolving LLM Counseling Agents with Auditable Human-in-the-Loop Control 

**Authors**: Joongho Ahn, Moonsoo Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.23032)  

**Abstract**: Large language model (LLM) agents in client-facing services should improve without regressing on what already works, yet frequent revisions and shifting evaluation criteria make changes hard to trace. This paper presents a controlled self-evolution loop for LLM counseling agents and applies it to five employment counselors of a Korean artificial intelligence (AI) service. In each cycle, an AI coding assistant drafts revised counselor instructions; simulated clients converse with baseline and revised versions; a blind LLM judge, supplemented by code checks in later runs, scores the dialogues; and the revision is promoted automatically only if it passes decision rules stated before each run. Changes were tested singly, combined, then bundled into redesigns. Human reviewers set the direction of revisions and read the dialogues, and release is reserved for management. Forty-two runs, with the main comparisons re-judged under one rubric by judges from two vendors, address four research questions. (1) Instruction form mattered: situational rule sentences reduced the failures they targeted, the same knowledge given as lists did not measurably change them, and restructuring mainly reduced input length. (2) Narrow rules removed or reduced specific risky behaviors, most clearly unanswered eligibility questions. (3) Human reading revealed an echo habit that the rubric itself had rewarded. (4) Within the loop, the gains depended on how rules were combined and on the judge. On ten held-out scenarios with a protocol fixed in advance, loop-selected versions outscored production versions in all three counselor-model and judge conditions. The results suggest that counseling agents can evolve largely automatically while remaining auditable and under human control, provided that promotions are required to hold across judges. 

---
# AudioLoop: Program-Guided Iterative Reasoning Over Long-Form Speech 

**Authors**: Akhil Pothanapalli, Shuubham Ojha, Harshit Rajgarhia, Asif Shaik, Rachuri Lokesh, Abhishek Mukherji  

**Link**: [PDF](https://arxiv.org/pdf/2612.23024)  

**Abstract**: Current audio-language models (ALMs) degrade on long-form speech even when recordings nominally fit their context windows. We introduce AudioLoop, a task-conditioned, program-guided framework in which a root language model writes code to segment a recording, invoke localized audio or text sub-models, and accumulate evidence in a persistent execution environment. Across multi-hop debate question answering, contradiction detection, prosody trajectory estimation, and open-domain speech question answering, we compare memory persistence, segmentation strategy, and input modality. Persistent and context-aware configurations outperform stateless uniform processing, and direct audio reasoning is most valuable when the task depends on prosody rather than lexical content. Compared with single-pass full-context inference, structured iterative processing is competitive on multi-hop reasoning and substantially stronger on prosody trajectory estimation and contradiction detection, while exposing localization and evidence aggregation as controllable interfaces. We additionally release IQ2-QA, 39 multi-hop questions annotated over existing Intelligence Squared debate recordings. These results position external memory and audio tools as a practical interface for long-context speech reasoning; extending the framework to reusable memory and open-ended queries is the natural next step. 

---
# The Social Mind of LLMs: Psychometric and Decision Bias Profiling of Large Language Models 

**Authors**: Ana Jovančević, Anarosa Alves Franco Brandão, Thais Rodrigues Neubauer, Renato Otávio de Sá Freire, Philip Warncke, Sarajane Marques Peres, Fabio Gagliardi Cozman, Ivana Pedović, Michael Quayle  

**Link**: [PDF](https://arxiv.org/pdf/2612.23021)  

**Abstract**: As AI psychometrics expands, human psychological inventories are increasingly applied to Large Language Models (LLMs). This study examines whether explicit questionnaire scores in LLMs reflect human-like latent psychological structures and predict implicit decision biases. Three LLMs (Llama, GPT, and DeepSeek) were evaluated across 100 repeated runs. Explicit measures used were the Big Five Inventory, the Ambivalent Sexism Inventory, and classical and modern prejudice scales toward immigrants. Prompts varied by language (English vs. Portuguese), cultural context (Ireland vs. Brazil), and persona framing (neutral, privileged, marginalized). Implicit bias was measured via simulated hiring decisions across six occupations, with candidates differing in gender, socioeconomic background, and migration status. LLMs did not reproduce human latent psychological constructs under standard validity (confirmatory factor analysis, nomological network) and reliability (internal consistency) analyses. Response-profile stability emerged as a more suitable reliability metric for AI systems. Hiring simulations revealed substantial biases: all models showed anti-immigrant attitudes. Llama displayed strong gender-role stereotyping and systematically excluded immigrant candidates. DeepSeek consistently favoured native men, and GPT bias varied by language across leadership and technical roles. Although inter-trait correlations did not replicate human nomological networks, explicit scores, including hostile and benevolent sexism and classical racism, significantly predicted candidate selection, revealing intersectional stereotyping. Human psychological questionnaires should not be applied directly to LLMs. We recommend prioritising response-profile stability metrics, item-level analyses, and AI-specific psychometric validation. 

---
# Pareto Frontier of LLM Test-Time Compute: Adaptive Rollouts and Voting Under Token Budgets 

**Authors**: Zhenyu Wang, Xiaozhi Zhu, Yifan Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.23018)  

**Abstract**: Large language models improve test-time accuracy by generating multiple rollouts and aggregating these answers. As generating additional rollouts consumes more tokens, test-time compute faces a fundamental cost-accuracy trade-off, naturally raising the question: given a fixed token budget, how to allocate the budget to maximize accuracy? Existing approaches typically adapt the number of rollouts for each query while keeping the voting rule fixed, i.e., the rule used to aggregate the generated rollouts into a final answer. As different voting rules can favor different queries and induce different accuracy ceilings, we show that the voting rule itself should also adapt across queries. In particular, commonly used fixed voting rules such as self-consistency and best-of-$n$ are special cases of a unified Boltzmann-weighted vote family, parameterized by a scalar $\tau \geq 0$. We therefore formulate an adaptive query-dependent choice of jointly the number of rollouts and the voting rule under a token-budget constraint. We show that no fixed voting rule is uniformly optimal across budgets, whereas adaptive rollout and voting yields a cost-accuracy Pareto frontier that dominates every fixed voting rule's frontier. We further characterize the large-budget asymptotics of this Pareto frontier, identifying both its attainable accuracy ceiling with an unlimited budget, and the convergence rate to the ceiling as the token budget grows. Building on these structural results, we propose \textbf{PRICE} (\textbf{P}riced \textbf{R}ollouts and \textbf{I}nference-time voting-rule \textbf{C}hoice under a token budg\textbf{E}t), a practical algorithm that implements the adaptive, query-level joint decisions under a token budget. On MATH-500, PRICE consistently outperforms six test-time compute baselines across all evaluated budgets and achieves comparable accuracy using $2.8$--$3.5\times$ fewer tokens. 

---
# Chain-of-Thought Reliance does not Guarantee Monitorability 

**Authors**: Connor Dilgren, Sarah Wiegreffe  

**Link**: [PDF](https://arxiv.org/pdf/2612.22997)  

**Abstract**: A prevailing hypothesis in chain-of-thought (CoT) monitorability, the ability of a monitor to determine whether a model is taking an undesirable action, is that models are more monitorable when working on difficult tasks. Simply increasing task difficulty increases a model's reliance on its CoT, which in turn makes the CoT more monitorable because it cannot be used for post-hoc rationalization. We find that this optimistic view often does not play out in practice. This paper presents the first systematic, empirical study of how monitorability varies with task difficulty and CoT reliance. In hint-based monitorability evaluations, which monitor for a model's usage of a biasing input feature, increasing CoT reliance does not improve monitorability, and can even reduce it by up to 30 percentage points. In some settings, this decrease is correlated with models generating longer CoTs for more difficult tasks; we propose a simple truncation heuristic that recovers up to 16 percentage points. Increased CoT reliance proves more helpful in secret-side-task evaluations, which adversarially prompt the model to complete a side task without the monitor noticing. There, increased CoT reliance eliminates a model's ability to complete the side task without verbalization. We observe other strategies for monitor evasion that are not diminished by increased CoT reliance. Overall, while increased CoT reliance can improve the narrow class of monitor errors caused by non-verbalization, it alone does not guarantee CoT monitorability. 

---
# Beyond Getting It Done: Decoupling What Agents Achieve from How They See and Act 

**Authors**: Luyang Si, Dongsheng Ma, Zhixiong Han, Leyi Pan, Lijie Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.22981)  

**Abstract**: Task completion and visually grounded interface control are related but distinct objectives for computer-use agents. When an agent fails a computer task, the outcome alone does not reveal whether the difficulty lies in solving the task or interacting with its interface. We introduce ScreenPlay, a benchmark of 90 tasks from six native open-source game projects, with screenshot observations, keyboard-and-mouse control, and native outcome verification. For 45 tasks, we additionally provide natural-language states and bounded symbolic actions while preserving the initial scenarios, game rules, and goals. Across five evaluated models, changing the interface changes the winner---even though every model improves. On the 45 paired tasks, GPT-6 Sol leads GUI execution at 84.4\%, yet its improved text score of 86.7\% ranks last among the five models; DeepSeek V4.1 Flash rises from 75.6\% to lead in text at 95.6\%. These aggregate gains also conceal opposing task-level effects: every model improves on Net, whereas four of five decline on Fifteen. The interface therefore shapes both the challenge agents face and the strengths the benchmark rewards. 

---
# Retry Safety in LLM Agents: Do Models Use or Misuse Idempotency Keys and Record Lookups? 

**Authors**: Boao Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.22975)  

**Abstract**: When a side-effecting tool call fails with an unknown outcome, a blind retry can duplicate the effect, while never retrying leaves the work undone. We ask whether LLM agents use three levers an API can offer: a lookup that shows whether the operation happened, an optional idempotency key, and the error message. SafeRetry-Bench pairs fault and control variants of 30 tasks over three backend semantics, and varies whether the lookup shows the record itself or only an aggregate such as a count. Across 6,840 runs of six agent configurations, agents with a record lookup rarely duplicated (0-7% of fault runs with a vague error and no key). With only an aggregate, every agent got worse: some resent (up to 70% unsafe), others stopped (up to 82%), and 95% of the runs that duplicated ended with a success report. The other two levers did not close this gap: error messages traded duplicates for stops, and in exploratory analysis the key helped only agents that sent it with the first write, while three of five models mostly added it only on the retry, where it cannot deduplicate. On the agent side, a two-sentence instruction to read the state before writing raised completion by 32-65 pp, but four of six agents still completed 23-28 pp less often than with a record lookup. Retry safety thus depends on two layers, what the API exposes and what the agent does; on our tasks the record lookup was the more reliable layer for most agents, because it does not depend on the agent anticipating a failure. 

---
# SkillRefiner: Offline Skill Refinement from Historical Agent Traces 

**Authors**: Anirudh Khatry, Calvin Smith, Greg Durrett, Isil Dillig, Graham Neubig  

**Link**: [PDF](https://arxiv.org/pdf/2612.22969)  

**Abstract**: Skills capture procedural knowledge that helps agents solve complex tasks. Existing skill-refinement methods improve these instructions by generating new rollouts with candidate skills, which can be costly or impractical when environments are not replayable or supervision arrives only after deployment. We introduce SkillRefiner, an offline method that refines deployed agent skills from historical execution traces and observed outcomes. SkillRefiner summarizes long trajectories, clusters recurring behaviors and failure modes, and derives targeted edits from each cluster. Successful clusters reinforce effective behavior, while failure clusters produce guardrails and procedural corrections that are checked against supporting evidence. We evaluate SkillRefiner on spreadsheet manipulation, mathematical reasoning, and production pull-request review. SkillRefiner improves over both LLM- and human-authored skills across all settings while using 1.4-42x fewer refinement tokens than competing refinement methods. 

---
# MIA: Runtime-Reconfigurable Access to Model Internals in LLM Inference Engines 

**Authors**: Yunhua Fang, Ching-Yun Ko, Sarathkrishna Swaminathan, Tong Zhang, Pin-Yu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.22967)  

**Abstract**: As Large Language Models (LLMs) and agents see broader deployment, runtime-time monitoring and intervention become increasingly important. This requires an inference engine to accept diverse requests asking for different layers, tokens, and vectors within one batched step, while meeting the latency targets. However, existing inference engines, which are primarily optimized for high-throughput text generation, are not designed to handle such heterogeneous request efficiently. Recent systems narrow this gap, but each pays for it by trading either throughput, write access, model support, or internal types. Therefore, we present MIA, a plugin for native vLLM server that captures and steers model internals at near-native efficiency. MIA consists of two primary parts, a Scheduler and a Courier. Before each step, the Scheduler decides what each request should read or write based on the batch and turns that decision into a routing entry. The GPU then replays the CUDA graph that reads and writes following those entries with minimal overhead. The Courier moves what the graph produced off the GPU in the background, returning it together with the model's own output. Under open-loop arrivals with requests asking for different layers, MIA generates each output token 2.9--14.1$\times$ faster than existing systems that support per-request hidden state capture during serving from 1 to 16 requests per second. The implementation is published at this https URL. 

---
