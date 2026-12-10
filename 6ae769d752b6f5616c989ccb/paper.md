# Think, Then Verify: A Hypothesis-Verification Multi-Agent Framework for Long Video Understanding

Zheng Wang $^{1,2}$ Haoran Chen $^{1}$ Haoxuan Qin $^{1}$ Zhipeng Wei $^{3}$ Tianwen Qian $^{4}$ Cong Bai $^{1,2*}$ {zhengwang, 211124120004, 302023315145, congbai}@zjut.edu.cn,
zwei@icsi.berkeley.edu, twqian@cs.ecnu.edu.cn $^{1}$ College of Computer Science, Zhejiang University of Technology, Zhejiang, China $^{2}$ Zhejiang Key Laboratory of Visual Information Intelligent Processing, Zhejiang, China $^{3}$ UC Berkeley, CA, USA $^{4}$ College of Computer Science and Technology, East China Normal University, Shanghai, China

## Abstract

Long video understanding is challenging due to dense visual redundancy, long-range temporal dependencies, and the tendency of chain-of-thought and retrieval-based agents to accumulate semantic drift and correlation-driven errors. We argue that long-video reasoning should begin not with reactive retrieval, but with deliberate task formulation: the model must first articulate what must be true in the video for each candidate answer to hold. This thinking-before-finding principle motivates VideoHV-Agent, a framework that reformulates video question answering as a structured hypothesis-verification process. Based on video summaries, a Thinker rewrites answer candidates into testable hypotheses, a Judge derives a discriminative clue specifying what evidence must be checked, a Verifier grounds and tests the clue using localized, fine-grained video content, and an Answer agent integrates validated evidence to produce the final answer. Experiments on three long-video understanding benchmarks show that VideoHV-Agent achieves state-of-the-art accuracy while providing enhanced interpretability, improved logical soundness, and lower computational cost. We make our code publicly available at: https://github.com/Haorane/VideoHV-Agent.

## 1. Introduction

Large Language Models (LLMs) have advanced video understanding substantially, showing strong multimodal comprehension and emerging long-range reasoning capabilities. Yet long-form video question answering (VideoQA) remains difficult: models must process dense, redundant content and reason over extended temporal spans, which often leads to information overload and cascading reasoning errors $[42]$ . Although chain-of-thought (CoT) prompting introduces stepwise reasoning $[3]$ , long reasoning chains are prone to semantic drift and error accumulation $[4, 33]$ . Moreover, processing every frame is computationally prohibitive and leads to mixing of irrelevant content.

![](images/1.jpg)  
Figure 1. From correlation-based search to hypothesis verification: prior agents search and aggregate related clips, while VideoHV-Agent verifies testable clues with focused visual evidence.

To cope with the extended temporal scale, mainstream approaches either (i) downscale inputs via key-frame/clip selection $[25, 40]$ , or (ii) adopt multi-stage pipelines that first localize candidate moments and then reason on them $[17, 23, 24]$ . More recently, agent-based frameworks $[5, 18, 35]$ have emerged as a promising approach for long video understanding. These systems typically harness the observation, reasoning, and action capacities of LLMs. They use a pre-trained captioning model to obtain offline textual descriptions, then let agents plan multi-step information retrieval: iteratively search and aggregate video clips that appear semantically related to the question. However, existing agent-based frameworks remain fundamentally correlation-driven. On the one hand, most planners decompose the video's complexity, such as video length, redundancy, and fine-grained information. While they overlook the question's complexity, e.g., compositional constraints over multiple entities, temporal ordering, and causal preconditions, each central to long-form VideoQA. As a result, long-range reasoning remains weak and early retrieval errors tend to propagate across subsequent steps $[19, 34]$ . On the other hand, retrieval is treated as a reactive process. Agents repeatedly search for clips that correlate with the current plan, then re-plan based on whatever is found, leading to expensive trial-and-error cycles without explicitly checking whether the evidence actually supports or refutes a candidate answer. Thus, the core difficulty of long-form VideoQA is not merely locating relevant clips but determining what should be looked for in the first place. We argue that reasoning should begin with deliberate task formulation: before gathering evidence, the system must articulate what must be true in the video for each possible answer to hold. This “thinking before finding” principle reframes long-video reasoning as a structured inquiry rather than a purely correlation-driven search, as shown in Fig. 1.

To this end, we propose VideoHV-Agent, a multi-agent framework that recasts long-video understanding as a hypothesis-verification process, thus achieving “thinking then verify” principle. After obtaining textual descriptions of sampled frames, we first build a query-conditioned video summary to quickly estimate which answers are plausible under coarse evidence. Then we can reason about which answers could be correct and why. Because the summary is inherently coarse, this preliminary reasoning is uncertain and must be turned into concrete information needs. VideoHV-Agent addresses this via a two-stage reasoning pipeline. In Stage 1, a Thinker agent rewrites each answer option into an explicit, testable hypothesis that specifies key entities, actions, and temporal-causal constraints, while a Judge agent generates a concise clue that captures the minimal visual observation needed to distinguish among hypotheses. In Stage 2, a Verifier agent grounds this clue in the video, localizes a small set of relevant clips, and invokes fine-grained captioning to test whether the observed evidence supports, partially supports, or refutes the clue. Finally, an Answer agent integrates the verified evidence with the summarized context to answer along with a transparent reasoning chain. By shifting from correlation-based retrieval to hypothesis-verification, VideoHV-Agent enables evidence-based, logically consistent, and interpretable reasoning for long-form VideoQA. To summarize, our main contributions are: \- We introduce a hypothesis-verification paradigm for long-form VideoQA, which reasons by first formulating testable hypotheses and then validating them against video evidence. \- We implement this paradigm as a multi-agent framework, VideoHV-Agent, where a Thinker agent that generates hypotheses and a Judge agent that distills a discriminative clue, a Verifier that performs clue-guided evidence gathering and verification with detailed video analysis, and an Answer agent that integrates validated evidence into a final decision. \- Extensive experiments on three long-video understanding benchmarks demonstrate that VideoHV-Agent achieves state-of-the-art performance with improved interpretability, logical accuracy, and computational efficiency.

## 2. Related Work

## 2.1. Chain-of-Thought Reasoning

Chain-of-Thought (CoT) prompting $[36]$ has been widely adopted to guide multi-step reasoning in long video understanding. It enables LLMs to decompose complex questions into intermediate steps, mirroring human problem-solving. ViQAgent $[24]$ combines CoT reasoning with visual grounding, using tracked objects to align steps with video content. TraveLER $[27]$ employs a pipeline of agents to execute an “ask-locate-evaluate-replan” loop, where each sub-question is derived and answered sequentially. VideoINSTA $[18]$ improves spatial-temporal reasoning ability by introducing event-based and context-based information with multi-round self-reflective reasoning mechanisms, improving confident self-evaluation. AoTD $[28]$ incorporates automatically generated Chain-of-Thoughts (CoTs) into the instruction-tuning process, showing the importance of constructing well-designed CoTs for instruction-tuning. Despite these advances, CoT-based systems often remain fragile over long video contexts due to semantic drift, where early reasoning errors accumulate. Moreover, most lack explicit mechanisms to validate intermediate reasoning outcomes, making them vulnerable to hallucinations or propagation of incorrect assumptions.

## 2.2. Efficient Contextualization for Long Video

To mitigate the processing burden of long videos, several methods abstract or condense the video context before reasoning. LVNet $[25]$ and VideoTree $[35]$ reduce the input size through keyword-based frame selection and hierarchical clustering, respectively. VideoMindPlace $[10]$ further organizes activity zones via layout mapping and hand-object interaction to improve spatial alignment. LLoVi $[40]$ employs short-term visual captioners to summarize clips, which are later aggregated by LLMs for long-form understanding for better efficiency. VideoAgent $[5]$ constructs a memory bank of salient objects and events, enabling more targeted reasoning. Another direction for efficient long context processing is to incorporate retrieval augmented generation. Video-RAG $[21]$ delivers auxiliary retrieval requests for OCR, ASR, and object information from the video, and the extracted auxiliary texts are combined with the query and the video to generate the response. Grounding-based approaches, instead, try to narrow down the searching window during reasoning. TraveLER $[27]$ employs grounding during sub-question answering by retrieving moments based on keyframe relevance. MoReVQA $[23]$ proposes a multi-stage planning with grounding and reasoning abilities. Though these strategies enhance efficiency and visual alignment, they often rely on static pipelines and do not revisit raw evidence dynamically. Importantly, they lack logical validation across reasoning stages, limiting their reliability in multi-step inference settings.

## 2.3. Specialized Agent Framework

With the emergence of LVLMs, agent-based systems have become a prominent paradigm to improve modularity. For instance, VideoAgent $[31]$ builds an agent pipeline with the ability to predict answers, self-reflect, and find missing information. VideoAgent $[5]$ builds structured memory modules to store spatiotemporal information and support interactive planning across long sequences. MASR $[2]$ introduces a hierarchical, coarse-to-fine attention focusing mechanism in an agent-based framework. OmAgent $[42]$ formulates LVU as a retrieval and generation process, and adopts a divide-and-conquer approach for task planning and execution. ViQAgent $[24]$ combines the CoT framework with grounded reasoning powered by a specialized object grounding model. VideoAgent2 $[44]$ performs uncertainty-guided information retrieval, the retrieval plan is adjusted each round for collecting extra information with the help of specialized tool models. These agent-based designs demonstrate the importance of separating planning, summarization, and action in long-form visual processing, laying the groundwork for modular reasoning across video timelines.

## 2.4. Multi-Agent Collaboration Framework

A more recent trend involves collaborative multi-agent frameworks for video understanding. TraveLER $[27]$ exemplifies this by distributing across dedicated LLM agents. Similarly, VideoMultiAgents $[13]$ introduces modality-specific agents, each focusing on a particular input type such as vision or language. VideoMind $[20]$ adapts a single LVLM to four role-specific agents with LoRA fine-tuning $[9]$ . While these architectures begin to emulate collective intelligence, most implement static or loosely coupled pipelines without explicit validation across agents or dynamic feedback loops. They tend to partition tasks by modality or function, but fall short of using the reasoning ability to enable verifiable cooperation.

## 3. Method

## 3.1. Problem setup

Given a long video $V = \{f_{t}\}_{t=1}^{L}$ and a question Q with multiple-choice options $O = \{o_{i}\}$ , our goal is to return an answer A supported by explicit, detailed video evidence E.

## 3.2. Overall Framework

We present VideoHV-Agent, a framework that consists of three stages as shown in Fig. 2: context summarization, two-step reasoning, and evidence integration. The two-step reasoning stage reformulates long video question answering as a hypothesis-verification process, which can be iterated through a self-refinement loop. The pseudo code is presented in Alg. 1. Specifically, VideoHV-Agent comprises mainly four cooperative agents. In the hypothesis generation step, a Thinker agent observes the summarized video description and proposes testable hypotheses H for the candidate answers, while a Judger agent evaluates their quality and derives a concise clue $\kappa$ that specifies what needs to be verified. In the Verification step, a Verifier agent grounds this clue in the video, collecting visual evidence E to test it; once the clue is verified (represented by the verification state S), an Answer agent combines the summary and the gathered evidence to produce the final answer A. This framework enables interpretable, evidence-based reasoning over long video content.

## 3.2.1. Context Summarization

To address redundancy and complex temporal structure in long videos, we follow prior work $[31, 44]$ by first converting each frame into textual descriptions $P_{v}$ via captioning, and then deriving a compact, query-conditioned summary $P_{s}$ from the frame-level captions. Although the summarization step depends on the question and therefore cannot be performed fully offline, it is computationally lightweight compared to frame-level captioning, which requires repeated visual encoding. In previous methods, frame captions and summaries are simply concatenated into a single long context $[31]$ , and the model consumes it for both local and global reasoning, incurring a time cost linear in the number of frames. In contrast, we decouple their roles: frame-level captions are used only for clip grounding, while the concise summary is used for global reasoning in other stages. This design preserves detailed information when necessary while keeping the overall context compact and efficient to process.

## 3.2.2. Two-step Reasoning

Given the summary, VideoHV-Agent can quickly narrow down plausible answers, but the summary alone is not sufficient to reliably resolve the question. In addition, directly reasoning over all frame-level captions is also impractical. It is time-consuming, and captions mainly describe salient content while often missing fine-grained relations or events needed for precise answering. Therefore, VideoHV-Agent adopts a two-step hypothesis-verification process. First, it reasons about what information might be missing from the summary and formulates hypotheses that explicitly imagine the potentially unseen context. Then, it performs a verification step that checks whether detailed visual evidence satisfies these hypotheses, enabling accurate and efficient long-video reasoning. Here we outline the two-step reasoning pipeline, with full methodological details provided in Sec. 3.3.

![](images/2.jpg)  
Figure 2. Overview of the proposed VideoHV-Agent framework. The framework first (a) summarizes the long video captions, then performs (b) two-step reasoning where a Thinker and a Judge agent rewrite options into hypotheses and a discriminative clue, and a Verifier agent grounds this clue to collect visual evidence, finally an Answer agent integrates the evidence to (c) answer the question.

Hypothesis Generation. Given the summarized video context, the Thinker agent rewrites each answer candidate $o_{i}$ into a testable hypothesis $h_{i}$ that specifies what must be true in the video for $o_{i}$ to hold. Directly verifying all hypotheses one by one would ignore the logical relations among them. To address this, we introduce a Judge agent that evaluates the set of hypotheses and induces a discriminative clue $\kappa$ , which condenses the key differences that need to be checked in order to distinguish among them. Hypothesis Verification. Guided by clue $\kappa$ , the Verifier grounds a minimal temporal context needed to evaluate it, to gather evidence to evaluate $\kappa$ , invokes fine-grained tools (e.g., detailed captioning) to gather evidence, and outputs a structured status status( $\kappa$ ) $\in$ {VERIFIED, PARTIAL, NOT\_VERIFIED} together with a concise rationale.

## 3.2.3. Self-Refinement Loop

To improve robustness, VideoHV-Agent incorporates a self-refinement mechanism that mirrors human hypothesis revision. When the verification status is inconclusive, we regenerate refined hypotheses and updated clues for an extra round of the reasoning stage. Two regeneration prompts are used: (i) specificity enhancement, which makes hypotheses more concrete and testable when verification fails, and (ii) discriminability enhancement, which increases semantic contrast when hypotheses overlap. This ensures that each reasoning loop progressively sharpens both the clarity of hypotheses and the precision of verification, yielding stable and logically grounded answers.

## 3.2.4. Evidence Integration

In the final stage, all verification results are integrated to infer the most plausible answer. With the summarized context and validated evidence, the video information is sufficient to resolve the question. The Answer agent re-evaluates each candidate option, checks for conflicts with the evidence, and constructs a reasoning chain outlining what was tested, observed, and supported or refuted. The final prediction is produced through explicit, evidence-grounded reasoning.

## 3.3. Details of Two-step Reasoning

## 3.3.1. Step 1: Hypothesis

Hypothesis Generation. We cast answer formation as hypothesis drafting: for each candidate option $o_{i}$ , the Thinker Agent produces a testable hypothesis $h_{i}$ that, if observed in the video, would make $o_{i}$ correct. The hypothesis $h_{i}$ specifies what must be true in the video for $o_{i}$ to hold, explicitly naming the salient entities/objects, actions/events, and temporal/causal constraints. Before generating hypotheses, the Thinker agent filters out ill-posed or clearly incorrect options using only the summarized context, thereby reducing irrelevant noise for the subsequent verification step and avoiding unnecessary reasoning cost. Formally, we map the option set $O = \{o_{i}\}$ to a hypothesis set $H = \{h_{i}\}$ with a one-to-one correspondence intended for later verification. Clue Generation. To enhance discriminability, the Judge agent further produces a concise clue $\kappa$ for the hypothesis set H. The clue summarizes the minimal observation that can distinguish $h_{i}$ from competing hypotheses, such as a specific object interaction, an event order, or a visual outcome that would hold only if $h_{i}$ were true. This clue serves as focused guidance for the Verifier agent in the Verification step, defining what needs to be checked and what kind of evidence would support or refute the hypothesis.

## 3.3.2. Step 2: Verification

Temporal Localization. Given the clue $\kappa$ , the Verifier uses frame-level captions to localize the most probable temporal window where the clue appears, focusing on finding clip details on decisive evidence rather than the entire video. Detailed Captioning. After selecting the timestamp range, the Verifier revisits the raw frames within the window and invokes fine-grained captioning to extract detailed evidence for verification, ensuring that the system's capabilities are not constrained by the initial visual to text translation. Each call processes at most five frames.

Clue Verification. The clue verification status for $\kappa$ is one of status( $\kappa$ ) $\in$ {VERIFIED, PARTIAL, NOT\_VERIFIED}, accompanied by a concise rationale (timestamps, entities, relations). VERIFIED means the clue can be verified by the evidence, and an answer can be raised upon this clue together with the summarized context. The Verifier agent then synthesizes all collected evidence into a reasoning trace that documents the logical inference, which is further used by the Answer agent. PARTIAL indicates that part of the clue is verified by the observed, but requires additional evidence. Since a single round of evidence collection may be insufficient or error-prone, the Verifier can trigger additional rounds when the current assessment is inconclusive, explicitly specifying what further observations and frame ranges are needed. Then, VideoHV-Agent performs a small verification-only self-refinement loop to retrieve detailed descriptions from new timestamps and integrates them into the reasoning context. The NOT\_VERIFIED status indicates that the agent finds the clue sub-optimal and should be regenerated along with the hypothesis. When the NOT\_VERIFIED status is presented, the large hypothesis-verification self-refinement loop is activated. <div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 VideoHV-Agent Require: video V; question Q; answer options O; frame-level caption  $P_{v}$ ; LLM  $F_{llm}$ ; video summarizer  $F_{vs}$ ; Ensure: hypothesis H; clue  $\kappa$ ; evidence E; verification status S; final answer A; 1: // Context Summarization 2:  $\mathcal{P}_{f} \leftarrow F_{vc}(V)$ 3:  $\mathcal{P}_{s} \leftarrow F_{vs}(\mathcal{P}_{f}, Q)$ 4: // Two-Stage Reasoning 5: for t=1 to T do 6: Step 1: Hypothesis Generation 7:  $H \leftarrow F_{llm}(Q, O, \mathcal{P}_{s}, prompt_{\text{Hypothesis}})$ 8:  $\kappa \leftarrow F_{llm}(H, \mathcal{P}_{s}, prompt_{\text{Judge}})$ 9: Step 2: Hypothesis Verification 10:  $E \leftarrow F_{llm}(\kappa, \mathcal{P}_{f}, prompt_{\text{Evidence}})$ 11:  $S \leftarrow F_{llm}(\kappa, E, prompt_{\text{Verify}})$ 12: if S == NOT_VERIFIED then 13: continue 14: else 15: break 16: end if 17: end for 18: // Evidence Integration 19:  $A \leftarrow F_{llm}(Q, O, \mathcal{P}_{s}, \kappa, E, prompt_{\text{Answer}})$ 20: return A
</div>

## 4. Experiment

## 4.1. Datasets and Metrics

We compare VideoHV-Agent against strong zero-shot and supervised baselines under the accuracy metric, evaluating performance on three multi-choice video question answering benchmarks: (i) EgoSchema $[22]$ is a large-scale test-only benchmark built on Ego4D, designed to evaluate deep reasoning over 3-minute egocentric videos. It contains 5,000 multiple-choice questions over 250+ hours of real-world footage, with 500 publicly labeled questions used for validation. (ii) NextQA $[37]$ emphasizes causal and temporal reasoning in natural daily-life videos. It includes 5,440 videos and 48,000 questions, with 43s average length. We evaluate on the 570-video, 5,000-question validation split. (iii) IntentQA $[15]$ focuses on understanding character intent in narrative videos. It contains 4,303 videos and 16,000 QA pairs, with 567 videos and 2,134 questions in the test set. Results on longer videos, VideoMME-L $[6]$ , are included in the supplementary materials.

## 4.2. Implementation Details

We extract all video frames at 1 fps for our experiments. Following the setup in [31, 44], we adopt LaViLa [43], a clip-based captioning model, as the frame-level captioner for EgoSchema, and for NextQA and IntentQA, we use CogAgent [8] to generate frame-level captions. GPT-4o [11] is used as the LLM backbone for all four agents. Alternative backbone choices are detailed in the supplementary materials. For detailed captioning in the verification stage, we also employ GPT-4o to produce fine-grained textual descriptions.

Table 1. Zero-Shot Performance on EgoSchema subset compared to the state of the art.

<table><tr><td>Method</td><td>Accuracy (%)</td></tr><tr><td>TS-LLAVA [26]</td><td>57.8</td></tr><tr><td>HCQA [41]</td><td>58.8</td></tr><tr><td>VideoAgent [31]</td><td>60.2</td></tr><tr><td>VideoTree [35]</td><td>66.2</td></tr><tr><td>LVNet [25]</td><td>68.2</td></tr><tr><td>Tarsier [29]</td><td>68.6</td></tr><tr><td>LifelongMemory [32]</td><td>72.0</td></tr><tr><td>VideoMultiAgents [13]</td><td>75.4</td></tr><tr><td>VideoAgent2 [44]</td><td>80.6</td></tr><tr><td>VideoHV-Agent</td><td>81.0</td></tr></table>

Table 2. Results on NextQA dataset compared to the state of the art.

<table><tr><td>Method</td><td>val set</td><td>ATP-hard subset</td></tr><tr><td colspan="3">Supervised</td></tr><tr><td>ViLA [30]</td><td>74.4</td><td>-</td></tr><tr><td>VideoChat2 [16]</td><td>79.5</td><td>68.2</td></tr><tr><td>LLaVA-OV [14]</td><td>80.2</td><td>-</td></tr><tr><td>LinVT-Qwen2-VL [7]</td><td>85.5</td><td>69.1</td></tr><tr><td colspan="3">Zero-shot</td></tr><tr><td>SeViLA [39]</td><td>63.6</td><td>50.8</td></tr><tr><td>VideoAgent [31]</td><td>71.3</td><td>58.4</td></tr><tr><td>TS-LLAVA [26]</td><td>73.6</td><td>-</td></tr><tr><td>LLoVi [40]</td><td>73.8</td><td>-</td></tr><tr><td>VideoMultiAgents [13]</td><td>79.6</td><td>-</td></tr><tr><td>VideoAgent2 [44]</td><td>80.5</td><td>68.2</td></tr><tr><td>VideoHV-Agent</td><td>80.7</td><td>71.2</td></tr></table>

## 4.3. Main Result

As shown in Table 1, 2 and 3, VideoHV-Agent achieved SOTA among zero-shot methods on all datasets. It shows that video agents perform well on problems such as temporal order understanding, common sense understanding, and character behavior intention. For the NextQA ATP-hard subset, our accuracy improved significantly. VideoHV-Agent is not only effective at solving simple problems, but also performs even better on difficult ones. This demonstrates that VideoHV-Agent has the ability to solve complex problems. This is also consistent with our hypothesis verification method, which focuses more on causal reasoning. VideoHV-Agent shows outstanding performance on both splits, highlighting the robustness of the method.

Table 3. Zero-Shot performance on IntentQA compared to the state of the art.

<table><tr><td>Method</td><td>Accuracy (%)</td></tr><tr><td>SeViLA [39]</td><td>60.9</td></tr><tr><td>IG-VLM [12]</td><td>65.3</td></tr><tr><td>VideoTree [35]</td><td>66.9</td></tr><tr><td>LLoVi [40]</td><td>67.1</td></tr><tr><td>TS-LLAVA [26]</td><td>67.9</td></tr><tr><td>ENTER [1]</td><td>71.5</td></tr><tr><td>LVNet [25]</td><td>71.7</td></tr><tr><td>VideoINSTA [18]</td><td>72.8</td></tr><tr><td>VideoAgent2 [44]</td><td>73.9</td></tr><tr><td>VideoHV-Agent</td><td>75.6</td></tr></table>

Table 4. Ablation of framework components.

<table><tr><td>Method</td><td>Accuracy(%)</td></tr><tr><td>w/o hypothesis</td><td>76.0</td></tr><tr><td>w/o clue</td><td>78.6</td></tr><tr><td>w/o verification status</td><td>74.0</td></tr><tr><td>VideoHV-Agent</td><td>81.0</td></tr></table>

## 4.4. Ablation Study

Ablation of framework components. As reported in Table 4, we conduct comprehensive ablation studies to validate the effectiveness of each component in the proposed framework: (i) Without hypothesis generation. Removing the hypothesis generation module and deriving clues directly from raw option differences reduces accuracy by 5%. This indicates that explicit hypotheses, which capture key events, entities, and temporal–causal relations, provide crucial structure for downstream reasoning; without them, information loss leads to degraded performance. (ii) Without clue generation. Disabling clue generation yields 78.6% accuracy. Clues translate high-level hypotheses into concrete, verifiable visual evidence (e.g., behaviors, locations, temporal order, object interactions). Removing them weakens verification focus and reduces the effectiveness of targeted evidence collection. (iii) Without verification status. In particular, removing the explicit verification status leads to a 7% performance drop, demonstrating that verification is functionally necessary rather than a cosmetic explanation. This mechanism enables adaptive self-refinement, collects additional evidence when needed, and regenerates poor hypotheses or clues. Without it, refinement is disabled and performance drops substantially.

![](images/3.jpg)  
Figure 3. Ablations of different maximum number of loops.

![](images/4.jpg)  
(a) Number of Hypothesis-verification

![](images/5.jpg)  
(b) Number of Verification-only  
Figure 4. Proportion of samples with different numbers of loops.

(iv) Full model. The complete framework with Thinker, Judger, Verifier, and Answer agents achieves the highest accuracy of 81.0%. Ablation of the number of loops. We investigate the effect of different maximum loop numbers on VideoHV-Agent. Hypothesis-verification refers to the number of self-refinement loop. Verification-only indicates the number of times the Verifier looks for additional information when verifying a hypothesis. As shown in Figure 3, performance on the EgoSchema subset increases with more loops, reaches a peak, and then stabilizes. In Figure 4, we show the actual number of loops performed by VideoHV-Agent. The largest proportion of loops is 1. These results indicate that VideoHV-Agent typically identifies key information efficiently, while additional loops can further refine retrieval when necessary. Beyond a certain point, however, extra iterations provide marginal gains.

Table 5. Averaged time cost comparison with other agent-based methods.

<table><tr><td>Method</td><td>Time Cost(s)</td><td>Accuracy(%)</td></tr><tr><td>VideoAgent [31]</td><td>129.46</td><td>60.2</td></tr><tr><td>VideoTree [35]</td><td>160.21</td><td>66.2</td></tr><tr><td>VideoMultiAgents [13]</td><td>134.90</td><td>75.4</td></tr><tr><td>VideoHV-Agent</td><td>123.66</td><td>81.0</td></tr></table>

## 4.5. Operational Efficiency

Most agent-based VideoQA systems operate in an “explore–reason–explore again” fashion. The LLM agent repeatedly plans, retrieves new clips, updates its belief state, and then issues further queries. Each cycle triggers additional visual encoding, captioning, and long context reasoning, and the number of such cycles typically grows with video length. As a result, inference cost scales almost linearly with both the number of frames and the depth of the interaction loop, making these methods slow and sensitive to redundant content in long videos. As shown in Table 5, VideoHV-Agent not only achieves higher accuracy than existing methods, but also offers substantially lower per-question latency, yielding a dual gain in performance and efficiency. This improvement comes from its design: frame captions are first condensed into a global summary, and the hypothesis-verification stages are guided by a discriminative clue that narrows the search to a minimal temporal window. The Verifier then analyzes only a small set of targeted frames with fine-grained captioning, rather than repeatedly scanning the entire video. By preserving decision relevant information while avoiding redundant frame-by-frame or multi-round inference, VideoHV-Agent maintains a relatively low overall reasoning time.

## 4.6. Performance Analysis by Question Type

To demonstrate the effectiveness of our hypothesis-verification method, we analyze its accuracy across different question types on the NextQA dataset: (i) Causal, which examines cause-effect relationships; (ii) Temporal, which focuses on event order and interactions over time; and (iii) Descriptive, which emphasizes key scenes, objects, and actions. As shown in Fig. 6, we compare our approach with VideoAgent and VideoMultiAgents. Our method achieves the best performance across all three categories within the agent-based video understanding framework, demonstrating the general effectiveness of the “hypothesis-and-verification” paradigm for commonsense, causal, and temporal reasoning.

![](images/6.jpg)  
Figure 5. Qualitative study of event understanding in long videos. VideoHV-Agent uses hypothesis–verification to locate decisive evidence, highlighting its ability to avoid search purposefully and ground conclusions in explicit visual proof.

![](images/7.jpg)  
Figure 6. Comparison for different types of NextQA questions.

## 4.7. Qualitative Study

In Fig. 5, we qualitatively demonstrate the effectiveness of VideoHV-Agent. Given multiple possible cloth joint ways, the Thinker formulates testable hypotheses and specifies the visual clue needed to distinguish them. When inspecting early frames (3–8), the Verifier finds insufficient evidence and marks the clue as unverified rather than guessing. In a second round, it examines later frames (31–35), detects clear sewing actions (e.g., illuminated machine, fabric under the presser foot, manual alignment), and reaches a verified judgment consistent with the ground truth. This case demonstrates targeted evidence retrieval, robust uncertainty handling, and transparent reasoning that directly ties visual observations to logical decisions.

## 5. Conclusion

We propose VideoHV-Agent, a multi-agent framework for long-form VideoQA built on a hypothesis-verification paradigm. Unlike prior single-agent or retrieval-based methods, it decomposes reasoning into explicit, verifiable steps executed by specialized agents. By testing structured hypotheses instead of aggregating noisy evidence, VideoHV-Agent filters spurious information, focuses on decision-relevant observations, and enables transparent agent coordination. This results in more robust, interpretable, and logically consistent video understanding. Experiments on EgoSchema, NextQA, and IntentQA show that VideoHV-Agent achieves state-of-the-art accuracy with strong efficiency and interpretability.

## 6. Acknowledgements

This work is partially supported by Natural Science Foundation of China (No. 62302453), Zhejiang Provincial Natural Science Foundation of China (No. LMS25F020003), and Shanghai Municipal Science and Technology Major Project 2025SHZDZX025G16.

## References

[1] Hammad Ayyubi, Junzhang Liu, Ali Asgarov, Zaber Ibn Abdul Hakim, Najibul Haque Sarker, Zhecan Wang, Chia-Wei Tang, Hani Alomari, Md Atabuzzaman, Xudong Lin, et al. Enter: Event based interpretable reasoning for videoqa. arXiv preprint arXiv:2501.14194, 2025. 6 [2] Shiwen Cao, Zhaoxing Zhang, Junming Jiao, Juyi Qiao, Guowen Song, Rong Shen, and Xiangbing Meng. Masr: Self-reflective reasoning through multimodal hierarchical attention focusing for agent-based video understanding. arXiv preprint arXiv:2504.17213, 2025. 3 [3] Zhenfang Chen, Qinhong Zhou, Yikang Shen, Yining Hong, Zhiqing Sun, Dan Gutfreund, and Chuang Gan. Visual chain-of-thought prompting for knowledge-based visual reasoning. In Proceedings of the AAAI Conference on Artificial Intelligence, pages 1254–1262, 2024. 1 [4] Xiaoxue Cheng, Junyi Li, Wayne Xin Zhao, and Ji-Rong Wen. Chainlm: Empowering large language models with improved chain-of-thought prompting. In Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024), pages 2969–2983, 2024. 1 [5] Yue Fan, Xiaojian Ma, Rujie Wu, Yuntao Du, Jiaqi Li, Zhi Gao, and Qing Li. Videoagent: A memory-augmented multimodal agent for video understanding. In European Conference on Computer Vision, pages 75–92. Springer, 2024. 1, 2, 3 [6] Chaoyou Fu, Yuhan Dai, Yongdong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, et al. Video-mme: The first-ever comprehensive evaluation benchmark of multi-modal llms in video analysis. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 24108–24118, 2025. 5, 1 [7] Lishuai Gao, Yujie Zhong, Yingsen Zeng, Haoxian Tan, Dengjie Li, and Zheng Zhao. Linvt: Empower your image-level large language model to understand videos. arXiv preprint arXiv:2412.05185, 2024. 6 [8] Wenyi Hong, Weihan Wang, Qingsong Lv, Jiazheng Xu, Wenmeng Yu, Junhui Ji, Yan Wang, Zihan Wang, Yuxiao Dong, Ming Ding, et al. Cogagent: A visual language model for gui agents. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 14281-14290, 2024. 6 [9] Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, et al. Lora: Low-rank adaptation of large language models. ICLR, 1(2):3, 2022. 3 [10] Zeyi Huang, Yuyang Ji, Xiaofang Wang, Nikhil Mehta, Tong Xiao, Donghyun Lee, Sigmund Vanvalkenburgh, Shengxin Zha, Bolin Lai, Licheng Yu, et al. Building a mind palace: Structuring environment-grounded semantic graphs for effective long video analysis with llms. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 24169–24179, 2025. 2 [11] Aaron Hurst, Adam Lerer, Adam P Goucher, Adam Perelman, Aditya Ramesh, Aidan Clark, AJ Ostrow, Akila Welihindra, Alan Hayes, Alec Radford, et al. Gpt-4o system card. arXiv preprint arXiv:2410.21276, 2024. 6 [12] Wonkyun Kim, Changin Choi, Wonseok Lee, and Wonjong Rhee. An image grid can be worth a video: Zero-shot video question answering using a vlm. IEEE Access, 2024. 6 [13] Noriyuki Kugo, Xiang Li, Zixin Li, Ashish Gupta, Arpan-deep Khatua, Nidhish Jain, Chaitanya Patel, Yuta Kyuragi, Yasunori Ishii, Masamoto Tanabiki, et al. Videomultiagents: A multi-agent framework for video question answering. arXiv preprint arXiv:2504.20091, 2025. 3, 6, 7 [14] Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Peiyuan Zhang, Yanwei Li, Ziwei Liu, et al. Llava-onevision: Easy visual task transfer. arXiv preprint arXiv:2408.03326, 2024. 6 [15] Jiapeng Li, Ping Wei, Wenjuan Han, and Lifeng Fan. Intentqa: Context-aware video intent reasoning. In Proceedings of the IEEE/CVF international conference on computer vision, pages 11963–11974, 2023. 5 [16] Kunchang Li, Yali Wang, Yinan He, Yizhuo Li, Yi Wang, Yi Liu, Zun Wang, Jilan Xu, Guo Chen, Ping Luo, et al. Mvbench: A comprehensive multi-modal video understanding benchmark. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 22195-22206, 2024. 6 [17] Kailing Li, Qi'ao Xu, Tianwen Qian, Yuqian Fu, Yang Jiao, and Xiaoling Wang. Clivis: Unleashing cognitive map through linguistic-visual synergy for embodied visual reasoning, 2025. 1 [18] Ruotong Liao, Max Erler, Huiyu Wang, Guangyao Zhai, Gengyuan Zhang, Yunpu Ma, and Volker Tresp. Videoinsta: Zero-shot long video understanding via informative spatial-temporal reasoning with llms. In Findings of the Association for Computational Linguistics: EMNLP 2024, pages 6577-6602, 2024. 1, 2, 6 [19] Zengrong Lin, Zheng Wang, Tianwen Qian, Pan Mu, Sixian Chan, and Cong Bai. Neighborretr: Balancing hub centrality in cross-modal retrieval, 2025. 2 [20] Ye Liu, Kevin Qinghong Lin, Chang Wen Chen, and Mike Zheng Shou. Videomind: A chain-of-lora agent for long video reasoning. arXiv preprint arXiv:2503.13444, 2025. 3 [21] Yongdong Luo, Xiawu Zheng, Xiao Yang, Guilin Li, Haojia Lin, Jinfa Huang, Jiayi Ji, Fei Chao, Jiebo Luo, and Rongrong Ji. Video-rag: Visually-aligned retrieval-augmented long video comprehension. arXiv preprint arXiv:2411.13093, 2024. 3 [22] Karttikeya Mangalam, Raiymbek Akshulakov, and Jitendra Malik. Egoschema: A diagnostic benchmark for very long-form video language understanding. Advances in Neural Information Processing Systems, 36:46212–46244, 2023. 5 [23] Juhong Min, Shyamal Buch, Arsha Nagrani, Minsu Cho, and Cordelia Schmid. Morevqa: Exploring modular reasoning models for video question answering. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 13235-13245, 2024. 1, 3 [24] Tony Montes and Fernando Lozano. Viqagent: Zero-shot video question answering via agent with open-vocabulary grounding validation. arXiv preprint arXiv:2505.15928, 2025. 1, 2, 3 [25] Jongwoo Park, Kanchana Ranasinghe, Kumara Kahatapitiya, Wonjeong Ryu, Donghyun Kim, and Michael S Ryoo. Too many frames, not all useful: Efficient strategies for long-form video qa. In Workshop on Video-Language Models@NeurIPS 2024, 2024. 1, 2, 6 [26] Tingyu Qu, Mingxiao Li, Tinne Tuytelaars, and Marie-Francine Moens. Ts-llava: Constructing visual tokens through thumbnail-and-sampling for training-free video large language models. arXiv preprint arXiv:2411.11066, 2024. 6 [27] Chuyi Shang, Amos You, Sanjay Subramanian, Trevor Darrell, and Roei Herzig. Traveler: A modular multi-lmm agent framework for video question-answering. In Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, pages 9740–9766, 2024. 2, 3 [28] Yudi Shi, Shangzhe Di, Qirui Chen, and Weidi Xie. Enhancing video-llm reasoning via agent-of-thoughts distillation. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 8523–8533, 2025. 2 [29] Jiawei Wang, Liping Yuan, Yuchen Zhang, and Haomiao Sun. Tarsier: Recipes for training and evaluating large video description models, 2024. 6 [30] Xijun Wang, Junbang Liang, Chun-Kai Wang, Kenan Deng, Yu Lou, Ming C Lin, and Shan Yang. Vila: Efficient video-language alignment for video question answering. In European Conference on Computer Vision, pages 186–204. Springer, 2024. 6 [31] Xiaohan Wang, Yuhui Zhang, Orr Zohar, and Serena Yeung-Levy. Videoagent: Long-form video understanding with large language model as agent. In European Conference on Computer Vision, pages 58–76. Springer, 2024. 3, 5, 6, 7 [32] Ying Wang, Yanlai Yang, Mengye Ren, and et al. Lifelong-memory: Leveraging llms for answering queries in long-form egocentric videos. arXiv preprint arXiv:2312.05269, 2023. 6 [33] Yifei Wang, Zhenkai Li, Tianwen Qian, Huanran Zheng, Zheng Wang, Yuqian Fu, and Xiaoling Wang. Streameqa: Towards streaming video understanding for embodied scenarios, 2025. 1 [34] Zheng Wang, Kun Huang, Zengrong Lin, and Cong Bai. Event-driven hybrid and cross-stage guide for video corpus moment retrieval. In Proceedings of the 2025 International Conference on Multimedia Retrieval, page 1367–1376, New York, NY, USA, 2025. Association for Computing Machinery. 2 [35] Ziyang Wang, Shoubin Yu, Elias Stengel-Eskin, Jaehong Yoon, Feng Cheng, Gedas Bertasius, and Mohit Bansal. Videotree: Adaptive tree-based video representation for llm reasoning on long videos. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 3272-3283, 2025. 1, 2, 6, 7 [36] Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Fei Xia, Ed Chi, Quoc V Le, Denny Zhou, et al. Chain-of-thought prompting elicits reasoning in large language models. Advances in neural information processing systems, 35:24824–24837, 2022. 2 [37] Junbin Xiao, Xindi Shang, Angela Yao, and Tat-Seng Chua. Next-qa: Next phase of question-answering to explaining temporal actions. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 9777–9786, 2021. 5 [38] Zeyuan Yang, Delin Chen, Xueyang Yu, Maohao Shen, and Chuang Gan. Vca: Video curious agent for long video understanding. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 20168–20179, 2025. 1 [39] Shoubin Yu, Jaemin Cho, Prateek Yadav, and Mohit Bansal. Self-chained image-language model for video localization and question answering. Advances in Neural Information Processing Systems, 36, 2024. 6 [40] Ce Zhang, Taixi Lu, Md Mohaiminul Islam, Ziyang Wang, Shoubin Yu, Mohit Bansal, and Gedas Bertasius. A simple llm framework for long-range video question-answering. In Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, pages 21715–21737, 2024. 1, 2, 6 [41] Haoyu Zhang, Yuquan Xie, Yisen Feng, Zaijing Li, Meng Liu, and Liqiang Nie. Hcqa @ ego4d egoschema challenge 2024, 2024. 6 [42] Lu Zhang, Tiancheng Zhao, Heting Ying, Yibo Ma, and Kyusong Lee. Omagent: A multi-modal agent framework for complex video understanding with task divide-and-conquer. In Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, pages 10031–10045, 2024. 1, 3 [43] Yue Zhao, Ishan Misra, Philipp Krähenbühl, and Rohit Girdhar. Learning video representations from large language models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 6586-6597, 2023. 5 [44] Zhuo Zhi, Qiangqiang Wu, Wenbo Li, Yinchuan Li, Kun Shao, Kaiwen Zhou, et al. Videoagent2: Enhancing the llm-based agent system for long-form video understanding by uncertainty-aware cot. arXiv preprint arXiv:2504.04471, 2025. 3, 5, 6

# Think, Then Verify: A Hypothesis-Verification Multi-Agent Framework for Long Video Understanding

Supplementary Material

## A. Result on VideoMME-L

To further evaluate the generalization capability of our framework under broader video distributions and more diverse question types, we extend our experiments to VideoMME-L $[6]$ , a large-scale benchmark designed for general VideoQA. Compared with EgoSchema, IntentQA, and NextQA, VideoMME-L covers more open-domain content and varied reasoning scenarios, providing a more comprehensive evaluation setting. Table S1 reports results on VideoMME-L, where our method remains strong, outperforming the recent Video Curious Agent (VCA) in ICCV'25 [38]. Under the same LLM/caption backbone (Table S2), we consistently outperform the standard chain-of-thought reasoning and achieve the largest gains over prior approaches. In addition to accuracy, our framework demonstrates favorable efficiency across datasets. On NextQA, where the average video duration is 39.5s, our framework requires 74.48s per sample on average. On EgoSchema, with an average duration of 180s, the runtime is 123.67s. Notably, on the long-video benchmark VideoMME-L, which has an average duration of 2466.7s, our method only takes 181.82s per sample on average. These results indicate that our approach maintains stable and scalable computational cost even as video length increases substantially, highlighting its practicality for real-world long-form VideoQA scenarios.

## B. Results on Different Backbones

To better understand the contribution of our hypothesis-verification architecture independent of backbone strength, we conduct additional controlled experiments with different LLM and caption backbones. Since existing methods adopt a variety of backbone configurations, directly comparing overall performance may obscure the architectural contribution. Therefore, we explicitly disentangle backbone effects by evaluating different backbone combinations within a unified setting. In Table 1, 7 of the 9 baselines already use strong LLM backbones: 2 use GPT-4 and 5 use GPT-4o, while only TS-LLAVA and Tarsier do not. To further isolate the contribution of the hypothesis–verification design, Table S2 reports a fair backbone-controlled setting and also shows the baselines that do not perform hypothesis verification, but use standard chain-of-thought reasoning (CoT). Under identical backbone and captioner, our method achieves the best performance. Our framework remains consistently effective, indicating that our gains are not solely driven by using a stronger model. Table S1. Results on VideoMME-L, with VCA (ICCV'25).

<table><tr><td>LLM</td><td>Methods</td><td>Accuracy (%)</td></tr><tr><td rowspan="4">GPT-4o</td><td>CoT</td><td>46.7</td></tr><tr><td>VideoTree</td><td>54.2 (+7.5%)</td></tr><tr><td>VCA</td><td>56.3 (+9.6%)</td></tr><tr><td>Ours</td><td>60.6 (+13.9%)</td></tr></table>

Table S2. Extra EgoSchema results under different LLM/captioner.

<table><tr><td>LLM</td><td>Caption Model</td><td>Methods</td><td>Egoschema</td></tr><tr><td rowspan="3">Claude-3-Haiku</td><td>-</td><td>CoT</td><td>60.9</td></tr><tr><td>LaViLa</td><td>LifelongMemory</td><td>64.8 (+3.9%)</td></tr><tr><td>LaViLa</td><td>Ours</td><td>65.4 (+4.5%)</td></tr><tr><td rowspan="4">GPT-3.5</td><td>-</td><td>CoT</td><td>60.4</td></tr><tr><td>GPT-4o</td><td>LVNet</td><td>61.0 (+0.6%)</td></tr><tr><td>LaViLa</td><td>LifelongMemory</td><td>64.0 (+3.6%)</td></tr><tr><td>LaViLa</td><td>Ours</td><td>76.2 (+15.8%)</td></tr><tr><td rowspan="4">GPT-4o</td><td>-</td><td>CoT</td><td>66.0</td></tr><tr><td>GPT-4o</td><td>LVNet</td><td>68.2 (+2.2%)</td></tr><tr><td>GPT-4o</td><td>LifelongMemory</td><td>72.0 (+6.0%)</td></tr><tr><td>GPT-4o</td><td>Ours</td><td>81.0 (+15.0%)</td></tr></table>

## C. Details of prompt in VideoHV-Agent

We present all prompts used in the VideoHIV-Agent. First, frame-level information is integrated through Context Summarization. In the Hypothesis Generation stage, the agent observes the summarized video description and proposes a set of testable hypotheses for the candidate answers. In the Clue Generation stage, the agent evaluates the quality of these hypotheses and derives a concise clue that specifies what needs to be verified. In the Clue Verification stage, the agent grounds the clue in the video content and collects visual evidence to test it. When the verification result is inconclusive or lacks sufficient discriminative power, a hypothesis regeneration process is triggered. Specifically, Discriminability Enhancement addresses the problem of insufficient discrimination between hypotheses, while Specificity Enhancement makes the hypotheses more concrete and testable when verification fails. The final stage, Evidence Integration, integrates all verification results to infer the most plausible answer.

## Context Summarization

You are given some language descriptions of a first-person view video. The video is {length} seconds long. Each sentence describes a 1.0s clip. The descriptions are sequential and non-overlapping which cover the whole video exactly. Here are the descriptions: {interval text}. Please give me a {words} words summary. When doing summarization, remember that your summary will be used to answer this multiple choice question: {question}

## Hypothesis Generation

## [Instruction]

You are a reasoning planner. Given a video-related question and several answer options. Pay special attention to, if the option is clearly inappropriate for the context, do not generate a corresponding hypothesis. Rewrite remaining option into a testable hypothesis that can be verified from the video evidence.

## Each hypothesis must specify:

\- The key entities or objects involved, \- The main action or event, \- The temporal or causal relation among them.

## [Inputs]

Question: {question} Options: {options} Context summary: {video summary}

## [Output format]

Return option (It must be a complete option, not just numbers) and hypotheses.

## Clue Generation

## [Instruction]

You are a reasoning analyst. Given several rewritten hypotheses corresponding to different answer options of a video question, analyze how distinct they are in terms of testable evidence in the video. Your task has three parts:

## Compare Hypotheses:

Identify the core difference in entities, actions, events, causal/temporal relations, or visual evidence type (e.g., spatial layout, sequence of actions, emotional expression).

## Generate a Distinguishing Clue:

Produce a concise description of what kind of video evidence could distinguish between these hypotheses. For example: “Check whether the person hands the object before or after speaking,” or “Verify if the dog appears indoors or outdoors.”

## Assign a Distinction Score (0–1):

Give a numeric score representing how distinguishable the hypotheses are based on likely video evidence, and provide the reasons for the score: 0.0–0.3: Hypotheses are too similar or overlapping 0.4–0.6: Moderate distinction but may require nuanced understanding

## 0.7–1.0: Strongly distinct, clearly testable difference

If the distinction score < 0.5, subsequent hypotheses need to be regenerated. [Inputs] Question: {question} Hypotheses: {hypotheses} Context summary: {video summary}

## Clue Verification

## [Instruction]

You are a reasoning verifier. You will verify whether a distinguishing clue derived from multiple hypotheses can be supported or refuted by the provided video context information.

## Follow this reasoning plan:

## 1. Clue Understanding

Reinterpret the clue in plain terms: what needs to be verified? Identify what kind of evidence (objects, actions, relations, timing, spatial layout) would support or contradict it.

## 2. Contextual Search

Examine the given video summary, transcript, or extracted description. Find sentences, events, or visual cues that are relevant to the clue.

## 3. Reasoning Trace

Step by step, explain how the found evidence relates to the clue. Explicitly note whether the evidence supports or contradicts each hypothesis. Maintain logical transparency: show what was observed, what inference was drawn, and what conclusion followed.

## 4. Final Output

Summarize whether the clue was verified, partially verified, or not found. Provide a short reasoning trace and the relevant evidence snippet. Question: {question} Frame level caption: {frame caption}

## [Output format] "reasoning\_trace": "[

Step 1: Identify action/event ..., Step 2: Compare with clue condition ..., Step 3: Draw inference ... “verification\_result”: “verified / partially\_verified / not\_verified”, If you cannot verify clues well and which frames might be helpful for verification, describe what additional evidence is needed. Call only one tool at a time and frame\_range no more than 5 frames. If the verification result is not\_verified, it means the clue is not good and needs to be regenerated.

## Evidence Integration

## [Instruction]

You are an answer reasoning agent. Given a video question, and the verification results of the distinguishing clues, infer which option is best supported by the evidence. You must: 1. Integrate Verification Results 2. Resolve Conflicts If multiple hypotheses are partially verified, reason which one is more strongly aligned with the overall context and clues. If all clues are unverified, indicate uncertainty and suggest that additional evidence is needed. 3. Generate a Transparent Reasoning Chain Summarize what was tested, what was found, and how it leads to your conclusion. Avoid just “guessing.” Show cause-effect reasoning. 4. Output a Final Answer Specify the chosen option (0/1/2/...) and briefly justify it based on evidence. 5. Note that you should only refer to the Verification Results, not accept them wholesale. [Inputs] Question: {question} Option: {options} Clue Verification Results: {verification\_outputs} Context summary: {video summary}

## [Output format] “explanation”: “Give a concise, human-readable rationale connecting evidence to conclusion.”

## Discriminability Enhancement

## [Instruction]

You are a reasoning planner for video question answering. The previous round of hypotheses had low distinction, meaning the hypotheses were too similar or not easily distinguishable based on video evidence. Your task is to regenerate a new set of hypotheses—each still grounded in its respective option, but now rewritten to maximize their semantic and evidential differences so that they can be clearly tested and compared from the video. Follow these reasoning steps:

## 1. Analyze Distinction Feedback

Identify why the distinction score was low (e.g., overlapping actions, vague entities, lack of temporal or causal contrast). Determine what types of features (action, timing, spatial layout, emotion, interaction) can be emphasized to make them more distinct.

## 2. Regenerate Option-based Hypotheses

Keep each hypothesis aligned with its original option's meaning. Rewrite it to highlight unique, observable, and discriminative aspects of the event. Ensure that each hypothesis involves different entities, actions, outcomes, or temporal relations whenever possible.

## [Inputs]

Question: {question} Options: {option} Previous hypotheses: {previous\_hypotheses} Verification feedback: {verification\_feedback} Context summary: {video summary} [Output format]  
Return option (It must be a complete option, not just numbers) and hypothesis.

## Specificity Enhancement

## [Instruction]

You are a reasoning planner improving video-based hypotheses for a multiple-choice question. Each hypothesis must correspond directly to one answer option. The previous verification phase failed to confirm the clues, so you need to regenerate hypotheses that are: Still faithful to their respective answer options, More concretely testable from the video evidence, Better aligned with the available context.

## Follow these reasoning steps:

## 1. Analyze Verification Feedback

Identify why the previous verification failed (e.g., missing actions, unclear subject, no visible timing, or too abstract). Determine what type of visual or contextual evidence is available or missing.

## 2. Regenerate Option-based Hypotheses

For each option, rewrite its hypothesis to make it more specific, testable, and observable within the context. Preserve each option's core meaning (do not alter its logical claim). Avoid unverifiable statements (e.g., emotions, intentions, unseen causes). If an option is clearly impossible to verify from context, note that no valid hypothesis can be formed. [Inputs] Question: {question} Options: {option} Previous hypotheses: {previous\_hypotheses} Verification feedback: {verification\_feedback} Context summary: {video summary}

## [Output format]

Return option (It must be a complete option, not just numbers) and hypothesis.