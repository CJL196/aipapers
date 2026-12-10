# VIDEOSEARCH-R1: Iterative Video Retrieval and Reasoning via Soft Query Refinement

Seohyun Lee $^{1*}$ , Seoung Choi $^{1*}$ , Dohwan Ko $^{2*}$ , Jongha Kim $^{2}$ , and Hyunwoo J. Kim $^{1\dagger}$ $^{1}$ KAIST, Daejeon, Republic of Korea
{seohyunlee, choisw0823, hyunwoojkim}@kaist.ac.kr $^{2}$ Korea University, Seoul, Republic of Korea
{ikodoh, jonghakim}@korea.ac.kr

Abstract. As video corpora continue to expand in both scale and task complexity, there is increasing demand for approaches that retrieve relevant videos from large-scale corpora (inter-video reasoning) and subsequently perform fine-grained, query-conditioned tasks (intra-video reasoning) within the retrieved content, such as temporal grounding. However, existing approaches typically treat retrieval as a preprocessing step, and consequently, when the initial retrieval fails, there is no mechanism to refine the search, leading to the failure of subsequent fine-grained intra-video reasoning. Moreover, while recent agentic frameworks have advanced video understanding, they typically assume that the query-relevant video is already given, focusing exclusively on intra-video reasoning tasks. To address these limitations, we propose VIDEOSEARCH-R1, an agentic framework for iterative video retrieval and reasoning through multi-turn interaction with a video search engine. Specifically, we introduce Soft Query Refinement (SQR) to refine search query tokens in a continuous latent space rather than rewriting queries in the discrete text space, enabling more efficient and fine-grained adjustments. SQR and its reasoning process are trained using Group Relative Policy Optimization (GRPO), guided by task-level reward signals derived from retrieval and downstream tasks. Building upon this, VIDEOSEARCH-R1 achieves state-of-the-art performance across three datasets on Video Corpus Moment Retrieval (VCMR), iteratively retrieving videos from large-scale corpora, refining search queries, and performing precise query-conditioned temporal grounding within the retrieved content. Our analyses show that SQR effectively refines the original query, requiring significantly fewer generated tokens than explicit text-level query refinement. Code and model checkpoints are publicly available at mlvlab.github.io/VideoSearch-R1. Keywords: Reinforcement Learning · Agentic AI · Video Retrieval

## 1 Introduction

With the rapid growth of large-scale video corpora, recent studies have focused on efficiently and accurately retrieving relevant videos given a user query $[8,14,$

![](images/1.jpg)  
Fig. 1: An illustrative example of VIDEOSEARCH-R1. As an agentic AI system, VIDEOSEARCH-R1 enables multi-turn interaction through iterative video retrieval and reasoning, leveraging an external video search engine. This pipeline unifies corpus-level inter-video reasoning (e.g., video retrieval) with intra-video reasoning (e.g., temporal grounding) grounded in the retrieved video.

15,19–22,41,43]. Although these approaches achieve strong performance on standard video-level retrieval benchmarks through inter-video reasoning, identifying the correct video alone is insufficient for real-world applications. In practice, users require not only coarse inter-video reasoning but also query-specific intra-video reasoning within the retrieved video. For example, beyond identifying a relevant video, a system may need to conduct fine-grained reasoning, such as localizing the exact timestamp of a described event, extracting temporally grounded evidence, or performing question answering over the retrieved video.

However, existing pipelines $[10, 47, 48]$ treat inter-video retrieval as a preprocessing stage prior to intra-video reasoning: inter-video retrieval models $[8, 14, 15, 19–22, 41, 43]$ optimize for coarse-grained relevance over a video corpus, whereas intra-video reasoning modules $[3, 5, 11, 35, 44, 45]$ operate independently within individual videos. Consequently, such pipelines are limited by their decoupled architecture, where failures in inter-video retrieval propagate to subsequent intra-video reasoning. These limitations motivate an iterative video retrieval-and-reasoning framework within an agentic AI system, where retrieval and reasoning are tightly integrated through an interactive loop. Rather than treating inter-video retrieval as a one-shot preprocessing step, the system autonomously retrieves relevant videos, dynamically refines search queries, and performs query-conditioned intra-video reasoning over the retrieved content. As in Fig. 1, this framework enables holistic inter-video reasoning across large-scale video corpora as well as fine-grained intra-video reasoning through multi-turn interaction.

Such agentic paradigms have recently shown strong potential in natural language processing through Retrieval-Augmented Generation (RAG), where search engines are treated as external tools $[1, 13, 16]$ . For example, Search-R1 $[13]$ introduces a reinforcement learning (RL)-based framework that enables Large Language Models (LLMs) to generate search queries and iteratively refine both queries and reasoning to provide a final answer. Inspired by these advances, similar efforts have emerged in video understanding, integrating search mechanisms with a core Vision-Language Model (VLM) [23, 29, 41]. In particular, video agentic frameworks incorporate external tools, such as object trackers, OCR models, temporal localizers, and video captioners, to facilitate long-form video understanding, where models often struggle to identify salient visual cues among extensive visual tokens. However, unlike text-based agentic systems that explicitly retrieve external knowledge, most existing video agentic frameworks implicitly assume that the query-relevant video is already known, i.e., bypassing the video retrieval stage. While effective under this assumption, such designs become suboptimal when users expect the system to dynamically identify and retrieve relevant videos from large-scale corpora prior to intra-video reasoning.

To this end, we propose VIDEOSEARCH-R1, an agentic framework that integrates a video search engine to perform iterative video retrieval and reasoning through multi-turn interaction. The framework iteratively retrieves candidate videos, verifies query-video matching, refines search queries, and performs intra-video reasoning. For query refinement, instead of explicit text-level query refinement (i.e., hard query refinement), we introduce Soft Query Refinement (SQR), which generates query representations in the continuous latent space, enabling more efficient and fine-grained refinement. The soft query is appended to the original query to guide subsequent retrieval and is jointly optimized with the reasoning process via Group Relative Policy Optimization (GRPO) [30] to maximize task-level rewards. We train and evaluate VIDEOSEARCH-R1 on the Video Corpus Moment Retrieval (VCMR) [4] task, which requires the model to first retrieve the relevant video from a corpus given a textual query, and subsequently perform temporal grounding to predict the timestamp within the retrieved video that best corresponds to the query. VIDEOSEARCH-R1 achieves state-of-the-art performance across three VCMR benchmarks, ActivityNet-FIG, Charades-FIG, and DiDeMo-FIG, on both inter-video retrieval and intra-video temporal grounding. Our in-depth analysis shows that the proposed SQR effectively refines the original query to improve retrieval performance while requiring substantially fewer generated tokens than hard query refinement. To summarize, our contributions are threefold: We propose VIDEOSEARCH-R1, an agentic framework for iterative video retrieval and reasoning. It iteratively retrieves candidate videos via a video search engine, verifies query-video matching, refines search queries, and performs intra-video reasoning through multi-turn interaction. \- We introduce Soft Query Refinement (SQR), which generates soft query tokens in a continuous latent space for fine-grained refinement, while requiring fewer generated tokens than hard query refinement. By jointly optimizing inter-video retrieval and intra-video reasoning within VIDEOSEARCH-R1, it achieves state-of-the-art performance on three VCMR benchmarks in both video retrieval and temporal grounding.

## 2 Related Works

Video retrieval and reranking. Video retrieval $[8, 14, 15, 19–22, 41, 43]$ is a multi-modal task that retrieves the most relevant video given a text query. Early approaches $[8,21,22,41,43]$ commonly build upon CLIP $[28]$ by encoding videos and texts with separate encoders and ranking candidates via cosine similarity in a shared embedding space. While efficient, this dual-encoder paradigm primarily captures coarse-grained alignment due to the lack of cross-modal interaction. To address this limitation, recent methods leverage VLMs $[14,15,20,36,39]$ to model fine-grained cross-modal interactions and improve retrieval performance by reranking a fixed top-K set of candidate videos for each query.

Multi-turn reasoning of agentic AI. The multi-turn reasoning paradigm in agentic AI has recently attracted attention as an effective strategy for tackling complex analytical problems $[12,31,37,46]$ . In this setting, intermediate actions, such as tool invocation or document retrieval, are dynamically determined to progressively refine the solution. This framework has also demonstrated promise in video understanding, where multi-turn reasoning facilitates the interpretation of intricate temporal dependencies and long-range events $[23,24,40]$ . Furthermore, recent works adopt RL methods, including GRPO $[30]$ , to enable optimization of reasoning trajectories and better align intermediate decisions with downstream objectives $[13,26,27,38,49,50]$ . In this work, we introduce VIDEOSEARCH-R1, which iteratively retrieves relevant videos, refines the query, verifies query-video alignment, and performs intra-video reasoning through multi-turn interactions. Soft reasoning in LLMs. Recent studies explore soft reasoning to reduce the overhead of explicit text-level chain-of-thought by updating continuous latent states to encode intermediate computations while minimizing long-form text generation $[9,17,32–34,42]$ . For instance, Coconut $[9]$ leverages the final hidden state of an LLM as a compact representation of the reasoning state. Building upon this line of work, we extend the concept of soft reasoning to query refinement for enhanced video retrieval, and propose soft query refinement (SQR).

## 3 Method

We propose a video agentic model, VIDEOSEARCH-R1, an iterative video retrieval-and-reasoning framework that autonomously retrieves videos, verifies query-video matching, refines search queries, and performs intra-video reasoning. We also introduce Soft Query Refinement (SQR), which produces query representations directly in the continuous latent space, enabling efficient and fine-grained adjustments. We first provide an overview of VIDEOSEARCH-R1, followed by a detailed description of its training and inference procedures.

## 3.1 VIDEOSEARCH-R1 with Soft Query Refinement

Given a user query, VIDEOSEARCH-R1 iteratively retrieves candidate videos through external search engine calls and verifies their relevance to the query. Let $t \geq 1$ denote the current turn of the iterative video retrieval-and-reasoning loop, initialized with the original user query $q_{1}$ . At turn t, VIDEOSEARCH-R1 invokes a video search engine R, a cross-modal dense embedding retriever (Qwen3-VL-Embedding-2B [18]), using the query $q_{t}$ . The search engine returns the top-1 candidate video $v_{t}$ from the video corpus V based on global similarity as:

![](images/2.jpg)  
Fig. 2: Comparison between hard query refinement and our Soft Query Refinement (SQR). SQR generates soft query tokens to perform fine-grained adjustments to the original query representation. In SQR, the soft query tokens are trained using the InfoNCE objective $L_{ret}$ , which provides richer discriminative supervision than the standard next-token prediction used in hard query refinement.

$$
v _ {t} = \mathcal {R} (q _ {t}) = \underset {v \in \mathcal {V}} {\arg \max} f (q _ {t}) ^ {\top} f (v),\tag{1}
$$

where f represents the encoder of the video search engine R. However, video-level retrieval does not guarantee fine-grained semantic alignment with the query. To refine retrieval at turn t through iterative video retrieval and reasoning, VIDEOSEARCH-R1 performs a verification step with the reasoning process. Given the current query $q_{t}$ and the retrieved video $v_{t}$ , the model evaluates whether the video content satisfies the intended temporal semantics. It then generates a matching indicator $y_{t}^{ret} \in \{'match', 'not match'\}$ , representing whether $v_{t}$ aligns with $q_{t}$ , along with the corresponding intermediate reasoning trace $r_{t}$ .

If the retrieved result is deemed a mismatch (i.e., $y_{t}^{ret} = 'not match'$ ), the model performs SQR, which autoregressively generates a fixed number of soft query tokens $q_{t}^{soft} \in R^{N \times D}$ as continuous latent embeddings, where N is the number of soft query tokens and D is the hidden dimension. Specifically, during autoregressive decoding, the hidden state corresponding to the previously generated token is projected through a linear layer and used directly as the input embedding for the next token. After generating N soft query tokens $q_{t}^{soft}$ , we append them to the original query $q_{1}$ to form the refined query for the next turn, defined as $q_{t+1} = [q_{1} \| q_{t}^{soft}]$ . This refined query is then used to re-invoke the search engine. As in Fig. 2, unlike hard query refinement based on explicit text-level rewriting (Fig. 2a), SQR enables more fine-grained adjustments to the query representation while requiring fewer generated tokens (Fig. 2b). This iterative retrieval and reasoning continues until the k-th turn, where either a valid match is identified or a predefined maximum number of turns T is reached. When a valid match is identified (i.e., $y_{t}^{ret} = 'match'$ ), the model proceeds to intra-video reasoning to predict the precise temporal boundaries $y^{time}$ (i.e., start and end timestamps) of the query-relevant segment within the retrieved video. If no valid match is found within the allowed iterations, the episode is treated as a failure case. The overall framework is illustrated in Fig. 3, and the template for each interaction turn is presented in Tab. 1.

![](images/3.jpg)  
Fig. 3: Iterative video retrieval and reasoning of VIDEOSEARCH-R1. Given an initial query $q_{1}$ , VIDEOSEARCH-R1 retrieves the top-1 video from a corpus via a video search engine and performs verification, producing a reasoning trace $r_t$ and a matching decision $y_{t}^{\mathrm{ret}}$ . If $y_{t}^{\mathrm{ret}} = \text{not match}'$ , the model performs SQR by generating soft query tokens $q_{t}^{\mathrm{soft}} \in \mathbb{R}^{N \times D}$ to construct a refined query $q_{t+1} = [q_1 \| q_t^{\mathrm{soft}}]$ . If matched, the model conducts temporal grounding to predict the start and end timestamps $y^{\mathrm{time}}$ .

## 3.2 Training Procedure

To optimize the iterative video retrieval-and-reasoning framework, we adopt a standard two-stage training pipeline widely used in video reasoning models $[6,7,49]$ . In the first stage, we perform Supervised Fine-Tuning (SFT) to initialize VIDEOSearch-R1 with a structured reasoning template and encourage the generation of meaningful soft query tokens to improve video retrieval. The second stage applies RL-based policy optimization via GRPO $[30]$ , enabling the model to explore diverse reasoning trajectories and reinforce high-reward behaviors, thereby enhancing both inter-video retrieval accuracy and intra-video reasoning quality. We instantiate this training paradigm on the Video Corpus Moment Retrieval (VCMR) task, which naturally aligns with our unified objective: given a textual query, the model must first retrieve the relevant video from a large-scale corpus and subsequently predict the precise temporal boundaries within the retrieved video that best correspond to the query. Stage 1: SFT cold start. In the SFT stage, we initialize VIDEOSEARCH-R1 with Qwen3-VL-2B-Instruct [2] and train it to follow a structured reasoning pattern while developing soft query generation capabilities within the iterative video retrieval-and-reasoning pipeline. Specifically, we supervise a reasoning trace r and two output variables, $y^{ret}$ and $y^{time}$ , corresponding to query-video matching verification and precise timestamp prediction, respectively. The reasoning trace and output variables are optimized using the following objectives:

$$
\mathcal {L} _ {\mathrm{verif}} = - \log P (r, y ^ {\mathrm{ret}} | q, v), \mathcal {L} _ {\mathrm{time}} = - \log P (y ^ {\mathrm{time}} | q, v, r, y ^ {\mathrm{ret}}).\tag{2}
$$

To obtain high-quality Chain-of-Thoughts (CoT) annotations of the reasoning trace r, we leverage a powerful VLM, Qwen3-VL-30B-A3B-Thinking [2]. We

Table 1: Template of a single turn within the multi-turn interaction of VIDEOSEARCH-R1. This process iterates until either the maximum number of turns is reached or the model verifies that the retrieved video matches the query.

System prompt: You are a video retrieval assistant. Your task is to analyze a retrieved video against the user query. Inside <think>...</think>, perform a step by step comparison between the query requirements and the visible evidence in the video. Identify whether a scene corresponding to the query appears in the video and determine the exact time span where it occurs. If a scene corresponding to the query appears in the video, output strictly in the following format: <think>...</think><answer>matched</answer> <start>...</start> <end>...</end><REFINE>. Even if matched, you must still append the special token(s). <REFINE> at the very end to allow further latent refinement. If no scene corresponding to the query appears in the video, output strictly: <answer>not matched</answer><REFINE>. In this case, the special token(s) are required to initiate a latent query update. You must always append the special token(s) <REFINE> at the very end of the output. Do not invent details beyond what is visible. Be concise inside <think>...</think>. Do not output anything outside the specified tags.

```txt
User: [user query], [retrieved video]

Assistant (match): <think>...</think><answer>matched</answer>
<start>...</start><end>...</end><REFINE>

Assistant (mismatch): <think>...</think><answer>not matched</answer>
<REFINE>
```

sample 2K query-video pairs from the VCMR dataset, consisting of 1K matching cases (where the search engine retrieves the correct video) and 1K negative cases (where retrieval fails). For positive (matching) query-video pairs, the model is trained to generate both an explanation of the semantic alignment between the query and the retrieved video, $L_{verif}$ , and a justification for the ground-truth temporal boundaries, $L_{time}$ . For negative pairs, supervision is applied only to $L_{verif}$ , encouraging the model to explain the semantic mismatch between the query and the video. Subsequently, the model is encouraged to refine the query via soft query generation and re-invoke the search engine in the next turn. While CoT traces can be directly annotated from ground-truth query-video pairs, soft query tokens lack explicit supervision. To address this, we optimize soft queries using a contrastive objective based on InfoNCE [25] as in Fig. 2b. Concretely, after the model autoregressively generates $N$ soft query tokens $q^{\mathrm{soft}}$ , these tokens are appended to the original query and optimized to maximize similarity with the ground-truth video $v$ while minimizing similarity with negative videos $\mathcal{V}^{\mathrm{neg}}$ in the search engine's embedding space, formulated as:

$$
\mathcal {L} _ {\mathrm{ret}} = - \log \left(\frac {\exp \Big (f \big ([ q _ {1} \| q ^ {\mathrm{soft}} ] \big) ^ {\top} f (v) \Big)}{\exp \big (f ([ q _ {1} \| q ^ {\mathrm{soft}} ]) ^ {\top} f (v) \big) + \sum_ {v ^ {-} \in \mathcal {V} ^ {\mathrm{neg}}} \exp \big (f ([ q _ {1} \| q ^ {\mathrm{soft}} ]) ^ {\top} f (v ^ {-}) \big)}\right)\tag{3}
$$

By explicitly incorporating negative video information through Eq. (3), this contrastive objective provides richer and more discriminative supervision for SQR than conventional next-token prediction used to train hard query refinement. As a result, the overall SFT objective is defined as:

$$
\mathcal {L} _ {\mathrm{SFT}} = \mathcal {L} _ {\mathrm{verif}} + \mathcal {L} _ {\mathrm{ret}} + \mathbb {1} _ {y ^ {\mathrm{ret}} = \text { `match`}} (\mathcal {L} _ {\mathrm{time}}).\tag{4}
$$

Stage 2: Training via GRPO. Once the model acquires structured reasoning patterns and soft query generation capabilities, we proceed to the second stage to optimize the model using GRPO. While SFT provides a stable initialization, it does not explicitly optimize the interaction between retrieval and reasoning. We therefore employ RL to explore improved reasoning trajectories and more effective query refinement strategies. To align policy optimization with the objectives of the interleaved framework, we design four complementary reward signals: format, verification, retrieval, and temporal grounding.

The format reward $R^{format}$ encourages the model to follow predefined reasoning and soft query structures, enforcing compliance with the template in Tab. 1, which reflects the iterative video retrieval and reasoning process. A reward of 1 is assigned if the model output strictly follows the required format, e.g., the reasoning process enclosed in <think>...</think>, the matching result in <answer>...</answer>, and the predicted timestamps in <start>...</start> and <end>...</end>, and 0 otherwise. The verification reward $R^{verif}$ supervises the query-video matching verification. A reward of 1 is assigned if the model correctly determines whether the video matches the query, and a reward of 0 is assigned otherwise. To supervise the soft query tokens during RL, we reuse the retrieval objective $L_{ret}$ from the SFT stage and define the corresponding reward as $R^{ret} = \exp(-L_{\text{ret}})$ , encouraging improved retrieval performance. Finally, the temporal grounding reward $R^{time}$ promotes accurate moment localization within the retrieved content by directly calculating the IoU between the predicted and ground-truth timestamps, reinforcing intra-video reasoning quality. Overall, the final reward for the i-th sample is defined as:

$$
R _ {i} = R _ {i} ^ {\mathrm{format}} + R _ {i} ^ {\mathrm{verif}} + R _ {i} ^ {\mathrm{ret}} + \mathbb {1} _ {y ^ {\mathrm{ret}} = \mathrm{match}}, (R _ {i} ^ {\mathrm{time}}).\tag{5}
$$

The advantage $A_{i}$ is then computed by normalizing rewards within each group:

$$
A _ {i} = \frac {R _ {i} - \mathrm{mean} (\{R _ {j} \})}{\mathrm{std} (\{R _ {j} \})}.\tag{6}
$$

We adopt GRPO as the RL algorithm to train VIDEOSEARCH-R1, propagating reward signals across both inter-video retrieval and intra-video reasoning, resulting in a holistic optimization of iterative video retrieval and reasoning.

## 3.3 Inference via Multi-Turn Interaction

VIDEOSEARCH-R1 performs multi-turn interaction through iterative video retrieval and reasoning, consisting of external video search, retrieved video verification, soft query refinement, and temporal grounding within the selected video. At each turn, the model first assesses the semantic alignment between the current query and the retrieved video, given the original query. If a mismatch is identified, it generates N soft query tokens, and these tokens are appended to the original query embedding sequence and fed into the video search engine R. The search engine then re-ranks candidate videos conditioned on the refined query and returns the top-1 video. The newly retrieved video is incorporated into the context for the subsequent verification step. This multi-turn process continues until either the model verifies a correct match and produces a final temporal grounding prediction or the maximum number of retrieval turns T is reached, in which case the episode is considered a failure.

## 4 Experiments

Benchmarks and datasets. To evaluate the joint inter-video retrieval and intra-video reasoning capabilities of VIDEOSEARCH-R1, we adopt the recently introduced Video Corpus Moment Retrieval (VCMR) task [4], a challenging benchmark for corpus-level temporal grounding. VCMR requires the model to first retrieve the video relevant to a given textual query from the corpus (video retrieval) and then localize the precise start and end timestamps of the query within the retrieved video (temporal grounding). We conduct experiments on three VCMR benchmarks: ActivityNet-FIG, DiDeMo-FIG, and Charades-FIG. Evaluation metrics. We report performance on VCMR and its subtask, video retrieval (VR). For VR, we adopt Recall@K (R@K) with $K \in \{1, 5, 10, 100\}$ . For VCMR, we evaluate end-to-end performance using R@K under different temporal overlap thresholds, specifically IoU $\in \{0.3, 0.5, 0.7\}$ (denoted as IoU/R@1). A prediction is considered correct if the model identifies the ground-truth video and the IoU between the predicted and ground-truth temporal spans exceeds the specified threshold. Failure to retrieve the correct video yields a zero score for the VCMR metric. We additionally evaluate verification (VER) performance by measuring the accuracy of predicting ‘match’ or ‘not match’.

Implementation details. We employ Qwen3-VL-Embedding-2B [18] as the video search engine, which retrieves the top-1 video given a textual query from a large-scale video corpus. VIDEOSEARCH-R1 is fine-tuned based on Qwen3-VL-2B-Instruct [2]. During training, the total number of visual tokens is set to 4,096 by sampling videos at 1 FPS with up to 64 frames. We use N = 8 soft query tokens. In Stage 1 (SFT), we fine-tune the model for 2K steps over 2K samples per dataset using AdamW with a learning rate of 2e-5. In Stage 2 (RL), we initialize from the SFT checkpoint and optimize with AdamW using a learning rate of 5e-7, weight decay of 0.01, and a maximum gradient norm of 1.0. We set the KL coefficient to $\beta = 0.01$ , the rollout size to G = 8, and the decoding temperature to 1.0. We set the maximum number of inference turns to T = 2. Baselines. To ensure a fair comparison, we introduce two baselines built upon the same backbone VLM, Qwen3-VL-2B-Instruct [2], with an identical number of parameters. The first baseline uses the zero-shot (ZS) model, while the second is fine-tuned (FT) on the same training dataset as VIDEOSEARCH-R1. The finetuned baseline is trained to directly predict whether a retrieved video matches the query and to estimate its temporal boundaries, but it does not generate soft query tokens for refinement. We also apply the same multi-turn inference procedure as in VIDEOSEARCH-R1. Specifically, if the model determines that the top-1 retrieved video does not match the query, it sequentially evaluates the top-2, top-3, and subsequent candidates returned by the search engine.

Table 2: Results on VCMR, VER, and VR.

<table><tr><td rowspan="2">Dataset</td><td rowspan="2">Method</td><td colspan="3">VCMR</td><td>VER</td><td colspan="4">VR</td></tr><tr><td>0.3/R@1</td><td>0.5/R@1</td><td>0.7/R@1</td><td>Acc</td><td>R@1</td><td>R@5</td><td>R@10</td><td>R@100</td></tr><tr><td rowspan="4">Charades-FIG</td><td>CONQUER [10]</td><td>-</td><td>1.2</td><td>0.7</td><td>-</td><td>2.8</td><td>9.0</td><td>14.1</td><td>51.7</td></tr><tr><td>SQuiDNet [47]</td><td>-</td><td>2.6</td><td>0.9</td><td>-</td><td>11.7</td><td>33.9</td><td>44.0</td><td>51.7</td></tr><tr><td>Qwen3-VL-2B (ZS)</td><td>12.2</td><td>7.2</td><td>2.9</td><td>30.0</td><td rowspan="2">21.6</td><td rowspan="2">41.8</td><td rowspan="2">51.5</td><td rowspan="2">84.2</td></tr><tr><td>Qwen3-VL-2B (FT)</td><td>12.9</td><td>10.4</td><td>7.2</td><td>74.7</td></tr><tr><td></td><td>VIDEOSEARCH-R1</td><td>16.5</td><td>13.4</td><td>8.2</td><td>75.7</td><td>24.6</td><td>42.9</td><td>52.2</td><td>84.7</td></tr><tr><td rowspan="4">DiDeMo-FIG</td><td>CONQUER [10]</td><td>-</td><td>5.5</td><td>3.7</td><td>-</td><td>14.8</td><td>40.4</td><td>54.0</td><td>91.5</td></tr><tr><td>SQuiDNet [47]</td><td>-</td><td>2.9</td><td>0.5</td><td>-</td><td>16.9</td><td>44.6</td><td>59.3</td><td>91.5</td></tr><tr><td>Qwen3-VL-2B (ZS)</td><td>22.0</td><td>10.6</td><td>4.0</td><td>62.8</td><td rowspan="2">54.8</td><td rowspan="2">79.3</td><td rowspan="2">85.6</td><td rowspan="2">97.0</td></tr><tr><td>Qwen3-VL-2B (FT)</td><td>23.6</td><td>22.1</td><td>16.7</td><td>73.1</td></tr><tr><td></td><td>VIDEOSEARCH-R1</td><td>33.3</td><td>30.2</td><td>19.7</td><td>74.6</td><td>59.0</td><td>82.0</td><td>87.8</td><td>97.5</td></tr><tr><td rowspan="4">ActivityNet-FIG</td><td>CONQUER [10]</td><td>-</td><td>3.0</td><td>1.6</td><td>-</td><td>13.5</td><td>36.4</td><td>50.0</td><td>89.3</td></tr><tr><td>SQuiDNet [47]</td><td>-</td><td>4.7</td><td>2.1</td><td>-</td><td>32.6</td><td>79.9</td><td>87.9</td><td>89.3</td></tr><tr><td>Qwen3-VL-2B (ZS)</td><td>17.2</td><td>10.1</td><td>5.8</td><td>63.0</td><td rowspan="2">55.1</td><td rowspan="2">78.8</td><td rowspan="2">86.7</td><td rowspan="2">98.1</td></tr><tr><td>Qwen3-VL-2B (FT)</td><td>29.1</td><td>19.2</td><td>11.4</td><td>83.1</td></tr><tr><td></td><td>VIDEOSEARCH-R1</td><td>33.8</td><td>22.3</td><td>12.3</td><td>83.3</td><td>61.1</td><td>81.7</td><td>88.5</td><td>98.4</td></tr></table>

## 4.1 Main Results

In Tab. 2, we evaluate VIDEOSEARCH-R1 on Charades-FIG, DiDeMo-FIG, and ActivityNet-FIG. Qwen3-VL-2B (ZS) and Qwen3-VL-2B (FT) achieve identical video retrieval (VR) results, as neither baseline updates the query representation during multi-turn inference. In contrast, VIDEOSEARCH-R1 iteratively refines the query representation via SQR, resulting in substantial improvements in VR despite using the same search engine. For example, on ActivityNet-FIG, R@1 improves by 6.0, underscoring the importance of iterative query refinement for accurate retrieval in multi-turn interaction. Furthermore, VIDEOSEARCH-R1 substantially outperforms both zero-shot and fine-tuned baselines in verification accuracy (VER) and temporal grounding for VCMR. Notably, VIDEOSEARCH-R1 improves 0.3/R@1 by 9.7 on DiDeMo-FIG compared to Qwen3-VL-2B (FT). These results demonstrate the effectiveness of jointly optimizing retrieval and reasoning within an agentic framework through RL-based policy learning.

## 4.2 Ablation Studies

Effect of training stages. In Tab. 3, compared to the zero-shot model, the SFT cold start (Stage 1) establishes a strong foundation by enforcing the prescribed reasoning template and equipping the model with basic SQR capabilities, resulting in substantial improvements in R@1 for VR. However, the gains in temporal grounding on VCMR remain marginal. In contrast, Stage 2 (SFT + RL) yields pronounced improvements after applying GRPO. This discrepancy suggests that while SFT primarily enhances structural reasoning patterns, it is less effective at improving genuine temporal reasoning, which is further strengthened through subsequent RL training.

Table 3: Ablation studies of training stages on DiDeMo-FIG.

<table><tr><td rowspan="2">Method</td><td colspan="3">VCMR</td><td>VER</td><td colspan="4">VR</td></tr><tr><td>0.3/R@1</td><td>0.5/R@1</td><td>0.7/R@1</td><td>Acc</td><td>R@1</td><td>R@5</td><td>R@10</td><td>R@100</td></tr><tr><td>Qwen3-VL-2B (ZS)</td><td>22.0</td><td>10.6</td><td>4.0</td><td>62.8</td><td>54.8</td><td>79.3</td><td>85.6</td><td>97.0</td></tr><tr><td>VIDEOSEARCH-R1 (Stage1)</td><td>20.4</td><td>18.7</td><td>14.0</td><td>66.0</td><td>57.4</td><td>80.6</td><td>86.8</td><td>97.3</td></tr><tr><td>VIDEOSEARCH-R1 (Stage1 + Stage2)</td><td>33.3</td><td>30.2</td><td>19.7</td><td>74.6</td><td>59.0</td><td>82.0</td><td>87.8</td><td>97.5</td></tr></table>

Table 4: Ablation studies of reward design on DiDeMo-FIG.

<table><tr><td rowspan="2">Stage</td><td colspan="3">Rewards</td><td colspan="3">VCMR</td><td>VER</td><td colspan="4">VR</td></tr><tr><td> $R^{\text{ret}}$ </td><td> $R^{\text{verif}}$ </td><td> $R^{\text{time}}$ </td><td>0.3/R@1</td><td>0.5/R@1</td><td>0.7/R@1</td><td>Acc</td><td>R@1</td><td>R@5</td><td>R@10</td><td>R@100</td></tr><tr><td>Stage 1</td><td></td><td></td><td></td><td>20.4</td><td>18.7</td><td>14.0</td><td>66.0</td><td>57.4</td><td>80.6</td><td>86.8</td><td>97.3</td></tr><tr><td>Stage 1 + Stage 2</td><td>✓</td><td></td><td></td><td>18.6</td><td>17.3</td><td>13.0</td><td>65.0</td><td>58.0</td><td>81.4</td><td>87.4</td><td>97.5</td></tr><tr><td>Stage 1 + Stage 2</td><td>✓</td><td>✓</td><td></td><td>19.3</td><td>17.3</td><td>13.3</td><td>75.0</td><td>59.7</td><td>82.6</td><td>88.3</td><td>97.7</td></tr><tr><td>Stage 1 + Stage 2</td><td>✓</td><td>✓</td><td>✓</td><td>33.3</td><td>30.2</td><td>19.7</td><td>74.6</td><td>59.0</td><td>82.0</td><td>87.8</td><td>97.5</td></tr></table>

Ablation studies on reward design. To examine the individual contributions of each reward signal during the RL stage, we conduct an ablation study on $R^{ret}$ , $R^{verif}$ , and $R^{time}$ , in Tab. 4. First, introducing the retrieval reward $R^{ret}$ improves VR performance, suggesting that this signal encourages SQR to produce query representations that are better aligned with the corresponding video embeddings. Additionally, incorporating the verification reward $R^{verif}$ improves the model's ability to assess semantic consistency between the retrieved video and the query, resulting in substantial improvements in verification accuracy and more reliable retrieval decisions. Finally, adding the temporal grounding reward $R^{time}$ significantly improves temporal localization by promoting more precise reasoning and boundary prediction, with a slight trade-off in VER and VR. Overall, these results demonstrate that each reward component targets a distinct stage of the iterative retrieval-and-reasoning pipeline, and that their combination enables holistic optimization across structural formatting, retrieval alignment, verification reliability, and fine-grained temporal grounding.

## 4.3 Analysis

Analysis of SQR. We first present an in-depth analysis of SQR by examining how retrieval performance evolves as the number of soft query tokens increases. In Fig. 4, as additional soft query tokens are appended, the average R@1 consistently improves, underscoring that the soft query tokens incrementally refine the original query. Fig. 6 illustrates a qualitative example where the rank of the ground-truth video gradually improves as soft tokens are appended to the original query. Without soft query tokens, the video search engine retrieves an incorrect video (video 1), capturing only the coarse concept ‘a woman brushing’. As additional soft tokens are introduced, the retrieval results begin to capture more specific attributes, such as ‘blonde hair’ and ‘combed by a person’, in the video 2. Finally, with eight soft tokens, the search engine successfully retrieves the ground-truth video (video 3) at rank 1 by further capturing the context ‘light blue wall’. These findings indicate that SQR effectively steers the continuous query representation toward the target video embedding, thereby improving retrieval accuracy and establishing a stronger foundation for intra-video temporal grounding.

![](images/4.jpg)

![](images/5.jpg)  
Fig. 5: Effect of multi-turn inference. The performance on VCMR saturates at T = 3.

Fig. 4: Effect of the number of soft tokens. R@1 is computed over samples with refined queries.  
![](images/6.jpg)

![](images/7.jpg)  
Fig. 6: Changes in the retrieved video as the number of soft tokens increases. The rank of the ground-truth video gradually improves as soft tokens are appended, capturing increasingly fine-grained semantics.

To further analyze the necessity of continuous latent refinement, we compare SQR with hard query refinement (HQR) based on explicit text-level query refinement. As shown in Tab. 5, SQR improves R@1 in VR by 7.2, compared to a 3.7 gain achieved by HQR. This indicates that directly optimizing continuous query representations enables more fine-grained adjustments than relying on discrete query refinement. Moreover, HQR produces substantially longer and more verbose refined queries (averaging 26.8 tokens), whereas SQR requires only eight soft query tokens to attain superior performance. Fig. 7 provides a qualitative example in which HQR retrieves an incorrect video, whereas SQR successfully refines the query representation and retrieves the correct video using only eight latent tokens. Notably, even after applying HQR, the search engine still returns the incorrect video at rank 1. We hypothesize that the longer rewritten queries produced by HQR introduce semantic noise, which can confuse the video search engine that relies on cross-modal embedding similarity rather than strong instruction-following capabilities. In contrast, SQR operates directly in the continuous embedding space, enabling more precise adjustments to the query representation using only a small number of latent tokens. Overall, these results demonstrate that SQR refines query embeddings more efficiently and precisely than HQR, leading to improved retrieval performance while requiring significantly fewer generated tokens.

Table 5: Quantitative results of hard query refinement (HQR) and our soft query refinement (SQR) on ActivityNet-FIG

<table><tr><td rowspan="2">Method</td><td colspan="3">VCMR</td><td>VER</td><td colspan="4">VR</td><td rowspan="2"># tokens</td></tr><tr><td>0.3/R@1</td><td>0.5/R@1</td><td>0.7/R@1</td><td>Acc</td><td>R@1</td><td>R@5</td><td>R@10</td><td>R@100</td></tr><tr><td>Qwen3-VL-2B (ZS)</td><td>17.2</td><td>10.1</td><td>5.8</td><td>63.0</td><td>55.1</td><td>78.8</td><td>86.7</td><td>98.1</td><td>-</td></tr><tr><td>VIDEOSEARCH-R1 + HQR</td><td>33.2</td><td>22.3</td><td>11.9</td><td>82.2</td><td>57.6</td><td>77.2</td><td>85.4</td><td>97.8</td><td>26.8</td></tr><tr><td>VIDEOSEARCH-R1 + SQR</td><td>33.8</td><td>22.3</td><td>12.3</td><td>83.3</td><td>61.1</td><td>81.7</td><td>88.5</td><td>98.4</td><td>8.0</td></tr></table>

Effect of multi-turn inference. Fig. 5 shows the performance trends as the number of inference turns increases. We observe a clear improvement from the first to the second turn, after which performance saturates when T = 3. This suggests that a small number of refinement turns is sufficient to effectively balance computational efficiency and retrieval accuracy.

Qualitative results. Finally, we present a qualitative case study in Fig. 1 that illustrates the multi-turn reasoning process of VIDEOSEARCH-R1. Given the textual query about ‘a man in a dark gray t-shirt applying lotion to a black shoe indoors’, the initial retrieval at t = 1 returns a rank-1 candidate video that shares superficial visual similarities (e.g., a man applying lotion to a shoe) but fails to capture the detailed semantics. During verification, the model identifies this discrepancy and generates an intermediate reasoning trace explaining the missing semantic cues (e.g., noting that the man wears a light gray t-shirt in an outdoor setting with no wooden door or framed picture), correctly predicting a ‘not match’ decision followed by a <REFINE> token. Based on this mismatch, the model generates soft query tokens via SQR. When the search engine is reinvoked at t = 2, the refined query representation retrieves the ground-truth video at rank-1, which was previously ranked 14. After confirming the match ('match'), the model accurately localizes the target moment (start: 0.0s, end: 9.86s) with an IoU of 0.89. This example demonstrates the self-correcting capability of our iterative retrieval-and-reasoning framework, which resolves earlier retrieval errors through latent-space query refinement and subsequently performs fine-grained temporal reasoning.

![](images/8.jpg)  
Fig. 7: Qualitative comparison between SQR and HQR.

## 5 Conclusion

In this paper, we introduce VIDEOSEARCH-R1, an agentic framework that unifies inter-video retrieval and intra-video reasoning within an iterative multi-turn loop. The model autonomously retrieves candidate videos, verifies their semantic alignment with user intent, refines search queries, and performs reasoning grounded in the retrieved content. We further propose Soft Query Refinement (SQR), a continuous latent-space query optimization mechanism that replaces explicit token-level rewriting. By avoiding verbose textual rewriting, SQR enables efficient and fine-grained query adjustments with substantially fewer generated tokens. Trained with reinforcement learning, VIDEOSEARCH-R1 achieves state-of-the-art performance on VCMR, demonstrating that the iterative retrieval-and-reasoning pipeline provides a robust, self-correcting foundation for complex, large-scale video understanding.

## Acknowledgement

This work was supported by the InnoCORE program of the Ministry of Science and ICT (AI Meta-Scientist, N10260110, 30%), the Electronics and Telecommunications Research Institute (ETRI) grant funded by Korean government [26ZR1200, Research on Autonomous Vision Augmentation and Extension Technologies, 30%], and Institute of Information & Communications Technology Planning & Evaluation (IITP) grant funded by the Korea government (MSIT) (No. RS-2024-00443251, Accurate and Safe Multimodal, Multilingual Personalized AI Tutors, 40%).

## References

1. Asai, A., Wu, Z., Wang, Y., Sil, A., Hajishirzi, H.: Self-rag: Learning to retrieve, generate, and critique through self-reflection. In: ICLR (2024) 2. Bai, S., Cai, Y., Chen, R., Chen, K., Chen, X., Cheng, Z., Deng, L., Ding, W., Gao, C., Ge, C., et al.: Qwen3-vl technical report. arXiv preprint arXiv:2511.21631 (2025) 3. Cao, Z., Zhang, B., Du, H., Yu, X., Li, X., Wang, S.: Flashvtg: Feature layering and adaptive score handling network for video temporal grounding. In: WACV (2025) 4. Chen, H., Wang, X., Chen, H., Zhang, Z., Feng, W., Huang, B., Jia, J., Zhu, W.: Verified: A video corpus moment retrieval benchmark for fine-grained video understanding. In: NeurIPS (2024) 5. Cheng, Z., Leng, S., Zhang, H., Xin, Y., Li, X., Chen, G., Zhu, Y., Zhang, W., Luo, Z., Zhao, D., et al.: Videollama 2: Advancing spatial-temporal modeling and audio understanding in video-llms. arXiv preprint arXiv:2406.07476 (2024) 6. Feng, K., Gong, K., Li, B., Guo, Z., Wang, Y., Peng, T., Wu, J., Zhang, X., Wang, B., Yue, X.: Video-r1: Reinforcing video reasoning in mllms. In: NeurIPS (2025) 7. Feng, K., Zhang, M., Li, H., Fan, K., Chen, S., Jiang, Y., Zheng, D., Sun, P., Zhang, Y., Sun, H., et al.: Onethinker: All-in-one reasoning model for image and video. arXiv preprint arXiv:2512.03043 (2025) 8. Gorti, S.K., Vouitsis, N., Ma, J., Golestan, K., Volkovs, M., Garg, A., Yu, G.: X-pool: Cross-modal language-video attention for text-video retrieval. In: CVPR (2022) 9. Hao, S., Sukhbaatar, S., Su, D., Li, X., Hu, Z., Weston, J., Tian, Y.: Training large language models to reason in a continuous latent space. In: COLM (2025) 10. Hou, Z., Ngo, C.W., Chan, W.K.: Conquer: Contextual query-aware ranking for video corpus moment retrieval. In: ACM MM (2021) 11. Huang, B., Wang, X., Chen, H., Song, Z., Zhu, W.: Vtimellm: Empower llm to grasp video moments. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 14271–14280 (2024) 12. Jain, C., Wu, Y., Zeng, Y., Liu, J., Dai, S., Shao, Z., Wu, Q., Wang, H.: Simpledoc: Multi-modal document understanding with dual-cue page retrieval and iterative refinement. In: EMNLP (2025) 13. Jin, B., Zeng, H., Yue, Z., Yoon, J., Arik, S., Wang, D., Zamani, H., Han, J.: Search-r1: Training llms to reason and leverage search engines with reinforcement learning. In: COLM (2025) 14. Ko, D., Lee, J.S., Choi, M., Meng, Z., Kim, H.J.: Bidirectional likelihood estimation with multi-modal large language models for text-video retrieval. In: ICCV (2025) 15. Lee, J.S., Ko, B., Cho, J., Lee, H., Byun, J., Kim, H.J.: Captioning for text-video retrieval via dual-group direct preference optimization. In: EMNLP Findings (2025) 16. Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W.t., Rocktäschel, T., et al.: Retrieval-augmented generation for knowledge-intensive nlp tasks. NeurIPS (2020) 17. Li, B., Sun, X., Liu, J., Wang, Z., Wu, J., Yu, X., Chen, H., Barsoum, E., Chen, M., Liu, Z.: Latent visual reasoning. In: ICLR (2026) 18. Li, M., Zhang, Y., Long, D., Chen, K., Song, S., Bai, S., Yang, Z., Xie, P., Yang, A., Liu, D., et al.: Qwen3-vl-embedding and qwen3-vl-reranker: A unified framework for state-of-the-art multimodal retrieval and ranking. arXiv preprint arXiv:2601.04720 (2026) 19. Lin, S.C., Lee, C., Shoeybi, M., Lin, J., Catanzaro, B., Ping, W.: Mm-embed: Universal multimodal retrieval with multimodal llms. In: ICLR (2025) 20. Liu, Y., Zhang, Y., Cai, J., Jiang, X., Hu, Y., Yao, J., Wang, Y., Xie, W.: Lamra: Large multimodal model as your advanced retrieval assistant. In: CVPR (2025) 21. Liu, Y., Xiong, P., Xu, L., Cao, S., Jin, Q.: Ts2-net: Token shift and selection transformer for text-video retrieval. In: ECCV (2022) 22. Luo, H., Ji, L., Zhong, M., Chen, Y., Lei, W., Duan, N., Li, T.: Clip4clip: An empirical study of clip for end to end video clip retrieval. arXiv preprint arXiv:2104.08860 (2021) 23. Luo, Y., Zheng, X., Li, G., Yin, S., Lin, H., Fu, C., Huang, J., Ji, J., Chao, F., Luo, J., et al.: Video-rag: Visually-aligned retrieval-augmented long video comprehension. In: NeurIPS (2025) 24. Min, J., Buch, S., Nagrani, A., Cho, M., Schmid, C.: Morevqa: Exploring modular reasoning models for video question answering. In: CVPR (2024) 25. Oord, A.v.d., Li, Y., Vinyals, O.: Representation learning with contrastive predictive coding. arXiv preprint arXiv:1807.03748 (2018) 26. Park, J., Na, J., Kim, J., Kim, H.J.: Deepvideo-r1: Video reinforcement fine-tuning via difficulty-aware regressive grupo. In: NeurIPS (2025) 27. Peiyuan, F., He, Y., Huang, G., Lin, Y., Zhang, H., Zhang, Y., Li, H.: Agile: A novel reinforcement learning framework of llm agents. NeurIPS (2024) 28. Radford, A., Kim, J.W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., et al.: Learning transferable visual models from natural language supervision. In: ICML (2021) 29. Ren, X., Xu, L., Xia, L., Wang, S., Yin, D., Huang, C.: Videorag: Retrieval-augmented generation with extreme long-context videos. arXiv preprint arXiv:2502.01549 (2025) 30. Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y., Wu, Y., et al.: Deepseekmath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300 (2024) 31. Shen, Y., Song, K., Tan, X., Li, D., Lu, W., Zhuang, Y.: Hugginggpt: Solving ai tasks with chatgpt and its friends in hugging face. NeurIPS (2023) 32. Su, D., Zhu, H., Xu, Y., Jiao, J., Tian, Y., Zheng, Q.: Token assorted: Mixing latent and text tokens for improved language model reasoning. In: ICML (2025) 33. Sun, G., Hua, H., Wang, J., Luo, J., Dianat, S., RABBANI, M., Rao, R., Tao, Z.: Latent chain-of-thought for visual reasoning. In: NeurIPS (2025) 34. Tan, W., Li, J., Ju, J., Luo, Z., Song, R., Luan, J.: Think silently, think fast: Dynamic latent compression of llm reasoning chains. In: NeurIPS (2025) 35. Wang, C., Feng, K., Chen, D., Wang, Z., Li, Z., Gao, S., Meng, M., Zhou, X., Zhang, M., Shang, Y., et al.: Adatooler-v: Adaptive tool-use for images and videos. arXiv preprint arXiv:2512.16918 (2025) 36. Wang, P., Bai, S., Tan, S., Wang, S., Fan, Z., Bai, J., Chen, K., Liu, X., Wang, J., Ge, W., et al.: Qwen2-vl: Enhancing vision-language model's perception of the world at any resolution. arXiv preprint arXiv:2409.12191 (2024) 37. Wang, Q., Ding, R., Chen, Z., Wu, W., Wang, S., Xie, P., Zhao, F.: Vidorag: Visual document retrieval-augmented generation via dynamic iterative reasoning agents. In: EMNLP (2025) 38. Wang, Q., Ding, R., Zeng, Y., Chen, Z., Chen, L., Wang, S., Xie, P., Huang, F., Zhao, F.: Vrag-rl: Empower vision-perception-based rag for visually rich information understanding via iterative reasoning with reinforcement learning. In: NeurIPS (2025) 39. Wang, Y., Li, K., Li, X., Yu, J., He, Y., Chen, G., Pei, B., Zheng, R., Wang, Z., Shi, Y., et al.: Internvideo2: Scaling foundation models for multimodal video understanding. In: ECCV (2024) 40. Wang, Z., Yu, S., Stengel-Eskin, E., Yoon, J., Cheng, F., Bertasius, G., Bansal, M.: Videotree: Adaptive tree-based video representation for llm reasoning on long videos. In: CVPR (2025) 41. Wu, W., Luo, H., Fang, B., Wang, J., Ouyang, W.: Cap4video: What can auxiliary captions do for text-video retrieval? In: CVPR (2023) 42. Xu, Y., Guo, X., Zeng, Z., Miao, C.: Softcot: Soft chain-of-thought for efficient reasoning with llms. In: ACL (2025) 43. Xue, H., Sun, Y., Liu, B., Fu, J., Song, R., Li, H., Luo, J.: Clip-vip: Adapting pre-trained image-text model to video-language representation alignment. arXiv preprint arXiv:2209.06430 (2022) 44. Yan, Z., Li, X., He, Y., Yue, Z., Zeng, X., Wang, Y., Qiao, Y., Wang, L., Wang, Y.: Videochat-r1.5: Visual test-time scaling to reinforce multimodal reasoning by iterative perception. In: NeurIPS (2025) 45. Yang, A., Nagrani, A., Seo, P.H., Miech, A., Pont-Tuset, J., Laptev, I., Sivic, J., Schmid, C.: Vid2seq: Large-scale pretraining of a visual language model for dense video captioning. In: CVPR (2023) 46. Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K.R., Cao, Y.: React: Synergizing reasoning and acting in language models. In: ICLR (2023) 47. Yoon, S., Hong, J.W., Yoon, E., Kim, D., Kim, J., Yoon, H.S., Yoo, C.D.: Selective query-guided debiasing for video corpus moment retrieval. In: ECCV (2022) 48. Zhang, H., Sun, A., Jing, W., Nan, G., Zhen, L., Zhou, J.T., Goh, R.S.M.: Video corpus moment retrieval with contrastive learning. In: SIGIR (2021) 49. Zhang, H., Gu, X., Li, J., Ma, C., Bai, S., Zhang, C., Zhang, B., Zhou, Z., He, D., Tang, Y.: Thinking with videos: Multimodal tool-augmented reinforcement learning for long video reasoning. In: CVPR (2026) 50. Zhou, Y., He, Y., Su, Y., Han, S., Jang, J., Bertasius, G., Bansal, M., Yao, H.: Reagent-v: A reward-driven multi-agent framework for video understanding. In: NeurIPS (2025)

# VIDEOSEARCH-R1: Iterative Video Retrieval and Reasoning via Soft Query Refinement (Supplement)

Seohyun Lee $^{1*}$ , Seoung Choi $^{1*}$ , Dohwan Ko $^{2*}$ , Jongha Kim $^{2}$ , and Hyunwoo J. Kim $^{1\dagger}$ $^{1}$ KAIST, Daejeon, Republic of Korea
{seohyunlee, choisw0823, hyunwoojkim}@kaist.ac.kr $^{2}$ Korea University, Seoul, Republic of Korea
{ikodoh, jonghakim}@korea.ac.kr The supplement is organized into the following sections: S1: Effect of the InfoNCE objective in Stage 1. S2: Additional analysis on Hard Query Refinement. S3: Effect of scaling Stage 1 training data. S4–S5: Scaling analyses on the video search engine and SQR. S6: Implementation details for HQR training. S7: Cross-dataset generalization analysis. S8: Cross-task evaluation on VideoQA. S9: Qualitative comparison between HQR and SQR.

## S1 Effect of InfoNCE objective in Stage 1

We analyze the efficacy of the InfoNCE retrieval objective used in Stage 1. To isolate its contribution, we ablate the InfoNCE objective from Stage 1 while keeping the rest of the training pipeline unchanged. Table 1 shows the results. We find that removing InfoNCE causes a noticeable drop in retrieval tasks, especially VR, and thereby also degrades VCMR performance. These results suggest that retrieval-aware representation learning during the cold-start stage provides a stronger initialization for Stage 2 optimization. As a result, policy refinement can build on a better-aligned retrieval space.

## S2 Analysis on Hard Query Refinement (baseline)

In this section, we provide a deeper analysis of Hard Query Refinement (HQR) to support our main motivation to develop Soft Query Refinement (SQR). We hypothesize that HQR in video retrieval is relatively less effective than SQR, especially when the ground-truth video is NOT available to the model. In other words, simply using a larger or more powerful reasoning model may not be sufficient to improve the video retrieval performance (or reliably recover the target video). To this end, we scale the query refiner from 2B to 8B in a simple retrieval-retry setting. When the initial top-1 retrieval is incorrect, the model rewrites the query and re-issues the retrieval. As shown in Table 2, retrieval performance generally improves with model size, but the gains are modest and quickly saturate. This result suggests that scaling reasoning capacity alone is insufficient to resolve the ambiguity of HQR.

Table 1: Effect of removing InfoNCE loss during Stage 1.

<table><tr><td rowspan="2">Method</td><td>InfoNCE</td><td colspan="3">VCMR</td><td>VER</td><td colspan="4">VR</td></tr><tr><td></td><td>0.3/R@1</td><td>0.5/R@1</td><td>0.7/R@1</td><td>Acc</td><td>R@1</td><td>R@5</td><td>R@10</td><td>R@100</td></tr><tr><td>VideoSearch-R1(Stage 1)</td><td>×</td><td>19.6</td><td>17.7</td><td>12.4</td><td>66.7</td><td>55.6</td><td>78.2</td><td>84.9</td><td>96.7</td></tr><tr><td>VideoSearch-R1(Stage 1)</td><td>√</td><td>20.4</td><td>18.7</td><td>14.0</td><td>66.0</td><td>57.4</td><td>80.6</td><td>86.8</td><td>97.3</td></tr><tr><td>VideoSearch-R1(Stage 1 + Stage2)</td><td>×</td><td>31.2</td><td>28.4</td><td>17.6</td><td>74.4</td><td>56.3</td><td>78.6</td><td>84.9</td><td>96.7</td></tr><tr><td>VideoSearch-R1(Stage 1 + Stage2)</td><td>√</td><td>33.3</td><td>30.2</td><td>19.7</td><td>74.6</td><td>59.0</td><td>82.0</td><td>87.8</td><td>97.5</td></tr></table>

![](images/9.jpg)  
Fig. 1: Illustration of three HQR methods.

We next examine which form of HQR is most effective for recovering the rank of the ground-truth video. To this end, we compare several HQR variants on retrieval failures, where refinement is triggered only when the initially retrieved video is incorrect. Figure 1 illustrates the differences among the three variants in how they refine the original query. HQR-Rewrite allows the model to freely rewrite the query in order to retrieve the correct video. HQR-Aug preserves the original query and appends an additional refinement. HQR-InstructionAug explicitly distinguishes visually matched aspects from missing ones, instructing the model to suppress the former and emphasize the latter.

As shown in Fig. 2, HQR-InstructionAug achieves the best performance among the HQR variants. This result suggests that effective hard query refinement is not simply a matter of rewriting the query from scratch, but of selectively redistributing semantic emphasis toward the missing aspects of the target video. In many failure cases, the retriever appears to overemphasize only part of the query, causing the ground-truth video to be ranked lower. In such cases, guiding the model to downweight the already matched aspects and up-weight the missing ones is often sufficient to recover the target video. Based on this observation, we adopt HQR-InstructionAug as the default HQR design in our experiments, as it provides the strongest hard-refinement baseline among the variants we tested. Notably, even this optimized HQR setting yields only limited gains. SQR outperforms HQR not simply because the HQR baseline is less optimized, but because hard rewriting itself remains challenging when the model cannot directly access the target video. Implementation details for the HQR setup are provided in Sec. S6.

Table 2: Effect of HQR module scale in the retrieval-retry setting. We scale the Qwen3-VL [3] rewriter from 2B to 8B. Ours denotes VIDEOSEARCH-R1 with a 2B rewriter.

<table><tr><td>Model</td><td>Size</td><td>R@1</td><td>R@5</td><td>R@10</td><td>R@100</td></tr><tr><td colspan="6">ActivityNet</td></tr><tr><td rowspan="3">Qwen3-VL</td><td>2B</td><td>54.8</td><td>77.6</td><td>85.4</td><td>97.4</td></tr><tr><td>4B</td><td>54.9</td><td>76.6</td><td>84.3</td><td>97.0</td></tr><tr><td>8B</td><td>55.3</td><td>78.4</td><td>86.2</td><td>98.0</td></tr><tr><td>Ours</td><td>2B</td><td>61.1</td><td>81.7</td><td>88.5</td><td>98.4</td></tr><tr><td colspan="6">Charades</td></tr><tr><td rowspan="3">Qwen3-VL</td><td>2B</td><td>21.7</td><td>41.5</td><td>51.2</td><td>83.6</td></tr><tr><td>4B</td><td>21.8</td><td>39.1</td><td>48.2</td><td>81.8</td></tr><tr><td>8B</td><td>22.2</td><td>41.5</td><td>50.8</td><td>84.0</td></tr><tr><td>Ours</td><td>2B</td><td>24.6</td><td>42.9</td><td>52.2</td><td>84.7</td></tr><tr><td colspan="6">DiDeMo</td></tr><tr><td rowspan="3">Qwen3-VL</td><td>2B</td><td>55.5</td><td>78.8</td><td>85.2</td><td>96.6</td></tr><tr><td>4B</td><td>55.3</td><td>76.9</td><td>83.1</td><td>95.9</td></tr><tr><td>8B</td><td>55.6</td><td>79.2</td><td>85.6</td><td>97.0</td></tr><tr><td>Ours</td><td>2B</td><td>59.0</td><td>82.0</td><td>87.8</td><td>97.5</td></tr></table>

![](images/10.jpg)  
Fig. 2: Effect of query refinement methods on initially mismatched queries. Evaluated with Qwen3-VL-Embedding-2B [3] and Qwen3-VL-Embedding-8B [3].

Table 3: Effect of scaling Stage 1 training data.

<table><tr><td rowspan="2">Method</td><td colspan="3">VCMR</td><td>VER</td><td colspan="4">VR</td><td>#S1 Train</td><td>#S2 Train</td></tr><tr><td>0.3/R@1</td><td>0.5/R@1</td><td>0.7/R@1</td><td>Acc</td><td>R@1</td><td>R@5</td><td>R@10</td><td>R@100</td><td></td><td></td></tr><tr><td>Qwen3-VL-2B [1] (ZS)</td><td>22.0</td><td>10.6</td><td>4.0</td><td>62.8</td><td>54.8</td><td>79.3</td><td>85.6</td><td>97.0</td><td>-</td><td>-</td></tr><tr><td>VideoSearch-R1 (Stage 1)</td><td>20.4</td><td>18.7</td><td>14.0</td><td>66.0</td><td>57.4</td><td>80.6</td><td>86.8</td><td>97.3</td><td>2K</td><td>-</td></tr><tr><td>VideoSearch-R1 (Stage 1)</td><td>22.5</td><td>20.7</td><td>14.8</td><td>70.4</td><td>58.0</td><td>80.9</td><td>87.3</td><td>97.7</td><td>22.3K</td><td>-</td></tr><tr><td>VideoSearch-R1 (Stage 1 + Stage 2)</td><td>33.3</td><td>30.2</td><td>19.7</td><td>74.6</td><td>59.0</td><td>82.0</td><td>87.8</td><td>97.5</td><td>2K</td><td>22.3K</td></tr></table>

## S3 Analysis of Scaling Stage 1 Training Data

We investigate whether the performance gain by Stage 2 can be obtained simply by increasing the scale of the dataset in Stage 1 by a factor of 10. We compare the

Table 4: Scaling up Video Search Engine size on DiDeMo-FIG.

<table><tr><td rowspan="2">Video Search Engine Size</td><td rowspan="2">Method</td><td colspan="3">VCMR</td><td>VER</td><td colspan="4">VR</td></tr><tr><td>0.3/R@1</td><td>0.5/R@1</td><td>0.7/R@1</td><td>Acc</td><td>R@1</td><td>R@5</td><td>R@10</td><td>R@100</td></tr><tr><td rowspan="2">2B</td><td>Qwen3-VL-2B [1] (ZS)</td><td>22.0</td><td>10.6</td><td>4.0</td><td>62.8</td><td>54.8</td><td>79.3</td><td>85.6</td><td>97.0</td></tr><tr><td>VideoSearch-R1(Stage1)</td><td>20.4</td><td>18.7</td><td>14.0</td><td>66.0</td><td>57.4</td><td>80.6</td><td>86.8</td><td>97.3</td></tr><tr><td rowspan="2">8B</td><td>Qwen3-VL-2B [1] (ZS)</td><td>23.6</td><td>11.6</td><td>4.5</td><td>65.9</td><td>61.3</td><td>84.5</td><td>90.0</td><td>98.0</td></tr><tr><td>VideoSearch-R1(Stage1)</td><td>26.0</td><td>24.0</td><td>17.4</td><td>70.0</td><td>63.5</td><td>84.3</td><td>90.0</td><td>98.3</td></tr></table>

VideoSearch-R1 pipeline in Table 3 obtained by increasing the amount of Stage 1 training data. Concretely, we generate additional synthetic reasoning data with Qwen3-VL-30B [1], matching the volume of data used in Stage 2, and use them to augment Stage 1 training. Scaling Stage 1 with additional synthetic reasoning data yields a stronger supervised baseline. However, it does not recover the gains of Stage 2. Stage 1 relies on supervised imitation and InfoNCE, requiring the model to learn retrieval, temporal grounding, and answer generation jointly. Moreover, even when the reasoning traces are generated by a much stronger model, they are not guaranteed to induce behaviors that jointly improve retrieval and temporal grounding. By contrast, Stage 2 uses reward-based optimization to let the model discover such behaviors directly from task-level signals, rather than relying solely on imitation of provided reasoning traces.

## S4 Effect of Scaling the Video Search Engine

We investigate whether the limited effectiveness of HQR is due to the video search engine not adequately responding to textual refinement instructions. For this analysis, we scale the search engine from Qwen3-VL-Embedding-2B [3] to Qwen3-VL-Embedding-8B [3] and evaluate both zero-shot retrieval and Stage 1 training. Table 4 shows that the 8B search engine is substantially stronger than the 2B model across zero-shot retrieval and Stage 1 evaluation. While query refinement remains beneficial even with the stronger 8B search engine, Fig. 2 shows that scaling the search engine does not qualitatively change the behavior of HQR, and the gains from hard query refinement remain limited. These observations suggest that improving the video search engine alone is insufficient to fully address the limitation of HQR, which further motivates our use of soft query refinement.

## S5 Effect of Scaling the SQR Module

We next examine the effect of scaling the SQR module. As shown in Table 5, scaling the SQR module from 2B to 4B consistently improves performance across VCMR, VER, and VR. These results indicate that increasing the capacity of the soft refinement module improves the overall retrieval pipeline. While the advantage of the 4B model is less evident in the zero-shot setting, likely because it behaves more conservatively, the improvement becomes much clearer after task-specific training. This suggests that the larger SQR module learns a more effective refinement policy, leading to stronger overall performance.

Table 5: Effect of scaling the VideoSearch-R1 on DiDeMo-FIG.

<table><tr><td rowspan="2">Method</td><td rowspan="2">Size</td><td colspan="3">VCMR</td><td>VER</td><td colspan="4">VR</td></tr><tr><td>0.3/R@1</td><td>0.5/R@1</td><td>0.7/R@1</td><td>Acc</td><td>R@1</td><td>R@5</td><td>R@10</td><td>R@100</td></tr><tr><td rowspan="2">Qwen3-VL [1](ZS)</td><td>2B</td><td>22.0</td><td>10.6</td><td>4.0</td><td>62.8</td><td rowspan="2">54.8</td><td rowspan="2">79.3</td><td rowspan="2">85.6</td><td rowspan="2">97.0</td></tr><tr><td>4B</td><td>16.6</td><td>9.5</td><td>4.0</td><td>69.2</td></tr><tr><td rowspan="2">VideoSearch-R1 (Stage1)</td><td>2B</td><td>20.4</td><td>18.7</td><td>14.0</td><td>66.0</td><td>57.4</td><td>80.6</td><td>86.8</td><td>97.3</td></tr><tr><td>4B</td><td>27.2</td><td>25.3</td><td>19.0</td><td>73.7</td><td>58.6</td><td>80.6</td><td>87.2</td><td>97.9</td></tr></table>

Table 6: Cross-dataset generalization performance. VideoSearch-R1 is trained on one dataset and evaluated on another without target-dataset fine-tuning.

<table><tr><td rowspan="2">Method</td><td rowspan="2">Train</td><td rowspan="2">Test</td><td colspan="3">VCMR</td><td>VER</td><td colspan="4">VR</td></tr><tr><td>0.3/R@1</td><td>0.5/R@1</td><td>0.7/R@1</td><td>Acc</td><td>R@1</td><td>R@5</td><td>R@10</td><td>R@100</td></tr><tr><td>Qwen3-VL-2B (ZS)</td><td>-</td><td>DiDeMo-FIG</td><td>22.0</td><td>10.6</td><td>4.0</td><td>62.8</td><td>54.8</td><td>79.3</td><td>85.6</td><td>97.0</td></tr><tr><td>VideoSearch-R1</td><td>Charades-FIG</td><td>DiDeMo-FIG</td><td>26.1</td><td>17.3</td><td>7.1</td><td>65.8</td><td>57.2</td><td>80.4</td><td>86.6</td><td>97.0</td></tr><tr><td>Qwen3-VL-2B (ZS)</td><td>-</td><td>Charades-FIG</td><td>12.2</td><td>7.2</td><td>2.9</td><td>30.0</td><td>21.6</td><td>41.8</td><td>51.5</td><td>84.2</td></tr><tr><td>VideoSearch-R1</td><td>DiDeMo-FIG</td><td>Charades-FIG</td><td>15.1</td><td>9.3</td><td>4.0</td><td>51.3</td><td>23.4</td><td>43.6</td><td>53.4</td><td>84.9</td></tr></table>

## S6 Implementation Details for HQR Training

As discussed in Sec. S2, HQR lacks a unique ground-truth rewritten query for supervision. Instead, we rely on the hard-query rewriting scheme that achieved the strongest retrieval improvement in our analysis. Using Qwen3-VL-30B [1], we generate refined queries with reasoning path and use them as cold-start targets for HQR training. For a fair comparison, we keep the overall training setup identical to SQR, except that HQR uses explicit textual query rewrites instead of soft query tokens. In Stage 1, the InfoNCE objective used in SQR is not available for HQR, since the refinement is produced in discrete text space. We therefore use supervised fine-tuning with next-token prediction on the constructed rewrite targets. We use the same reasoning, verification, and grounding supervision as in SQR. In Stage 2, we follow the same GRPO reward design and hyperparameter setting as in SQR. Retrieval rewards are computed in the same way, except that retrieval is performed with the rewritten text query in HQR rather than with soft query tokens as in SQR.

## S7 Cross-dataset Generalization

VideoSearch-R1 learns transferable query refinement rather than relying only on dataset-specific retrieval patterns. To evaluate cross-dataset transfer, we train VideoSearch-R1 on one video corpus and evaluate it on another corpus without target-dataset fine-tuning. As shown in Table 6, VideoSearch-R1 consistently improves over the zero-shot Qwen3-VL-2B baseline in both transfer directions. Notably, it improves VCMR 0.5/R@1 from 10.6 to 17.3 when transferring from Charades-FIG to DiDeMo-FIG, and from 7.2 to 9.3 when transferring from DiDeMo-FIG to Charades-FIG. The corresponding gains in VR further indicate that the refinement policy remains effective across different video corpora. These results suggest that VideoSearch-R1 does not merely memorize corpus-specific biases, but transfers its iterative verification and refinement behavior across datasets. Instead, VideoSearch-R1 can transfer its iterative verification and refinement behavior across different video corpora.

Table 7: Cross-task evaluation on IntentQA. We report VideoQA accuracy and video retrieval performance.

<table><tr><td rowspan="2">Method</td><td rowspan="2" colspan="2">Size VQA Acc.</td><td colspan="4">VR</td></tr><tr><td>R@1</td><td>R@5</td><td>R@10</td><td>R@100</td></tr><tr><td>Qwen3-VL [1]</td><td>2B</td><td>39.4</td><td>29.5</td><td>49.7</td><td>59.9</td><td>88.0</td></tr><tr><td>VideoSearch-R1</td><td>2B</td><td> $\mathbf{57.3} \uparrow 17.9$ </td><td> $\mathbf{34.2} \uparrow 4.7$ </td><td> $\mathbf{55.4} \uparrow 5.7$ </td><td> $\mathbf{65.0} \uparrow 5.1$ </td><td> $\mathbf{92.1} \uparrow 4.1$ </td></tr></table>

## S8 Cross-task Evaluation: VideoQA

VideoSearch-R1 extends beyond temporal grounding to retrieval-conditioned VideoQA. To evaluate whether the proposed iterative retrieval-and-reasoning framework can transfer to a different intra-video reasoning task, we conduct an additional evaluation on IntentQA $[2]$ . In this setting, the model first retrieves a relevant video from the corpus and then answers the given question based on the retrieved content. As shown in Table 7, VideoSearch-R1 improves VideoQA accuracy from 39.4 to 57.3 over the Qwen3-VL-2B baseline. It also improves retrieval performance, increasing VR R@1 from 29.5 to 34.2 and R@100 from 88.0 to 92.1. These results suggest that the learned verification and query refinement policy can benefit retrieval-conditioned video reasoning beyond temporal grounding. In the crowd, a woman with a short ponytail suddenly rises and maintains her gaze towards the stage. Focus on short ponytail in crowd when retrieve query

![](images/11.jpg)

## S9 Comparison between HQR and SQR: A Case Study

## Video Search Engine

## Hard Query Refine (Best among candidates)

In the crowd, a woman with a short ponytail suddenly rises and maintains her gaze towards the stage.

![](images/12.jpg)  

Present : Crowd, Stage, Woman with short ponytail Missing : Gazing stage in crowd

![](images/13.jpg)  

Present : Stage, Woman in crowd Missing : Woman with short ponytail

![](images/14.jpg)  

Present : Suddenly rising woman with short ponytail gazing stage in crowd

![](images/15.jpg)

![](images/16.jpg)  

Present : Crowd, Woman with short ponytail Missing : Gazing stage in crowd

![](images/17.jpg)  

Present : Stage, Woman with ponytail in crowd Missing : Woman with short ponytail, Gazing stage in crowd, Suddenly rising Present : Crowd, Stage, Woman in crowd Missing : Woman with short ponytail

![](images/18.jpg)  

Present : Stage, Woman in crowd Missing : Woman with short ponytail,
Gazing stage in crowd

![](images/19.jpg)  

Present : Crowd, Stage, Woman with short ponytail Missing : Gazing stage in crowd

![](images/20.jpg)  

Present : Crowd, Stage, Woman with short ponytail Missing : Gazing stage in crowd

![](images/21.jpg)  

Present : Stage, Woman in crowd Missing : Woman with short ponytail

![](images/22.jpg)

![](images/23.jpg)  

Present : Crowd, Woman with short ponytail Missing : Gazing stage in crowd Present : Crowd, Stage, Woman in crowd Missing : Woman with short ponytail

![](images/24.jpg)

![](images/25.jpg)

![](images/26.jpg)  

GT Video Rank : 8 GT Video Rank : 7 GT Video Rank : 1 Fig. 3: Qualitative comparison between SQR and HQR.

![](images/27.jpg)  
Fig. 4: Qualitative comparison between SQR and HQR.

GT Video Rank : 3

![](images/28.jpg)  
Fig. 5: Qualitative comparison between SQR and HQR.

![](images/29.jpg)

## Hard Query Refine (Best among candidates)

## Soft Query Refine

The baby stands up unsupported, touching the bench with one hand and smiling.

![](images/30.jpg)  

Present : Baby stands up
unsupported. Touching with one hand,
Smiling Missing : Touching bench

![](images/31.jpg)  

Present : Baby stands up unsupported. Touching with one hand, Smiling Missing : Touching bench

![](images/32.jpg)  

Present : The baby stands up unsupported, touching the bench with one hand and smiling.

![](images/33.jpg)  

Present : The baby stands up unsupported, touching the bench with one hand and smiling.

![](images/34.jpg)  

Present : The baby stands up unsupported, touching the bench with one hand and smiling.

![](images/35.jpg)  

Present : Baby stands up
unsupported. Touching with one hand, ✓
Smiling Missing : Touching bench ✗

![](images/36.jpg)  

Present : Baby smiling. Touching with one hand. Missing : Baby stands up unsupported.

![](images/37.jpg)  

Present : Baby smiling. Touching with one hand. Missing : Baby stands up unsupported.

![](images/38.jpg)  

Present : Baby smiling. Touching with one hand. Missing : Baby stands up unsupported.

![](images/39.jpg)  

Present : Baby smiling. Touching with one hand Missing : Baby stands up unsupported.

![](images/40.jpg)

![](images/41.jpg)  

Present : Baby smiling. Touching with one hand Missing : Baby stands up unsupported. Present : Baby smiling. Touching with one hand Missing : Baby stands up unsupported.

![](images/42.jpg)  

GT Video Rank : 2

![](images/43.jpg)  

GT Video Rank : 2

![](images/44.jpg)  

Present : Baby standing, Baby smiling Missing : Baby stands up unsupported, Touching bench with one hand GT Video Rank : 1 Fig. 6: Qualitative comparison between SQR and HQR. Present : Groom, Priest Present : Groom, priest. Missing : Groom's embrace of the priest, Two other individuals present. Individual 1

![](images/45.jpg)  

Present : Groom, Priest Present : Groom, priest. Present : Groom's embrace of the priest

![](images/46.jpg)

## Hard Query Refine (Best among candidates)

![](images/47.jpg)  
The camera captures the moment of the groom's embrace of the priest with two other individuals present.

![](images/48.jpg)  

Missing : Groom's embrace of the priest, Two other individuals present

![](images/49.jpg)  
Rank 1 (GT Video)

![](images/50.jpg)  

Present : Groom's embrace of the priest with two other individuals present.

![](images/51.jpg)  

Present : Groom's embrace of the priest with two other individuals present.

![](images/52.jpg)  

Present : Groom's embrace of the priest with two other individuals present.

![](images/53.jpg)

![](images/54.jpg)

![](images/55.jpg)  

Missing : Groom's embrace of the priest, Two other individuals present.

![](images/56.jpg)  

Missing : Groom's embrace of the priest, Two other individuals present. Missing : Groom's embrace of the priest, Two other individuals present.

![](images/57.jpg)

![](images/58.jpg)  

Missing : Groom's embrace of the priest, Two other individuals present.

![](images/59.jpg)  

Missing : Groom's embrace of the priest, Two other individuals present.

![](images/60.jpg)  

Missing : Groom's embrace of the priest, Two other individuals present. GT Video Rank : 2

![](images/61.jpg)  

Missing : Groom's embrace of the priest, Two other individuals present. GT Video Rank : 2

![](images/62.jpg)  

Missing : Groom's embrace of the priest, Two other individuals present. GT Video Rank : 1 Fig. 7: Qualitative comparison between SQR and HQR.

## References

1. Bai, S., Cai, Y., Chen, R., Chen, K., Chen, X., Cheng, Z., Deng, L., Ding, W., Gao, C., Ge, C., et al.: Qwen3-vl technical report. arXiv preprint arXiv:2511.21631 (2025) 2. Li, J., Wei, P., Han, W., Fan, L.: Intentqa: Context-aware video intent reasoning. In: CVPR (2023) 3. Li, M., Zhang, Y., Long, D., Chen, K., Song, S., Bai, S., Yang, Z., Xie, P., Yang, A., Liu, D., et al.: Qwen3-vl-embedding and qwen3-vl-reranker: A unified framework for state-of-the-art multimodal retrieval and ranking. arXiv preprint arXiv:2601.04720 (2026)