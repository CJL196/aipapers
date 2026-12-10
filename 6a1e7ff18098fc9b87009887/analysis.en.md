# 1. Bibliographic Information

## 1.1. Title
The central topic of the paper is **Video Temporal Grounding (VTG)** using **Multimodal Large Language Models (MLLMs)**. Specifically, it provides a comprehensive survey of the recent advancements in this intersection, proposing a structured taxonomy to classify existing methods.

## 1.2. Authors
The authors are **Jianlong Wu**, **Wei Liu**, and **Liqiang Nie**. They are affiliated with the **School of Computer Science and Technology, Harbin Institute of Technology, Shenzhen, China**. Their research interests appear to lie in computer vision, multimedia analysis, and the application of large language models to video understanding tasks.

## 1.3. Journal/Conference
The paper is currently available as a preprint on **arXiv** (arXiv:2508.10922). As of the provided text, it has not yet been assigned to a specific journal or conference, although it references acceptance details for the works it surveys. The repository link suggests it is an active academic contribution intended for the computer vision and multimedia community.

## 1.4. Publication Year
The paper was submitted to arXiv in **2025** (based on the arXiv ID 2508.10922).

## 1.5. Abstract
The paper addresses the rapid advancement of **Video Temporal Grounding (VTG)**, a task focused on fine-grained video understanding, driven by the capabilities of **Multimodal Large Language Models (MLLMs)**. The authors note that while MLLM-based approaches (VTG-MLLMs) are surpassing traditional methods in performance and generalization (zero-shot, multi-task, multi-domain), there is a lack of comprehensive reviews specifically targeting this subfield. To bridge this gap, the paper systematically examines current research using a **three-dimensional taxonomy**: 1) **Functional Roles of MLLMs** (architecture), 2) **Training Paradigms** (strategies for temporal reasoning), and 3) **Video Feature Processing Techniques** (spatiotemporal representation). The survey also covers benchmark datasets, evaluation protocols, empirical findings, limitations, and future research directions.

## 1.6. Original Source Link
The paper is available as a preprint.
*   **arXiv Link:** https://arxiv.org/abs/2508.10922
*   **PDF Link:** https://arxiv.org/pdf/2508.10922.pdf
*   **Repository:** https://github.com/ki-lw/Awesome-MLLMs-for-Video-Temporal-Grounding

# 2. Executive Summary

## 2.1. Background & Motivation
The core problem the paper aims to solve is the lack of a systematic review for the emerging field of **Video Temporal Grounding (VTG)** empowered by **Multimodal Large Language Models (MLLMs)**.

**Why is this important?**
Real-world video content is proliferating in domains like surveillance and entertainment. Existing models often focus on global or coarse-level understanding, failing to pinpoint *precisely when* specific events occur. VTG addresses this by localizing video segments corresponding to text queries. However, traditional VTG methods struggle with semantic gaps and generalization. The advent of MLLMs, with their superior reasoning and cross-modal alignment, has dramatically reshaped this field, leading to a surge of "VTG-MLLM" research that is complex and rapidly evolving.

**What are the gaps?**
Existing surveys focus either on general video-language understanding or traditional VTG methods (pre-LLM era). There is a scarcity of reviews analyzing the specific architectural innovations, training strategies, and feature processing techniques unique to VTG-MLLMs.

**Entry Point:**
The authors propose a **three-dimensional taxonomy** to deconstruct the complexity of VTG-MLLMs. This framework guides readers from high-level architectural roles (Facilitators vs. Executors) down to training paradigms (Pretraining, Fine-Tuning, Training-Free) and fine-grained video feature processing techniques.

## 2.2. Main Contributions / Findings
The primary contributions of this survey are:
1.  **A Novel Taxonomy:** A structured three-dimensional classification system for VTG-MLLMs based on Functional Roles, Training Paradigms, and Video Feature Processing.
2.  **Comprehensive Review:** A detailed analysis of representative works within each category of the taxonomy, explaining how they utilize MLLMs for temporal grounding.
3.  **Resource Compilation:** An overview of benchmark datasets (e.g., Charades-STA, ActivityNet-Captions) and evaluation metrics.
4.  **Performance Analysis:** Comparative analysis of empirical results across zero-shot and fine-tuning settings for tasks like Moment Retrieval, Dense Captioning, and Highlight Detection.
5.  **Future Directions:** Identification of limitations in training efficiency, temporal representation, and multimodal integration, with proposed solutions like reinforcement learning and adaptive token selection.

    Key findings suggest that **Pretraining (PT)** approaches generally excel in zero-shot generalization due to large-scale data exposure, while **Fine-Tuning (FT)** approaches can achieve superior task-specific performance. **Training-Free (TF)** methods offer a lightweight alternative by leveraging off-the-shelf models without parameter updates.

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts
To understand this paper, one must grasp the following fundamental concepts:

*   **Video Temporal Grounding (VTG):** This is the task of locating a specific time interval (start and end timestamps) within an untrimmed video that corresponds to a natural language query. For example, finding the exact moment in a movie where "the hero jumps over the fence."
*   **Multimodal Large Language Models (MLLMs):** These are advanced AI models that extend traditional Large Language Models (LLMs) like GPT-4 or Llama by integrating the ability to process and understand other modalities, such as images and video. They typically consist of a vision encoder (to convert video frames into features), an adapter (to align visual features with the language model's space), and the LLM itself (for reasoning and generation).
*   **Zero-Shot Learning:** A model's ability to perform a task without having seen any specific examples of that task during training. It relies entirely on the knowledge acquired during its general pretraining phase.
*   **Fine-Tuning:** The process of taking a pre-trained model and training it further on a smaller, specific dataset to adapt its knowledge to a particular task or domain.
*   **Token Budget:** LLMs have a limit on the number of "tokens" (units of text/feature) they can process at once (context window). Video data is dense, so converting video frames into tokens consumes this budget rapidly, requiring efficient compression strategies.
*   **Moment Retrieval (MR):** A specific VTG task where the goal is to retrieve the single best-matching video segment for a text query.
*   **Dense Video Captioning (DC):** A task that involves generating multiple text descriptions for all events occurring in a video, along with their timestamps.
*   **Video Highlight Detection (HD):** Identifying the most interesting or salient segments in a video, often corresponding to a query.
*   **Grounded Video Question Answering (GQA):** Answering a question about a video and providing the timestamp evidence for where the answer can be found in the video.

## 3.2. Previous Works
The paper situates itself within the evolution from traditional VTG methods to MLLM-based approaches.

*   **Traditional VTG Methods:** Early works relied on specific deep learning architectures like **Moment Alignment Network (MAN)** or **VLANet**. These often used manually designed proposal generation mechanisms or simple temporal boundary regression. They faced limitations in bridging semantic gaps between vision and language and had poor generalization capabilities.
*   **General Video-Language Models:** The rise of models like **Flamingo**, **BLIP-2**, and **LLaVA** established powerful foundations for cross-modal understanding. These models introduced architectures like gated cross-attention and Q-Formers to align visual and textual features.
*   **VTG-MLLMs:** The current wave of research, surveyed in this paper, builds upon these general MLLMs but specializes them for temporal reasoning. Representative works include **TimeChat**, **VTimeLLM**, and **Momentor**, which introduce specific mechanisms for handling time, such as explicit timestamp embeddings or multi-stage training pipelines.

## 3.3. Technological Evolution
The field has evolved from:
1.  **Proposal-based methods:** Generating candidate segments and ranking them (slow, rigid).
2.  **Anchor-free/Regression methods:** Directly predicting boundaries (often lacked interpretability).
3.  **Transformer-based methods:** Using attention mechanisms for better alignment.
4.  **MLLM-based methods (Current State):** Leveraging the vast world knowledge and reasoning capabilities of LLMs to treat VTG as a sequence-to-sequence problem or a reasoning task. This paper focuses on categorizing this latest era.

## 3.4. Differentiation Analysis
This survey differentiates itself from previous works by focusing exclusively on the intersection of VTG and MLLMs. Unlike general VLM surveys, it dives deep into **temporal-specific** challenges (e.g., how to inject time tokens, how to compress long video features without losing temporal cues). It introduces a unique **3D taxonomy** (Roles, Training, Features) that is more granular than the typical "architecture vs. dataset" split found in other surveys.

# 4. Methodology

Since this is a survey paper, the "Methodology" section refers to the **analytical framework** (Taxonomy) the authors use to classify and explain existing VTG-MLLM methods.

## 4.1. Principles
The core principle of the authors' methodology is a **progressive, three-dimensional taxonomy**. This allows for a structured analysis of how MLLMs are utilized for temporal grounding. The dimensions are:
1.  **Functional Roles:** What does the MLLM *do*? (Facilitate or Execute).
2.  **Training Paradigms:** How is the model *learned*? (Pretraining, Fine-Tuning, Training-Free).
3.  **Video Feature Processing:** How is the video *represented*? (Visual and Temporal features).

## 4.2. Core Methodology In-depth (Layer by Layer)

### 4.2.1. Dimension 1: Functional Roles of MLLMs
This dimension classifies methods based on the architectural positioning of the MLLM within the VTG pipeline.

#### Facilitators
In this role, the MLLM acts as an intermediary, converting complex video data into structured text to help downstream modules. It does not directly predict the time; it generates descriptions.

The process is formalized as a conditional generation problem:
$$
T=\text{MLLM}_{\text{facilitator}}(V),
$$
where $V$ denotes the input video and $T$ represents the generated textual descriptions.

*   **$V$ (Input Video):** The raw video frames fed into the model.
*   **$T$ (Textual Output):** The generated description, which can be used to create training data (Dataset Construction) or enhance visual representations (Expert Module Integration).

    For example, a method might use an MLLM to generate a caption for every 5-second clip. Then, a simpler text-matching algorithm finds which caption best matches the user's query.

#### Executors
In this role, the MLLM is the central engine. It directly performs the core VTG task, formulating it as an end-to-end sequence-to-sequence prediction.

The formal definition is:
$$
Y = \operatorname {M L L M} _ {\text {e x e c u t o r}} (V, Q, \tau),
$$
where $V$ denotes the input video stream, $Q$ is the textual query, and $\tau$ optionally encapsulates temporal priors. The output $Y$ represents predicted answers, timestamps, or task-specific tokens.

*   **$Q$ (Query):** The natural language question or description from the user.
*   **$\tau$ (Temporal Priors):** Optional hints about time, such as "focus on the first half of the video."
*   **$Y$ (Output):** The final result, e.g., "The event happens from 10.5s to 15.2s."

    The paper notes that standard MLLMs often struggle here because they treat video as a "bag of features" (ignoring order). To fix this, "Executor" methods use **Architectural Enhancements** (like adding timestamp tokens) or **Training Optimization** (like Reinforcement Learning).

### 4.2.2. Dimension 2: Training Paradigms
This dimension distinguishes methods based on how they are adapted for the VTG task.

#### Pretraining VTG-MLLMs
This paradigm aims to equip models with robust temporal reasoning via large-scale supervised learning. The objective is to minimize the pretraining loss over a dataset $\mathcal{D}$:

$$
\mathcal{L}_{\text{pretrain}}=\sum_{(V,T)\in\mathcal{D}}\mathcal{L}_{\text{gen}}(T\mid V,P).
$$

*   **$\mathcal{D}$ (Dataset):** A large collection of videos and their corresponding temporal annotations (e.g., timestamps).
*   **$T$ (Target):** The ground truth temporal annotation or description.
*   **$P$ (Prompt):** The textual instruction guiding the model.
*   **$\mathcal{L}_{\text{gen}}$ (Generation Loss):** The loss function (typically cross-entropy) measuring the difference between the model's prediction and the target $T$.

    This approach relies on creating high-quality temporal datasets (like TimeIT or VTG-IT-120K) and often uses multi-stage training (coarse to fine) or Reinforcement Learning (RL) to optimize specific metrics like IoU.

#### Fine-Tuning VTG-MLLMs
This is a more computationally efficient approach using smaller, task-specific datasets.
*   **Direct Fine-Tuning:** Adapting a general MLLM directly for VTG (e.g., SeViLA, LLaVA-MR).
*   **Offline Textualization:** Using the MLLM statically to generate text descriptions, which are then used by a separate, traditional VTG model.

#### Training-Free VTG-MLLMs
These methods bypass training entirely, leveraging off-the-shelf models for inference. They often use **Feature Similarity Matching** to find the best span.

The objective is to find the span $s^{*}$ that maximizes similarity:
$$
s^{*}=\operatorname*{arg\,max}_{s_{i}\in\mathcal{S}}\text{sim}(E_{Q}(\mathbf{q}),E_{V}(\mathbf{v_{s_{i}}})),
$$
where $\mathcal{S}=\{s_{1},s_{2},\ldots,s_{N}\}$ denotes the set of candidate video spans, $E_{Q}(\cdot)$ and $E_{V}(\cdot)$ are frozen encoders for the query and video, and $\text{sim}(\cdot,\cdot)$ denotes a similarity function.

*   **$\mathcal{S}$ (Candidate Spans):** A set of possible time intervals (e.g., sliding windows over the video).
*   **$E_{Q}$ (Query Encoder):** A model that converts the text query into a vector.
*   **$E_{V}$ (Video Encoder):** A model that converts a video span into a vector.
*   **$\text{sim}$ (Similarity):** A function like cosine similarity to compare the two vectors.

### 4.2.3. Dimension 3: Video Feature Processing
This dimension deals with the technical challenge of fitting video data into the LLM's limited context window.

#### Efficient Visual Feature Handling
To handle dense video data, methods use compression. One strategy is **Learnable Token-Based Compression**, which aggregates raw features using trainable tokens.

Formally, the compressed representation $\mathbf{C}$ is obtained by:
$$
\mathbf{C}=f_{\text{compress}}(\mathbf{Q},\mathbf{V};\theta)
$$
where $\mathbf{Q}$ denotes a set of trainable tokens, $\mathbf{V}$ represents raw visual features, and $\theta$ represents learnable parameters.

*   **$\mathbf{Q}$ (Query Tokens):** Learnable vectors that act as "questions" to extract information from the video features.
*   **$\mathbf{V}$ (Visual Features):** The high-dimensional output of the vision encoder.
*   **$\theta$ (Parameters):** The weights of the compression network.

    Other strategies include **Pooling-Based Compression** (averaging features) and **Coarse-to-Fine Progressive Refinement** (iteratively zooming in on relevant parts).

#### Temporal Representation and Modeling
To ensure the model understands *when* things happen, temporal information must be encoded.

**Explicit Modeling** involves directly adding time information.
*   **Temporal Embedding:** Augmenting visual tokens with time vectors.
    $$
    \mathbf{v}_{i}^{{}^{\prime}}=\mathbf{v}_{i}+\mathbf{e}_{t_{i}}.
    $$
    *   **$\mathbf{v}_{i}$:** The original visual token for frame $i$.
    *   **$\mathbf{e}_{t_{i}}$:** The temporal embedding corresponding to the time of frame $i$.
    *   **$\mathbf{v}_{i}^{{}^{\prime}}$:** The time-aware visual token.

*   **Token Concatenation:** Adding timestamp text directly to the input sequence.
    $$
    \mathbf{S}_{input}=\text{Concat}(\mathbf{S}_{P},\mathbf{S}_{V},\mathbf{S}_{T}).
    $$
    *   **$\mathbf{S}_{P}$:** Prompt tokens.
    *   **$\mathbf{S}_{V}$:** Visual tokens.
    *   **$\mathbf{S}_{T}$:** Tokenized timestamps (e.g., the text "10.5s").

        **Implicit Modeling** relies on the LLM's reasoning or feature conditioning.
*   **Feature Infusion:** Conditioning the feature extractor on time descriptions.
    $$
    \mathbf{F}_{infused}=\text{Extractor}(\mathbf{V}_{raw},\mathbf{T}_{desc};\theta),
    $$
    where $\text{Extractor}$ (e.g., a Q-Former) processes raw video features $\mathbf{V}_{raw}$ conditioned on a temporal descriptor $\mathbf{T}_{desc}$ (e.g., "This frame is sampled at 2s").

    *   **$\mathbf{V}_{raw}$:** Raw visual features.
    *   **$\mathbf{T}_{desc}$:** A text description of the time context.
    *   **$\mathbf{F}_{infused}$:** The output features infused with temporal context.

        The following figure (Figure 3 from the original paper) illustrates the overall taxonomy structure:

        ![img-5.jpeg](images/6.jpeg)
        *该图像是示意图，展示了VTG-MLLMs的分类，包括三个主要维度：功能角色（促进者/执行者）、训练范式（预训练/微调/训练无关）和特征处理技术（视觉特征/时间特征），每个维度都有不同的子类，反映了该领域采用的多样化策略。*

The following figure (Figure 4 from the original paper) visualizes the difference between Facilitators and Executors:

![img-6.jpeg](images/7.jpeg)
*该图像是一个示意图，展示了多模态大语言模型在视频描述生成中的应用流程。图中显示了一名穿黑色马甲的人正在进行清扫活动，并将清理结果通过查询、调整和筛选过程反馈至专家模块。*

![img-7.jpeg](images/8.jpeg)
*该图像是一个示意图，展示了多模态大语言模型在处理查询时如何结合视频信息。图中显示了视频帧的提取以及与查询的关联，通过一个例子说明了答案的形成过程。*

The following figure (Figure 5 from the original paper) illustrates the strategies for handling visual features:

![img-8.jpeg](images/9.jpeg)
*该图像是一个示意图，展示了视频处理中的不同步骤，包括采样、编码以及视觉和可学习标记的合并。图中左侧为视频示例，右侧依次展示了视觉标记、可学习标记和压缩视觉标记的过程。*

![img-9.jpeg](images/10.jpeg)
*该图像是示意图，展示了视频处理的流程。图中包括视频输入、编码、生成视觉标记、池化以及压缩后的视觉标记。整个过程中从原始视频中提取出关键信息。*

![img-10.jpeg](images/11.jpeg)
*该图像是一个示意图，展示了视频处理中的逐步细化过程。图中包含视频输入，通过采样和编码生成粗细阶段视觉标记，并利用 LLM 进行分段处理，最后经过进一步采样和编码输出细化阶段视觉标记。*

The following figure (Figure 6 from the original paper) illustrates the strategies for temporal feature modeling:

![img-11.jpeg](images/12.jpeg)
*该图像是一个示意图，展示了如何通过大型语言模型理解视觉信息。图中包含视觉编码器和标记器的结构，用于处理视频帧和用户提示。*

![img-12.jpeg](images/13.jpeg)
*该图像是一个示意图，展示了大型语言模型如何处理信息。图中显示了时间戳、视频帧以及用户提示的关系，视觉编码器的作用被强调。回答部分提到清洁的过程所需的时间从 35 秒到 54 秒。*

![img-13.jpeg](images/14.jpeg)
*该图像是一个示意图，展示了如何将视频帧输入到大型语言模型中。该模型的处理包括视觉适配器和视觉编码器，最终输出与用户提问相关的答案。*

![img-14.jpeg](images/15.jpeg)
*该图像是示意图，展示了大语言模型如何通过视觉编码器和图像 Q-Former 处理视频帧以生成用户提示的答案。图中包含的关键内容包括时间戳及提示问题结构，表明处理过程的流程与节点。*

# 5. Experimental Setup

## 5.1. Datasets
The survey evaluates models on several standard benchmarks to validate their temporal grounding capabilities.

*   **Charades-STA:** Derived from the Charades dataset, this is used for **Moment Retrieval (MR)**. It contains ~6.7k videos of indoor daily activities with ~16.1k query-moment pairs. It is suitable for action-centric grounding.
*   **ActivityNet-Captions:** An extension of ActivityNet, used for **Dense Video Captioning (DC)** and MR. It has ~15k videos with multiple temporally localized events per video. It evaluates complex temporal structures.
*   **YouCook2:** A dataset of instructional cooking videos used for **DC**. It contains 2k long videos with step-level imperative sentences.
*   **QVHighlights:** Designed for **Video Highlight Detection (HD)**. It contains ~10.1k YouTube videos. It allows for multiple disjoint moments per query.
*   **NExT-GQA:** Extends NExT-QA for **Grounded Video Question Answering (GQA)**. It requires answering questions and providing temporal evidence.

    The following are the results from Table 1 of the original paper:

    | Dataset | Year | Task | #Videos | Duration / Video | Duration / Moment | #Queries | #Words / Query |
    | --- | --- | --- | --- | --- | --- | --- | --- |
    | Charades-STA [148] | 2017 | MR | 6,672 | 0.5min | 8.1s | 16,128 | 7.2 |
    | ActivityNet-Captions [7] | 2017 | MR & DC | 14,926 | 1.96min | 36.2s | 71,957 | 14.8 |
    | YouCook2 [149] | 2017 | DC | 2,000 | 5.26min | - | 15,433 | 8.8 |
    | QVHighlights [54] | 2021 | MR & HD | 10,148 | 2.5min | 24.6s | 10,310 | 11.3 |
    | NExT-GQA [11] | 2023 | GQA | 1,557 | 0.70min | 6.92s | 8,911 | - |

## 5.2. Evaluation Metrics
The paper utilizes various metrics to assess performance across different tasks.

**For Video Moment Retrieval (MR):**
*   **Mean Intersection over Union (mIoU):**
    *   **Conceptual Definition:** Calculates the average overlap between the predicted temporal interval and the ground truth interval. It measures localization accuracy.
    *   **Mathematical Formula:** $\text{mIoU} = \frac{1}{N} \sum_{i=1}^{N} \frac{| \hat{t}_i \cap t_i |}{| \hat{t}_i \cup t_i |}$
    *   **Symbol Explanation:** $N$ is the number of test samples. $\hat{t}_i$ is the predicted interval for sample $i$. $t_i$ is the ground truth interval. $| \cdot |$ denotes the length of the interval.
*   **Recall at Rank n (`R@n`):**
    *   **Conceptual Definition:** The percentage of test samples where the correct ground truth appears in the top-$n$ retrieved results, given a minimum IoU threshold (e.g., 0.5).
    *   **Mathematical Formula:** `R@n, IoU=m = \frac{|\{i : \max_{j \in \text{Top}_n(i)} \text{IoU}(\hat{t}_j, t_i) \geq m\}|}{N}`
    *   **Symbol Explanation:** $\text{Top}_n(i)$ are the top $n$ predictions for sample $i$. $m$ is the IoU threshold.

**For Dense Video Captioning (DC):**
*   **SODA_c:**
    *   **Conceptual Definition:** A metric that assesses the structural alignment between generated captions and temporal segments, focusing on event segmentation coherence.
*   **METEOR & CIDEr:**
    *   **Conceptual Definition:** Standard machine translation metrics adapted to image/video captioning. They measure the n-gram overlap between the generated caption and the reference captions, rewarding semantic similarity.
*   **F1 Score:**
    *   **Conceptual Definition:** The harmonic mean of precision and recall, measuring the coverage and relevance of the predicted events.

**For Video Highlight Detection (HD):**
*   **Mean Average Precision (mAP):**
    *   **Conceptual Definition:** Computes the area under the Precision-Recall curve at various IoU thresholds. It evaluates the model's ability to rank and localize highlights accurately.
*   **HIT@1:**
    *   **Conceptual Definition:** The proportion of instances where the top-ranked highlight prediction matches the ground truth.

**For Grounded Video Question Answering (GQA):**
*   **Acc@QA:**
    *   **Conceptual Definition:** The percentage of correctly answered questions, regardless of temporal grounding accuracy.
*   **Acc@GQA:**
    *   **Conceptual Definition:** The percentage of correctly answered questions *where* the predicted temporal segment also achieves a sufficient overlap (e.g., IoP $\ge$ 0.5) with the ground truth evidence.

## 5.3. Baselines
The survey compares a wide range of state-of-the-art baselines, categorized by their training paradigms (Pretraining, Fine-Tuning, Training-Free). Representative baselines include **Time-R1**, **VideoMind**, **TRACE**, **VTimeLLM**, **LLaVA-MR**, and **Mr.BLIP**. These are chosen because they represent the cutting-edge of VTG-MLLM research across the proposed taxonomy dimensions.

# 6. Results & Analysis

## 6.1. Core Results Analysis
The experimental results demonstrate that **Pretraining (PT)** approaches generally exhibit strong zero-shot performance due to their exposure to large-scale, diverse temporal data. Specifically, models like **Time-R1** and **VideoMind** achieve state-of-the-art results in zero-shot settings, likely due to their innovative use of Reinforcement Learning and Chain-of-LoRA strategies, respectively.

In **Fine-Tuning (FT)** settings, models like **LLaVA-MR** and **Mr.BLIP** achieve competitive or even results superior to PT methods on specific benchmarks like Charades-STA. This suggests that direct supervision on the target task is highly effective for refining temporal boundaries.

**Training-Free (TF)** methods, such as **TFVTG** and **DeVi**, show surprisingly strong performance, particularly in zero-shot moment retrieval and grounded QA. This validates the effectiveness of leveraging powerful off-the-shelf MLLMs for semantic understanding without the computational cost of training.

## 6.2. Data Presentation (Tables)

### Zero-Shot Performance

The following are the results from Table 2 of the original paper (Zero-shot performance on Video Moment Retrieval):

| Method | Paradigm | Charades-STA [148] | | | | ActivityNet-Captions [7] | | | |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | | mIoU | R@0.3 | R@0.5 | R@0.7 | mIoU | R@0.3 | R@0.5 | R@0.7 |
| Time-R1 [124] | PT | - | 78.1 | 60.8 | 35.3 | - | - | - | - |
| VideoMind [35] | PT | 50.2 | 73.5 | 59.1 | 31.2 | 33.3 | 48.4 | 30.3 | 15.7 |
| TimeMarker [114] | PT | 48.4 | 73.5 | 51.9 | 26.9 | - | - | - | - |
| VideoChat-T [33] | PT | - | 69.9 | 48.7 | 24.0 | - | - | - | - |
| LLaVA-ST [113] | PT | 42.4 | 63.1 | 44.8 | 23.4 | - | - | - | - |
| MeCo [123] | PT | - | - | 44.4 | 17.5 | - | - | - | - |
| E.T.Chat [51] | PT | - | - | 43.2 | 19.4 | - | - | - | - |
| VideoExpert [125] | PT | 41.1 | 61.5 | 40.3 | 20.9 | - | - | - | - |
| TRACE [31] | PT | - | - | 40.3 | 19.4 | 39.0 | - | 37.7 | 24.0 |
| VideoChat-TPO [121] | PT | 38.1 | 58.3 | 40.2 | 18.4 | - | - | - | - |
| MLLM-TA [104] | PT | - | - | 37.9 | 18.1 | - | - | 27.6 | 18.3 |
| Ground-VideoLLM [34] | PT | 36.8 | 54.2 | 36.4 | 19.7 | 36.1 | 46.2 | 30.3 | 19.0 |
| VTG-LLM [108] | PT | - | - | 33.8 | 15.7 | - | - | - | - |
| TPE-VLLM [120] | PT | 34.7 | 55.5 | 33.1 | 14.7 | 36.1 | 50.4 | 35.4 | 19.2 |
| TimeChat [27] | PT | - | - | 32.2 | 13.4 | - | - | - | - |
| HawkEye [32] | PT | 33.7 | 50.6 | 31.4 | 14.5 | 32.7 | 49.1 | 29.3 | 10.7 |
| TemporalVLM [118] | PT | - | - | 30.1 | 13.2 | - | - | - | - |
| GroundingGPT [109] | PT | - | - | 29.6 | 11.9 | - | - | - | - |
| VTimeLLM [26] | PT | 31.2 | 51.0 | 27.5 | 11.4 | 30.4 | 44.0 | 27.8 | 14.3 |
| Momentor [28] | PT | 28.5 | 42.6 | 26.6 | 11.6 | 29.3 | 42.9 | 23.0 | 12.4 |
| TFVTG [92] | TF | 44.5 | 67.0 | 50.0 | 24.3 | 34.1 | 49.3 | 27.0 | 13.4 |
| VTG-GPT [94] | TF | 39.8 | 59.5 | 43.7 | 25.9 | 30.5 | 47.1 | 28.3 | 12.8 |
| Moment-GPT [101] | TF | 36.5 | 58.2 | 38.4 | 21.6 | 30.8 | 48.1 | 31.1 | 14.9 |
| ChatVTG [29] | TF | 34.9 | 52.7 | 33.0 | 15.9 | 27.2 | 40.7 | 22.5 | 9.4 |

The following are the results from Table 3 of the original paper (Zero-Shot performance on Dense Video Captioning):

| Method | Paradigm | ActivityNet-Captions [7] | | | | YouCook2 [149] | | |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | | SODA_c | CIDEr | METEOR | F1 Score | SODA_c | CIDEr | F1 Score |
| TRACE [31] | PT | 6.0 | 25.9 | 6.4 | 39.3 | 2.2 | 8.1 | 22.4 |
| Ground-VideoLLM [34] | PT | 6.0 | - | 6.8 | - | - | - | - |
| VTimeLLM [26] | PT | 5.8 | 27.6 | 6.8 | - | 0.9 | 3.4 | - |
| VideoExpert [125] | PT | - | - | - | - | 2.1 | 6.0 | - |
| VTG-LLM [108] | PT | 5.1 | 20.7 | 5.9 | 34.8 | 1.5 | 5.0 | 17.5 |
| TimeChat [27] | PT | 4.7 | 19.0 | 5.7 | 36.9 | 1.2 | 3.4 | 12.6 |
| Momentor [28] | PT | 2.3 | 14.9 | 4.7 | - | - | - | - |
| TemporalVLM [118] | PT | - | - | - | - | 1.2 | 3.7 | 13.1 |

The following are the results from Table 4 of the original paper (Zero-Shot performance on Video Highlight Detection):

| Method | Paradigm | mAP | HIT@1 |
| --- | --- | --- | --- |
| VideoExpert [125] | PT | 35.8 | 52.7 |
| TRACE [31] | PT | 26.8 | 42.7 |
| VideoChat-T [33] | PT | 26.5 | 54.1 |
| MLLM-TA [104] | PT | 19.2 | 31.8 |
| VTG-LLM [108] | PT | 16.5 | 33.5 |
| TemporalVLM [118] | PT | 16.4 | 31.3 |
| TimeChat [27] | PT | 14.5 | 23.9 |
| Momentor [28] | PT | 7.6 | - |

The following are the results from Table 5 of the original paper (Zero-Shot performance on Grounded Video QA):

| Method | Paradigm | mIoP | IoP@0.3 | IoP@0.5 | mIoU | IoU@0.3 | IoU@0.5 | Acc@GQA | Acc@QA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeVi [30] | TF | 39.3 | - | 37.9 | 22.3 | - | 17.4 | 28.0 | 71.6 |
| VideoMind [35] | PT | 39.0 | 56.0 | 35.3 | 31.4 | 50.2 | 25.8 | 28.2 | - |
| VideoChat-TPO [121] | PT | 35.6 | 47.5 | 32.8 | 27.7 | 41.2 | 23.4 | 25.5 | - |
| VideoExpert [125] | PT | 34.6 | 45.3 | 29.3 | 27.9 | 41.0 | 22.4 | 21.6 | 71.1 |
| HawkEye [32] | PT | - | - | - | 25.7 | 37.0 | 19.5 | - | - |
| Grounded-VideoLLM [34] | PT | 34.5 | 42.6 | 34.4 | 21.1 | 30.2 | 18.0 | 26.7 | - |
| SeViLA [102] | PT | 29.5 | 34.7 | 22.9 | 21.7 | 29.2 | 13.8 | 16.6 | 68.1 |
| VTimeLLM [26] | PT | 27.9 | 30.3 | 23.8 | 18.3 | 27.7 | 14.1 | 12.7 | - |

### Fine-Tuning Performance

The following are the results from Table 6 of the original paper (Fine-Tuning performance on Video Moment Retrieval):

| Charades-STA [148] | | | |
| --- | --- | --- | --- |
| Method | Paradigm | mIoU | R@0.5 | R@0.7 |
| LLaVA-MR [105] | FT | 59.8 | 70.7 | 49.6 |
| Mr.BLIP [117] | FT | 58.6 | 69.3 | 49.3 |
| VideoLights [97] | FT | 52.9 | 62.0 | 41.1 |
| ReCorrect [100] | FT | 48.7 | 54.4 | 31.1 |
| LMR [99] | FT | - | 55.9 | 35.2 |
| LLaViLo [103] | FT | - | 55.7 | 33.4 |
| Time-R1 [124] | PT | - | 72.2 | 50.1 |
| VideoChat-R1 [126] | PT | 60.8 | 71.7 | 50.2 |
| VideoChat-T [33] | PT | - | 67.1 | 43.0 |
| VideoChat-TPO [121] | PT | 55.0 | 65.0 | 40.7 |
| SpaceVLLM [122] | PT | - | 63.6 | 38.5 |
| TRACE [31] | PT | - | 61.7 | 41.4 |
| VideoExpert [125] | PT | 52.2 | 60.8 | 36.5 |
| HawkEye [32] | PT | 49.3 | 58.3 | 28.8 |
| VTG-LLM [108] | PT | - | 57.2 | 33.4 |
| TemporalVLM [118] | PT | - | 54.5 | 29.0 |
| MLLM-TA [104] | PT | - | 48.9 | 25.3 |

[TimeChat [27] | PT | - | 46.7 | 23.7 |

The following are the results from Table 7 of the original paper (Fine-Tuning performance on Dense Video Captioning):

| Method | Paradigm | SODA_c | CIDEr | F1 Score |
| --- | --- | --- | --- | --- |
| TRACE [31] | PT | 6.7 | 35.5 | 31.8 |
| VideoExpert [125] | PT | 4.2 | 18.7 | - |
| VTG-LLM [108] | PT | 3.6 | 13.4 | 20.6 |
| TimeChat [27] | PT | 3.4 | 11.0 | 19.5 |
| TemporalVLM [118] | PT | 3.4 | 13.2 | 20.0 |

The following are the results from Table 8 of the original paper (Fine-Tuning performance on Video Highlight Highlight Detection):

| Method | Paradigm | mAP | HIT@1 |
| --- | --- | --- | --- |
| VideoChat-TPO [121] | PT | 38.8 | 66.2 |
| VideoExpert [125] | PT | 36.1 | 61.0 |
| TRACE [31] | PT | 31.8 | 51.5 |
| VideoChat-T [33] | PT | 27.0 | 55.3 |
| TemporalVLM [118] | PT | 25.1 | 43.0 |
| VTG-LLM [108] | PT | 24.1 | 41.3 |
| MLLM-TA [104] | PT | 23.9 | 40.1 |
| TimeChat [27] | PT | 21.7 | 37.9 |

## 6.3. Ablation Studies / Parameter Analysis
As a survey paper, this work does not conduct its own ablation studies. However, it summarizes the findings from the surveyed papers regarding key components.
*   **Token Budget:** Studies generally show that aggressive pooling or learnable compression is necessary to handle long videos, but excessive compression hurts fine-grained localization.
*   **Temporal Encoding:** Explicit temporal embeddings (like adding time tokens) generally outperform implicit methods for tasks requiring precise second-level accuracy.
*   **Training Strategy:** Multi-stage training (alignment -> instruction tuning -> boundary refinement) consistently yields better results than single-stage training.

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary
The survey provides a comprehensive review of the **VTG-MLLM** landscape. It establishes that MLLMs have successfully transformed Video Temporal Grounding from a task of specific matching to a task of advanced reasoning. The proposed **three-dimensional taxonomy** (Functional Roles, Training Paradigms, Video Feature Processing) effectively categorizes the diverse approaches in this field. The analysis reveals that while Pretraining approaches offer superior generalization, Fine-Tuning and Training-Free methods provide viable, often more efficient paths for specific applications. The survey highlights the importance of efficient feature compression and explicit temporal modeling for achieving state-of-the-art performance.

## 7.2. Limitations & Future Work
The authors identify several critical limitations:
1.  **Training Paradigms:** Fine-tuning and training-free methods are capped by the capabilities of their base models. Future work should focus on better pretraining objectives and the use of **Reinforcement Learning (RL)** to sharpen temporal skills beyond standard Supervised Fine-Tuning.
2.  **Feature Representation:** The conflict between dense video data and limited token budgets remains unresolved. Future work should explore **adaptive token selection** and **hierarchical aggregation** to preserve fine-grained cues without overwhelming the context window.
3.  **Temporal Modeling:** There is no consensus on the best way to represent time (absolute vs. relative, explicit vs. implicit). Future research needs unified temporal encoding mechanisms that capture both duration and causal order.
4.  **Multimodal Integration:** Most current work ignores audio. Future models should integrate audio-visual signals, as sound (speech, footsteps) provides precise temporal markers that can resolve visual ambiguity.

## 7.3. Personal Insights & Critique
This survey is a timely and valuable resource given the explosive growth of MLLMs. The 3D taxonomy is intuitive and helps organize a chaotic field.

**Inspirations:**
*   The distinction between **Facilitators** and **Executors** is particularly insightful. It suggests that for some applications, we don't need a monolithic model that does everything; a "textualization" step followed by simple retrieval might be more efficient and interpretable.
*   The success of **Training-Free** methods is surprising. It implies that the semantic representations in current off-the-shelf MLLMs are already rich enough that the main bottleneck is often just the *mechanism* of accessing and comparing these representations, rather than a lack of knowledge.

**Potential Issues:**
*   The field seems to be fragmenting into many specific architectural tweaks (e.g., specific types of time tokens, specific compression modules). While the survey categorizes them, it highlights a lack of a "standard" way to do VTG with MLLMs yet.
*   **Evaluation Bias:** Many benchmarks rely on mIoU. While important, this metric might not fully capture the "reasoning" aspect that MLLMs are supposed to bring. A model might get the time slightly wrong (low IoU) but understand the complex causal chain of events perfectly. Future metrics might need to weigh reasoning accuracy alongside temporal precision.

**Future Value:**
This taxonomy will likely serve as a standard framework for future papers to position themselves. The identified gap in **audio-visual integration** is a clear call to action for the next generation of research.