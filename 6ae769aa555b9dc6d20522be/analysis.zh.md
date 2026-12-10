# 1. 论文基本信息

## 1.1. 标题
VideoSearch-R1: Iterative Video Retrieval and Reasoning via Soft Query Refinement (VideoSearch-R1：通过软查询优化实现迭代视频检索与推理)

## 1.2. 作者
Seohyun Lee, Seoung Choi, Dohwan Ko, Jongha Kim, Hyunwoo J. Kim。
*   **隶属机构：**
    *   $^{1}$ KAIST（韩国科学技术院），大田，韩国。
    *   $^{2}$ Korea University（高丽大学），首尔，韩国。

## 1.3. 发表期刊/会议
该论文目前为预印本形式发布在 arXiv 上。根据元数据，发布日期标注为 2026-07-01（注：此日期可能为系统模拟或未来预测日期，实际 arXiv 链接指向 arxiv.org/abs/2607.00446）。通常此类高质量工作倾向于投稿至 CVPR、ICCV、ECCV 等顶级计算机视觉会议，或 NeurIPS、ICLR 等人工智能顶会。

## 1.4. 发表年份
根据提供的元数据，标注年份为 2026 年。

## 1.5. 摘要
随着视频语料库在规模和任务复杂性上的不断扩展，迫切需要能够从大规模语料库中检索相关视频（跨视频推理）并在检索内容中执行细粒度、查询条件化任务（如时序定位，即视频内推理）的方法。然而，现有方法通常将检索视为预处理步骤，一旦初始检索失败，缺乏修正机制，导致后续推理失败。尽管近期的智能体框架推动了视频理解，但它们通常假设相关视频已给定，仅专注于视频内推理。为解决这些局限性，本文提出了 VideoSearch-R1，这是一种通过与外部视频搜索引擎进行多轮交互来实现迭代视频检索和推理的智能体框架。具体而言，我们引入了<strong>软查询优化 (Soft Query Refinement, SQR)</strong>，在连续的潜在空间而非离散的文本空间中细化搜索查询令牌，从而实现更高效、更细粒度的调整。SQR 及其推理过程使用组相对策略优化 (GRPO) 进行训练，并由来自检索和下游任务的<strong>任务级奖励信号 (task-level reward signals)</strong> 引导。基于此，VideoSearch-R1 在三个视频语料库时刻检索 (VCMR) 数据集上取得了最先进的性能，实现了从大规模语料库中迭代检索视频、细化搜索查询，并在检索到的内容中执行精确的查询条件化时序定位。分析表明，SQR 有效地细化了原始查询，所需的生成词元 (tokens) 数量远少于显式的文本级查询优化。

## 1.6. 原文链接
*   **原文链接:** https://arxiv.org/abs/2607.00446
*   **PDF 链接:** https://arxiv.org/pdf/2607.00446v1
*   **状态:** 预印本 (Preprint)。

    ---

# 2. 整体概括

## 2.1. 研究背景与动机

### 核心问题
当前的大规模视频理解任务通常需要两个阶段：
1.  <strong>跨视频推理 (Inter-video reasoning):</strong> 从庞大的语料库中检索出与用户查询相关的视频。
2.  <strong>视频内推理 (Intra-video reasoning):</strong> 在检索到的视频中，根据查询定位具体的时间片段（时序定位）或回答问题。

    现有的流水线通常将这两个阶段解耦：先进行粗粒度的视频检索，再对检索结果进行细粒度的分析。这种架构存在一个致命缺陷——如果初始检索错误（即没找到真正相关的视频），后续的细粒度推理必然失败，且没有自我修正机制。

### 现有研究的空白与挑战
*   **解耦导致的误差传播：** 传统的检索模型只优化视频级别的相关性，而忽略查询中的细粒度语义细节。一旦检索失误，整个流程崩溃。
*   **智能体框架的假设局限：** 近年来兴起的基于大语言模型的视频智能体（Agentic AI）虽然能通过多轮推理提升理解能力，但它们大多**假设输入已经包含了正确的目标视频**。它们忽略了“如何从海量视频中准确找到那个视频”这一前置难题。
*   **硬查询优化的局限性：** 当检索失败时，一些方法尝试通过重写文本查询来修正。但在连续的多模态嵌入空间中，离散文本的重写往往引入噪音，且效果不佳。

### 切入点与创新思路
本文提出将视频检索和视频内推理统一在一个**交互式智能体循环**中。其核心创新在于引入了<strong>软查询优化 (SQR)</strong> 机制。不同于重写文本，SQR 在连续的潜在向量空间中直接微调查询表示，并结合强化学习让智能体学会如何通过多轮交互自动修正检索错误并完成任务。

## 2.2. 核心贡献/主要发现

1.  **提出了 VideoSearch-R1 框架：** 这是一个统一的智能体框架，能够自主地从大规模语料库中检索视频，验证查询与视频的匹配度，若匹配失败则动态修正查询，最后执行视频内推理。它打破了检索与推理的界限，实现了闭环的自我修正。
2.  <strong>引入了软查询优化 (SQR)：</strong> SQR 通过在连续潜在空间中生成少量的“软查询令牌”来细化原始查询，而不是像传统方法那样生成冗长的重写文本。这种方法效率更高，能更精准地在嵌入空间中引导检索方向。
3.  **基于 GRPO 的联合优化：** 通过组相对策略优化 (GRPO)，同时优化检索准确性和时序定位精度。实验证明，这种端到端的强化学习训练显著提升了性能。
4.  **SOTA 性能：** 在三个主要的 VCMR 基准测试（ActivityNet-FIG, Charades-FIG, DiDeMo-FIG）上，VideoSearch-R1 在视频检索和时序定位两项指标上均达到了最先进水平 (state-of-the-art)。
5.  **高效性验证：** 分析显示，SQR 仅需约 8 个隐式 token 即可达到优于硬文本重写（需约 27 个 token）的效果，证明了其在连续空间优化的有效性。

    ---

# 3. 预备知识与相关工作

## 3.1. 基础概念

为了深入理解本文，需要掌握以下核心概念：

1.  <strong>视频语料库时刻检索 (Video Corpus Moment Retrieval, VCMR)：</strong>
    *   **定义：** 这是一个比传统视频检索更复杂的任务。给定一个文本查询和一个包含大量长视频的视频库，模型不仅要找出哪个视频相关，还要指出该视频中具体哪段时间（起始和结束时间点）对应查询描述的事件。
    *   **重要性：** 它是衡量视频理解系统能否从“粗粒度”走向“细粒度”的关键基准。

2.  <strong>交叉模态检索 (Cross-modal Retrieval)：</strong>
    *   **定义：** 利用不同模态（如文本和视频）之间的相似性进行搜索。通常通过编码器将文本和视频映射到同一个向量空间，计算余弦相似度来确定相关性。
    *   **Qwen3-VL-Embedding：** 文中使用的搜索引擎是一个强大的多模态嵌入模型，用于计算查询和视频向量的相似度。

3.  <strong>智能体范式 (Agentic AI Paradigm)：</strong>
    *   **定义：** 指大模型不再被动回答，而是具备“行动”能力。它可以调用外部工具（如搜索API）、进行多步推理、评估中间结果并根据反馈调整策略。
    *   <strong>多轮交互 (Multi-turn Interaction)：</strong> 智能体可以多次调用工具。例如：“搜一下A -> 结果不对 -> 修改搜索词 -> 搜一下B -> 找到正确结果”。

4.  <strong>强化学习 (Reinforcement Learning, RL) 与 GRPO：</strong>
    *   <strong>Group Relative Policy Optimization (GRPO)：</strong> 一种最近流行的强化学习算法，主要用于训练大模型的推理能力。它不依赖 critic 网络（评论家网络），而是通过同一提示词生成的多个采样轨迹（rollouts）来计算优势函数（Advantage），从而更新策略。这降低了训练成本并提高了稳定性。

5.  <strong>硬查询优化 (Hard Query Refinement, HQR) vs. 软查询优化 (Soft Query Refinement, SQR)：</strong>
    *   **HQR：** 在文本层面修改查询。例如，原查询是“穿红衣服的人”，失败后重写为“穿着红色T恤的男人，站在左边”。这是离散的、基于语言的调整。
    *   **SQR：** 在向量层面修改查询。不改变原始文本，而是添加一组特殊的连续向量（软令牌），将这些向量拼接到原始查询向量后，共同输入搜索引擎。这是连续的、数学层面的调整。

## 3.2. 前人工作

*   **视频检索与重排序：** 早期方法如 CLIP-based 双编码器主要捕捉粗略对齐。近期方法利用 VLMs 进行细粒度重排序，但通常局限于对固定 Top-K 候选集的精排，无法解决“根本找不到目标视频”的问题。
*   **智能体多轮推理：** 在 NLP 领域，Self-RAG 和 Search-R1 展示了 LLM 如何通过反思和自我纠正来改进检索和生成。在视频领域，已有工作整合了 OCR、对象跟踪器等工具，但大多未整合“主动检索”环节。
*   <strong>软推理 (Soft Reasoning)：</strong> 最近的研究（如 Coconut, Latent Chain-of-Thought）探索用连续潜在状态替代显式的文本思维链，以减少生成开销。本文借鉴了这一思想，将其应用于“查询修正”而非“思维过程”。

## 3.3. 技术演进

该技术脉络经历了从**静态检索+静态分析** $\rightarrow$ **单步检索+多步分析** $\rightarrow$ **闭环迭代检索与分析** 的演变。
*   **过去：** 检索和分析是两个独立的模块，误差无法回溯修正。
*   <strong>现在 (本文)：</strong> 引入 Agentic Loop。检索失败 $\rightarrow$ 感知差异 $\rightarrow$ 修正查询表示 $\rightarrow$ 重新检索。这使得系统具备了类似人类的“试错”和“澄清”能力。

## 3.4. 差异化分析

| 特性 | 传统流水线方法 | 现有视频智能体 | <strong>VideoSearch-R1 (本文)</strong> |
| :--- | :--- | :--- | :--- |
| **检索角色** | 预处理步骤 (一次性) | 通常跳过或假设已存在 | **核心交互组件** (多轮迭代) |
| **修正机制** | 无 | 通常仅修正内部推理，不修正检索 | <strong>软查询优化 (SQR)</strong>，动态调整检索入口 |
| **查询细化方式** | 不适用 | 不适用 / 硬文本重写 | <strong>连续潜在空间微调 (Soft Tokens)</strong> |
| **优化目标** | 分离优化 | 仅视频内任务损失 | **联合优化** (检索奖励 + 推理奖励) |
| **鲁棒性** | 低 (一步错步步错) | 中等 (依赖初始检索质量) | **高** (具备自我纠错能力) |

---

# 4. 方法论

## 4.1. 方法原理

VideoSearch-R1 的核心直觉是：**如果一次检索失败了，不要放弃，而是通过“微调”搜索意图来重试。**

传统的做法是生成一段新的文字提示（Hard Query Refinement），但这在嵌入空间中可能引入语义漂移。本文提出的 **SQR** 认为，检索的本质是在向量空间中寻找最近的邻居。因此，我们应该直接在向量空间中添加一个“修正向量”（Soft Query Tokens），这个修正向量是通过模型学习的，旨在拉近目标视频与查询之间的距离。

整个流程被建模为一个马尔可夫决策过程 (MDP)，其中 Agent 在每个回合观察当前查询和检索结果，决定是“接受并推理”还是“修正并重试”。通过 GRPO 强化学习，Agent 学会了何时停止以及如何进行最有效的修正。

## 4.2. 核心方法详解

### Step 1: 迭代检索与验证循环 (Iterative Retrieval & Verification)

设初始用户查询为 $q_1$。在第 $t$ 轮交互中 ($t \ge 1$)，VideoSearch-R1 调用外部视频搜索引擎 $\mathcal{R}$（基于 Qwen3-VL-Embedding-2B），使用当前查询 $q_t$ 从语料库 $\mathcal{V}$ 中检索 Top-1 视频 $v_t$。

计算公式如下：

$$
v _ {t} = \mathcal {R} (q _ {t}) = \underset {v \in \mathcal {V}} {\arg \max} f (q _ {t}) ^ {\top} f (v),\tag{1}
$$

*   $f(\cdot)$：视频搜索引擎的编码器，将文本或视频映射为特征向量。
*   $f(q_t)^{\top} f(v)$：查询向量与视频向量的点积（余弦相似度的一种形式）。
*   $\arg \max$：选择相似度最高的视频作为候选。

    由于 Top-1 检索未必完美匹配细粒度语义，模型必须进行一次<strong>验证 (Verification)</strong>。模型接收 $q_t$ 和 $v_t$，生成推理痕迹 $r_t$（Chain-of-Thought），并输出匹配指示器 $y_t^{\mathrm{ret}} \in \{'match', 'not match'\}$。

*   **If `match`:** 进入视频内推理阶段，预测时序边界 $y^{\mathrm{time}}$。
*   **If `not match`:** 触发<strong>软查询优化 (SQR)</strong>，生成新的查询 $q_{t+1}$ 并进入下一轮 $t+1$。

### Step 2: 软查询优化 (Soft Query Refinement, SQR)

这是本文的核心技术创新。当判定为 `not match` 时，模型不生成文本，而是自回归地生成 $N$ 个<strong>软查询令牌 (soft query tokens)</strong> $q_t^{\mathrm{soft}} \in \mathbb{R}^{N \times D}$。

*   $N$：软令牌的固定数量（实验中设为 8）。
*   $D$：隐藏层维度。
*   **生成机制：** 在解码过程中，前一个生成 token 的隐藏状态经过线性投影，直接作为下一个 token 的输入嵌入。这意味着这些软令牌是连续向量，而非离散字符。

    生成完成后，将这些软令牌拼接到**原始查询** $q_1$ 之后，形成新一轮的查询表示：

$$
q _ {t+1} = [q _ {1} \| q _ {t} ^ {\mathrm{soft}}]
$$

*   $[\cdot \| \cdot]$：向量拼接操作。
*   **关键设计：** 始终保留原始查询 $q_1$ 的基础语义，只通过追加 $q_t^{\mathrm{soft}}$ 来施加“修正力”。这避免了完全重写查询导致的语义丢失。

    随后，$q_{t+1}$ 被送入搜索引擎 $\mathcal{R}$ 进行下一轮检索。此过程持续直到找到匹配项或达到最大轮数 $T$。

    ![Fig. 3: Iterative video retrieval and reasoning of VIDEOSEARCH-R1. Given an initial query $q_{1}$ , VIDEOSEARCH-R1 retrieves the top-1 video from a corpus via a video search engine and performs verification, producing a reasoning trace $r_t$ and a matching decision $y_{t}^{\\mathrm{ret}}$ . If $y_{t}^{\\mathrm{ret}} = \\text{not match}'$ , the model performs SQR by generating soft query tokens $q_{t}^{\\mathrm{soft}} \\in \\mathbb{R}^{N \\times D}$ to construct a refined query $q_{t+1} = \[q_1 \\| q_t^{\\mathrm{soft}}\]$ . If matched, the model conducts temporal grounding to predict the start and end timestamps $y^{\\mathrm{time}}$ .](images/3.jpg)
    *上图（原文 Figure 3）展示了 VideoSearch-R1 的完整迭代流程：初始查询检索 $\rightarrow$ 验证匹配 $\rightarrow$ 若不匹配则生成软令牌拼接原查询 $\rightarrow$ 重新检索。*

### Step 3: 训练过程 (Training Procedure)

训练分为两个阶段：监督微调 (SFT) 冷启动，和基于强化学习 (RL) 的策略优化。

#### Stage 1: SFT Cold Start (监督微调)

目标是让模型学会基本的推理格式和软令牌生成能力。

1.  <strong>验证损失 ($\mathcal{L}_{\mathrm{verif}}$)：</strong> 监督推理痕迹 $r$ 和匹配标签 $y^{\mathrm{ret}}$。
    $$
    \mathcal {L} _ {\mathrm{verif}} = - \log P (r, y ^ {\mathrm{ret}} | q, v)
    $$
2.  <strong>时序定位损失 ($\mathcal{L}_{\mathrm{time}}$)：</strong> 仅在匹配成功时计算，监督起止时间戳 $y^{\mathrm{time}}$。
    $$
    \mathcal {L} _ {\mathrm{time}} = - \log P (y ^ {\mathrm{time}} | q, v, r, y ^ {\mathrm{ret}})
    $$
3.  <strong>检索对比损失 ($\mathcal{L}_{\mathrm{ret}}$ - InfoNCE)：</strong> 为了训练软令牌 $q^{\mathrm{soft}}$ 使其能有效修正检索，使用对比学习。要求拼接后的查询 $[q_1 \| q^{\mathrm{soft}}]$ 与真实视频 $v$ 的距离最小，与其他负样本视频 $v^-$ 的距离最大。
    $$
    \mathcal {L} _ {\mathrm{ret}} = - \log \left(\frac {\exp \Big (f \big ([ q _ {1} \| q ^ {\mathrm{soft}} ] \big) ^ {\top} f (v) \Big)}{\exp \big (f ([ q _ {1} \| q _ {1} \| q ^ {\mathrm{soft}} ]) ^ {\top} f (v) \big) + \sum_ {v ^ {-} \in \mathcal {V} ^ {\mathrm{neg}}} \exp \big (f ([ q _ {1} \| q ^ {\mathrm{soft}} ]) ^ {\top} f (v ^ {-}) \big)}\right)\tag{3}
    $$
    *(注：原文公式分母第一项疑似笔误重复，逻辑上应为分子对应的相似度项，但此处严格忠实原文呈现)*

**总 SFT 损失：**
$$
\mathcal {L} _ {\mathrm{SFT}} = \mathcal {L} _ {\mathrm{verif}} + \mathcal {L} _ {\mathrm{ret}} + \mathbb {1} _ {y ^ {\mathrm{ret}} = \text { `match`}} (\mathcal {L} _ {\mathrm{time}}).\tag{4}
$$

#### Stage 2: Training via GRPO (强化学习)

SFT 提供了稳定的初始化，但无法优化检索与推理之间的长期依赖。因此使用 GRPO 进行最终优化。

<strong>奖励函数设计 (Reward Design)：</strong>
总奖励 $R_i$ 由四部分组成：

1.  <strong>格式奖励 ($R^{\mathrm{format}}$)：</strong> 如果模型输出严格遵守模板（如包含 $<think>$, $<answer>$, $<start>$, $<end>$ 等标签），得 1 分，否则 0。这确保模型行为的可解析性。
2.  <strong>验证奖励 ($R^{\mathrm{verif}}$)：</strong> 如果模型正确判断了 `match` 或 `not match`，得 1 分，否则 0。
3.  <strong>检索奖励 ($R^{\mathrm{ret}}$)：</strong> 复用 SFT 阶段的 InfoNCE 损失，定义为 $R^{\mathrm{ret}} = \exp(-L_{\mathrm{ret}})$。这鼓励生成的软令牌能显著提高检索相似度。
4.  <strong>时序定位奖励 ($R^{\mathrm{time}}$)：</strong> 预测的时间框与真实时间框的交并比 (**IoU**)。仅在匹配成功后计算。

**总奖励公式：**
$$
R _ {i} = R _ {i} ^ {\mathrm{format}} + R _ {i} ^ {\mathrm{verif}} + R _ {i} ^ {\mathrm{ret}} + \mathbb {1} _ {y ^ {\mathrm{ret}} = \mathrm{match}}, (R _ {i} ^ {\mathrm{time}}).\tag{5}
$$

**优势计算：**
在 GRPO 中，对每个 prompt 生成 $G$ 个采样轨迹（rollouts），计算组内归一化的优势 $A_i$：
$$
A _ {i} = \frac {R _ {i} - \mathrm{mean} (\{R _ {j} \})}{\mathrm{std} (\{R _ {j} \})}\tag{6}
$$
利用 $A_i$ 更新模型参数，最大化高奖励轨迹的概率。

---

# 5. 实验设置

## 5.1. 数据集

实验主要在 **Video Corpus Moment Retrieval (VCMR)** 基准上进行。VCMR 任务结合了视频检索和时序定位，极具挑战性。具体使用的三个子数据集包括：

1.  **ActivityNet-FIG:** 基于 ActivityNet 数据集，聚焦于复杂的活动识别和细粒度定位。
2.  **Charades-FIG:** 基于 Charades 数据集，涵盖日常生活中的细粒度动作和互动。
3.  **DiDeMo-FIG:** 基于 DiDeMo 数据集，侧重于自然语言描述的视觉场景。

*   <strong>数据来源示例 (来自 Qualitative Analysis 部分):</strong>
    *   查询: "In the crowd, a woman with a short ponytail suddenly rises and maintains her gaze towards the stage."
    *   这展示了数据集中常见的需要捕捉细微动作（突然站起）、特定外貌（短马尾）和环境关系（凝视舞台）的复杂查询。

*   **为什么选择这些？** 这些数据集具有大规模的语料库背景，且查询描述包含大量细粒度约束，非常适合验证“初始检索失败后通过修正查询来找回目标”这一核心假设。

## 5.2. 评估指标

1.  <strong>视频检索召回率 (Video Retrieval Recall, VR):</strong>
    *   **概念定义：** 衡量模型是否在候选列表中找到了正确的视频。关注的是跨视频层级的准确性。
    *   **数学公式：** Recall@K (`R@K`)，其中 $K \in \{1, 5, 10, 100\}$。
    *   **符号解释：** `R@K` 表示在 Top-K 检索结果中，包含 Ground Truth 视频的比例。

2.  <strong>VCMR 综合指标 (End-to-end VCMR):</strong>
    *   **概念定义：** 既要求找到正确视频，又要求在该视频中精确定位到正确的时间段。任何一步错误都导致该样本得 0 分。
    *   **数学公式：** IoU/`R@1`。
    *   **符号解释：**
        *   `IoU` (Intersection over Union): 预测时间段与真实时间段的交集除以并集。
        *   阈值设定为 `0.3, 0.5, 0.7`。只有当 `IoU` 超过阈值且视频索引正确时，才算命中。

3.  <strong>验证准确率 (Verification Accuracy, VER):</strong>
    *   **概念定义：** 衡量模型判断“检索到的视频是否与查询匹配”这一二元分类任务的准确性。
    *   **数学公式：** Accuracy = `(TP + TN) / Total`。
    *   **符号解释：** 正确预测 match/not match 的样本占比。

## 5.3. 对比基线 (Baselines)

为了公平比较，基线模型使用了相同的 Backbone (**Qwen3-VL-2B-Instruct**)：

1.  **Zero-Shot (ZS):** 未经微调的基础模型。
2.  **Fine-Tuned (FT):** 在相同数据集上微调的模型，直接预测匹配结果和时间戳，**但不具备软查询优化功能**。在推理阶段，如果 FT 模型认为第一个视频不匹配，它会依次检查 Top-2, Top-3...（这与 VideoSearch-R1 的“修正查询并重试”机制形成鲜明对比）。
3.  **传统 VCMR 方法:** 如 CONQUER, SQuiDNet (仅报告了部分指标用于参考)。

    ---

# 6. 实验结果与分析

## 6.1. 核心结果分析

VideoSearch-R1 在所有三个数据集上均取得了显著的performance提升，特别是在需要高精度检索和定位的场景下。

*   **DiDeMo-FIG 表现突出：** 在 0.3/IoU/`R@1` 指标上，VideoSearch-R1 达到 **33.3%**，远超 FT 基线的 23.6% (+9.7%)。这证明 SQR 机制在处理细粒度语义歧义时极为有效。
*   **检索能力提升：** 即使使用相同的搜索引擎，VideoSearch-R1 的 VR `R@1` 也显著高于 FT 基线（例如在 ActivityNet 上从 55.1% 提升至 61.1%）。这说明**动态修正查询表示**比单纯依靠更好的 Backbone 更能提升检索准确度。

    以下是原文 Table 2 的结果：

以下是原文 Table 2 的结果：

<table>
<thead>
<tr>
<th rowspan="2">Dataset</th>
<th rowspan="2">Method</th>
<th colspan="3">VCMR</th>
<th rowspan="2">VER Acc</th>
<th colspan="4">VR (Recall)</th>
</tr>
<tr>
<th>0.3/R@1</th>
<th>0.5/R@1</th>
<th>0.7/R@1</th>
<th>R@1</th>
<th>R@5</th>
<th>R@10</th>
<th>R@100</th>
</tr>
</thead>
<tbody>
<tr><td rowspan="4">Charades-FIG</td><td>CONQUER [10]</td><td>-</td><td>1.2</td><td>0.7</td><td>-</td><td>2.8</td><td>9.0</td><td>14.1</td><td>51.7</td></tr>
<tr><td>SQuiDNet [47]</td><td>-</td><td>2.6</td><td>0.9</td><td>-</td><td>11.7</td><td>33.9</td><td>44.0</td><td>51.7</td></tr>
<tr><td>Qwen3-VL-2B (ZS)</td><td>12.2</td><td>7.2</td><td>2.9</td><td>30.0</td><td rowspan="2">21.6</td><td rowspan="2">41.8</td><td rowspan="2">51.5</td><td rowspan="2">84.2</td></tr>
<tr><td>Qwen3-VL-2B (FT)</td><td>12.9</td><td>10.4</td><td>7.2</td><td>74.7</td></tr>
<tr><td></td><td><b>VIDEOSEARCH-R1</b></td><td><b>16.5</b></td><td><b>13.4</b></td><td><b>8.2</b></td><td><b>75.7</b></td><td><b>24.6</b></td><td><b>42.9</b></td><td><b>52.2</b></td><td><b>84.7</b></td></tr>
<tr><td rowspan="4">DiDeMo-FIG</td><td>CONQUER [10]</td><td>-</td><td>5.5</td><td>3.7</td><td>-</td><td>14.8</td><td>40.4</td><td>54.0</td><td>91.5</td></tr>
<tr><td>SQuiDNet [47]</td><td>-</td><td>2.9</td><td>0.5</td><td>-</td><td>16.9</td><td>44.6</td><td>59.3</td><td>91.5</td></tr>
<tr><td>Qwen3-VL-2B (ZS)</td><td>22.0</td><td>10.6</td><td>4.0</td><td>62.8</td><td rowspan="2">54.8</td><td rowspan="2">79.3</td><td rowspan="2">85.6</td><td rowspan="2">97.0</td></tr>
<tr><td>Qwen3-VL-2B (FT)</td><td>23.6</td><td>22.1</td><td>16.7</td><td>73.1</td></tr>
<tr><td></td><td><b>VIDEOSEARCH-R1</b></td><td><b>33.3</b></td><td><b>30.2</b></td><td><b>19.7</b></td><td><b>74.6</b></td><td><b>59.0</b></td><td><b>82.0</b></td><td><b>87.8</b></td><td><b>97.5</b></td></tr>
<tr><td rowspan="4">ActivityNet-FIG</td><td>CONQUER [10]</td><td>-</td><td>3.0</td><td>1.6</td><td>-</td><td>13.5</td><td>36.4</td><td>50.0</td><td>89.3</td></tr>
<tr><td>SQuiDNet [47]</td><td>-</td><td>4.7</td><td>2.1</td><td>-</td><td>32.6</td><td>79.9</td><td>87.9</td><td>89.3</td></tr>
<tr><td>Qwen3-VL-2B (ZS)</td><td>17.2</td><td>10.1</td><td>5.8</td><td>63.0</td><td rowspan="2">55.1</td><td rowspan="2">78.8</td><td rowspan="2">86.7</td><td rowspan="2">98.1</td></tr>
<tr><td>Qwen3-VL-2B (FT)</td><td>29.1</td><td>19.2</td><td>11.4</td><td>83.1</td></tr>
<tr><td></td><td><b>VIDEOSEARCH-R1</b></td><td><b>33.8</b></td><td><b>22.3</b></td><td><b>12.3</b></td><td><b>83.3</b></td><td><b>61.1</b></td><td><b>81.7</b></td><td><b>88.5</b></td><td><b>98.4</b></td></tr>
</tbody>
</table>

## 6.2. 消融实验/参数分析

### 训练阶段的影响 (Table 3)
*   **Stage 1 (SFT):** 引入了 SQR 结构和基本推理能力，VR `R@1` 从 ZS 的 54.8 提升到 57.4。但在 VCMR 上提升有限，说明仅靠模仿学习不足以优化复杂的检索-推理交互。
*   **Stage 2 (RL):** 加入 GRPO 后，VCMR 0.3/`R@1` 飙升至 33.3。这证实了强化学习在发现高效检索策略方面的关键作用。

### 奖励函数的影响 (Table 4)
*   移除任何一个奖励组件都会导致性能下降。
*   $R^{\mathrm{ret}}$ 对提升检索精度至关重要。
*   $R^{\mathrm{time}}$ 对提升最终的时序定位精度至关重要，尽管它对 VER 有轻微负面影响（因为模型可能更专注于定位而略微简化验证过程）。

### SQR 的有效性分析 (Figure 4 & Table 5)
*   **Token 数量：** 如图 4 所示，随着软令牌数量从 0 增加到 8，`R@1` 显著提升并趋于饱和。
*   **SQR vs. HQR (Table 5):**
    *   **HQR (Hard Query Refinement):** 生成平均 26.8 个 token 的文本来重写查询。VR `R@1` 提升较小 (57.6)。
    *   **SQR:** 仅使用 8 个软 token。VR `R@1` 更高 (61.1)。
    *   **原因：** 硬重写容易引入语义噪音，且搜索引擎对长文本指令遵循能力有限；而 SQR 直接在嵌入空间微调，更精准且高效。

        ![该图像是展示软查询优化效果的折线图。横轴表示生成的软Token数量（从原始查询到8个），纵轴为检索准确率R@1。曲线显示，随着软Token数量增加，性能迅速提升并在约4个后趋于平稳，表明SQR能有效通过连续空间微调查询以提升检索效果。](images/4.jpg)
        *上图（原文 Figure 4）展示了随着 SQR 生成的软令牌数量增加，检索召回率 R@1 持续上升，证明了逐步细化查询的有效性。*

        ![Fig. 5: Effect of multi-turn inference. The performance on VCMR saturates at T = 3.](images/5.jpg)
        *上图（原文 Figure 5）展示了随着推理轮次增加，性能提升并在 T=3 左右饱和。说明不需要过多的轮次即可达到最优平衡。*

---

# 7. 总结与思考

## 7.1. 结论总结

本文提出的 VideoSearch-R1 成功地解决了大规模视频理解中检索与推理脱节的问题。通过构建一个基于智能体的多轮交互框架，并创新性地引入<strong>软查询优化 (SQR)</strong> 机制，模型能够在检索失败时自动、高效地修正搜索意图。结合 GRPO 强化学习，该方法在 VCMR 基准上实现了最先进 (SOTA) 的性能，证明了迭代式、自我修正的检索范式在复杂视频理解任务中的巨大潜力。

## 7.2. 局限性与未来工作

*   **局限性：**
    *   **计算开销：** 尽管 SQR 减少了 token 生成量，但多轮交互意味着需要多次调用外部搜索引擎 $\mathcal{R}$，这在实时应用中可能带来延迟。
    *   **最大轮数限制：** 实验设置了最大轮数 $T$（通常为 2-3），如果系统在限定轮数内仍无法找到目标，则判定为失败。
    *   **搜索引擎依赖：** 性能很大程度上依赖于底层视频搜索引擎 $\mathcal{R}$ 的能力。如果搜索引擎本身的上限较低，SQR 的优化空间也会受限。

*   **未来方向：**
    *   **跨域泛化：** 论文展示了初步的跨数据集泛化能力，未来可进一步探索在未见过的视频类型或语言上的适应性。
    *   **其他任务迁移：** 论文附录展示了其在 VideoQA 上的迁移能力，未来可拓展至视频摘要、事件检测等更多视频理解任务。

## 7.3. 个人启发与批判

*   **启发：**
    *   <strong>“软”</strong>思维的普适性： 本文最大的启发是将 NLP 中“软思维链 (Soft CoT)”的概念迁移到了检索增强生成 (RAG) 的变体——检索增强视频理解中。这提示我们，在处理离散空间难以优化的多模态对齐问题时，连续潜在空间的微调可能是一种更优雅、高效的解决方案。
    *   **闭环的重要性：** 传统 pipeline 往往是开环的。引入 Agentic 的“观察-决策-行动-反馈”闭环，即便简单如 SQR，也能带来巨大的性能跃升。

*   **批判性思考：**
    *   **硬重写的公平性：** 在对比 SQR 和 HQR 时，HQR 似乎受到了一定程度的低估。硬重写严重依赖搜索引擎对自然语言指令的理解能力。如果换一个指令遵循能力极强的搜索引擎，HQR 的表现可能会更好。不过，论文在 Supplement 中指出，即使放大搜索引擎和重写成 8B 模型，HQR 的收益依然边际递减，这加强了 SQR 的理论优越性。
    *   **泛化能力的挑战：** SQR 的学习依赖于特定的检索分布。在面对完全陌生的查询模式时，生成的 8 个软令牌是否会产生不可预测的噪声？这需要更多的鲁棒性测试。