# 1. 论文基本信息

## 1.1. 标题

**Semantic-Aware Adaptive Visual Memory for Streaming Video Understanding**（语义感知的自适应视觉记忆用于流式视频理解）

论文的核心主题是：在在线流式视频理解（Online Streaming Video Understanding）场景中，如何设计一种既能感知语义重要性、又能根据查询自适应调整检索范围的视觉记忆管理机制，从而在有限内存预算下高效处理无限长的视频流。

## 1.2. 作者

- **Hang Wu**（吴航）：第一作者，来自加州大学默塞德分校（University of California, Merced），通讯邮箱为 hangwu@ucmerced.edu
- **Sherin Mary Mathews**：来自美国银行（US Bank），说明该研究可能获得了工业界的学术合作支持
- **Yujun Cai**（蔡宇君）：来自昆士兰大学（University of Queensland），通讯作者之一，邮箱为 vanora.caiyj@gmail.com
- **Ming-Hsuan Yang**（杨明玄）：来自加州大学默塞德分校，是计算机视觉领域的知名学者，曾任加州大学默塞德分校计算机科学系主任
- **Yiwei Wang**（王一伟）：来自加州大学默塞德分校，是本文的另一位资深作者

  作者团队横跨学术界（加州大学默塞德分校、昆士兰大学）和工业界（美国银行），体现了产学研结合的特点。

## 1.3. 发表期刊/会议

该论文以 arXiv 预印本形式发布（arXiv:2605.07897），日期标注为 2026年5月11日。从内容风格和引用格式来看，该论文可能投稿至计算机视觉或人工智能领域的顶级会议（如 CVPR、ICCV、NeurIPS 等），但目前状态为预印本（Preprint），尚未确认正式发表。

## 1.4. 发表年份

2026年

## 1.5. 摘要

论文针对在线流式视频理解中"无限视频流 + 不可预测的查询到达时间"这一核心挑战，提出了 **SAVEMem**——一个免训练（training-free）的双阶段框架。该框架的核心创新在于：（1）将语义感知引入记忆生成阶段，通过固定伪问题库提供轻量级语义先验，使长期记忆的保留由语义显著性而非仅由视觉相似度决定；（2）在检索阶段引入锚点条件的近期性门控（anchor-conditioned recency gate），根据查询目标是"当下"还是"过去"自适应调整检索范围。实验表明，将该方法应用于 Qwen2.5-VL 主干网络（backbone），在 OVO-Bench 上将总体分数从 52.27 提升至 62.69，同时在 128 帧场景下将峰值 GPU 内存减少 48%。

## 1.6. 原文链接

- arXiv 页面：https://arxiv.org/abs/2605.07897
- PDF 下载：https://arxiv.org/pdf/2605.07897v1
- 代码仓库：https://github.com/wuhang03/savemem

  发布状态：arXiv 预印本（v1），尚未确认正式会议/期刊接收。

---

# 2. 整体概括

## 2.1. 研究背景与动机

### 核心问题

论文试图解决的核心问题是：<strong>在线流式视频理解（Online Streaming Video Understanding）中的视觉记忆管理（Visual Memory Management）</strong>。

要理解这个问题，需要先了解什么是"在线流式视频理解"。传统的视频问答（Video Question Answering）是"离线"的：模型先获得一段完整的视频，然后回答关于这段视频的问题。但在真实世界的应用中（如机器人操作、自动驾驶、智能眼镜），视频是持续不断地流入的——模型必须在视频"展开"的同时处理每一帧，并在用户随时提问时立即给出答案。

这种在线流式场景带来了三个耦合难题：

1. <strong>因果约束（Causal Constraint）</strong>：在时刻 $t$，模型只能访问 `[0, t]` 范围内的帧，不能使用未来帧，因此无法使用双向注意力（bidirectional attention）或全局池化（global pooling）。

2. <strong>无限流（Unbounded Stream）</strong>：视频理论上无限长，但模型的内存（显存）是有限的。

3. <strong>不可预测的查询时机（Unpredictable Query Timing）</strong>：用户可能在任何时刻提问，且查询可能关于"当下正在发生什么"（实时感知类），也可能关于"过去发生了什么"（回溯推理类）。

   这三点合在一起，使得"决定保留什么、丢弃什么、何时检索什么"成为核心挑战。

### 现有方法的不足

论文指出两条现有工作路线的局限：

- <strong>路线一：视觉词元压缩（Visual Token Compression）</strong>。如 FluxMem 使用自适应 Otsu 阈值进行层级记忆管理，ToMe 合并相似词元。问题在于：压缩决策主要依赖**视觉相似度**（即相邻帧的像素级/特征级相似），而**语义信号**（即"这个词元是否包含可能被问到的重要信息"）几乎没有被纳入考虑。

- <strong>路线二：KV 缓存检索（KV-Cache Retrieval）</strong>。如 ReKV、LiveVLM 在推理时从存储的 KV 缓存中检索相关条目。问题在于：检索是在压缩**完成之后**才添加的，两个阶段（压缩与检索）难以协调，且往往需要微调（fine-tuning）。

### 论文的切入点

SAVEMem 的核心思路是：<strong>在压缩阶段注入语义先验（使保留的词元不仅是"视觉上不冗余的"，更是"语义上重要的"），同时在检索阶段让范围随查询自适应变化（使回溯类查询能触达长期记忆，实时类查询则直接复用近期锚点）</strong>，并且整个过程无需训练。

## 2.2. 核心贡献/主要发现

论文的主要贡献可归纳为以下三点：

1. **提出 SAVEMem 双阶段免训练框架**：将查询无关的语义压缩（Stage 1）与查询感知的自适应检索（Stage 2）解耦，两阶段共享统一的 `MaxSim` 评分原语，使压缩与检索形成协调流水线。

2. **性能提升**：在 Qwen2.5-VL-7B 上，OVO-Bench 总体分数从 52.27 提升至 62.69（+10.42），超越包括 FluxMem、HERMES 在内的近期免训练方法，以及 ViSpeak、StreamForest 等需训练方法。

3. **效率优势**：token 数量随视频长度呈亚线性增长，峰值 GPU 内存几乎恒定；在 128 帧场景下相比主干网络减少 48% 内存。

   ---

# 3. 预备知识与相关工作

## 3.1. 基础概念

在深入理解 SAVEMem 之前，需要掌握以下基础概念：

### 多模态大语言模型（Multimodal Large Language Model, MLLM）

MLLM 是能够同时处理视觉和语言输入的神经网络模型。典型的 MLLM 架构由三部分组成：
- <strong>视觉编码器（Vision Encoder）</strong>：如 ViT（Vision Transformer），将图像/视频帧编码为一系列视觉词元（visual tokens）。
- <strong>模态投影器（Modality Projector）</strong>：将视觉特征映射到语言模型的特征空间。
- <strong>大语言模型（Large Language Model, LLM）</strong>：如 Qwen、LLaMA 等，负责理解投影后的视觉词元并生成文本回复。

### 词元（Token）

在 MLLM 的语境下，一个视频帧经过视觉编码器后会被表示为多个<strong>词元（token）</strong>——这些是模型内部的最小信息处理单元。例如，论文中每帧有 $512 \times 28 \times 28$ 的视觉词元预算，即每帧约 401,408 个词元（实际经过投影器后会被压缩）。

### KV 缓存（Key-Value Cache）

Transformer 架构中的 LLM 在自回归生成时，会缓存每一层注意力（attention）的 Key 和 Value 矩阵，避免重复计算。在视频理解中，处理完所有帧后，这些 KV 缓存就构成了模型对视频的"内部记忆"。

### 视觉相似度（Visual Similarity）

衡量两个词元/帧在视觉特征空间中有多接近。通常用余弦相似度（cosine similarity）计算。如果两个相邻帧的词元非常相似，说明它们包含的视觉信息高度冗余，其中一个可以被丢弃。

### 语义显著性（Semantic Salience）

与视觉相似度不同，语义显著性衡量的是一个词元/帧包含的信息是否"可能被问到"。例如，一帧中出现了一个新物体，即使它与前后帧在视觉上差异不大，但从语义角度看它包含了重要的新信息。

### 后期交互（Late Interaction）与 ColBERT

<strong>后期交互（late interaction）</strong> 是一种信息检索范式，源自 ColBERT（Contextualized Late Interaction over BERT）。其核心思想是：不在编码阶段就将查询和文档压缩为单一向量（早期交互），而是在检索阶段保留每个文档的多词元表示，通过逐词元的最大相似度聚合来计算相关性。

具体地，ColBERT 的 `MaxSim` 操作定义为：对于查询 $q$ 的每个词元 $q_j$，找到文档 $d$ 中与其最相似的词元，取该最大相似度值；最终文档得分是所有查询词元的最大相似度的某种聚合（如求和或求均值）。

$$
\text{MaxSim}(q, d) = \sum_{j} \max_{i} \cos(q_j, d_i)
$$

这种设计允许查询和文档在细粒度（词元级）上对齐，比单向量检索更精确。

### 训练免费（Training-Free）

指方法不需要对模型参数进行梯度更新（即不需要训练或微调），而是通过推理时的算法设计来提升性能。这意味着 SAVEMem 可以直接"即插即用"地应用于任何已有的 MLLM。

### 主干网络（Backbone）

在本文语境中，`backbone` 指的是被增强的基础模型，即 Qwen2.5-VL。SAVEMem 作为"外挂"框架叠加在 backbone 之上，不修改 backbone 的参数。注意：**backbone 在此处应翻译为"主干网络"而非"脊柱"**。

### Otsu 阈值法

Otsu 方法是一种经典的图像分割算法，通过最大化类间方差来自动确定最优阈值。FluxMem 借用此方法来自适应地决定词元压缩的阈值。

## 3.2. 前人工作

### 流式视频理解的主要方法分类

论文将现有方法分为两大类：

<strong>第一类：KV 缓存管理（KV Cache Management）</strong>

- **ReKV** [ICLR 2025]：将视频 KV 缓存卸载到 RAM/磁盘，查询时检索相关 KV 条目注入解码注意力。存储所有帧的 KV，内存线性增长。
- **LiveVLM**：分离短期和长期记忆，在线检索。通过注意力剪枝和帧级合并压缩 KV，但达到上界时丢弃早期词元，存在遗忘风险。
- **StreamMem**：每步同时重压缩所有已存储 KV 和新到达 KV，维持固定大小内存。
- **HERMES**：将 KV 缓存作为层级记忆，通过不同数量的上下文窗口（6K/4K tokens）进行分级压缩。

<strong>第二类：视觉词元压缩（Visual Token Compression）</strong>

- **ToMe** [ICLR 2023]：Token Merging，通过二分图匹配合并相似视觉词元。
- **FluxMem** [CVPR 2026]：使用自适应 Otsu 阈值控制层级记忆的压缩，是 SAVEMem 最直接的竞争方法。
- **StreamForest** [NeurIPS 2025]：持久事件记忆，需训练。
- **TimeChat-Online** [ACM MM 2025]：发现 80% 视觉词元天然冗余。

**第三类：简单基线**

- **SimpleStream** [2026]：仅将最后 N 帧喂给现成 VLM 就能在多数基准上表现竞争力，揭示了"感知-记忆权衡（perception-memory trade-off）"问题——即对实时查询有利的短窗口策略，对回溯查询则严重不利。

### 与本文最相关的方法对比

| 维度 | FluxMem | ReKV/LiveVLM | SimpleStream | SAVEMem |
|------|---------|--------------|--------------|---------|
| 压缩信号 | 视觉相似度（Otsu阈值） | 注意力分数 | 无（固定窗口） | 视觉相似度 + **语义先验** |
| 检索时机 | 无独立检索 | KV 缓存级检索（需微调） | 无 | **查询感知的帧级检索** |
| 检索范围 | 固定 | 固定 | 固定 | <strong>自适应（per-query）</strong> |
| 训练需求 | 免训练 | 部分需微调 | 免训练 | 免训练 |
| 两阶段协调 | 无 | 压缩后加检索 | 无 | 共享 MaxSim 原语 |

## 3.3. 技术演进

流式视频理解的技术演进可大致划分为三个阶段：

1. <strong>早期（2023-2024）</strong>：将离线视频模型直接用于流式场景，通过固定帧率采样和滑动窗口处理。代表工作：VideoLLM-Online、Flash-VStream。

2. <strong>中期（2024-2025）</strong>：引入更智能的记忆管理——KV 缓存压缩（ReKV、LiveVLM、StreamMem）或视觉词元压缩（ToMe、FluxMem）。核心进步是从"暴力截断"走向"选择性保留"。

3. <strong>近期（2025-2026）</strong>：开始关注语义信号和查询自适应。WeaveTime 用不确定性触发粗到细召回；SimpleStream 揭示了固定窗口的局限；SAVEMem 则首次将语义先验系统性地注入压缩决策，并实现逐查询自适应的检索范围。

   SAVEMem 处于技术演进的最新阶段，其核心推进在于：将"语义"和"自适应"这两个此前各自独立探索的方向，统一在一个免训练的双阶段框架中。

## 3.4. 差异化分析

与已有方法相比，SAVEMem 的核心差异化体现在：

1. **语义先验注入压缩**：不同于仅依赖视觉相似度的方法（FluxMem、ToMe），SAVEMem 使用伪问题库为每个词元计算语义显著性分数，使"可能被问到的信息"在压缩中获得保留特权。

2. **检索范围自适应**：不同于固定窗口（SimpleStream）或固定检索深度的方法，SAVEMem 的近期性门控（recency gate）能根据查询与近期锚点的匹配程度，自动决定是否深入中/长期记忆。

3. **两阶段协调**：通过共享 `MaxSim` 原语，压缩阶段的语义评分和检索阶段的相关性评分使用同一机制，避免了"压缩时不知检索会问什么"的割裂。

4. **完全免训练**：不需要任何梯度更新，可直接应用于任何已训好的 MLLM。

   ---

# 4. 方法论

## 4.1. 问题形式化

### 任务定义

论文研究的是<strong>在线流式视频问答（StreamingVQA）</strong>。形式化地，给定连续视频流 $V = \{v_t\}_{t=1}^{\infty}$ 和在时刻 $T$ 到达的自然语言查询 $q$，模型必须仅使用已观测的前缀 $\mathcal{V}_{[0,T]} = \{v_t\}_{t=1}^{T}$ 生成答案：

$$
a = f\big(q, \mathcal{V}_{[0,T]}\big), \quad \mathcal{V}_{[0,T]} = \{v_t\}_{t=1}^{T}
$$

**符号解释：**
- $a$：模型生成的答案
- $f$：模型函数（即整个流式视频理解系统）
- $q$：用户在时刻 $T$ 提出的自然语言查询
- $v_t$：视频流中第 $t$ 帧
- $\mathcal{V}_{[0,T]}$：从第 1 帧到第 $T$ 帧的所有已观测帧的集合

### 流式约束

三条约束共同定义了流式场景：

- <strong>(C1) 无未来访问</strong>：模型不能使用 $t > T$ 的任何帧。
- <strong>(C2) 查询无关编码</strong>：所有记忆构建必须在不知道 $q$ 的情况下进行。固定的代理信号（如聊天模板词元）不违反此约束，因为它们不包含关于实际查询的信息。
- <strong>(C3) 有界内存</strong>：总内存被限制在常数 $B$，与视频长度无关。

### 两阶段范式

现有方法通过两阶段设计满足 C1-C3：
- **编码阶段**：帧到达时以查询无关的方式构建紧凑视觉记忆。
- **推理阶段**：查询到达时（$t = T$），以查询为条件检索相关条目。

  SAVEMem 正是遵循此标准结构。

## 2. 方法总览

下图（原文 Figure 2）展示了 SAVEMem 的完整框架：

![Figure 2 Framework of SAVEMem. Stage 1 builds a three-tier streaming memory query-agnostically through a Recency Anchor, Temporal Semantic Pruning, and Spatial Semantic Selection guided by a pseudo-question prior; Stage 2 retrieves query-relevant frames query-awarely via an anchor-conditioned recency gate and late interaction between query and memory tokens.](images/4.jpg)
*该图像是SAVEMem框架示意图，分为两阶段。第一阶段为流式记忆生成，通过伪问题引导，利用近期锚点、时间语义剪枝和空间语义选择构建三级记忆。第二阶段为自适应记忆检索，基于锚点的近期门控机制，结合查询与记忆的晚期交互，从短、中、长期记忆中检索相关帧以生成答案。*

SAVEMem 是一个**免训练的双阶段框架**，在查询到达时解耦为：

- <strong>Stage 1（查询无关的语义记忆生成）</strong>：在线构建三层流式记忆（短期、中期、长期），使用固定伪问题库提供轻量级语义先验来指导跨层级压缩，在恒定内存预算下运行。

- <strong>Stage 2（查询感知的自适应记忆检索）</strong>：对 Stage 1 构建的冻结记忆执行只读检索。锚点条件近期性门控根据查询的时间目标自适应调整检索范围；在该范围内，查询与记忆词元之间的后期交互（late interaction）选出候选帧用于回答。

  下图（原文 Figure 1）展示了整体概览和性能对比：

  ![该图像是展示SAVEMem性能提升的柱状图。图表对比了Qwen2.5VL-3B/7B模型及其与SAVEMem结合后的准确率，涵盖OVO-Bench、StreamingBench和ODV-Bench等基准测试。结果显示集成SAVEMem后，各场景准确率均有显著提升，例如在OVO-Bench Real-time上提升了25.1%。](images/1.jpg)
  *该图像是展示SAVEMem性能提升的柱状图。图表对比了Qwen2.5VL-3B/7B模型及其与SAVEMem结合后的准确率，涵盖OVO-Bench、StreamingBench和ODV-Bench等基准测试。结果显示集成SAVEMem后，各场景准确率均有显著提升，例如在OVO-Bench Real-time上提升了25.1%。*

  ![该图像是SAVEMem框架的架构与性能对比图。左侧展示了双阶段流程：Stage 1利用伪问题构建包含短期、中期和长期的语义记忆；Stage 2根据查询类型自适应检索并输入MLLM。右侧柱状图显示，在Qwen2.5-VL上应用SAVEMem后，OVO-Bench实时准确率提升25.1%，显著优于基线模型。](images/2.jpg)
  *该图像是SAVEMem框架的架构与性能对比图。左侧展示了双阶段流程：Stage 1利用伪问题构建包含短期、中期和长期的语义记忆；Stage 2根据查询类型自适应检索并输入MLLM。右侧柱状图显示，在Qwen2.5-VL上应用SAVEMem后，OVO-Bench实时准确率提升25.1%，显著优于基线模型。*

  ![Figure 1 Overview of SAVEMem. A two-stage pipeline decouples query-agnostic semantic memory generation from query-aware retrieval, yielding consistent gains over Qwen2.5-VL backbones across multiple streaming benchmarks.](images/3.jpg)
  *该图像是SAVEMem框架的可视化示意图，展示了三层流式记忆结构。图中将视频帧按时间跨度分为长期、中期和短期三个层级，并演示了针对特定查询（如“准备调料”）从长期记忆中选择性遗忘无关内容、检索相关候选帧的过程，体现了语义感知的自适应记忆管理机制。*

## 4.3. Stage 1：查询无关的语义记忆生成

### 4.3.1. 整体设计思路

Stage 1 的核心目标是：在不知道用户会问什么的前提下，以恒定内存预算 $B$ 构建一个三层记忆结构 $\mathcal{M}_{\text{short}}$（短期）、$\mathcal{M}_{\text{mid}}$（中期）、$\mathcal{M}_{\text{long}}$（长期），使得被保留的词元不仅视觉上不冗余，而且语义上重要。

### 4.3.2. 伪问题语义先验（Pseudo-Question Semantic Prior）

**动机**：视觉相似度能识别冗余词元（两个相邻帧中几乎相同的区域），但无法反映语义重要性（一个新出现的物体可能与背景在视觉上"不突出"，但语义上极为重要）。为了在不接触用户查询的情况下注入粗粒度语义信号，论文引入<strong>伪问题库（pseudo-question bank）</strong>。

**定义**：伪问题库 $Q$ 是一个固定集合，包含覆盖流式视频中常见查询语义轴的小规模探针（probes）。论文给出的具体内容为：

```python
_PSEUDO_QUESTIONS = (
    "What objects are visible in the scene?",        # 物体存在性
    "How many items or people can be seen?",         # 计数
    "What actions or events are happening?",         # 动作/事件
    "What has changed in the scene?",                # 场景变化
    "Describe the spatial arrangement of objects.",  # 空间布局
)
```

**语义分数计算**：对每个视觉词元 $v$，通过后期交互的 `MaxSim` 操作计算其与伪问题库的语义相似度：

$$
s(v) = \max_{q \in Q} \cos(v, q)
$$

**符号解释：**
- `s(v)`：词元 $v$ 的语义显著性分数（scalar）
- $Q$：伪问题词元集合（由查询的文本编码得到）
- $q$：$Q$ 中的单个伪问题词元
- $\cos(v, q)$：词元 $v$ 与词元 $q$ 之间的余弦相似度
- $\max_{q \in Q}$：取所有伪问题中与 $v$ 最相似的那个的值

  **设计直觉**：取最大值意味着"只要词元与任何一个语义轴相关，就认为它有保留价值"。这提供了一个粗粒度但查询无关的重要性估计。

**计算开销**：伪问题库在模型加载时一次性实例化，跨所有视频和查询共享。每个词元 `s(v)` 在编码时计算一次，后续在每次层级转换中复用。因此，语义先验仅增加每帧一次 `MaxSim` 的开销。

### 4.3.3. 三层记忆与选择性遗忘（Three-tier Memory with Selective Forgetting）

记忆结构采用 FIFO（先进先出）缓冲区的级联设计，词元随时间从短期向长期"老化"：

#### 短期记忆 $\mathcal{M}_{\text{short}}$（Recency Anchor）

- **容量**：$S$ 帧（论文实现中 $S=4$）
- **内容**：最近编码的 $S$ 帧的全部词元，不做任何压缩
- **作用**：保留最高保真度的近期上下文，锚定实时感知类查询

  当 $\mathcal{M}_{\text{short}}$ 满时（超过 $S$ 帧），最旧的帧被逐出到 $\mathcal{M}_{\text{mid}}$，逐出时执行<strong>时间语义剪枝（Temporal Semantic Pruning）</strong>。

#### 中期记忆 $\mathcal{M}_{\text{mid}}$（Temporal Semantic Pruning）

- **容量**：$M$ 帧（论文实现中 $M=16$）
- **进入条件**：短期记忆溢出时，最旧帧经过时间语义剪枝后进入

  **时间语义剪枝**的操作逻辑：

移除那些被其时间邻居充分表示的词元（即与相邻帧中对应位置的词元高度相似，说明信息冗余），但<strong>豁免（spare）</strong>满足以下条件的词元：
- 语义分数 `s(v)` 较高（语义上重要）
- 位于场景边界（scene boundary）处（即相邻帧差异大，说明发生了场景切换）

  **语义先验在此处的作用**：作为额外的保留标准，补充基于相似度的基线方法，但不覆盖它。即：即使一个词元与邻居相似（视觉上冗余），如果它的 `s(v)` 高，也会被保留。

#### 长期记忆 $\mathcal{M}_{\text{long}}$（Spatial Semantic Selection）

当 $\mathcal{M}_{\text{mid}}$ 溢出时，帧通过<strong>空间语义选择（Spatial Semantic Selection）</strong> 进入 $\mathcal{M}_{\text{long}}$。

**空间语义选择**的操作逻辑：
- 将<strong>空间覆盖（spatial coverage）</strong> 作为硬约束：保留的词元必须在空间上分散（不能全部集中在帧的同一区域）
- 在满足空间覆盖约束的前提下，使用 `s(v)` 作为排序标准：优先保留语义分数高的词元

  这确保了长期记忆中的词元"既分散又有语义排序"，避免信息集中在某一局部区域。

#### 选择性遗忘（Selective Forgetting）

在上述逐层容量控制之外，还有一个**全局预算** $B$ 约束。当三层记忆的总词元数超过 $B$ 时：

- 从 $\mathcal{M}_{\text{long}}$ 中丢弃 `s(v)` 最低的词元
- 重复此操作直到总词元数恢复到 $B$ 以内

  这保证了 $O(1)$ 的内存足迹，与视频长度无关。

### 4.3.4. 设计细节

所有保留的词元在整个层级中携带其<strong>原始隐藏状态（original hidden states）</strong>，不引入任何合成或平均表示。这意味着被检索的词元仍然是模型编码时直接产生的特征，而非经过聚合的摘要。

## 4.4. Stage 2：自适应记忆检索

### 4.4.1. 整体设计思路

当查询 $q$ 在 $t = T$ 到达时，Stage 2 接收 Stage 1 冻结的记忆和查询，返回一个查询条件化的帧子集供下游 MLLM 使用。模块免训练，继承 Stage 1 的 `MaxSim` 原语。

### 4.4.2. 锚点条件近期性门控（Anchor-conditioned Recency Gate）

**动机**：流式查询在时间目标上有本质差异。有些查询关于"当下"（如"屏幕上的文字是什么？"），有些关于"很久以前"（如"十分钟前那个人做了什么？"）。SimpleStream 的"固定最后 N 帧"策略无法同时满足两类需求。

**机制**：

1. 计算查询 $q$ 与近期锚点 $\mathcal{M}_{\text{short}}$ 的亲和力（affinity）：

   $$
\text{affinity} = \text{MaxSim}(\mathcal{M}_{\text{short}}, q)
$$

2. 维护一个<strong>指数移动平均（EMA）</strong>统计量 $\bar{\sigma}_{\text{short}}^{\text{ema}}$，记录流式过程中历史亲和力的运行统计。

3. 门控判断：

   $$
\text{if } \text{MaxSim}(\mathcal{M}_{\text{short}}, q) \geq \rho \cdot \bar{\sigma}_{\text{short}}^{\text{ema}} \text{ then return } \mathcal{M}_{\text{short}}
$$

**符号解释：**
- $\rho$：门控比率超参数（唯一与任务相关的超参数）
- $\bar{\sigma}_{\text{short}}^{\text{ema}}$：近期锚点历史亲和力的 EMA 均值
- $\rho \cdot \bar{\sigma}_{\text{short}}^{\text{ema}}$：自适应阈值

  **直觉**：如果当前查询与短期记忆的匹配度"不显著高于"历史平均水平，说明短期记忆足以回答，无需检索老化层级。反之，如果匹配度异常低（说明答案不在近期帧中），则路由到老化层级检索。

**为什么用 EMA 而非固定阈值**：不同视频的亲和力分布不同。EMA 校准于锚点自身的历史，实现了逐视频自适应的阈值，无需手动调整。

**论文实现中的设置**：$\rho = 0.1$（实时查询，倾向于使用短期记忆）；$\rho = 2.0$（回溯查询，更容易触发长期检索）。

### 4.4.3. 查询感知后期交互（Query-aware Late Interaction）

当门控路由查询到老化层级时，执行帧级相关性评分。

**关键设计**：查询使用与伪问题库相同的分词器编码，因此查询词元和视觉隐藏状态已在共享表示空间中，可直接比较，无需额外投影或编码。

对每个候选帧 $g \in \mathcal{M}_{\text{mid}} \cup \mathcal{M_{\text{long}}}$，计算 ColBERT 风格的后期交互分数：

$$
\sigma(g) = \frac{1}{|g|} \sum_{i=1}^{|g|} \max_{q_j \in q} \cos(g_i, q_j)
$$

**符号解释：**
- $\sigma(g)$：帧 $g$ 的查询相关性分数
- $|g|$：帧 $g$ 中保留的词元数量
- $g_i$：帧 $g$ 中第 $i$ 个词元（视觉隐藏状态向量）
- $q_j$：查询 $q$ 中第 $j$ 个词元
- $\cos(g_i, q_j)$：两个词元向量的余弦相似度
- $\max_{q_j \in q}$：对帧 $g$ 中的每个词元 $g_i$，找到与它最相似的查询词元，取该最大相似度
- $\frac{1}{|g|} \sum_{i=1}^{|g|}$：对所有词元的最大相似度取均值，得到帧级分数

  **设计逻辑**：决策在帧级做出（决定哪些帧被检索），但证据从词元级聚合（每个词元独立寻找最佳匹配）。这与 Stage 1 在词元级处理视觉冗余、而查询通常指向跨帧事件的实际粒度相匹配。

### 4.4.4. 自适应检索与锚点保留（Adaptive Retrieval with Anchor Preservation）

**自适应 top-K**：对 $\mathcal{M}_{\text{mid}} \cup \mathcal{M}_{\text{long}}$ 按 $\sigma(\cdot)$ 排序，保留一个查询条件化的子集 $R$，其大小根据相关性分数的离散度自适应调整：

- **分数分离度高**（少数帧明显更相关）→ 激进过滤，保留更少候选
- **分数紧密聚集**（证据分散在多个帧中）→ 保留更多候选（适用于计数或覆盖类查询）

  **非对称设计**：最终检索集为：

$$
\mathcal{M}^{\star} = \mathcal{M}_{\text{short}} \cup R
$$

近期锚点 $\mathcal{M}_{\text{short}}$ 无条件附加。这反映了两个阶段的设计分工：锚点持有全保真的近期输入，覆盖实时类查询；老化层级跨越长历史，大多数帧与任何给定查询无关，需要条件化过滤。

## 4.5. 完整算法流程

以下是原文 Algorithm 1 的完整算法：

```
Algorithm 1 SAVEMem: two-stage streaming visual memory.

Require: streaming frames {f_t}, user query q at t = T, pseudo-question Q, 
         tier capacities S, M, token budget B, retrieval budget K

Stage 1 — Streaming Memory Generation (query-agnostic, online for t ≤ T)
1: initialize M_short, M_mid, M_long ← ∅
2: for each incoming frame f_t do
3:   encode V_t, compute s_t ← MaxSim(V_t, Q), and append (V_t, s_t) to M_short
4:   if |M_short| > S then evict oldest to M_mid via TEMPORAL SEMANTIC PRUNE
5:   if |M_mid| > M then evict oldest to M_long via SPATIAL SEMANTIC SELECT
6:   while NumTokens(M_short ∪ M_mid ∪ M_long) > B do
7:     discard the lowest-s token in M_long
8:   end while
9: end for

Stage 2 — Adaptive Memory Retrieval (query-aware, at t = T)
10: if MaxSim(M_short, q) ≥ ρ · σ̄_short^ema then return M_short    ▷ recency gate
11: compute σ(g) ← MaxSim(g, q) pooled over tokens, ∀g ∈ M_mid ∪ M_long
12: R ← top-K frames of M_mid ∪ M_long ranked by σ; return M_short ∪ R
```

**流程总结**：Stage 1 逐帧在线执行，每帧经历编码→语义评分→入短期→可能触发时间剪枝入中期→可能触发空间选择入长期→全局预算检查。Stage 2 在查询到达时一次性执行，先通过门控判断是否需要检索老化层级，若需要则计算帧级相关性并取 top-K。

---

# 5. 实验设置

## 5.1. 数据集

### OVO-Bench

OVO-Bench [CVPR 2025] 是一个评估视频-LLM 从离线走向真实世界在线视频理解能力的基准。论文使用其中两个子集：

- <strong>Real-Time Visual Perception（实时视觉感知）</strong>：包含 837 个 QA 对，跨越 6 个任务，评估模型在当前时刻感知和响应事件的能力：
  - OCR（光学字符识别）：读取屏幕上出现的文字
  - ACR（动作识别）：识别正在发生的动作
  - ATR（属性识别）：识别物体的属性（颜色、大小等）
  - STU（空间理解）：理解物体间的空间关系
  - FPD（未来预测）：预测即将发生的事件
  - OJR（物体识别）：识别场景中的物体

- <strong>Backward Tracing（回溯追踪）</strong>：包含 631 个 QA 对，跨越 3 个任务，要求模型回溯过去事件来回答当前查询：
  - EPM（情节记忆）：回忆过去发生的事件
  - ASI（动作序列识别）：识别过去动作的执行顺序
  - HLD（幻觉检测）：检测与过去内容矛盾的错误信息

### StreamingBench

StreamingBench 是一个评估 MLLM 在流式输入中感知视觉变化的基准。论文使用其 <strong>Real-Time Visual Understanding（实时视觉理解）</strong> 子集，包含 2,500 个 QA 对。

### ODV-Bench

ODV-Bench [NeurIPS 2025] 是一个面向自动驾驶场景的在线流式视频理解基准。论文使用其 <strong>Static（静态）</strong> 和 <strong>Dynamic（动态）</strong> 两个子集，涵盖细粒度物体/动作识别、空间关系描述、轨迹预测和风险事件评估。

### 为什么选择这些数据集

这三个基准共同覆盖了流式视频理解的两大核心能力维度：实时感知（当前帧信息）和回溯推理（历史帧信息）。OVO-Bench 的精细任务分解允许分析 SAVEMem 在不同查询类型上的表现差异；StreamingBench 提供更大规模的实时评估；ODV-Bench 则测试方法在自动驾驶这一特定域上的泛化能力。

## 5.2. 评估指标

### 准确率（Accuracy）

论文中所有基准均使用准确率作为评估指标。

**概念定义**：准确率衡量模型给出的答案与真实标注数据（Ground Truth）一致的比例。在 QA 任务中，对于每个问题，模型生成的答案被判定为"正确"或"错误"，准确率即为正确数占总数的比例。它关注的是模型回答问题的整体正确性。

**数学公式**：

$$
\text{Accuracy} = \frac{\text{Number of Correct Answers}}{\text{Total Number of Questions}} \times 100\%
$$

**符号解释：**
- $\text{Number of Correct Answers}$：模型回答正确的问题数量
- $\text{Total Number of Questions}$：测试集中的总问题数量

  在 OVO-Bench 和 StreamingBench 中，具体判定方式可能涉及自动匹配（如字符串包含）或人工评估。论文中报告的分数以百分比形式呈现（如 62.69 表示 62.69%）。

### 总体分数（Overall Score）

**概念定义**：OVO-Bench 的 Overall 是 Real-Time Visual Perception 子集平均分和 Backward Tracing 子集平均分的加权组合（论文中 Table 1 的 Overall 列）。具体计算方式为各子任务准确率的算术平均。

**数学公式**：

$$
\text{Overall} = \frac{1}{N}\sum_{i=1}^{N} \text{Acc}_i
$$

**符号解释：**
- $N$：评估的子任务总数（OVO-Bench 中为 9 个子任务：OCR, ACR, ATR, STU, FPD, OJR, EPM, ASI, HLD）
- $\text{Acc}_i$：第 $i$ 个子任务的准确率

  注：论文 Table 1 中的 Overall 列显示具体数值（如 65.93、62.60 等），从表中可推断为所有子任务的算术平均。

## 5.3. 对比基线

论文与以下基线进行比较：

### 专有模型（Proprietary Models）
- **Gemini 1.5 Pro**：Google 的多模态大模型，代表工业界最高水平
- **GPT-4o**：OpenAI 的多模态大模型

### 开源离线 MLLM（Open-source Offline MLLMs）
- **LLaVA-Video** [7B]：基于 LLaVA 的视频理解模型
- **Qwen2-VL** [7B]：Qwen 系列的前代视觉语言模型
- **InternVL2** [8B]：InternVL 系列的开源多模态模型
- **LongVU** [7B]：长视频理解的自适应压缩方法

### 开源在线 MLLM——需训练（Training-Based）
- **VideoLLM-Online** [8B, CVPR 2024]：早期的在线视频 LLM
- **Dispider** [7B, CVPR 2025]：解耦感知、决策、反应的在线交互模型
- **Flash-VStream** [7B, ICCV 2025]：基于记忆的实时长视频流理解
- **ViSpeak** [7B, ICCV 2025]：流式视频中的视觉指令反馈
- **ThinkStream** [3B]：流式视频中的思维链推理
- **TimeChat-Online** [7B, ACM MM 2025]：利用自然冗余的在线视频理解
- **StreamForest** [7B, NeurIPS 2025]：持久事件记忆的在线视频理解

### 开源在线 MLLM——免训练（Training-Free）
- **Qwen2.5-VL-3B/7B**：本文的 backbone 模型
- **FluxMem** [CVPR 2026]：自适应层级记忆，SAVEMem 最直接的竞争者
- **HERMES** [2026]：KV 缓存作为层级记忆
- **SimpleStream** [2026]：仅使用最后 N 帧的简单基线

  这些基线的选择逻辑是：专有模型代表性能天花板；离线模型说明"直接用离线方法做流式任务"的不足；训练方法代表需要额外训练成本的方案；免训练方法是 SAVEMem 的直接竞争对象。

## 5.4. 实现细节

- **主干模型**：Qwen2.5-VL-7B-Instruct（冻结参数）和 Qwen2.5-VL-3B-Instruct
- **视频采样**：1 FPS，最多 256 帧
- **视觉词元预算**：每帧 $512 \times 28 \times 28$
- **Stage 1 配置**：4 帧近期锚点（$S=4$），16 帧中期层级（$M=16$），全局词元预算 $B=2048$
- **Stage 2 配置**：top-K 非锚点帧；门控比率 $\rho=0.1$（实时查询）或 $\rho=2.0$（回溯查询）
- **硬件**：单张 NVIDIA GPU

  ---

# 6. 实验结果与分析

## 6.1. 核心结果分析：OVO-Bench

以下是原文 Table 1 的结果（包含合并单元格，使用 HTML 格式）：

<table>
<thead>
<tr>
<th rowspan="2">Method</th>
<th rowspan="2">Size</th>
<th rowspan="2">Frames</th>
<th colspan="7">Real-Time Visual Perception</th>
<th colspan="4">Backward Tracing</th>
<th rowspan="2">Overall</th>
</tr>
<tr>
<th>OCR</th>
<th>ACR</th>
<th>ATR</th>
<th>STU</th>
<th>FPD</th>
<th>OJR</th>
<th>Avg.</th>
<th>EPM</th>
<th>ASI</th>
<th>HLD</th>
<th>Avg.</th>
</tr>
</thead>
<tbody>
<tr><td colspan="14" style="text-align:center;font-weight:bold;">Proprietary Models</td></tr>
<tr><td>Gemini 1.5 Pro</td><td>-</td><td>1 fps</td><td>85.91</td><td>66.97</td><td>79.31</td><td>58.43</td><td>63.37</td><td>61.96</td><td>69.32</td><td>58.59</td><td>76.35</td><td>52.64</td><td>62.54</td><td>65.93</td></tr>
<tr><td>GPT-4o</td><td>-</td><td>64</td><td>69.80</td><td>64.22</td><td>71.55</td><td>51.12</td><td>70.30</td><td>59.78</td><td>64.46</td><td>57.91</td><td>75.68</td><td>48.66</td><td>60.75</td><td>62.60</td></tr>
<tr><td colspan="14" style="text-align:center;font-weight:bold;">Open-source Offline MLLMs</td></tr>
<tr><td>LLaVA-Video</td><td>7B</td><td>64</td><td>69.80</td><td>59.63</td><td>66.38</td><td>50.56</td><td>72.28</td><td>61.41</td><td>63.34</td><td>51.18</td><td>64.19</td><td>9.68</td><td>41.68</td><td>52.51</td></tr>
<tr><td>Qwen2-VL</td><td>7B</td><td>64</td><td>69.13</td><td>53.21</td><td>63.79</td><td>50.56</td><td>66.34</td><td>60.87</td><td>60.65</td><td>44.44</td><td>66.89</td><td>34.41</td><td>48.58</td><td>54.61</td></tr>
<tr><td>InternVL2</td><td>8B</td><td>64</td><td>68.46</td><td>58.72</td><td>68.97</td><td>44.94</td><td>67.33</td><td>55.98</td><td>60.73</td><td>43.10</td><td>61.49</td><td>27.41</td><td>44.00</td><td>52.36</td></tr>
<tr><td>LongVU</td><td>7B</td><td>1 fps</td><td>55.70</td><td>49.54</td><td>59.48</td><td>48.31</td><td>68.32</td><td>63.04</td><td>57.40</td><td>43.10</td><td>66.22</td><td>9.14</td><td>39.49</td><td>48.45</td></tr>
<tr><td colspan="14" style="text-align:center;font-weight:bold;">Open-source Online MLLMs (Training-Based)</td></tr>
<tr><td>VideoLLM-Online [CVPR 2024]</td><td>8B</td><td>2 fps</td><td>8.05</td><td>23.85</td><td>12.07</td><td>14.04</td><td>45.54</td><td>21.20</td><td>20.79</td><td>22.22</td><td>18.80</td><td>12.18</td><td>17.73</td><td>19.26</td></tr>
<tr><td>Dispider [CVPR 2025]</td><td>7B</td><td>1 fps</td><td>57.72</td><td>49.54</td><td>62.07</td><td>44.94</td><td>61.39</td><td>51.63</td><td>54.55</td><td>48.48</td><td>55.41</td><td>4.30</td><td>36.06</td><td>45.30</td></tr>
<tr><td>Flash-VStream [ICCV 2025]</td><td>7B</td><td>1 fps</td><td>25.50</td><td>32.11</td><td>29.31</td><td>33.71</td><td>29.70</td><td>28.80</td><td>29.86</td><td>36.36</td><td>33.78</td><td>5.91</td><td>25.35</td><td>27.61</td></tr>
<tr><td>ViSpeak [ICCV 2025]</td><td>7B</td><td>1 fps</td><td>75.20</td><td>58.72</td><td>71.55</td><td>51.12</td><td>74.26</td><td>66.85</td><td>66.30</td><td>59.93</td><td>48.65</td><td>63.98</td><td>57.52</td><td>61.91</td></tr>
<tr><td>ThinkStream</td><td>3B</td><td>1 fps</td><td>85.23</td><td>64.22</td><td>69.83</td><td>49.44</td><td>69.31</td><td>64.13</td><td>67.03</td><td>53.87</td><td>59.46</td><td>43.55</td><td>52.30</td><td>59.66</td></tr>
<tr><td>TimeChat-Online [ACM MM 2025]</td><td>7B</td><td>1 fps</td><td>75.20</td><td>46.80</td><td>70.70</td><td>47.80</td><td>69.30</td><td>61.40</td><td>61.90</td><td>55.90</td><td>59.50</td><td>9.70</td><td>41.70</td><td>51.80</td></tr>
<tr><td>StreamForest [NeurIPS 2025]</td><td>7B</td><td>1 fps</td><td>68.46</td><td>53.21</td><td>71.55</td><td>47.75</td><td>65.35</td><td>60.87</td><td>61.20</td><td>58.92</td><td>64.86</td><td>32.26</td><td>52.02</td><td>56.61</td></tr>
<tr><td colspan="14" style="text-align:center;font-weight:bold;">Open-source Online MLLMs (Training-Free)</td></tr>
<tr><td>Qwen2.5-VL-3B† [1]</td><td>3B</td><td>1 fps</td><td>77.18</td><td>52.29</td><td>68.97</td><td>41.01</td><td>67.33</td><td>60.87</td><td>61.27</td><td>49.83</td><td>53.38</td><td>26.34</td><td>43.18</td><td>52.23</td></tr>
<tr><td>+ SAVEMem (Ours)</td><td>3B</td><td>1 fps</td><td>89.26</td><td>68.81</td><td>73.28</td><td>55.62</td><td>64.36</td><td>69.57</td><td>70.15</td><td>47.81</td><td>56.76</td><td>29.03</td><td>44.53</td><td>57.34 (+5.12)</td></tr>
<tr><td>Qwen2.5-VL-7B† [1]</td><td>7B</td><td>1 fps</td><td>67.79</td><td>55.05</td><td>67.24</td><td>42.13</td><td>66.34</td><td>60.87</td><td>59.90</td><td>51.52</td><td>58.78</td><td>23.66</td><td>44.65</td><td>52.27</td></tr>
<tr><td>+ SAVEMem (Ours)</td><td>7B</td><td>1 fps</td><td>91.95</td><td>68.81</td><td>81.03</td><td>65.73</td><td>70.30</td><td>71.74</td><td>74.93</td><td>50.84</td><td>62.84</td><td>37.63</td><td>50.44</td><td>62.69 (+10.41)</td></tr>
</tbody>
</table>

**核心发现分析：**

1. **实时视觉感知提升显著**：在 7B 模型上，实时感知平均分从 59.90 跃升至 74.93（+15.03），OCR 从 67.79 升至 91.95，STU 从 42.13 升至 65.73。这与 SAVEMem 的设计直觉一致——实时查询依赖精细视觉细节，而语义先验恰好保护了这些"可能被问到"的信息不被压缩丢弃。

2. **回溯追踪也有提升**：回溯平均从 44.65 升至 50.44（+5.79），幻觉检测（HLD）从 23.66 大幅升至 37.63（+13.97）。这与 Stage 2 的查询条件化检索一致——通过限制暴露于不相关视觉证据，减少了模型"编造"过去内容的倾向。

3. <strong>情节记忆（EPM）轻微下降</strong>：从 51.52 降至 50.84。论文解释了这一权衡：有界记忆检索中，与查询视觉差异大的目标片段可能获得低相关性分数而被过滤。

4. **超越训练方法**：SAVEMem（免训练）在 7B 上的 Overall（62.69）超过了 StreamForest（56.61，需训练）和 ViSpeak（61.91，需训练），接近 GPT-4o（62.60）。

   以下是原文 Table 2 的结果（包含合并单元格，使用 HTML 格式）：

   <table>
   <thead>
   <tr>
   <th rowspan="2">Method</th>
   <th rowspan="2">Frames</th>
   <th colspan="7">Real-Time Visual Perception</th>
   <th colspan="4">Backward Tracing</th>
   <th rowspan="2">Overall</th>
   </tr>
   <tr>
   <th>OCR</th>
   <th>ACR</th>
   <th>ATR</th>
   <th>STU</th>
   <th>FPD</th>
   <th>OJR</th>
   <th>Avg.</th>
   <th>EPM</th>
   <th>ASI</th>
   <th>HLD</th>
   <th>Avg.</th>
   </tr>
   </thead>
   <tbody>
   <tr><td colspan="13" style="text-align:center;font-weight:bold;">Backbone: Qwen2.5-VL-3B</td></tr>
   <tr><td>Qwen2.5-VL-3B†</td><td>1 fps</td><td>77.18</td><td>52.29</td><td>68.97</td><td>41.01</td><td>67.33</td><td>60.87</td><td>61.27</td><td>49.83</td><td>53.38</td><td>26.34</td><td>43.18</td><td>52.23</td></tr>
   <tr><td>+ FluxMem [CVPR 2026]</td><td>1 fps</td><td>83.22</td><td>56.88</td><td>67.24</td><td>47.75</td><td>68.32</td><td>63.59</td><td>64.50</td><td>47.47</td><td>54.73</td><td>24.19</td><td>42.13</td><td>53.31</td></tr>
   <tr><td>+ SAVEMem (Ours)</td><td>1 fps</td><td>89.26</td><td>68.81</td><td>73.28</td><td>55.62</td><td>64.36</td><td>69.57</td><td>70.15</td><td>47.81</td><td>56.76</td><td>29.03</td><td>44.53</td><td>57.34</td></tr>
   <tr><td colspan="13" style="text-align:center;font-weight:bold;">Backbone: Qwen2.5-VL-7B</td></tr>
   <tr><td>Qwen2.5-VL-7B†</td><td>1 fps</td><td>67.79</td><td>55.05</td><td>67.24</td><td>42.13</td><td>66.34</td><td>60.87</td><td>59.90</td><td>51.52</td><td>58.78</td><td>23.66</td><td>44.65</td><td>52.27</td></tr>
   <tr><td>+ HERMES (6K)</td><td>0.5 fps</td><td>85.91</td><td>60.55</td><td>74.14</td><td>52.81</td><td>70.30</td><td>66.85</td><td>68.42</td><td>49.49</td><td>58.78</td><td>33.33</td><td>48.10</td><td>58.26</td></tr>
   <tr><td>+ HERMES (4K)</td><td>0.5 fps</td><td>85.23</td><td>64.22</td><td>71.55</td><td>53.37</td><td>74.26</td><td>65.22</td><td>68.98</td><td>48.48</td><td>62.16</td><td>37.63</td><td>49.43</td><td>59.20</td></tr>
   <tr><td>+ FluxMem [CVPR 2026]</td><td>1 fps</td><td>81.21</td><td>59.63</td><td>70.69</td><td>53.37</td><td>75.25</td><td>63.04</td><td>67.20</td><td>48.48</td><td>64.19</td><td>29.03</td><td>47.24</td><td>57.22</td></tr>
   <tr><td>+ SAVEMem (Ours)</td><td>1 fps</td><td>91.95</td><td>68.81</td><td>81.03</td><td>65.73</td><td>70.30</td><td>71.74</td><td>74.93</td><td>50.84</td><td>62.84</td><td>37.63</td><td>50.44</td><td>62.69</td></tr>
   </tbody>
   </table>

**与免训练方法对比的关键观察：**

- SAVEMem 在实时感知上全面超越 FluxMem（74.93 vs 67.20）和 HERMES（68.98）。
- 在回溯追踪上，SAVEMem（50.44）也优于 FluxMem（47.24），但略低于 HERMES-4K（49.43）——注意 HERMES 使用了 0.5 fps（更少的帧），说明其内存效率可能更高。
- SAVEMem 使用 1 fps 而 HERMES 使用 0.5 fps，因此 SAVEMem 的帧率更高但内存也受控（通过 Stage 1 的压缩）。

## 6.2. 其他基准结果

以下是原文 Table 3 的结果：

<table>
<thead>
<tr>
<th rowspan="2">Method</th>
<th>StreamingBench</th>
<th colspan="2">ODV-Bench</th>
</tr>
<tr>
<th>Real-time</th>
<th>Static</th>
<th>Dynamic</th>
</tr>
</thead>
<tbody>
<tr><td>LongVA</td><td>60.0</td><td>31.8</td><td>56.6</td></tr>
<tr><td>LLaVA-OV</td><td>71.1</td><td>34.2</td><td>55.1</td></tr>
<tr><td>Flash-VStream</td><td>23.2</td><td>24.8</td><td>40.2</td></tr>
<tr><td>Dispider</td><td>67.6</td><td>32.5</td><td>52.7</td></tr>
<tr><td>Qwen2.5-VL-3B</td><td>68.9</td><td>46.0</td><td>55.9</td></tr>
<tr><td>+ SAVEMem (Ours)</td><td>70.7 (+1.8)</td><td>47.9 (+1.9)</td><td>56.6 (+0.7)</td></tr>
<tr><td>Qwen2.5-VL-7B</td><td>73.9</td><td>48.3</td><td>57.5</td></tr>
<tr><td>+ SAVEMem (Ours)</td><td>76.0 (+2.1)</td><td>57.0 (+8.7)</td><td>60.7 (+3.2)</td></tr>
</tbody>
</table>

**分析**：SAVEMem 在三个基准上均带来一致提升，最大增益出现在 7B 模型的 ODV-Bench Static（+8.7），这与自动驾驶场景中需要保留精细物体细节的需求一致。3B 模型上的提升较小（+0.7~+1.9），可能因为 3B 模型本身的容量限制了语义先验的有效性。

## 6.3. 效率分析

下图（原文 Figure 3）展示了 SAVEMem 的效率分析：

![该图像是柱状图，展示了不同视频长度（8至128帧）下保留Token数量的变化。纵轴为Token计数，横轴为视频帧数。蓝色和绿色柱体分别代表最终保留Token数和峰值保留Token数，并配有误差线及散点分布。数据显示随视频变长，保留的Token总量呈上升趋势。](images/5.jpg)
*该图像是柱状图，展示了不同视频长度（8至128帧）下保留Token数量的变化。纵轴为Token计数，横轴为视频帧数。蓝色和绿色柱体分别代表最终保留Token数和峰值保留Token数，并配有误差线及散点分布。数据显示随视频变长，保留的Token总量呈上升趋势。*

![该图像是柱状图，展示了GPU内存占用与视频长度（帧数）的关系。横轴为8至128帧的视频长度，纵轴为GB单位的内存大小。图中蓝色与橙色柱体随帧数增加呈现同步上升趋势，顶部带有误差线，直观反映了模型显存消耗随输入数据量增长的变化情况。](images/6.jpg)
*该图像是柱状图，展示了GPU内存占用与视频长度（帧数）的关系。横轴为8至128帧的视频长度，纵轴为GB单位的内存大小。图中蓝色与橙色柱体随帧数增加呈现同步上升趋势，顶部带有误差线，直观反映了模型显存消耗随输入数据量增长的变化情况。*

![该图像是展示GPU内存占用与帧偏移量关系的折线图。图中实线表示平均显存消耗，虚线代表上限，阴影区域显示波动范围。随着Frame offset从0增至120，GPU memory（GB）从约17.5GB平稳上升至18.5GB左右，体现了模型在流式处理中的显存增长趋势。](images/7.jpg)
*该图像是展示GPU内存占用与帧偏移量关系的折线图。图中实线表示平均显存消耗，虚线代表上限，阴影区域显示波动范围。随着Frame offset从0增至120，GPU memory（GB）从约17.5GB平稳上升至18.5GB左右，体现了模型在流式处理中的显存增长趋势。*

**关键数据点**：

1. **Token 数量亚线性增长**：视频长度从 8 帧增至 128 帧（16倍），保留 token 数仅从约 1.8k 增至 3.7k（约 2 倍）。这证明了时间语义剪枝 + 空间语义选择 + 选择性遗忘的联合效果。

2. **GPU 内存几乎恒定**：峰值内存从 15.5 GB 仅微升至 18.5 GB，而 Qwen2.5-VL-7B 基线在 128 帧时消耗 35.8 GB。节省比例：$(35.8 - 18.5) / 35.8 \approx 48\%$。

3. **峰值与最终内存几乎相同**：说明新到达的帧被即时压缩进现有预算，而非先全分辨率缓冲再剪枝。

4. **内存轨迹快速收敛**：在单次 128 帧运行中，内存沿帧偏移呈凹形快速饱和曲线，方差带逐渐收窄，说明三层级联迅速达到稳态。

## 6.4. 语义分数分布分析

下图（原文 Figure 4）展示了伪问题库产生的语义分数分布：

![该图像是展示帧级语义分数的柱状图。横轴为帧ID（171至207），纵轴为语义分数。图中蓝色柱体表示普通帧，第187帧被红星高亮标记且分数最高，绿色柱体代表最后一帧。该图直观呈现了SAVEMem框架基于语义显著性进行长程保留的帧级评分机制。](images/8.jpg)
*该图像是展示帧级语义分数的柱状图。横轴为帧ID（171至207），纵轴为语义分数。图中蓝色柱体表示普通帧，第187帧被红星高亮标记且分数最高，绿色柱体代表最后一帧。该图直观呈现了SAVEMem框架基于语义显著性进行长程保留的帧级评分机制。*

![Figure 4 Semantic score distributions from the pseudo-question bank at the frame level (left) and token level within a single frame (right).](images/9.jpg)
*该图像是Figure 4右侧部分的直方图，展示了单帧内Token级别的语义分数分布。纵轴表示Token数量，横轴为Token相似度分数。紫色柱状图显示了分数的统计频次，顶部红色虚线标示了特定的阈值位置，反映了基于伪问题库生成的语义显著性特征。*

<strong>帧级分布（左图）</strong>：短期和中期帧的分数紧密聚集在 0.054-0.063 范围内，无系统性差距。这说明在连续视频中，相邻帧的语义天然相似，因此时间语义剪枝使用**相对排名**（而非绝对阈值）来区分保留/丢弃。

<strong>词元级分布（右图，单帧内）</strong>：严重右偏，大部分词元集中在 0.05 附近，但存在延伸至 0.15 以上的长尾高分数。这说明少数词元携带显著语义信息，而大多数词元是"语义背景噪声"。这种长尾结构正是空间语义选择的设计依据——保留高分数尾部即可保留帧的信息内容。

**两种分布的对比**揭示了时间维度和空间维度的信息含量具有**根本不同的统计结构**，这为在级联中两个粒度应用不同选择算子（时间用相对排名，空间用绝对排序+覆盖约束）提供了数据驱动的动机。

## 6.5. 消融实验

以下是原文 Table 4 的结果（包含多个子表，使用 HTML 格式）：

### (a) 两阶段分解

<table>
<thead>
<tr><th>Variant</th><th>rt.</th><th>bw.</th><th>Avg.</th></tr>
</thead>
<tbody>
<tr><td>baseline</td><td>59.90</td><td>44.65</td><td>52.27</td></tr>
<tr><td>Stage 1 only</td><td>68.16</td><td>47.42</td><td>57.79</td></tr>
<tr><td>Stage 2 only</td><td>71.07</td><td>48.83</td><td>59.95</td></tr>
<tr><td>S1 + S2 (ours)</td><td><strong>74.93</strong></td><td><strong>50.44</strong></td><td><strong>62.69</strong></td></tr>
</tbody>
</table>

**解读**：Stage 1 单独贡献了 +5.52（52.27→57.79），通过层级遗忘压缩冗余；Stage 2 单独贡献了 +7.68（52.27→59.95），通过查询感知检索。两者结合达到 62.69，说明两个阶段的贡献是**互补的**而非冗余的。

### (b) 伪问题先验

<table>
<thead>
<tr><th>Variant</th><th>rt.</th><th>bw.</th><th>Avg.</th></tr>
</thead>
<tbody>
<tr><td>baseline</td><td>59.90</td><td>44.65</td><td>52.27</td></tr>
<tr><td>Random vectors</td><td>65.78</td><td>46.32</td><td>56.05</td></tr>
<tr><td>Single prompt</td><td>70.51</td><td>48.95</td><td>59.73</td></tr>
<tr><td>Bank (ours)</td><td><strong>74.93</strong></td><td><strong>50.44</strong></td><td><strong>62.69</strong></td></tr>
</tbody>
</table>

**解读**：随机向量（无语义结构）仅比基线高 3.78 分，说明随机丢弃近似于"保留所有"的效果有限。单一提示（如"What is happening?"）达到 59.73，但受限于单视角覆盖偏差。多视角提示库达到 62.69，验证了聚合多个语义轴的重要性。

### (c) 近期性门控

<table>
<thead>
<tr><th>Variant</th><th>rt.</th><th>bw.</th><th>Avg.</th></tr>
</thead>
<tbody>
<tr><td>baseline</td><td>59.90</td><td>44.65</td><td>52.27</td></tr>
<tr><td>No gate</td><td>69.84</td><td>48.27</td><td>59.06</td></tr>
<tr><td>Always gate</td><td>73.62</td><td>45.18</td><td>59.40</td></tr>
<tr><td>EMA (ours)</td><td><strong>74.93</strong></td><td><strong>50.44</strong></td><td><strong>62.69</strong></td></tr>
</tbody>
</table>

**解读**：
- **No gate**（总是检索老化层级）：实时 69.84，回溯 48.27。说明无门控时，实时查询被老化记忆中的无关帧干扰。
- **Always gate**（总是只用短期记忆）：实时 73.62（接近最优），但回溯暴跌至 45.18。证实了"过度强调近期性会压制回溯所需的长期证据"。
- **EMA gate**（本文方法）：实时 74.93 且回溯 50.44，自适应地平衡两者，Avg. 最高达 62.69。

  这组消融强有力地证明了近期性门控的**必要性**——它是连接"实时"和"回溯"两类查询的关键桥梁。

## 6.6. 案例分析

下图（原文 Figure 1 右侧）展示了一个具体案例：

![Figure 1 Overview of SAVEMem. A two-stage pipeline decouples query-agnostic semantic memory generation from query-aware retrieval, yielding consistent gains over Qwen2.5-VL backbones across multiple streaming benchmarks.](images/3.jpg)
*该图像是SAVEMem框架的可视化示意图，展示了三层流式记忆结构。图中将视频帧按时间跨度分为长期、中期和短期三个层级，并演示了针对特定查询（如“准备调料”）从长期记忆中选择性遗忘无关内容、检索相关候选帧的过程，体现了语义感知的自适应记忆管理机制。*

**案例描述**：查询为"What did the person do before preparing meat?"（准备肉类之前那个人做了什么？）

**SAVEMem 的处理流程**：
1. Stage 1 在中期层级保留了"准备调料"的帧（因为语义先验识别出这些帧包含"动作/事件"信息），同时将视觉冗余的帧推入长期层级。
2. Stage 2 的近期性门控检测到查询与短期锚点（包含"肉类准备"内容）匹配度低，因此路由到老化层级。
3. 后期交互在中期和长期层级中找到"调料准备"帧，直接支持正确答案。

   这个案例直观展示了两个阶段如何协同：Stage 1 确保"可能被问到的信息"不被丢弃，Stage 2 确保"查询指向的信息"能被找到。

---

# 7. 总结与思考

## 7.1. 结论总结

SAVEMem 是一个免训练的双阶段框架，通过以下核心设计解决了在线流式视频理解的记忆管理挑战：

1. **语义感知的压缩**（Stage 1）：伪问题库为每个词元提供查询无关的语义显著性分数，使层级压缩不仅考虑视觉冗余，还考虑"可能被问到"的重要性。
2. **自适应的检索**（Stage 2）：锚点条件近期性门控使检索范围随查询的时间目标自适应变化，避免实时查询被老化记忆干扰，也避免回溯查询被限制