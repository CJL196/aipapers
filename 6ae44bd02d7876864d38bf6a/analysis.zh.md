# 1. 论文基本信息

## 1.1. 标题
**OASIS: On-Demand Hierarchical Event Memory for Streaming Video Reasoning**
(中文译名：**OASIS：用于流式视频推理的按需分层事件记忆**)

## 1.2. 作者与机构
*   **作者:** Zhijia Liang (梁志佳), Jiaming Li (李家铭), Weikai Chen (陈伟凯)*, Yanhao Zhang (张彦浩), Haonan Lu (路浩男), Guanbin Li (李冠斌)$^{\dagger}$。
    *   注：*表示共同一作，$^{\dagger}$表示通讯作者。
*   **隶属机构:**
    1.  中山大学 (Sun Yat-sen University)
    2.  OPPO AI Center (OPPO人工智能中心)
    3.  深圳湾实验室 (Shenzhen Bay Laboratory)
    4.  广东省大数据分析处理重点实验室 (Guangdong Key Laboratory of Big Data Analysis and Processing)

## 1.3. 发表期刊/会议
该论文目前为 arXiv 预印本（arXiv:2604.17052），发表于 2026年4月18日。鉴于其提出的 OVO-Bench 和 StreamBench 等基准测试引用了 2025 年的文献，且格式规范，推测其为即将在顶级计算机视觉或人工智能会议（如 CVPR、ICCV 或 NeurIPS）上发表的完整研究论文。

## 1.4. 发表年份
2026年 (基于 arXiv 发布日期 2026-04-18)。

## 1.5. 摘要
流式视频推理要求模型在历史无限增长但有效证据稀缺的环境中运行。在这种背景下，相关信号如同“绿洲”——微小、关键且极易被冗余的“沙漠”所淹没。扩大内存只会扩大沙漠，而激进压缩则会干涸绿洲。真正的难点不在于记住多少，而在于知道去哪里找。因此，本文提出了 **OASIS**，一个新颖的流式视频推理框架，通过结构化、按需检索来解决这一挑战。它将流式历史组织为<strong>分层事件 (Hierarchical Events)</strong>，并将推理过程视为受控的细化过程：首先进行短上下文的粗略推理，仅在出现不确定性时才进行基于语义的精确检索。由于检索由高层意图驱动而非嵌入相似度，检索到的记忆更准确、噪声更少。此外，该机制是即插即用、无需训练的，可轻松附加到不同的流式多模态大语言模型 (Streaming MLLM) 主干网络上。跨多个基准和主干网络的实验表明，OASIS 在长期准确性、组合推理能力方面取得了显著增益，同时保持了有限的 Token 成本和低请求延迟。

## 1.6. 原文链接
*   **原文链接:** https://arxiv.org/abs/2604.17052
*   **PDF 链接:** https://arxiv.org/pdf/2604.17052v1
*   **代码库:** https://github.com/Solus-sano/OASIS

    ---

# 2. 整体概括

## 2.1. 研究背景与动机

### 核心问题
流式视频理解（Streaming Video Understanding）旨在让模型像人类一样实时感知连续的视频流，例如自动驾驶、安防监控或 AR 眼镜中的应用。然而，这一任务面临两个极端的困境：
1.  <strong>注意力崩溃 (Attention Collapse):</strong> 如果保留所有过去的帧，上下文窗口会无限膨胀，导致模型无法聚焦于当前关键信息，被大量无关的历史噪声淹没。
2.  <strong>信息丢失 (Information Loss):</strong> 为了节省空间而进行的过度压缩或稀疏采样，可能会永久擦除对回答特定问题至关重要的细微证据。

### 现有方法的局限性
现有的长视频理解方法主要分为两类，但均不适合流式场景：
*   **离线全上下文方法:** 假设视频是固定的且可回溯，这在实时流式中不可行，因为数据源源不断产生，无法一次性获取全部。
*   <strong>传统 RAG (检索增强生成):</strong> 通常基于向量相似度直接检索原始查询。在视频中，这往往导致检索到“视觉上相似”但“语义上无关”的记忆（例如，只匹配到“教室”，却忽略了关键的物体特征）。

### 创新思路
作者受到人类认知过程的启发：人类不会记住每一帧画面，而是将大部分细节存入深层记忆，仅在工作记忆中保留最近的内容。当面对不确定的问题时，人类会主动回忆特定的时刻（寻找“绿洲”）。因此，OASIS 的核心动机是将流式视频推理重构为一个<strong>时间路由 (Temporal Routing)</strong> 任务——重点不是存储更多历史，而是精确定位过去历史中的决定性区域。

## 2.2. 核心贡献/主要发现

1.  **范式重构:** 将流式视频推理从“容量扩展问题”重新定义为“时间路由问题”，强调按需定位关键证据的重要性。
2.  **OASIS 框架:** 提出了一个无需训练、即插即用的架构，包含：
    *   <strong>分层事件记忆 (Hierarchical Event Memory):</strong> 包括高保真短窗口、中分辨率缓冲区和多分辨率事件森林（Event Forest）。
    *   <strong>两阶段推理策略 (Two-Phase Reasoning):</strong> 先进行粗推理（Coarse Reasoning），若信息不足则触发细推理（Fine Reasoning），通过语义假设引导精准检索。
3.  **性能验证:** 在 OVO-Bench、StreamingBench 等基准测试上，OASIS 显著提升了长程准确性和组合推理能力，同时大幅降低了 Token 消耗和显存占用，证明了结构化访问是提升时序智能的关键。

    ---

# 3. 预备知识与相关工作

## 3.1. 基础概念

*   <strong>流式视频 (Streaming Video):</strong> 指以连续、不可逆的方式接收的视频数据流。模型必须在数据到达的瞬间进行处理，无法预先获取整个视频的完整性。
*   <strong>多模态大语言模型 (MLLM):</strong> 结合视觉编码器和大语言模型的架构，能够处理图像/视频输入并生成文本输出（如 Qwen2-VL, LLaVA）。
*   <strong>注意力坍塌/崩溃 (Attention Collapse):</strong> 在大模型处理超长序列时，注意力机制难以区分重要和非重要信息，导致模型“迷失”在噪声中，性能急剧下降的现象。
*   <strong>检索增强生成 (RAG):</strong> 一种技术，通过从外部知识库中检索相关信息并将其作为上下文输入给 LLM，以提高回答的准确性和事实性。

## 3.2. 前人工作与技术演进

| 类别 | 代表方法 | 局限性与差距 |
| :--- | :--- | :--- |
| <strong>长视频理解 (Offline)</strong> | VideoTree, VideoMind, LongVA | 假设视频已完全录制且固定。需要重新处理整个视频结构，无法适应动态增长的实时流。 |
| <strong>流式视频理解 (Online)</strong> | Flash-VStream, StreamChat | 采用堆叠或压缩策略。刚性地将检索到的线索与当前帧拼接，导致异构时间信息纠缠，引发注意力崩溃。 |
| **标准 RAG** | Iterative RAG | 假设用户查询本身就是完美的检索查询。但在复杂多步交互中，原始查询往往过于模糊，无法精准定位视频中的特定片段。 |

## 3.3. 差异化分析

OASIS 与传统 RAG 的根本区别在于**检索的驱动方式**：
*   **Naive RAG:** $Query \rightarrow Embedding \rightarrow Similarity Search$。容易受到视觉噪音干扰，检索结果可能语义无关。
*   **OASIS:** $Current Context \rightarrow Model Thought $\rightarrow`Semantic Hypothesis`\rightarrow`Targeted Retrieval`。模型先思考“我需要什么信息才能回答这个问题？”，生成一个高阶语义假设（如“穿着红衣服的人在厨房”），再用这个假设去检索。这种<strong>意图驱动 (Intent-Driven)</strong> 的检索大幅提高了准确率。

    ---

# 4. 方法论

OASIS 的核心由两部分组成：**分层事件记忆系统** 和 **两阶段推理策略**。

## 4.1. 分层事件记忆 (Hierarchical Event Memory)

为了平衡短期细节和长期历史，OASIS 维护了三个层级的记忆结构：

### 4.1.1. 记忆层级详解

1.  <strong>高保真短窗口 (High-Fidelity Short Window, $W_s$):</strong>
    *   **作用:** 捕捉当前的即时感知细节。
    *   **定义:** 保留当前时刻前 $\tau_s$ 秒内的帧，帧率为 $r_s$（较高，如 2fps）。
    *   **优势:** 提供高清晰度，防止注意力分散。

2.  <strong>中分辨率缓冲区 (Medium-Resolution Buffer, $W_m$):</strong>
    *   **作用:** 保存近期但非即刻的结构信息，扩大感知视野。
    *   **定义:** 保留当前时刻前 $\tau_m$ 秒内的帧，帧率为 $r_m$（较低，如 1fps）。
    *   **优势:** 补充短时窗口之外的上下文线索。

3.  <strong>多分辨率事件层次结构 (Multi-Resolution Event Hierarchy / Event Forest):</strong>
    *   **作用:** 总结长期历史，解决线性增长导致的上下文溢出问题。
    *   **构建:** 将视频流分割为非重叠的时间窗口，每个窗口提取关键帧并生成文本摘要，形成一个初始节点（Level-0 Leaf Node）。
    *   **节点结构:** 每个节点 $R_j$ 包含：
        $$ \mathbf{R}_{j} = \big([t_{s}^{(j)}, t_{e}^{(j)}], \mathbf{F}_{j}, s_{j}, \mathbf{e}_{j}, d_{j}\big) $$
        *   $[t_{s}^{(j)}, t_{e}^{(j)}]$: 时间区间。
        *   $\mathbf{F}_{j}$: 关键帧张量。
        *   $s_{j}$: 由 MLLM 生成的文本摘要。
        *   $\mathbf{e}_{j} = \mathbf{E}(s_{j})$: 摘要的嵌入向量（Embedding）。
        *   $d_{j}$: 层次级别（Level）。

### 4.1.2. 事件森林的动态合并 (Node Merging)

为了防止根节点（Root Nodes）无限增长，当根节点数量超过阈值 $n_r$ 时，触发合并机制。

*   **合并评分公式:**
    为了决定哪些相邻节点应该合并，OASIS 使用以下评分函数计算相邻根节点对 $(\mathbf{R}_{j}, \mathbf{R}_{k})$ 的分值：
    $$ \operatorname{score} \left(\mathbf {R} _ {j}, \mathbf {R} _ {k}\right) = \cos \left(\mathbf {e} _ {j}, \mathbf {e} _ {k}\right) - \lambda \left(d _ {j} + d _ {k}\right) $$
    *   **$\cos(\mathbf{e}_j, \mathbf{e}_k)$**: 余弦相似度。促进语义和时间连贯的事件融合。
    *   **$\lambda (d_j + d_k)$**: 层级惩罚项。$\lambda$ 是超参数。惩罚合并高层级节点，以避免过度抽象，保留记忆的粒度。
    *   **$\lambda$ 的作用:** 如果 $\lambda$ 过大，模型倾向于保持浅层节点（避免合并深层节点）；如果过小，模型可能过早合并高层节点，丢失细节。

*   **合并操作:**
    选出的节点对被融合为新的父节点 $R_l$：
    $$ \begin{array}{r l} & {\mathbf {R} _ {l} = \big([ t _ {s} ^ {(l)}, t _ {e} ^ {(l)} ], \mathbf {F} _ {l}, \mathbf {s} _ {l}, \mathbf {e} _ {l}, d _ {l} \big),} \\ & {\qquad t _ {s} ^ {(l)} = t _ {s} ^ {(j)}, \quad t _ {e} ^ {(l)} = t _ {e} ^ {(k)},} \\ & {\qquad \mathbf {F} _ {l} = \mathrm{Uniform} (\mathbf {F} _ {j} \oplus \mathbf {F} _ {k})} \\ & {\qquad s _ {l} = \mathrm{Merge} \big(s _ {j}, k _ {k} \big),} \\ & {\qquad \mathbf {e} _ {l} = \mathbf {E} (s _ {l}),} \\ & {\qquad d _ {l} = \max \left(d _ {j}, d _ {k}\right) + 1.} \end{array} $$
    *   $\mathrm{Merge}(\cdot)$ 是由 LLM 执行的摘要合并过程，确保不丢失关键信息。

### 4.1.3. QA 摘要 (QA Summary)

除了视频内容，OASIS 还维护一个历史问答摘要 $s_{qa}$，用于解决多轮对话中的代词消歧义和命名一致性。
$$ s _ {\mathrm{qa}} \leftarrow \operatorname{LLM} \bigl (s _ {\mathrm{qa}}, (q _ {i}, a _ {i}) \bigr). $$

## 4.2. 两阶段推理策略 (Two-Phase Reasoning)

这是 OASIS 实现“按需检索”的核心流程。

### 4.2.1. 第一阶段：粗推理 (Coarse Reasoning)

*   <strong>输入上下文 ($C_{coarse}$):</strong> 仅包含短窗口 $W_s$、中分辨率缓冲区 $W_m$、事件森林中所有根节点的摘要 $\{s_j\}$ 以及 QA 摘要 $s_{qa}$。
*   **过程:**
    1.  模型接收问题 $q_i$ 和 $C_{coarse}$。
    2.  模型生成初步响应 $\hat{a}_i$。
    3.  **自我评估:** 模型被提示判断当前上下文是否足以回答问题。
        *   如果足够：输出包裹在 $<answer>...</answer>$ 标签中的最终答案。
        *   如果不足：输出包含 `<tool_call>` 标记的信号，触发细推理。
*   **目的:** 避免不必要的检索开销，抑制注意力分散，优先利用高频、高分辨率的近期信息。

### 4.2.2. 第二阶段：细推理 (Fine Reasoning)

当粗推理失败时进入此阶段。

*   <strong>步骤 1: 生成检索查询 (Retrieval Query Generation)</strong>
    模型不直接使用原始问题 $q_i$ 进行检索，而是基于当前的思维过程生成一个<strong>高阶语义内部查询 (Semantic Hypothesis)</strong> $I_i$。
    *   *示例:* 问题 “刚才有人吗？” $\rightarrow$ 生成的查询 $I_i$: “客厅里的人”。
    *   *优势:* 过滤掉了无关的背景噪音，提供了更精准的检索线索。

*   **步骤 2: 向量编码与相似度匹配**
    使用嵌入编码器 $\mathbf{E}$ 将 $I_i$ 转换为向量 $\mathbf{E}(I_i)$，并在事件森林和 QA 历史中进行匹配。

*   <strong>步骤 3: 贪婪剪枝检索 (Greedy Pruning Retrieval)</strong>
    为了确保信息的多样性，避免同时检索父节点和子节点（造成冗余），算法执行以下步骤：
    1.  计算所有候选节点与 $I_i$ 的余弦相似度。
    2.  选择得分最高的节点加入结果集。
    3.  **剪枝:** 从候选池中移除该节点的所有祖先和后代。
    4.  重复直到选出 $k_f$ 个事件节点和 $k_q$ 个 QA 对。

*   **步骤 4: 最终回答**
    将检索到的细粒度内容 $C_{fine}$（关键帧和 QA 对）拼接到上下文中，模型生成最终答案 $a_i$。
    $$ a _ {i} \leftarrow \operatorname{MLLM} \left(p _ {\text { sys }}, \mathbf {C} _ { \text { coarse }}, q _ {i}, \mathbf {C} _ { \text { fine }} \right). $$

---

# 5. 实验设置

## 5.1. 数据集

1.  **OVO-Bench [24]:**
    *   **特点:** 专注于时间敏感的在线理解。包含 644 个视频，涵盖体育、游戏等多个领域。
    *   **子集:**
        *   <strong>Perception (感知):</strong> 测试实时视觉感知能力（如 OCR、属性识别、未来预测），考验模型是否会被历史信息干扰（注意力崩溃测试）。
        *   <strong>Backward (回溯):</strong> 测试长期记忆检索能力（如情节记忆、动作序列识别），考查模型能否找到过去的决定性证据。
2.  **StreamingBench [17]:**
    *   **特点:** 900 个视频，模拟连续多轮 QA 交互。
    *   **子集:** 重点关注 MCU (误导性上下文理解)、ACU (异常上下文理解) 和 SQA (顺序问答)。
3.  **StreamBench [41]:**
    *   **特点:** 开放式多轮交互基准，问题更自由，侧重对话连贯性和长短期记忆搜索。
4.  <strong>HourVideo [3] (附录):</strong>
    *   **特点:** 第一人称视角视频，时长 20-120 分钟，用于评估超长期记忆。

## 5.2. 评估指标

由于论文主要报告的是准确率（Accuracy %），未提供复杂的自定义损失函数指标，因此我们主要关注以下分类指标：

### 准确率 (Accuracy)
1.  **概念定义:** 衡量模型回答正确的问题占总问题数的比例。在多-choice 问答中，模型选择的选项是否与 Ground Truth 一致。
2.  **数学公式:**
    $$ \text{Accuracy} = \frac{N_{correct}}{N_{total}} \times 100\% $$
3.  **符号解释:**
    *   $N_{correct}$: 模型回答正确的样本数量。
    *   $N_{total}$: 总评测样本数量。

## 5.3. 对比基线

*   **离线 MLLMs:** Gemini-1.5 Pro, GPT-4o, LongVA, InternVL2 等。这些模型拥有最强的通用推理能力，但受限于上下文窗口长度，无法直接处理完整流视频。
*   <strong>在线 MLLMs (SOTA):</strong> Flash-VStream, VideoLLM-online, Dispider, StreamChat。这些是专门针对流式视频设计的基线模型。

## 5.4. 实现细节
*   **主干网络:** Qwen2.5-VL-7B, Qwen3-VL-8B, GLM-4.6V。
*   **内存配置:** 短窗口 $\tau_s=8s$ (2fps)，中分辨率 $\tau_m=32s$ (1fps)。
*   **事件森林:** 每个节点 16 个关键帧，根节点上限 $n_r=4$，合并惩罚 $\lambda=0.1$。
*   **检索参数:** 每次检索 $k_f=2$ 个事件节点，$k_q=1$ 个 QA 对。

    ---

# 6. 实验结果与分析

## 6.1. 核心结果分析

### OVO-Bench 表现
下表展示了 OASIS 在 OVO-Bench 上的显著优势。特别是 <strong>Perception (感知)</strong> 任务，OASIS 帮助 Qwen3-VL-8B 提升了 **+11.35%** 的平均准确率。这直接证明了“短上下文粗推理”策略成功解决了**注意力崩溃**问题，使模型能聚焦于当下而非被旧闻干扰。在 <strong>Backward (回溯)</strong> 任务中，+6.02% 的提升证明了“按需检索”能有效弥补长期记忆缺失。

以下是原文 Table 1 的结果：

<caption>Table 1. Comparison on the OVO-Bench benchmark. We report the accuracy(%) on the Perception and Backward subset. The best results are indicated by bolding. ‡ denotes results reproduced by us, while others are taken from prior works.</caption>

<table>
<thead>
<tr>
<th rowspan="2">Model</th>
<th rowspan="2">frames</th>
<th colspan="6">Perception</th>
<th colspan="4">Backward</th>
</tr>
<tr>
<th>OCR</th>
<th>ACR</th>
<th>ATR</th>
<th>STU</th>
<th>FPD</th>
<th>OJR</th>
<th>Avg</th>
<th>EPM</th>
<th>ASI</th>
<th>HLD</th>
<th>Avg</th>
</tr>
</thead>
<tbody>
<tr>
<td>Gemini 1.5 Pro</td>
<td>1fps</td>
<td>85.91</td>
<td>66.97</td>
<td>79.31</td>
<td>58.43</td>
<td>63.37</td>
<td>61.96</td>
<td>69.32</td>
<td>58.59</td>
<td>76.35</td>
<td>52.64</td>
<td>62.54</td>
</tr>
<tr>
<td>GPT-4o</td>
<td>64</td>
<td>69.80</td>
<td>64.22</td>
<td>71.55</td>
<td>51.12</td>
<td>70.30</td>
<td>59.78</td>
<td>64.46</td>
<td>57.91</td>
<td>75.68</td>
<td>48.66</td>
<td>60.75</td>
</tr>
<tr>
<td>Qwen2-VL-72B</td>
<td>64</td>
<td>65.77</td>
<td>60.55</td>
<td>69.83</td>
<td>51.69</td>
<td>69.31</td>
<td>54.35</td>
<td>61.92</td>
<td>52.53</td>
<td>60.81</td>
<td>57.53</td>
<td>56.95</td>
</tr>
<tr>
<td>Flash-VStream-7B</td>
<td>1fps</td>
<td>24.16</td>
<td>29.36</td>
<td>28.45</td>
<td>33.71</td>
<td>25.74</td>
<td>28.80</td>
<td>28.37</td>
<td>39.06</td>
<td>37.16</td>
<td>5.91</td>
<td>27.38</td>
</tr>
<tr>
<td>Qwen2.5-VL-7B ‡</td>
<td>0.5fps</td>
<td>76.51</td>
<td>57.80</td>
<td>68.10</td>
<td>46.63</td>
<td>66.34</td>
<td>56.52</td>
<td>60.93</td>
<td>49.83</td>
<td>58.11</td>
<td>44.62</td>
<td>50.24</td>
</tr>
<tr style="background-color: #e6f7ff;">
<td>+ OASIS</td>
<td>-</td>
<td>85.23</td>
<td>72.48</td>
<td>66.38</td>
<td>52.25</td>
<td>67.33</td>
<td>64.67</td>
<td>67.26</td>
<td>51.85</td>
<td>58.78</td>
<td>48.92</td>
<td>52.61</td>
</tr>
<tr>
<td>Qwen3-VL-8B ‡</td>
<td>0.5fps</td>
<td>83.89</td>
<td>58.72</td>
<td>70.69</td>
<td>56.18</td>
<td>69.31</td>
<td>64.13</td>
<td>66.79</td>
<td>51.18</td>
<td>60.81</td>
<td>43.55</td>
<td>51.19</td>
</tr>
<tr style="background-color: #e6f7ff;">
<td>+ OASIS</td>
<td>-</td>
<td>91.95</td>
<td>80.73</td>
<td>81.03</td>
<td>67.42</td>
<td>67.33</td>
<td>79.89</td>
<td>78.14</td>
<td>61.95</td>
<td>60.14</td>
<td>47.31</td>
<td>57.21</td>
</tr>
</tbody>
</table>

*注意：虽然 Gemini 1.5 Pro 在绝对数值上很高，但它是离线模型，且 OASIS 在同等在线协议下相比原生 Qwen3 提升了约 11%，这在工程上是非常巨大的进步。*

### StreamingBench 表现
OASIS 在所有子任务上均有提升，特别是在 <strong>MCU (Misleading Context Understanding, 误导性上下文理解)</strong> 上。这表明 OASIS 能够有效抵抗早期帧引入的干扰信号，保持对当前真实状态的判断。

以下是原文 Table 2 的结果：

<caption>Table 2. Comparison on StreamingBench. We report accuracy(%) on All Real-Time Video Understanding (Real-Time All), Misleading Context Understanding (MCU), Anomaly Context Understanding (ACU), and Sequential Question Answering (SQA).</caption>

<table>
<thead>
<tr>
<th>Model</th>
<th>frames</th>
<th>Real-Time All</th>
<th>ACU</th>
<th>MCU</th>
<th>SQA</th>
</tr>
</thead>
<tbody>
<tr>
<td>Gemini 1.5 pro</td>
<td>1 fps</td>
<td>75.69</td>
<td>51.41</td>
<td>40.73</td>
<td>54.80</td>
</tr>
<tr>
<td>GPT-4o</td>
<td>64</td>
<td>73.28</td>
<td>41.20</td>
<td>38.40</td>
<td>32.80</td>
</tr>
<tr>
<td>Qwen2.5-VL-7B ‡</td>
<td>0.5 fps</td>
<td>65.99</td>
<td>33.20</td>
<td>30.12</td>
<td>34.00</td>
</tr>
<tr style="background-color: #e6f7ff;">
<td>+ OASIS</td>
<td>-</td>
<td>70.59</td>
<td>38.80</td>
<td>36.00</td>
<td>46.00</td>
</tr>
<tr>
<td>Qwen3-VL-8B ‡</td>
<td>0.5 fps</td>
<td>72.83</td>
<td>35.63</td>
<td>35.74</td>
<td>43.90</td>
</tr>
<tr style="background-color: #e6f7ff;">
<td>+ OASIS</td>
<td>-</td>
<td>78.22</td>
<td>42.74</td>
<td>49.60</td>
<td>48.40</td>
</tr>
</tbody>
</table>

## 6.2. 消融实验与参数分析

### 记忆组件消融 (Table 4)
*   **Short Window Only:** Perception 高 (77.66)，但 Backward 低 (51.93)。说明短期记忆好，但不能回溯。
*   **Event Forest + Short Window:** Backward 提升至 57.21。证明分层记忆对于长期依赖至关重要。
*   **Full OASIS:** 综合性能最佳 (Perception 78.14, Backward 57.21)。

### 推理策略消融 (Table 5)
*   <strong>w/o RAG (无检索):</strong> Backward 大幅下降。证明按需检索是解决长程问题的关键。
*   <strong>Naïve RAG (朴素检索):</strong> 使用原始问题检索，效果不如 OASIS 的语义假设检索。证明<strong>“计划-检索”</strong>优于直接检索。
*   <strong>Flatten Memory (扁平化记忆):</strong> 不限制根节点数量会导致性能下降。证明**有界的、结构化的合并**比无限堆积更高效且不易出错。

### Token 消耗与延迟 (Figure 4 & Table 6)
*   **Token:** OASIS 将每查询的 Token 消耗稳定在 ~10k，而全上下文基线可达 29k+。
*   **延迟:** 尽管增加了两阶段推理，但由于检索本身极快 (0.11s)，且异步更新内存，端到端延迟增加可控，满足实时性要求。

    ---

# 7. 总结与思考

## 7.1. 结论总结
OASIS 提出了一种高效的流式视频推理范式，通过**分层事件记忆**和**按需语义检索**，巧妙地平衡了短期感知的清晰度与长期记忆的可用性。它摒弃了试图保留所有历史或盲目压缩的传统思路，转而模仿人类的“寻找绿洲”机制，只在必要时才深入挖掘历史。实验证明，该方法在无需训练的情况下，能显著提升主流 MLLM 在流式场景下的鲁棒性和准确性。

## 7.2. 局限性与未来工作
*   **局限性:**
    1.  **多跳推理能力有限:** 目前主要依赖零样本推理，对于需要复杂多步逻辑链的任务，可能不够稳健。
    2.  **细粒度视觉接地:** 检索依赖于文本摘要的嵌入相似度，可能在极度细微的视觉差异（如两个极其相似的物体）上失效。
*   **未来工作:** 作者计划构建指令微调数据集，对模型进行监督训练，使其学会更优的搜索策略，从而从“提示驱动”升级为“学习驱动的代理检索”。

## 7.3. 个人启发与批判

*   **启发:** OASIS 最大的启示在于<strong>“主动推理”</strong> (Active Reasoning) 的价值。传统的 VLM 往往是被动地接收所有输入，而 OASIS 赋予了模型“质疑当前信息不足”并“主动搜索”的能力。这种 **Agent-like** 的思维模式（Plan -> Retrieve -> Verify）是未来通用人工智能的重要方向。
*   **潜在问题:**
    1.  **错误传播风险:** 如果第一阶段“粗推理”错误地判断“信息不足”并触发了错误的检索查询（Semantic Hypothesis），可能会导致检索到完全无关的内容，进而污染最终答案。这需要模型具备极高的自我反思能力。
    2.  **计算开销:** 虽然 Token 减少了，但频繁调用 MLLM 进行摘要生成、合并和检索规划会增加 CPU/GPU 的调度开销。在极端低功耗设备上，这种频繁的轻量级推理可能比简单的重推理更耗电。