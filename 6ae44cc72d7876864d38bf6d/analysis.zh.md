# 1. 论文基本信息
## 1.1. 标题
Visual Agentic Memory: Enabling Online Long Video Understanding via Online Indexing, Hierarchical Memory, and Agentic Retrieval（视觉代理记忆：通过在线索引、分层记忆与代理检索实现在线长视频理解）

## 1.2. 作者
Aiden Yiliu Li, Nels Numan, Anthony Steed（隶属机构：伦敦大学学院 University College London）

## 1.3. 发表期刊/会议
该论文目前以预印本（Preprint）形式发布在 arXiv 平台上。arXiv 是计算机科学、人工智能与计算机视觉领域最核心的开放获取文献库之一，虽非传统同行评议会议或期刊，但在前沿 AI 研究中具有极高的传播效率与学术参考价值。

## 1.4. 发表年份
2026年（提交/公开时间标注为 2026-05-15）

## 1.5. 摘要
长视频理解不能仅依赖更大的上下文窗口，还需要一种能够决定保留哪些视觉证据、在长跨度内保持可搜索性，并将后续推理扎根于可恢复观测而非单纯压缩潜状态的记忆机制。本文提出视觉代理记忆（Visual Agentic Memory, VAM），一个无需训练的框架，包含三个核心组件：在线索引支持在流式约束下选择性保留证据；分层记忆采用平行表示法将时间上下文与空间观测对齐；代理检索在生成答案前对候选证据进行搜索、检查与验证。在 OVO-Bench 上，VAM 取得最高的实时感知与回溯追踪平均得分（68.41），优于直接使用相同底层多模态大语言模型（Gemini 3 Flash）的端到端基线（67.46）。在为期51天、超105小时的月尺度 MM-Lifelong 评测中，VAM 准确率达到 17.11%，仅次于使用 GPT-5 的 ReMA 方法（17.62%）。结果表明，将视觉记忆视为显式、可检查、可查询的基底，能显著提升长跨度视频理解能力。代码已开源。

## 1.6. 原文链接
- 原文链接: https://arxiv.org/abs/2605.16481
- PDF 链接: https://arxiv.org/pdf/2605.16481v1
- 发布状态: 预印本（arXiv Preprint），尚未正式录用至顶级会议或期刊。

  ---

# 2. 整体概括
## 2.1. 研究背景与动机
随着可穿戴设备与环境传感器的普及，高带宽视频捕获已成为现实，但如何将无界视频流转化为稳定、可查询、可审计的记忆基底仍极具挑战。现代多模态系统虽能处理大量视觉上下文，却在维持“发生了什么、在哪里发生、场景如何演变”的可用记录方面存在明显短板。现有范式面临三大困境：直接长上下文模型会随时长增长出现注意力稀释；紧凑记忆方案虽提升可扩展性，却常导致可恢复性坍塌（即丢弃细粒度视觉证据后无法回溯验证）；递归代理方法则易产生记忆漂移，且缺乏原始观测的显式保留机制。本文的切入点在于打破“仅靠扩大上下文窗口”的思维定式，将长视频理解重构为**索引、存储与检索的协同编排问题**，主张将原始帧作为一等公民证据保留，并通过显式的检索优先架构解决长跨度下的证据定位与验证难题。

## 2.2. 核心贡献与主要发现
- **概念重构：** 首次将在线长视频理解明确表述为“可恢复视觉记忆问题”，强调证据的可追溯性与可查询性。
- **无训练框架 VAM：** 提出一种完全无需微调的检索优先架构，将连续索引与查询时的推理解耦，支持增量式内存构建。
- **平行时空分层表示：** 引入层级化记忆结构，同步维护事件级时间摘要与原始帧级空间证据，确保从宏观时间假设到微观视觉验证的无损过渡。
- **实证突破：** 成功扩展至月尺度流媒体（51天/105.6小时），仅保留原始视频的 0.06% 帧数即可实现高精度问答；在 OVO-Bench 实时与回溯任务上刷新基线纪录，证实了显式视觉记忆基底的工程与算法价值。

  ---

# 3. 预备知识与相关工作
## 3.1. 基础概念
为帮助初学者建立认知基石，此处对理解本文至关重要的术语进行通俗阐释：
- <strong>多模态大语言模型（Multimodal Large Language Models, MLLMs）：</strong> 能够同时处理文本、图像、视频等跨模态输入，并具备复杂推理与生成能力的深度学习模型。它们是本文的推理与摘要核心引擎。
- <strong>流式视频（Streaming Video）：</strong> 指连续、不间断输入的监控或第一人称视角视频流，具有时间长、数据量大、无法预知未来的特性。
- <strong>代理检索（Agentic Retrieval）：</strong> 借鉴智能体（Agent）范式的检索机制。模型不再被动接受所有上下文，而是主动规划“搜索-假设-检查”循环，按需调用工具访问外部知识库或记忆库，并最终输出基于具体证据的回答。
- <strong>事实锚定/基于证据的回答（Grounded Answer）：</strong> 模型生成的结论必须附带明确的证据来源（如具体时间戳或原始帧引用），杜绝凭空捏造幻觉。
- <strong>注意力稀释（Attention Dilution）：</strong> 当序列长度极长时，Transformer 模型的自注意力机制难以聚焦关键信息，导致早期重要细节被淹没。

## 3.2. 前人工作与脉络
该领域的技术演进大致经历三个阶段：
1. <strong>直接生成推理（Direct Generative Inference）：</strong> 依赖固定频率采样或上下文提示，直接解码答案。受限于硬件上下文容量，极易因序列过长而失效。
2. <strong>压缩记忆建模（Compressed Memory Modelling）：</strong> 如 MovieChat(+)、FluxMem 等。通过稀疏保留或渐进压缩降低存储压力，但牺牲了细粒度证据，导致后期无法进行逐帧验证。
3. <strong>代理推理（Agentic Reasoning）：</strong> 如 ReMA、EventMemAgent 等。通过迭代工具调用、图结构记忆或多智能体协作增强规划能力。然而多数代理仍以压缩文本或抽象表征为主，未将原始 RGB 帧作为可查询基底，容易引发全局定位坍塌。

## 3.3. 差异化分析
本文 VAM 与前述工作的核心分野在于<strong>“检索优先（Retrieval-First）”</strong>与“证据保全”的设计哲学。不同于递归信念更新或纯文本摘要链，VAM 坚持将原始帧及其嵌入向量作为首类证据保留；索引阶段采用边界敏感的自适应去重而非固定阈值；检索阶段强制引入“视觉检查（Inspect）”动作，要求模型在得出结论前必须直视候选帧。这种设计从根本上切断了幻觉传播路径，将长视频理解从“上下文扩容竞赛”转向“记忆基底基建”。

---

# 4. 方法论
## 4.1. 方法原理与直觉
VAM 的核心直觉是<strong>“索引与推理解耦，记忆与查询并行”</strong>。系统不试图一次性吞下无限视频，而是让索引模块在后台持续过滤冗余、捕捉显著变化，形成结构化记忆；当用户提问时，检索模块像侦探一样，先在时间摘要层进行粗筛，再在原始帧层进行精查，通过多轮交互逼近真相。该架构摒弃了昂贵的离线预处理（如光流计算），完全依赖在线滑动窗口与自适应统计量实现无训练部署。

## 4.2. 核心架构与数据流
系统由三层耦合模块组成，通过异步编排协调：

![Figure 3: System architecture. Three coupled layers (Online Indexing, Hierarchical Memory, and Agentic Retrieval) feed a parallel temporal/spatial memory. At query time the agent retrieves from both representations and inspects raw frames before answering. The dashed link shows feedback driving additional retrieval.](images/3.jpg)  
*该图像是图3，展示了视觉代理记忆（VAM）的系统架构。系统包含三个耦合层：在线索引处理视频流并构建事件；分层存储维护平行的时间表示与空间表示；代理检索根据查询从两者中检索证据，经视觉检查后生成基于事实的答案，虚线箭头表示反馈机制。*

上图（原文 Figure 3）展示了 VAM 的系统架构。左侧为在线索引层，负责从密集视频流中抽提关键节点并划分事件；中间为分层记忆层，维护平行的时间与空间表示；右侧为代理检索层，接收查询后交叉访问双路记忆，经视觉验证后输出带引用的答案。虚线箭头表示反馈机制，驱动进一步检索。

## 4.3. 在线索引机制详解
在线索引将密集流转化为稀疏但保真的记忆迹线，包含三阶段流水线：
### 阶段一：帧过滤（Frame Filtering）
前置轻量启发式过滤，剔除低质量与高度冗余帧，降低神经网络处理负载。模糊检测基于拉普拉斯算子方差：
$$
\operatorname{Sharpness}(I_t) = \operatorname{Var}(\nabla^2 I_{t,\text{gray}})\tag{1}
$$
其中 $I_t$ 表示当前灰度帧，$\nabla^2$ 为二阶微分算子，$\operatorname{Var}$ 计算方差。若亮度边缘信息匮乏（方差过低），则判定为模糊帧并丢弃。随后结合结构相似性（SSIM）或均方灰度差进行冗余过滤，仅合格帧进入下一步。

![Figure 4: Frame filtering. Top: raw stream. Middle: frames rejected for blur ( $<\\tau_{blur}$ ) or redundancy. Bottom: retained keyframes proceeding to embedding.](images/4.jpg)  
*该图像是图4，展示了视频帧过滤流程图。顶部为原始输入流；中间层通过“质量门”处理：第一道门依据拉普拉斯方差小于阈值检测模糊并剔除，第二道门依据结构相似性（SSIM）大于等于阈值过滤冗余帧；底部输出保留的关键帧并送入嵌入编码器。*

上图（原文 Figure 4）展示了帧过滤流程。顶部为原始流；中部依次经过模糊门限与冗余门限，不合格帧被拦截；底部输出保留的关键帧送入嵌入编码器。

### 阶段二：嵌入提取（Embedding Extraction）
对每帧保留帧，使用预训练多模态嵌入模型生成稠密向量 $e_t \in \mathbb{R}^d$。该向量承担检索对齐与边界检测功能，而重型 MLLM 专责摘要生成与视觉检查，实现算力分工。

### 阶段三：记忆更新与边界保留的时刻提交（Moment Commit）
系统通过比较新帧与参考帧的语义距离决定是否触发记忆提交：
$$
d_c(\mathbf{e}_t, \mathbf{e}_{ref}) = 1 - \frac{\mathbf{e}_t \cdot \mathbf{e}_{ref}}{\|\mathbf{e}_t\| \|\mathbf{e}_{ref}\|}\tag{2}
$$
其中 $\mathbf{e}_t$ 为新帧嵌入，$\mathbf{e}_{ref}$ 为当前参考帧嵌入，$\cdot$ 为点积运算，$\|\cdot\|$ 为 L2 范数。该公式计算余弦距离，值越大代表语义差异越显著。由于固定阈值难以适应不同场景动态，VAM 维护滑动距离历史 $H_d$，并采用 Otsu 最大类间方差法自适应生成去重阈值：
$$
\tau_{dedup} \approx \text{AdaptiveThreshold}(\mathcal{H}_d).\tag{3}
$$
若 $d_c \leq \tau_{dedup}$，帧被缓冲视为冗余；若 $d_c > \tau_{dedup}$，则缓冲终点被提交为一个<strong>时刻（Moment）</strong>（含原始帧、嵌入与时戳），新帧成为参考。同一套距离峰值同样用于切割事件边界，并辅以最大时长上限防止事件膨胀。

![Figure 5: Adaptive deduplication. When $d_{c}$ exceeds the adaptive $\\tau_{dedup}$ , buffered moments are committed and the reference is reset. The same distance spikes drive event formation.](images/5.jpg)  
*该图像是Figure 5示意图，展示了自适应去重机制。图中横轴为时间流，纵轴为余弦距离 $d_c(e_t, e_{ref})$。当距离曲线超过橙色虚线表示的自适应阈值 $ au_{dedup}$ 时，触发事件形成并重置参考帧集（Commit Moment）。下方的连续帧流标记了缓冲期与新的参考点。*

上图（原文 Figure 5）展示了自适应去重机制。横轴为时间流，纵轴为余弦距离曲线。橙色虚线为动态阈值 $\tau_{dedup}$。当距离突破阈值时，触发时刻提交并重置参考系，下方的连续标记展示了缓冲期与新区间的划分。

## 4.4. 分层记忆构建
记忆按老化程度划分为近（Recent）、中（Mid）、远（Long）三层，压缩强度随时间递增。相邻时刻根据距离边界聚类为事件：
$$
E_i = \{m_{s_i}, \dots, m_{e_i}\}\tag{4}
$$
每个事件 $E_i$ 包含保留的时刻集合。其时间表示由 MLLM 生成摘要：
$C_i = \text{MLLM}(E_i)\tag{5}$
空间表示则完整保留该事件的原始帧与嵌入。两表示共享元数据（时间戳、事件ID），使检索器能在“时间假设”与“视觉验证”间无缝切换，避免对齐损失。

## 4.5. 代理检索与验证闭环
检索为有界的多轮循环。每轮 $k$，MLLM 接收查询 $Q$ 与历史 $C_{k-1}$，执行观察-假设-检查范式。动作集定义为：
$$
a_k \in \{\text{search, inspect, summarize, answer}\}
$$
检索采用混合时空策略。时间检索对事件摘要打分：$S_{TEMP}(d_i) = \cos(\mathbf{q}_k, \mathbf{v}_{d_i})$；空间检索对帧嵌入打分：$S_{VIS}(F_t) = \cos(\mathbf{q}_k, \mathbf{e}_t)$。命中后触发视觉检查：
$$
O_k = \text{Inspector}(\mathcal{X}_k^{vis}, \mathcal{X}_k^{temp}, Q)\tag{6}
$$
检查器直接审视候选帧，裁决冲突、消除歧义，是防范幻觉的核心防线。终止条件为证据充分、预算耗尽或收益停滞。最终输出必须携带 `best_ref`（指向具体回合与结果的指针），确保回答严格耦合于可核查实例。

---

# 5. 实验设置
## 5.1. 数据集选择
- **OVO-Bench：** 包含 644 段视频与约 3000 个查询，时长从几分钟至半小时不等。核心测试**时间戳条件操作**，即模型只能基于查询时刻之前已发生的观测作答。严格贴合流式约束，适合评估系统的实时响应与回溯定位能力。
- <strong>MM-Lifelong (train@month)：</strong> 涵盖 51 天内连续拍摄的 105.6 小时生活流视频。证据常被巨大时间间隔分割，且干扰内容极多。人类准确率与模型差距逾 70 个百分点，专为暴露端到端模型的工作记忆瓶颈与代理的全局定位坍塌而设计。

## 5.2. 评估指标体系
### 实时视觉感知（Real-Time Visual Perception, RT）
- **概念定义：** 衡量系统在视频流实时推进过程中，对当下可见物体、动作、文本及场景变化的识别与追踪能力。关注点在于系统能否在“此时此刻”保持精准的感官映射。
- **数学公式：** 基准测试采用分类/问答正确率聚合，通常表示为各子任务得分的算术平均：$\text{RT} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}(\hat{y}_i = y_i)$。
- **符号解释：** $\hat{y}_i$ 为模型第 $i$ 个样本的预测答案，$y_i$ 为真实标签，$\mathbb{I}(\cdot)$ 为指示函数（成立为1，否则为0），$N$ 为该模式下的测试样本总数。

### 回溯追踪（Backward Tracing, BT）
- **概念定义：** 考察模型利用先前已发生的记忆片段回答过去事件的能力。核心挑战在于跨时段证据检索、时间顺序推理与抗干扰能力。
- **数学公式：** 同标准问答准确率聚合：$\text{BT} = \frac{1}{M}\sum_{j=1}^{M} \mathbb{I}(\hat{z}_j = z_j)$。
- **符号解释：** $\hat{z}_j$ 与 $z_j$ 分别为回溯模式下第 $j$ 题的模型预测与真值，$M$ 为回溯任务样本量。

### 准确率（Accuracy, Acc.）
- **概念定义：** 长视频问答的基础评估指标，表示模型给出完全正确选项的比例。
- **数学公式：** $\text{Acc.} = \frac{TP}{TP + FP}$（在多选题/四选一场景中常简化为精确匹配率：$\text{Acc.} = \frac{1}{K}\sum_{k=1}^{K} \mathbb{I}(\text{model}_k == \text{target}_k)$）。
- **符号解释：** `TP` 为正确预测数，`FP` 为错误预测数，$K$ 为总评测题数。

### 时间定位精度 @300秒（Ref@300）
- **概念定义：** 量化模型预测的“证据线索区间”与人工标注区间的重叠程度。为适配超长视频，将时间轴离散化为 300 秒（5分钟）的区块，仅在区块级别计算交并比。
- **数学公式：** $\text{Ref@300} = \text{IoU}_{300\text{-bin}} = \frac{|T_{pred}^{b} \cap T_{gt}^{b}|}{|T_{pred}^{b} \cup T_{gt}^{b}|}$
- **符号解释：** $T_{pred}^{b}$ 为模型预测落入的 300 秒分箱集合，$T_{gt}^{b}$ 为标注答案所在的分箱集合，$\cap$ 与 $\cup$ 分别表示集合交集与并集。

## 5.3. 对比基线模型
实验选取了三类代表性基线：① 专有闭源 MLLM（Gemini 3 Flash, GPT-4o）用于确立强底座基线；② 开源离线模型（Qwen2-VL-72B, LLaVA-Video 等）展示传统长上下文方法的天花板；③ 开源在线/代理方法（Flash-VStream, FluxMem, StreamForest, ReMA 等）覆盖流式处理、压缩记忆与递归推理三大主流路线。这些基线共同构成了当前技术演进的完整光谱，使 VAM 的定位更具说服力。

---

# 6. 实验结果与分析
## 6.1. 核心性能表现
VAM 在 OVO-Bench 上取得了 **RT+BT 平均值 68.41**，位居所有报告基线之首。相较于直接使用同等 MLLM 的端到端运行（67.46），提升了 0.95 分，证明增益完全来自记忆架构而非模型容量。VAM 在空间理解（82.19）与情景记忆（62.29）上优势尤为明显。但在前瞻主动响应（Fwd）任务上表现较弱，原因在于其“证据优先”的控制逻辑过于严谨，倾向于在未收集到决定性后续线索前就过早承诺答案。
在极具挑战的 MM-Lifelong 月尺度评测中，VAM 取得 **17.11% 准确率**，位列第二（仅次于 ReMA 的 17.62%）。其 Ref@300 仅为 3.65，低于 ReMA 的 9.91。论文解释称，VAM 以“事件”为单位检索，单个事件跨度往往远超 300 秒标注窗口，导致区块级 IoU 偏低，但这并不影响答案本身的正确性，反而证明了其在长跨度证据召回上的鲁棒性。

## 6.2. 详细结果表格
以下是原文 Table 1 的 OVO-Bench 完整结果（注：原表含多级合并表头，已严格按 HTML 规范转录）：

<table>
<thead>
<tr>
<th rowspan="2">Model</th>
<th colspan="7">Real-Time Visual Perception</th>
<th colspan="4">Backward Tracing</th>
<th colspan="4">Forward Active Responding</th>
<th rowspan="2">RT+BT Avg.</th>
<th rowspan="2">Overall</th>
</tr>
<tr>
<th>OCR</th><th>ACR</th><th>ATR</th><th>STU</th><th>FPD</th><th>OJR</th><th>Avg.</th>
<th>EPM</th><th>ASI</th><th>HLD</th><th>Avg.</th>
<th>REC</th><th>SSR</th><th>CRR</th><th>Avg.</th>
</tr>
</thead>
<tbody>
<tr><td>Human Agents</td><td>93.96</td><td>92.57</td><td>94.83</td><td>92.70</td><td>91.09</td><td>94.02</td><td>93.20</td><td>92.59</td><td>93.02</td><td>91.37</td><td>92.33</td><td>95.48</td><td>89.67</td><td>93.56</td><td>92.90</td><td>92.77</td><td>92.81</td></tr>
<tr colspan="18"><td colspan="18">Proprietary MLLMs</td></tr>
<tr><td>Gemini 3 Flash Google [2025]</td><td>86.58</td><td>68.81</td><td>79.31</td><td>58.99</td><td>70.30</td><td>70.65</td><td>72.44</td><td>58.92</td><td>76.35</td><td>52.15</td><td>62.47</td><td>35.53</td><td>74.24</td><td>61.67</td><td>57.15</td><td>67.46</td><td>64.02</td></tr>
<tr><td>GPT-4o OpenAI [2024]</td><td>69.80</td><td>64.22</td><td>71.55</td><td>51.12</td><td>70.30</td><td>59.78</td><td>64.46</td><td>57.91</td><td>75.68</td><td>48.66</td><td>60.75</td><td>27.58</td><td>73.21</td><td>59.40</td><td>53.40</td><td>62.61</td><td>59.54</td></tr>
<tr colspan="18"><td colspan="18">Open-Source Offline MLLMs</td></tr>
<tr><td>Qwen2-VL-72B Wang et al. [2024a]</td><td>65.77</td><td>60.55</td><td>69.83</td><td>51.69</td><td>69.31</td><td>54.35</td><td>61.92</td><td>52.53</td><td>60.81</td><td>57.53</td><td>56.96</td><td>38.83</td><td>64.07</td><td>45.00</td><td>49.30</td><td>59.44</td><td>56.06</td></tr>
<tr><td>LLaVA-Video-7B Zhang et al. [2025c]</td><td>69.13</td><td>58.72</td><td>68.83</td><td>49.44</td><td>74.26</td><td>59.78</td><td>63.36</td><td>56.23</td><td>57.43</td><td>7.53</td><td>40.40</td><td>34.10</td><td>69.95</td><td>60.42</td><td>54.82</td><td>51.88</td><td>52.86</td></tr>
<tr><td>LLaVA-OneVision-7B Li et al. [2025]</td><td>66.44</td><td>57.80</td><td>73.28</td><td>53.37</td><td>71.29</td><td>61.96</td><td>64.02</td><td>54.21</td><td>55.41</td><td>21.51</td><td>43.71</td><td>25.64</td><td>67.09</td><td>58.75</td><td>50.49</td><td>53.86</td><td>52.74</td></tr>
<tr><td>Qwen2-VL-7B Wang et al. [2024a]</td><td>60.40</td><td>50.46</td><td>56.03</td><td>47.19</td><td>66.34</td><td>55.43</td><td>55.97</td><td>47.81</td><td>35.48</td><td>56.08</td><td>46.46</td><td>31.66</td><td>65.82</td><td>48.75</td><td>48.74</td><td>51.22</td><td>50.39</td></tr>
<tr><td>InternVL-V2-8B Chen et al. [2024c]</td><td>67.11</td><td>60.55</td><td>63.79</td><td>46.07</td><td>68.32</td><td>56.52</td><td>60.39</td><td>48.15</td><td>57.43</td><td>24.73</td><td>43.44</td><td>26.50</td><td>59.14</td><td>54.14</td><td>46.59</td><td>51.92</td><td>50.14</td></tr>
<tr><td>LongVU-7B Shen et al. [2025]</td><td>53.69</td><td>53.21</td><td>62.93</td><td>47.75</td><td>68.32</td><td>59.78</td><td>57.61</td><td>40.74</td><td>59.46</td><td>4.84</td><td>35.01</td><td>12.18</td><td>69.48</td><td>60.83</td><td>47.50</td><td>46.31</td><td>46.71</td></tr>
<tr><td>Qwen3-VL-8B Bai et al. [2025]</td><td>75.17</td><td>58.72</td><td>72.41</td><td>57.30</td><td>70.30</td><td>59.24</td><td>65.52</td><td>56.57</td><td>69.59</td><td>12.37</td><td>46.18</td><td>47.13</td><td>67.57</td><td>52.50</td><td>55.73</td><td>55.85</td><td>55.81</td></tr>
<tr colspan="18"><td colspan="18">Open-Source Online MLLMs/Agents</td></tr>
<tr><td>Flash-VStream-7B Zhang et al. [2025a]</td><td>24.16</td><td>29.36</td><td>28.45</td><td>33.71</td><td>25.74</td><td>28.80</td><td>28.37</td><td>39.06</td><td>37.16</td><td>5.91</td><td>27.38</td><td>8.02</td><td>67.25</td><td>60.00</td><td>45.09</td><td>27.88</td><td>33.61</td></tr>
<tr><td>VideoLLM-online-8B Chen et al. [2024a]</td><td>8.05</td><td>23.85</td><td>12.07</td><td>14.04</td><td>45.54</td><td>21.20</td><td>20.79</td><td>22.22</td><td>18.80</td><td>12.18</td><td>17.73</td><td></td><td></td><td></td><td></td><td>19.26</td><td></td></tr>
<tr><td>Dispider Qian et al. [2025]</td><td>57.72</td><td>49.54</td><td>62.07</td><td>44.94</td><td>61.39</td><td>51.63</td><td>54.55</td><td>48.48</td><td>55.41</td><td>4.30</td><td>36.06</td><td>18.05</td><td>37.36</td><td>48.75</td><td>34.72</td><td>45.31</td><td>41.78</td></tr>
<tr><td>Streamo-7B (2fps*) Xia et al. [2026]</td><td>77.18</td><td>66.06</td><td>76.72</td><td>45.51</td><td>66.34</td><td>72.83</td><td>67.44</td><td>55.56</td><td>58.11</td><td>33.87</td><td>49.18</td><td>30.84</td><td>57.55</td><td>82.50</td><td>56.96</td><td>58.31</td><td>57.86</td></tr>
<tr><td>ViSpeak-7B Fu et al. [2025b]</td><td>75.17</td><td>58.72</td><td>71.55</td><td>51.12</td><td>74.26</td><td>66.85</td><td>66.28</td><td>59.93</td><td>48.65</td><td>63.98</td><td>57.52</td><td>33.81</td><td>68.52</td><td>60.42</td><td>54.25</td><td>61.90</td><td>59.35</td></tr>
<tr><td>FluxMem Xie et al. [2026]</td><td>81.20</td><td>59.60</td><td>70.70</td><td>53.40</td><td>75.20</td><td>63.00</td><td>67.18</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>
<tr><td>ThinkStream-3B Liu et al. [2026]</td><td>85.23</td><td>64.22</td><td>69.82</td><td>49.43</td><td>69.31</td><td>64.13</td><td>67.02</td><td>53.87</td><td>59.46</td><td>43.55</td><td>52.29</td><td></td><td></td><td></td><td></td><td>59.66</td><td></td></tr>
<tr><td>StreamForest-7B Zeng et al. [2025]</td><td>68.46</td><td>53.21</td><td>71.55</td><td>47.75</td><td>65.35</td><td>60.87</td><td>61.20</td><td>58.92</td><td>64.86</td><td>32.26</td><td>52.01</td><td>32.81</td><td>70.59</td><td>57.08</td><td>53.49</td><td>56.61</td><td>55.57</td></tr>
<tr><td>StreamAgent Yang et al. [2025a]</td><td>71.20</td><td>53.20</td><td>63.60</td><td>53.90</td><td>67.30</td><td>58.70</td><td>61.32</td><td>54.80</td><td>58.10</td><td>25.80</td><td>46.23</td><td>35.90</td><td>48.40</td><td>52.00</td><td>45.43</td><td>53.78</td><td>50.99</td></tr>
<tr><td>EventMemAgent Wen et al. [2026]</td><td>75.84</td><td>69.72</td><td>73.28</td><td>55.62</td><td>67.33</td><td>67.93</td><td>68.29</td><td>59.60</td><td>70.95</td><td>43.55</td><td>58.03</td><td>33.67</td><td>72.02</td><td>62.08</td><td>55.92</td><td>63.16</td><td>60.75</td></tr>
<tr colspan="18"><td colspan="18">Ours</td></tr>
<tr><td>VAM (Ours)</td><td>85.23</td><td>76.15</td><td>81.90</td><td>82.19</td><td>74.26</td><td>73.91</td><td>78.94</td><td>62.29</td><td>66.22</td><td>45.16</td><td>57.89</td><td>22.78</td><td>58.82</td><td>65.42</td><td>49.01</td><td>68.41</td><td>61.95</td></tr>
</tbody>
</table>

以下是原文 Table 3 的 MM-Lifelong train@month 完整结果：

<table>
<thead>
<tr>
<th>Method</th>
<th>Acc.</th>
<th>Ref@300</th>
<th>Method</th>
<th>Acc.</th>
<th>Ref@300</th>
</tr>
</thead>
<tbody>
<tr colspan="3"><td colspan="3">End-to-End MLLMs</td><td colspan="2">Agentic Methods</td></tr>
<tr><td>GPT-5</td><td>10.15</td><td>1.39</td><td>LongVT-7B</td><td>5.83</td><td>1.71</td></tr>
<tr><td>Qwen3-VL-235B-A22B</td><td>9.09</td><td>0.39</td><td>ReMA with GPT-5</td><td>17.62</td><td>9.91</td></tr>
<tr><td>Qwen3-VL-30B-A3B</td><td>8.33</td><td>0.48</td><td>ReMA with Qwen3VL-A22B</td><td>14.23</td><td>6.01</td></tr>
<tr><td>Video-XL-2-8B</td><td>6.02</td><td>0.00</td><td>Human</td><td>82.5</td><td>31.2</td></tr>
<tr><td>Eagle-2.5-8B</td><td>3.76</td><td>1.59</td><td colspan="3">Ours</td></tr>
<tr><td>Nemotron-v2-12B</td><td>7.52</td><td>0.19</td><td>VAM (Ours)</td><td>17.11</td><td>3.65</td></tr>
</tbody>
</table>

## 6.3. 参数设计与消融讨论
附录详细披露了系统运行的默认配置。在线索引采用 0.5 FPS 初始采样，模糊门限 $\tau_{blur}=20.0$，冗余过滤 $\tau_{ssim}=0.92$，嵌入相似度回退阈值设为 0.88。分层记忆实施严格的年龄分级：近一小时全分辨率保留；1~24小时压缩至768px、JPEG质量70；超过24小时压缩至512px、质量45。检索端采用 Pydantic 严格校验的智能体接口，限制单次搜索 Top-K≤200，单次检查最多读取16帧，循环预算硬封顶以防死循环。这些设计并非随意调参，而是为了在**可恢复性、存储开销与推理延迟**之间建立可预测的工程平衡。

---

# 7. 总结与思考
## 7.1. 结论总结
本文提出的 VAM 框架成功证明了长视频理解不应陷入“堆砌上下文窗口”的内卷。通过边界感知的在线索引、平行时空的分层记忆以及受控的代理检索闭环，系统能够将无界流转化为可审计、可追溯的证据库。在严苛的流式与月尺度评测中，VAM 以极低的存储占用（仅原始帧的 0.06%）实现了领先的问答准确率与时间定位能力，为大模型时代的长期记忆架构提供了切实可行的范式。

## 7.2. 局限性与未来方向
作者坦诚指出三大局限：① **模态不对称**：当前仅保真视觉帧，未同步保留音频与语音线索，限制了多模态交叉验证能力；② **长期扩展瓶颈**：随存档从小时迈向年，搜索空间拥挤，细粒度消歧难度呈指数上升；③ **运营成本高昂**：持续的嵌入计算、层级压缩与多轮视觉检查带来显著的推理延迟与云 API 费用。未来工作预计将向音视频联合索引、轻量化检索控制器、以及更长周期的实地部署演进。

## 7.3. 批判性思考与启发
VAM 的最大启发性在于其**认识论转向**：将视频理解从“概率性语境拟合”重新锚定为“证据型逻辑演绎”。它提醒行业，LLM 的强大生成能力若不配以可验证的外部记忆基底，极易沦为精致的幻觉发生器。在实际应用层面，该架构非常契合安防监控复盘、医疗手术日志归档、个人数字助理（Digital Twin）等强审计需求场景。
然而，需警惕的是其“证据优先”策略带来的**灵活性牺牲**。在部分需要创造性综合或隐含因果推断的任务中，过度依赖逐帧核对可能导致响应迟滞。此外，隐私合规仍是悬而未决的课题——保留原始帧意味着极高的人脸/行为数据泄露风险，未来必须在架构层内嵌差分隐私、联邦学习或自动脱敏机制。总体而言，VAM 为长视频记忆奠定了坚实的工程基石，而如何让这套系统更轻盈、更安全、更具常识推理弹性，将是下一代多模态智能体的必答题。