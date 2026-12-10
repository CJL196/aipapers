# 面向流式视频理解的语义感知自适应视觉记忆

吴航 $^{1}$ Sherin Mary Mathews $^{2}$ 蔡宇军 $^{3,\S}$ Ming-Hsuan Yang $^{1}$ 王逸维 $^{1}$ $^{1}$ 加州大学默塞德分校 $^{2}$ 美国银行 $^{3}$ 昆士兰大学 $\S$通讯作者

## 摘要

在线流式视频理解要求模型处理连续的视觉输入，并实时响应用户查询。由于数据流的无界性和用户查询时间的不可预测性，内存管理成为核心挑战。现有方法通常通过基于视觉相似性的启发式规则压缩视觉标记（tokens），或在 KV 缓存层面引入检索机制以增强压缩效果。然而，压缩决策往往缺乏语义信号的参与，且检索操作通常在压缩完成后才进行，导致这两个阶段难以协同工作。 我们提出了 SAVEMem，一种无需训练的两阶段框架，将语义感知能力引入内存生成过程，并使检索范围能够根据具体查询动态调整。在第一阶段，SAVEMem 在恒定的内存预算下在线构建三层流式内存结构。通过固定伪问题库提供轻量级的语义先验知识，使得长期记忆的保留不再仅依赖视觉相似性，而是由语义显著性主导。在第二阶段，SAVEMem 在此内存结构上执行感知查询的检索操作。基于锚点的近期门控机制（anchor-conditioned recency gate）会根据查询是针对当前场景还是遥远过去，动态调整检索范围，从短期记忆扩展至中期和长期记忆。在该范围内，通过查询与内存标记之间的晚期交互（late interaction）筛选出用于回答问题的候选帧。 在不进行训练的情况下，将 SAVEMem 应用于 Qwen2.5-VL 模型后，其在 OVO-Bench 上的总体得分从 52.27 提升至 62.69，并在 StreamingBench 和 ODV-Bench 上均取得了一致的性能提升；同时，在处理 128 帧时，相比基线模型，峰值 GPU 显存占用降低了 48%。 日期：2026 年 5 月 11 日
通讯作者：hangwu@ucmerced.edu, vanora.caiyj@gmail.com
代码：https://github.com/wuhang03/savemem

## 1 引言

在线流式视频理解要求模型能够处理连续的视觉输入，并在视频播放过程中实时响应用户查询，这与在推理前已获取完整视频的离线设置截然不同 $[30, 31, 38, 43]$ 。这种在线设置是机器人操作 $[16]$ 、自动驾驶 $[4]$ 和智能眼镜 $[13]$ 等现实世界应用的核心。与针对封闭片段的离线视频问答相比，流式处理引入了耦合难题，重塑了记忆的作用。因果约束限制了模型在时间 $t$ 时只能访问 $[0, t]$ 范围内的帧，从而排除了双向注意力和全局池化 $[3, 36]$ 。此外，视频流原则上是无界的，而查询以不可预测的时刻到达，且可能针对当前时刻或遥远的过去 $[15, 22]$ ，因此模型必须不断决定在多个时间粒度上保留哪些信息，以便随时响应查询。

![](images/1.jpg)

![](images/2.jpg)  

问题：这个人在准备肉类之前做了什么？

![](images/3.jpg)  
Figure 1 Overview of SAVEMem. A two-stage pipeline decouples query-agnostic semantic memory generation from query-aware retrieval, yielding consistent gains over Qwen2.5-VL backbones across multiple streaming benchmarks.

为在有限预算下满足上述需求，现有工作主要通过在视觉标记进入大语言模型之前，基于视觉相似性启发式规则对其进行压缩 $[2, 37, 40, 41]$。其中，FluxMem $[37]$ 是近期一个代表性工作，其采用由自适应 Otsu 阈值 $[23]$ 控制的层次化记忆机制。另一类研究则致力于在预填充阶段管理键值缓存以应对不可预测的查询：ReKV $[6]$ 和 LiveVLM $[21]$ 在推理时检索与查询相关的键值缓存条目，而 WeaveTime $[47]$ 通过预测不确定性触发从粗到细的记忆召回。SimpleStream $[27]$ 进一步表明，仅将最后 N 帧输入现成的视觉语言模型已在许多基准测试中展现出竞争力，这暗示了面向当前与面向过去的查询之间存在感知-记忆权衡。尽管取得上述进展，仍有两个方面有待深入探索。一方面，压缩决策主要依赖视觉相似性，留给语义信号塑造长期记忆的空间有限；另一方面，检索通常在压缩完成后于键值缓存层面添加，且往往需要微调，使得记忆保留与检索难以协调为一个统一的流水线。

受这些观察结果的启发，我们提出了 SAVEMem，这是一种无需训练的双阶段框架，将语义感知引入压缩过程，并使检索范围能够针对每个查询进行自适应调整。如图 1 所示，SAVEMem 在第一阶段在线构建了一个三层流式记忆库，其中固定的伪问题库提供了轻量级的语义先验，使得长期记忆的保留由语义显著性而非单纯的视觉相似性决定，且始终保持在恒定的内存预算内。在第二阶段，SAVEMem 对第一阶段构建的记忆库执行查询感知的检索；基于锚点条件的近期门控机制根据查询目标是针对当前时刻还是遥远过去，动态调整检索范围从短期记忆扩展到中期和长期记忆。在此范围内，查询与记忆词元之间的晚期交互产生帧级相关性分数，据此检索候选帧并将其输入模型以生成答案。应用于 Qwen2.5-VL-7B [1] 时，SAVEMem 将 OVO-Bench [22] 的整体得分从 52.27 提升至 62.69，超越了 FluxMem [37] 和 HERMES [44] 等近期的无需训练方法。在 StreamingBench [15] 和 ODV-Bench [41] 上的一致性提升进一步表明，将查询无关的压缩与查询相关的检索解耦，是在无需训练的情况下扩展至长格式流式视频理解的可行方向。我们的主要贡献总结如下： \- 我们提出了 SAVEMem，这是一种无需训练的双阶段框架，它将语义先验引入流式压缩，并为在线流式视频理解针对每个查询自适应调整检索范围。 \- 在无需训练的情况下应用于 Qwen2.5-VL，SAVEMem 在三个流式基准测试中均优于基础模型，并与最新的无需训练方法相比表现优异。 \- 效率分析显示，随着视频长度的增加，词元数量呈亚线性增长，峰值 GPU 内存几乎保持平稳；在 128 帧的情况下，其内存使用量较基础模型减少了 48%。

## 2 相关工作

多模态大语言模型。多模态大语言模型（MLLMs）[14, 32] 的最新进展已将其应用拓展至视频理解领域。通常，这些模型由用于提取帧级表示的视觉编码器、将视觉特征映射到语言空间的模态投影器，以及生成上下文响应的大语言模型（LLM）组成 [1, 14, 18, 28, 34, 42, 46]。近期工作进一步推动视频 MLLMs 向更具适应性和推理导向的行为发展 [9, 35]，然而，如何有效地向 LLM 传递相关上下文仍是跨模态的一个开放挑战 [7, 19]。然而，这些模型本质上是为静态和离线场景设计的，其输入为预加载的完整视频而非连续流；它们无法适应动态的现实世界场景，在这些场景中视频帧需按顺序处理，并要求模型具备实时性、时间连贯性甚至主动性的响应能力 [10, 15, 22]。

流式视频理解。实时理解视频流需要对输入帧进行顺序处理 $[10, 15, 22, 24]$，现有方法主要分为两大类。一类工作侧重于在推理过程中管理 KV 缓存。ReKV $[6]$ 从存储的缓存中检索与查询相关的条目；LiveVLM $[21]$ 通过在线检索分离短期和长期记忆；StreamMem $[39]$ 则通过持续压缩来维持有界内存。另一类工作则在大型语言模型（LLM）上游对视觉词元进行压缩。ToMe $[2]$ 合并相似的词元，FluxMem $[37]$ 引入由自适应阈值 $[23]$ 控制的层级记忆。除了流式视频领域外，长上下文语言建模领域的并行研究工作探索了门控机制和基于效用感知的记忆整合，表明将显著信息选择性地写入有界内存比均匀更新更有效 $[20]$ 。尽管取得了这些进展，大多数流式方法仍依赖视觉相似度，并在查询发生前固定压缩策略。近期研究开始着手解决这一问题。WeaveTime $[47]$ 利用不确定性触发从粗到细的记忆召回，SimpleStream $[27]$ 证明仅使用最后 N 帧即可媲美许多方法，但这暴露了一种无法针对每个查询进行自适应调整的感知与记忆权衡问题。这些观察结果催生了 SAVEMem，该方法将语义信号注入与查询无关的压缩过程中，并采用免训练的 ColBERT 风格机制 $[12]$ 对压缩词元执行查询驱动的检索，从而实现针对每个查询的权衡导航。

## 3 方法

## 3.1 问题表述

任务定义。我们研究在线流式视频问答（StreamingVQA），其中模型观察连续的视频流 $V = \{v_{t}\}_{t=1}^{\infty}$，并必须仅使用已观测到的前缀序列来回答在时间戳 T 发出的自然语言查询 q：

$$
a = f \big (q, \mathcal {V} _ {[ 0, T ]} \big), \quad \mathcal {V} _ {[ 0, T ]} = \{v _ {t} \} _ {t = 1} ^ {T}.\tag{1}
$$

遵循标准实践 $[15, 22]$，我们采用伪流式协议（pseudo-streaming protocol）：视频在时间步 T 处被截断，查询 q 在内存构建完成前被 withheld（暂不传入），从而正确实施因果访问和与查询无关的编码，同时不施加逐帧延迟约束（详见附录 A）。 流式约束。三个约束共同定义了流式场景。(C1) 禁止未来访问：模型不得使用任何时间步 t > T 的帧 $v_{t}$。(C2) 与查询无关的编码：所有内存构建过程均不得以 q 为条件；固定的代理信号（如聊天模板词元 [39]）仍符合合规要求，因为它们不包含关于实际查询的任何信息。(C3) 有界内存：总内存容量上限为常数 B，且独立于视频长度。更多细节见附录 A。 两阶段范式。现有方法通过两阶段设计来解决 C1–C3：编码阶段随着帧的到来以与查询无关的方式构建紧凑的视觉内存；推理阶段在时间步 T 触发，根据 q 检索相关条目。这是 Flash-VStream $[43]$、ReKV $[6]$、LiveVLM $[21]$、StreamMem $[39]$、StreamForest $[41]$ 和 Fluxmem $[37]$ 中的标准结构。

![](images/4.jpg)  
Figure 2 Framework of SAVEMem. Stage 1 builds a three-tier streaming memory query-agnostically through a Recency Anchor, Temporal Semantic Pruning, and Spatial Semantic Selection guided by a pseudo-question prior; Stage 2 retrieves query-relevant frames query-awarely via an anchor-conditioned recency gate and late interaction between query and memory tokens.

## 3.2 概述

SAVEMem 是一种免训练的在线流式视频问答双阶段框架，将语义感知引入压缩过程，并将自适应范围引入检索过程。如图 2 所示，该流水线在查询到达时被解耦为与查询无关的压缩阶段和与查询相关的检索阶段。第 1 阶段在线构建一个三层流式记忆结构，其中固定的伪问题库提供轻量级的语义先验，用于在恒定内存预算下指导跨层压缩。随后，第 2 阶段对老化层级执行只读检索，其中基于锚点的近期性门控根据查询的时间目标自适应调整检索范围，并通过晚期交互对候选帧进行打分以生成答案。整体算法流程如算法 1 所示。与查询无关的语义先验：视觉相似性能够识别冗余词元，但无法反映语义重要性，因为具有相似邻居的两个词元在信息价值上可能存在显著差异。为了在不访问用户查询的情况下注入粗略的语义信号，我们通过晚期交互 MaxSim 方法，根据固定的伪问题库 Q 对每个视觉词元 v 进行评分：

$$
s (v) = \max _ {q \in Q} \cos (v, q).\tag{2}
$$

该探针库由一组通用探针构成，涵盖流式视频中常见的视觉语义查询，包括物体存在性、计数、动作与事件发生、场景切换以及空间布局。通过对各探针取最大相似度，$s(v)$ 能够捕捉某个词元是否与上述任一语义轴对齐，从而提供一种粗略但与查询无关的显著性估计，以补充基于视觉相似性的冗余度量。该探针库在模型加载时实例化一次，在所有视频和查询间共享；每个 $s(v)$ 在编码阶段对每个词元仅计算一次，并在后续所有层级转换中复用，因此该先验信息仅为流式处理成本每帧增加一个 MaxSim 操作。详细的伪问题见附录 B。 三级记忆结构与选择性遗忘机制。新编码的词元作为先进先出（FIFO）缓冲区进入短期记忆 $M_{short}$，并完整保留以锚定最新上下文。当窗口填满时，最旧的帧通过时序语义剪枝被驱逐至中期记忆 $M_{mid}$，该方法会移除其时序邻居已充分表征的词元 [37]，同时保留具有高 $s(v)$ 值或位于场景边界的词元。因此，语义先验作为一种额外的保留标准，在不覆盖原有基于相似性基线的前提下对其进行了增强。当 $M_{mid}$ 溢出时，帧通过以下算法传递至长期记忆 $M_{long}$：<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;"> 算法 1 SAVEMem：两阶段流式视觉记忆。要求输入：流式帧 $\{f_t\}$，$t = T$ 时的用户查询 $q$，伪问题 $Q$，各级容量 $S, M$，词元预算 $B$，检索预算 $K$

阶段 1 — 流式记忆生成（查询无关，$t \leq T$ 时在线运行）
1: 初始化 $\mathcal{M}_{\text{short}}, \mathcal{M}_{\text{mid}}, \mathcal{M}_{\text{long}} \leftarrow \emptyset$
2: 对于每个传入帧 $f_t$ 执行：
3: 编码 $V_t$，计算 $\mathbf{s}_t \leftarrow \text{MaxSim}(V_t, Q)$，并将 $(V_t, \mathbf{s}_t)$ 追加至 $\mathcal{M}_{\text{short}}$
4: 若 $|\mathcal{M}_{\text{short}}| > S$，则通过时序语义剪枝 (TEMPORAL SEMANTIC PRUNE) 将最旧的条目驱逐至 $\mathcal{M}_{\text{mid}}$
5: 若 $|\mathcal{M}_{\text{mid}}| > M$，则通过空间语义选择 (SPATIAL SEMANTIC SELECT) 将最旧的条目驱逐至 $\mathcal{M}_{\text{long}}$
6: 当 NumTokens($\mathcal{M}_{\text{short}} \cup \mathcal{M}_{\text{mid}} \cup \mathcal{M}_{\text{long}}$) > B 时执行：
7: 丢弃 $\mathcal{M}_{\text{long}}$ 中得分最低的 token
8: 结束 while 循环
9: 结束 for 循环

阶段 2 — 自适应记忆检索（查询感知，在 $t = T$ 时）
10: if MaxSim($\mathcal{M}_{\text{short}}, q$) ≥ $\rho \cdot \overline{\sigma}_{\text{short}}^{\text{ema}}$ then return $\mathcal{M}_{\text{short}}$ ▷ 近期性门控
11: compute $\sigma(g) \leftarrow \text{MaxSim}(g, q)$ pooled over tokens, $\forall g \in \mathcal{M}_{\text{mid}} \cup \mathcal{M}_{\text{long}}$
12: $\mathcal{R} \leftarrow \text{top-K}$ frames of $\mathcal{M}_{\text{mid}} \cup \mathcal{M}_{\text{long}}$ ranked by $\sigma$; return $\mathcal{M}_{\text{short}} \cup \mathcal{R}$ </div> 空间语义选择将空间覆盖视为硬约束，并在此约束内使用 $s(v)$ 作为排序标准，从而确保保留的词元在空间上分散但在语义上有序。所有保留的词元在整个层级结构中均携带其原始隐藏状态，且不引入任何合成或平均表示。除了各层级的容量限制外，选择性遗忘步骤还执行全局预算 B。一旦超出该预算，将从 $M_{long}$ 中驱逐得分最低的词元，直到恢复预算，从而实现与视频长度无关的 $O(1)$ 内存占用。

## 3.3 阶段二：自适应记忆检索

在查询于 t=T 时刻到达时，第二阶段将冻结的第一阶段记忆与用户查询 q 结合，为下游多模态大语言模型返回一个条件化的帧子集。该模块无需训练，并继承了第一阶段中的 MaxSim 原语用于查询-记忆评分。两项设计选择——对近期锚点的非对称处理以及自适应检索范围——使第二阶段能够适应具有不同时间目标和证据分布的查询。 基于锚点的近期门控。流式查询在其时间目标上存在差异。某些查询指涉最新的上下文，而其他查询则探测分布在长期历史中的事件。受先前流式工作中报告的“近期优先”先验 [27] 启发，我们首先确定是否需要查阅老化层级（aged tiers）。具体而言，我们测量查询 q 与近期锚点 $M_{short}$ 之间的亲和度，并将其与流式传输期间累积的历史亲和度运行统计量进行比较。如果当前亲和度落在此范围内，则直接返回 $M_{short}$，并跳过对老化层级的检索。通过与锚点自身的历史进行校准，消除了对独立于查询阈值的依赖，从而产生了一种针对每个查询的门控机制，以适应每个视频的亲和度分布。 查询感知的晚期交互。当门控将查询路由至老化层级时，查询使用与第一阶段伪问题库相同的分词器进行编码，因此查询词元和视觉隐藏状态已处于共享表示空间中，可以直接进行比较，无需额外的投影或编码过程。对于每个候选帧 $g \in M_{mid} \cup M_{long}$，我们计算 ColBERT 风格的晚期交互 [12] 分数，其中每个保留的视觉词元对其与查询的最大余弦相似度做出贡献，而帧的相关性则是这些词元级最大值的均值。因此，决策是在帧级别做出的，而证据是从词元级别聚合的，这与第一阶段处理视觉冗余的粒度以及查询通常指涉跨帧事件的粒度相匹配。在两个阶段重复使用 MaxSim 原语也意味着无查询感知的压缩和查询感知的检索共享单一的评分机制。

$$
\sigma (g) = \frac {1}{| g |} \sum_ {i = 1} ^ {| g |} \max _ {q _ {j} \in q} \cos \left(g _ {i}, q _ {j}\right),\tag{3}
$$

<table><tr><td rowspan="2">Method</td><td rowspan="2">Size</td><td rowspan="2">Frames</td><td colspan="7">Real-Time Visual Perception</td><td colspan="4">Backward Tracing</td><td rowspan="2">Overall</td></tr><tr><td>OCR</td><td>ACR</td><td>ATR</td><td>STU</td><td>FPD</td><td>OJR</td><td>Avg.</td><td>EPM</td><td>ASI</td><td>HLD</td><td>Avg.</td></tr><tr><td colspan="15">Proprietary Models</td></tr><tr><td>Gemini 1.5 Pro [29]</td><td>-</td><td>1 fps</td><td>85.91</td><td>66.97</td><td>79.31</td><td>58.43</td><td>63.37</td><td>61.96</td><td>69.32</td><td>58.59</td><td>76.35</td><td>52.64</td><td>62.54</td><td>65.93</td></tr><tr><td>GPT-4o [11]</td><td>-</td><td>64</td><td>69.80</td><td>64.22</td><td>71.55</td><td>51.12</td><td>70.30</td><td>59.78</td><td>64.46</td><td>57.91</td><td>75.68</td><td>48.66</td><td>60.75</td><td>62.60</td></tr><tr><td colspan="15">Open-source Offline MLLMs</td></tr><tr><td>LLaVA-Video [46]</td><td>7B</td><td>64</td><td>69.80</td><td>59.63</td><td>66.38</td><td>50.56</td><td>72.28</td><td>61.41</td><td>63.34</td><td>51.18</td><td>64.19</td><td>9.68</td><td>41.68</td><td>52.51</td></tr><tr><td>Qwen2-VL [33]</td><td>7B</td><td>64</td><td>69.13</td><td>53.21</td><td>63.79</td><td>50.56</td><td>66.34</td><td>60.87</td><td>60.65</td><td>44.44</td><td>66.89</td><td>34.41</td><td>48.58</td><td>54.61</td></tr><tr><td>InternVL2 [5]</td><td>8B</td><td>64</td><td>68.46</td><td>58.72</td><td>68.97</td><td>44.94</td><td>67.33</td><td>55.98</td><td>60.73</td><td>43.10</td><td>61.49</td><td>27.41</td><td>44.00</td><td>52.36</td></tr><tr><td>LongVU [26]</td><td>7B</td><td>1 fps</td><td>55.70</td><td>49.54</td><td>59.48</td><td>48.31</td><td>68.32</td><td>63.04</td><td>57.40</td><td>43.10</td><td>66.22</td><td>9.14</td><td>39.49</td><td>48.45</td></tr><tr><td colspan="15">Open-source Online MLLMs (Training-Based)</td></tr><tr><td>VideoLLM-Online [3] [CVPR 2024]</td><td>8B</td><td>2 fps</td><td>8.05</td><td>23.85</td><td>12.07</td><td>14.04</td><td>45.54</td><td>21.20</td><td>20.79</td><td>22.22</td><td>18.80</td><td>12.18</td><td>17.73</td><td>19.26</td></tr><tr><td>Dispider [25] [CVPR 2025]</td><td>7B</td><td>1 fps</td><td>57.72</td><td>49.54</td><td>62.07</td><td>44.94</td><td>61.39</td><td>51.63</td><td>54.55</td><td>48.48</td><td>55.41</td><td>4.30</td><td>36.06</td><td>45.30</td></tr><tr><td>Flash-VStream [43] [ICCV 2025]</td><td>7B</td><td>1 fps</td><td>25.50</td><td>32.11</td><td>29.31</td><td>33.71</td><td>29.70</td><td>28.80</td><td>29.86</td><td>36.36</td><td>33.78</td><td>5.91</td><td>25.35</td><td>27.61</td></tr><tr><td>ViSpeak [8] [ICCV 2025]</td><td>7B</td><td>1 fps</td><td>75.20</td><td>58.72</td><td>71.55</td><td>51.12</td><td>74.26</td><td>66.85</td><td>66.30</td><td>59.93</td><td>48.65</td><td>63.98</td><td>57.52</td><td>61.91</td></tr><tr><td>ThinkStream [17]</td><td>3B</td><td>1 fps</td><td>85.23</td><td>64.22</td><td>69.83</td><td>49.44</td><td>69.31</td><td>64.13</td><td>67.03</td><td>53.87</td><td>59.46</td><td>43.55</td><td>52.30</td><td>59.66</td></tr><tr><td>TimeChat-Online [40] [ACM MM 2025]</td><td>7B</td><td>1 fps</td><td>75.20</td><td>46.80</td><td>70.70</td><td>47.80</td><td>69.30</td><td>61.40</td><td>61.90</td><td>55.90</td><td>59.50</td><td>9.70</td><td>41.70</td><td>51.80</td></tr><tr><td>StreamForest [41] [NeurIPS 2025]</td><td>7B</td><td>1 fps</td><td>68.46</td><td>53.21</td><td>71.55</td><td>47.75</td><td>65.35</td><td>60.87</td><td>61.20</td><td>58.92</td><td>64.86</td><td>32.26</td><td>52.02</td><td>56.61</td></tr><tr><td colspan="15">Open-source Online MLLMs (Training-Free)</td></tr><tr><td>Qwen2.5-VL-3B $^{\dagger }$ [1]</td><td>3B</td><td>1 fps</td><td>77.18</td><td>52.29</td><td>68.97</td><td>41.01</td><td>67.33</td><td>60.87</td><td>61.27</td><td>49.83</td><td>53.38</td><td>26.34</td><td>43.18</td><td>52.23</td></tr><tr><td>+ SAVEMem (Ours)</td><td>3B</td><td>1 fps</td><td>89.26</td><td>68.81</td><td>73.28</td><td>55.62</td><td>64.36</td><td>69.57</td><td>70.15</td><td>47.81</td><td>56.76</td><td>29.03</td><td>44.53</td><td>57.34 (+5.12)</td></tr><tr><td>Qwen2.5-VL-7B $^{\dagger }$ [1]</td><td>7B</td><td>1 fps</td><td>67.79</td><td>55.05</td><td>67.24</td><td>42.13</td><td>66.34</td><td>60.87</td><td>59.90</td><td>51.52</td><td>58.78</td><td>23.66</td><td>44.65</td><td>52.27</td></tr><tr><td>+ SAVEMem (Ours)</td><td>7B</td><td>1 fps</td><td>91.95</td><td>68.81</td><td>81.03</td><td>65.73</td><td>70.30</td><td>71.74</td><td>74.93</td><td>50.84</td><td>62.84</td><td>37.63</td><td>50.44</td><td>62.69 (+10.41)</td></tr></table>

表 1 OVO-Bench 上与最先进方法的对比。加粗表示所有开源模型中最佳结果，下划线表示次佳结果。$^{\dagger}$ 表示复现结果。带有锚点保留的自适应检索。我们根据 $\sigma(\cdot)$ 对 $M_{mid} \cup M_{long}$ 进行排序，并保留一个查询条件子集 R，其大小随相关分数的离散程度自适应调整。分数分离良好表明少数帧明显更相关，从而触发激进过滤；而分数紧密聚集则表明证据分散，导致检索保留更多候选帧，这对于信号分布在多个帧上的计数或覆盖类查询非常有用。近期锚点 $M_{short}$ 被无条件追加，生成最终检索集 $M^{\star} = M_{short} \cup R$ 并转发至多模态大语言模型（MLLM）。这种不对称性反映了两个阶段之间的设计划分。锚点以完整保真度保留近期输入，并涵盖面向当前的查询；而陈旧层级跨越长历史，其中大多数帧与任何给定查询无关，因此受益于基于 q 的条件自适应过滤。

## 4 实验

## 4.1 实验设置

基准测试 我们在三个用于在线流式视频理解的基准上评估我们的方法。从强调沿视频时间线的时间戳感知推理的 OVO-Bench [22] 中，我们使用“实时视觉感知”（Real-Time Visual Perception）和“回溯追踪”（Backward Tracing）子集作为主要评估依据。“实时视觉感知”子集包含跨 6 个任务的 837 对问答数据，评估模型在当前时间戳感知并响应事件的能力，涵盖光学字符识别（OCR）、动作识别（ACR）、属性识别（ATR）、空间理解（STU）、未来预测（FPD）和物体识别（OJR）。“回溯追踪”子集包含跨 3 个任务的 631 对问答数据，要求模型回溯过去的事件以回答当前查询，涵盖情景记忆（EPM）、动作序列识别（ASI）和幻觉检测（HLD）。从 StreamingBench [15] 中，我们采用包含 2,500 对问答数据的“实时视觉理解”子集，该子集评估对流式输入中视觉变化的感知能力。最后，我们使用 ODV-Bench [41] 的静态和动态子集，ODV-Bench 是一个面向自动驾驶领域的在线流式视频理解基准，涵盖细粒度物体与动作识别、空间关系描述、轨迹预测和风险事件评估。

<table><tr><td rowspan="2">Method</td><td rowspan="2">Frames</td><td colspan="7">Real-Time Visual Perception</td><td colspan="4">Backward Tracing</td><td rowspan="2">Overall</td></tr><tr><td>OCR</td><td>ACR</td><td>ATR</td><td>STU</td><td>FPD</td><td>OJR</td><td>Avg.</td><td>EPM</td><td>ASI</td><td>HLD</td><td>Avg.</td></tr><tr><td colspan="14">Backbone: Qwen2.5-VL-3B</td></tr><tr><td>Qwen2.5-VL-3B $^{\dagger}$  [1]</td><td>1 fps</td><td>77.18</td><td>52.29</td><td>68.97</td><td>41.01</td><td>67.33</td><td>60.87</td><td>61.27</td><td>49.83</td><td>53.38</td><td>26.34</td><td>43.18</td><td>52.23</td></tr><tr><td>+ FluxMem [37] [CVPR 2026]</td><td>1 fps</td><td>83.22</td><td>56.88</td><td>67.24</td><td>47.75</td><td>68.32</td><td>63.59</td><td>64.50</td><td>47.47</td><td>54.73</td><td>24.19</td><td>42.13</td><td>53.31</td></tr><tr><td>+ SAVEMem (Ours)</td><td>1 fps</td><td>89.26</td><td>68.81</td><td>73.28</td><td>55.62</td><td>64.36</td><td>69.57</td><td>70.15</td><td>47.81</td><td>56.76</td><td>29.03</td><td>44.53</td><td>57.34</td></tr><tr><td colspan="14">Backbone: Qwen2.5-VL-7B</td></tr><tr><td>Qwen2.5-VL-7B $^{\dagger}$  [1]</td><td>1 fps</td><td>67.79</td><td>55.05</td><td>67.24</td><td>42.13</td><td>66.34</td><td>60.87</td><td>59.90</td><td>51.52</td><td>58.78</td><td>23.66</td><td>44.65</td><td>52.27</td></tr><tr><td>+ HERMES (6K) [44]</td><td>0.5 fps</td><td>85.91</td><td>60.55</td><td>74.14</td><td>52.81</td><td>70.30</td><td>66.85</td><td>68.42</td><td>49.49</td><td>58.78</td><td>33.33</td><td>48.10</td><td>58.26</td></tr><tr><td>+ HERMES (4K) [44]</td><td>0.5 fps</td><td>85.23</td><td>64.22</td><td>71.55</td><td>53.37</td><td>74.26</td><td>65.22</td><td>68.98</td><td>48.48</td><td>62.16</td><td>37.63</td><td>49.43</td><td>59.20</td></tr><tr><td>+ FluxMem [37] [CVPR 2026]</td><td>1 fps</td><td>81.21</td><td>59.63</td><td>70.69</td><td>53.37</td><td>75.25</td><td>63.04</td><td>67.20</td><td>48.48</td><td>64.19</td><td>29.03</td><td>47.24</td><td>57.22</td></tr><tr><td>+ SAVEMem (Ours)</td><td>1 fps</td><td>91.95</td><td>68.81</td><td>81.03</td><td>65.73</td><td>70.30</td><td>71.74</td><td>74.93</td><td>50.84</td><td>62.84</td><td>37.63</td><td>50.44</td><td>62.69</td></tr></table>

表2 在 OVO-Bench 上与其他免训练方法的对比。加粗表示每个主干网络组内的最佳结果，下划线表示次佳结果。$\dagger$ 表示复现的结果。实现细节：我们以免训练的方式将 SAVEMem 应用于冻结的 Qwen2.5-VL-7B-Instruct 主干网络。视频以 1 FPS 进行采样，最多保留 256 帧，每帧的视觉词元预算为 $512 \times 28 \times 28$。阶段 1 在全局词元预算 B=2048 的约束下，维护一个包含 4 帧的近期锚点（recency anchor）和一个包含 16 帧的中期层级（mid-term tier）。阶段 2 返回根据公式 (3) 排序的前 K 个非锚点帧；近期门控比率 $\rho$ 是唯一的任务相关超参数，对于实时查询设置为 $\rho=0.1$，对于需要历史检索的后向查询设置为 $\rho=2.0$。所有实验均在单个 NVIDIA GPU 上运行。

OVO-Bench。表1和表2报告了OVO-Bench上的实验结果。SAVEMem在两种主干网络上均取得了最高的总体得分，在Qwen2.5-VL-7B上得分为62.69，在Qwen2.5-VL-3B上得分为57.34，其表现优于免训练竞争对手以及ViSpeak（61.91）和StreamForest（56.61）等基于训练的方法。提升最为显著的是实时视觉感知任务，该任务的平均分在7B模型上提升了15.03分，在3B模型上提升了8.88分，同时在OCR、STU、ACR、ATR和OJR子任务中也获得了稳定的增益。这些子任务依赖于集中在少数帧中的细粒度视觉细节，这与第一阶段伪问题语义先验的设计相契合，旨在在压缩过程中保留此类词元，而非将其视为视觉冗余。在后向追踪任务中，SAVEMem在两种主干网络上也取得了最佳平均分，7B模型为50.44，3B模型为44.53；其中幻觉检测在7B模型上提升了13.97分，在3B模型上提升了2.69分。这符合第二阶段的作用，即向多模态大语言模型（MLLM）转发查询条件筛选出的帧子集，从而限制模型接触非相关视觉证据的暴露。情景记忆在两种主干网络上均有小幅下降，3B模型从49.83降至47.81，7B模型从51.52降至50.84，这反映了有界内存检索固有的权衡：与查询视觉差异较大的目标片段可能在晚期交互中获得较低的相关性评分，并被自适应Top-K选择机制过滤。图1的案例研究展示了这一行为，针对询问“准备肉类之前此人做了什么”的查询，第一阶段将调味准备相关的帧保留在中期层级，而将视觉冗余帧推入长期层级。第二阶段的近期门控机制随后引导查询绕过持有肉类准备内容的短期锚点，使得晚期交互能够作用于中期和长期层级，从而浮现出直接支持正确答案的调味步骤。StreamingBench和ODV-Bench。在StreamingBench和ODV-Bench上，SAVEMem在两种主干网络上均带来了持续的提升。在7B主干网络上，StreamingBench实时得分从73.9提升至76.0，ODV-Bench静态得分从48.3提升至57.0，ODV-Bench动态得分从57.5提升至60.7。在3B主干网络上，相应的提升分别为1.8、1.9和0.7分。最大的增益出现在7B静态类别，提升了8.7分，这一设置依赖于在压缩过程中保留细粒度视觉细节，这与第一阶段语义先验及空间语义选择的设计相一致。

![](images/5.jpg)

![](images/6.jpg)

![](images/7.jpg)

图3 SAVEMem的效率分析。该图展示了在8到128帧的视频长度下保留的token数量以及GPU显存使用情况，同时呈现了单次128帧运行中沿帧偏移量的显存轨迹。

<table><tr><td rowspan="2">Method</td><td>StreamingBench</td><td colspan="2">ODV-Bench</td></tr><tr><td>Real-time</td><td>Static</td><td>Dynamic</td></tr><tr><td>LongVA [45]</td><td>60.0</td><td>31.8</td><td>56.6</td></tr><tr><td>LLaVA-OV [14]</td><td>71.1</td><td>34.2</td><td>55.1</td></tr><tr><td>Flash-VStream [43]</td><td>23.2</td><td>24.8</td><td>40.2</td></tr><tr><td>Dispider [25]</td><td>67.6</td><td>32.5</td><td>52.7</td></tr><tr><td>Qwen2.5-VL-3B</td><td>68.9</td><td>46.0</td><td>55.9</td></tr><tr><td>+ SAVEMem (Ours)</td><td>70.7 (+1.8)</td><td>47.9 (+1.9)</td><td>56.6 (+0.7)</td></tr><tr><td>Qwen2.5-VL-7B</td><td>73.9</td><td>48.3</td><td>57.5</td></tr><tr><td>+ SAVEMem (Ours)</td><td>76.0 (+2.1)</td><td>57.0 (+8.7)</td><td>60.7 (+3.2)</td></tr></table>

表3 在StreamingBench和ODV-Bench上的评估结果。

## 4.2 分析

效率分析。图 3 展示了 SAVEMem 在视频长度从 8 帧扩展至 128 帧过程中的词元（token）占用与显存足迹，为第一阶段的设计提供了直接的实证依据。随着输入长度增长 $16$ 倍，保留的词元数量仅从约 1.8k 增加至 3.7k，呈现出亚线性增长趋势，这反映了时序语义剪枝、空间语义选择以及由选择性遗忘机制施加的全局预算约束的共同作用。相应地，峰值 GPU 显存使用量仅轻微上升，从 15.5 GB 增至 18.5 GB；相比之下，在 128 帧设置下，Qwen2.5-VL-7B 基线模型消耗了 35.8 GB 显存，SAVEMem 在此最长设置下实现了 $48\%$ 的显存降低。在所有长度设置下，峰值分配与最终分配几乎无差异，表明新进入的帧是实时压缩至现有预算内的，而非在剪枝前以全分辨率进行缓冲。在单次 128 帧的运行中，显存轨迹遵循一条凹形且快速饱和的曲线，且方差带逐渐收窄，这表明无论输入内容如何，三级级联机制都能迅速收敛至稳态。综上所述，这些结果表明第一阶段将长视频处理问题从受长度限制转变为受预算限制，从而使第二阶段基于查询的检索在消费级 GPU 上变得可行。

分数分析。图 4 可视化了伪题库在代表性推理步骤中产生的语义分数分布，提供了查询无关先验在实际运行中的更细致视图。在帧级别上，短期和中期帧的分数紧密聚集在约 0.054 至 0.063 之间，两个层级之间不存在系统性差异。这种狭窄的分布表明，该先验提供的帧间区分能力较弱，这与我们选择在滑动窗口内基于相对排名而非绝对阈值执行时序语义剪枝的做法一致，因为连续视频中的相邻帧在语义上本质上具有相似性。单帧内的词元级别分布则呈现出不同的特征：其分布严重右偏，大多数词元集中在 0.05 附近，而存在一个延伸至 0.15 以上的高分尾部，将均值拉高至中位数之上。这种长尾结构与空间语义选择的原理相吻合，即保留少量高分词元可以保持帧内的信息内容，同时剔除低分多数部分以降低帧内冗余。这两种分布的对比进一步说明，时序信息和空间信息的统计结构存在根本差异，这也促使我们在级联结构中针对不同粒度应用不同的选择算子。

![](images/8.jpg)

![](images/9.jpg)  
Figure 4 Semantic score distributions from the pseudo-question bank at the frame level (left) and token level within a single frame (right).

(a) 两阶段分解 (b) 伪问题先验 Q (c) 近期门控

<table><tr><td>Variant</td><td>rt.</td><td>bw.</td><td>Avg.</td></tr><tr><td>baseline</td><td>59.90</td><td>44.65</td><td>52.27</td></tr><tr><td>Stage 1 only</td><td>68.16</td><td>47.42</td><td>57.79</td></tr><tr><td>Stage 2 only</td><td>71.07</td><td>48.83</td><td>59.95</td></tr><tr><td>S1 + S2 (ours)</td><td>74.93</td><td>50.44</td><td>62.69</td></tr></table>

<table><tr><td>Variant</td><td>rt.</td><td>bw.</td><td>Avg.</td></tr><tr><td>baseline</td><td>59.90</td><td>44.65</td><td>52.27</td></tr><tr><td>Random vectors</td><td>65.78</td><td>46.32</td><td>56.05</td></tr><tr><td>Single prompt</td><td>70.51</td><td>48.95</td><td>59.73</td></tr><tr><td>Bank (ours)</td><td>74.93</td><td>50.44</td><td>62.69</td></tr></table>

<table><tr><td>Variant</td><td>rt.</td><td>bw.</td><td>Avg.</td></tr><tr><td>baseline</td><td>59.90</td><td>44.65</td><td>52.27</td></tr><tr><td>No gate</td><td>69.84</td><td>48.27</td><td>59.06</td></tr><tr><td>Always gate</td><td>73.62</td><td>45.18</td><td>59.40</td></tr><tr><td>EMA (ours)</td><td>74.93</td><td>50.44</td><td>62.69</td></tr></table>

表 4 Qwen2.5-VL-7B 在 OVO-Bench 上的组件消融实验。“rt.” / “bw.” 分别表示实时视觉感知（Real-Time Visual Perception）和反向追踪（Backward Tracing）子集的平均值；“Avg.” 为 rt. 和 bw. 的未加权均值。每个面板的第一行为参考用的原始主干网络。默认设置已高亮显示；每组消融实验中的最佳结果以粗体标出。

## 4.3 消融实验

我们在 OVO-Bench 上基于 Qwen2.5-VL-7B 进行了三组消融实验，其中 Avg. 表示 Real-Time Visual Perception（实时视觉感知）和 Backward Tracing（回溯追踪）子集的未加权均值。表 4(a) 验证了双阶段分解的有效性。仅使用 Stage 1 通过分层遗忘压缩冗余视觉词元，将 Avg. 从 52.27 提升至 57.79；仅使用 Stage 2 通过查询感知检索达到 59.95。两者的组合进一步使 Avg. 达到 62.69，表明与查询无关的记忆构建和查询感知的检索带来了互补的收益。表 4(b) 验证了伪问题先验的有效性。随机向量仅得到 56.05 的得分，因为语义结构缺失的先验退化为近乎随机的丢弃；单一固定提示词虽能达到 59.73，但受限于单视角覆盖偏差。我们的提示词库则通过聚合多视角先验，更好地逼近潜在查询分布，从而实现了 62.69 的得分。表 4(c) 考察了近期性门控机制。No gate（无门控）变体得分为 59.06，而 Always gate（常开/始终启用）变体在 rt. 上高达 73.62，但在 bw. 上骤降至 45.18，这是因为过度强调近期性抑制了回溯追踪所需的长程证据。我们的 EMA（指数移动平均）门控则自适应地平衡近期性与长程保真度，在 rt.、bw. 和 Avg. 上分别达到 74.93、50.44 和 62.69。综上所述，这些结果表明，阶段性分解、多视角先验和自适应门控均有助于提升我们框架的性能。

## 5 局限性

尽管 SAVEMem 在各项基准测试中均带来了稳定的性能提升，但仍存在若干局限性。首先，在有限的内存预算约束下，需要全面时间覆盖的查询（如计数和因果推理）本质上对选择性检索与完整覆盖之间的权衡较为敏感，这是有限内存流式方法的普遍特性。其次，伪问题库由一组固定的通用探针构成，将其适配至特定视频领域留待未来研究。第三，SAVEMem 在设计上无需训练，因此无法实现两个阶段的联合优化，而共享评分模块的轻量级微调则是自然的扩展方向。我们认为这些局限是符合 SAVEMem 整体设计思路的自然演进方向，而非根本性障碍。

## 6 结论

我们提出了 SAVEMem，这是一种无需训练的在线流式视频理解双阶段框架，将语义感知引入压缩过程，并根据查询动态调整检索范围。第一阶段在固定预算约束下在线构建三层流式记忆结构，其中固定的伪问题库基于语义显著性而非仅依赖视觉相似度来塑造长期记忆保留能力。第二阶段通过锚点条件近期门控机制和晚期交互方法对该记忆进行查询感知检索，两个阶段共享单一的 MaxSim 原语，使压缩与检索协同构成统一流水线。在未对 Qwen2.5-VL 进行任何训练的情况下应用 SAVEMem，使其 OVO-Bench 总体得分从 52.27 提升至 62.69，在 StreamingBench 和 ODV-Bench 上均获得稳定提升，并在处理 128 帧视频时将峰值 GPU 显存占用降低 $48\%$。这些结果表明，将查询无关的语义压缩与查询感知的自适应检索解耦，是无需训练即可扩展流式视频理解能力的实用方向。

## 致谢

本研究部分由美国国家科学基金会（NSF）CRII 2451683 号项目、美国银行学术研究奖、加利福尼亚大学默塞德分校以及加州大学默塞德分校教师研究基金支持。

## References

[1] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, Humen Zhong, Yuanzhi Zhu, Mingkun Yang, Zhaohai Li, Jianqiang Wan, Pengfei Wang, Wei Ding, Zheren Fu, Yiheng Xu, Jiabo Ye, Xi Zhang, Tianbao Xie, Zesen Cheng, Hang Zhang, Zhibo Yang, Haiyang Xu, and Junyang Lin. Qwen2.5-vl technical report. arXiv preprint arXiv:2502.13923, 2025.

[2] Daniel Bolya, Cheng-Yang Fu, Xiaoliang Dai, Peizhao Zhang, Christoph Feichtenhofer, and Judy Hoffman. Token merging: Your ViT but faster. In ICLR, 2023.

[3] Joya Chen, Zhaoyang Lv, Shiwei Wu, Kevin Qinghong Lin, Chenan Song, Difei Gao, Jia-Wei Liu, Ziteng Gao, Dongxing Mao, and Mike Zheng Shou. Videollm-online: Online video large language model for streaming video. In CVPR, 2024.

[4] Li Chen, Penghao Wu, Kashyap Chitta, Bernhard Jaeger, Andreas Geiger, and Hongyang Li. End-to-end autonomous driving: Challenges and frontiers. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2024.

[5] Zhe Chen, Weiyun Wang, Hao Tian, Shenglong Ye, Zhangwei Gao, Erfei Cui, Wenwen Tong, Kongzhi Hu, Jiapeng Luo, Zheng Ma, et al. How far are we to gpt-4v? closing the gap to commercial multimodal models with open-source suites. Science China Information Sciences, 67(12):220101, 2024.

[6] Shangzhe Di, Zhelun Yu, Guanghao Zhang, Haoyuan Li, Hao Cheng, Bolin Li, Wanggui He, Fangxun Shu, Hao Jiang, et al. Streaming video question-answering with in-context video kv-cache retrieval. In ICLR, 2025.

[7] Honghao Fu, Yuan Ouyang, Kai-Wei Chang, Yiwei Wang, Zi Huang, and Yujun Cai. Contextnav: Towards agentic multimodal in-context learning. arXiv preprint arXiv:2510.04560, 2025.

[8] Shenghao Fu, Qize Yang, Yuan-Ming Li, Yi-Xing Peng, Kun-Yu Lin, Xihan Wei, Jian-Fang Hu, Xiaohua Xie, and Wei-Shi Zheng. Vispeak: Visual instruction feedback in streaming videos. ICCV, 2025.

[9] Haonan Ge, Yiwei Wang, Kai-Wei Chang, Hang Wu, and Yujun Cai. Framemind: Frame-interleaved video reasoning via reinforcement learning. arXiv preprint arXiv:2509.24008, 2025.

[10] Zhenpeng Huang, Xinhao Li, Jiaqi Li, Jing Wang, Xiangyu Zeng, Cheng Liang, Tao Wu, Xi Chen, Liang Li, and Limin Wang. Online video understanding: Ovbench and videochat-online. In CVPR, pages 3328–3338, 2025.

[11] Aaron Hurst, Adam Lerer, Adam P Goucher, Adam Perelman, Aditya Ramesh, Aidan Clark, AJ Ostrow, Akila Welihinda, Alan Hayes, Alec Radford, et al. Gpt-4o system card. arXiv:2410.21276, 2024.

[12] Omar Khattab and Matei Zaharia. Colbert: Efficient and effective passage search via contextualized late interaction over bert. In Proceedings of the 43rd International ACM SIGIR conference on research and development in Information Retrieval, pages 39–48, 2020.

[13] Lik-Hang Lee and Pan Hui. Interaction methods for smart glasses: A survey. IEEE access, 6:28712-28732, 2018.

[14] Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Peiyuan Zhang, Yanwei Li, Ziwei Liu, et al. Llava-onevision: Easy visual task transfer. arXiv preprint arXiv:2408.03326, 2024.

[15] Junming Lin, Zheng Fang, Chi Chen, Zihao Wan, Fuwen Luo, Peng Li, Yang Liu, and Maosong Sun. Streamingbench: Assessing the gap for mllms to achieve streaming video understanding. arXiv preprint arXiv:2411.03628, 2024.

[16] Yang Liu, Weixing Chen, Yongjie Bai, Xiaodan Liang, Guanbin Li, Wen Gao, and Liang Lin. Aligning cyber space with physical world: A comprehensive survey on embodied ai. IEEE/ASME Transactions on Mechatronics, 2025.

[17] Zikang Liu, Longteng Guo, Handong Li, Ru Zhen, Xingjian He, Ruyi Ji, Xiaoming Ren, Yanhao Zhang, Haonan Lu, and Jing Liu. Thinking in streaming video. arXiv preprint arXiv:2603.12938, 2026.

[18] Muhammad Maaz, Hanoona Rasheed, Salman Khan, and Fahad Shahbaz Khan. Video-chatgpt: Towards detailed video understanding via large vision and language models. In ACL, 2024.

[19] Lingrui Mei, Jiayu Yao, Yuyao Ge, Yiwei Wang, Baolong Bi, Yujun Cai, Jiazhi Liu, Mingyu Li, Zhong-Zhi Li, Duzhen Zhang, et al. A survey of context engineering for large language models. arXiv preprint arXiv:2507.13334, 2025.

[20] Lingrui Mei, Shenghua Liu, Yiwei Wang, Yuyao Ge, Baolong Bi, Jiayu Yao, Jun Wan, Ziling Yin, Jiafeng Guo, and Xueqi Cheng. Gated differentiable working memory for long-context language modeling. arXiv preprint arXiv:2601.12906, 2026.

[21] Zhenyu Ning, Guangda Liu, Qihao Jin, Wenchao Ding, Minyi Guo, and Jieru Zhao. Livevlm: Efficient online video understanding via streaming-oriented kv cache and retrieval. arXiv preprint arXiv:2505.15269, 2025.

[22] Junbo Niu, Yifei Li, Ziyang Miao, Chunjiang Ge, Yuanhang Zhou, Qihao He, Xiaoyi Dong, Haodong Duan, Shuangrui Ding, Rui Qian, et al. Ovo-bench: How far is your video-llms from real-world online video understanding? In CVPR, pages 18902–18913, 2025.

[23] Nobuyuki Otsu. A threshold selection method from gray-level histograms. IEEE Transactions on Systems, Man, and Cybernetics, 9(1):62–66, 1979.

[24] Rui Qian, Xiaoyi Dong, Pan Zhang, Yuhang Zang, Shuangrui Ding, Dahua Lin, and Jiaqi Wang. Streaming long video understanding with large language models. NeurIPS, 37:119336–119360, 2024.

[25] Rui Qian, Shuangrui Ding, Xiaoyi Dong, Pan Zhang, Yuhang Zang, Yuhang Cao, Dahua Lin, and Jiaqi Wang. Dispider: Enabling video llms with active real-time interaction via disentangled perception, decision, and reaction. In CVPR, 2025.

[26] Xiaoqian Shen, Yunyang Xiong, Changsheng Zhao, Lemeng Wu, Jun Chen, Chenchen Zhu, Zechun Liu, Fanyi Xiao, Balakrishnan Varadarajan, Florian Bordes, et al. Longvu: Spatiotemporal adaptive compression for long video-language understanding. In ICML, 2025.

[27] Yujiao Shen, Shulin Tian, Jingkang Yang, and Ziwei Liu. A simple baseline for streaming video understanding. arXiv preprint arXiv:2604.02317, 2026.

[28] Yunlong Tang, Jing Bi, Siting Xu, Luchuan Song, Susan Liang, Teng Wang, Daoan Zhang, Jie An, Jingyang Lin, Rongyi Zhu, et al. Video understanding with large language models: A survey. IEEE Transactions on Circuits and Systems for Video Technology, 2025.

[29] Gemini Team, Petko Georgiev, Ving Ian Lei, Ryan Burnell, Libin Bai, Anmol Gulati, Garrett Tanzer, Damien Vincent, Zhufeng Pan, Shibo Wang, et al. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context. arXiv:2403.05530, 2024.

[30] Haibo Wang, Bo Feng, Zhengfeng Lai, Mingze Xu, Shiyu Li, Weifeng Ge, Afshin Dehghan, Meng Cao, and Ping Huang. Streambridge: Turning your offline video large language model into a proactive streaming assistant. NeurIPS, 2025.

[31] Junke Wang, Dongdong Chen, Chong Luo, Xiyang Dai, Lu Yuan, Zuxuan Wu, and Yu-Gang Jiang. Chatvideo: A tracklet-centric multimodal and versatile video understanding system. arXiv preprint arXiv:2304.14407, 2023.

[32] Junke Wang, Lingchen Meng, Zejia Weng, Bo He, Zuxuan Wu, and Yu-Gang Jiang. To see is to believe: Prompting gpt-4v for better visual instruction tuning. arXiv preprint arXiv:2311.07574, 2023.

[33] Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, et al. Qwen2-vl: Enhancing vision-language model's perception of the world at any resolution. arXiv preprint arXiv:2409.12191, 2024.

[34] Yi Wang, Xinhao Li, Ziang Yan, Yinan He, Jiashuo Yu, Xiangyu Zeng, Chenting Wang, Changlian Ma, Haian Huang, Jianfei Gao, Min Dou, Kai Chen, Wenhai Wang, Yu Qiao, Yali Wang, and Limin Wang. Internvideo2.5: Empowering video mllms with long and rich context modeling. arXiv preprint arXiv:2501.12386, 2025.

[35] Hang Wu, Yujun Cai, Zehao Li, Haonan Ge, Bowen Sun, Junsong Yuan, and Yiwei Wang. Camreasoner: Reinforcing camera movement understanding via structured spatial reasoning. arXiv preprint arXiv:2602.00181, 2026.

[36] Haoning Wu, Dongxu Li, Bei Chen, and Junnan Li. Longvideobench: A benchmark for long-context interleaved video-language understanding. NeurIPS, 2024.

[37] Yiweng Xie, Bo He, Junke Wang, Xiangyu Zheng, Ziyi Ye, and Zuxuan Wu. Fluxmem: Adaptive hierarchical memory for streaming video understanding. arXiv preprint arXiv:2603.02096, 2026.

[38] Ruyi Xu, Guangxuan Xiao, Yukang Chen, Liuning He, Kelly Peng, Yao Lu, and Song Han. Streamingvlm: Real-time understanding for infinite video streams. arXiv preprint arXiv:2510.09608, 2025.

[39] Yanlai Yang, Zhuokai Zhao, Satya Narayan Shukla, Aashu Singh, Shlok Kumar Mishra, Lizhu Zhang, and Mengye Ren. Streammem: Query-agnostic kv cache memory for streaming video understanding. arXiv preprint arXiv:2508.15717, 2025.

[40] Linli Yao, Yicheng Li, Yuancheng Wei, Lei Li, Shuhuai Ren, Yuanxin Liu, Kun Ouyang, Lean Wang, Shicheng Li, Sida Li, et al. Timechat-online: 80% visual tokens are naturally redundant in streaming videos. In ACM MM, 2025.

[41] Xiangyu Zeng, Kefan Qiu, Qingyu Zhang, Xinhao Li, Jing Wang, Jiaxin Li, Ziang Yan, Kun Tian, Meng Tian, Xinhai Zhao, et al. Streamforest: Efficient online video understanding with persistent event memory. NeurIPS, 2025.

[42] Hang Zhang, Xin Li, and Lidong Bing. Video-llama: An instruction-tuned audio-visual language model for video understanding. EMNLP, 2023. URL https://arxiv.org/abs/2306.02858.

[43] Haoji Zhang, Yiqin Wang, Yansong Tang, Yong Liu, Jiashi Feng, Jifeng Dai, and Xiaojie Jin. Flash-vstream: Memory-based real-time understanding for long video streams. In ICCV, 2025.

[44] Haowei Zhang, Shudong Yang, Jinlan Fu, See-Kiong Ng, and Xipeng Qiu. Hermes: Kv cache as hierarchical memory for efficient streaming video understanding. arXiv preprint arXiv:2601.14724, 2026.

[45] Peiyuan Zhang, Kaichen Zhang, Bo Li, Guangtao Zeng, Jingkang Yang, Yuanhan Zhang, Ziyue Wang, Haoran Tan, Chunyuan Li, and Ziwei Liu. Long context transfer from language to vision. arXiv preprint arXiv:2406.16852, 2024.

[46] Yuanhan Zhang, Jinming Wu, Wei Li, Bo Li, Zejun Ma, Ziwei Liu, and Chunyuan Li. Llava-video: Video instruction tuning with synthetic data. arXiv preprint arXiv:2410.02713, 2024.

[47] Yulin Zhang, Cheng Shi, and Sibei Yang. Weavetime: Stream from earlier frames into emergent memory in videollms. arXiv preprint arXiv:2602.22142, 2026.

## A Detailed Problem Formulation and Analysis

This section extends the streaming constraints introduced in the main paper, provides a taxonomy of visual memory representations, discusses the perception–memory trade-off, and clarifies evaluation protocols.

## A.1 Streaming Constraints: Extended Discussion

C1 — No future frame access. The model may not access any frame $v_{t}$ with t > T at any stage of processing, including visual encoding, memory construction, and token selection.

C2 — Query-agnostic encoding. Because q is unknown during the encoding phase $(t < T)$ , all memory construction and token retention decisions must be made without conditioning on q. This rules out query-aware compression strategies that use attention scores between visual tokens and the specific user query to guide token eviction.

We distinguish three levels of query dependence:

1. Query-dependent. Compression is conditioned on the actual user query q. This violates C2.

2. Proxy-query-guided. Compression uses a fixed set of generic pseudo-questions (e.g., “What objects are visible?”) that are determined at system initialization and remain constant across all videos and queries. These carry no information about q and serve only as content-agnostic importance priors. This is compliant with C2. StreamMem $[39]$ adopts this approach, using chat template tokens as a generic proxy and showing empirically that it achieves comparable performance to using an explicit generic question (e.g., “What is happening in the video?”).

3. Purely visual. Compression relies exclusively on visual-level signals such as inter-frame cosine similarity. This is the strictest form of query-agnostic operation.

C3 — Bounded memory. A compliant method must maintain a memory footprint bounded by a constant B independent of video length. Boundedness must hold for every memory tier: if any tier grows without bound, the system cannot guarantee constant-memory operation. Methods that store complete KV caches for all observed frames, such as ReKV $[6]$ , grow linearly and are treated as an oracle upper bound rather than a deployable solution $[39]$ . Among bounded-memory methods, LiveVLM $[21]$ compresses KVs via attention-based pruning and frame-wise merging, but discards earlier tokens when the memory upper bound is reached, risking forgetting of early content $[39]$ ; StreamMem $[39]$ jointly re-compresses all stored KVs together with newly arriving ones at each step, maintaining a fixed-size memory throughout the video stream. A well-designed system should make per-tier capacity explicit, so that the aggregate bound B is a sum of known constants.

## A.2 Visual Memory: Retrieval vs. Replay

Memory-based methods differ in the representation level at which visual information is stored. This determines whether inference constitutes memory retrieval (selecting pre-encoded representations) or video replay (re-processing visual content through the encoding pipeline).

(i) Raw frame retrieval and re-encoding. The most direct approach stores original frames and, at query time, retrieves relevant ones and passes them through the full vision encoder. Although a retrieval step selects a subset, the retrieved content requires a complete encoding forward pass — computationally identical to processing a shorter video from scratch. This is closer to selective replay.

(ii) KV-cache storage and retrieval. The predominant paradigm stores LLM key-value cache entries produced during encoding. ReKV [6] offloads KV features to RAM/disk and retrieves relevant entries at query time without re-invoking the visual encoder. LiveVLM [21] and StreamMem [39] adopt similar strategies. Retrieval injects pre-encoded KV entries directly into decoding attention — constituting memory retrieval.

(iii) Hidden-state and compressed token memory. Flash-VStream [43] maintains a Flash Memory comprising a Context Synopsis Memory that aggregates temporal information via K-means clustering of encoded feature maps, and a Detail Augmentation Memory that stores high-resolution features from selected key frames. These methods apply additional lossy compression that further distances stored representations from the original input.

(iv) Text-level abstraction. Some methods generate captions and retrieve them via text similarity, discarding all sub-symbolic visual information.

We propose three criteria for retrieval (as opposed to replay): (a) One-pass encoding: the visual encoder is invoked exactly once, with no re-invocation at query time; (b) Irreversible transformation: stored representations preclude reconstruction of the original visual input; (c) Direct integration: retrieved representations are injected directly into the LLM's decoding process without an additional encoding pass. Methods in categories (ii)-(iv) satisfy all three criteria and constitute retrieval; category (i) does not.

## A.3 Query-Time Retrieval and Streaming Compliance

A natural question is whether using the query q at inference time to select memory entries conflicts with the streaming constraints. We note that C1 and C2 govern the encoding phase $t < T$ : memory must be constructed causally and without knowledge of q. The inference phase, triggered at t = T when q arrives, operates over already-constructed memory and does not access any frame beyond T. Since the memory content is entirely determined before q is known, conditioning retrieval on q at inference time does not introduce information leakage into the memory construction process.

This two-phase structure, query-agnostic encoding followed by query-conditioned retrieval, is the standard design in existing streaming methods. ReKV $[6]$ encodes video with sliding-window attention and stores all KV caches during encoding, then retrieves query-relevant entries upon receiving a question. LiveVLM $[21]$ continuously generates and compresses video KVs during streaming, and selects query-relevant KVs when a new question arrives. StreamMem $[39]$ compresses KV caches in a query-agnostic manner during encoding, and answers questions over the compressed memory at inference time. Flash-VStream $[43]$ continuously updates its memory in a frame handler process, while a separate question handler reads from the memory to generate responses upon user queries.

## A.4 Pseudo-Streaming vs. True Streaming

Pseudo-streaming is the dominant evaluation protocol $[6, 21, 39, 43]$ : each QA pair is evaluated by truncating the video at query timestamp T and feeding $V_{[0,T]}$ to the model. This correctly enforces C1 and C2, and is the standard of StreamingBench $[15]$ and OVO-Bench $[22]$ . However, it does not enforce strictly causal frame-by-frame encoding: the model may process all frames in $V_{[0,T]}$ jointly, which would be impossible when frames arrive one by one in real time.

True streaming requires strictly causal, frame-by-frame encoding with real-time latency constraints, as targeted by Dispider $[25]$ and VideoLLM-online $[3]$ .

We follow pseudo-streaming, consistent with existing methods and benchmarks, enabling direct comparison under identical conditions. We acknowledge it does not penalize encoding latency, and extending to true streaming evaluation remains important future work.

## B Pseudo Question

## Listing 1 Pseudo-question bank

```python
_PSEUDO_QUESTIONS = (
    "What objects are visible in the scene?",
    "How many items or people can be seen?",
    "What actions or events are happening?",
    "What has changed in the scene?",
    "Describe the spatial arrangement of objects.",
)
```

## C Social Impact

Our method improves the efficiency of online streaming video understanding by reducing GPU memory usage in a training-free manner, which can lower the deployment cost of real-time video assistants and benefit applications such as live captioning and assistive perception. As with general-purpose video understanding models, potential misuse in surveillance scenarios exists, but our work does not introduce new capabilities beyond those of the backbone model and poses no additional societal risks.