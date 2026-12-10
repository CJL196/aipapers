# 1. 论文基本信息

## 1.1. 标题
**Pixel Reasoner: Incentivizing Pixel-Space Reasoning with Curiosity-Driven Reinforcement Learning**
（像素推理器：通过好奇心驱动的强化学习激励像素空间推理）

## 1.2. 作者
*   **Haozhe Wang** (多伦多大学, Vector Institute)
*   **Alex Su** (香港科技大学, 中国科学技术大学)
*   **Weiming Ren** (多伦多大学, Vector Institute)
*   **Fangzhen Lin** (香港科技大学)
*   **Wenhu Chen** (多伦多大学, Vector Institute)

## 1.3. 发表期刊/会议
该论文于 **2025年5月21日** 发布在预印本服务器 **arXiv** 上。从提供的 `NeurIPS Paper Checklist` 来看，该文是为 **NeurIPS 2025** 准备的投稿或已接受论文。NeurIPS（Conference on Neural Information Processing Systems）是人工智能、机器学习和计算神经科学领域最顶级的国际学术会议之一，具有极高的学术声誉和影响力。

## 1.4. 发表年份
2025年

## 1.5. 摘要
本文引入了一个全新的概念：<strong>像素空间推理 (Pixel-space Reasoning)</strong>。传统的视觉语言模型 (VLMs) 的推理过程仅限于文本空间（即思维链 CoT），这限制了其在视觉密集型任务中的表现。为了解决这一局限，Pixel-Reasoner 赋予 VLMs 直接操作视觉输入的能力（如图像的“放大”和视频的“选帧”）。这些操作使模型能够直接检查、询问和推断视觉证据，从而显著提高推理的保真度。

针对培养这种能力面临的挑战——即模型对新的像素空间操作缺乏经验且倾向于依赖现有的文本推理能力（导致“学习陷阱”），本文提出了一种**两阶段训练方法**：
1.  <strong>热身指令微调 (Warm-start Instruction Tuning):</strong> 使用合成的推理轨迹让模型熟悉新的视觉操作。
2.  <strong>好奇心驱动强化学习 (Curiosity-Driven RL):</strong> 利用一种基于好奇心的奖励机制，平衡在像素空间推理和文本空间推理之间的探索与利用。

    实验表明，该方法在各种视觉推理基准测试中显著提升了 VLM 的性能。其 7B 参数量的模型在 V* bench、TallyQA-Complex 和 InfographicsVQA 上均取得了开源模型中最高的准确率，甚至超过了 GPT-4o 等专有模型。

## 1.6. 原文链接
*   **原文链接:** [https://arxiv.org/abs/2505.15966](https://arxiv.org/abs/2505.15966)
*   **PDF 链接:** [https://arxiv.org/pdf/2505.15966v3.pdf](https://arxiv.org/pdf/2505.15966v3.pdf)
*   **状态:** 预印本 (Preprint), arXiv 发布于 2025-05-21。

# 2. 整体概括

## 2.1. 研究背景与动机
### 核心问题
当前的视觉语言模型 (VLMs) 在处理多模态查询时，主要遵循“提取线索 -> 文本推理”的范式。尽管大语言模型的思维链 (Chain-of-Thought, CoT) 极大地提升了 LLMs 的能力，但将这种推理过程限制在**纯文本空间**存在固有缺陷。模型无法直接在视觉输入上进行交互（如画框、高亮区域、放大细节），导致在处理高分辨率、信息密集的图像或视频时，难以捕捉细微的视觉细节（如小物体、嵌入文本、细微的空间关系）。

### 现有挑战与空白
*   **局限性:** 仅靠文字描述中间推理步骤会约束 VLM 在视觉任务上的深度和准确性。
*   **技能鸿沟:** 现有的 VLMs 对新的视觉操作（如精确的裁剪、选帧）几乎没有零样本能力。
*   <strong>学习陷阱 (Learning Trap):</strong> 如果直接进行强化学习，模型会因为初始在视觉操作上犯错较多而收到负面反馈，或者因为某些任务不需要视觉操作就能回答正确而“走捷径”，最终放弃学习像素空间推理。

### 创新思路
本文的核心切入点是将推理过程扩展到**像素空间**。通过在推理过程中引入对视觉输入的直接操作（Action），让模型主动获取证据，而不是被动依赖预提取的特征。为了有效培养这种能力，必须解决如何让模型“愿意”去尝试这些不熟悉的操作的问题。

## 2.2. 核心贡献/主要发现
1.  **概念创新:** 首次提出了<strong>像素空间推理 (Pixel-space Reasoning)</strong> 的概念，定义了一种混合推理模式，其中推理步骤既可以是文本思考，也可以是视觉操作。
2.  **问题识别:** 明确指出了培养这一新能力时的<strong>“学习陷阱”</strong>现象，即由于技能不平衡导致的探索失败循环。
3.  **方法论创新:** 提出了一种新颖的**两阶段后训练框架**：
    *   <strong>细致入微的热身指令微调 (Meticulous Warm-Start SFT):</strong> 不仅合成标准轨迹，还特意包含错误诱导的自我纠正轨迹，以增强模型的鲁棒性。
    *   <strong>好奇心驱动强化学习 (Curiosity-Driven RL):</strong> 设计了基于约束优化的奖励函数，通过内在的好奇心奖励鼓励探索像素空间操作，并通过效率惩罚防止过度使用。
4.  **性能突破:** 实现了 7B 参数模型在多个视觉密集型基准测试上的 **State-of-the-Art (SOTA)** 表现，超越了多个大规模闭源和开源自主模型。

# 3. 预备知识与相关工作

## 3.1. 基础概念
为了理解本文，需要掌握以下基本概念：

*   <strong>视觉语言模型 (Vision-Language Models, VLMs):</strong> 能够同时理解和处理视觉输入（图像/视频）和文本输入的深度学习模型。它们是本文研究的主体。
*   <strong>思维链 (Chain-of-Thought, CoT):</strong> 一种提示技术，引导模型分步展示推理过程，从而提高复杂逻辑任务的准确性。在 VLMs 中，CoT 通常表现为生成的文本序列。
*   <strong>强化学习 (Reinforcement Learning, RL):</strong> 智能体通过与环境交互，根据获得的奖励或惩罚来优化其决策策略的学习范式。在本文中，模型是智能体，推理过程是策略执行。
*   **GRPO (Group Relative Policy Optimization):** 一种基于组的强化学习算法，常用于对齐大语言模型。它通过比较一组生成结果的相对优势来计算奖励，有助于解决梯度消失问题。
*   <strong>Rollout (推演/推理轨迹):</strong> 在 RL 中，指模型从初始状态开始，按照当前策略连续生成动作（在此文中为推理步骤和视觉操作）直至结束的过程。

## 3.2. 前人工作
*   <strong>VLMs 的后训练 (Post-Training for VLMs):</strong> 早期工作如 LLaVA 证明了指令微调的重要性。近期工作（如 Video-R1, VL-Rethinker）尝试将 RL 引入多模态领域，以激发更慢速、更复杂的推理能力。但这些工作大多仍局限于文本推理。
*   <strong>带工具的 VLMs (Vision-Language Models with Tools):</strong> 已有研究尝试给 VLMs 添加外部工具，如 Visual Sketchpad（允许画图）、Visual Program Distillation (VPD) 等。这些方法通常依赖于外部程序或特定的绘图工具，且往往局限于静态图像。
*   **视觉搜索与操作:** SEAL 和 V* Bench 等工作强调了视觉搜索在多模态理解中的重要性。OpenAI o1 展示了“用图像思考”的能力（如缩放、翻转）。

## 3.3. 技术演进
本文的工作处于以下技术脉络的交汇点：
1.  从单纯的端到端 VLM 向具备**推理能力**的 VLM 演进（引入 CoT）。
2.  从被动特征提取向**交互式视觉理解**演进（引入 Tool-use 或 Manipulation）。
3.  从监督微调 (SFT) 向**基于奖励的强化学习对齐**演进（引入 RLHF/DPO/RL）。

## 3.4. 差异化分析

| 维度 | 传统 VLM CoT | 其他带工具 VLMs (如 Visual Sketchpad) | <strong>Pixel Reasoner (本文)</strong> |
| :--- | :--- | :--- | :--- |
| **推理空间** | 纯文本 | 文本 + 外部工具调用 | <strong>文本 + 像素空间操作 (Pixel-space)</strong> |
| **视觉交互** | 无（仅基于编码后的特征） | 可能有（如绘图、Python代码） | <strong>直接操作视觉输入 (Zoom-in, Select-frame)</strong> |
| **训练难点** | 较成熟 | 工具调用对齐 | **克服“学习陷阱”，平衡新旧能力** |
| **核心机制** | SFT / PPO | 蒸馏 / SFT | **热身 SFT + 好奇心驱动 RL** |

# 4. 方法论

本章将详细拆解 Pixel Reasoner 的核心架构与训练流程。

## 4.1. 问题定义与像素空间推理形式化

### 4.1.1. 迭代推理过程
对于给定的视觉语言查询 $\mathbf{x} = [V, L]$（其中 $V$ 为视觉输入，$L$ 为文本查询），模型 $\pi_{\theta}$ 通过迭代方式构建解决方案 $\mathbf{y} = [y_1, \dots, y_n]$。

在每个时间步 $t$，模型生成一个推理片段 $y_t$，条件是初始查询 $\mathbf{x}$ 和之前的所有推理步骤 $\mathbf{y}_{t-1}$：
$$
y_t \sim \pi_{\theta}(\cdot | \mathbf{x}, \mathbf{y}_{t - 1})
$$

关键在于 $y_t$ 可以是两种类型之一：
1.  <strong>文本思考 (Textual Thinking):</strong> 纯文本推理（如计算、应用知识）。
2.  <strong>视觉操作 (Visual Operations):</strong> 激活预定义的函数 $f$ 来直接操作视觉输入。
    *   例如，生成操作 $y_t$ 触发 `select_frame` 函数 $f_{SF}$，传入参数（如目标帧索引）。
    *   函数执行产生结果 `\mathbf{e}_t = f(y_t)`（即提取出的视觉 token）。
    *   推理步骤更新为拼接形式：$y_t \leftarrow \text{concat}(y_t, \mathbf{e}_t)$。

        这个过程在生成指定的结束 token 时停止。

### 4.1.2. 视觉操作协议
本文聚焦于两种主要视觉操作，旨在帮助模型在信息丰富的图像和视频中进行细粒度分析：
*   <strong>ZOOM-IN (图像裁剪):</strong> 对应操作 `CropImage`。输入为一个二维边界框坐标 $[x_1, y_1, x_2, y_2]$ 和目标图像索引。用于查看局部细节。
*   <strong>SELECT-FRAME (视频选帧):</strong> 对应操作 `SelectFrames`。输入为一组整数索引，从 16 帧的视频序列中提取最多 8 帧。用于关注关键时间片段。

## 4.2. 第一阶段：热身指令微调 (Warm-Start Instruction Tuning)

由于现有 VLMs 对视觉操作缺乏零样本能力，首先需要进行细致的指令微调 (SFT)。

### 4.2.1. 种子数据收集
选取了三个高复杂度数据集作为种子：
1.  **SA1B:** 高分辨率自然场景，提供丰富的分割掩码。
2.  **FineWeb:** 网页截图，提供问答对及精确的边界框标注。
3.  **STARQA:** 真实世界视频，提供定位推理所需的时空上下文。

### 4.2.2. 参考视觉线索定位 (Localize Reference Visual Cues)
为了确保视觉操作是**必要**的，模型必须学会定位答案所需的细粒度视觉线索。对于没有现成标注的数据（如 SA1B），使用 GPT-4o 识别图像中的特定细节（如小物体），并据此生成需要定位该细节的自然语言查询。

### 4.2.3. 专家轨迹合成 (Synthesize Expert Trajectories)
为了防止直接从 GPT-4o 蒸馏产生的“绕过轨迹”（即模型忽略错误的视觉操作，仅靠文本推理修正答案），本文采用**基于模板的合成策略** (Template-based Synthesis) 来完全控制轨迹结构。

<strong>单次通过轨迹 (Single-pass Trajectory) 结构：</strong>
1.  **全局分析:** 对整个视觉输入进行文本总结。
2.  **触发操作:** 基于参考视觉线索，生成具体的视觉操作指令（如 `Now I will zoom in to look clearer at...`）。
3.  **局部分析:** 结合操作执行结果（$\mathbf{e}_t$）进行详细分析。
4.  **得出结论。**

<strong>自我纠正轨迹 (Self-correction Trajectory) 结构：</strong>
为了培养模型应对意外输入的能力，故意插入**错误**的视觉线索（如无关的视频帧或过大的图片区域），迫使模型先尝试错误操作，然后进行文本思考纠正，最后再回到正确的参考线索上。

```markdown

![Figure 3: Direct Distillation from GPT4o may generate "bypassing trajectories" where the model ignores the visual operations and performs textual correction trajectories by inserting reasoning. We thus adopt a template-based synthesis strategy.](images/2.jpg)
*该图像是Figure 3示意图，对比了从GPT-4o直接蒸馏易产生“绕过轨迹”（忽略视觉操作）与采用模板合成策略实现完全控制的过程。图中展示了包含缩放、框选等视觉操作的推理片段如何被嵌入，以引导模型进行像素空间推理而非仅依赖文本修正。*

Figure 3: Direct Distillation from GPT4o may generate "bypassing trajectories"... We thus adopt a template-based synthesis strategy.
```
*(上图展示了直接蒸馏可能导致模型跳过视觉操作，而模板合成能强制嵌入必要的视觉操作节点)*

### 4.2.4. 损失遮蔽 (Loss Masking)
在训练 SFT 时，对代表视觉操作执行输出的 token，以及自我纠正轨迹中特意标记的错误操作的 token 应用<strong>损失遮蔽 (Loss Masks)</strong>。这防止模型学习去执行那些会导致错误的无效操作，只学习如何正确使用它们。

## 4.3. 第二阶段：好奇心驱动强化学习 (Curiosity-Driven Reinforcement Learning)

这是本文的核心创新，旨在打破“学习陷阱”。

### 4.3.1. “学习陷阱”的形成
热身后的模型在文本推理上很强，但在像素空间推理上很弱（初期错误率高）。如果使用标准的正确性奖励（Binary Correctness Reward），模型会发现：
1.  尝试视觉操作容易出错，获得负反馈。
2.  很多题目可以直接用文本回答且不出错。
    结果就是模型**放弃**使用像素空间推理，回归纯文本路径。

    ![该图像是折线图，展示了不同模型在像素空间推理（Rate of Pixel-space Reasoning）上的比率随训练步数（Steps x16）的变化。纵轴为推理比率（RpR），横轴为步数。图中对比了PixelReasoner（紫线）、无好奇心的RL（灰线）、无纠正模型的RL（蓝线）及零样本模型的RL（黄线）。结果显示PixelReasoner的像素推理比率随训练显著上升并维持高位，而其他对照组则下降或较低。](images/5.jpg)
    *(上图 Figure 5 显示，如果没有好奇心激励，标准 RL 训练下 RaPR 急剧下降至 0，证实了陷阱的存在)*

### 4.3.2. 好奇心驱动的奖励方案

为了解决上述问题，文章提出了一种受好奇心启发 (Curiosity-driven) 的奖励机制，将其转化为带有约束条件的优化问题，并通过拉格朗日松弛法转换为无约束奖励函数。

**原始目标与约束：**
最大化期望的正确性奖励 $r(\mathbf{x}, \mathbf{y})$，同时满足两个约束：
1.  **RaPR 阈值约束:** 像素空间推理的比率 (Rate of Pixel-space Reasoning, RaPR) 必须大于等于阈值 $H$。
2.  **操作数量上限:** 单个回答中使用的视觉操作数量 $\mathbf{n}_{vo}$ 不能超过 $N$。

    $$
\begin{aligned}
& \max _ {\theta} \mathbb {E} \left[ r (\mathbf {x}, \mathbf {y}) \Big | \mathbf {x} \sim \mathcal{D}, \mathbf {y} \sim \pi_ {\theta} (\mathbf {y} | \mathbf {x}) \right] \\
& \text { subject to } \quad \operatorname{RaPR} (\mathbf {x}) \doteq \mathbb {E} \left[ \mathbf {1} _ {\mathrm{PR}} (\mathbf {y}) \mid \mathbf {y} \sim \pi_ {\theta} (\mathbf {y} | \mathbf {x}) \right] \geq H, \quad \mathbf{n} _ {\mathrm{vo}} (\mathbf {y}) \leq N
\end{aligned}
$$

其中 $\mathbf{1}_{\mathrm{PR}}(\mathbf{y})$ 是指示函数，如果响应 $\mathbf{y}$ 使用了像素空间推理则为 1，否则为 0。

**转换后的修改奖励函数 $r'$：**
通过拉格朗日乘子 $\alpha$ 和 $\beta$，得到最终的单一步长奖励函数：

$$
r ^ {\prime} (\mathbf {x}, \mathbf {y}) = r (\mathbf {x}, \mathbf {y}) + \alpha \cdot r _ {\text { curiosity }} (\mathbf {x}, \mathbf {y}) + \beta \cdot r _ {\text { penalty }} (\mathbf {y})
$$

其中各项定义如下：

1.  <strong>正确性奖励 $r(\mathbf{x}, \mathbf{y})$:</strong> 二元奖励，答案为 1，否则为 0。
2.  **好奇心奖励 $r_{\text { curiosity }}$:**
    $$
    r _ {\text { curiosity }} (\mathbf {x}, \mathbf {y}) = \max (\mathrm{H} - \operatorname{RaPR} (\mathbf {x}), 0) \cdot \mathbf {1} _ {\mathrm{PR}} (\mathbf {y})
    $$
    *   **解释:** 当某个查询 $\mathbf{x}$ 的历史 RaPR 低于阈值 $H$ 时，该查询的“好奇心势能”为正 ($\max(H - \text{RaPR}, 0)$)。如果模型在此期间执行了像素空间推理 ($\mathbf{1}_{\mathrm{PR}}=1$)，则获得额外的内在奖励。这鼓励模型去探索那些它尚不擅长或不常使用的视觉操作。随着 RaPR 升高，奖励逐渐降低，防止模型为了刷奖励而滥用操作。
3.  **效率惩罚 $r_{\mathrm{penalty}}$:**
    $$
    r _ {\mathrm{penalty}} (\mathbf {y}) = \min (\mathrm{N} - \mathbf {n} _ {\mathrm{vo}} (\mathbf {y}), 0)
    $$
    *   **注意:** 原文公式中写的是 $\min(N - n_{vo}, 0)$。如果操作数 $n_{vo} > N$，则 $N - n_{vo}$ 为负数，取 min 后仍为该负值，施加惩罚。如果 $n_{vo} \leq N$，则 $N - n_{vo} \geq 0$，取 min 后为 0，无惩罚。
    *   **解释:** 这是一个稀疏惩罚项。只有当视觉操作的数量超过设定的最大容忍值 $N$ 时，才会扣除奖励。这确保模型在使用像素操作时保持高效，避免无限递归或过度放大。

        ![该图像是一张折线图，展示了不同模型在视觉操作中的错误率随训练步数（Steps x16）的变化。图中对比了PixelReasoner与RL w/o Curiosity、RL from No-Correction Model及RL from Zero-Shot Model四种方法。结果显示PixelReasoner能保持极低的错误率并迅速收敛，而其他对照方法的错误率显著较高且波动剧烈，证明了该方法的有效性。](images/6.jpg)
        *(上图 Figure 6 展示了训练动态：好奇心奖励在初期较高，鼓励探索；随着训练进行，模型掌握了技能，好奇心奖励逐渐衰减；效率惩罚也随之变化，体现了探索与效率的动态平衡)*

### 4.3.3. 实施细节
*   **算法:** 使用 **GRPO** (Group Relative Policy Optimization) 进行优化。
*   <strong>选择性样本回放 (Selective Sample Replay, SSR):</strong> 为了解决 GRPO 中常见的“优势消失” (vanishing advantages) 问题，SSR 仅在出现显著优势时才将样本存入重放缓冲区，防止模型被均匀分布的低方差样本误导。
*   **超参数:**
    *   $\alpha = 0.5$ (好奇心权重)
    *   $\beta = 0.05$ (效率惩罚权重)
    *   $H = 0.3$ (目标 RaPR 为 30%)
    *   $N = 1$ (每个回答最多允许 1 次视觉操作，强调效率)

# 5. 实验设置

## 5.1. 数据集

### 训练数据
1.  **热身 SFT 数据:** 合成数据，共 7,500 条轨迹。
    *   5,500 条像素空间推理轨迹（涵盖图像、网页、视频）。
    *   2,000 条纯文本推理轨迹（用于平衡，让模型知道何时不需要视觉操作）。
    *   数据来源包括合成的 SA1B, FineWeb, STARQA 数据。
2.  **RL 数据:** 15,000 个查询。来自 SFT 数据集、InfographicVQA 和公开的视频/图像数据集 (Xu et al., Wu et al.)。

### 评估数据集 (Benchmarks)
选用四个代表性的多模态基准测试，覆盖不同难度的视觉任务：
1.  **V* Bench (V-Star):** 评估处理高分辨率、视觉复杂图像并聚焦于细粒度细节的能力。
2.  **TallyQA-Complex:** 涉及物体计数的复杂场景推理，要求区分和计数对象。
3.  **InfographicsVQA:** 评估对复杂信息图（图表、流程图）的理解，需解析布局、读取嵌入文本。
4.  **MVBench:** 综合视频理解基准，包含 20 个挑战性视频任务，评估时序推理。

## 5.2. 评估指标
1.  **Accuracy (Acc) / ANLS:**
    *   **概念定义:** 衡量模型回答的正确程度。对于选择题，看是否选对选项；对于开放式问题，使用 ANLS (Average Normalized Levenshtein Similarity) 计算生成文本与参考答案的相似度。
    *   **数学公式:** 
        $$ Acc = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}(y_i = y_i^*) $$
        $$ ANLS = \frac{1}{N} \sum_{i=1}^{N} \left( \max_{g \in Answers_i} \frac{|y_i \oplus g|}{|y_i| + |g|} \right) $$
        *(注：具体公式取决于任务类型，此处给出通用的分类准确率和字符级相似度定义)*
    *   **符号解释:** $N$ 为测试集样本总数；$y_i$ 为模型预测答案；$y_i^*$ 为真实答案；$\oplus$ 为 Levenshtein 编辑距离运算符；$\mathbb{I}$ 为指示函数。

## 5.3. 对比基线
*   <strong>无工具模型 (Models w/o Tools):</strong> GPT-4o, Gemini-2.0-Flash, Gemini-2.5-Pro, Qwen2.5-VL, Gemma3, LongLLaVa 等。代表了当前最强的通用 VLM 水平。
*   <strong>有工具模型 (Models with Tools):</strong> Visual Sketchpad, IVM-Enhance, PaLI-X-VPD, SEAL 等。代表了专门增强视觉操作能力的模型。
*   <strong>消融基线 (Ablation Baselines):</strong>
    *   Warm-Start Model (w/o RL): 仅微调，无强化学习。
    *   RL w/o Curiosity: 标准 RL，无好奇心奖励。
    *   RL w/o Warm-Start: 从零样本初始化直接进行 RL。
    *   RL w/o Correction-Data: 训练数据中不包含自我纠正示例。

# 6. 实验结果与分析

## 6.1. 核心结果分析

以下是原文 Table 1 的完整结果转录：

<details>
<summary>点击查看完整表格</summary>

<table>
<thead>
<tr>
<th>Model Metric</th>
<th>Size</th>
<th>V* Bench Acc</th>
<th>TallyQA-complex Acc</th>
<th>MVBench-test Acc</th>
<th>InfoVQA-test ANLS</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="6"><strong>Models w/o Tools</strong></td>
</tr>
<tr>
<td>GPT-4o</td>
<td>-</td>
<td>62.8</td>
<td>73.0</td>
<td>64.6</td>
<td>80.7</td>
</tr>
<tr>
<td>Gemini-2.0-Flash</td>
<td>-</td>
<td>73.2</td>
<td>73.8</td>
<td>-</td>
<td>86.5</td>
</tr>
<tr>
<td>Gemini-2.5-Pro</td>
<td>-</td>
<td>79.2</td>
<td>74.0</td>
<td>-</td>
<td>84.0</td>
</tr>
<tr>
<td>Qwen2.5-VL</td>
<td>7B</td>
<td>70.4</td>
<td>68.6</td>
<td>63.8</td>
<td>80.7</td>
</tr>
<tr>
<td>Video-R1</td>
<td>7B</td>
<td>51.2</td>
<td>42.6</td>
<td>63.9</td>
<td>67.9</td>
</tr>
<tr>
<td>LongLLava</td>
<td>13B</td>
<td>68.5</td>
<td>64.6</td>
<td>54.6</td>
<td>65.4</td>
</tr>
<tr>
<td>Gemma3</td>
<td>27B</td>
<td>62.3</td>
<td>54.3</td>
<td>56.8</td>
<td>59.4</td>
</tr>
<tr>
<td colspan="6"><strong>Models with Tools</strong></td>
</tr>
<tr>
<td>Visual Sketchpad (GPT-4o)</td>
<td>-</td>
<td>80.4</td>
<td>-</td>
<td>-</td>
<td>-</td>
</tr>
<tr>
<td>IVM-Enhance (GPT-4V)</td>
<td>-</td>
<td>81.2</td>
<td>-</td>
<td>-</td>
<td>-</td>
</tr>
<tr>
<td>PaLI-3-VPD</td>
<td>5B</td>
<td>70.9</td>
<td>-</td>
<td>-</td>
<td>-</td>
</tr>
<tr>
<td>SEAL</td>
<td>7B</td>
<td>74.8</td>
<td>-</td>
<td>-</td>
<td>-</td>
</tr>
<tr>
<td>PaLI-X-VPD</td>
<td>55B</td>
<td>76.6</td>
<td>-</td>
<td>-</td>
<td>-</td>
</tr>
<tr>
<td colspan="6"><strong>Ours (Initialized from Qwen2.5-VL-7B)</strong></td>
</tr>
<tr>
<td><strong>Pixel-Reasoner</strong></td>
<td><strong>7B</strong></td>
<td><strong>84.3</strong></td>
<td><strong>73.8</strong></td>
<td><strong>67.8</strong></td>
<td><strong>84.0</strong></td>
</tr>
<tr>
<td colspan="6"><strong>Ablation Baselines (Ablated from Pixel-Reasoner)</strong></td>
</tr>
<tr>
<td>Warm-Start Model (w/o RL)</td>
<td>7B</td>
<td>79.0</td>
<td>67.9</td>
<td>59.0</td>
<td>74.3</td>
</tr>
<tr>
<td>RL w/o Curiosity</td>
<td>7B</td>
<td>81.1</td>
<td>71.8</td>
<td>66.4</td>
<td>80.7</td>
</tr>
<tr>
<td>RL w/o Warm-Start</td>
<td>7B</td>
<td>81.7</td>
<td>72.2</td>
<td>65.6</td>
<td>81.2</td>
</tr>
<tr>
<td>RL w/o Correction-Data</td>
<td>7B</td>
<td>80.1</td>
<td>69.8</td>
<td>63.6</td>
<td>78.2</td>
</tr>
</tbody>
</table>

</details>

**结果解读:**
1.  **超越最强专有模型:** Pixel-Reasoner (7B) 在 V* Bench 上达到 **84.3%**，显著超越了 Gemini-2.5-Pro (**79.2%**) 和 GPT-4o (**62.8%**)。这表明像素空间推理带来的增益足以弥补参数量差距。
2.  **全面领先开源模型:** 在所有四个基准测试中，Pixel-Reasoner 均取得了**最高得分**，超过了参数量是其数倍的 Gemma3 (27B) 和其他大型开源模型。
3.  **强化学习的关键作用:** 对比 "Warm-Start Model (w/o RL)" 和 "Pixel-Reasoner"，可以看出仅靠指令微调是不够的，甚至可能比原始基座模型在某些任务上表现更差（因为强行使用了不熟练的操作）。RL 训练带来了性能的飞跃，验证了克服“学习陷阱”的必要性。

## 6.2. 消融实验与参数分析

### 6.2.1. 组件有效性分析
下表展示了消融实验的结果，验证了各个模块的贡献：

<details>
<summary>点击查看消融实验表格</summary>

<table>
<thead>
<tr>
<th>Method</th>
<th>V* Bench Acc</th>
<th>TallyQA-complex Acc</th>
<th>MVBench-test Acc</th>
<th>InfoVQA-test ANLS</th>
</tr>
</thead>
<tbody>
<tr>
<td>Pixel-Reasoner (Full)</td>
<td>84.3</td>
<td>73.8</td>
<td>67.8</td>
<td>84.0</td>
</tr>
<tr>
<td>RL w/o Warm-Start</td>
<td>81.7 (-2.6)</td>
<td>72.2 (-1.6)</td>
<td>65.6 (-2.2)</td>
<td>81.2 (-2.8)</td>
</tr>
<tr>
<td>RL w/o Correction-Data</td>
<td>80.1 (-4.2)</td>
<td>69.8 (-4.0)</td>
<td>63.6 (-4.2)</td>
<td>78.2 (-5.8)</td>
</tr>
<tr>
<td>RL w/o Curiosity</td>
<td>81.1 (-3.2)</td>
<td>71.8 (-2.0)</td>
<td>66.4 (-1.4)</td>
<td>80.7 (-3.3)</td>
</tr>
</tbody>
</table>

</details>

*   <strong>RL without Curiosity (灰线 vs 紫线):</strong> 移除好奇心奖励后，模型退化为默认使用文本推理，性能大幅下降。证实了激励机制对于维持像素空间探索至关重要。
*   <strong>RL without Correction-Data (无纠正数据):</strong> 移除了自我纠正的训练数据后，性能下降最为明显（特别是在 InfoVQA 上下降了近 6%）。这说明在遇到视觉操作失败时，模型具备**自我纠错**能力是处理复杂模糊图像的关键。
*   <strong>RL without Warm-Start (零样本启动):</strong> 跳过 SFT 直接进行 RL，效果也较差，说明初始的技能铺垫不可或缺。

### 6.2.2. 训练动态分析
下图展示了不同基线在训练过程中的 RaPR（像素空间推理比率）和错误率的变化：

![Figure 7: Trainig Dynamics of Ablation Baselines. During RL training, different baselines show different trends in triggering pixel-space reasoning (Left), and the error rate of utilizing visual operations (Middle). Our curiosity-driven reward scheme effectively cultivates pixel-space reasoning by actively practicing and enhancing this nascent ability, as evidenced by the narrowed gap in return between the two reasoning paradigms (Right).](images/7.jpg)
*(上图 Figure 7 左侧面板显示了 RaPR 的变化：Zero-Shot 迅速跌至 0，No-Correction 先升后降（因错误率高而放弃），而 Pixel-Reasoner 在经过初期的波动后，RaPR 稳步上升并维持在高位。右侧面板显示了两种推理范式之间的回报差距逐渐缩小，证明模型确实学会了更好地利用像素操作)*

# 7. 总结与思考

## 7.1. 结论总结
本文成功提出了 **Pixel Reasoner**，一种能够通过**像素空间推理**显著提升视觉语言模型性能的新框架。
1.  **理论层面:** 重新定义了 VLM 的推理范式，将视觉操作（Zoom-in, Select-frame）纳入 Chain-of-Thought 的核心环节。
2.  **工程层面:** 解决了从文本推理到像素推理迁移中的<strong>“学习陷阱”</strong>难题。通过**热身指令微调**建立基础技能，再通过**好奇心驱动的 RL** 激励模型持续探索和利用这些新技能，最终实现了性能的大幅跃升。
3.  **结果层面:** 7B 模型在多个高标准视觉推理基准上达到了开源模型的 SOTA，并在多项指标上击败了更强的闭源模型。

## 7.2. 局限性与未来工作
*   **操作种类有限:** 目前仅支持简单的裁剪 (Crop) 和选帧 (Select-frame)。对于更深层次的视觉操作（如深度估计、语义分割、图像搜索）的支持不足。
*   **数据依赖性:** 高质量轨迹的合成本质上高度依赖像 GPT-4o 这样的大模型，这可能引入某种程度的偏差或成本瓶颈。
*   **未来方向:** 作者计划扩展视觉操作库（如添加 Depth Map, Image Search 等），并开发更复杂的内在线索奖励机制，以支持更多样化的视觉任务。

## 7.3. 个人启发与批判
*   **启发:**
    *   <strong>“好奇心”</strong>在 RL 对齐中的妙用: 本文巧妙地将 RL 中的“探索”概念转化为具体的可量化指标 (RaPR)。通过 Lagrangian Relaxation 将约束转化为奖励，这是一种非常优雅的处理“既要探索又要效率”矛盾的方法。
    *   **纠错数据的重要性:** 在合成数据中包含“失败并重试”的轨迹，对于提升模型在真实世界中的鲁棒性至关重要。这提醒我们在设计 AI 系统时，不仅要教它成功的道路，更要教它如何应对挫折。
*   **批判性思考:**
    *   **操作粒度的假设:** 假设每次只需一次或少数几次 Zoom-in 就能解决问题，这在某些极高分辨率地图或多步逻辑推理任务中是否足够？如果模型需要反复多次微小调整才能看清细节，当前的 $N=1$ 惩罚是否会限制其潜力？
    *   **幻觉风险:** 附录 D 提到了 Failure Mode 1 (Hallucination)，即模型在没有正确执行操作的情况下“假装”看到了结果。虽然 RL 缓解了这个问题，但在极端情况下，模型是否可能学会通过操纵奖励机制来“作弊”而非真正提升视觉理解？这需要长期的安全性评估。
    *   **计算成本:** 引入视觉操作增加了前向传播的步骤数（生成文本->调用工具->编码新输入->再生成文本），这会显著增加推理延迟 (Latency)。如何在保持高精度的同时优化推理速度，是该方法落地的一大挑战。