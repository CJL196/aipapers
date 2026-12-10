# 1. 论文基本信息

## 1.1. 标题
**Video Models Can Reason with Verifiable Rewards** (视频模型可以通过可验证奖励进行推理)

## 1.2. 作者
**Tinghui Zhu** (加州大学戴维斯分校), **Sheng Zhang** (微软研究院), **James Y. Huang** (南加州大学), **Selena Song** (加州大学圣克鲁兹分校), **Xiaofei Wen** (加州大学戴维斯分校), **Yuankai Li** (加州大学戴维斯分校), **Hoifung Poon** (微软研究院), **Muhao Chen** (加州大学戴维斯分校)。

## 1.3. 发表期刊/会议
该论文目前发布于 **arXiv** 预印本平台，属于计算机视觉与机器学习交叉领域的最新研究。

## 1.4. 发表年份
**2026年** (注：论文显示的发布时间为未来时间，此处按论文元数据记录)

## 1.5. 摘要
视频扩散模型在感知真实感和时间连贯性方面取得了快速进展，但它们主要针对“合理的生成”而非“可验证的推理”进行优化。这一局限性在生成的视频必须满足明确的空间、时间或逻辑约束的任务中尤为突出。受强化学习与可验证奖励在推理导向的语言模型中作用的启发，本文介绍了 **VideoRLVR**，这是一种利用基于规则的反馈优化视频扩散模型的实用方案。VideoRLVR 将视频推理表述为生成可验证的视觉轨迹，包含 **SDE-GRPO** 优化主干、**密集分解奖励** 以及用于高效训练的 <strong>Early-Step Focus（早期步骤聚焦）</strong> 策略。Early-Step Focus 策略将策略优化限制在早期去噪阶段，在保持性能的同时减少了约 40% 的训练延迟。我们在 Maze、FlowFree 和 Sokoban 这三个具有客观成功标准的程序生成领域上评估了 VideoRLVR。在这些任务中，VideoRLVR 一致地优于监督微调基线，密集分解奖励在低成功率设置中证明尤为重要。我们的 RL 优化模型在这些可验证推理基准和域外基准上也优于评估的专有和开源视频生成模型。这些结果表明，可验证 RL 可以推动视频模型超越感知模仿，转向更可靠的符合规则的视觉推理。

## 1.6. 原文链接
论文链接：https://arxiv.org/abs/2605.15458 (状态：预印本)

# 2. 整体概括

## 2.1. 研究背景与动机
当前的视频生成模型（如 Sora、Kling 等）主要追求视觉上的逼真度和动作的自然流畅性。然而，在许多需要逻辑推理的场景中（例如解迷宫、推箱子、规划路径），仅仅“看起来像”是不够的，生成的视频必须严格满足特定的规则和逻辑约束。

现有的训练范式（预训练 + 监督微调）存在一个核心缺陷：监督微调（SFT）虽然能让模型学会解法的视觉形式，但无法直接优化输出的正确性。模型可能会模仿解法的模式，却无法满足使其有效的底层规则。这类似于大语言模型（LLM）的发展历程，即从单纯的文本生成发展到通过强化学习（RL）优化逻辑正确性。

本文的切入点是借鉴 LLM 领域的 <strong>RLVR（Reinforcement Learning with Verifiable Rewards，可验证奖励强化学习）</strong> 思想，将其引入视频生成领域。核心动机是解决“感知合理性”与“客观正确性”之间的不匹配问题。

## 2.2. 核心贡献/主要发现
1.  **提出了 VideoRLVR 框架**：这是一个系统性的方案，用于使用可验证奖励优化视频扩散模型。它包含三个关键组件：SDE-GRPO 优化主干、Early-Step Focus 策略以及密集分解奖励函数。
2.  **实现了高效的视频 RL 训练**：提出了 Early-Step Focus 策略，通过将优化集中在去噪过程的早期阶段（决定粗略结构和长程规划的阶段），在不牺牲推理性能的情况下减少了约 40% 的训练时间。
3.  **验证了密集奖励的有效性**：在低成功率的复杂任务中，将稀疏的成功奖励分解为密集的结构组件奖励，对于提供有效的训练梯度至关重要。
4.  **实验结果显著**：在 Maze、FlowFree 和 Sokoban 任务上，VideoRLVR 一致地优于监督微调基线，甚至超越了 Sora 2、Kling V3 等专有模型。这证明了可验证 RL 能显著提升视频模型的逻辑正确性。

# 3. 预备知识与相关工作

## 3.1. 基础概念
为了理解本文，需要掌握以下核心概念：

*   **扩散模型与流匹配**：
    *   **扩散模型**：一种生成模型，通过逐步去除添加到数据中的噪声来生成样本。通常包含一个前向加噪过程和一个反向去噪过程。
    *   **流匹配**：一种较新的生成框架，旨在学习一个速度场，将噪声分布的样本连续变换为目标数据分布的样本。它通常使用常微分方程（ODE）求解器进行采样。本文使用的基线模型 Wan2.2 就是基于流匹配的。

*   **强化学习**：
    *   **策略**：智能体采取行动的规则，通常表示为概率分布。在本文中，视频生成模型被视为策略。
    *   **奖励**：环境反馈给智能体的标量信号，用于评价行为的好坏。本文中的奖励来源于规则验证器。
    *   **推演**：在强化学习中，指智能体根据当前策略与环境交互，产生一系列状态、动作和奖励的过程。在视频生成中，一次推演就是生成一个完整的视频轨迹。

*   **GRPO (Group Relative Policy Optimization)**：
    *   一种无需训练单独的评论家模型就能估计相对优势的强化学习算法。它通过在一个组内采样多个输出，并利用组内的奖励统计信息（如均值）来归一化奖励，从而计算优势。这种方法在可验证奖励设置中非常适用，因为它不需要估计价值函数，直接基于相对比较。

## 3.2. 前人工作
作者在文中提及了三类相关工作：

1.  **扩散和流匹配模型的强化学习**：此前的工作主要关注于对齐人类偏好、美学、文本渲染等感知目标。而本文关注的是基于客观任务规则的可验证视频推理。
2.  **视频生成模型中的推理**：近期研究开始探讨视频模型是否可以作为推理系统。虽然大规模视频模型显示出了一些推理能力，但标准生成目标无法可靠地产生符合规则的轨迹。
3.  **可验证强化学习与推理模型**：这是 LLM 领域的热点（如 DeepSeek-R1），通过数学验证、代码执行等客观信号来优化模型。本文将这一范式从文本输出扩展到了视觉轨迹。

## 3.3. 技术演进
视频生成技术经历了从简单的帧预测到大规模扩散模型的发展。训练目标也从简单的像素级重建（如 L1/L2 loss）演变为感知质量优化（如对抗损失、美学评分）。现在，技术正进一步向“逻辑一致性”和“任务完成度”演进。本文的工作正是这一技术脉络中的关键一步，标志着视频模型从“视觉合成器”向“视觉推理器”的转变。

## 3.4. 差异化分析
与现有的视频 RL 工作（如 DPOK、Diff-PO 等）相比，本文的核心区别在于**奖励的来源和性质**。现有工作多基于人类偏好或感知指标（如美学分数），而本文使用的是**硬性的、基于规则的逻辑验证**。此外，针对视频 RL 计算成本极高的问题，本文提出了独特的 Early-Step Focus 策略，这在之前的文本或图像 RL 中是不常见的。

# 4. 方法论

本章将深入解析 VideoRLVR 的技术细节。该方法将视频推理视为生成可验证的视觉轨迹，并通过强化学习进行优化。

## 4.1. 问题表述与 MDP 构建
首先，作者将视频生成过程建模为一个马尔可夫决策过程（MDP）。在这个 MDP 中，状态是去噪步骤 $k$ 时的噪声视频潜变量 $x_{t_k}$，动作是模型预测的速度向量 $\hat{v}_{\theta}$，它决定了下一个潜变量的更新。

**核心挑战**：标准的流匹配模型使用确定性的常微分方程（ODE）求解器。这意味着给定初始噪声，生成过程是确定性的。然而，强化学习（特别是策略梯度方法）需要策略具有随机性，以便计算似然比来进行梯度更新。确定性的 ODE 无法提供易于处理的随机转移密度 $\pi_{\theta}(x_{t_{k+1}} \mid x_{t_{k}}, c)$。

为了解决这个问题，VideoRLVR 引入了 <strong>SDE（随机微分方程）</strong> 形式，在确定性的去噪动力学中引入了随机噪声。

## 4.2. SDE-GRPO 优化主干
这是 VideoRLVR 的第一个核心组件，用于在流匹配模型上应用 GRPO 算法。

### 4.2.1. 随机去噪转移
作者将确定性的去噪过程转化为具有高斯对数概率的随机转移。对于离散化的去噪时间表 $\{t_k\}_{k=1}^K$，SDE 形式定义了如下的高斯转移：

$$
\pi_ {\theta} (x _ {t _ {k + 1}} \mid x _ {t _ {k}}, c) = \mathcal {N} \big (x _ {t _ {k + 1}}; \mu_ {\theta} (x _ {t _ {k}}, t _ {k}, c), \sigma _ {k} ^ {2} \mathbf {I} \big),\tag{1}
$$

**公式解析**：
*   $\pi_{\theta}$：策略（即模型）定义的概率分布，表示在给定当前状态 $x_{t_k}$ 和条件 $c$ 的情况下，转移到下一状态 $x_{t_{k+1}}$ 的概率。
*   $\mathcal{N}$：高斯分布（正态分布）。
*   $\mu_{\theta}(x_{t_k}, t_k, c)$：分布的均值，由模型预测的速度决定。这是模型“想要”去的地方。
*   $\sigma_{k}^2 \mathbf{I}$：分布的方差，$\mathbf{I}$ 是单位矩阵。这一项引入了随机性，使得转移不再是确定性的，从而允许计算对数概率。

    通过引入这个随机转移，我们就可以计算似然比并进行策略梯度更新了。

### 4.2.2. GRPO 目标函数
GRPO 算法不需要训练额外的 Critic 网络，而是通过组内采样的相对优势来更新策略。

对于每个条件，模型生成一组 $G$ 个采样视频。计算每个视频的验证器奖励，并在组内归一化得到优势 $A_i$。

对于每个样本 $i$ 和去噪步骤 $k$，我们计算维度归一化的对数比率：

$$
\log \rho_ {i, k} = \log \frac {\pi_ {\theta} (x _ {t _ {k + 1}} ^ {(i)} \mid x _ {t _ {k}} ^ {(i)} , c _ {i})}{\pi _ {\mathrm{old}} (x _ {t _ {k + 1}} ^ {(i)} \mid x _ {t _ {k}} ^ {(i)} , c _ {i})} = - \frac {1}{2 \sigma _ {k} ^ {2}} \cdot \frac {1}{D} \sum_ {d = 1} ^ {D} \left[ \left(x _ {t _ {k + 1}} ^ {(i)} - \mu_ {\theta} ^ {(i, k)}\right) _ {d} ^ {2} - \left(x _ {t _ {k + 1}} ^ {(i)} - \mu_ {\mathrm{old}} ^ {(i, k)}\right) _ {d} ^ {2} \right],\tag{2}
$$

**公式解析**：
*   $\rho_{i, k}$：重要性采样比率，衡量新策略 $\pi_{\theta}$ 与旧策略 $\pi_{\mathrm{old}}$ 在该转移上的概率变化。
*   $\mu_{\theta}^{(i,k)}$：新策略预测的均值。
*   $\mu_{\mathrm{old}}^{(i,k)}$：旧策略（参考策略）预测的均值。
*   $D$：潜变量的维度数量。这里除以 $D$ 是为了进行维度归一化，防止数值过大。
*   这个公式本质上是利用高斯分布的性质，将概率的比率转化为了预测均值与实际采样点之间距离的平方差。

    接下来，使用 PPO（Proximal Policy Optimization）风格的裁剪机制来计算策略损失：

$$
\mathcal {L} _ {\text { policy }} = - \mathbb {E} _ {i, k} \left[ \min \left(\rho_ {i, k} A _ {i}, \operatorname{clip} (\rho_ {i, k}, 1 - \varepsilon , 1 + \varepsilon) A _ {i}\right) \right].\tag{3}
$$

**公式解析**：
*   这是标准的 PPO 损失函数。$\min$ 操作用于限制策略更新的幅度，防止新策略偏离旧策略过远而导致训练不稳定。
*   $\operatorname{clip}(\cdot, 1-\varepsilon, 1+\varepsilon)$ 将比率 $\rho$ 裁剪在 $[1-\varepsilon, 1+\varepsilon]$ 范围内。
*   $A_i$ 是优势函数，表示该动作比平均动作好多少。

    此外，为了防止模型在追求高奖励的同时破坏原有的生成质量（即“模式崩塌”或生成怪异图像），作者加入了对参考模型的 KL 散度正则化：

$$
\mathcal {L} _ {\mathrm{KL}} = \mathbb {E} _ {k} \left[ \frac {1}{D} \frac {\| \mu_ {\theta} - \mu_ {\mathrm{ref}} \| _ {2} ^ {2}}{2 \sigma_ {k} ^ {2}} \right].\tag{4}
$$

**公式解析**：
*   $\mu_{\mathrm{ref}}$：参考模型（通常是 SFT 后的模型）预测的均值。
*   这个损失项鼓励新策略的预测均值 $\mu_{\theta}$ 不要偏离参考模型的预测均值 $\mu_{\mathrm{ref}}$ 太远。

    最终的目标函数是两者的加权和：
$$
L_{VideoRLVR} = L_{policy} + \beta L_{KL}
$$
其中 $\beta$ 控制正则化的强度。

## 4.3. Early-Step Focus 策略
这是 VideoRLVR 的第二个核心组件，旨在解决视频 RL 计算成本过高的问题。

**直觉**：在扩散/流匹配模型的去噪过程中，不同阶段负责不同内容。
*   **早期高噪声步骤**：主要决定粗略的布局、物体的位置和长程结构。
*   **后期低噪声步骤**：主要细化局部外观、纹理和细节。

    对于“推理”任务（如走迷宫），关键在于结构是否正确（路是否连通），而纹理细节相对次要。因此，作者提出 **Early-Step Focus**，在 RL 优化时，只对前 $L$ 个去噪步骤进行随机扰动、对数概率计算和梯度回传，而保留后续步骤的生成先验。

修改后的策略损失如下：

$$
\mathcal {L} _ {\mathrm{ESF}} = - \mathbb {E} _ {i, k \leq L} \left[ \min \left(\rho_ {i, k} A _ {i}, \operatorname{clip} (\rho_ {i, k}, 1 - \varepsilon , 1 + \varepsilon) A _ {i}\right) \right] + \beta \mathcal {L} _ {\mathrm{KL}} ^ {k \leq L}.\tag{5}
$$

**公式解析**：
*   注意求和符号的变化：$\mathbb{E}_{i, k \leq L}$。这意味着期望和梯度计算只针对 $k \leq L$ 的步骤进行。
*   在实验中，总步骤 $K=20$，早期步骤 $L=10$。这节省了约 40% 的训练时间，同时保持了推理性能。

    下图（原文 Figure 1）展示了 VideoRLVR 在视频推理模型训练范式中的位置，强调了其作为连接感知生成与逻辑推理的桥梁作用。

    ![Figure 1: Evolution towards verifiable video reasoning. Top: Comparison between perception-focused generation and reasoning-intensive tasks. Bottom: We introduce VideoRLVR, the missing puzzle in the training paradigm for video reasoning models.](images/1.jpg)
    *该图像是示意图，展示了视频生成与视频推理任务之间的对比。上半部分列出了传统视频生成的特点，如视觉真实感、时间一致性和可信运动；下半部分介绍了训练模式，强调了增强学习与可验证奖励（RLVR）的重要性，指出其在视频推理模型中的缺失环节。*

## 4.4. 可验证奖励的设计与获取
这是 VideoRLVR 的第三个核心组件。在复杂的推理任务中，获得完全成功的样本非常困难，导致奖励信号极其稀疏。为了解决这个问题，作者设计了**密集分解奖励**。

### 4.4.1. 任务感知奖励函数
为了支持多任务联合训练，设计了一个分发器，根据输入 $c$ 识别任务类型 $\mathcal{T}(c)$，并调用相应的奖励函数：

$$
R (\mathbf {V}, c) = R _ {\mathcal {T} (c)} (\mathbf {V}, c).\tag{6}
$$

### 4.4.2. 密集奖励公式
作者将全局目标分解为可测量的基于规则的组件：

*   <strong>Maze (迷宫)</strong>：
    $$R_{\text{maze}} = R_{\text{conn}} \cdot R_{\text{wall}}$$
    *   $R_{\text{conn}}$：测量起点到终点的路径连通性。
    *   $R_{\text{wall}}$：惩罚穿墙行为。
    *   这里使用**乘法**形式，因为它能产生更尖锐的奖励分离，只有同时满足连通性和不穿墙的轨迹才能获得高分。

*   <strong>FlowFree (连线游戏)</strong>：
    $$R_{\text{ff}} = \lambda_{\text{valid}} R_{\text{valid}} + \lambda_{\text{pres}} R_{\text{pres}} + \lambda_{\text{conn}} R_{\text{conn}} + \lambda_{\text{fill}} R_{\text{fill}}$$
    *   $R_{\text{valid}}$：端点到端点的路径有效性。
    *   $R_{\text{pres}}$：给定端点的保留情况。
    *   $R_{\text{conn}}$：4连通颜色区域。
    *   $R_{\text{fill}}$：网格覆盖率。
    *   使用**加法**形式，并设置权重 $\lambda$ 来平衡各组件的重要性。

*   <strong>Sokoban (推箱子)</strong>：
    $$R_{\mathrm{sok}} = \lambda_{\mathrm{state}} R_{\mathrm{state}} + \lambda_{\mathrm{proc}} R_{\mathrm{proc}}$$
    *   $R_{\mathrm{state}}$：箱子放置在目标位置上的情况。
    *   $R_{\mathrm{proc}}$：符合推箱子移动规则的有效转移比例。

        通过这种分解，即使在模型无法完全解开谜题时，也能根据部分完成情况（如“箱子推到了正确位置但还没对齐”）给予反馈，从而引导学习。

# 5. 实验设置

## 5.1. 数据集
实验在一个包含三个程序生成推理领域的多任务套件上进行：

1.  <strong>Maze (迷宫)</strong>：生成 $7 \times 7$ 到 $21 \times 21$ 的网格。任务是从起点走到终点。
2.  <strong>FlowFree (连线游戏)</strong>：生成 $5 \times 5$ 到 $8 \times 8$ 的网格。任务是用不同颜色连接相同的端点，且路径不能交叉。
3.  <strong>Sokoban (推箱子)</strong>：生成 $6 \times 6$ 到 $10 \times 10$ 的网格，包含 1-3 个箱子。任务是将箱子推到目标位置。

    每个样本包含输入图像、任务指令和 81 帧的真实标注数据视频。训练集共 30,000 个样本（每任务 10,000 个），测试集 3,000 个样本。为了防止过拟合，数据集中应用了多样的颜色主题。

## 5.2. 评估指标
论文使用了两个互补的指标族：

1.  **轨迹对齐指标**：包括 Precision (精确率), Recall (召回率), F1。这些指标衡量生成结果与参考解在像素、单元格或动作级别的对齐程度。
2.  **符号成功率**：验证生成的视频是否满足底层的任务规则（如是否真的连通、是否穿墙）。

    以下是这些指标的数学定义：

*   **精确率**:
    $$
    \text{Precision} = \frac{TP}{TP + FP}
    $$
    *   `TP` (True Positive): 正确预测的正例数（如正确的路径像素）。
    *   `FP` (False Positive): 错误预测的正例数（如错误的路径像素）。

*   **召回率**:
    $$
    \text{Recall} = \frac{TP}{TP + FN}
    $$
    *   `FN` (False Negative): 未被预测出的正例数。

*   **F1 分数**:
    $$
    F1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}
    $$
    *   精确率和召回率的调和平均数，用于综合评价。

*   **成功率**:
    $$
    \text{Success Rate} = \frac{\text{Number of Successful Videos}}{\text{Total Number of Videos}}
    $$
    *   基于规则验证器的二元判断结果。

## 5.3. 对比基线
论文将 VideoRLVR 与以下模型进行了比较：
*   **专有模型**：Sora 2, Kling V3, Veo 3.1。
*   **开源模型**：CogVideoX1.5, HunyuanVideo, Wan2.2-TI2V-5B。
*   **SFT 模型**：Wan-R1, VBVR-Wan2.2, 以及作者自己训练的 SFT Epoch 5/10 基线。

# 6. 实验结果与分析

## 6.1. 核心结果分析
以下是原文 Table 1 的结果，展示了 VideoRLVR 在三个任务上的表现：

以下是原文 [Table 1] 的结果：

<table>
<thead>
<tr>
<th rowspan="2">Model</th>
<th colspan="4">Maze</th>
<th colspan="4">FlowFree</th>
<th colspan="4">Sokoban</th>
</tr>
<tr>
<th>Prec</th>
<th>Rec</th>
<th>F1</th>
<th>SR</th>
<th>Prec</th>
<th>Rec</th>
<th>F1</th>
<th>SR</th>
<th>Prec</th>
<th>Rec</th>
<th>F1</th>
<th>SR</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="13"><strong>Proprietary Models</strong></td>
</tr>
<tr>
<td>Sora 2</td>
<td>15.8</td>
<td>17.2</td>
<td>16.5</td>
<td>3.1</td>
<td>10.8</td>
<td>5.1</td>
<td>5.8</td>
<td>0.0</td>
<td>8.5</td>
<td>4.8</td>
<td>5.4</td>
<td>0.0</td>
</tr>
<tr>
<td>Kling V3</td>
<td>24.8</td>
<td>15.7</td>
<td>19.2</td>
<td>23.5</td>
<td>18.8</td>
<td>2.7</td>
<td>4.7</td>
<td>0.0</td>
<td>5.7</td>
<td>2.7</td>
<td>3.7</td>
<td>0.0</td>
</tr>
<tr>
<td>Veo 3.1</td>
<td>22.8</td>
<td>18.1</td>
<td>20.2</td>
<td>26.0</td>
<td>23.9</td>
<td>4.7</td>
<td>7.5</td>
<td> <u>4.0</u> </td>
<td>22.2</td>
<td>6.0</td>
<td>9.4</td>
<td>0.0</td>
</tr>
<tr>
<td colspan="13"><strong>Open-Source Models</strong></td>
</tr>
<tr>
<td>CogVideoX1.5</td>
<td>13.3</td>
<td>10.8</td>
<td>11.9</td>
<td>0.0</td>
<td>18.7</td>
<td>2.2</td>
<td>3.9</td>
<td>0.0</td>
<td>3.2</td>
<td>0.3</td>
<td>0.5</td>
<td>0.0</td>
</tr>
<tr>
<td>HunyuanVideo</td>
<td>17.3</td>
<td>11.4</td>
<td>13.8</td>
<td>2.2</td>
<td>12.5</td>
<td>2.9</td>
<td>4.8</td>
<td>0.0</td>
<td>8.2</td>
<td>2.7</td>
<td>3.2</td>
<td>0.0</td>
</tr>
<tr>
<td>Wan2.2-TI2V-5B</td>
<td>18.3</td>
<td>12.2</td>
<td>14.6</td>
<td>0.0</td>
<td>17.4</td>
<td>2.0</td>
<td>3.4</td>
<td>0.0</td>
<td>4.1</td>
<td>0.7</td>
<td>1.0</td>
<td>0.0</td>
</tr>
<tr>
<td colspan="13"><strong>SFT Models</strong></td>
</tr>
<tr>
<td>Wan-R1</td>
<td>20.9</td>
<td>65.6</td>
<td>31.7</td>
<td>31.9</td>
<td>20.9</td>
<td>3.6</td>
<td>6.1</td>
<td>0.0</td>
<td>7.7</td>
<td>2.1</td>
<td>3.3</td>
<td>0.0</td>
</tr>
<tr>
<td>VBVR-Wan2.2</td>
<td>62.7</td>
<td>77.8</td>
<td>69.4</td>
<td>60.8</td>
<td>17.9</td>
<td>5.6</td>
<td>8.5</td>
<td>1.7</td>
<td>16.2</td>
<td>1.7</td>
<td>3.1</td>
<td>0.0</td>
</tr>
<tr>
<td>SFT Epoch 5</td>
<td>80.2</td>
<td>83.0</td>
<td>81.6</td>
<td>66.1</td>
<td>42.8</td>
<td>42.2</td>
<td>42.4</td>
<td>2.4</td>
<td>33.6</td>
<td>11.9</td>
<td>17.6</td>
<td> <u>2.9</u> </td>
</tr>
<tr>
<td>SFT Epoch 10</td>
<td>80.4</td>
<td>85.1</td>
<td>82.7</td>
<td> <u>69.0</u> </td>
<td>43.1</td>
<td>42.5</td>
<td>42.8</td>
<td>2.5</td>
<td>32.8</td>
<td>11.6</td>
<td>17.1</td>
<td>2.7</td>
</tr>
<tr>
<td colspan="13"><strong>RL Model</strong></td>
</tr>
<tr>
<td>VideoRLVR</td>
<td>82.1</td>
<td>86.9</td>
<td>84.4</td>
<td> <u>72.2</u> </td>
<td>44.3</td>
<td>43.8</td>
<td>44.0</td>
<td> <u>7.9</u> </td>
<td>34.0</td>
<td>12.5</td>
<td>29.4</td>
<td> <u>6.1</u> </td>
</tr>
</tbody>
</table>

**分析**：
*   **RLVR 优于 SFT**：与初始化 RL 训练的 SFT Epoch 5 相比，VideoRLVR 在 Maze、FlowFree 和 Sokoban 上的成功率分别提升了 6.1%、5.5% 和 3.2%。
*   **RLVR 优于更强的 SFT**：与训练更久的 SFT Epoch 10 相比，VideoRLVR 在 Maze 上仍有 3.2% 的优势，在 FlowFree 上优势更明显（5.4%）。这表明可验证奖励提供了超越单纯模仿的优化信号。
*   **优于专有模型**：VideoRLVR 在所有任务上的成功率均显著高于 Sora 2、Kling V3 和 Veo 3.1，证明了开源模型通过特定优化可以在特定任务上超越通用的大模型。

    下图（原文 Figure 2）展示了在 Maze 任务中，随着迷宫网格大小的增加，VideoRLVR 相比 SFT 具有更好的鲁棒性。

    ![Figure 2: Success rate of different grid size for maze. n represents the number of samples falling into this range](images/2.jpg)
    *该图像是图表，展示了不同迷宫网格大小下的成功率。横轴表示网格大小（H × W 单元），纵轴为成功率，包含三条曲线，分别代表 SFT Epoch 5、SFT Epoch 10 和 SDE-GRPO 的结果。*

## 6.2. 消融实验/参数分析

### 6.2.1. 组大小 的影响
GRPO 的组大小 $G$ 影响优势估计的稳定性。
*   **结果**：较小的组大小（如 $G \leq 4$）提供的优势估计噪声大且可能有偏，导致训练波动。增加到 $G=16$ 提供了更稳定的比较集，提高了训练稳定性。但进一步增大 $G$ 会带来线性增长的推演时间和显存开销。因此，作者选择了 $G=16$ 作为权衡。

    下图（原文 Figure 3）展示了不同组大小下的成功率变化。

    ![Figure 3: Scaling results with group size.](images/3.jpg)
    *该图像是图表，展示了不同组大小下在 Maze、FlowFree 和 Sokoban 三个任务中的成功率变化。随着组大小的增加，Maze 的成功率显著高于其他两个任务，在组大小为 5 时达到最高。图中标注了 SFT epoch 5 的位置，使用虚线区分不同任务的表现。*

### 6.2.2. Early-Step Focus 的有效性
作者对比了在整个去噪轨迹（$L=20$）上计算梯度与仅在前 10 步（$L=10$）上计算梯度的效果。

以下是原文 [Table 4] 的结果：

<table>
<thead>
<tr>
<th>Gradient Steps</th>
<th>F1</th>
<th>SR</th>
<th>Time / step</th>
</tr>
</thead>
<tbody>
<tr>
<td>20 (Full)</td>
<td>84.6</td>
<td>72.3</td>
<td>156 s</td>
</tr>
<tr>
<td>10 (Early 10 steps)</td>
<td>84.4</td>
<td>72.2</td>
<td>93.5 s</td>
</tr>
</tbody>
</table>

**分析**：限制梯度步骤到前 10 步，F1 和 SR 几乎保持不变，但每步训练时间从 156 秒大幅降低到 93.5 秒。这证实了早期去噪步骤包含了大部分与奖励相关的结构信号。

### 6.2.3. KL 约束的作用
KL 散度约束对于防止“奖励黑客”至关重要。如果没有 KL 惩罚（$\beta=0$），模型可能会生成视觉上不合理但能欺骗验证器的模式（例如在迷宫中填满所有路径以确保连通）。

下图（原文 Figure 5）展示了一个缺乏 KL 正则化时的奖励黑客案例：模型保留了墙约束，并饱和了所有路径以连接两个端点，从而实现了最大奖励，但生成的图像是错误的。

![Figure 5: Qualitative example of reward hacking in the absence of KL-divergence regularization. It preserves the wall constraint, and saturates all paths to connect two endpoints, thereby achieving a maximal reward.](images/5.jpg)
*该图像是图表，展示了在缺乏KL散度正则化的情况下的奖励黑客现象。图中保留了墙约束，并饱和了所有路径以连接两个端点，从而实现最大化奖励。*

### 6.2.4. 密集奖励 vs. 稀疏奖励
作者对比了仅使用二元成功奖励（Sparse）与使用密集分解奖励的效果。

以下是原文 [Table 5] 的结果：

<table>
<thead>
<tr>
<th>Steps</th>
<th>0</th>
<th>200</th>
<th>400</th>
<th>600</th>
<th>800</th>
<th>1000</th>
</tr>
</thead>
<tbody>
<tr>
<td>Maze</td>
<td>66.1</td>
<td>67.2</td>
<td>68.9</td>
<td>70.1</td>
<td>71.5</td>
<td>72.9</td>
</tr>
<tr>
<td>FlowFree</td>
<td>2.4</td>
<td>2.3</td>
<td>2.5</td>
<td>2.4</td>
<td>2.6</td>
<td>2.5</td>
</tr>
</tbody>
</table>

**分析**：
*   在 Maze 任务中，由于基线模型已有不错的成功率，稀疏奖励仍能提供有效梯度。
*   但在 FlowFree 等高难度任务中，初始成功率接近 0，稀疏奖励几乎无法提供有效信号（梯度极度稀疏）。密集分解奖励通过提供部分结构的反馈，解决了这个“冷启动”问题。

## 6.3. 定性分析
下图（原文的后图 4）展示了在 Maze、FlowFree 和 Sokoban 三个领域的定性案例。对比 SFT 基线和 VideoRLVR 模型，可以看出 VideoRLVR 生成的视频更符合符号约束（如连通的路径、一致的网格解、有效的物体转移），同时保持了整体视觉结构。

![Figure 4: Qualitative case study across three reasoning domains. We compare generations from the SFT baseline (Epoch 5) and the VideoRLVR model.](images/4.jpg)
*该图像是图表，展示了在三个推理领域（Maze、FlowFree 和 Sokoban）中，初始、SFT 基线（Epoch 5）和 VideoRLVR 模型的生成对比。通过这些示例，可以观察到 VideoRLVR 模型在合理性和规则一致性方面的改进。*

# 7. 总结与思考

## 7.1. 结论总结
本文研究了用于视频推理的可验证奖励强化学习，并介绍了 VideoRLVR 这一实用方案。通过结合基于规则的数据生成、SDE-GRPO 优化主干、密集分解奖励和 Early-Step Focus，VideoRLVR 弥合解决了感知视频合成与任务级逻辑正确性之间的差距。实验表明，监督微调提供了重要的视觉和结构先验，但在仅通过模仿进行优化的情况下，在较难的推理任务上可能会遇到瓶颈或性能下降。相比之下，可验证 RL 提高了 Maze、FlowFree 和 Sokoban 的成功率，密集分解奖励在低成功率域中特别有用。

## 7.2. 局限性与未来工作
*   **计算成本**：尽管引入了 Early-Step Focus，视频 RL 的计算成本仍然远高于文本 RL 或图像 RL。这限制了其在大规模数据上的应用。
*   **任务范围**：目前的评估主要集中在具有明确规则的 2D 谜题和游戏上。在更复杂的 3D 物理推理或现实世界任务（如机器人操作）中的泛化能力有待进一步验证。
*   **奖励设计**：密集奖励的设计需要针对每个任务进行人工工程，如何自动化或学习这些奖励函数是一个潜在方向。

## 7.3. 个人启发与批判
*   **范式迁移的成功**：本文最令人印象深刻的地方在于成功地将 LLM 领域成熟的 RLVR 范式迁移到了视频生成领域。这证明了“推理”不仅仅是语言模型的特权，视觉模型同样可以通过外部反馈进行逻辑优化。
*   **对“理解”的重新定义**：过去我们认为视频模型只要“画得像”就是理解了世界。本文通过严格的规则验证告诉我们，真正的理解需要符合底层的因果和逻辑约束。这为评估视频模型提供了一个新的、更严格的标准。
*   **Early-Step Focus 的普适性**：这个策略非常巧妙，利用了生成模型的固有特性（早期步骤决定结构）。这不仅适用于视频推理，可能也适用于其他需要保持生成质量同时优化特定属性的生成任务。
*   **潜在风险**：过度依赖验证器可能会导致模型“过拟合”到验证器的规则上，而忽略了视觉数据中其他未由验证器约束的真实世界特征。因此，KL 正则化等保持模型多样性的手段至关重要。