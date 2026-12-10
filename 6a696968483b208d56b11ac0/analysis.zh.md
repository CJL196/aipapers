# 1. 论文基本信息

## 1.1. 标题
Manifold-Aware Exploration for Reinforcement Learning in Video Generation（视频生成中强化学习的流形感知探索）

## 1.2. 作者
Mingzhe Zheng, Weijie Kong, Yue Wu, Dengyang Jiang, Yue Ma, Xuanhua He, Bin Lin, Kaixiong Gong, Zhao Zhong, Liefeng Bo, Qifeng Chen, Harry Yang。作者来自多个机构，包括香港科技大学（广州）、腾讯ARC实验室等。

## 1.3. 发表期刊/会议
论文当前状态为预印本，发布于 arXiv.org。尚未在具体的期刊或会议正式发表。

## 1.4. 发表年份
2026年（预印本发布时间为2026-03-23）

## 1.5. 摘要
本文针对视频生成中组相对策略优化（GRPO）方法可靠性不足的问题展开研究。现有的GRPO方法（如FlowGRPO）不如其在语言模型和图像领域的对应方法稳定。其根源在于视频生成具有复杂的解空间，且用于探索的常微分方程（ODE）到随机微分方程（SDE）转换会引入过量噪声，这降低了推演（rollout）质量并使奖励估计不可靠，从而破坏了后训练对齐的稳定性。作者将预训练模型视为定义了一个有效的视频数据流形，并将核心问题表述为将探索约束在该流形附近，以确保推演质量并保持奖励估计的可靠性。本文提出了SAGE-GRPO（Stable Alignment via Exploration，通过探索实现稳定对齐），该方法在微观和宏观两个层面应用约束。在微观层面，作者推导出了一个带有对数曲率修正的精确流形感知SDE，并引入了一个梯度范数均衡器来稳定跨时间步的采样和更新。在宏观层面，作者使用一个带有周期性移动锚点和步长约束的双重信任区域，使得信任区域跟踪更接近流形的检查点，并限制长程漂移。在HunyuanVideo1.5上使用原始VideoAlign作为奖励模型评估SAGE-GRPO，观察到在VQ（视频质量）、MQ（运动质量）、TA（文本对齐）和视觉指标（CLIPScore， PickScore）上相比先前方法有一致的增益，证明了在奖励最大化和整体视频质量方面的优越性能。

## 1.6. 原文链接
论文官方来源为 arXiv 预印本服务器。原文链接：https://arxiv.org/abs/2603.21872， PDF链接：https://arxiv.org/pdf/2603.21872。发布状态为预印本。

# 2. 整体概括

## 2.1. 研究背景与动机
### 2.1.1. 核心问题
论文试图解决的核心问题是：如何将强化学习（RL），特别是组相对策略优化（GRPO），稳定可靠地应用于视频生成模型的后期对齐（Post-training Alignment）阶段。当前的视频生成GRPO方法（如FlowGRPO、DanceGRPO）远不如其在语言模型和图像生成领域那样可靠和稳定。

### 2.1.2. 重要性与挑战
视频生成是一个极具挑战性的领域，其解空间大且结构复杂。在GRPO训练中，为了使策略能够通过多样化的样本进行探索，必须将确定性的ODE采样器转换为随机的SDE采样器。然而，现有的视频GRPO基线方法（如DanceGRPO和FlowGRPO）在推导SDE噪声标准差时，依赖于欧拉风格离散化和一阶近似。这种一阶截断误差会在采样过程中注入过量噪声能量（如图1左侧所示），这在高噪声步骤会降低推演质量，并使奖励评估变得不可靠，进而破坏了后期对齐的稳定性。这是一个关键的“稳定性-可塑性困境”：需要足够的探索（可塑性）来优化策略，但探索又必须受控（稳定性）以避免偏离有效数据流形。

### 2.1.3. 切入点与创新思路
论文的切入点是**几何视角**。作者将预训练的视频生成模型视为定义了一个有效的、高质量的视频数据流形（Data Manifold, $M \subset \mathbb{R}^D$）。GRPO的任务是在保持轨迹始终位于该流形附近的同时，更新模型参数以最大化奖励。因此，核心问题被形式化为**将探索约束在数据流形的邻近范围内**。论文的创新思路是提出一个<strong>流形感知的探索框架（SAGE-GRPO）</strong>，该框架在微观和宏观两个层次上组织探索，确保每一个探索步骤都有效且在流形附近。

## 2.2. 核心贡献/主要发现
### 2.2.1. 主要贡献
1.  **问题形式化：** 将视频生成中的GRPO问题形式化为一个流形约束的探索问题，并展示了现有方法中使用的ODE到SDE转换如何在高噪声步骤中注入过量噪声，从而降低推演质量并使奖励导向的更新不可靠。
2.  **微观层面约束：** 提出了精确流形感知SDE和梯度范数均衡器。精确SDE通过积分扩散系数并添加对数修正项来计算噪声方差，使得采样噪声更贴近流形；梯度均衡器则通过归一化平衡了不同时间步的优化压力。
3.  **宏观层面约束：** 提出了带有移动锚点和步长约束的双重信任区域优化。该机制结合了位置控制和速度控制，使得信任区域能够跟踪更接近流形的检查点，并防止长程漂移，从而在保持可塑性的同时确保稳定性。

### 2.2.2. 关键结论
通过在HunyuanVideo1.5上使用VideoAlign奖励模型进行实验，SAGE-GRPO在整体奖励、视觉质量（VQ）、运动质量（MQ）、文本对齐（TA）以及通用视觉指标（CLIPScore， PickScore）上，相比DanceGRPO、FlowGRPO和CPS等强基线方法，取得了一致的性能提升。广泛的消融实验证实了微观层面设计（精确流形感知SDE和时间梯度均衡）和宏观层面双重信任区域目标的必要性，它们共同减少了稳定性与可塑性之间的差距。

# 3. 预备知识与相关工作

## 3.1. 基础概念
### 3.1.1. 流匹配与整流流
<strong>流匹配（Flow Matching）</strong> 是一种生成模型，它将生成过程建模为沿着一个概率路径 $p_t(\mathbf{x})$ 通过常微分方程（ODE）进行传输。核心方程是：
$$
\frac{d\mathbf{x}_t}{dt} = \mathbf{v}_\theta(\mathbf{x}_t, t)
$$
其中，$\mathbf{v}_\theta$ 是一个神经网络预测的速度场，$\mathbf{x}_t$ 是时间 $t$ 时的数据状态。

<strong>整流流（Rectified Flow）</strong> 是流匹配的一种具体实现，它使用线性插值路径。其路径定义为：
$$
\mathbf{x}_t = (1 - \sigma_t)\mathbf{x}_0 + \sigma_t \mathbf{z}_1
$$
其中，$\mathbf{x}_0$ 是目标数据（如视频），$\mathbf{z}_1$ 是纯噪声（如高斯噪声），$\sigma_t$ 是一个随时间 $t$ 从 0（数据）到 1（噪声）变化的噪声调度。由此可推导出速度场：
$$
\mathbf{v}_\theta(\mathbf{x}_t, t) = \frac{d\mathbf{x}_t}{dt} = -\frac{d\sigma_t}{dt}(\mathbf{x}_0 - \mathbf{z}_1) = \frac{1}{1 - \sigma_t}(\mathbf{x}_t - \mathbf{x}_0)
$$
这个公式告诉我们，网络预测的速度场 $\mathbf{v}_\theta$ 本质上是在预测如何将当前噪声状态 $\mathbf{x}_t$ 拉回到目标数据 $\mathbf{x}_0$。

### 3.1.2. 组相对策略优化 (GRPO)
<strong>GRPO（Group Relative Policy Optimization）</strong> 是一种直接对齐生成模型与奖励信号的强化学习方法。其核心思想是：对于一个给定的提示词 $c$，采样一组（$G$个）推演（rollouts，即生成的样本），然后使用组内归一化的优势来优化扩散策略 $\pi_\theta$。其损失函数形式为：
$$
\mathcal{L}_{GRPO}(\theta) = -\frac{1}{G} \sum_{i=1}^{G} A_i \cdot \sum_{t=1}^{T} \log \pi_\theta(\mathbf{x}_{t-1}^{(i)} | \mathbf{x}_t^{(i)}, \mathbf{c})
$$
其中，$T$ 是扩散步数，$A_i$ 是第 $i$ 个推演的**优势函数**，衡量其表现相对于组内平均水平的好坏。通常，$A_i$ 计算方式为：
$$
A_i = \frac{r_i - \mu_R}{\sigma_R + \epsilon}
$$
其中，$r_i$ 是第 $i$ 个推演的奖励，$\mu_R$ 和 $\sigma_R$ 分别是组内奖励的均值和标准差。

### 3.1.3. ODE到SDE转换与推演 (Rollout)
为了在GRPO中进行**探索**，需要将确定性的ODE采样器（用于生成确定性样本）转换为随机性的SDE采样器（用于生成多样化的样本）。这个过程称为 **ODE-to-SDE转换**。**推演** 指的是在强化学习或优化过程中，智能体（在这里是生成模型）根据当前策略 $\pi_\theta$ 生成一个完整的样本（在这里是一段视频）的完整轨迹或过程。

### 3.1.4. 数据流形 (Data Manifold)
**数据流形** 是一个高维空间中的低维子空间，由真实或高质量的数据样本组成。对于视频生成而言，预训练模型已经学习到了一个分布，其生成的样本（视频）可以被视为位于一个高维空间（像素空间或潜在空间）中的复杂曲面（流形）上。在这个流形之外的点通常对应于不真实、质量差或时间上不连贯的视频。

## 3.2. 前人工作
### 3.2.1. 强化学习用于扩散与流匹配模型
早期的方法如 **DDPO** 和 **DPOK** 将去噪过程视为马尔可夫决策过程，以启用策略梯度估计。受语言模型中GRPO的启发，**FlowGRPO** 和 **DanceGRPO** 通过ODE-to-SDE转换将GRPO适配到视觉生成领域。然而，这些现有方法依赖于一阶噪声近似，可能将探索驱动偏离数据流形，并且忽略了跨时间步固有的梯度不平衡问题。

### 3.2.2. 视频生成的偏好对齐
对齐视频生成模型与人类偏好是一个活跃的研究领域。研究人员开发了视频奖励模型（如VideoAlign）和对齐算法。**DanceGRPO** 将基于图像的RL扩展到视频。**Self-paced GRPO** 提出了课程学习，动态调整奖励权重。然而，当前的对齐框架面临稳定性-可塑性困境：严格的约束（如固定KL锚定到初始化）限制了可塑性，而宽松的约束则触发奖励黑客或灾难性遗忘。与依赖启发式调度或静态锚点的方法不同，本文的工作集成了流形感知动力学与双重信任区域来解决这一张力。

## 3.3. 技术演进
该领域的技术从早期的扩散模型强化学习（DDPO）发展到基于流匹配的GRPO方法（FlowGRPO, DanceGRPO）。这些方法主要通过修改采样过程（ODE变SDE）来引入随机性以进行探索。然而，探索过程本身的质量和稳定性问题日益凸显。本文的工作处于这一脉络的最新阶段，其焦点从“如何引入探索”转向了“如何进行高质量、稳定的流形感知探索”，并引入了宏观策略层面的约束（双重信任区域）来管理长期训练动态。

## 3.4. 差异化分析
本文方法与先前工作的核心区别和创新点在于：
1.  **几何视角与流形约束：** 明确提出将预训练模型定义的视频流形作为探索的约束边界，而非简单地在噪声空间中探索。
2.  **微观层面的精确噪声建模：** 推导了精确的流形感知SDE，通过积分和对数修正项来计算噪声方差，而非使用一阶近似，从而减少了过量噪声的注入。
3.  **微观层面的梯度平衡：** 引入了梯度范数均衡器，解决扩散过程中不同时间步梯度范数量级差异巨大（高噪声时消失，低噪声时爆炸）的问题，使各时间步对优化的贡献更均衡。
4.  **宏观层面的双重信任区域：** 提出了结合周期性移动锚点（位置控制）和步长约束（速度控制）的双重信任区域，在防止策略漂离流形的同时，保留了模型长期改进（可塑性）的能力，这是一种新的策略空间控制机制。

# 4. 方法论

## 4.1. 方法原理
SAGE-GRPO（Stable Alignment via Exploration）的核心思想是围绕数据流形设计一个统一的探索策略。其背后的理论直觉是：预训练的视频生成模型定义了一个有效的数据流形 $M$。GRPO的目标是最大化奖励，但更新必须保证生成的轨迹始终位于 $M$ 的邻近范围内，这样推演才能保持高质量，奖励评估才能可靠。SAGE-GRPO通过微观和宏观两个层次来实现这一点：
*   **微观层次：** 精确控制单步采样中的噪声注入，使其更贴近流形轨迹，并平衡不同时间步的优化力度。
*   **宏观层次：** 在策略参数空间上，通过约束策略的累积位移和单步更新大小，防止策略在长期训练中漂离流形。

## 4.2. 核心方法详解 (逐层深入)

### 4.2.1. 微观层次探索：精确SDE与梯度均衡

首先，为了使GRPO能够进行随机探索，我们需要将确定性的整流流ODE转换为一个保持边缘概率分布的SDE。关键挑战在于计算离散SDE离散化过程中正确的噪声标准差 $\Sigma_t^{1/2}$。

对于一个边缘保持的SDE，其扩散系数设为 $\varepsilon_t = \eta \sqrt{\sigma_t/(1 - \sigma_t)}$。我们需要在区间 $[\sigma_{t+1}, \sigma_{t}]$ 上对方差进行积分：
$$
\Sigma_t = \int_{\sigma_{t+1}}^{\sigma_{t}} \varepsilon_s^2 \mathrm{d}s
$$
将 $\varepsilon_s$ 的表达式代入并积分：
$$
\Sigma_t = \int_{\sigma_{t+1}}^{\sigma_{t}} \eta^2 \frac{\sigma_s}{1 - \sigma_s} \mathrm{d}s = \eta^2 \left[ - (\sigma_t - \sigma_{t+1}) + \log\left(\frac{1 - \sigma_{t+1}}{1 - \sigma_{t}}\right) \right]
$$
这个积分的结果包含一个**对数项** $\log\left(\frac{1 - \sigma_{t+1}}{1 - \sigma_{t}}\right)$。这个项至关重要，它考虑了信号系数 $(1 - \sigma_t)$ 的几何收缩，而线性近似无法捕捉这一点。对积分结果开方，就得到了噪声标准差：
$$
\Sigma_t^{1/2} = \eta \sqrt{ - (\sigma_t - \sigma_{t+1}) + \log\left(\frac{1 - \sigma_{t+1}}{1 - \sigma_{t}}\right) }
$$

![Figure 2. Geometric interpretation of noise injection strategies. Conventional linear SDEs (red) inject exploration noise using first-order approximations, ignoring signal decay curvature and causing off-manifold drift that results in temporal jitter and artifacts. Our Manifold-Aware SDE (blue) uses a logarithmic correction term so that exploration noise is concentrated closer to the flow trajectory and the video manifold, reducing off-manifold drift.](images/4.jpg)
*该图像是示意图，展示了噪声注入策略的几何解释。传统的线性SDE（红色区域）在信号衰减曲率上采用一阶近似，导致偏离流形并造成时间抖动和伪影。我们的流形感知SDE（蓝色区域）通过引入对数修正项，使探索噪声集中于流动轨迹和视频流形附近，减少了偏离流形的现象。*

上图（原文 Figure 2）几何地解释了噪声注入策略。传统的线性SDE（红色区域）使用一阶近似，忽略了信号衰减曲率，导致偏离流形（$M$）的漂移，产生时间抖动和伪影。我们的流形感知SDE（蓝色区域）使用对数修正项，使得探索噪声更集中在流动轨迹和视频流形附近，减少了偏离流形的漂移。

应用欧拉-丸山离散化，时间步长 $\Delta t = \sigma_t - \sigma_{t+1}$，离散化的SDE更新公式为：
$$
\boxed{\mathbf{x}_{t + \Delta t} = \mathbf{x}_{t} + \mathbf{v}_\theta(\mathbf{x}_{t}, t)\Delta t + \frac{\Sigma_t}{2}\mathbf{s}_\theta(\mathbf{x}_{t}) + \Sigma_t^{1/2}\boldsymbol{\epsilon}}
$$
其中，$\epsilon \sim \mathcal{N}(\mathbf{0},\mathbf{I})$ 注入随机性，$\mathbf{s}_\theta(\mathbf{x}_t)\approx -(\mathbf{x}_t - \hat{\mathbf{x}}_0) / \sigma_t^2$ 是得分函数估计，$\frac{\Sigma_t}{2}\mathbf{s}_\theta(\mathbf{x}_{t})$ 是伊藤修正项，用于确保与整流流的边缘分布一致。因为 $\Sigma_t$ 已经是区间上的积分方差，所以随机项直接使用 $\Sigma_t^{1/2}$，不需要额外的 $\sqrt{\Delta t}$ 因子。

即使有正确的噪声注入，扩散过程在跨时间步上仍存在固有的信噪不平衡：梯度范数在各个时间步差异极大（如图4所示）。

![Figure 4. Empirical gradient norm imbalance across noise levels. Observed norms (blue) decrease rapidly as $\\sigma$ increases and match the predicted relationship (red) $\\|\\nabla\\log\\pi\\| \\propto 1/\\Sigma_{t}^{1/2}$ , leading to vanishing gradients at high noise ( $\\sigma \\rightarrow 1$ ) and exploding gradients at low noise ( $\\sigma \\rightarrow 0$ ).](images/9.jpg)
*该图像是图表，展示了梯度范数与噪声水平之间的关系。观察到的梯度范数（蓝色点）随着 `heta` 的增加而快速下降，并与预测关系（红色曲线） $ abla ext{log} heta ext{ } rac{1}{ heta_{t}^{1/2}}$ 相匹配，显示出在高噪声下梯度消失（ `heta ightarrow 1` ）和在低噪声下梯度爆炸（ `heta ightarrow 0` ）。*

上图（原文 Figure 4）展示了经验梯度范数不平衡现象。观察到的梯度范数（蓝点）随着 $\sigma$ 增加而迅速下降，与预测的关系（红线）$\|\nabla\log\pi\| \propto 1/\Sigma_t^{1/2}$ 相符，导致在高噪声（$\sigma \rightarrow 1$）时梯度消失，在低噪声（$\sigma \rightarrow 0$）时梯度爆炸。

对于一个高斯转移概率 $\pi(\mathbf{x}_{t-1}|\mathbf{x}_t) = \mathcal{N}(\boldsymbol{\mu}_\theta, \Sigma_t\mathbf{I})$，其梯度范数满足：
$$
\| \nabla_{\boldsymbol{\mu}} \log \pi \| \propto \frac{1}{\Sigma_t^{1/2}}
$$
这意味着学习会被偏向某些时间步（主要是低噪声步）。为了对抗这种不平衡，我们首先从SDE参数中估计一个每时间步的梯度尺度代理 $N_t$（详见附录A.5），然后应用一个鲁棒的归一化，即**梯度范数均衡器**：
$$
\boxed{S_t = \frac{\operatorname{Median}(\{\mathcal{N}_\tau\}_{\tau=1}^{T})}{\mathcal{N}_t + \epsilon}}
$$
其中，$\epsilon$ 是一个小常数。这个均衡器将优化压力在时间步之间归一化，使得结构性更新和纹理性更新的贡献更为均衡。图3和附录A.5提供了实证验证。

![该图像是一个折线图，显示了在不同步骤下，分别为“我们无平衡”和“我们”的总体奖励均值。纵轴表示值，横轴表示步骤，从0到100，总体趋势呈现出不同的变化轨迹。](images/8.jpg)
*该图像是一个折线图，显示了在不同步骤下，分别为“我们无平衡”和“我们”的总体奖励均值。纵轴表示值，横轴表示步骤，从0到100，总体趋势呈现出不同的变化轨迹。*

上图（原文 Figure 3）展示了不同SDE公式下，时间梯度均衡的消融实验。没有均衡时（不平衡），低噪声时间步主导优化，导致奖励曲线不稳定或停滞。有均衡时（平衡），奖励曲线更平滑且有持续改进，梯度尺度变化从一个数量级以上降低到了一个小常数因子内。

### 4.2.2. 宏观层次探索：双重信任区域优化

在微观层面稳定了探索之后，我们的目标是防止策略模型漂离数据流形并陷入流形外的局部最优（如图2中的红色区域）。我们将KL散度视为一个动态锚定机制，将探索约束在数据流形附近。

对于高斯策略 $\pi(\mathbf{x}_{t-1}|\mathbf{x}_t) = \mathcal{N}(\boldsymbol{\mu}_\theta, \Sigma_t\mathbf{I})$，当前策略 $\pi_\theta$ 与参考策略 $\pi_{ref}$ 之间的KL散度为：
$$
D_{KL}(\pi_\theta || \pi_{ref}) = \mathbb{E}_{\mathbf{x}_t \sim \pi_\theta} \left[ \frac{(\boldsymbol{\mu}_\theta - \boldsymbol{\mu}_{ref})^2}{2\Sigma_t^2} \right] \approx \frac{(\boldsymbol{\mu}_\theta - \boldsymbol{\mu}_{ref})^2}{2\Sigma_t^2}
$$
其中，$\mu_\theta$ 和 $\mu_{ref}$ 分别是当前策略和参考策略的均值预测。KL散度充当了策略空间中的距离度量，将当前策略锚定到参考策略上。参考策略的选择决定了约束的性质。

<strong>固定KL（硬约束限制最优性）：</strong> 传统方法使用来自预训练视频生成模型的固定参考策略 $\pi_{ref} = \pi_0$。约束 $D_{KL}(\pi_\theta || \pi_0)$ 强制策略保持接近初始分布。然而，随着训练进行，最优策略 $\pi^*$ 可能离 $\pi_0$ 很远，强制 $D_{KL}(\pi_\theta || \pi_0)$ 很小会阻碍达到 $\pi^*$，导致欠拟合，这对于需要远离初始化进行探索的长期优化来说限制太强。

<strong>步长KL（速度约束）：</strong> 步长KL使用上一步的策略作为参考：$\pi_{ref} = \pi_{k-1}$，其中 $k$ 是优化步数。该约束 $D_{KL}(\pi_\theta || \pi_{k-1})$ 充当速度限制，限制了每步参数更新的幅度：
$$
\| \nabla_\theta D_{KL}(\pi_\theta || \pi_{k-1}) \| \propto \| \boldsymbol{\mu}_\theta - \boldsymbol{\mu}_{k-1} \| / \Sigma_t
$$
确保了平滑的局部过渡。然而，仅靠速度控制只限制了更新方向 $\nabla_\theta$ 的幅度，但不对从初始参数开始的累积位移 $\|\theta_{k} - \theta_0\|$ 进行约束。这允许无界漂移：即使每一步都很小，策略也可以在许多步中缓慢但持续地远离流形，最终导致退化或奖励黑客。

<strong>周期性移动KL（通过动态信任区域进行位置控制）：</strong> 为了在保持可塑性的同时对抗漂移，我们引入了**周期性移动KL**，它使用一个周期性更新的参考策略 $\pi_{ref} = \pi_{k-N}$，其中 $N$ 是更新间隔。每过 $N$ 个优化步，我们更新参考模型：$\pi_{ref} \leftarrow \pi_\theta$，从而创建一个重置锚点机制。这使得模型能够在 $N$ 步内进行局部探索，然后将新位置确立为安全区域：
$$
D_{KL}(\pi_\theta || \pi_{ref\_N}) = \frac{(\boldsymbol{\mu}_\theta - \boldsymbol{\mu}_{ref\_N})^2}{2\Sigma_t^2}
$$
其中，$\mu_{ref\_N}$ 是来自 $N$ 步前的参考模型的均值预测。这创建了一个动态信任区域，周期性地重置安全区，类似于多阶段松弛版的TRPO，使模型能够分阶段攀登奖励景观（可塑性），同时系在一个有效分布上（稳定性）。

<strong>双重KL（位置-速度控制器）：</strong> 我们将这两种机制结合成一个双重KL目标，同时提供位置和速度控制：
$$
\mathcal{L}_{KL} = \beta_{pos} \cdot D_{KL}(\pi_\theta || \pi_{ref\_N}) + \beta_{vel} \cdot D_{KL}(\pi_\theta || \pi_{k-1})
$$
其中，$\beta_{pos}$ 和 $\beta_{vel}$ 是加权系数。位置项 $D_{KL}(\pi_\theta || \pi_{ref\_N})$ 提供主要的方向锚点，通过将策略约束在离最近有效分布合理距离内来防止长期漂移。速度项 $D_{KL}(\pi_\theta || \pi_{k-1})$ 充当阻尼因子，平滑瞬时更新并防止策略的突然变化。

在实践中，我们使用推演阶段的对数概率差异来计算步长KL：
$$
D_{KL}(\pi_\theta || \pi_{k-1}) \approx \mathbb{E} [ \log \pi_{k-1}(\mathbf{x}_{t-1} | \mathbf{x}_t) - \log \pi_\theta(\mathbf{x}_{t-1} | \mathbf{x}_t) ]
$$
其中，期望是使用上一个策略 $\pi_{k-1}$ 生成的样本取的。结合GRPO策略损失、时间均衡化和双重KL正则化的完整SAGE-GRPO目标在附录A.6中给出。

![Figure 5. The SAGE-GRPO Framework. Our method resolves the stability-plasticity dilemma with three coupled components: (Left) a manifold-aware SDE that keeps exploration noise tangent to the video manifold, (Middle) a Temporal Gradient Equalizer that balances optimization across timesteps, and (Right) a Dual Trust Region that combines moving anchors and step-wise KL constraints for long-term stable alignment.](images/10.jpg)
*该图像是一个示意图，展示了SAGE-GRPO框架。该框架通过三个耦合组件解决稳定性与可塑性困境，包括（左）保持探索噪声切线于视频流形的流形感知SDE，（中）平衡各时间步优化的时间梯度均衡器，以及（右）结合移动锚和步长KL约束以实现长期稳定对齐的双重信任区域。*

上图（原文 Figure 5）展示了SAGE-GRPO框架。我们的方法通过三个耦合组件解决了稳定性-可塑性困境：（左）一个保持探索噪声切线于视频流形的流形感知SDE；（中）一个平衡跨时间步优化的时间梯度均衡器；（右）一个结合移动锚点和步长KL约束以实现长期稳定对齐的双重信任区域。

# 5. 实验设置

## 5.1. 数据集
实验在 **HunyuanVideo 1.5** 模型上进行。HunyuanVideo 是一个大型视频生成模型框架，1.5版本是其改进版。模型生成的视频包含81帧。作者没有使用额外的特定数据集进行训练，而是基于HunyuanVideo 1.5的预训练权重进行GRPO对齐训练。训练数据来源于HunyuanVideo原本的训练分布，通过提示词（prompts）来驱动生成。

## 5.2. 评估指标
论文使用了 **VideoAlign** 作为奖励预言机。VideoAlign是一个用于评估生成视频质量的模型，它从三个维度对视频进行打分：
1.  <strong>Visual Quality (VQ, 视觉质量):</strong> 评估生成视频的图像清晰度、真实性和美感。
2.  <strong>Motion Quality (MQ, 运动质量):</strong> 评估视频中物体运动的自然度、流畅性和连贯性。
3.  <strong>Text Alignment (TA, 文本对齐):</strong> 评估视频内容与输入文本提示词在语义上的一致性。

    **整体奖励**是这三个分数的加权和：
$$
R(\mathbf{x}_0) = w_{vq} S_{vq}(\mathbf{x}_0) + w_{mq} S_{mq}(\mathbf{x}_0) + w_{ta} S_{ta}(\mathbf{x}_0)
$$
其中，$S_{vq}, S_{mq}, S_{ta}$ 分别是VQ、MQ、TA的分数，$w_{vq}, w_{mq}, w_{ta}$ 是权重。

除了VideoAlign的三个子指标和整体奖励外，论文还报告了两个通用的视觉评估指标：
*   **CLIPScore:** 衡量视频帧（或视频特征）与文本提示词之间的语义相似度。
*   **PickScore:** 基于人类偏好的图像/视频质量评估模型。

    这些指标共同评估了模型在奖励最大化（VideoAlign指标）和整体视频质量（CLIPScore， PickScore）方面的性能。

## 5.3. 对比基线
论文将SAGE-GRPO与以下基线模型进行了比较：
1.  **DanceGRPO:** 一种将GRPO应用于视觉生成的方法，通过ODE-to-SDE转换进行探索。
2.  **FlowGRPO:** 另一种通过在线RL训练流匹配模型的方法，同样依赖ODE-to-SDE转换。
3.  **CPS (Coefficients-preserving sampling):** 一种用于流匹配的系数保持采样方法，也可与RL结合。

    这些基线方法代表了当前视频生成GRPO领域的主流或先进方法。作者还比较了它们在有无KL正则化（w/o KL 和 w/ Fixed KL）下的表现，以突显不同约束策略的效果。

# 6. 实验结果与分析

## 6.1. 核心结果分析
主要的实验结果在原文 Table 2 中展示。该表格比较了在两种奖励设置下，不同方法（包括有无KL正则化的变体）的性能。

<strong>设置A（平均奖励，$w_{vq}=1.0, w_{mq}=1.0, w_{ta}=1.0$）</strong>：在这种平衡设置下，许多基线方法（如CPS w/o KL）在未加KL正则化时获得了较高的Overall奖励，但添加固定KL后奖励急剧下降，可能因为过强的约束限制了探索或导致了奖励黑客。SAGE-GRPO在未加KL时（0.4859）表现优于大多数基线的w/o KL版本，而其w/ Dual Moving KL版本（0.2173）在添加了约束后，虽然奖励低于其w/o KL版本，但相比其他方法的w/ Fixed KL版本（如CPS w/ Fixed KL为0.0928），其奖励下降幅度更小，表明其双重信任区域机制在约束探索的同时，保留了更多的优化能力。

<strong>设置B（对齐聚焦，$w_{vq}=0.5, w_{mq}=0.5, w_{ta}=1.0$）</strong>：在这种更强调文本对齐的设置下，SAGE-GRPO的优势更加明显。其w/ Dual Moving KL版本在Overall（0.8066）、VQ（-0.4765）、MQ（-0.2384）和CLIPScore（0.5484）上均取得了最佳或接近最佳的性能，同时TA（1.5216）也保持在高位。这表明，当奖励目标更聚焦于语义对齐时，SAGE-GRPO能够更有效地在约束内优化策略，避免其他方法可能出现的奖励黑客或模式崩溃问题，从而在多个维度上实现稳定提升。

综合来看，SAGE-GRPO，特别是其带有双重移动KL的版本，在两种设置下都展现了更稳健的性能。在设置A中，它平衡了奖励和约束；在设置B中，它实现了最优的综合性能。这验证了其流形感知探索和双重信任区域机制在稳定视频生成RL训练中的有效性。

以下是原文 [Table 2] 的结果：

<table>
<thead>
<tr>
<th rowspan="2">Method</th>
<th rowspan="2">Configuration</th>
<th colspan="4">VideoAlign Metrics</th>
<th colspan="2">Visual Metrics</th>
</tr>
<tr>
<th>Overall</th>
<th>VQ</th>
<th>MQ</th>
<th>TA</th>
<th>CLIPScore</th>
<th>PickScore</th>
</tr>
</thead>
<tbody>
<tr>
<td>HunyuanVideo 1.5 (Original)</td>
<td>-</td>
<td>0.0654</td>
<td>-0.7539</td>
<td>-0.5870</td>
<td>1.4063</td>
<td>0.5409</td>
<td>0.7397</td>
</tr>
<tr>
<td colspan="8">Setting A: Averaged Rewards ( $w_{vq} = 1.0, w_{mq} = 1.0, w_{ta} = 1.0$ )</td>
</tr>
<tr>
<td rowspan="2">DanceGRPO</td>
<td>w/o KL</td>
<td>0.2768</td>
<td>-0.7589</td>
<td>-0.3852</td>
<td>1.4209</td>
<td>0.5386</td>
<td>0.7378</td>
</tr>
<tr>
<td>w/ Fixed KL</td>
<td>0.0979</td>
<td>-0.8077</td>
<td>-0.5091</td>
<td>1.4147</td>
<td>0.5403</td>
<td>0.7355</td>
</tr>
<tr>
<td rowspan="2">FlowGRPO</td>
<td>w/o KL</td>
<td>0.2733</td>
<td>-0.7151</td>
<td>-0.5286</td>
<td>1.5170</td>
<td>0.5443</td>
<td>0.7394</td>
</tr>
<tr>
<td>w/ Fixed KL</td>
<td>0.1880</td>
<td>-0.6771</td>
<td>-0.5912</td>
<td>1.4563</td>
<td>0.5431</td>
<td>0.7407</td>
</tr>
<tr>
<td rowspan="2">CPS</td>
<td>w/o KL</td>
<td>0.6343</td>
<td>-0.4855</td>
<td>-0.4021</td>
<td>1.5219</td>
<td>0.5479</td>
<td>0.7412</td>
</tr>
<tr>
<td>w/ Fixed KL</td>
<td>0.0928</td>
<td>-0.7156</td>
<td>-0.5825</td>
<td>1.3908</td>
<td>0.5479</td>
<td>0.7369</td>
</tr>
<tr>
<td rowspan="3">SAGE-GRPO</td>
<td>w/o KL</td>
<td>0.4859</td>
<td>-0.6104</td>
<td>-0.4141</td>
<td>1.5104</td>
<td>0.5423</td>
<td>0.7360</td>
</tr>
<tr>
<td>w/ Fixed KL</td>
<td>0.2244</td>
<td>-0.7438</td>
<td>-0.5320</td>
<td>1.5001</td>
<td>0.5446</td>
<td>0.7382</td>
</tr>
<tr>
<td>w/ Dual Mov KL</td>
<td>0.2173</td>
<td>-0.7881</td>
<td>-0.4249</td>
<td>1.4303</td>
<td>0.5430</td>
<td>0.7452</td>
</tr>
<tr>
<td colspan="8">Setting B: Alignment-Focused ( $w_{vq} = 0.5, w_{mq} = 0.5, w_{ta} = 1.0$ )</td>
</tr>
<tr>
<td rowspan="2">DanceGRPO</td>
<td>w/o KL</td>
<td>-0.2172</td>
<td>-0.8854</td>
<td>-0.6218</td>
<td>1.2901</td>
<td>0.5439</td>
<td>0.7352</td>
</tr>
<tr>
<td>w/ Fixed KL</td>
<td>0.1290</td>
<td>-0.7739</td>
<td>-0.5083</td>
<td>1.4112</td>
<td>0.5452</td>
<td>0.7276</td>
</tr>
<tr>
<td rowspan="2">FlowGRPO</td>
<td>w/o KL</td>
<td>0.4773</td>
<td>-0.5671</td>
<td>-0.4731</td>
<td>1.5175</td>
<td>0.5403</td>
<td>0.7349</td>
</tr>
<tr>
<td>w/ Fixed KL</td>
<td>0.2103</td>
<td>-0.6654</td>
<td>-0.5506</td>
<td>1.4263</td>
<td>0.5427</td>
<td>0.7408</td>
</tr>
<tr>
<td rowspan="2">CPS</td>
<td>w/o KL</td>
<td>0.3694</td>
<td>-0.6650</td>
<td>-0.5325</td>
<td>1.5669</td>
<td>0.5479</td>
<td>0.7311</td>
</tr>
<tr>
<td>w/ Fixed KL</td>
<td>0.3705</td>
<td>-0.6121</td>
<td>-0.4787</td>
<td>1.4613</td>
<td>0.5458</td>
<td>0.7364</td>
</tr>
<tr>
<td rowspan="3">SAGE-GRPO</td>
<td>w/o KL</td>
<td>-0.1222</td>
<td>-0.8720</td>
<td>-0.6046</td>
<td>1.3544</td>
<td>0.5404</td>
<td>0.7357</td>
</tr>
<tr>
<td>w/ Fixed KL</td>
<td>0.2857</td>
<td>-0.7062</td>
<td>-0.4425</td>
<td>1.4344</td>
<td>0.5414</td>
<td>0.7377</td>
</tr>
<tr>
<td>w/ Dual Mov KL</td>
<td>0.8066</td>
<td>-0.4765</td>
<td>-0.2384</td>
<td>1.5216</td>
<td>0.5484</td>
<td>0.7420</td>
</tr>
</tbody>
</table>

![该图像是一个对比示意图，展示了基线方法和我们的改进方法在运动员起跑姿势上的表现。上半部分展示了基线方法，下面是我们的方案，突出显示了跑者在起跑过程中的关键姿势。](images/11.jpg)
*该图像是一个对比示意图，展示了基线方法和我们的改进方法在运动员起跑姿势上的表现。上半部分展示了基线方法，下面是我们的方案，突出显示了跑者在起跑过程中的关键姿势。*

![该图像是比较图，展示了基准方法（Baseline）和我们的方法（Ours）在相同场景下的表现差异。上半部分为基准方法，显示出对象识别的效果；下半部分为我们的方法，反映了改进后的识别性能。](images/12.jpg)
*该图像是比较图，展示了基准方法（Baseline）和我们的方法（Ours）在相同场景下的表现差异。上半部分为基准方法，显示出对象识别的效果；下半部分为我们的方法，反映了改进后的识别性能。*

![该图像是对比示意图，展示了基准模型与改进模型在生成场景中的效果差异。上方为基准模型生成的图像，下方为我们的模型生成的图像，突出显示了图像中重要的细节和特征。](images/13.jpg)
*该图像是对比示意图，展示了基准模型与改进模型在生成场景中的效果差异。上方为基准模型生成的图像，下方为我们的模型生成的图像，突出显示了图像中重要的细节和特征。*

上述三张图片（原文 Figure 6）提供了定性比较，突出了SAGE-GRPO在连贯性、照片真实感和语义对齐方面相比基线的改进，特别是在需要精确物体交互和长程运动的提示词上。例如，顶部图片展示了在保持准确视觉内容的同时减少了时间抖动；中间图片展示了在遮挡和光照变化下增强的对齐和照片真实感；底部图片展示了更强的语义对齐，实现了跨帧一致的提示词匹配。

## 6.2. 消融实验/参数分析

### 6.2.1. 时间梯度均衡器的影响
图3（见4.2.1节）展示了时间梯度均衡器的消融结果。没有均衡时，低噪声时间步主导优化，导致奖励曲线不稳定或停滞。有均衡时，奖励曲线更平滑且持续改进，梯度尺度变化从一个数量级以上降低到了一个小常数因子内。这证实了梯度均衡器对于稳定训练和平衡各时间步贡献的重要性。

### 6.2.2. KL策略消融
图8展示了不同KL策略（无KL、固定KL、步长KL、移动KL、双重移动KL）对训练动态的影响。

![该图像是一个图表，展示了不同算法在视频对齐任务中的总体奖励均值随步骤的变化情况。图中包括 Final KL、Stop-ero KL、Myrna KL 和 Dual-Mixing KL 四条曲线，它们在步骤增大时表现出不同的奖励趋势。](images/17.jpg)
*该图像是一个图表，展示了不同算法在视频对齐任务中的总体奖励均值随步骤的变化情况。图中包括 Final KL、Stop-ero KL、Myrna KL 和 Dual-Mixing KL 四条曲线，它们在步骤增大时表现出不同的奖励趋势。*

![该图像是图表，展示了在不同步骤下，四种奖励策略（Fixed RL、Stepwise RL、Myring RL、Dual Mixing RL）所获得的局部总体奖励标准差的变化情况。不同颜色的线条代表不同的策略，横轴为步骤，纵轴为奖励标准差值。](images/18.jpg)
*该图像是图表，展示了在不同步骤下，四种奖励策略（Fixed RL、Stepwise RL、Myring RL、Dual Mixing RL）所获得的局部总体奖励标准差的变化情况。不同颜色的线条代表不同的策略，横轴为步骤，纵轴为奖励标准差值。*

上图（原文 Figure 8）显示，Dual Moving KL在收敛速度和最终奖励方面始终优于其他变体，同时避免了激进步长更新中观察到的崩溃。图8(b)显示，Moving KL在早期训练步骤中探索很快，但探索水平在后期下降。Dual Moving KL在整个训练过程中维持了更高且更稳定的探索水平，验证了方程(14)中的位置-速度控制器的解释。

### 6.2.3. KL权重敏感性
图7研究了不同KL权重调度（固定 $10^{-5}$，两阶段 $10^{-7} \rightarrow 10^{-5}$，以及更温和的 $10^{-7} \rightarrow 10^{-6}$）的影响。

![该图像是一个示意图，展示了不同 KL 值对本地 VQ 奖励均值的影响。图中包含三条曲线，分别表示 KL 值为 $1 imes 10^{-5}$（红色）、$1 imes 10^{-6}$（黄色）和 $1 imes 10^{-7}$（绿色）时的变化，横轴表示步骤，纵轴表示值。](images/14.jpg)
*该图像是一个示意图，展示了不同 KL 值对本地 VQ 奖励均值的影响。图中包含三条曲线，分别表示 KL 值为 $1 imes 10^{-5}$（红色）、$1 imes 10^{-6}$（黄色）和 $1 imes 10^{-7}$（绿色）时的变化，横轴表示步骤，纵轴表示值。*

![该图像是一个示意图，展示了在不同步长下，三条曲线（KL 1e-5、KL 1e-7、KL 1e-6）随时间变化的奖励均值。Y轴表示值，X轴表示步长，曲线体现了奖励的波动趋势。](images/15.jpg)
*该图像是一个示意图，展示了在不同步长下，三条曲线（KL 1e-5、KL 1e-7、KL 1e-6）随时间变化的奖励均值。Y轴表示值，X轴表示步长，曲线体现了奖励的波动趋势。*

![该图像是一个示意图，展示了在不同步数下的 KL 值变化趋势。红线、黄线和绿线分别表示不同的 KL 值，随着步数增加，值呈现波动上升的趋势。](images/16.jpg)
*该图像是一个示意图，展示了在不同步数下的 KL 值变化趋势。红线、黄线和绿线分别表示不同的 KL 值，随着步数增加，值呈现波动上升的趋势。*

上图（原文 Figure 7）表明，两阶段调度在VQ、MQ和TA上产生了更高的奖励和更平滑的轨迹，这与逐渐增加 $\lambda_{KL}$ 以收紧信任区域的直觉一致。这表明自适应的KL权重策略（如附录A.6中描述的）有助于在训练的不同阶段平衡探索与利用。

# 7. 总结与思考

## 7.1. 结论总结
论文提出了SAGE-GRPO，一个用于视频生成中稳定强化学习的流形感知GRPO框架。核心挑战是设计尊重流形结构的探索策略，使每个探索步骤都保持在流形的邻近范围内，而不是漂移到高噪声区域。在微观层面，论文推导了精确流形感知SDE，使探索噪声更贴近流动轨迹，并引入梯度范数均衡器来平衡跨时间步的优化。在宏观层面，论文提出了结合移动锚点和步长约束的双重信任区域机制，以减少流形外的局部最优，同时实现持续的可塑性。在Hunyuan-Video1.5上使用VideoAlign奖励的实验表明，SAGE-GRPO相比强基线方法有一致的改进，并通过消融实验验证了每个组件的贡献。

## 7.2. 局限性与未来工作
论文作者在影响声明中讨论了伦理风险，但未在正文中明确指出其方法的技术局限性。潜在的技术局限性可能包括：
1.  **计算开销：** 精确SDE的积分计算和梯度均衡器可能引入额外的计算成本，虽然文中未具体量化。
2.  **对奖励模型的依赖：** 方法仍然严重依赖一个固定的奖励模型（VideoAlign），该模型自身的偏见或缺陷可能会被优化。
3.  **参数敏感性：** 双重信任区域中 $\beta_{pos}$ 和 $\beta_{vel}$ 的权重以及KL权重的调度策略可能需要针对不同的基座模型或奖励函数进行调优。

    未来工作可能包括：
1.  将该方法应用于其他生成任务，如图像生成或3D生成。
2.  研究更自动化的参数调优或自适应机制。
3.  探索与其他对齐方法（如DPO）的结合，或用于解决奖励模型本身的偏见问题。

## 7.3. 个人启发与批判
这篇论文给我带来的主要启发是**几何约束在生成模型优化中的重要性**。将“数据流形”作为显式的约束边界，不仅是一个优雅的理论视角，更是一个在实践中能有效稳定训练的实用工具。微观层面的精确噪声计算和梯度平衡，体现了对生成过程动力学更精细的建模和理解。

其方法可以迁移到任何需要基于扩散/流匹配模型进行RL优化的场景，不仅仅是视频生成，还包括图像、音频甚至多模态生成。

潜在的问题和可改进之处包括：
1.  **流形假设的严格性：** “数据流形”的概念是理论上的理想化，在实际的高维神经网络表示中，流形可能非常复杂且难以精确定义。本文的约束策略（SDE噪声方向、KL散度）是“流形感知”的近似，其有效性在实验中得到了验证，但理论上这种近似距离“真正的流形约束”还有多远，值得进一步探讨。
2.  **双重信任区域的泛化性：** 周期性移动锚点的间隔 $N$ 是一个超参数。如何根据训练进度或性能指标自适应地调整 $N$，可能会使方法更加鲁棒和自动化。
3.  **与更高级RL算法的结合：** 当前工作基于GRPO，一个相对直接的策略梯度方法。将流形感知的探索思想与更先进的RL算法（如带有熵正则化的SAC，或基于模型的RL）结合，可能会带来进一步的性能提升。

    总的来说，这是一篇在视频生成RL对齐领域具有清晰问题定义、创新几何视角和扎实实验验证的优秀论文。它不仅解决了一个具体的工程问题，也为后续研究提供了一个富有成果的“流形约束”分析框架。