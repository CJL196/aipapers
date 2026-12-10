# 适应流形的探索：用于视频生成的强化学习

郑铭哲 $^{*12}$ 孔维杰 $^{*2}$ 吴跃 $^{\ddagger2}$ 姜登洋 $^{1}$ 马跃 $^{1}$ 何璇华 $^{1}$ 林彬 $^{2}$ 龚凯雄 $^{2}$ 钟赵 $^{2}$ 柏立峰 $^{2}$ 陈奇峰 $^{\dagger1}$ 杨哈利 $^{\dagger1}$

![](images/1.jpg)

(a.1)  
![](images/2.jpg)  

一列完全由美味佳肴构建的火车开始它的旅程……从它的糖果手杖烟囱里，规律地释放出巨大、蓬松的粉色棉花糖蒸汽……在杯子里，丝滑、奶油状的温热牛奶泡沫已经形成，……然后，一道细腻、稳定的深棕色浓缩咖啡，带着光泽的焦糖气息，小心地从上方倒下……

![](images/3.jpg)  
Figure 1. Illustration of SAGE-GRPO. (Left) (a.1) At a higher noise region, Euler-style discretization introduces a purple region of extra energy (discretization error) beyond the true integral; we focus on the true integral region below, not this extra energy. (a.2) Our precise SDE removes unnecessary noise energy in high-noise regions, enabling more precise exploration and a better-learned data manifold. (Right) (b) Our method with improved exploration yields more stable and better-aligned generations compared with DanceGRPO (Xue et al., 2025), FlowGRPO (Liu et al., 2025b), and CPS (Wang & Yu, 2025).

## 摘要

用于视频生成的群体相对策略优化（GRPO）方法，如FlowGRPO，仍然远不如其在语言模型和图像上的对应方法可靠。这一差距源于视频生成具有复杂的解空间，而用于探索的ODE到SDE转换可能会注入过多噪声，从而降低推演质量并使奖励估计不够可靠，进而不稳定后训练对齐。为了解决这个问题，我们将预训练模型视作定义一个有效的视频数据流形，并将核心问题表述为限制探索在这个流形的附近，以确保推演质量得以保持且奖励估计保持可靠。我们提出了SAGE-GRPO（通过探索实现稳定对齐），在微观和宏观层面施加约束。在微观层面，我们推导出一个精确的流形感知SDE，并进行对数曲率修正，引入梯度范数均衡器以稳定时间步长之间的采样和更新。在宏观层面，我们使用双重信任区域结合周期性移动的锚点和逐步约束，以确保信任区域追踪更接近流形的检查点，并限制长时域漂移。我们在HunyuanVideo1.5上评估SAGE-GRPO，使用原始的VideoAlign作为奖励模型，观察到在VQ、MQ、TA和视觉指标（CLIPScore、PickScore）上相比以往方法有一致的提升，展示了在奖励最大化和整体视频质量方面的优越性能。代码和可视化图库可在此获取。

## 1. 引言

群体相对策略优化（GRPO）是一种直接的方式，用于将视频生成模型与奖励信号对齐，但在视频生成领域的可靠性尚未达到语言模型和图像的水平。在视频生成的GRPO训练中，我们必须通过将确定性常微分方程采样器转换为随机微分方程采样器来生成一组推演，以便策略能够通过多样化的样本进行探索。视频生成拥有一个庞大而结构化的解空间，因此这种探索容易受到干扰。目前的视频GRPO基线模型，如Dance-GRPO和FlowGRPO，在推导随机微分方程噪声标准差时依赖于欧拉风格的离散化和一阶近似。由此产生的一阶截断误差会在采样过程中注入过量的噪声能量，从而降低高噪声步骤中的推演质量，并使奖励评估变得不够可靠。由此引发了以下问题：我们如何获得准确的采样路径，以改善推演质量并稳定视频生成的GRPO？

![](images/4.jpg)  
Figure 2. Geometric interpretation of noise injection strategies. Conventional linear SDEs (red) inject exploration noise using first-order approximations, ignoring signal decay curvature and causing off-manifold drift that results in temporal jitter and artifacts. Our Manifold-Aware SDE (blue) uses a logarithmic correction term so that exploration noise is concentrated closer to the flow trajectory and the video manifold, reducing off-manifold drift.

Table 1. Comparison of SDE noise injection strategies used in video GRPO.

<table><tr><td>Method</td><td>Standard Deviation  $\Sigma_{t}^{1/2}$ </td></tr><tr><td>DanceGRPO</td><td> $\eta\sqrt{\sigma_{t}-\sigma_{t+1}}$ </td></tr><tr><td>FlowGRPO</td><td> $\eta\sqrt{\frac{\sigma_{t}}{1-\sigma_{t}}(\sigma_{t}-\sigma_{t+1})}$ </td></tr><tr><td>Ours (Precise)</td><td> $\eta\sqrt{\left[-(\sigma_{t}-\sigma_{t+1})+\log\left(\frac{1-\sigma_{t+1}}{1-\sigma_{t}}\right)\right]}$ </td></tr></table>

由 $\theta$ 参数化的流匹配视频生成器诱导的轨迹受到预训练视频生成模型的约束（Liu et al., 2022；Lipman et al., 2022；Wang et al., 2024）。我们将该模型视为定义一个有效的数据流形 $M \subset R^{D}$。由于预训练参数 $\theta_{0}$ 尚不足以满足目标奖励，GRPO 必须通过探索更新 $\theta$，同时保持轨迹在 M 附近，以确保推演保持有效。如图 2 所示，FlowGRPO 风格的 SDE 探索可能会高估噪声方差（红），使 $z_{t}$ 偏离 M，并导致时间抖动。因此，我们将 GRPO 在视频生成中的核心问题定义为：如何在数据流形附近约束探索，使得每次更新都能改善推演，同时保持奖励评估的可靠性。

我们提出了SAGE-GRPO（通过探索实现稳定对齐），该方法围绕流形在微观和宏观层面组织探索。在微观层面，我们改进了离散随机微分方程（SDE）并将其与梯度范数均衡器耦合，作为微观尺度探索的一部分。具体而言，我们不是使用基于区域的一级方差近似，而是通过对每一步的扩散系数进行积分计算噪声方差，并添加对数修正$\log\left(\frac{1-\sigma_{t+\Delta t}}{1-\sigma_{t}}\right)$，这使得ODE到SDE探索的方差更为准确。如图1(a.1)所示，这对应于仅积分曲线下的有效能量，而不是额外的离散化区域，图1(a.2)显示，得到的精确SDE在使用更小方差的同时更贴近于基础视频流形。即使在这个修正后的SDE中，扩散过程在时间步之间仍然存在固有的信噪比失衡：在高噪声时梯度消失$(t\rightarrow1)$，而在低噪声时梯度爆炸$(t\rightarrow0)$，这使得学习倾向于某些阶段。梯度范数均衡器规范化了时间步之间的优化压力，使得更新在幅度上保持可比，这使得微观层面的探索更加精确和稳定。

通过精确的微观层面探索，N步更新后的策略倾向于趋近于数据流形；因此，定期从该轨迹更新参考模型会创建一个以更符合流形的策略为中心的信任区域。这减少了长期漂移，帮助避免流形外的局部最优，如图2中的红色区域所示。传统的固定KL约束 $D_{KL}(\pi_{\theta}||\pi_{0})$ 将策略锚定在初始模型 $\pi_{0}$ 上，但随着训练的进行，最优策略 $\pi^{*}$ 可能远离 $\pi_{0}$，导致欠拟合。逐步KL约束 $D_{KL}(\pi_{\theta}||\pi_{k-1})$ 限制每一步参数更新的幅度（速度控制），确保平滑的局部过渡，但它们只约束瞬时更新方向 $\nabla_{\theta}$，并未限制从初始参数的累积位移 $\|\theta_{k}-\theta_{0}\|$。这允许无界漂移：即使每一步都很小，策略也可能在多步中缓慢而持续地远离流形，最终导致性能下降或奖励破解。为了抵消漂移并保持可塑性，我们引入了周期性移动锚点，每N步更新一次参考策略 $\pi_{ref}$，创建一个动态信任区域，使探索不断回到更符合流形的策略附近。我们将移动锚点与逐步约束结合成双重信任区域目标，提供对流形的位置信息控制和连续策略之间的速度控制，形成一个位置-速度控制器，使可塑性得以持续。我们在HunyuanVideo1.5（Wu et al., 2025）上评估SAGE-GRPO，使用原始的VideoAlign评估器（Liu et al., 2025c）（未进行奖励模型微调），观察到总体奖励和时间保真度上相较于基线模型（如DanceGRPO（Xue et al., 2025）、FlowGRPO（Liu et al., 2025b）和CPS（Wang & Yu, 2025））均有持续的提升。大量消融实验确认，微观层面设计（精确流形感知的SDE与时间梯度均衡）和宏观层面的双重信任区域目标均是缩小稳定性-可塑性差距所必需的。我们的主要贡献如下：
- 我们将视频生成的GRPO公式化为一个流形约束的探索问题，并表明现有方法中使用的ODE到SDE的转换可能在高噪声步骤中引入过多噪声，从而降低推演质量，使奖励引导的更新变得不可靠。
- 在微观层面，我们通过精确的流形感知SDE和梯度范数均衡器来限制探索，从而使采样噪声保持与流形一致，并在时间步长间平衡更新。
- 在宏观层面，我们通过带有移动锚和逐步约束的双重信任区域限制长时间的探索，以确保信任区域跟踪更符合流形的检查点并防止漂移。

## 2. 相关工作

扩散和流匹配模型的强化学习。强化学习已被应用于微调扩散和流匹配模型（Liu et al., 2025b; Xue et al., 2025; Xu et al., 2023; Jiang et al., 2025; Wallace et al., 2024; Xu et al., 2025; Lan et al., 2025; Jin et al., 2025; Lin et al., 2025a;b;c; Zhang et al., 2026），以符合人类偏好。早期方法如DDPO（Black et al., 2023）和DPOK（Fan et al., 2023）将去噪过程视作马尔可夫决策过程，以实现策略梯度估计。受到语言模型中GRPO的启发（Shao et al., 2024; Guo et al., 2025），FlowGRPO（Liu et al., 2025b）和DanceGRPO（Xue et al., 2025）通过ODE到SDE的转换，为随机探索适配了GRPO（Li et al., 2025a）。然而，现有方法依赖一阶噪声近似，这可能导致探索偏离数据流形，并忽视时间步间固有的梯度不平衡。视频生成的人类偏好对齐。将视频生成模型与人类偏好对齐是一个活跃的研究领域（Zheng et al., 2024; Long et al., 2025;

Huang 等人，2024；Lu 等人，2025；He 等人，2025）。基于视频扩散模型（Wan 等人，2025；Kong 等人，2024；Gao 等人，2025），研究人员开发了视频奖励模型（Liu 等人，2025c；Xu 等人，2024；Mi 等人，2025；Zhang 等人，2025）和对齐算法（Li 等人，2024；Gambashidze 等人，2024；Yu 等人，2024；Zhou 等人，2025；Jia 等人，2025）。DanceGRPO（Xue 等人，2025）将基于图像的强化学习扩展到视频，而自适应 GRPO（Li 等人，2025b）提出了一种动态调整奖励权重的课程学习方法。然而，当前的对齐框架面临稳定性与可塑性之间的困境：严格的约束（例如，固定的 KL 偏置于初始化）限制了可塑性，而放宽的约束则会导致奖励破解或灾难性遗忘（Liu 等人，2025a；Li 等人，2025c）。与依赖启发式调度或静态锚点的现有方法不同，我们的方法结合了流形感知动态和双重信任区域，以解决这一矛盾。

## 3. 方法论

我们将视频对齐问题表述为最大化期望奖励 $J(\theta) = \mathbb{E}_{\mathbf{x}_{0} \sim \pi_{\theta}}[R(\mathbf{x}_{0})]$，并在组相对策略优化（GRPO）框架内进行。这种GRPO对视频扩散模型的标准应用面临在视频流形上维持稳定且有效探索的具体挑战。SAGE-GRPO通过设计统一的探索策略来解决这些挑战，该策略从微观层面的噪声注入到宏观层面的策略约束，使得每一步探索在扩散过程中保持有效和平衡。

## 3.1. 准备工作：流匹配与组相对策略优化

流匹配与修正流。流匹配模型将生成视为沿概率路径 $p_{t}(\mathbf{x})$ 的传输，这通过常微分方程（ODE）实现：

$$
\frac {d \mathbf {x} _ {t}}{d t} = \mathbf {v} _ {\theta} (\mathbf {x} _ {t}, t),\tag{1}
$$

其中 $v_{\theta}$ 是一个神经速度场。Rectified Flow 使用线性插值路径：

$$
\mathbf {x} _ {t} = (1 - \sigma_ {t}) \mathbf {x} _ {0} + \sigma_ {t} \mathbf {z} _ {1},\tag{2}
$$

这意味着速度场：

$$
\mathbf {v} _ {\theta} (\mathbf {x} _ {t}, t) = \frac {d \mathbf {x} _ {t}}{d t} = - \frac {d \sigma_ {t}}{d t} (\mathbf {x} _ {0} - \mathbf {z} _ {1}) = \frac {1}{1 - \sigma_ {t}} (\mathbf {x} _ {t} - \mathbf {x} _ {0}).\tag{3}
$$

组相对策略优化（GRPO）。给定一个提示 c，GRPO 采样一组 G 个推演，并使用组归一化优势优化扩散策略 $\pi_{\theta}$：

$$
\mathcal {L} _ {G R P O} (\theta) = - \frac {1}{G} \sum_ {i = 1} ^ {G} A _ {i} \cdot \sum_ {t = 1} ^ {T} \log \pi_ {\theta} (\mathbf {x} _ {t - 1} ^ {(i)} | \mathbf {x} _ {t} ^ {(i)}, \mathbf {c}),\tag{4}
$$

![](images/5.jpg)  
(a) DanceGRPO

![](images/6.jpg)  
(b) FlowGRPO

![](images/7.jpg)  
(c) CPS

![](images/8.jpg)  
(d) Ours  
Figure 3. Temporal gradient balancing ablation across SDE formulations. Overall VideoAlign reward curves comparing runs with and without the Gradient Norm Equalizer. Without balancing, low-noise timesteps dominate optimization, leading to unstable or plateaued rewards. With balancing, reward curves become smoother with consistent improvement, and gradient scale variation is reduced from more than one order of magnitude to within a small constant factor.

![](images/9.jpg)  
Figure 4. Empirical gradient norm imbalance across noise levels. Observed norms (blue) decrease rapidly as $\sigma$ increases and match the predicted relationship (red) $\|\nabla\log\pi\| \propto 1/\Sigma_{t}^{1/2}$ , leading to vanishing gradients at high noise ( $\sigma \rightarrow 1$ ) and exploding gradients at low noise ( $\sigma \rightarrow 0$ ).

其中 \( T \) 是扩散步骤的数量。我们将奖励组合、优势归一化和随机推演公式的详细内容推迟至附录 A，并仅保留相应模块中的关键方程。

## 3.2. SAGE-GRPO 框架

## 3.2.1. 微观层面的探索：精细的随机微分方程与梯度均衡

为了使 GRPO 实现随机探索，我们对经过修正的流进行扰动，采用边际保持随机微分方程（SDE），其噪声与视频流形 $M \subset R^{D}$ 保持一致（见图 2）。关键挑战在于在离散 SDE 离散化过程中计算正确的噪声标准差 $\Sigma_{t}^{1/2}$。对于边际保持的 SDE，其扩散系数为 $\varepsilon_{t} = \eta \sqrt{\sigma_{t}/(1 - \sigma_{t})}$，我们在区间 $[\sigma_{t+1}, \sigma_{t}]$ 上积分方差：

$$
\Sigma_ {t} = \int_ {\sigma_ {t + 1}} ^ {\sigma_ {t}} \varepsilon_ {s} ^ {2} \mathrm{d} s = \eta^ {2} \left[ - (\sigma_ {t} - \sigma_ {t + 1}) + \log \left(\frac {1 - \sigma_ {t + 1}}{1 - \sigma_ {t}}\right) \right]\tag{5}
$$

其中 $\eta$ 是探索缩放因子。对数项考虑了信号系数 $(1 - \sigma_{t})$ 的几何收缩，线性近似无法捕捉这一点。取平方根得到噪声的标准差：

$$
\Sigma_ {t} ^ {1 / 2} = \eta \sqrt {- (\sigma_ {t} - \sigma_ {t + 1}) + \log \left(\frac {1 - \sigma_ {t + 1}}{1 - \sigma_ {t}}\right)}.\tag{6}
$$

应用欧拉-马鲁雅马离散化，时间步长 $\Delta t = \sigma_{t} - \sigma_{t+1}$：

$$
\boxed {\mathbf {x} _ {t + \Delta t} = \mathbf {x} _ {t} + \mathbf {v} _ {\theta} (\mathbf {x} _ {t}, t) \Delta t + \frac {\Sigma_ {t}}{2} \mathbf {s} _ {\theta} (\mathbf {x} _ {t}) + \Sigma_ {t} ^ {1 / 2} \boldsymbol {\epsilon},}\tag{7}
$$

其中 $\epsilon \sim \mathcal{N}(\mathbf{0},\mathbf{I})$ 引入了随机性，$\mathbf{s}_{\theta}(\mathbf{x}_t)\approx -(\mathbf{x}_t - \hat{\mathbf{x}}_0) / \sigma_t^2$ 是得分函数估计。由于 $\Sigma_{t}$ 是在 $[\sigma_{t + 1},\sigma_t]$ 上的积分方差，因此直接使用随机项 $\Sigma_t^{1 / 2}$ 而不需要额外的 $\sqrt{\Delta t}$ 因子。伊藤纠正项 $\frac{\Sigma_t}{2}\mathbf{s}_\theta (\mathbf{x}_t)$ 确保与修正流的边际一致性；详细推导见附录 A.1。正如图 2 所示，我们的方法创建了一个较小且与流轨迹对齐的探索区域（蓝色椭球），该区域保持切线于流轨迹，而传统方法则创建了较大且偏离流的探索区域（红色球体），导致状态漂移。这个几何直觉确保每一步探索都保持在合法的视频空间内，防止时间伪影。即使有正确的噪声注入，扩散过程在时间步之间也存在固有的信号与噪声不平衡：梯度范数差异达到几个数量级（图 4），遵循方差-梯度的反比例关系。对于高斯转移 $\pi (\mathbf{x}_{t - 1}|\mathbf{x}_t) = \mathcal{N}(\pmb{\mu}_{\theta},\Sigma_t\mathbf{I})$：

$$
\| \nabla_ {\pmb {\mu}} \log \pi \| \propto \frac {1}{\Sigma_ {t} ^ {1 / 2}},\tag{8}
$$

在高噪声下 $(t \rightarrow 1)$ 导致梯度消失，而在低噪声下 $(t \rightarrow 0)$ 导致梯度爆炸，从而使学习偏向某些阶段。为了抵消这种不平衡，我们根据随机微分方程（SDE）参数估计每个时间步的梯度尺度 $N_{t}$ (附录 A.5)，并应用稳健的归一化：

$$
\boxed {S _ {t} = \frac {\operatorname{Median} (\{\mathcal {N} _ {\tau} \} _ {\tau = 1} ^ {T})}{\mathcal {N} _ {t} + \epsilon},}\tag{9}
$$

![](images/10.jpg)  
Figure 5. The SAGE-GRPO Framework. Our method resolves the stability-plasticity dilemma with three coupled components: (Left) a manifold-aware SDE that keeps exploration noise tangent to the video manifold, (Middle) a Temporal Gradient Equalizer that balances optimization across timesteps, and (Right) a Dual Trust Region that combines moving anchors and step-wise KL constraints for long-term stable alignment.

其中 $\epsilon$ 是一个小常数。这种均衡化对优化压力进行归一化，使得结构性和纹理性更新的贡献相等；实证验证见图 3 和附录 A.5。带有复合奖励和组归一化优势的 GRPO。我们通过复合奖励 $R(\mathbf{x}_{0})$ 对每个推演 $x_{0}$ 进行评分，并计算组归一化优势 $A_{i}$：

$$
A _ {i} = \frac {r _ {i} - \mu_ {R}}{\sigma_ {R} + \epsilon},\tag{10}
$$

其中 $r_i = R(\mathbf{x}_0^{(i)})$，$\mu_R = \frac{1}{G} \sum_{j=1}^{G} r_j$，以及 $\sigma_R^2 = \frac{1}{G} \sum_{j=1}^{G} (r_j - \mu_R)^2$。完整的定义和与实现对齐的细节见附录 A.4。

## 3.2.2. 宏观层面的探索：双重信任域优化

通过稳定微观水平探索，我们旨在防止策略模型偏离数据流形并陷入离流形的局部最优（图2）。我们将KL散度框定为一种动态锚定机制，限制探索朝向数据流形。KL散度作为动态锚定。对于高斯策略 $\pi(\mathbf{x}_{t-1}|\mathbf{x}_{t})=\mathcal{N}(\boldsymbol{\mu}_{\theta},\Sigma_{t}\mathbf{I})$ ，当前策略 $\pi_{\theta}$ 与参考策略 $\pi_{ref}$ 之间的KL散度为：

$$
D _ {K L} (\pi_ {\theta} | | \pi_ {r e f}) = \mathbb {E} _ {\mathbf {x} _ {t} \sim \pi_ {\theta}} \left[ \frac {(\boldsymbol {\mu} _ {\theta} - \boldsymbol {\mu} _ {r e f}) ^ {2}}{2 \Sigma_ {t} ^ {2}} \right] \approx \frac {(\boldsymbol {\mu} _ {\theta} - \boldsymbol {\mu} _ {r e f}) ^ {2}}{2 \Sigma_ {t} ^ {2}}\tag{11}
$$

其中 $\mu_{\theta}$ 和 $\mu_{ref}$ 分别是当前策略和参考策略的均值预测。KL散度作为策略空间中的距离度量，将当前策略固定在参考策略附近。参考的选择决定了约束的性质：固定参考创建了一个硬约束，而移动参考则使得适应性探索成为可能。固定KL：硬约束限制了最优性。传统方法使用从预训练视频生成模型得到的固定参考策略 $\pi_{ref} = \pi_{0}$。约束 $D_{KL}(\pi_{\theta}||\pi_{0})$ 强迫策略保持接近初始分布。然而，随着训练的进行，最优策略 $\pi^{*}$ 可能与 $\pi_{0}$ 相距甚远，强迫 $D_{KL}(\pi_{\theta}||\pi_{0})$ 保持较小会阻碍达到 $\pi^{*}$，导致欠拟合，这对需要在初始化远离区域进行探索的长期优化来说过于严格。逐步KL：速度约束。逐步KL使用上一步的策略作为参考：$\pi_{ref} = \pi_{k-1}$，其中k表示优化步骤。该约束 $D_{KL}(\pi_{\theta}||\pi_{k-1})$ 作为速度限制，限制每一步的参数更新幅度：

$$
\| \nabla_ {\theta} D _ {K L} (\pi_ {\theta} | | \pi_ {k - 1}) \| \propto \| \boldsymbol {\mu} _ {\theta} - \boldsymbol {\mu} _ {k - 1} \| / \Sigma_ {t},\tag{12}
$$

确保平滑的局部过渡。然而，仅仅进行速度控制只限制了 $\nabla_{\theta}$（更新方向）的幅度，但并未限制从初始参数 $\|\theta_{k}-\theta_{0}\|$ 的累计位移。这会导致无界漂移：策略可能缓慢但持续地远离流形，最终导致性能下降或奖励黑客攻击。'周期性移动 KL：通过动态信任区域进行位置控制。为了抵抗漂移同时保持可塑性，我们引入周期性移动 KL，使用定期更新的参考策略 $\pi_{ref} = \pi_{k-N}$，其中

![](images/11.jpg)  

场景开始于一个中景、低角度拍摄的空旷红色跑道上的青少年男孩，夕阳映照在他身上……

![](images/12.jpg)  

……艾萨克·牛顿……坐在一棵粗糙的苹果树下……一个成熟的红苹果……伴随着清脆的“咚”声落在牛顿的头顶……

![](images/13.jpg)  

场景开启时，是一幅震撼的广角镜头……五个孩子，一组多样化的男孩和女孩……在辽阔的田野上欢快地奔跑。

Figure 6. Qualitative comparison against baselines. Three prompts illustrate our core gains: (Top) Reduced temporal jitter while preserving accurate visual contents; (Middle) Enhanced alignment and photorealism under occlusion and lighting changes; (Bottom) Stronger semantic alignment with consistent prompt matching across frames.

N 是更新间隔。每经过 N 次优化步骤，我们更新参考模型：$\pi_{ref} \leftarrow \pi_{\theta}$，形成重置锚机制。这使得模型能够在 N 步内进行局部探索，然后将新位置确立为安全区域：

$$
D _ {K L} (\pi_ {\theta} | | \pi_ {r e f \_ N}) = \frac {(\pmb {\mu} _ {\theta} - \pmb {\mu} _ {r e f \_ N}) ^ {2}}{2 \Sigma_ {t} ^ {2}},\tag{13}
$$

其中 $\mu_{ref\_N}$ 是从参考模型更新 N 步前的平均预测。这创建了一个动态信任区域，定期重置安全区，类似于 TRPO（Schulman 等，2015）的一种多阶段松弛版本，使模型能够逐步攀升奖励分布（可塑性），同时保持在有效分布（稳定性）之内。双重 KL：位置-速度控制器。我们将这两种机制结合成一个双重 KL 目标，以提供位置和速度控制：

$$
\mathcal {L} _ {K L} = \beta_ {p o s} \cdot D _ {K L} (\pi_ {\theta} | | \pi_ {r e f \_ N}) + \beta_ {v e l} \cdot D _ {K L} (\pi_ {\theta} | | \pi_ {k - 1}),\tag{14}
$$

其中 $\beta_{pos}$ 和 $\beta_{vel}$ 是权重系数。位置项 $D_{KL}(\pi_{\theta}||\pi_{ref\_N})$ 提供了主要的方向锚点，通过限制策略保持在与最近有效分布的合理距离内，从而防止长期漂移。速度项 $D_{KL}(\pi_{\theta}||\pi_{k-1})$ 作为阻尼因子，平滑瞬时更新并防止突然的策略变化。在实际操作中，我们使用来自推演阶段的对数概率差异计算逐步的 KL 散度：

$$
D _ {K L} (\pi_ {\theta} | | \pi_ {k - 1}) \approx \mathbb {E} [ \log \pi_ {k - 1} (\mathbf {x} _ {t - 1} | \mathbf {x} _ {t}) - \log \pi_ {\theta} (\mathbf {x} _ {t - 1} | \mathbf {x} _ {t}) ],\tag{15}
$$

期望是针对使用先前策略 $\pi_{k-1}$ 生成的样本进行计算的。完整的 SAGE-GRPO 目标函数结合了 GRPO 策略损失、时间均衡和双重 KL 正则化，详见附录 A.6。

## 4. 实验

## 4.1. 实验设置

实现细节。我们在 HunyuanVideo 1.5 (Kong et al., 2024) 上进行所有实验，GPU 每次批量大小为 2，梯度累积步数为 4（有效批量大小为 8）。每个视频包含 81 帧，我们沿着扩散路径每 20 次采样步骤应用 GRPO 更新。根据 (Liu et al., 2025b)，我们使用 VideoAlign (Liu et al., 2025c) 作为奖励模型，评估视觉质量 (VQ)、运动质量 (MQ) 和文本对齐 (TA)，总体奖励为 $R = w_{vq}S_{vq} + w_{mq}S_{mq} + w_{ta}S_{ta}$。我们将 SAGE-GRPO 与 DanceGRPO (Xue et al., 2025)、FlowGRPO (Liu et al., 2025b) 和 CPS (Wang & Yu, 2025) 进行比较。KL 正则化权重的调度范围为 $\lambda_{KL} \in [10^{-7}, 10^{-5}]$，具体见附录 A.6。

Table 2. Main Comparison on Video Generation Benchmarks. Comparison of SAGE-GRPO with baselines under two reward settings. The first row reports the original HunyuanVideo 1.5 performance. For each method, we report results without KL regularization (w/o KL) and with their Fixed KL constraints (w/ Fixed KL). For SAGE-GRPO, we demonstrate the w/ Dual Moving KL mechanism. Bold, underline, and gray indicate the best, second best, and third best results, computed across both settings (A+B).

<table><tr><td rowspan="2">Method</td><td rowspan="2">Configuration</td><td colspan="4">VideoAlign Metrics</td><td colspan="2">Visual Metrics</td></tr><tr><td>Overall</td><td>VQ</td><td>MQ</td><td>TA</td><td>CLIPScore</td><td>PickScore</td></tr><tr><td>HunyuanVideo 1.5 (Original)</td><td>-</td><td>0.0654</td><td>-0.7539</td><td>-0.5870</td><td>1.4063</td><td>0.5409</td><td>0.7397</td></tr><tr><td colspan="8">Setting A: Averaged Rewards ( $w_{vq} = 1.0, w_{mq} = 1.0, w_{ta} = 1.0$ )</td></tr><tr><td rowspan="2">DanceGRPO</td><td>w/o KL</td><td>0.2768</td><td>-0.7589</td><td>-0.3852</td><td>1.4209</td><td>0.5386</td><td>0.7378</td></tr><tr><td>w/ Fixed KL</td><td>0.0979</td><td>-0.8077</td><td>-0.5091</td><td>1.4147</td><td>0.5403</td><td>0.7355</td></tr><tr><td rowspan="2">FlowGRPO</td><td>w/o KL</td><td>0.2733</td><td>-0.7151</td><td>-0.5286</td><td>1.5170</td><td>0.5443</td><td>0.7394</td></tr><tr><td>w/ Fixed KL</td><td>0.1880</td><td>-0.6771</td><td>-0.5912</td><td>1.4563</td><td>0.5431</td><td>0.7407</td></tr><tr><td rowspan="2">CPS</td><td>w/o KL</td><td>0.6343</td><td>-0.4855</td><td>-0.4021</td><td>1.5219</td><td>0.5479</td><td>0.7412</td></tr><tr><td>w/ Fixed KL</td><td>0.0928</td><td>-0.7156</td><td>-0.5825</td><td>1.3908</td><td>0.5479</td><td>0.7369</td></tr><tr><td rowspan="3">SAGE-GRPO</td><td>w/o KL</td><td>0.4859</td><td>-0.6104</td><td>-0.4141</td><td>1.5104</td><td>0.5423</td><td>0.7360</td></tr><tr><td>w/ Fixed KL</td><td>0.2244</td><td>-0.7438</td><td>-0.5320</td><td>1.5001</td><td>0.5446</td><td>0.7382</td></tr><tr><td>w/ Dual Mov KL</td><td>0.2173</td><td>-0.7881</td><td>-0.4249</td><td>1.4303</td><td>0.5430</td><td>0.7452</td></tr><tr><td colspan="8">Setting B: Alignment-Focused ( $w_{vq} = 0.5, w_{mq} = 0.5, w_{ta} = 1.0$ )</td></tr><tr><td rowspan="2">DanceGRPO</td><td>w/o KL</td><td>-0.2172</td><td>-0.8854</td><td>-0.6218</td><td>1.2901</td><td>0.5439</td><td>0.7352</td></tr><tr><td>w/ Fixed KL</td><td>0.1290</td><td>-0.7739</td><td>-0.5083</td><td>1.4112</td><td>0.5452</td><td>0.7276</td></tr><tr><td rowspan="2">FlowGRPO</td><td>w/o KL</td><td>0.4773</td><td>-0.5671</td><td>-0.4731</td><td>1.5175</td><td>0.5403</td><td>0.7349</td></tr><tr><td>w/ Fixed KL</td><td>0.2103</td><td>-0.6654</td><td>-0.5506</td><td>1.4263</td><td>0.5427</td><td>0.7408</td></tr><tr><td rowspan="2">CPS</td><td>w/o KL</td><td>0.3694</td><td>-0.6650</td><td>-0.5325</td><td>1.5669</td><td>0.5479</td><td>0.7311</td></tr><tr><td>w/ Fixed KL</td><td>0.3705</td><td>-0.6121</td><td>-0.4787</td><td>1.4613</td><td>0.5458</td><td>0.7364</td></tr><tr><td rowspan="3">SAGE-GRPO</td><td>w/o KL</td><td>-0.1222</td><td>-0.8720</td><td>-0.6046</td><td>1.3544</td><td>0.5404</td><td>0.7357</td></tr><tr><td>w/ Fixed KL</td><td>0.2857</td><td>-0.7062</td><td>-0.4425</td><td>1.4344</td><td>0.5414</td><td>0.7377</td></tr><tr><td>w/ Dual Mov KL</td><td>0.8066</td><td>-0.4765</td><td>-0.2384</td><td>1.5216</td><td>0.5484</td><td>0.7420</td></tr></table>

## 4.2. 主要结果

我们考虑了两种奖励配置（表2）：平均奖励（$w_{vq} = 1.0$，$w_{mq} = 1.0$，$w_{ta} = 1.0$）和对齐优先奖励（$w_{vq} = 0.5$，$w_{mq} = 0.5w_{ta} = 1.0$）。所有奖励使用原始的VideoAlign模型作为冻结的评估者（没有奖励模型微调），这确保了方法之间的一致评估。由于当前的视频GRPO基线在工程优化上存在重大差异，直接重用它们会将算法效果与基础设施选择混淆。为了获得公平的比较，我们在HunyuanVideo1.5上实现了一个统一的训练框架，所有方法共享基础设施，仅改变GRPO算法本身。在与Longcat-Video（Team等，2025）匹配的平均奖励设置下，添加KL正则化通常可以提高视觉表现，但会导致较差的奖励行为，我们将其归因于奖励模型中的奖励操控，正如之前的工作所讨论的（Li等，2025b）。我们比较了之前的方法和SAGE-GRPO在平均奖励和对齐优先奖励下的表现，并评估了有无KL正则化的变体，具体总结见表2。我们进一步研究了增加语义对齐权重如何减少奖励操控伪影。在对齐优先设置（设置B）中，具有双移动KL的SAGE-GRPO在整体、VQ、MQ和CLIPScore上达到了最佳性能，同时在TA上也接近最佳，整体上表2表明，强调对齐提供了更可靠的优化目标，并在奖励和视觉指标上带来了更稳定的提升。

## 4.3. 定性分析

我们提供了补充定量趋势的定性示例。图6突显了在连贯性、真实感和语义对齐方面相较于基线的改善，特别是对于需要精确物体交互和长距离运动的提示。附录图10中展示了与文本提示中的情感描述更好对齐的额外视觉比较。

## 4.4. 用户研究

为了验证我们的自动评估指标，我们针对32个提示与29名评估者进行了用户偏好研究，比较了SAGE-GRPO与基线模型（均在迭代次数100、采样步长40、设置B下）的表现，评估维度包括视觉质量、运动质量和语义一致性。表3报告了SAGE-GRPO与每个基线模型的成对胜率。

![](images/14.jpg)  
(a) VQ reward

![](images/15.jpg)  
(b) MQ reward

![](images/16.jpg)  
(c) TA reward  
Figure 7. KL weight ablation on VideoAlign rewards. Comparison of three KL weight schedules: fixed $10^{-5}$ (green), two-stage $10^{-7} \rightarrow 10^{-5}$ (red), and two-stage $10^{-7} \rightarrow 10^{-6}$ (yellow). The two-stage schedule $10^{-7} \rightarrow 10^{-5}$ achieves the strongest and most consistent gains across VQ, MQ, and TA, supporting gradually increasing $\lambda_{KL}$ to tighten the trust region (Appendix A.6).

Table 3. User Preference Study. Win rates of SAGE-GRPO against baselines. Results indicate a strong human preference for our method, especially in Motion Quality, confirming that automatic metrics align with perceptual quality.

<table><tr><td>SAGE-GRPO vs.</td><td>Visual Quality</td><td>Motion Quality</td><td>Semantic Alignment</td></tr><tr><td>DanceGRPO</td><td>85.9%</td><td>75.8%</td><td>79.2%</td></tr><tr><td>FlowGRPO</td><td>83.8%</td><td>79.2%</td><td>71.9%</td></tr><tr><td>CPS</td><td>80.2%</td><td>70.8%</td><td>67.9%</td></tr></table>

平均奖励

## 4.5.1. 时间梯度均衡器的影响

## 4.5. 消融实验

## 4.5.2. KL 策略消融

为了评估第3.2.1节中时间梯度均衡器的有效性，我们比较了在三种SDE形式和CPS下有无每步平衡的训练动态。图3显示了基线和我们的方法的整体VideoAlign奖励曲线。接下来，我们研究第3.2.2节中提出的不同KL策略的效果。图8报告了四种KL策略的平均奖励和标准差，附录图11和图12则提供了定性比较。图8a显示，双移动KL在收敛速度和最终奖励方面始终优于其他变体，同时避免了激进逐步更新中观察到的崩溃现象。图8b显示，移动KL最初探索速度较快，但探索逐渐减弱；而双移动KL则保持较高的稳定探索，验证了公式(14)中位置-速度控制器的解释。

## 4.5.3. KL 权重敏感性

我们比较了三种KL权重计划：固定的 $10^{-5}$，两阶段的 $10^{-7} \rightarrow 10^{-5}$，以及温和的 $10^{-7} \rightarrow 10^{-6}$。图7显示，两阶段计划在VQ、MQ和TA上产生了更高的奖励和更平滑的轨迹，这与逐渐增加 $\lambda_{KL}$ 以收紧信任区域的做法一致。实施细节见附录A.6。

Figure 8. KL strategy ablation. (a) Dual Moving KL achieves the highest and most stable reward, supporting the position-velocity control interpretation (Equation (14)). (b) Moving KL attains high exploration in early training steps but the exploration level drops in later stages. Dual Moving KL maintains a higher and more stable exploration level throughout training.  
![](images/17.jpg)

(b) Std (exploration)  
![](images/18.jpg)

## 5. 结论

我们提出了 SAGE-GRPO，这是一个面向流形的稳定强化学习视频生成框架。核心挑战在于设计尊重流形结构的探索策略，使每一步探索都停留在流形的邻域内，而不是漂移到高噪声区域。在微观层面上，我们推导出一个精确的流形感知随机微分方程（SDE），使探索噪声更接近流动轨迹，并引入一个梯度范数均衡器，以规范各时间步的优化压力。在宏观层面上，我们提出了一种双信任区域机制，将位置和速度控制相结合，以减少流形外的局部最优解，同时实现持续的可塑性。在 Hunyuan-Video1.5 上进行的实验以及 VideoAlign 奖励显示了相对于强基线的一致性改进，并通过消融实验验证了每个组件的贡献。

## 影响声明

本文提出了一种更稳定的强化学习文本到视频生成模型对齐的方法。通过在固定奖励模型下改善时间一致性和文本对齐，我们的工作可能增强依赖可控视频合成的创意工具、科学传播和教育内容。同时，更强大的视频生成系统可能加剧对虚假信息、深度伪造、偏见或有害内容以及大规模训练和采样的计算成本等现有担忧。我们的实验在现有模型和评估器的研究环境中进行，用户研究涉及29名自愿评估者对32个提示进行评分，比较SAGE-GRPO与基准在视觉质量、动作质量和语义对齐方面的表现；不收集个人数据，但任何未来的部署应包括内容审核、数据集审计和人类监督等保障措施，以降低这些风险。

## References

Achiam, J., Adler, S., Agarwal, S., Ahmad, L., Akkaya, I., Aleman, F. L., Almeida, D., Altenschmidt, J., Altman, S., Anadkat, S., et al. Gpt-4 technical report. arXiv preprint arXiv:2303.08774, 2023.

Black, K., Janner, M., Du, Y., Kostrikov, I., and Levine, S. Training diffusion models with reinforcement learning. arXiv preprint arXiv:2305.13301, 2023.

Fan, Y., Watkins, O., Du, Y., Liu, H., Ryu, M., Boutilier, C., Abbeel, P., Ghavamzadeh, M., Lee, K., and Lee, K. Dpok: Reinforcement learning for fine-tuning text-to-image diffusion models. Advances in Neural Information Processing Systems, 36:79858–79885, 2023.

Gambashidze, A., Kulikov, A., Sosnin, Y., and Makarov, I. Aligning diffusion models with noise-conditioned perception. arXiv preprint arXiv:2406.17636, 2024.

Gao, Y., Guo, H., Hoang, T., Huang, W., Jiang, L., Kong, F., Li, H., Li, J., Li, L., Li, X., et al. Seedance 1.0: Exploring the boundaries of video generation models. arXiv preprint arXiv:2506.09113, 2025.

Guo, D., Yang, D., Zhang, H., Song, J., Zhang, R., Xu, R., Zhu, Q., Ma, S., Wang, P., Bi, X., et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. arXiv preprint arXiv:2501.12948, 2025.

He, D., Feng, G., Ge, X., Niu, Y., Zhang, Y., Ma, B., Song, G., Liu, Y., and Li, H. Neighbor grupo: Contrastive ode policy optimization aligns flow models. arXiv preprint arXiv:2511.16955, 2025.

Ho, J., Jain, A., and Abbeel, P. Denoising diffusion probabilistic models. Advances in neural information processing systems, 33:6840–6851, 2020.

Huang, T., Jiang, G., Ze, Y., and Xu, H. Diffusion reward: Learning rewards via conditional video diffusion. In European Conference on Computer Vision, pp. 478–495. Springer, 2024.

Jia, Z., Nan, Y., Zhao, H., and Liu, G. Reward fine-tuning two-step diffusion models via learning differentiable latent-space surrogate reward. In Proceedings of the Computer Vision and Pattern Recognition Conference, pp. 12912–12922, 2025.

Jiang, D., Liu, D., Wang, Z., Wu, Q., Li, L., Li, H., Jin, X., Liu, D., Li, Z., Zhang, B., et al. Distribution matching distillation meets reinforcement learning. arXiv preprint arXiv:2511.13649, 2025.

Jin, D., Xu, R., Zeng, J., Lan, R., Bai, Y., Sun, L., and Chu, X. Semantic context matters: Improving conditioning for autoregressive models. arXiv preprint arXiv:2511.14063, 2025.

Kong, W., Tian, Q., Zhang, Z., Min, R., Dai, Z., Zhou, J., Xiong, J., Li, X., Wu, B., Zhang, J., et al. Hunyuan-video: A systematic framework for large video generative models. arXiv preprint arXiv:2412.03603, 2024.

Lan, R., Bai, Y., Duan, X., Li, M., Jin, D., Xu, R., Sun, L., and Chu, X. Flux-text: A simple and advanced diffusion transformer baseline for scene text editing. arXiv preprint arXiv:2505.03329, 2025.

Li, J., Feng, W., Chen, W., and Wang, W. Y. Reward guided latent consistency distillation. arXiv preprint arXiv:2403.11027, 2024.

Li, J., Cui, Y., Huang, T., Ma, Y., Fan, C., Yang, M., and Zhong, Z. Mixgrpo: Unlocking flow-based grupo efficiency with mixed ode-sde. arXiv preprint arXiv:2507.21802, 2025a.

Li, R., Liang, Y., Ni, Z., Huang, H., Zhang, C., and Li, X. Growing with the generator: Self-paced grupo for video generation. arXiv preprint arXiv:2511.19356, 2025b.

Li, Y., Wang, Y., Zhu, Y., Zhao, Z., Lu, M., She, Q., and Zhang, S. Branchgrpo: Stable and efficient grpo with structured branching in diffusion models. arXiv preprint arXiv:2509.06040, 2025c.

Lin, Y., Lin, Z., Chen, H., Pan, P., Li, C., Chen, S., Wen, K., Jin, Y., Li, W., and Ding, X. Jarvisir: Elevating autonomous driving perception with intelligent image restoration. In Proceedings of the Computer Vision and Pattern Recognition Conference, pp. 22369–22380, 2025a.

Lin, Y., Lin, Z., Lin, K., Bai, J., Pan, P., Li, C., Chen, H., Wang, Z., Ding, X., Li, W., et al. Jarvisart: Liberating human artistic creativity via an intelligent photo retouching agent. arXiv preprint arXiv:2506.17612, 2025b.

Lin, Y., Wang, L., Lin, K., Lin, Z., Gong, K., Li, W., Lin, B., Li, Z., Zhang, S., Peng, Y., et al. Jarvisevo: Towards a self-evolving photo editing agent with synergistic editor-evaluator optimization. arXiv preprint arXiv:2511.23002, 2025c.

Lipman, Y., Chen, R. T., Ben-Hamu, H., Nickel, M., and Le, M. Flow matching for generative modeling. arXiv preprint arXiv:2210.02747, 2022.

Liu, H., Huang, H., Wang, J., Liu, C., Li, X., and Ji, X. Diversegrpo: Mitigating mode collapse in image generation via diversity-aware grupo. arXiv preprint arXiv:2512.21514, 2025a.

Liu, J., Liu, G., Liang, J., Li, Y., Liu, J., Wang, X., Wan, P., Zhang, D., and Ouyang, W. Flow-grpo: Training flow matching models via online rl. arXiv preprint arXiv:2505.05470, 2025b.

Liu, J., Liu, G., Liang, J., Yuan, Z., Liu, X., Zheng, M., Wu, X., Wang, Q., Xia, M., Wang, X., et al. Improving video generation with human feedback. arXiv preprint arXiv:2501.13918, 2025c.

Liu, X., Gong, C., and Liu, Q. Flow straight and fast: Learning to generate and transfer data with rectified flow. arXiv preprint arXiv:2209.03003, 2022.

Long, Z., Zheng, M., Feng, K., Zhang, X., Liu, H., Yang, H., Zhang, L., Chen, Q., and Ma, Y. Follow-your-shape: Shape-aware image editing via trajectory-guided region control. arXiv preprint arXiv:2508.08134, 2025.

Lu, Y., Zeng, Y., Li, H., Ouyang, H., Wang, Q., Cheng, K. L., Zhu, J., Cao, H., Zhang, Z., Zhu, X., et al. Reward forcing: Efficient streaming video generation with rewarded distribution matching distillation. arXiv preprint arXiv:2512.04678, 2025.

Ma, Y., Feng, K., Hu, Z., Wang, X., Wang, Y., Zheng, M., Wang, B., Wang, Q., He, X., Wang, H., et al. Controllable video generation: A survey. arXiv preprint arXiv:2507.16869, 2025.

Mi, X., Yu, W., Lian, J., Jie, S., Zhong, R., Liu, Z., Zhang, G., Zhou, Z., Xu, Z., Zhou, Y., et al. Video generation models are good latent reward models. arXiv preprint arXiv:2511.21541, 2025.

Nair, A., Gupta, A., Dalal, M., and Levine, S. Awac: Accelerating online reinforcement learning with offline datasets. arXiv preprint arXiv:2006.09359, 2020.

Schulman, J., Levine, S., Abbeel, P., Jordan, M., and Moritz, P. Trust region policy optimization. In International conference on machine learning, pp. 1889–1897. PMLR, 2015.

Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y., Wu, Y., et al. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300, 2024.

Shen, X., Li, Z., Yang, Z., Zhang, S., Zhang, Y., Li, D., Wang, C., Lu, Q., and Tang, Y. Directly aligning the full diffusion trajectory with fine-grained human preference. arXiv preprint arXiv:2509.06942, 2025.

Song, J., Meng, C., and Ermon, S. Denoising diffusion implicit models. International Conference on Learning Representations, 2020a.

Song, Y., Sohl-Dickstein, J. N., Kingma, D. P., Kumar, A., Ermon, S., and Poole, B. Score-based generative modeling through stochastic differential equations. International Conference On Learning Representations, 2020b.

Team, M. L., Cai, X., Huang, Q., Kang, Z., Li, H., Liang, S., Ma, L., Ren, S., Wei, X., Xie, R., et al. Longcat-video technical report. arXiv preprint arXiv:2510.22200, 2025.

Wallace, B., Dang, M., Rafailov, R., Zhou, L., Lou, A., Purushwalkam, S., Ermon, S., Xiong, C., Joty, S., and Naik, N. Diffusion model alignment using direct preference optimization. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 8228–8238, 2024.

Wan, T., Wang, A., Ai, B., Wen, B., Mao, C., Xie, C.-W., Chen, D., Yu, F., Zhao, H., Yang, J., et al. Wan: Open and advanced large-scale video generative models. arXiv preprint arXiv:2503.20314, 2025.

Wang, F. and Yu, Z. Coefficients-preserving sampling for reinforcement learning with flow matching. arXiv preprint arXiv:2509.05952, 2025.

Wang, F.-Y., Yang, L., Huang, Z., Wang, M., and Li, H. Rectified diffusion: Straightness is not your need in rectified flow. arXiv preprint arXiv:2410.07303, 2024.

Wu, B., Zou, C., Li, C., Huang, D., Yang, F., Tan, H., Peng, J., Wu, J., Xiong, J., Jiang, J., et al. Hunyuanvideo 1.5 technical report. arXiv preprint arXiv:2511.18870, 2025.

Xu, J., Liu, X., Wu, Y., Tong, Y., Li, Q., Ding, M., Tang, J., and Dong, Y. Imagereward: learning and evaluating human preferences for text-to-image generation. In Proceedings of the 37th International Conference on Neural Information Processing Systems, pp. 15903–15935, 2023.

Xu, J., Huang, Y., Cheng, J., Yang, Y., Xu, J., Wang, Y., Duan, W., Yang, S., Jin, Q., Li, S., et al. Visionreward: Fine-grained multi-dimensional human preference learning for image and video generation. arXiv preprint arXiv:2412.21059, 2024.

Xu, R., Jin, D., Bai, Y., Lan, R., Duan, X., Sun, L., and Chu, X. Scalar: Scale-wise controllable visual autoregressive learning. arXiv preprint arXiv:2507.19946, 2025.

Xue, Z., Wu, J., Gao, Y., Kong, F., Zhu, L., Chen, M., Liu, Z., Liu, W., Guo, Q., Huang, W., et al. Dancegrpo: Unleashing grupo on visual generation. arXiv preprint arXiv:2505.07818, 2025.

Yu, X., Bai, C., He, H., Wang, C., and Li, X. Regularized conditional diffusion model for multi-task preference alignment. Advances in Neural Information Processing Systems, 37:139968–139996, 2024.

Zhang, S., Zhang, Z., Dai, C., and Duan, Y. E-grpo: High entropy steps drive effective reinforcement learning for flow models. arXiv preprint arXiv:2601.00423, 2026.

Zhang, T., Da, C., Ding, K., Yang, H., Jin, K., Li, Y., Gao, T., Zhang, D., Xiang, S., and Pan, C. Diffusion model as a noise-aware latent reward model for step-level preference optimization. arXiv preprint arXiv:2502.01051, 2025.

Zheng, M., Xu, Y., Huang, H., Ma, X., Liu, Y., Shu, W., Pang, Y., Tang, F., Chen, Q., Yang, H., et al. Videogen-of-thought: Step-by-step generating multi-shot video with minimal manual intervention. arXiv preprint arXiv:2412.02259, 2024.

Zhou, Y., Ling, P., Bu, J., Wang, Y., Zang, Y., Wang, J., Niu, L., and Zhai, G. Fine-grained grupo for precise preference alignment in flow models. arXiv preprint arXiv:2510.01982, 2025.

## A. Appendix

## A.1. Derivation of Manifold-Aware SDE Variance

Derivation To enable stochastic exploration for GRPO, we need to convert the deterministic Rectified Flow ODE into a stochastic differential equation (SDE) that preserves the marginal probability distribution at each timestep. Recall the general form of a marginal-preserving SDE for flow matching:

$$
\mathrm{d} \mathbf {z} _ {t} = \left(\mathbf {v} _ {\theta} (\mathbf {x} _ {t}, t) - \frac {1}{2} \varepsilon_ {t} ^ {2} \mathbf {s} _ {\theta} (\mathbf {x} _ {t})\right) \mathrm{d} t + \varepsilon_ {t} \mathrm{d} \mathbf {w} _ {t},\tag{16}
$$

where $\varepsilon_{t}$ is the diffusion coefficient (a function of t), $w_{t}$ is a Brownian motion, and $\mathbf{s}_{\theta}(\mathbf{x}_{t}) \approx -(\mathbf{x}_{t} - \hat{\mathbf{x}}_{0}) / \sigma_{t}^{2}$ is the score function estimate. The Itô correction term $\frac{1}{2}\varepsilon_{t}^{2}\mathbf{s}_{\theta}(\mathbf{x}_{t})$ ensures that the SDE preserves the same marginal distribution as the deterministic ODE.

To discretize this SDE, we assume that $\mathbf{v}_{\theta}(\mathbf{x}_{t}, t)$ and $\mathbf{s}_{\theta}(\mathbf{x}_{t})$ remain approximately constant during the interval $[\sigma_{t+1}, \sigma_{t}]$ , where $\sigma_{t}$ is the noise level at timestep t. The key challenge is to compute the integrated variance $\Sigma_{t}$ for the stochastic term. We define:

$$
\Sigma_ {t} := \int_ {\sigma_ {t + 1}} ^ {\sigma_ {t}} \varepsilon_ {s} ^ {2} \mathrm{d} s.\tag{17}
$$

For Rectified Flow, we choose $\varepsilon_{t} = \eta\sqrt{\frac{\sigma_{t}}{1-\sigma_{t}}}$ to match the geometric structure of the flow trajectory, where $\eta$ is the exploration scaling factor. Substituting this form and integrating:

$$
\Sigma_ {t} = \int_ {\sigma_ {t + 1}} ^ {\sigma_ {t}} \eta^ {2} \frac {\sigma_ {s}}{1 - \sigma_ {s}} \mathrm{d} s\tag{18}
$$

$$
= \eta^ {2} \int_ {\sigma_ {t + 1}} ^ {\sigma_ {t}} \left(\frac {1}{1 - \sigma_ {s}} - 1\right) \mathrm{d} s\tag{19}
$$

$$
= \eta^ {2} \left[ - \log (1 - \sigma_ {s}) - \sigma_ {s} \right] _ {\sigma_ {t + 1}} ^ {\sigma_ {t}}\tag{20}
$$

$$
= \eta^ {2} \left[ - (\sigma_ {t} - \sigma_ {t + 1}) + \log \left(\frac {1 - \sigma_ {t + 1}}{1 - \sigma_ {t}}\right) \right].\tag{21}
$$

Taking the square root, we obtain the noise standard deviation:

$$
\Sigma_ {t} ^ {1 / 2} = \eta \sqrt {- (\sigma_ {t} - \sigma_ {t + 1}) + \log \left(\frac {1 - \sigma_ {t + 1}}{1 - \sigma_ {t}}\right)}.\tag{22}
$$

The logarithmic term $\log ((1 - \sigma_{t + 1}) / (1 - \sigma_t))$ accounts for the geometric contraction of the signal coefficient $(1 - \sigma_t)$ , which linear approximations fail to capture.

Applying Euler-Maruyama discretization with timestep $\Delta t = \sigma_{t} - \sigma_{t+1}$ , the discretized SDE becomes:

$$
\mathbf {x} _ {t + \Delta t} = \mathbf {x} _ {t} + \mathbf {v} _ {\theta} (\mathbf {x} _ {t}, t) \Delta t + \frac {\Sigma_ {t}}{2} \mathbf {s} _ {\theta} (\mathbf {x} _ {t}) + \Sigma_ {t} ^ {1 / 2} \pmb {\epsilon},\tag{23}
$$

where $\epsilon \sim \mathcal{N}(\mathbf{0},\mathbf{I})$ is the injected stochasticity. Note that $\Sigma_{t}$ is already the integrated variance over the interval $[\sigma_{t + 1},\sigma_t]$ , so the stochastic term uses $\Sigma_t^{1 / 2}$ directly without an additional $\sqrt{\Delta t}$ factor.

Problem Formulation. Let the noise level at timestep t be $\sigma_{t}$ . In a Rectified Flow setting, the trajectory connects pure noise ( $\sigma = 1$ ) to data ( $\sigma = 0$ ). We aim to find the precise variance $\Sigma_{t}$ required for the stochastic step such that the marginal distribution is preserved up to the second order.

Let $\Delta \sigma = \sigma_{t} - \sigma_{t + 1} > 0$ . We analyze the terms inside the square root of our proposed Eq. 7. Let $V_{t}$ denote the variance term:

$$
V _ {t} = - (\sigma_ {t} - \sigma_ {t + 1}) + \log \left(\frac {1 - \sigma_ {t + 1}}{1 - \sigma_ {t}}\right)\tag{24}
$$

Taylor Expansion Analysis. First, we express the logarithmic term using $\Delta\sigma$ :

$$
\log \left(\frac {1 - \sigma_ {t + 1}}{1 - \sigma_ {t}}\right) = \log \left(\frac {1 - (\sigma_ {t} - \Delta \sigma)}{1 - \sigma_ {t}}\right) = \log \left(1 + \frac {\Delta \sigma}{1 - \sigma_ {t}}\right)\tag{25}
$$

Let $x = \frac{\Delta\sigma}{1 - \sigma_t}$ . Since step sizes are small, $|x| < 1$ . We apply the Taylor expansion $\log(1 + x) \approx x - \frac{x^2}{2} + \mathcal{O}(x^3)$ :

$$
\log \left(1 + \frac {\Delta \sigma}{1 - \sigma_ {t}}\right) \approx \frac {\Delta \sigma}{1 - \sigma_ {t}} - \frac {1}{2} \left(\frac {\Delta \sigma}{1 - \sigma_ {t}}\right) ^ {2}\tag{26}
$$

Substituting this back into $V_{t}$ :

$$
V _ {t} \approx - \Delta \sigma + \left(\frac {\Delta \sigma}{1 - \sigma_ {t}} - \frac {1}{2} \frac {\Delta \sigma^ {2}}{(1 - \sigma_ {t}) ^ {2}}\right)\tag{27}
$$

$$
= \Delta \sigma \left(\frac {1}{1 - \sigma_ {t}} - 1\right) - \frac {1}{2} \frac {\Delta \sigma^ {2}}{(1 - \sigma_ {t}) ^ {2}}\tag{28}
$$

$$
= \Delta \sigma \left(\frac {\sigma_ {t}}{1 - \sigma_ {t}}\right) - \mathcal {O} (\Delta \sigma^ {2})\tag{29}
$$

The leading term $\Delta \sigma \frac{\sigma_t}{1 - \sigma_t}$ represents the ideal variance scaling for a geometric schedule, which linear approximations fail to capture.

## A.2. Standard Deviation Comparison: Ours vs. FlowGRPO

Figure 9 compares the noise standard deviation per step between our precise SDE and FlowGRPO under three parameterization regimes to understand how different noise handling strategies affect exploration behavior.

Regime (a): Both methods using FlowGRPO's $\sigma$ schedule. When both methods use FlowGRPO's default $\sigma$ schedule (where $\sigma_{t}$ is set to $\sigma_{\mathrm{max}}$ at early steps), our precise SDE exhibits near-zero standard deviation at the first step. This occurs because our method computes noise variance via integration: $\Sigma_{t} = \int_{\sigma_{t + 1}}^{\sigma_{t}}\varepsilon_{s}^{2}\mathrm{d}s$ . When both endpoints are equal ( $\sigma_{t} = \sigma_{t + 1} = \sigma_{\mathrm{max}}$ ), the integration interval collapses, and the logarithmic term $\log ((1 - \sigma_{t + 1}) / (1 - \sigma_t))$ evaluates to zero, yielding $\Sigma_{t}\approx 0$ . This demonstrates that our integral-based formulation is sensitive to the $\sigma$ schedule and requires proper boundary handling.

Regime (b): Both methods using aggressive clamping at $1 - 3 \times 10^{-3}$ . When both methods apply the same clamping threshold $(1 - \sigma) \geq 3 \times 10^{-3}$ (equivalently, $\sigma \leq 1 - 3 \times 10^{-3}$ ), FlowGRPO exhibits explosive behavior at the first step, with standard deviation reaching values around 3.0. This instability arises because FlowGRPO's noise computation involves a ratio $\sigma / (1 - \sigma)$ ; when $(1 - \sigma)$ is clamped to a small constant while $\sigma$ remains large, the denominator becomes artificially small, causing the ratio to explode. In contrast, our precise SDE maintains stable and controlled standard deviation throughout, starting around 1.0 and decaying smoothly, demonstrating that our manifold-aware formulation inherently handles low-noise regimes more robustly.

Regime (c): Each method using its default implementation. Under their respective default configurations, FlowGRPO uses its standard $\sigma$ schedule, while our method applies clamping at $(1 - \sigma) \geq 3 \times 10^{-3}$ . Our method maintains a lower standard deviation than FlowGRPO across most of the diffusion trajectory, particularly in later steps. This demonstrates that our precise SDE effectively reduces injected noise magnitude, leading to more refined exploration along the data manifold.

Across all three regimes, our method consistently achieves smaller or more stable standard deviation than FlowGRPO. This supports the main-figure narrative (Figure 1): we remove unnecessary high-frequency noise energy in high-noise regions, enabling more precise exploration that stays closer to the data manifold. This behavior aligns with the micro-level exploration design of our SDE in Section 3.2.1.

## A.3. Theoretical Gradient Norm Analysis

Here we derive the relationship between the gradient norm and the noise schedule. For a Gaussian policy $\pi(\mathbf{x}_{t-1}|\mathbf{x}_{t})=\mathcal{N}(\mu_{\theta},\Sigma_{t}\mathbf{I})$ , the gradient of the log-probability with respect to the drift parameter $\mu_{\theta}$ is:

$$
\nabla_ {\mu} \log \pi = \frac {\mathbf {x} _ {s a m p l e} - \mu_ {\theta}}{\Sigma_ {t}}\tag{30}
$$

![](images/19.jpg)

![](images/20.jpg)  
(a) Both using FlowGRPO's $\sigma$ schedule.

![](images/21.jpg)  
(b) Both clamped at $1 - 3 \times 10^{-3}$ .  
(c) Each using default implementation.

Figure 9. Step-wise std comparison: our precise SDE vs. FlowGRPO. (a) When both use FlowGRPO's $\sigma$ schedule, our integral-based formulation yields near-zero std at the first step due to equal endpoints. (b) When both are clamped at $(1 - \sigma) \geq 3 \times 10^{-3}$ , FlowGRPO explodes at step 1, while ours remains stable. (c) Under default implementations, ours maintains lower std across most steps. This supports that we remove ineffective high-frequency noise and explore more precisely along the manifold (Section 3.2.1).

Since $\mathbf{x}_{sample} \sim \mathcal{N}(\mu_{\theta}, \Sigma_{t})$ , the expected norm is proportional to the standard deviation of the noise:

$$
\mathbb {E} [ | | \nabla_ {\mu} \log \pi | | ] \propto \frac {\sqrt {\Sigma_ {t}}}{\Sigma_ {t}} = \frac {1}{\sqrt {\Sigma_ {t}}}\tag{31}
$$

Given our derived Manifold-Aware variance $\Sigma_{t} \approx \eta^{2}\Delta\sigma\frac{\sigma_{t}}{1-\sigma_{t}}$ , the gradient norm scales as:

$$
\| \nabla \| \propto \sqrt {\frac {1 - \sigma_ {t}}{\sigma_ {t} \Delta \sigma}}\tag{32}
$$

This confirms that as $\sigma_{t} \rightarrow 0$ (low noise), the gradient norm explodes, necessitating our proposed Gradient Equalizer.

## A.4. GRPO Reward and Advantage Details

Here we provide the implementation-aligned definitions of reward composition and the group-normalized advantage used in Equation (4). Following VideoAlign (Liu et al., 2025c), we construct a composite reward for a generated video $x_{0}$ :

$$
R (\mathbf {x} _ {0}) = w _ {v q} S _ {v q} (\mathbf {x} _ {0}) + w _ {m q} S _ {m q} (\mathbf {x} _ {0}) + w _ {t a} S _ {t a} (\mathbf {x} _ {0}),\tag{33}
$$

where $S_{vq}$ , $S_{mq}$ , and $S_{ta}$ score visual quality, motion quality, and text alignment, and $w_{vq}$ , $w_{mq}$ , $w_{ta}$ are fixed scalar weights. Given a prompt c, GRPO samples a group of G rollouts $\{\mathbf{x}_{0}^{(i)}\}_{i=1}^{G}$ and computes rewards $r_{i}=R(\mathbf{x}_{0}^{(i)})$ . We use the group mean and standard deviation as a baseline:

$$
\mu_ {R} = \frac {1}{G} \sum_ {j = 1} ^ {G} r _ {j}, \quad \sigma_ {R} = \sqrt {\frac {1}{G} \sum_ {j = 1} ^ {G} (r _ {j} - \mu_ {R}) ^ {2}},\tag{34}
$$

and define the normalized advantage:

$$
A _ {i} = \frac {r _ {i} - \mu_ {R}}{\sigma_ {R} + \epsilon},\tag{35}
$$

where $\epsilon$ is a small constant for numerical stability.

## A.5. Temporal Gradient Equalizer: Derivation of $\mathcal{N}_t$

We outline how to obtain a per-timestep gradient scale proxy $N_{t}$ that is compatible with the SDE transition used in Section 3.2.1. Consider a Gaussian transition $\pi(\mathbf{x}_{t-1} \mid \mathbf{x}_{t}) = \mathcal{N}(\boldsymbol{\mu}_{\theta}, \Sigma_{t}\mathbf{I})$ parameterized through the network output (e.g., velocity/denoiser prediction) and a noise variance $\Sigma_{t}$ determined by the chosen SDE. The log-probability gradient with respect to the mean parameter satisfies:

$$
\nabla_ {\pmb {\mu}} \log \pi = \frac {\mathbf {x} _ {s a m p l e} - \pmb {\mu} _ {\theta}}{\Sigma_ {t}}.\tag{36}
$$

![](images/22.jpg)

Prompt: ...a teenage boy sitting alone in a brightly lit coffee shop,...After savoring the taste, he gently lowers the mug back onto its saucer without a sound. He turns his head slightly, ...with a calm, contemplative expression.  
![](images/23.jpg)  
Prompt: ...An older, white-haired chef in a professional kitchen. His face, etched with lines of fatigue, is illuminated by a single source of side lighting, casting deep shadows that accentuate his somber mood....  
Figure 10. Qualitative comparison highlighting emotional alignment. Two prompts illustrate SAGE-GRPO's ability to better align with emotional descriptions: (Top) A teenage boy in a coffee shop, where SAGE-GRPO captures the "calm, contemplative expression" and gentle motion of lowering the mug, while baselines show neutral expressions and abrupt movements. (Bottom) An older chef in a kitchen, where SAGE-GRPO consistently renders the "lines of fatigue" and "somber mood" through deep side-lighting shadows, while baselines fail to convey the intended emotional depth. Our manifold-aware exploration enables precise alignment with subtle emotional and action cues.

Since $\mathbf{x}_{sample} - \boldsymbol{\mu}_{\theta}\sim \mathcal{N}(\mathbf{0},\Sigma_t\mathbf{I})$ , its magnitude is $\mathcal{O}(\Sigma_t^{1 / 2})$ in expectation, yielding the inverse relationship:

$$
\mathbb {E} \big [ \| \nabla_ {\pmb {\mu}} \log \pi \| \big ] \propto \frac {1}{\Sigma_ {t} ^ {1 / 2}}.\tag{37}
$$

In practice, the network does not directly parameterize $\mu_{\theta}$ ; instead, $\mu_{\theta}$ is obtained by composing the network prediction with the SDE/solver update rule, introducing an additional sensitivity factor. Let $\lambda_{t}$ denote the scalar sensitivity from the solver mapping (details depend on the SDE type and discretization). We use the proxy:

$$
\mathcal {N} _ {t} = \frac {\lambda_ {t}}{\Sigma_ {t} ^ {1 / 2}},\tag{38}
$$

and define the Temporal Gradient Equalizer (Equation (9)) as a robust normalization:

$$
S _ {t} = \frac {\mathrm{Median} (\{\mathcal {N} _ {\tau} \} _ {\tau = 1} ^ {T})}{\mathcal {N} _ {t} + \epsilon}.\tag{39}
$$

This produces approximately uniform gradient scales across timesteps, aligning with the empirical observation in Figure 4 and the training-curve improvement in Figure 3.

## A.6. SAGE-GRPO Objective and Adaptive KL Weighting

We provide the complete objective used in SAGE-GRPO, combining GRPO, the Temporal Gradient Equalizer, and Dual KL regularization, together with a principled schedule for the overall KL coefficient. At each optimization step, we sample a group of G rollouts and compute advantages $\{A_{i}\}_{i=1}^{G}$ as in Appendix A.4.

Dual KL regularizer. We use two reference policies to implement a position–velocity controller in policy space (Section 3.2.2). The regularizer is

$$
\mathcal {L} _ {K L} = \beta_ {p o s} \cdot D _ {K L} (\pi_ {\theta} \| \pi_ {r e f \_ N}) + \beta_ {v e l} \cdot D _ {K L} (\pi_ {\theta} \| \pi_ {k - 1}),\tag{40}
$$

where $\pi_{k-1}$ is the previous policy and $\pi_{ref\_N}$ is a periodically refreshed anchor. The term $D_{KL}(\pi_{\theta}\|\pi_{k-1})$ constrains the instantaneous update (velocity control), while $D_{KL}(\pi_{\theta}\|\pi_{ref\_N})$ constrains the cumulative displacement from the anchor (position control). This separation is important for long-horizon training: velocity-only constraints can still accumulate drift, whereas a single fixed anchor can be overly restrictive.

Adaptive KL weighting. We interpret the overall KL coefficient $\lambda_{KL}$ as a Lagrange multiplier associated with a trust-region constraint $\mathbb{E}[D_{KL}(\pi_{\theta}\|\pi_{ref})] \leq \delta$ . Instead of fixing $\lambda_{KL}$ , we adapt it online so that the realized KL remains close to a target scale, analogous in spirit to adaptive behavior regularization in AWAC (Nair et al., 2020), where a temperature parameter is adapted from advantage statistics.

Warm-up (two-stage increase). Let $\lambda_{min} = 10^{-7}$ and $\lambda_{max} = 10^{-5}$ denote the minimum and maximum KL coefficients. During the first K = 100 optimization steps, we use a linear warm-up:

$$
\lambda_ {K L} (k) = \lambda_ {\min} + (\lambda_ {\max} - \lambda_ {\min}) \cdot \frac {k}{K}, \qquad k \leq K,\tag{41}
$$

which corresponds to the two-stage schedules reported in Figure 7. This design keeps the trust region weak early to avoid underfitting, and gradually strengthens it as the policy improves.

Conservative feedback control. After warm-up, we apply a proportional feedback update based on the recent KL history, similar to the P-term of a PID controller. Let $\bar{D}_{KL}$ be the mean of the last H = 10 observed KL values and let $D_{target}$ be the desired KL scale. We define the KL error $e_{KL} = \bar{D}_{KL} - D_{target}$ and update

$$
\lambda_ {K L} \leftarrow \left\{ \begin{array}{l l} 0. 9   \lambda_ {K L}, & \bar {D} _ {K L} > (1 + 0. 5)   D _ {t a r g e t}, \\ 1. 1   \lambda_ {K L}, & \bar {D} _ {K L} <   (1 - 0. 5)   D _ {t a r g e t}, \\ \lambda_ {K L}, & \text { otherwise }, \end{array} \right. \quad \lambda_ {K L} \in [ \lambda_ {\min}, \lambda_ {\max} ],\tag{42}
$$

where clipping enforces the same bounds as the warm-up stage. Intuitively, if the empirical KL is much larger than $D_{target}$ , the controller reduces $\lambda_{KL}$ to relax the constraint; if it is much smaller, the controller increases $\lambda_{KL}$ to tighten the trust region. This combination of warm-up and feedback control stabilizes the effective trust-region radius and explains the smooth reward trajectories observed in Figure 7.

Full SAGE-GRPO loss. Combining GRPO, the Temporal Gradient Equalizer, and the adaptively weighted Dual KL regularizer yields:

$$
\boxed {\mathcal {L} _ {S A G E - G R P O} (\theta) = - \frac {1}{G} \sum_ {i = 1} ^ {G} A _ {i} \cdot \sum_ {t = 1} ^ {T} S _ {t} \cdot \log \pi_ {\theta} (\mathbf {x} _ {t - 1} ^ {(i)} \mid \mathbf {x} _ {t} ^ {(i)}, \mathbf {c}) - \lambda_ {K L} \cdot \mathcal {L} _ {K L}.}\tag{43}
$$

## A.7. Additional Qualitative Results

We include additional qualitative visualizations to complement the quantitative experiments in Section 4. Figure 10 demonstrates SAGE-GRPO's superior ability to align with emotional descriptions in text prompts, capturing subtle facial expressions and mood cues that baselines often miss.

To further validate the effectiveness of different KL strategies discussed in Section 3.2.2, we provide qualitative comparisons across five variants: no KL regularization, Fixed KL (anchored to the initial model $\pi_{0}$ ), Step-wise KL (velocity control only), Moving KL (position control only), and Dual Moving KL (combining both position and velocity control). Figures 11 and 12 show that Dual Moving KL consistently produces more realistic details, better temporal consistency, and stronger alignment with prompt descriptions compared to other KL strategies, which aligns with the quantitative findings in Section 4.2.

![](images/24.jpg)  
Prompt: ...The soldier's features are etched with fatigue and grime; their skin pale against the dark dirt and sweat, their eyes hollow and bloodshot, their chins darkened by the rough stubble of days past...take a slow, measured sip, their throats noticeably moving as they swallow, and a look of desperate relief crosses their faces before they close their eyes.

Figure 11. KL strategy ablation: qualitative comparison (Case 1). Visual comparison across different KL strategies (no KL, Fixed KL, Step-wise KL, Moving KL, Dual Moving KL) on a prompt describing a fatigued soldier. Dual Moving KL produces more realistic facial details, better dirt and grime rendering, and maintains temporal consistency across frames compared to other variants.  
![](images/25.jpg)  
Prompt: ...A canning workshop is completely engulfed in a spreading fire, the entire scene rendered in the turbulent, emotional style of Vincent van Gogh. The flames, composed of thick, swirling, heavy brushstrokes of blazing yellow and fiery orange...Below, panicked workers are depicted not as individuals but as forms of pure movement and terror; their bodies are captured in a frantic, vibrant, chaotic jumble of colors.

Figure 12. KL strategy ablation: qualitative comparison (Case 2). Additional visual comparison demonstrating how different KL strategies affect generation quality. Dual Moving KL consistently achieves better photorealism and alignment with prompt descriptions compared to alternatives, validating the position-velocity control mechanism discussed in Section 3.2.2.