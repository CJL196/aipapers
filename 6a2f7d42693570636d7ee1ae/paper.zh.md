# ChordEdit：一步低能耗图像编辑传输

梁思璐 $^{1}$ , 许航辰 $^{2}$ , 闵哲郭 $^{1}$ , 李士初 $^{3}$ , 王敬超 $^{4}$ , 施扬 $^{1\dagger}$ $^{1}$ 广东工业大学 $^{2}$ 惠州学院 $^{3}$ 深圳大学 $^{4}$ 北京大学 † 通讯作者：sudo.shiyang@gmail.com 项目页面：https://chordedit.github.io

![img-0.jpeg](images/1.jpeg)
Figure 1. ChordEdit. These examples demonstrate our model agnostic, training-free and inversion-free method operating on fast generative models. ChordEdit mitigates the failures of naive single-step editing by deriving a stable, low-energy control field based on optimal transport theory. This field's stability permits a single, large integration step, facilitating precise edits that preserve non-edited regions. Results shown use SD-Turbo (top two rows) and SwiftBrush-v2 (bottom row). Labels indicate the desired semantic change.

# 摘要

一体化文本到图像（T2I）模型的出现提供了前所未有的合成速度。然而，它们在文本引导的图像编辑中的应用仍受到严重制约，因为强行将现有的不需训练的编辑器融入单一步推理步骤失败。这种失败表现为严重的物体扭曲和未编辑区域的一致性显著下降，原因在于对模型结构域进行天真向量运算产生的高能量、不稳定的轨迹。为了解决这个问题，我们提出了ChordEdit，这是一种模型无关、无需训练和反演的方法，促进高保真度的一步编辑。我们将编辑重新表述为源文本提示和目标文本提示定义的源分布与目标分布之间的传输问题。利用动态最优传输理论，我们推导出一个原则性的低能量控制策略。该策略产生了一个平滑、方差降低的编辑场，具有内在的稳定性，从而使得这个领域能够通过单一的大积分步骤进行遍历。经过理论基础和实验验证的方法使得ChordEdit能够提供快速、轻量且精确的编辑，最终在这些具有挑战性的模型上实现真正的实时编辑。

# 1. 引言

一体化文本到图像（T2I）模型的出现，如 SD-Turbo、SwiftBrush-v2 和 InstaFlow，引入了实时图像合成的新范式。通过将大规模扩散模型提炼为紧凑的单步推理路径，这些模型提供了前所未有的速度，承诺实现真正的交互式应用。这个进展自然提升了人们的期望，即这种实时能力可以直接用于微妙的文本引导图像编辑任务。

然而，这种灵活的实时文本引导图像编辑的承诺尚未实现。现有的一步文本引导方法通过训练专用网络实现了快速性能，但牺牲了模型无关的灵活性，并依赖于精确的反演。一种更灵活的替代方案是无训练和无反演的方法，通常通过计算基于源提示和目标提示的漂移差异来生成编辑场。尽管在传统的多步生成器中效果显著，但当强迫应用于一步模型时，这种简单的漂移方法失败了。这种失败表现为严重的对象扭曲，编辑后的实体被扭曲到难以辨认，并且在未编辑区域出现严重的一致性丧失，导致背景和周围结构解体。图3展示了这些失败模式。根本原因在于通过简单差异计算的编辑场。尽管一步模型经过蒸馏以创建从噪声到图像的稳定直接路径，但这一蒸馏过程导致文本条件与矢量场之间形成高度非线性和敏感的映射。因此，简单的编辑场本质上是不稳定的，代表了两个高幅度、发散轨迹的算术差异，导致了不稳定的高能控制场。在单个大规模积分步骤中应用这一不稳定的场往往会积累显著的误差，从而引发观察到的扭曲现象。

为了解决这些挑战，我们提出了 ChordEdit，这是一种无需训练、无需反演且轻量的方法，能够在快速的 T2I 模型上实现高保真度。我们从简单的向量运算中采用了不同的视角，从动态最优传输（OT）的原则性视角重新审视编辑问题，寻求一种低能量和弦，以将源图像分布传输到目标图像。我们的关键贡献是和弦控制场，它是源漂移和目标漂移的理论基础上加权的时间平均，替代了瞬时和不规则的漂移差异。这种表述作为一个强大的时间平滑算子，产生一种固有稳定的低能量场，可以通过单次大的积分步骤进行遍历。在此传输之后，可以选择性地应用轻量的近端优化，以增强目标语义。我们的框架作为一个黑箱运行，通过查询模型的速度或等效场来计算我们独特的控制场，确保模型的不可知性。我们在 PIE-bench 基准测试中的实验结果表明，我们原则性的低能量场解决了一步编辑的核心不稳定性，实现了最先进的效率，同时保持了高背景保留和语义保真度。

![img-1.jpeg](images/2.jpeg)
Figure 2. Comparing ChordEdit (SD-Turbo) against one-step, few-step, and multi-step editing methods on PIE-bench [11], evaluating performance on background consistency (PSNR), semantic alignment (CLIP, referring to CLIP-Edited) [27], and Runtime. Our method facilitates real-time text-guided editing while yielding highly competitive results.

![img-2.jpeg](images/3.jpeg)
Figure 3. One-Step Simple drift editing fails. ChordEdit preserves structure. Simple drifts, a direct drift-difference from a one-step model, induce a high-energy, non-smooth vector field, yielding two disqualifying failures: (i) severe object distortion and (ii) background breakup and spurious structures. Zoomed crops (bottom) highlight the distortions in Simple drifts versus the faithful, photorealistic result of ChordEdit.

# 2. 相关工作

我们在附录中对相关工作进行了全面讨论。先前的工作包括基于GAN的编辑方法以及基于快速T2I模型的各种扩散/流编辑器。这些编辑器通常需要迭代的多步反演或少步加速，使得实时交互变得不可行。一个核心挑战在于一步编辑。无训练的微分方法，例如InfEdit和FlowEdit，在多步平均时是稳定的，但在单步限制下由于高能量和方差而崩溃。这些失败模式在图3中进行了可视化。相反，像SwiftEdit这样的手段通过训练专用的反演网络实现一步性能，牺牲了模型无关的灵活性。ChordEdit在这种具有挑战性的无训练、无反演的一步范畴中运作。我们引入了Chord控制场以稳定传输，而不是依赖多步平均或训练的反演器，从而实现低能量、低方差的编辑。

## 3 前言

### 3.1 条件概率流与编辑问题

令 $t\in[0,1]$ 为时间，$x_{t}$ 为图像状态，$c$ 为文本条件。一个经过预训练的文本到图像模型诱导一个条件概率流，其漂移为 $v(x_{t},t,c)$，定义为 $\frac{dx_{t}}{dt}=v(x_{t},t,c).$ 我们将 $x_{t}$ 的分布记作 $p_{t}(x\mid c)$，其中 $p_{1}$ 是数据分布，$p_{0}$ 是先验分布。给定提示 $c_{\mathrm{src}}$ 和 $c_{\mathrm{tar}}$，我们记初始图像为 $x_{\mathrm{src}}:=x_{1}\sim p_{1}(x\mid c_{\mathrm{src}})$，编辑后的图像为 $x_{\mathrm{tar}}:=x_{0}\sim p_{0}(x\mid c_{\mathrm{tar}})$。编辑过程意味着通过修改源流的瞬时残差 $\Delta v(x_{t},t)\;=\;v(x_{t},t,c_{\mathrm{tar}})-v(x_{t},t,c_{\mathrm{src}}),$ (3.2) 将 $x_{1}$ 传输到 $x_{0}$，这是理想的连续时间控制，旨在对齐两个条件动态。

### 3.2 噪声状态下的可观测模型

第3.1节定义了理想流状态 $x_{t}$。我们将编辑锚点固定为干净源状态 $x_{\tau}:=x_{1}$。在实际操作中，我们无法在任意时刻访问 $x_{t}$，因此我们在一个合成的噪声代理 $z\sim K_{t}(\cdot\mid x_{\tau})$ 上查询模型，该代理来自一个前向加噪声核 $K_{t}(\cdot\mid x_{\tau})$，模仿时间 $t$ 的噪声水平。令 $Q(z,t,c)$ 表示模型的可观察输出。对于源/目标提示 $c_{\mathrm{src}},c_{\mathrm{tar}}$ 定义条件残差 $\Delta Q(z,t)\;=\;Q(z,t,c_{\mathrm{tar}})-Q(z,t,c_{\mathrm{src}})$。令 $\mathcal{B}_{t}$ 为从 $Q(\cdot,t,\cdot)$ 的值域到固定比较空间 $U$ （例如漂移/速度单位）的时间线性映射。可观察的代理场为 $\mathbf{R}(x_{\tau},t)\;=\;\mathbb{E}_{z\sim K_{t}(\cdot\mid x_{\tau})}\big{[}\,\mathcal{B}_{t}\,\Delta Q(z,t)\,\big{]}.$ （3.3）期望 $\mathbb{E}[\cdot]$ 是对核随机性的期望。在实际应用中，我们使用共享噪声的蒙特卡洛方法。如果模型直接暴露漂移，我们取 $\mathcal{B}_{t}\equiv I$，则方程 (3.3) 简化为 $\mathbb{E}[\Delta v(\cdot,t)]$。尽管理论是关于 $t$ 的连续的，我们在离散网格 $\{t,t-d\}$ 上评估 $Q$。这种离散化不会改变上述定义。

### 3.3 模型参数化及可观察输出 $Q$

我们为常见的一步模型实例化 $Q$ 和 $\mathcal{B}_{t}$。在所有情况下，$\mathcal{B}_{t}$ 仅是线性且依赖于时间的。对于噪声预测模型，如 SD-Turbo *[28]*，有 $Q(z,t,c)=\hat{\epsilon}_{\theta}(z,t,c),\qquad\mathcal{B}_{t}(\hat{\epsilon})=A_{t}^{(\epsilon)}\,\hat{\epsilon},$ （3.4），其中 $A_{t}^{(\epsilon)}$ 是调度函数 $\alpha_{t},\sigma_{t}$ 的函数，映射到漂移/速度比较域 $U$，而 $\hat{\epsilon}$ 是预测的噪声。 $A_{t}^{(\epsilon)}$ 的闭式系数列于附录中。对于速度模型，如 InstaFlow *[19]*，有 $Q(z,t,c)=\mathbf{v}_{\theta}(z,t,c),\qquad\mathcal{B}_{t}\equiv I,$ （3.5），其中 $\mathbf{v}_{\theta}$ 是速度预测。其他参数化，如从得分到漂移、$x_{0}$ 头或一致性模型，可以通过仅依赖时间的线性 $\mathcal{B}_{t}$ 适配相同的模板。具体细节请参见附录。

## 4 ChordEdit

我们的目标是一个无训练、无反演的编辑方案，该方案在一步推理下保持稳定。一个关键挑战是理想的编辑场是未知的，而其简单代理是高能量且不规则的。如图 4 所示，我们通过将动态最优传输（OT）视角与第 3 节的可观察模型相结合，推导出一个低能量估计器。

### 4.1 OT 视角：编辑作为估计问题

我们将运输密度 $\rho_{t}(x)$ 定义为从源边界 $\rho_{1}=p_{1}(\cdot\mid c_{\mathrm{src}})$ 发展到目标边界 $\rho_{0}=p_{0}(\cdot\mid c_{\mathrm{tar}})$ 的密度。我们将 $u_{t}(x)$ 定义为驱动该运输的编辑向量场。理想的 $u_{t}$ 是解决 Benamou–Brenier 动态最优运输问题的场：$\min_{\rho,\,u} \int_{0}^{1}\!\!\int\frac{1}{2}\,\|u_{t}(x)\|^{2}\,\rho_{t}(x)\,dx\,dt$ (4.1) 满足约束条件 $\partial_{t}\rho_{t}(x)+\nabla_{x}\!\cdot\!\big{(}\rho_{t}(x)\,u_{t}(x)\big{)}=0.$ 这个理想场 $u_{t}$ 是未知的。我们只能通过在方程 (3.3) 中定义的 $\mathbf{R}(x_{\tau},t)$ 获得它。我们假设一个测量模型，其中可观测量 $\mathbf{R}$ 是真实场 $u_{t}$ 被零均值噪声项 $\varepsilon_{t}$ 破坏的结果：$\mathbf{R}(x_{\tau},t)\;=\;u_{t}(x_{\tau})\;+\;\varepsilon_{t},\quad\mathbb{E}[\varepsilon_{t}]=0.$ (4.2) 一种简单的方法是使用 $u_{\mathrm{nai}}=\mathbf{R}$ 作为控制，但由于这种噪声测量具有高能量特性，使其在单步积分中不稳定。

![img-3.jpeg](images/4.jpeg)
Figure 4. Comparison of editing field stability. (a) Multi-step Simple Drift: In conventional multi-step diffusion, the iterative application of the simple drift  $\Delta v$  ensures a stable trajectory. (b) One-step Simple Drift: In distilled models, the naive field  $\Delta v(x_{t}, t)$  is high-energy and volatile. A single, large integration step (solid arrow) accumulates significant error and deviates significantly, as the erratic underlying path (dashed) confirms. (c) Editing by ChordEdit (Ours): We derive a stable, low-energy Chord Control Field by time-averaging the observable fields  $\mathbf{R}(x_{\tau}, t)$  and  $\mathbf{R}(x_{\tau}, t - \delta)$ . This smoothed field facilitates an accurate, single-step transport (red arrow) that faithfully reaches the target  $x_{\mathrm{tar}}$ .

![img-4.jpeg](images/5.jpeg)

![img-5.jpeg](images/6.jpeg)

# 4.2. 和弦控制：一种低能耗局部估计器

为了消除朴素场的 нестability，我们寻找一个局部平滑的、低能量的估计量 $\hat{u}_t$ 以获得真实场 $u_t$。固定一个短时间窗口 $[t - \delta, t]$ 和一个锚点 $x_{\tau}$。通过最小化一个严格凸的二次替代函数 $\Phi_t(u; x_{\tau})$ 来确定一个局部常数估计 $u \in \mathbb{R}^d$：

$$
\Phi_ {t} (u; x _ {\tau}) = t \| u - \hat {u} _ {t - \delta} (x _ {\tau}) \| ^ {2} + \int_ {t - \delta} ^ {t} \| u - \mathbf {R} (x _ {\tau}, \xi) \| ^ {2} d \xi . \tag {4.3}
$$

该目标在附录中推导，通过将递归能量先验 $\hat{u}_{t - \delta}$ 与新测量值 $\mathbf{R}$ 的一致性进行平衡。设置 $\nabla_{u}\Phi_{t} = 0$ 可得唯一的最小化解：

$$
u _ {t} ^ {\star} \left(x _ {\tau}\right) = \frac {t}{t + \delta} \hat {u} _ {t - \delta} \left(x _ {\tau}\right) + \frac {1}{t + \delta} \int_ {t - \delta} ^ {t} \mathbf {R} \left(x _ {\tau}, \xi\right) d \xi . \tag {4.4}
$$

利用一阶因果近似，即 $\hat{u}_{t - \delta}\approx \mathbf{R}(x_{\tau},t - \delta)$ 和 $\int_{t - \delta}^{t}\mathbf{R}(x_{\tau},\xi)d\xi \approx \delta \mathbf{R}(x_{\tau},t)$ ，我们得到了实用的和声控制场：

$$
\hat {u} _ {t} \left(x _ {\tau}\right) = \frac {t \mathbf {R} \left(x _ {\tau} , t - \delta\right) + \delta \mathbf {R} \left(x _ {\tau} , t\right)}{t + \delta}. \tag {4.5}
$$

公式 (4.5) 是一个因果单边核平滑 $(\hat{u} = K_{\delta}*\mathbf{R})$，其中核满足 $K_{\delta}\geq 0$，$\int K_{\delta} = 1$，且 $\mathrm{supp}K_{\delta}\subset [0,\delta]$。如附录所证，这种平均提供了关键的数值稳定性。根据詹森不等式，它是一个 $L^2$ 收缩，即 $\int \| \hat{u}\| ^2\leq \int \| \mathbf{R}\| ^2$，抑制高能量尖峰。由于微分与时间卷积是可交换的，

场的 $L^{\infty}$ 范数（上确界范数）、其时间导数和空间梯度均被收缩，即 $\| \hat{u} \|_{\infty} \leq \| \mathbf{R} \|_{\infty}$，$\| \partial_t \hat{u} \|_{\infty} \leq \| \partial_t \mathbf{R} \|_{\infty}$，以及 $\| \nabla_x \hat{u} \|_{\infty} \leq \| \nabla_x \hat{\mathbf{R}} \|_{\infty}$。这直接收紧了显式欧拉法的标准一致性代理，当其应用于我们的弦场 $\hat{u}$ 和朴素场 $\mathbf{R}$ 时，得到 $\mathcal{C}_{\mathrm{cho}} \leq \mathcal{C}_{\mathrm{nai}}$。这减少了局部截断误差 $M_{f}$，该误差受 $\mathcal{C}(u)$ 的限制，从而收紧了我们步长 $h = 1$ 的全局 $O(h)$ 误差界限（附录定理 C.6）。此外，步长稳定性边际由 $\| \nabla_{x}u\|_{\infty}$ 主导，得以保持或改善（附录命题 D.7）。因此，方程（4.5）强制执行了一条更平滑、低能量的路径，减轻了朴素方法的数值脆弱性，如图 5 所示。

$$
\mathcal {C} (u) := \left\| \partial_ {t} u \right\| _ {\infty} + \left\| \nabla_ {x} u \right\| _ {\infty} \| u \| _ {\infty}, \tag {4.6}
$$

# 4.3. 近端细化

鉴于来自一步运输的预测 $x^{\mathrm{pred}}$，我们引入了一个可选的近端优化步骤。该步骤作为一次前向传播实现，仅使用 $c_{\mathrm{tar}}$，旨在增强针对困难编辑的目标语义：

$$
\operatorname {p r o x} \left(x ^ {\text {p r e d}}, t _ {\mathrm {c}}, c _ {\text {t a r}}\right) = \mathcal {B} _ {t _ {\mathrm {c}}} Q \left(x ^ {\text {p r e d}}, t _ {\mathrm {c}}, c _ {\text {t a r}}\right), \tag {4.7}
$$

作为一个原生的“预测-$x_0$”调用实现，采用固定的噪声抽样。这个即插即用的步骤不需要重新反演，且不属于传输部分。所有能量度量在此之前都已计算完成。这种方法将结构保持的传输与语义增强分开，类似于多步方法中的策略 [14]。我们在图6中可视化了该步骤的效果，并在附录中提供了详细的消融研究。

![img-6.jpeg](images/7.jpeg)
Figure 5. 2D Toy Example of Distribution transport. Naive residual fields are high-energy and unstable under coarse discretization. ChordEdit computes a low-energy field (Eq. (4.5)) that drives particles straight to the target with minimal deviation, facilitating reliable one-step transport.

![img-7.jpeg](images/8.jpeg)
Figure 6. Effect of the Proximal Refinement. The refinement step enhances the target editing semantics.

# 算法 1 ChordEdit 的简化算法

1: 输入：源图像 $x_{\mathrm{src}}$；提示 $c_{\mathrm{src}}$， $c_{\mathrm{tar}}$；步长时间 $t$；窗口 $\delta$；步长比例 $\lambda$；邻近优化时间 $t_{\mathrm{c}}$。
2: 输出：编辑后的图像 $x_{\mathrm{tar}}$。
3: 初始化：$x_{\mathrm{in}} \gets x_{\mathrm{src}}$。
4: $\tilde{u} \gets \frac{t\mathbf{R}(x_{\mathrm{in}}, t - \delta) + \delta\mathbf{R}(x_{\mathrm{in}}, t)}{t + \delta}$。
5: $x^{\mathrm{pred}} \gets x_{\mathrm{in}} + \lambda \tilde{u}$。
6: $x_{\mathrm{tar}} \gets \mathrm{prox}\left(x^{\mathrm{pred}}, t_{\mathrm{c}}, c_{\mathrm{tar}}\right)$。
7: 返回 $x_{\mathrm{tar}}$。

# 4.4. ChordEdit 算法

算法 1 展示了在 VAE 潜在空间中使用单噪声 $(n = 1)$ 的 ChordEdit 实现。这个高度高效的 $n = 1$ 配置是我们实验中所有定量基准测试和定性比较的默认设置。我们在第 6.2 节提供了详细的分析和消融研究，探讨使用多个噪声样本的影响。多噪声变体的完整实现细节已推迟到附录中。对于 $\tilde{u}$ 的所有中间变量均可在一个批次内并行计算，从而实现传输 1-NFE（函数评估次数）。

# 5. 实验

# 5.1. 实验设置

数据集和评估指标。我们在 PIE-bench [11] 基准上进行实证评估，该基准是一个标准的数据集，专用于基于指令的图像编辑，图像分辨率为 $512 \times 512$。该基准包含700个样本，分布在10个不同的编辑类别中，每个样本提供一个源图像、文本提示和一个精确的真实标注掩膜， delineating 编辑区域。我们从两个关键方面评估性能：背景保真度和语义一致性。背景保真度通过峰值信噪比 (PSNR) 和均方误差 (MSE) 进行量化，仅在未编辑区域计算。与目标指令的语义一致性通过 CLIP-Whole 和 CLIP-Edited 分数 [27] 进行测量，分别评估整个图像和修改区域的文本-视觉一致性。

实现细节。代码见补充材料。所有实验均在单张 NVIDIA Titan 24GB GPU 上进行。我们的框架由 1-NFE Chord 传输步骤和一个可选的 1-NFE 近端优化组成。为了呈现最佳的整体性能，我们的默认 ChordEdit（NFE=2）包括该优化（参数： $n = 1$ , $t = 0.90$ , $\delta = 0.15$ , $\lambda = 1.00$ , $t_c = 0.30$）。这些默认设置反映了一个明确的权衡，因为 $\delta$ 平衡了稳定性与语义强度，而 $t$ 和 $\lambda$ 联合控制传输的语义强度，$t_c$ 则强化最终编辑。我们还在表 1 中报告了仅使用传输的 ChordEdit（不含近端优化）。为了公平比较背景保真度，所有方法都在没有使用任何内部或外部保护掩模的情况下进行了类似评估。我们与具有代表性的多步/少步/单步编辑器进行了比较。我们注意到许多最先进的编辑器，尤其是少步方法，架构上与特定模型耦合，例如 TurboEdit 与 SDXL-Turbo，InstantEdit 与 PeRFlow。因此，为了公平评估每种方法的最佳性能，我们遵循标准做法，并报告使用其官方指定模型的结果。为了隔离我们方法的提升，我们在表 1 的单步类别中提供了一个基于统一模型 SwiftBrush-v2 的直接比较。

# 5.2. 与之前方法的比较

定量结果。在表1中，我们将ChordEdit与多步、少步和一步编辑器在PIE-bench上的表现进行了比较。总体而言，ChordEdit的无训练、无反演设计实现了最先进的效率，所需显存少于SwiftEdit在相同模型上的一半，同时保持了竞争力的编辑质量。与多步方法相比，ChordEdit在背景保留方面表现出色，并具有高度竞争的语义效果，同时速度显著更快，例如比FlowEdit快$19 \times$，比直接反演快超过$208 \times$。与少步编辑器相比，ChordEdit在语义保真度方面领先，同时至少比最快的替代方案快$3.4 \times$。在一步类别中，我们仅使用传输的ChordEdit（不带prox）验证了我们的核心创新：它在NFE=1时达到了较高的PSNR，证明了我们的Chord Control Field的稳定性。在此基础上，我们的完整ChordEdit加入了一个可选的细化步骤，以进一步增强语义一致性，实现了最佳的整体平衡，而无需特定模型的训练、反演或保护性遮挡。

Table 1. Quantitative comparison on PIE-bench [11]. T-free: Training-free. I-free: Inversion-free. The best/second/third results in each numeric column are highlighted with yellow / orange / blue backgrounds, respectively. A comprehensive table with extended metrics (e.g., SSIM, Structure Distance) is available in Appendix.

|  Type | Method | Consistency |   |   | CLIP Semantics |   | Properties |   | Efficiency  |   |   |   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|   |   |  PSNR↑ | MSE⊕↓ | LPIPS⊕↓ | Whole↑ | Edited↑ | T-free | I-free | Step↓ | NFE↓ | Runtime(s)↓ | VRAM(MiB)↓  |
|  Multi-step (≥ 30 steps) | DDIM + MasaCtrl [3, 30] | 21.25 | 8.58 | 106.59 | 24.13 | 21.13 | ✓ | ✗ | 50 | 100 | 55.20 | 12272  |
|   |  Direct Inversion + MasaCtrl [3, 11] | 21.78 | 7.99 | 87.38 | 24.42 | 21.38 | ✓ | ✗ | 50 | 100 | 79.10 | 12272  |
|   |  DDIM + PnP [30, 33] | 21.26 | 8.42 | 113.58 | 25.45 | 22.54 | ✓ | ✗ | 50 | 100 | 28.01 | 9262  |
|   |  Direct Inversion + PnP [11, 33] | 21.43 | 8.10 | 106.26 | 25.48 | 22.63 | ✓ | ✗ | 50 | 100 | 28.03 | 9262  |
|   |  FlowEdit (SD3) [14] | 22.17 | 7.69 | 104.81 | 26.64 | 23.69 | ✓ | ✓ | 33 | 33 | 7.22 | 17140  |
|  Few-step (4 steps) | TurboEdit (SDXL-Turbo) [6] | 21.44 | 9.49 | 108.60 | 24.66 | 21.79 | ✓ | ✓ | 4 | 4 | 2.69 | 13826  |
|   |  InfEdit (SD1.4) [36] | 24.14 | 6.82 | 55.69 | 24.89 | 21.88 | ✓ | ✓ | 4 | 4 | 1.41 | 6502  |
|   |  InstantEdit (PeRFlow-SD1.5) [7] | 23.80 | 4.21 | 60.92 | 24.97 | 21.82 | ✓ | ✗ | 4 | 8 | 1.30 | 16270  |
|  One-step | SwiftEdit (SwiftBrush-v2) [24] | 21.71 | 8.22 | 91.22 | 24.93 | 21.85 | ✗ | ✗ | 1 | 2 | 0.54 | 15060  |
|   |  ChordEdit (SwiftBrush-v2) | 22.04 | 7.13 | 111.22 | 25.12 | 22.58 | ✓ | ✓ | 1 | 2 | 0.38 | 6988  |
|   |  ChordEdit (w/o prox, SD-Turbo) | 23.89 | 5.05 | 88.36 | 24.97 | 21.87 | ✓ | ✓ | 1 | 1 | 0.20 | 6988  |
|   |  ChordEdit (SD-Turbo) | 22.20 | 6.84 | 128.25 | 25.58 | 22.96 | ✓ | ✓ | 1 | 2 | 0.38 | 6988  |

![img-8.jpeg](images/9.jpeg)
Figure 7. Comparison of edited results. Real images are in the first column. Prompts are noted under each row.

定性结果。在图7中，视觉比较证实了我们的定量发现。ChordEdit 始终遵循提示，出色地保持了背景，避免了在多步方法如直接反演+PnP 中出现的伪影或身份失败。与其他少步方法相比，它在语义和一致性方面展现出了良好的平衡。一项用户研究（详情见附录）进一步支持这一点，参与者在编辑语义（42.5%）和背景保留（48.3%）方面都更倾向于我们的方法。

![img-9.jpeg](images/10.jpeg)
Figure 8. Qualitative Comparison and Energy Visualization. We compare ChordEdit (Ours) against the naive baseline ( $\delta = 0$ , Naive). The naive method's high-energy field leads to artifacts and background corruption. Our ChordEdit derives a stable, low-energy field, resulting in high-fidelity edits that preserve object identity and non-edited regions. Results shown used SwiftBrush-v2 (first column) and SD-Turbo (second and third columns). Energy plots are computed as  $E = \frac{1}{SC}\sum_{s=1}^{S}\sum_{\text{channel}}(\hat{u}_{t_s})^2$ .

![img-10.jpeg](images/11.jpeg)
Figure 9. (top) ChordEdit Stability as a function of Integration Steps. We compare ChordEdit ( $\delta = 0.15$ , red) against the naive baseline ( $\delta = 0$ , blue). The naive field's energy spikes as step  $S \rightarrow 1$ , confirming its unsuitability for large steps. ChordEdit's energy remains low. Consequently, the naive method's background consistency (PSNR) collapses, while ChordEdit maintains high PSNR. (bottom) Analysis of the Perceptual-Semantic Trade-off. Our method ( $\delta \neq 0$ , red) strictly Pareto-dominates the naive baseline ( $\delta = 0$ , blue), consistently achieving superior semantic alignment for any given level of perceptual distortion.

# 6. 消融研究

我们进行消融研究以验证 ChordEdit 的核心组件。本节分析了：我们的和弦控制场与朴素的 $\delta = 0$ 基线的对比、噪声样本的影响、我们的传输和精细化步骤的解耦贡献，以及模型无关的性能。对超参数 $t$、$\delta$、$\lambda$ 和 $t_c$ 的详细分析将推迟到附录中。

# 6.1. 和弦控制场的分析

我们通过消融时间平滑间隔 $\delta$ 来验证我们的弦控制场（CCF）。设置 $\delta = 0$ 会使我们的 CCF 退化为 naive 基线。我们报告其无权重、离散的 Benamou-Brenier 动能 $\bar{E} = \frac{1}{SCHW}\sum_{s=1}^{S}\sum_{\mathrm{dims}}(\hat{u}_{t_s})^2$，其中 $S$ 是总步数，内层求和 $\sum_{\mathrm{dims}}$ 涉及通道 $C$、高度 $H$ 和宽度 $W$ 维度。图 9（顶部）的定量结果证实了我们的假设：当步数 $S \to 1$ 时，naive 场的能量激增且其 PSNR 崩溃，而我们的 CCF（$\delta = 0.15$）则保持稳定。这种稳定性提供了优越的感知-语义权衡，因为我们的方法严格优于 naive 基线（图 9，底部）。图 8 定性地确认了这种低能量路径防止了伪影并保留了未编辑区域。

# 6.2. 噪声分析

我们分析了蒙特卡洛噪声样本 $n$ 的影响。经典实践要求 $n > 1$ 以降低估计量方差，而方差与样本数量成反比。我们假设 Chord Control Field 的平滑差分构造具有内在的低方差，这使得额外的样本变得不必要。

![img-11.jpeg](images/12.jpeg)
Figure 10. Effect of the number of noise samples. This figure qualitatively confirms that increasing the number of noise samples yields negligible marginal returns.

![img-12.jpeg](images/13.jpeg)
Figure 11. Pareto dominance and Seed robustness. Left: LPIPS-CLIP Pareto fronts [37] comparing ChordEdit (solid) to the naive baseline (dashed). Shaded regions denote the envelope across seeds. Fronts for ChordEdit with  $n = 1 \ldots 4$  are nearly overlapping and dominate the naive counterparts, indicating negligible marginal returns from multi-noise. Right: histograms of CLIP-Edited and PSNR across 20 seeds for single-noise ( $n = 1$ ). Both distributions are tight (CLIP CoV  $0.20\%$ , PSNR CoV  $0.07\%$ ), confirming that ChordEdit one noise is effectively insensitive to the random seed.

我们的实证结果验证了这一假设：（i）增加 $n$ 对 ChordEdit 的边际回报微乎其微。如图 11（左）所示，$n = 1,2,3,4$ 的帕累托前沿几乎不可区分，这一发现通过图 10 进行了定性确认。（ii）ChordEdit 在 $n = 1$ 的表现稳定，而简单方法表现出高方差，依赖于 $n > 1$ 的样本来稳定。然而，ChordEdit 的 $n = 1$ 前沿严格优于简单方法，即使在简单方法的 $n = 4$ 样本下也是如此。（iii）ChordEdit 对于 $n = 1$ 的种子变化表现出鲁棒性。图 11（右）中的直方图显示了紧凑的性能分布，确认我们 $n = 1$ 的性能是稳定和可靠的。这些结果表明，ChordEdit 在仅使用单个噪声样本的情况下，达到了最先进的、种子鲁棒的性能。我们的方法的几何控制和内在方差降低实现了与传统依赖于成本高昂的MC平均方法相同的精度。

Table 2. Ablation of Chord transport field and refinement. Our Chord field drives consistency (PSNR), while the prox step boosts semantics (CLIP-Edited). Full metrics are in the Appendix.

|  Method | Naive (δ = 0) |   | Ours (δ = 0.15) |   | NFE  |
| --- | --- | --- | --- | --- | --- |
|   |  PSNR ↑ | CLIP-Edited ↑ | PSNR ↑ | CLIP-Edited ↑  |   |
|  w/o prox | 21.89 | 20.83 | 23.89 | 21.87 | 1  |
|  w/ prox | 21.38 | 21.96 | 22.20 | 22.96 | 2  |

Table 3. Quantitative comparison on different T2I models. Our method (Ours) consistently outperforms the naive baseline across all tested models. Full details are provided in the Appendix.

|  T2I Method | PSNR ↑ |   | CLIP-Edited ↑  |   |
| --- | --- | --- | --- | --- |
|   |  Naive | Ours | Naive | Ours  |
|  InstaFlow [19] | 22.05 | 23.05 | 20.19 | 21.39  |
|  SwiftBrush-v2 [5] | 20.52 | 22.04 | 21.06 | 22.58  |
|  SD-Turbo [28] | 21.38 | 22.20 | 21.96 | 22.96  |

# 6.3. 运输与提炼的分析

我们在表2中对我们的框架进行消融实验，以展示其模块化。省略近似步骤的 Chord 字段优先考虑一致性，达到了 23.89 的高 PSNR。这种保守的传输方式，CLIP-编辑得分为 21.87，然后通过可选的近似步骤进行语义增强，将得分提升至 22.96。这一设计有效地将高保真传输与语义增强分离开来。

# 6.4. T2I模型分析

我们验证了 ChordEdit 的模型无关性声明。表 3 确认了我们方法的强大适用性，始终超过了简单基线。例如，在 SD-Turbo 上，它将 PSNR 提升从 21.38 到 22.20，将 CLIP 编辑分数从 21.96 提升到 22.96。

# 7. 结论

我们推出了 ChordEdit，这是一种无训练、无反演的框架，解决了一步图像编辑的稳定性问题。我们的方法用一个有原则的和弦控制场替代了简单的高能量漂移差异。该场的时间平滑性创造了一个稳定、低能量的传输路径，便于进行一次大规模的积分步骤，同时保留未编辑区域。ChordEdit 实现了最先进的效率，运行时间为 0.38 秒，并且具有低 VRAM 占用。这一速度并不是以牺牲质量为代价，而是通过保持高保真度和强语义一致性来实现的，超越了简单基线和其他一步方法。这种高保真度表现具有鲁棒的模型无关性和种子不敏感性，即使仅使用单个噪声样本。ChordEdit 实现了真正的实时、高保真和一致的生成图像编辑。我们承认存在滥用的潜力，并希望我们的工作用于创造性和辅助性应用。关于社会影响的全面讨论见附录。

# ChordEdit：一步低能耗图像编辑传输

## 附加材料

## 目录

1. 引言 2 2. 相关工作 2 3. 基础知识 3 3.1. 条件概率流与编辑问题 3 3.2. 噪声状态下的可观察模型 3 3.3. 模型参数化与可观察输出 $Q$ 3 4. ChordEdit 3 4.1. 最优传输视角：编辑作为估计问题 3 4.2. 和弦控制：低能量局部估计器 4 4.3. 近端细化 4 4.4. ChordEdit 算法 5 5. 实验 5 5.1. 实验设置 5 5.2. 与前人方法的比较 5 6. 消融研究 7 6.1. 和弦控制场分析 7 6.2. 噪声分析 7 6.3. 传输与细化分析 8 6.4. T2I 模型分析 8 7. 结论 8

## 相关工作综述

## B 从动态最优传输到和弦控制场 12
B.1. 推导中使用的定义 12 B.2. 以 $t$ 为进展的动态最优传输目标 13 B.3. （B.5）的局部短视替代及最优后验目标 13 B.4. 窗口上的封闭形式最小化器 13 B.5. 因果一阶近似（和弦估计量） 13

## C 统一比较领域图和封闭形式系数 13
C.1. 通用表达式 13
C.2. 噪声预测模型 13
C.3. 速度与流动匹配模型 14
C.4. 其他常见参数化 14
C.5. 实现与数值稳定性 15

## D 弦控制场的能量收缩性质 15

## E Gap 到最优控制场 18

## F. 附加消融研究 22 F.1. 和弦控制场的附加分析 22 F.2. 噪声的附加分析 22 F.3. 时间参数和步长尺度的分析 22 F.4. $\delta$ 和 $\lambda$ 的分析 24

## G 更多定量结果 25

## H 更多定性结果 28

## 一. 社会影响 28

## J. 用户研究 28

## K ChordEdit 算法与多噪声 29

## L 符号表 30

## A. 相关工作总述

基于GAN的图像编辑。在扩散模型占主导地位之前，生成对抗网络（GAN）提供了强大的潜在空间可控性。这包括潜在空间遍历方法 [9, 33]、基于编码器的真实图像编辑反演、文本驱动的操作以及CLIP引导的零-shot领域适应。尽管这些方法提供了直观的控制，但在领域泛化和真实世界图像的高分辨率重建方面往往面临挑战。 快速一键T2I主干网络。实时编辑的主要推动力是高速生成器的出现。这些模型往往是从大规模扩散模型 [16, 31] 中提炼出来的，可以在一步中合成高保真图像。主要实例包括基于逆向匹配或校正流的生成器，如SD-Turbo [28]、InstaFlow [19] 和 SwiftBrush-v2 [5]。这些主干网络为我们的工作奠定了基础，但它们快速且非线性的动态对控制带来了独特的挑战。 基于扩散/流模型的文本引导编辑。使用这些主干网络进行编辑的先前工作分为几类，各有不同的权衡：
- 无需训练，需反演。这是一种常见的多步范式。方法首先通过反演重构源图像的潜在表示，然后使用注意力控制或引导来引导生成过程，例如在PnP *[9, 33]*、NPI *[22, 23]*或ProxEdit *[8, 11, 15, 25, 34]*中。尽管有效，但它们对迭代反演和多步采样（例如，30-50步）的依赖使得实时应用不可行。
- 无需训练，无需反演。这些方法避免了每张图像昂贵的反演，通常依赖于短轨迹 *[4, 21]*。差分更新策略，如FlowEdit *[14]*和InfEdit *[36]*，通过多个步骤的示例平均来稳定。然而，当被迫进入一步限制时，这种方法会崩溃，将高能量和方差集中到一个不稳定的传输步骤中，从而导致失败。
- 加速和少步编辑。利用高速主干网络如SDXL-Turbo *[28]*，方法如TurboEdit *[6]*和InstantEdit *[1, 7]*显著减少了延迟。然而，它们仍然需要4-8步，且往往依赖于反演，未能实现真正的一步、即时交互 *[29, 35]*。
- 基于训练的一步编辑。为了实现真正的一步编辑，提出了SwiftEdit *[12, 24, 32]*。SwiftEdit强调，一步编辑依赖于准确的一步反演。它通过训练一个*专用反演网络*来预测噪声，实现一步重建和编辑。然而，依赖额外训练的这一点牺牲了模型无关、无训练的特性，这对广泛适用性至关重要。COT Flow *[38]* 使用后训练进行一步传输，但仅限于低分辨率64$\times$64的编辑。 我们的方法。不同于基于GAN的编辑和多步扩散编辑器，ChordEdit 操作在具有挑战性的无训练、无反演、单步骤的范畴内。我们引入了一个*和弦控制场*，而不是依赖于多步差分更新（即InfEdit/FlowEdit）或训练的反演网络（即SwiftEdit）。该场直接在可观察残差域中构建，以平均和稳定高能量控制信号。结合邻近精细化，我们的方法实现了低能量、低方差的传输，最终在快速主干网络上促进了一致的编辑，无需训练或反演。

## 附录 B 从动态最优传输到弦控场

原始步骤（来自前言）。给定提示 $c_{\mathrm{src}}$ 和 $c_{\mathrm{tar}}$，我们将源端点图像和目标端点图像表示为 $x_{\mathrm{src}}:=x_{1}\sim p_{1}(x\mid c_{\mathrm{src}}),\qquad x_{\mathrm{tar}}:=x_{0}\sim p_{0}(x\mid c_{\mathrm{tar}})。$ 在整个过程中，$x\in\mathbb{R}^{d}$ 表示空间变量，$t\in[0,1]$ 是（扩散/编辑）时间，约定 $t=1$ 对应源端点，而 $t=0$ 对应目标端点。

### B.1 导出中使用的定义

#### (D1) 编辑密度路径。

我们用 $\{\rho_{t}\}_{t\in[0,1]}$ 表示一个有时间索引的密度族，其边界条件为 $\rho_{1}(\cdot)=p_{1}(\cdot\mid c_{\mathrm{src}}),\qquad\rho_{0}(\cdot)=p_{0}(\cdot\mid c_{\mathrm{tar}}).$ (B.1)

#### (D2) 编辑向量场。

*编辑向量场* $u_{t}:\mathbb{R}^{d}\rightarrow\mathbb{R}^{d}$ 是将 $\rho_{1}$ 通过连续性方程 $\partial_{t}\rho_{t}(x)+\nabla\cdot\big{(}\rho_{t}(x)\,u_{t}(x)\big{)}=0\quad\text{for }t\in(0,1)$ 传输到 $\rho_{0}$ 的（完整）概率流。我们强调 $u_{t}$ *不是* 另一个参考场之上的加性残差；它是我们公式中编辑传输的唯一驱动因素。

#### (D3) 锚点处 $u_{t}$ 的可观察替代量。

固定一个*锚点* $x_{\tau}$（在实际中我们取 $x_{\tau}:=x_{\mathrm{src}}$）。设 $Q(z,t,c)$ 为模型在嘈杂状态 $z$ 和时间 $t$ 下的可观测量（例如，噪声/速度预测）。设 $\mathcal{B}_{t}$ 为将模型单位转换为速度单位的时间相关线性映射，$K_{t}(\cdot\mid x_{\tau})$ 表示在时间 $t$ 下以 $x_{\tau}$ 为条件生成 $z$ 的污染/噪声核。定义可观测的替代量 $\mathbf{R}(x_{\tau},t)\;:=\;\mathbb{E}_{z\sim K_{t}(\cdot\mid x_{\tau})}\big{[}\;\mathcal{B}_{t}\big{(}Q(z,t,c_{\mathrm{tar}})-Q(z,t,c_{\mathrm{src}})\big{)}\big{]}.$

#### (A1) 局部可观测性（测量模型）。

在锚点及短时间窗口内，代理是编辑场的无偏噪声测量：$\mathbf{R}(x_{\tau},t)\;=\;u_{t}(x_{\tau})\;+\;\varepsilon_{t},\qquad\mathbb{E}[\varepsilon_{t}]=0.$ (B.4)

#### (A2) 短窗口局部同质性。

固定一个小窗口 $[t-\delta,t]$，其中 $\delta>0$。在锚点的邻域内，$u_{\xi}(x)\approx u$ 在 $x$ 和 $\xi\in[t-\delta,t]$ 两者上近似常数；局部质量因子 $\rho_{\xi}(x)$ 可以被吸收为一个（正的）标量权重。

#### (A3) 递归能量先验。

在 $[0,t-\delta]$ 上积累的动能会在先前估计 $\hat{u}_{t-\delta}(x_{\tau})$ 周围诱导一个二次先验，其权重与经过的时间 $t$ 成正比。

### B.2 以 $t$ 为进展的动态最优运输目标

未正则化的 Benamou–Brenier 动态最优传输问题直接在时间变量 $t$ 中表示为 $\min_{\rho,\;u}$ $\int_{0}^{1}\!\!\int\frac{1}{2}\left\|u_{t}(x)\right\|^{2}\rho_{t}(x)\,dx\,dt$ (B.5)，约束条件为 $\partial_{t}\rho_{t}(x)+\nabla\cdot\left(\rho_{t}(x)\,u_{t}(x)\right)=0,$，$\rho_{1}=p_{1}(\cdot\mid c_{\mathrm{src}}),\;\;\rho_{0}=p_{0}(\cdot\mid c_{\mathrm{tar}}).$ 该公式将 $u_{t}$ 视为*完整*场，负责将 $\rho_{1}$ 传输到 $\rho_{0}$；不引入参考流。

### B.3 局部、短视的替代品 (B.5) 和 最大后验估计目标

为了获得锚点处 $u_{t}$ 的因果单步估计器，我们将短时间窗口 $[t-\delta,t]$ 中的 (A1)–(A3) 组合成以下凸二次目标：$\Phi_{t}(u;\,x_{\tau})\;=\;t\left\|u\!-\!\hat{u}_{t-\delta}(x_{\tau})\right\|^{2}+\int_{t-\delta}^{t}\!\left\|u\!-\!\mathbf{R}(x_{\tau},\xi)\right\|^{2}d\xi.$ (B.6) 第一项编码了递归能量先验 (A3)；第二项在局部均匀性 (A2) 下强制与测量结果 (A1) 的局部一致性。所有全局密度因子可以被吸收到（时间）权重中，而不改变下面的封闭形式。

### B.4 窗口上的封闭形式最小化解

对(B.6)关于$u$求导并将梯度设为零得到$2t\left(u-\hat{u}_{t-\delta}\right)\;+\;2\!\int_{t-\delta}^{t}\!\left(u-\mathbf{R}(x_{\tau},\xi)\right)d\xi\;=\;0,$ (B.7)，由此可得唯一最小化解为$u_{t}^{\star}(x_{\tau})\;=\;\frac{t}{t+\delta}\,\hat{u}_{t-\delta}(x_{\tau})\;+\;\frac{1}{t+\delta}\,\int_{t-\delta}^{t}\mathbf{R}(x_{\tau},\xi)\,d\xi.$ (B.8) 方程(B.8)在假设(A1)–(A3)下是精确的。

### B.5 因果一阶近似（和弦估计器）

对于在线单步实现，我们在窗口 $[t-\delta,t]$ 上应用两个标准的一阶因果近似：$\int_{t-\delta}^{t}\mathbf{R}(x_{\tau},\xi)\,d\xi\;\approx\;\delta\,\mathbf{R}(x_{\tau},t),$ (B.9) $\hat{u}_{t-\delta}(x_{\tau})\;\approx\;\mathbf{R}(x_{\tau},t-\delta)。$ 将 (B.9) 代入 (B.8) 得到我们实现中使用的 *Chord* 估计：$\hat{u}_{t}(x_{\tau})\;=\;\frac{t\,\mathbf{R}(x_{\tau},t-\delta)\;+\;\delta\,\mathbf{R}(x_{\tau},t)}{t+\delta}.$ (B.10)

#### 关于解释和准确性的说明。

(i) 根据构造，$u_{t}$（及其估计 $\hat{u}_{t}$）是*完整*编辑流，该流驱动（B.2）从源边界 $\rho_{1}=p_{1}(\cdot\mid c_{\mathrm{src}})$ 到目标边界 $\rho_{0}=p_{0}(\cdot\mid c_{\mathrm{tar}})$ 在（B.1）中。 (ii) 在标准光滑性下，（B.10）相对于（B.8）的近似误差为 $O(\delta)$，而测量噪声通过（B.4）引入。 (iii) 如果需要，可以将（B.6）中的标量时间权重 $(t,\delta)$ 替换为密度加权的有效持续时间，而不改变（B.8）–（B.10）中的封闭形式结构。

## 附录 C 统一比较领域图和封闭形式系数

我们框架的模型无关性依赖于一个线性、时间依赖的映射 $\mathcal{B}_{t}$，该映射将任意给定模型的输出 $Q$ 投射到一个统一的比较域 $U$（具体来说，是速度场 $u_{t}$ 的域）。本节提供了在各种常见模型参数化下 $\mathcal{B}_{t}$ 的闭式推导。

### C.1 一般公式化

我们从一般的前向噪声路径开始，该路径通过噪声样本 $\epsilon\sim\mathcal{N}(0,I)$ 将干净图像 $x_{0}$ 映射到噪声状态 $x_{t}$：$x_{t}=\alpha(t)\,x_{0}+\sigma(t)\,\epsilon.$ (C.1) 相应的连续时间速度（或漂移） $u_{t}$ 是该路径的时间导数：$u_{t}:=\dot{x}_{t}=\dot{\alpha}(t)\,x_{0}+\dot{\sigma}(t)\,\epsilon.$ (C.2) 我们的目标是找到映射 $\mathcal{B}_{t}$，使得对于任何模型输出 $\Delta Q=Q(z_{t},t,c_{\mathrm{tar}})-Q(z_{t},t,c_{\mathrm{src}})$，我们有 $\mathcal{B}_{t}(\Delta Q)\approx\Delta u_{t}$。我们使用共享噪声样本 $z_{t}$ 计算这一差异，这意味着 $x_{t}$ 是固定的。这个“固定的 $x_{t}$”约束是关键，因为它意味着 $\Delta x_{t}=0$：$\Delta(\alpha(t)\,x_{0}+\sigma(t)\,\epsilon)=0\;\Longrightarrow\;\alpha(t)\,\Delta x_{0}+\sigma(t)\,\Delta\epsilon=0.$ (C.3) 假设 $\alpha(t)\neq 0$，这提供了预测数据变化 $\Delta x_{0}$ 与预测噪声变化 $\Delta\epsilon$ 之间的直接线性关系：$\Delta x_{0}=-(\sigma(t)/\alpha(t))\Delta\epsilon.$ (C.4)

### C.2 噪声预测模型

这是最常见的参数化方式，应用于像SD-Turbo这样的模型。模型直接预测噪声样本：$Q(z_{t},t,c)=\hat{\epsilon}_{\theta}(z_{t},t,c)$。因此我们有$\Delta Q=\Delta\hat{\epsilon}$，并且假设$\Delta\hat{\epsilon}\approx\Delta\epsilon$。为了找到映射$\mathcal{B}_{t}$，我们通过替换约束条件来将速度差$\Delta u_{t}$完全用$\Delta\epsilon$表示，得到$\Delta u_{t}=\dot{\alpha}(t)\,\Delta x_{0}+\dot{\sigma}(t)\,\Delta\epsilon$（C.5） $=\dot{\alpha}(t)\,\Big{(}-\frac{\sigma(t)}{\alpha(t)}\Delta\epsilon\Big{)}+\dot{\sigma}(t)\,\Delta\epsilon$ （C.6） $=\Big{(}\dot{\sigma}(t)-\frac{\dot{\alpha}(t)}{\alpha(t)}\sigma(t)\Big{)}\Delta\epsilon.$（C.7）这给我们提供了标量系数$A_{t}^{(\epsilon)}$，它定义了映射$\mathcal{B}_{t}(\Delta Q)=A_{t}^{(\epsilon)}\Delta Q$：$\boxed{A_{t}^{(\epsilon)}=\dot{\sigma}(t)-\frac{\dot{\alpha}(t)}{\alpha(t)}\,\sigma(t)}.$（C.8） 对于常见的保持方差（VP）调度，其中$\alpha(t)^{2}+\sigma(t)^{2}\equiv 1$，我们有$2\alpha\dot{\alpha}+2\sigma\dot{\sigma}=0$，这意味着$\dot{\sigma}(t)=-(\alpha(t)/\sigma(t))\dot{\alpha}(t)$。将其代入方程（C.8）得到简化形式：$A_{t}^{(\epsilon)}=\Big{(}-\frac{\alpha(t)}{\sigma(t)}\dot{\alpha}(t)\Big{)}-\frac{\dot{\alpha}(t)}{\alpha(t)}\sigma(t)$（C.9） $=-\frac{\dot{\alpha}(t)}{\alpha(t)\sigma(t)}\big{(}\alpha(t)^{2}+\sigma(t)^{2}\big{)}$（C.10） $=-\frac{\dot{\alpha}(t)}{\alpha(t)\sigma(t)}.$（C.11） $\boxed{A_{t}^{(\epsilon)}=-\frac{\dot{\alpha}(t)}{\alpha(t)\,\sigma(t)}}.$（C.12） 如果调度进一步通过一个连续时间的$\beta(t)$进行参数化，使得$\alpha(t)=\exp\big{(}-\frac{1}{2}\int_{0}^{t}\beta(s)\,ds\big{)}$，则有$\dot{\alpha}(t)=-\frac{1}{2}\beta(t)\alpha(t)$。这给出了最终形式：$A_{t}^{(\epsilon)}=\frac{\beta(t)}{2\,\sigma(t)}.$（C.13）

### C.3 速度与流动匹配模型

这是最直接的案例，应用于像 InstaFlow 这样的模型。模型输出的设计是直接预测速度：$Q(z_{t},t,c)=u_{\theta}(z_{t},t,c)\approx u_{t}$。因此，输出差值 $\Delta Q$ 已经在目标比较域中，而映射 $\mathcal{B}_{t}$ 只是恒等映射：$\boxed{\mathbf{R}(x_{\tau},t)=\mathbb{E}_{z\sim K_{t}(\cdot|x_{\tau})}[\Delta u_{\theta}(z,t)],\qquad\mathcal{B}_{t}\equiv I}.$ (C.14)

### C.4 其他常见参数化方式

我们可以利用相同的原理推导 $x_{0}$ 预测模型和 $v$ 预测模型的系数，假设采用 VP 时间表以简化问题。

#### $x_{0}$-预测

这里，$Q=\hat{x}_{0}$，因此 $\Delta Q=\Delta\hat{x}_{0}\approx\Delta x_{0}$。我们通过约束 $\Delta\epsilon=-(\alpha(t)/\sigma(t))\Delta x_{0}$ 将 $\Delta x_{0}$ 映射到 $\Delta u_{t}$：$\Delta u_{t} = \dot{\alpha}(t)\,\Delta x_{0}+\dot{\sigma}(t)\,\Delta\epsilon$（C.15） $=\dot{\alpha}(t)\,\Delta x_{0}+\dot{\sigma}(t)\,\Big{(}-\frac{\alpha(t)}{\sigma(t)}\Delta x_{0}\Big{)}$ （C.16） $=\Big{(}\dot{\alpha}(t)-\frac{\dot{\sigma}(t)\alpha(t)}{\sigma(t)}\Big{)}\Delta x_{0}.$ （C.17）使用 VP 关系 $\dot{\sigma}=-(\alpha/\sigma)\dot{\alpha}$ 和 $\alpha^{2}+\sigma^{2}=1$：$\Delta u_{t} = \Big{(}\dot{\alpha}(t)-\frac{(-\alpha(t)/\sigma(t))\dot{\alpha}(t)\,\alpha(t)}{\sigma(t)}\Big{)}\Delta x_{0}$ （C.18） $=\Big{(}\dot{\alpha}(t)+\frac{\alpha(t)^{2}\dot{\alpha}(t)}{\sigma(t)^{2}}\Big{)}\Delta x_{0}$ （C.19） $=\dot{\alpha}(t)\,\Big{(}\frac{\sigma(t)^{2}+\alpha(t)^{2}}{\sigma(t)^{2}}\Big{)}\Delta x_{0}.$ （C.20）这得到了映射 $\mathcal{B}_{t}(\Delta Q)=A_{t}^{(x_{0})}\Delta Q$：$A_{t}^{(x_{0})}=\boxed{\frac{\dot{\alpha}(t)}{\sigma(t)^{2}}}.$ （C.21） #### $v$-预测 这里，$Q=\hat{v}$，其中 $v:=\alpha\epsilon-\sigma x_{0}$。在 VP 日程下，差 $\Delta v$ 与 $\Delta\epsilon$ 的关系为：$\Delta v = \alpha\Delta\epsilon-\sigma\Delta x_{0}$ （C.22） $=\alpha\Delta\epsilon-\sigma\Big{(}-\frac{\sigma}{\alpha}\Delta\epsilon\Big{)}$ （C.23） $=\Big{(}\frac{\alpha^{2}+\sigma^{2}}{\alpha}\Big{)}\Delta\epsilon=\frac{1}{\alpha}\Delta\epsilon.$ （C.24）因此，$\Delta\epsilon=\alpha\Delta v$。我们使用 Eq. (C.12) 中的系数将 $\Delta v$ 映射到 $\Delta u_{t}$：$\Delta u_{t}=A_{t}^{(\epsilon)}\Delta\epsilon=\Big{(}-\frac{\dot{\alpha}(t)}{\alpha(t)\sigma(t)}\Big{)}(\alpha(t)\Delta v).$ （C.25）这给出了映射 $\mathcal{B}_{t}(\Delta Q)=A_{t}^{(v)}\Delta Q$：$A_{t}^{(v)}=\boxed{-\frac{\dot{\alpha}(t)}{\sigma(t)}}.$ （C.26）

#### 得分漂移

如果我们将 \( u_{t} \) 解释为与 VP 调度相关的反向时间 SDE 的漂移，则基于分数的生成模型通过预测分数场 \( s_{\theta}(x_{t},t)\approx\nabla_{x}\log p_{t}(x_{t}) \) 来参数化该漂移，并通过一个标量的时间相关因子转换为漂移。对于带有噪声率调度 \( \beta(t) \) 的 VP 正向 SDE，反向动态可以写成 \( dx_{t}=\Big{(}f_{t}(x_{t})+\beta(t)\,s_{\theta}(x_{t},t)\Big{)}\,dt+\sqrt{\beta(t)}\,dW_{t}, \)（C.27），其中 \( f_{t} \) 收集不依赖于学习的分数的漂移部分，而 \( \beta(t) \) 是与 VP 路径相同的调度。对于固定的带噪状态 \( x_{t} \)，两个条件信号之间的漂移变化可以表示为 \( \Delta u_{t}=\beta(t)\,\Delta s_{\theta}(x_{t},t). \)（C.28）因此，这些模型与我们的模板相符，具有 \( Q=\hat{s} \) 和 \( \Delta Q\approx\Delta s_{\theta} \)，且映射 \( \mathcal{B}_{t} \) 再次是仅依赖于时间的：\( \mathcal{B}_{t}(\Delta Q)=A_{t}^{(\text{score})}\,\Delta Q,\qquad A_{t}^{(\text{score})}=\boxed{\beta(t)}. \) （C.29）特别是在 \( A_{t}^{(\text{score})} \) 中，除了标量调度 \( \beta(t) \) 之外，不会出现对 \( x_{t} \) 的依赖。

##### 一致性模型

一致性模型在基础扩散过程的概率流常微分方程上运行，并学习一个将常微分方程轨迹上任意点 $z_{t}$ 映射回其起源 $x_{0}$ 的“一致性函数” $f_{\theta}(z_{t},t)$ *[31]*。根据式 (C.1) 中的参数化，这意味着我们可以简单地将模型输出解释为 $x_{0}$ 的预测，即 $Q=\hat{x}_{0}=f_{\theta}(z_{t},t)，\qquad\Delta Q\approx\Delta x_{0}.$ (C.30) 因此，与 $x_{0}$ 预测情况相同的推导适用，并且我们可以重用系数 $A_{t}^{(x_{0})}=\hat{\alpha}(t)/\sigma(t)^{2}$：$\Delta u_{t}=A_{t}^{(x_{0})}\,\Delta x_{0}=\Big{(}\frac{\hat{\alpha}(t)}{\sigma(t)^{2}}\Big{)}\Delta x_{0}.$ (C.31) 同样，对特定模型的依赖仅通过 $\Delta Q$ 体现；变换 $\mathcal{B}_{t}$ 本身仍然是一个线性、仅与时间相关的缩放。

### C.5 实现与数值稳定性

在实际实现中，连续时间导数 $\hat{\alpha}(t)$ 和 $\hat{\sigma}(t)$ 通过一阶有限差分进行近似，例如 $\hat{\alpha}(t)\approx(\alpha(t)-\alpha(t-\delta))/\delta$。一个关键考虑是，涉及 $\alpha(t)$ 的映射在分母中（例如，$A_{t}^{(s)}$）在 $\alpha(t)\to 0$ 时变得数值不稳定，即在 $t\approx 1$ 时。我们的 ChordEdit 方法在时间 $t$ 和 $t-\delta$ 查询场（例如，$t=0.90,\delta=0.15$），这些时间距离 $t=1$ 有一定的间隔，确保 $\alpha(t)$ 是显著的，且映射 $\mathcal{B}_{t}$ 条件良好。

## 附录 D 和弦控制场的能量收缩特性

在本节中，我们提供了弦控制场低能量性质的正式论证。我们首先证明，作为时间平滑的一种形式，弦估计量对基础可观察代理场起到 $L^{2}$-能量收缩的作用。接着，我们展示这如何导致正文中呈现的逐点能量界限。我们首先将弦场 $\hat{u}$ 正式化为可观察代理场 $\mathbf{R}$ 上的广义时间平滑操作。方程 (D.7) 中导出的特定估计量即为此类例子。设定固定锚点 $x_{\tau}$ 的时间依赖代理场为 $\mathbf{R}(t):=\mathbf{R}(x_{\tau},t)$。我们通过与平滑核 $K_{\delta}(s)$ 的因果卷积来定义相应的弦场 $\hat{u}(t):=\hat{u}_{t}(x_{\tau})$：$\hat{u}(t)=(K_{\delta}*\mathbf{R})(t):=\int_{-\infty}^{\infty}K_{\delta}(s)\mathbf{R}(t-s)\,ds.$（D.1）为了与 B 节中的推导相匹配，假设该核 $K_{\delta}$ 是非负的 ($K_{\delta}(s)\geq 0$)、质量为单位的 ($\int K_{\delta}(s)\,ds=1$)，并且是因果的（例如，对于方程 (D.7) 中的积分形式，$\operatorname{supp}(K_{\delta})\subset[0,\delta]$，或离散递归形式）。这使得 $\hat{u}(t)$ 被构建为 $\mathbf{R}$ 最近历史的加权平均或期望。

###### 命题 D.1 ($L^{2}$ 能量收缩)。

让可观测代理场 $\mathbf{R}(t)$ 属于 $L^{2}([0,1];\mathbb{R}^{d})$，用任意非负单位质量核 $K_{\delta}$ 进行卷积生成的弦场为 $\hat{u}(t)$。弦场的总时间动能严格小于或等于代理场的动能：$\int_{0}^{1}\|\hat{u}(t)\|^{2}\,dt\leq\int_{0}^{1}\|\mathbf{R}(t)\|^{2}\,dt.$ (D.2) 此外，当 $K_{\delta}$ 不是狄拉克δ函数（即进行非平凡平均）且 $\mathbf{R}(t)$ 在 $[0,1]$ 上几乎处处不常数时，该不等式是*严格的*。

证明。

证明依赖于平方 $\ell_{2}$-范数的严格凸性和詹森不等式。 1. 点态詹森不等式。对于任何固定时刻 $t$，我们将 $\hat{u}(t)$ 视为向量值随机变量 $Z_{s}:=\mathbf{R}(t-s)$ 的期望，其中概率测度为 $d\mathbb{P}(s)=K_{\delta}(s)\,ds$。我们有 $\hat{u}(t)=\int_{\mathbb{R}}\mathbf{R}(t-s)K_{\delta}(s)\,ds=\mathbb{E}_{s\sim K_{\delta}}[\mathbf{R}(t-s)]$。(D.3) 令 $\varphi(z)=\|z\|^{2}$。该函数在 $\mathbb{R}^{d}$ 上是严格凸的。根据詹森不等式：$\|\hat{u}(t)\|^{2}=\varphi(\mathbb{E}[Z_{s}])\leq\mathbb{E}[\varphi(Z_{s})]=\int_{\mathbb{R}}\|\mathbf{R}(t-s)\|^{2}K_{\delta}(s)\,ds$。(D.4) 当且仅当随机变量 $Z_{s}$ 几乎到处是常数时，等式成立，即 $\mathbf{R}(t-s)$ 在 $K_{\delta}$ 的支持下对于 $s$ 是常数。 2. 积分和费布尼定理。我们对时间区间 $t\in[0,1]$ 上的这个点态不等式进行积分。为简单起见，我们可以考虑所有函数在区间 $[0,1]$ 外部为零，并对 $\mathbb{R}$ 进行积分。

$\int_{0}^{1}\|\hat{u}(t)\|^{2}\,dt$ $\leq\int_{\mathbb{R}}\left(\int_{\mathbb{R}}\|\mathbf{R}(t-s)\|^{2}K_{\delta}(s)\,ds\right)\,dt$
$=\int_{\mathbb{R}}K_{\delta}(s)\left(\int_{\mathbb{R}}\|\mathbf{R}(t-s)\|^{2}\,dt\right)\,ds$，我们通过汤内利定理交换了积分的顺序（因为被积函数是非负的）。通过替换 $\tau=t-s$（一个简单的平移），内积分变为 $\int_{\mathbb{R}}\|\mathbf{R}(\tau)\|^{2}\,d\tau=\int_{0}^{1}\|\mathbf{R}(t)\|^{2}\,dt$。因此，$\int_{0}^{1}\|\hat{u}(t)\|^{2}\,dt$ $\leq\int_{\mathbb{R}}K_{\delta}(s)\left(\int_{0}^{1}\|\mathbf{R}(t)\|^{2}\,dt\right)\,ds$
$=\left(\int_{\mathbb{R}}K_{\delta}(s)\,ds\right)\left(\int_{0}^{1}\|\mathbf{R}(t)\|^{2}\,dt\right)$。由于核 $K_{\delta}$ 的质量为单位（$\int K_{\delta}(s)\,ds=1$），我们得出了所需的结果：$\int_{0}^{1}\|\hat{u}(t)\|^{2}\,dt\leq\int_{0}^{1}\|\mathbf{R}(t)\|^{2}\,dt$。（D.5）3. 严格不等式。当条件 (D.4) 中的逐点詹森不等式在正测度的 $t$ 集合上严格时，不等式是严格的。如果 $\mathbf{R}(t-s)$ 在 $K_{\delta}$ 的支撑上对于 $s$ 不是常数，就会发生这种情况。如果 $K_{\delta}$ 不是狄拉克 δ 函数（即其支撑具有正测度），而且 $\mathbf{R}(t)$ 几乎处处不是常数，那么这个条件将得到满足，从而保证总能量的严格减少。 ∎

###### 注 D.2 （Benamou–Brenier 能量的收缩）。

该命题直接扩展到完整的 Benamou–Brenier 能量泛函。上述证明对每个 $x\in\mathbb{R}^{d}$ 都适用点wise。$\int_{0}^{1}\frac{1}{2}\|\hat{u}(x,t)\|^{2}\,dt\leq\int_{0}^{1}\frac{1}{2}\|\mathbf{R}(x,t)\|^{2}\,dt.$ （D.6）因此，我们可以乘以非负密度 $\rho_{t}(x)$ 并对 $x$ 积分：$\mathcal{E}[\hat{u};\rho]$ $=\int_{0}^{1}\int\frac{1}{2}\|\hat{u}(x,t)\|^{2}\rho_{t}(x)\,dx\,dt$
$\leq\int_{0}^{1}\int\frac{1}{2}\|\mathbf{R}(x,t)\|^{2}\rho_{t}(x)\,dx\,dt=\mathcal{E}[\mathbf{R};\rho]$。因此，Chord 控制场 $\hat{u}$ 产生的动态流动具有严格低于（或等于）天真的代理场 $\mathbf{R}$ 的动能。这个一般的 $L^{2}$ 收缩性质在我们的特定估计器中得以体现。来自方程 (D.7) 的一般最小化器是先验 $\hat{u}_{t-\delta}$ 和窗口内观测值 $\mathbf{R}(\xi)$ 的凸组合。

###### 推论 D.3 (逐点能量界限)。

和弦控制场估计量 $\hat{u}_{t}(x_{\tau})$ 的一般解为 $\hat{u}_{t}(x_{\tau})=\frac{W_{t}\,\hat{u}_{t-\delta}(x_{\tau})+\int_{t-\delta}^{t}\mathbf{R}(x_{\tau},\xi)\,d\xi}{W_{t}+\delta I}$ (D.7)（假设 $W_{t}$ 是单位矩阵的标量倍数，$W_{t}=w_{t}I$），满足逐点能量界限：$\|\hat{u}_{t}(x_{\tau})\|^{2}\leq\frac{w_{t}\,\|\hat{u}_{t-\delta}(x_{\tau})\|^{2}+\int_{t-\delta}^{t}\|\mathbf{R}(x_{\tau},\xi)\|^{2}\,d\xi}{w_{t}+\delta}.$ (D.8) 此外，应用主文本中的一阶近似（即 $w_{t}=t$，$\hat{u}_{t-\delta}(x_{\tau})\approx\mathbf{R}(x_{\tau},t-\delta)$，以及 $\int_{t-\delta}^{t}\mathbf{R}(\cdot,\xi)d\xi\approx\delta\mathbf{R}(\cdot,t)$）得出最终界限：$\|\hat{u}_{t}(x_{\tau})\|^{2}\leq\frac{t\,\|\mathbf{R}(x_{\tau},t-\delta)\|^{2}+\delta\,\|\mathbf{R}(x_{\tau},t)\|^{2}}{t+\delta}.$ (D.9)

证明。

估计量 $\hat{u}_{t}(x_{\tau})$ 是向量集合 $\{\hat{u}_{t-\delta}(x_{\tau})\}\cup\{\mathbf{R}(x_{\tau},\xi)\}_{\xi\in[t-\delta,t]}$ 的凸组合（加权平均）。第一个不等式是通过将严格凸函数 $\varphi(z)=\|z\|^{2}$ 应用于詹森不等式直接得到的。第二个不等式是将相同原理直接应用于最终的近似估计量 $\hat{u}_{t}(x_{\tau})=\frac{t}{t+\delta}\mathbf{R}(x_{\tau},t-\delta)+\frac{\delta}{t+\delta}\mathbf{R}(x_{\tau},t)$，这是两个端点代理场的凸组合。 ∎

###### 引理 D.4 （在编辑控制场下显式欧拉法的局部截断误差）。

考虑在一个时间步 $[t_{n},t_{n+1}]$ 上的常微分方程，具有 $t_{n+1}=t_{n}+h$，$\dot{x}(t)=u(x(t),t),\quad x(t)\in\mathbb{R}^{d}.$ (D.10) 假设存在一个集合 $\mathcal{U}\subset\mathbb{R}^{d}\times[t_{n},t_{n+1}]$，该集合包含精确轨迹，并且在该集合上满足 $\|\partial_{t}u\|_{L^{\infty}(\mathcal{U})},\;\|\partial_{x}u\|_{L^{\infty}(\mathcal{U})},\;\|u\|_{L^{\infty}(\mathcal{U})}\;<\;\infty.$ (D.11) 定义一步局部截断误差为 $\tau_{n+1}\;:=\;x(t_{n+1})-\big{(}x(t_{n})+h\,f(x(t_{n}),t_{n})\big{)}.$ (D.12) 则有 $\|\tau_{n+1}\|\;\leq\;\frac{h^{2}}{2}\,M_{f},$ (D.13) 其中 $M_{f}\;:=\;\sup_{(x,t)\in\mathcal{U}}\big{\|}\,\partial_{t}f(x,t)+\partial_{x}f(x,t)\,f(x,t)\,\big{\|}.$ (D.14) 特别地，因为 $f=u$，所以 $M_{f}\;\leq\;\|\partial_{t}u\|_{L^{\infty}(\mathcal{U})}+\|\partial_{x}u\|_{L^{\infty}(\mathcal{U})}\,\|u\|_{L^{\infty}(\mathcal{U})}.$ (D.15) 证明：根据常数变换公式，$x(t_{n+1})\ =\ x(t_{n})+\int_{t_{n}}^{t_{n+1}}f\big{(}x(s),s\big{)}\,ds.$ (D.16) 使用链式法则和 $\dot{x}(s)=f(x(s),s)$，有 $\frac{d}{ds}f\big{(}x(s),s\big{)}$ $=\partial_{t}f\big{(}x(s),s\big{)}+\partial_{x}f\big{(}x(s),s\big{)}\,\dot{x}(s)$
$=\partial_{t}f\big{(}x(s),s\big{)}+\partial_{x}f\big{(}x(s),s\big{)}\,f\big{(}x(s),s\big{)}.$ (D.17) 从 $t_{n}$ 积分到 $s\in[t_{n},t_{n+1}]$ 得到 $f\big{(}x(s),s\big{)}=f\big{(}x(t_{n}),t_{n}\big{)}+\int_{t_{n}}^{s}\big{(}\partial_{t}f+\partial_{x}f\,f\big{)}\big{(}x(r),r\big{)}\,dr.$ (D.18) 将 (D.18) 代入 (D.16) 并减去显式欧拉更新：$\tau_{n+1}$ $=\int_{t_{n}}^{t_{n+1}}\!\!\Big{(}f\big{(}x(s),s\big{)}-f\big{(}x(t_{n}),t_{n}\big{)}\Big{)}\,ds$ (D.19)
$=\int_{t_{n}}^{t_{n+1}}\!\!\int_{t_{n}}^{s}\big{(}\partial_{t}f+\partial_{x}f\,f\big{)}\big{(}x(r),r\big{)}\,dr\,ds.$

取范数并利用 $M_{f}$ 的定义，$\|\tau_{n+1}\| \leq \int_{t_{n}}^{t_{n+1}} \int_{t_{n}}^{s} \big{\|} \big{(} \partial_{t}f + \partial_{x}f\,f \big{)} \big{(} x(r),r \big{)} \big{\|} \, dr \, ds$ (D.20)
$\leq \int_{t_{n}}^{t_{n+1}} \int_{t_{n}}^{s} M_{f} \, dr \, ds = \frac{h^{2}}{2} M_{f}$，这证明了 (D.13)。由于 $f=u$，我们可以直接得到 $\big{\|} \partial_{t}f + \partial_{x}f\,f \big{\|} \leq \|\partial_{t}u\| + \|\partial_{x}u\|\,\|u\|$，(D.21) 由此 (D.15) 通过对 $\mathcal{U}$ 取上确界得出。 ∎

###### 命题 D.5 （和弦控制场的一致性界限）。

令 $f_{\text{nai}}(x,t) = \mathbf{R}(x,t)，$ (D.22) $f_{\text{cho}}(x,t) = (K_{\delta} * \mathbf{R})(x,t)，$ 其中卷积仅在时间上作用，

$(K_{\delta}*\mathbf{R})(x,t)\ =\ \int_{\mathbb{R}}K_{\delta}(t-s)\,\mathbf{R}(x,s)\,ds,$ (D.23) 其中$K_{\delta}\in L^{1}(\mathbb{R})$为非负核，满足$\int_{\mathbb{R}}K_{\delta}(s)\,ds=1$。假设存在一个集合$\mathcal{U}\subset\mathbb{R}^{d}\times[t_{n},t_{n+1}]$，包含一步内的精确轨迹，并且在该区域内，$\|\partial_{t}u\|_{L^{\infty}(\mathcal{U})},\,\|\partial_{x}u\|_{L^{\infty}(\mathcal{U})}\,<\,\infty,$ (D.24) $\|\partial_{t}\mathbf{R}\|_{L^{\infty}(\mathcal{U})},\,\|\partial_{x}\mathbf{R}\|_{L^{\infty}(\mathcal{U})},\,\|\mathbf{R}\|_{L^{\infty}(\mathcal{U})}\,<\,\infty.$ 定义$f=u$的可计算一致性代理为$\mathcal{C}(u;\mathcal{U}):=\|\partial_{t}u\|_{L^{\infty}(\mathcal{U})}+\|\partial_{x}u\|_{L^{\infty}(\mathcal{U})}\,\|u\|_{L^{\infty}(\mathcal{U})}.$ (D.25) 则弦控制场不会增加一致性界限：$\mathcal{C}(K_{\delta}*\mathbf{R};\mathcal{U})\ \leq\ \mathcal{C}(\mathbf{R};\mathcal{U}).$ (D.26) 因此，来自引理D.4的局部截断误差常数$M_{f}$满足$M_{f_{\text{cho}}}\leq\mathcal{C}(K_{\delta}*\mathbf{R};\mathcal{U})\leq\mathcal{C}(\mathbf{R};\mathcal{U}).$ (D.27) 进而，显式欧拉局部截断误差具有界限$\|\tau_{n+1}^{\text{ehm}}\|\ \leq\ \frac{h^{2}}{2}\,\mathcal{C}(K_{\delta}*\mathbf{R};\,\mathcal{U})\ \leq\ \frac{h^{2}}{2}\,\mathcal{C}(\mathbf{R};\,\mathcal{U})\,.$ (D.28)

证明。

由于卷积仅作用于时间且 $K_{\delta}$ 不依赖于 $x$，空间导数和时间导数与卷积可交换：$\partial_{t}(K_{\delta}*\mathbf{R})\ =K_{\delta}*(\partial_{t}\mathbf{R}),\qquad\partial_{x}(K_{\delta}*\mathbf{R})\ =K_{\delta}*(\partial_{x}\mathbf{R}).$（D.29）根据杨氏 $L^{1}$–$L^{\infty}$ 不等式，且 $\|K_{\delta}\|_{L^{1}}=1$，我们有 $\|K_{\delta}*Z\|_{L^{\infty}(\mathcal{U})}\,\leq\,\|Z\|_{L^{\infty}(\mathcal{U})},\qquad Z\in\{\mathbf{R},\,\partial_{t}\mathbf{R},\,\partial_{x}\mathbf{R}\}.$（D.30）

在 (D.25) 中将 (D.29)–(D.30) 逐项应用于 $u=K_{\delta}*\mathbf{R}$，可得不等式 $\|\partial_{t}(K_{\delta}*\mathbf{R})\|_{L^{\infty}(\mathcal{U})} \leq \|\partial_{t}\mathbf{R}\|_{L^{\infty}(\mathcal{U})},$ $\|\partial_{x}(K_{\delta}*\mathbf{R})\|_{L^{\infty}(\mathcal{U})} \leq \|\partial_{x}\mathbf{R}\|_{L^{\infty}(\mathcal{U})},$ (D.31) 以及 $\|K_{\delta}*\mathbf{R}\|_{L^{\infty}(\mathcal{U})} \leq \|\mathbf{R}\|_{L^{\infty}(\mathcal{U})}$。将 (D.31) 代入 (D.25) 中可得 (D.26)。关于局部截断误差的联系，回顾引理 D.4，得 $M_{f}\ =\ \sup_{(x,t)\in\mathcal{U}}\big{\|}\,\partial_{t}f(x,t)+\partial_{x}f(x,t)\,f(x,t)\,\big{\|}\,\leq\,\mathcal{C}(u;\mathcal{U})$，其中 (D.32) 中 $f=u$。对 $u=\mathbf{R}$ 和 $u=K_{\delta}*\mathbf{R}$ 进行求解，可得 (D.27)，进而通过引理 D.4 得到 (D.28)。∎

###### 定理 D.6 (全局 $O(h)$ 收敛；弦法具有更小的常数)。

设 $t_{n}=t_{0}+nh$，考虑显式欧拉法 $x_{n+1}=x_{n}+h\,u(x_{n},t_{n})$。其中 $u\in\{\mathbf{R},\,K_{\delta}*\mathbf{R}\}$，$K_{\delta}$ 是来自命题 D.5 的仅时间核。假设存在 $\mathcal{U}_{T}$ 包含在 $[t_{0},T]$ 上的精确轨迹和数值轨迹，使得 $\|\partial_{x}u\|_{L^{\infty}(\mathcal{U}_{T})},\ \|\partial_{t}u\|_{L^{\infty}(\mathcal{U}_{T})},\ \|\partial_{x}\mathbf{R}\|_{L^{\infty}(\mathcal{U}_{T})},\ \|\partial_{t}\mathbf{R}\|_{L^{\infty}(\mathcal{U}_{T})},\ \|\mathbf{R}\|_{L^{\infty}(\mathcal{U}_{T})}<\infty.$ 定义 $L_{u}:=\|\partial_{x}u\|_{L^{\infty}(\mathcal{U}_{T})},$ $M_{u}:=\sup_{(x,t)\in\mathcal{U}_{T}}\big{\|}\partial_{t}u+\partial_{x}u\,u\,\big{\|}.$ 然后，对于 $e_{n}^{u}:=\|x^{u}(t_{n})-x_{n}^{u}\|$，对所有 $0\leq n\leq N$，有 $e_{n}^{u}\ \leq\ \frac{h\,M_{u}}{2L_{u}}\Big{(}\exp(L_{u}\,t_{n})-1\Big{)}，$ 并且当 $L_{u}=0$ 时，有约定 $e_{n}^{u}\leq\frac{h\,t_{n}}{2}M_{u}$。此外，$L_{f_{\mathrm{cho}}}\leq L_{f_{\mathrm{nai}}},\qquad M_{f_{\mathrm{cho}}}\leq M_{f_{\mathrm{nai}}},$ 因此在 $t_{N}=T$ 时，存在 $\,\mathsf{C}_{\mathrm{cho}}\leq\mathsf{C}_{\mathrm{nai}}$ 与 $h$ 无关，使得 $e_{N}^{\mathrm{cho}}\leq\mathsf{C}_{\mathrm{cho}}\,h,\qquad e_{N}^{\mathrm{nai}}\leq\mathsf{C}_{\mathrm{nai}}\,h.$

证明。

固定 $u$ 并令 $L=\|\partial_{x}f\|_{L^{\infty}}$，$M=M_{u}$。根据引理 D.4，有 $e_{n+1}^{u}\leq(1+hL)\,e_{n}^{u}+\frac{h^{2}}{2}M.$ (D.39)

离散格伦沃尔不等式给出 $e_{n}^{u}\leq\frac{hM}{2}\frac{(1+hL)^{n}-1}{hL}\leq\frac{hM}{2L}\big{(}\exp(Lt_{n})-1\big{)}$，（D.40）即为（D.36）。对于比较，时间卷积与 $\partial_{t},\partial_{x}$ 之间可交换，并且是 $L^{1}$–$L^{\infty}$ 非扩展的，因此有 $\|\partial_{x}(K_{\delta}*\mathbf{R})\|_{\infty}\leq\|\partial_{x}\mathbf{R}\|_{\infty},\quad\|K_{\delta}*\mathbf{R}\|_{\infty}\leq\|\mathbf{R}\|_{\infty}$，（D.41）$\|\partial_{t}(K_{\delta}*\mathbf{R})\|_{\infty}\leq\|\partial_{t}\mathbf{R}\|_{\infty}$。因此 $L_{f_{\mathrm{cho}}}\leq L_{f_{\mathrm{nai}}}$，并且根据命题 D.5，有 $M_{f_{\mathrm{cho}}}\leq M_{f_{\mathrm{nai}}}$，从而证明了（D.37）和（D.38）。∎

###### 备注 D.7 （定理 D.6 的结论）。

证明通过误差递归（式 (D.39)）、局部误差界限（引理 D.4）和离散格朗瓦尔不等式建立了显式欧拉方法的标准 $O(h)$ 全局收敛。关键的见解是，为弦控制法的全局误差常数 $C(f)$ 较小。这是因为弦场的时间导数 $\partial_{t}f_{\mathrm{cho}}$ 通过卷积表现出 $L^{\infty}$ 收缩（平滑性）（命题 D.5），并且其场幅值 $f_{\mathrm{cho}}$ 不会增加。这直接降低了一致性常数，确保在相同的步长 $h$ 下全局误差界限更小。定理 D.6 确立全局 $O(h)$ 收敛误差受一致性常数 $C(f)$ 的支配，并且 $C(f_{\mathrm{cho}})\leq C(f_{\mathrm{nai}})$。这意味着在相同的步长 $h$ 下，弦控制路径的全局误差被天真路径的全局误差所限制，即 Global Error${}^{\mathrm{cho}}\leq$ Global Error${}^{\mathrm{nai}}$。

###### 推论 D.8 （在 $f=u$ 下的 BIBO 有界性）。

假设编辑场 $u$ 至多具有线性增长，例如，对所有 $(x,t)$ 在关注的领域内，有 $\|u(x,t)\|\leq\beta\|x\|+b$。那么一步显式欧拉更新 $x_{n+1}=x_{n}+h\,u(x_{n},t_{n})$ 满足 $\|x_{n+1}\|\leq(1+h\beta)\|x_{n}\|+h\,b.$ (D.42) 另外，如果只需要平凡的界限（在没有增长假设的情况下），则有 $\|x_{n+1}\|\leq\|x_{n}\|+h\,\|u(x_{n},t_{n})\|.$ (D.43)

## 附录E 优化控制领域的差距

我们现在分析我们估计量与“真实”最优控制 $u^{\star}$ 之间的差距。我们将 $u^{\star}$ 解释为在受控连续性方程下最小化 Benamou–Brenier 能量的解：$\partial_{t}\rho_{t}+\nabla\cdot\big{(}\rho_{t}\,u\big{)}=0$。（公式 E.1）以下定理将 $\mathbf{R}(t)$ 表述为 $u^{\star}(t)$ 的噪声观测，并表明 Chord 估计量 $\hat{u}(t)$ 起到风险降低的平滑作用。

###### 定理 E.1 （通过核平滑减少风险）。

设真实的最优控制 $u^{\star}:\mathbb{R}\to\mathbb{R}^{d}$ 是 $C^{2}$（二阶连续可微）。我们观察代理场 $\mathbf{R}(t)=u^{\star}(t)+\eta(t),$（E.2），其中噪声过程 $\eta(t)$ 满足以下条件：
- 零均值：对于所有 $t$，有 $\mathbb{E}[\eta(t)]=0$。
- 不相关性：对于几乎所有 $s\neq r$，有 $\mathbb{E}[\eta(s)\eta(r)^{\top}]=0$。
- 有界方差： $\mathbb{E}[\|\eta(t)\|^{2}]=\sigma^{2}(t)\leq\bar{\sigma}^{2}<\infty$。 设 $K$ 为非负单位质量二阶核，即 $\int K(s)ds=1$，$\int sK(s)ds=0$。定义核族 $K_{\delta}(s)=\frac{1}{\delta}K(\frac{s}{\delta})$，带宽为 $\delta>0$，以及和弦估计量 $\hat{u}(t)=(K_{\delta}*\mathbf{R})(t)=\int K_{\delta}(s)\mathbf{R}(t-s)\,ds.$ （E.3）然后，和弦估计量在时间 $t$ 的均方误差（风险）受到以下限制：

$\boxed{\mathbb{E}[\|\hat{u}(t)-u^{\star}(t)\|^{2}]\leq\underbrace{c_{1}\delta^{4}\|u^{\star\prime\prime}\|_{\infty}^{2}}_{\text{偏差}^{2}}+\underbrace{\|K_{\delta}\|_{L^{2}}^{2}\sigma^{2}(t)}_{\text{方差}}},$ (E.4) 其中 $c_{1}=\frac{1}{4}m_{2}(K)^{2}$，且 $m_{2}(K)=\int s^{2}K(s)ds$。相比之下，简单估计量的风险 $\mathbf{R}(t)$ 为 $\mathbb{E}[\|\mathbf{R}(t)-u^{\star}(t)\|^{2}]=\sigma^{2}(t)$。对于非退化核，选择合适的 $\delta$（见备注 E.3）确保和弦估计量实现严格较低的风险。备注 E.2（因果（一侧）核）。假设 $\int sK(s)ds=0$（二阶核）要求 $K$ 为对称，这不是因果的。如果我们强制要求因果的、非负的核（例如，如我们推导中所示，$\mathrm{supp}(K)\subset[0,1]$），则 $m_{1}(K)=\int sK(s)ds>0$。泰勒展开（证明中的步骤 2）将被一阶项主导，导致偏差为 $O(\delta)$，平方偏差为 $O(\delta^{2})$。风险界限变为 $O(\delta^{2})+O(\delta^{-1})\sigma^{2}(t)$，但风险降低的结论依然成立。

证明。

我们将均方误差（风险）分解为其平方偏差和方差成分。 $\mathbb{E}[\|\hat{u}(t)-u^{\star}(t)\|^{2}]$ $=\underbrace{\|\mathbb{E}[\hat{u}(t)]-u^{\star}(t)\|^{2}}_{\text{偏差}^{2}}$ (A) $+\underbrace{\mathbb{E}[\|\hat{u}(t)-\mathbb{E}[\hat{u}(t)]\|^{2}]}_{\text{方差}}.$

### 1. 偏差项的界限

通过期望的线性性质和卷积，结合(N1) ($\mathbb{E}[\eta(t)]=0$)，估计量的期望值为：$\mathbb{E}[\hat{u}(t)]$ $=\mathbb{E}[(K_{\delta}*(u^{\star}+\eta))(t)]$ (E.5)
$=(K_{\delta}*u^{\star})(t)+(K_{\delta}*\mathbb{E}[\eta])(t)$
$=(K_{\delta}*u^{\star})(t)$。偏差是这个期望值与真实值之间的差异：$\mathrm{Bias}(t)=(K_{\delta}*u^{\star})(t)-u^{\star}(t)=\int K_{\delta}(s)\big{(}u^{\star}(t-s)-u^{\star}(t)\big{)}\,ds.$ (E.6) 我们在$s=0$处对$u^{\star}(t-s)$进行二阶泰勒展开：$u^{\star}(t-s)=u^{\star}(t)-su^{\star\prime}(t)+\frac{s^{2}}{2}u^{\star\prime\prime}(t-\theta_{s}s),\quad\theta_{s}\in(0,1).$ (E.7) 将其代入偏差积分中：$\mathrm{Bias}(t)$ $=\int K_{\delta}(s)\left(-su^{\star\prime}(t)+\frac{s^{2}}{2}u^{\star\prime\prime}(\dots)\right)\,ds$
$=-u^{\star\prime}(t)\underbrace{\int sK_{\delta}(s)\,ds}_{=0\text{ (二阶)}}+\frac{1}{2}\int s^{2}K_{\delta}(s)u^{\star\prime\prime}(\dots)\,ds.$ 由于二阶核假设，第一个项消失。我们对剩余部分进行界定：$\|\mathrm{Bias}(t)\|$ $\leq\frac{1}{2}\int s^{2}K_{\delta}(s)\|u^{\star\prime\prime}(t-\theta_{s}s)\|\,ds$
$\leq\frac{1}{2}\|u^{\star\prime\prime}\|_{\infty}\int s^{2}K_{\delta}(s)\,ds.$ 由于 $\int s^{2}K_{\delta}(s)ds=\int s^{2}\frac{1}{\delta}K(\frac{s}{\delta})ds=\delta^{2}\int u^{2}K(u)du=\delta^{2}m_{2}(K)$, 有 $\|\mathrm{Bias}(t)\|$ $\leq\frac{1}{2}m_{2}(K)\delta^{2}\|u^{\star\prime\prime}\|_{\infty}.$ 将其平方可得公式(A)的第一个项的界限：$\|\mathrm{Bias}(t)\|^{2}\leq\frac{1}{4}m_{2}(K)^{2}\delta^{4}\|u^{\star\prime\prime}\|^{2}_{\infty}.$ (B)

### 2. 方差项的界限

方差项是中心化估计量 $\zeta(t)$ 的期望范数：$\zeta(t)=\hat{u}(t)-\mathbb{E}[\hat{u}(t)]=(K_{\delta}*\eta)(t)=\int K_{\delta}(s)\eta(t-s)\,ds.$ (E.8) 我们将平方范数写为内积并应用 Fubini 定理：$\mathrm{Var}(t)$ $=\mathbb{E}[\langle\zeta(t),\zeta(t)\rangle]$
$=\mathbb{E}\left[\left\langle\int K_{\delta}(s)\eta(t-s)ds,\int K_{\delta}(r)\eta(t-r)dr\right\rangle\right]$
$=\iint K_{\delta}(s)K_{\delta}(r)\mathbb{E}[\langle\eta(t-s),\eta(t-r)\rangle]\,ds\,dr.$ 根据假设 (N2)，噪声是无关的，因此当 $s\neq r$（或 $t-s\neq t-r$）时的交叉项期望值（几乎处处）为零。积分简化为对角线 $s=r$：$\mathrm{Var}(t)$ $=\int K_{\delta}(s)^{2}\mathbb{E}[\|\eta(t-s)\|^{2}]\,ds$
$=\int K_{\delta}(s)^{2}\sigma^{2}(t-s)\,ds.$ 将局部方差界定为 $t$ 时的值（或由 $\sup\sigma^{2}$ 界定）：$\mathrm{Var}(t)\leq\sigma^{2}(t)\int K_{\delta}(s)^{2}\,ds=\sigma^{2}(t)\|K_{\delta}\|^{2}_{L^{2}}.$ (C)

### 3. 组合界限

将（B）和（C）代入（A）得到定理的风险界。相比之下，朴素估计器的风险（对应于 $K=\delta_{0}$，一个狄拉克δ函数）为 $\mathbb{E}[\|\mathbf{R}(t)-u^{\star}(t)\|^{2}]=\mathbb{E}[\|\eta(t)\|^{2}]=\sigma^{2}(t)$。由于对于任何非退化核 $\|K_{\delta}\|^{2}_{L^{2}}<\infty$（特别是对于 $\delta>0$，有 $\|K_{\delta}\|^{2}_{L^{2}}\propto\delta^{-1}<\infty$），和弦估计器实现了方差的减少。通过适当地选择 $\delta$ 来平衡 $O(\delta^{4})$ 的偏差和 $O(\delta^{-1})\sigma^{2}$ 的方差，整体风险得到严格降低。 ∎

###### 注 E.3（最优带宽）。

$L^{2}$ 范数的缩放为 $\|K_{\delta}\|^{2}_{L^{2}}=\int\frac{1}{\delta^{4}}K(\frac{s}{\delta})^{2}ds=\frac{\|K\|^{2}_{L^{2}}}{\delta}$。 风险界限的缩放为：$\mathrm{Risk}(\delta)\lesssim c_{1}\delta^{4}\|u^{\star\prime\prime}\|^{2}_{\infty}+\frac{\|K\|^{2}_{L^{2}}}{\delta}\sigma^{2}(t)$。（E.9）对 $\delta$ 进行最小化得到经典的二阶核平滑的最佳带宽，$\delta^{\star}\asymp\left(\frac{\|K\|^{2}_{L^{2}}\sigma^{2}(t)}{\|u^{\star\prime\prime}\|^{2}_{\infty}}\right)^{1/5}$。

###### 定理 E.4 （Gap to Benamou–Brenier 最优能量）。

设 $u^{\star}$ 为在可行控制空间 $\mathcal{U}$ 中真实的、能量最小化的最优控制。令 $\mathcal{U}_{\delta}\subset\mathcal{U}$ 为在大小为 $\delta$ 的网格上，按时间分段线性的控制子空间（即，弦）。设 $P_{\delta}:\mathcal{U}\rightarrow\mathcal{U}_{\delta}$ 为对该子空间的 $L^{2}_{\rho}$-正交投影，其中 $L^{2}_{\rho}$ 范数由 Benamou–Brenier 能量泛函 $\mathcal{E}[u;\rho]$ 引导。如果我们将理想化的弦估计器 $\hat{u}$ 与该投影等同，即 $\hat{u}=P_{\delta}u^{\star}$，则能量差距有界：$\mathcal{E}[\hat{u};\rho]-\mathcal{E}[u^{\star};\rho]\leq\|(I-P_{\delta})u^{\star}\|_{\rho}\cdot\|u^{\star}\|_{\rho}.$ (E.10) 此外，如果 $u^{\star}\in H^{1}$（即，$\partial_{t}u^{\star}$ 属于 $L^{2}_{\rho}$），投影的近似误差为 $O(\delta)$，最终界限为：$\mathcal{E}[\hat{u};\rho]-\mathcal{E}[u^{\star};\rho]\leq C\delta\|\partial_{t}u^{\star}\|_{\rho}\|u^{\star}\|_{\rho}=O(\delta).$ (E.11)

证明。

证明分为三个步骤：定义加权希尔伯特空间、应用投影恒等式以及使用逼近理论界定投影误差。1. 加权希尔伯特空间与能量。我们定义 $H:=L^{2}_{\rho}([0,1]\times\Omega;\mathbb{R}^{d})$ 为由密度 $\rho_{t}(x)$ 权重的向量场的希尔伯特空间。内积为：$\langle a,b\rangle_{\rho}:=\int_{0}^{1}\int_{\Omega}a(x,t)\cdot b(x,t)\rho_{t}(x)\,dx\,dt,$ (E.12)，其诱导范数为 $\|a\|_{\rho}^{2}=\langle a,a\rangle_{\rho}$。Benamou-Brenier 动能为 $\mathcal{E}[u;\rho]=\frac{1}{2}\|u\|_{\rho}^{2}$。我们将 $P_{\delta}:H\rightarrow\mathcal{U}_{\delta}$ 定义为对该内积下的分段线性函数（弦）的正交投影。我们分析理想化的无噪声估计器 $\hat{u}=P_{\delta}u^{\star}$。2. 投影恒等式与上界。对于任何 $u\in H$，我们使用代数恒等式 $\langle(P_{\delta}-I)u,(P_{\delta}+I)u\rangle_{\rho}=\langle P_{\delta}u,P_{\delta}u\rangle_{\rho}-\langle u,u\rangle_{\rho}$，得到：$\|P_{\delta}u\|_{\rho}^{2}-\|u\|_{\rho}^{2}=\langle(P_{\delta}-I)u,(P_{\delta}+I)u\rangle_{\rho}.$ (E.13) 将其应用于 $u=u^{\star}$ 并除以 2：$\mathcal{E}[\hat{u};\rho]-\mathcal{E}[u^{\star};\rho]$ $=\frac{1}{2}\langle(P_{\delta}-I)u^{\star},(P_{\delta}+I)u^{\star}\rangle_{\rho}$ (E.14) $\leq\frac{1}{2}\|(I-P_{\delta})u^{\star}\|_{\rho}\cdot\|(I+P_{\delta})u^{\star}\|_{\rho}$ (E.15) 根据柯西-施瓦茨不等式。由于 $P_{\delta}$ 是正交投影，其算子范数为 $\|P_{\delta}\|\leq 1$。因此，由三角不等式可得：$\|(I+P_{\delta})u^{\star}\|_{\rho}\leq\|Iu^{\star}\|_{\rho}+\|P_{\delta}u^{\star}\|_{\rho}\leq\|u^{\star}\|_{\rho}+\|u^{\star}\|_{\rho}=2\|u^{\star}\|_{\rho}$ (E.16) 将其代入后，我们将常数 $\frac{1}{2}\cdot 2=1$ 吸收到不等式中：$\mathcal{E}[\hat{u};\rho]-\mathcal{E}[u^{\star};\rho]\leq\|(I-P_{\delta})u^{\star}\|_{\rho}\cdot\|u^{\star}\|_{\rho}.$ (E.17) 3. 弦空间的逼近误差 ($O(\delta)$)。项 $\|(I-P_{\delta})u^{\star}\|_{\rho}$ 是从子空间 $\mathcal{U}_{\delta}$ 逼近 $u^{\star}$ 时的最小 $L^{2}_{\rho}$ 误差。这是逼近理论中的一个标准结果（类似 Jackson 的不等式）。对于 Sobolev 空间 $H^{1}$ 中的函数 $u^{\star}$（意味着其一阶导数 $\partial_{t}u^{\star}$ 在 $L^{2}_{\rho}$ 中），在大小为 $\delta$ 的网格上最佳分段线性逼近的误差由一阶导数界定：$\|(I-P_{\delta})u^{\star}\|_{\rho}\leq C_{\text{app}}\delta\|\partial_{t}u^{\star}\|_{\rho}.$ (E.18) 这来自于对每个子区间 $[t_{k},t_{k+1}]$ 应用 Poincaré-Wirtinger 不等式并求和误差。常数 $C_{\text{app}}$ 取决于网格的光滑性，但与 $\delta$ 无关。将公式 (E.18) 代入公式 (E.17) 得到最终的 $O(\delta)$ 界限：$\mathcal{E}[\hat{u};\rho]-\mathcal{E}[u^{\star};\rho]\leq\big{(}C_{\text{app}}\delta\|\partial_{t}u^{\star}\|_{\rho}\big{)}\cdot\|u^{\star}\|_{\rho}=O(\delta).$ (E.19) ∎

###### 注 E.5 （真实正交投影的更紧界限）。

如果 $\hat{u}$ 正是 $L^{2}_{\rho}$-正交投影 $P_{\delta}u^{\star}$，那么毕达哥拉斯定理提供了一个更紧致（直观）的结果。由于 $u^{\star}=P_{\delta}u^{\star}+(I-P_{\delta})u^{\star}$ 是一个正交分解，我们有：$\|u^{\star}\|_{\rho}^{2}=\|P_{\delta}u^{\star}\|_{\rho}^{2}+\|(I-P_{\delta})u^{\star}\|_{\rho}^{2}.$ (E.20) 因此，能量差为：$\mathcal{E}[\hat{u};\rho]-\mathcal{E}[u^{\star};\rho]$ $=\frac{1}{2}\big{(}\|P_{\delta}u^{\star}\|_{\rho}^{2}-\|u^{\star}\|_{\rho}^{2}\big{)}$
$=-\frac{1}{2}\|(I-P_{\delta})u^{\star}\|_{\rho}^{2}$ (E.21)
$\leq 0.$ 这确认了在弦子空间的投影从不增加能量。在主证明中推导出的 $O(\delta)$ 界限是一个较松的上界，但其优势在于对准投影或因果平滑算子（如我们实现的核）同样适用，其算子范数被限制为 1。

###### 定理 E.6 （一步误差与稳定性条件（欧拉））。

假设(A2) ($u\in W^{1,\infty}$)，并且 $\mathbf{R}$ 与 $K_{\delta}*\mathbf{R}$ 在相关域上具有有界的一阶导数，其中 $K_{\delta}\geq 0$ 且 $\int K_{\delta}=1$。根据引理 D.4，朴素控制和和弦控制的一步局部截断误差的界限为：
$\|\tau^{\text{nai}}_{n+1}\| \leq \frac{1}{2}h^{2}C_{\text{nai}}$ (E.22)
$\|\tau^{\text{cho}}_{n+1}\| \leq \frac{1}{2}h^{2}C_{\text{cho}}$ (E.23)
其中 $C_{\mathrm{nai}}$ 和 $C_{\mathrm{cho}}$ 是全局一致性常数：
$\boxed{C_{\mathrm{nai}}:=\sup_{t\in[0,T]}\Big{(}\|\partial_{t}u\|+\|\partial_{x}u\|\,\|\mathbf{R}\|\Big{)},}$ (E.24)
$C_{\mathrm{cho}}:=\sup_{t\in[0,T]}\Big{(}\|\partial_{t}u\|+\|\partial_{x}u\|\,\|\hat{u}\|\Big{)}$。由于核 $K_{\delta}$ 的 $L^{\infty}$ 收缩性质，有 $C_{\mathrm{cho}} \leq C_{\mathrm{nai}}$。此外，显式欧拉方法的稳定性条件（例如，$hL<1$）仅依赖于 $L=\sup\|\partial_{x}u\|$，并且对于两个控制场都是相同的。

证明。

证明结合了引理 D.4、命题 D.5 和定理 D.6 的结果。1. 局部误差的特化（来自引理 D.4）。引理 D.4 提供了一个一般的一步误差界限：$\|\tau_{n+1}\|\leq\tfrac{1}{2}h^{2}\sup_{s\in[t_{n},t_{n+1}]}\Big{(}\|\partial_{t}f(x(s),s)\|+ \|\partial_{x}f(x(s),s)\|\cdot\|f(x(s),s)\|\Big{)}.$ 对于 $f=u$，我们有 $\partial_{x}f=\partial_{x}u$ 和 $\partial_{t}f=\partial_{t}u$。将这些替换为 $u_{\mathrm{nai}}=\mathbf{R}$ 和 $u_{\mathrm{cho}}=\hat{u}=K_{\delta}*\mathbf{R}$ 分别得到：$\|\tau^{\mathrm{nai}}_{n+1}\|\leq\tfrac{1}{2}h^{2}\sup_{s\in[t_{n},t_{n+1}]}\Big{(}\|\partial_{t}u+\dot{\mathbf{R}}\|+\|\partial_{x}u\|\cdot\|\mathbf{R}\|\Big{)}$ $\|\tau^{\mathrm{cho}}_{n+1}\|\leq\tfrac{1}{2}h^{2}\sup_{s\in[t_{n},t_{n+1}]}\Big{(}\|\partial_{t}u+K_{\delta}*\dot{\mathbf{R}}\|+\|\partial_{x}u\|\cdot\|\hat{u}\|\Big{)}.$ (E.25) 在全区间 $t\in[0,T]$ 上取上确界（而不仅仅是 $[t_{n},t_{n+1}]$）定义了定理中所述的全局常数 $C_{\mathrm{nai}}$ 和 $C_{\mathrm{cho}}$。2. 证明 $C_{\mathrm{cho}}\leq C_{\mathrm{nai}}$（来自命题 D.5）。常数 $C(f)$ 是时间导数项和场幅值项的总和。(i) 时间导数项：如命题 D.5 所示，非负单位质量核 $K_{\delta}$ 的 $L^{\infty}$ 收缩确保：$\sup_{t}\|\partial_{t}u+K_{\delta}*\dot{\mathbf{R}}\| \leq\sup_{t}\|\partial_{t}u\|+\sup_{t}\|K_{\delta}*\dot{\mathbf{R}}\| \leq\sup_{t}\|\partial_{t}u\|+\sup_{t}\|\dot{\mathbf{R}}\|.$ 这被 $\sup_{t}\|\partial_{t}u+\dot{\mathbf{R}}\|$ 所界限。(ii) 场幅值项：由于 $\|\hat{u}\|_{\infty}\leq\|\mathbf{R}\|_{\infty}$ （命题 D.5），该项也被 $\sup_{t}\|\mathbf{R}\|$ 所界限，这为朴素项 $\sup_{t}\|\mathbf{R}\|$ 提供了一个保守界限。由于 $C_{\mathrm{cho}}$ 的两个组成部分均小于或等于 $C_{\mathrm{nai}}$ 中对应的部分，因此我们有 $C_{\mathrm{cho}}\leq C_{\mathrm{nai}}$。

###### 命题 E.7 （显式欧拉法的稳定性不受控制设计的影响）。

考虑在时刻 $t_{n}$ 对于 $\dot{x}(t)=u(x(t),t),$ (E.26) 的一个显式欧拉步长，其中 $u\in\{\mathbf{R},\,K_{\delta}*\mathbf{R}\}$，且时间卷积为 $(K_{\delta}*\mathbf{R})(x,t)=\int_{\mathbb{R}}K_{\delta}(t-s)\,\mathbf{R}(x,s)\,ds,\qquad K_{\delta}\geq 0,\,\int_{\mathbb{R}}K_{\delta}=1.$ (E.27) 令 $\mathcal{U}\subset\mathbb{R}^{d}\times[t_{n},t_{n+1}]$ 包含精确的一步轨迹，并假设 $\|\partial_{x}u\|_{L^{\infty}(\mathcal{U})},\;\|\partial_{x}\mathbf{R}\|_{L^{\infty}(\mathcal{U})}<\infty.$ (E.28) 定义步长 $n$ 的雅可比界限为 $L_{\mathrm{nai}}:=\|\partial_{x}u\|_{L^{\infty}(\mathcal{U})}+\|\partial_{x}\mathbf{R}\|_{L^{\infty}(\mathcal{U})},$ (E.29)
$L_{\mathrm{cho}}:=\|\partial_{x}u\|_{L^{\infty}(\mathcal{U})}+\|\partial_{x}(K_{\delta}*\mathbf{R})\|_{L^{\infty}(\mathcal{U})}.$ 然后，利用时间卷积和杨氏的 $L^{1}$–$L^{\infty}$ 不等式，得到 $L_{\mathrm{cho}}\,\leq\,L_{\mathrm{nai}}.$ (E.30) 结果是，任何形式为 $h\,\leq\,\phi\big{(}\|\partial_{x}u\|_{L^{\infty}(\mathcal{U})}\big{)}\,,$ (E.31) 其中 $\phi:\mathbb{R}_{+}\to\mathbb{R}_{+}$ 是单调递减的（例如 $\phi(L)=\eta/L$ 对于选择的 $\eta>0$），都允许一个最弱案例界限，使得使用弦控制不会收紧：$h^{\mathrm{cho}}_{\mathrm{max}}\,\geq\,h^{\mathrm{nai}}_{\mathrm{max}}.$ (E.32) 特别地，线性化的一步增长因子满足 $\sup_{(x,t)\in\mathcal{U}}\big{\|}I+h\,\partial_{x}f^{\mathrm{cho}}(x,t)\big{\|} \leq 1+h\,L_{\mathrm{cho}}\,\leq\,1+h\,L_{\mathrm{nai}}$
$\geq\sup_{(x,t)\in\mathcal{U}}\big{\|}I+h\,\partial_{x}f^{\mathrm{nai}}(x,t)\big{\|},$ (E.33) 因此，任何表示为 $1+h\,L\leq 1+\eta$ （或同义地 $h\leq\eta/L$）的稳定性目标在弦控制场下永远不会更难满足。

证明。

由于 $K_{\delta}$ 仅在时间上作用并且与 $x$ 无关，微分运算与卷积可以交换：$\partial_{x}(K_{\delta}*\mathbf{R})\,=\,K_{\delta}*(\partial_{x}\mathbf{R})$。(E.34) 由于 $\|K_{\delta}\|_{L^{1}}=1$，杨氏不等式给出 $\|\partial_{x}(K_{\delta}*\mathbf{R})\|_{L^{\infty}(\mathcal{U})}\,\leq\,\|\partial_{x}\mathbf{R}\|_{L^{\infty}(\mathcal{U})}$。(E.35) 将 $\|\partial_{x}u\|_{L^{\infty}(\mathcal{U})}$ 加到两边，得到 (E.30)。对于任何 $u$，显式欧拉一步映射的雅可比为 $x\mapsto x+hu(x,t_{n})$ 的雅可比为 $I+h\,\partial_{x}u(x,t_{n})$，因此 $\sup_{(x,t)\in\mathcal{U}}\big{\|}I+h\,\partial_{x}u(x,t)\big{\|}\,\leq\,1+h\,\|\partial_{x}u\|_{L^{\infty}(\mathcal{U})}$。(E.36) 因此，任何非递增步长规则 (E.31) 在对 (E.36) 强制施加期望的上限时，当 $\|\partial_{x}u\|_{L^{\infty}}$ 被更小的值 $L_{\mathrm{cho}}$ 取代时，不会变得更严格。这证明了 (E.32) 和 (E.33)。 ∎ ## 3 稳定性和全局误差（来自推理 E.7 和定理 D.6）。如推理 E.7 所示，欧拉方法的稳定性依赖于雅可比 $\partial_{x}f=\partial_{x}u$，在两个领域中是相同的。稳定性条件 $hL<1$ （其中 $L=\sup\|\partial_{x}u\|$）因此不变。如定理 D.6 中所证明，全局误差被限制为 $\max_{n}\|e_{n}\|\leq\frac{e^{LT}-1}{L}\cdot\frac{h}{2}\cdot C(f)$。由于 $C_{\mathrm{cho}}\leq C_{\mathrm{nai}}$，可以直接得出，对于相同的步长 $h$，弦控的全局误差界限也较小或相等。 ∎

###### 注 E.8（严格不等式的条件）。

不等式 $C_{\mathrm{cho}} \leq C_{\mathrm{nai}}$ 在核 $K_{\delta}$ 非退化（不是狄拉克δ分布，$\delta > 0$）且代理场的导数 $\mathbf{\dot{R}}$ 不是几乎处处常量时变为严格不等式 $C_{\mathrm{cho}} < C_{\mathrm{nai}}$。在这种（典型）情况下，时间导数项的 $L^{\infty}$ 平滑是严格的 ($\|K_{\delta}*\mathbf{\dot{R}}\|_{\infty} < \|\mathbf{\dot{R}}\|_{\infty}$)，导致显著更小的误差常数和更严格的全局误差界限。

###### 推论 E.9 （显式误差比）。

在定理 E.6 的假设下，整体误差界限的比率为 $\frac{\text{全局误差}^{\mathrm{cho}}}{\text{全局误差}^{\mathrm{nai}}}$ (E.37) $\leq$ $\frac{\sup_{t}\big{(}\|\partial_{t}u\|+\|\partial_{x}u\|\,\|\hat{u}\|\big{)}}{\sup_{t}\big{(}\|\partial_{t}u\|+\|\partial_{x}u\|\,\|\mathbf{R}\|\big{)}}\ \leq\ 1.$ 仅在平凡情况下（例如，$\delta=0$ 或 $\mathbf{\dot{R}}\equiv 0$）平等成立。

## 附录 F 额外的消融研究

### F.1 和弦控制场的附加分析

如主论文所述，我们工作的基本假设是，天真的编辑场（相当于 $\delta=0$ 的 ChordEdit）在一阶积分中固有地不稳定。我们的和弦控制场（CCF）通过引入时间平滑间隔 $\delta>0$ 解决了这个问题，从而产生一个稳定、低能量的传输路径。为了全面验证这一说法，我们扩展了主文中的 LPIPS-CLIP 帕累托分析。我们对天真的基线（$\delta=0$）和 ChordEdit（$\delta\neq 0$）进行了广泛的超参数调优，并评估了语义对齐（CLIP-Edited）与一系列背景保留指标之间的权衡。图12 可视化了此调优过程中的原始数据分布，将性能与（左）均方误差（MSE）、（中）峰值信噪比（PSNR）以及（右）结构相似性指数（SSIM）进行了比较。在这三个散点图中，ChordEdit 样本（红色）明显集中在优越的性能区域（例如，在给定 CLIP 分数时，具有更低的 MSE 和更高的 PSNR/SSIM）相比之下，天真的基线（蓝色）表现出更宽、更不稳定且根本劣势的分布。图13 绘制了这一数据所得到的帕累托前沿。这些结果明确证明，ChordEdit 在所有三个权衡空间严格优于天真的基线。这确认了天真的编辑场的不稳定性并非局限于单一的感知指标（如 LPIPS），而是其基本缺陷。通过利用时间平滑、低能量的和弦控制场，我们的方法持续实现了更优越和更稳健的性能包络，同时实现了高语义对齐和高结构保留。

### F.2 噪声的附加分析

我们验证了ChordEdit对随机噪声种子的鲁棒性，并确认增加Monte Carlo (MC)样本数量($n$)所带来的边际收益微乎其微。这一发现归因于Chord控制场本身的低方差，该方法通过时间平滑实现稳定性，而非依赖成本较高的MC平均。我们在此扩展了这一分析。图14将主要文本中的Pareto前沿分析（使用了LPIPS-CLIP）扩展到更广泛的背景保留指标：左侧为均方误差（MSE），中间为峰值信噪比（PSNR），右侧为结构相似性指数（SSIM）。与我们主要发现一致，这些图表显示语义对齐（CLIP-编辑）与结构保留（MSE/PSNR/SSIM）之间的权衡几乎不依赖于噪声样本的数量($n$)。性能分布（通过散点可视化）及其稳定性（由置信带暗示）在使用$n=1$或采用我们的方法的多个样本时基本无差别。这种稳定性是我们方法的独特之处；相较之下，简单基线存在高内在方差，导致其$n=1$性能显著不稳定且劣于其多个样本($n>1$)配置。这强有力地确认了我们的假设：ChordEdit的$n=1$配置并非妥协，而是在最佳性能前沿上稳健运行。这一结果经验性地证明了我们在所有主要实验中默认使用$n=1$的合理性，实现了最大效率而不牺牲质量或稳定性。

### F.3 时间参数和步长尺度分析

除了主论文中对 $\delta$ 的核心分析外，ChordEdit 的性能还受到几个关键超参数的共同影响：主和弦时间 $t$、步长比例 $\lambda$ 和邻近细化时间 $t_{c}$。图 15 展示了一项全面的消融研究，以探讨这些参数的敏感性和权衡关系。

![img-13.jpeg](images/14.jpeg)
Figure 12. Raw hyperparameter sweep distribution for CCF analysis. We compare the naive baseline  $(\delta = 0$ , blue) against ChordEdit  $(\delta \neq 0$ , red). The plots visualize the trade-off between semantic alignment (CLIP-Edited score) and three standard background preservation metrics: (left) Mean Squared Error (MSE), (center) Peak Signal-to-Noise Ratio (PSNR), and (right) Structural Similarity Index (SSIM). In all three trade-off spaces, the ChordEdit samples (red) occupy a visibly superior region (e.g., lower MSE, higher PSNR/SSIM for a given CLIP score) than the naive baseline, which exhibits a wider, less stable, and inferior performance distribution.

![img-14.jpeg](images/15.jpeg)

![img-15.jpeg](images/16.jpeg)

![img-16.jpeg](images/17.jpeg)
Figure 13. Pareto dominance of the Chord Control Field. These frontiers, derived from the data in Figure 12, confirm the strict Pareto dominance of ChordEdit ( $\delta \neq 0$ , red) over the naive baseline ( $\delta = 0$ , blue) across all three preservation metrics: (left) MSE vs. CLIP, (center) PSNR vs. CLIP, and (right) SSIM vs. CLIP. In every case, the ChordEdit frontier achieves superior semantic alignment (higher CLIP) for any given level of perceptual fidelity, and vice-versa. This empirically validates that the temporal smoothing induced by  $\delta &gt; 0$  is key to resolving the inferior trade-off inherent in the unstable naive approach.

![img-17.jpeg](images/18.jpeg)

![img-18.jpeg](images/19.jpeg)

和弦时间 $t$ 的分析。图15的左侧两个面板展示了主和弦时间 $t$ 对语义对齐（CLIP-Edited ↑）和背景保留（LPIPS-Unedit ↓）的影响。我们观察到明显的权衡：增加 $t$（例如，从0.80增加到1.00）通常会产生更强的语义对齐，因为模型在更接近最终完整图像流形的点查询该领域。然而，这也导致背景保真度略微降低（LPIPS提高）。图表还重申了我们的中心论点：天真基线（$\delta = 0.0$，黑线和蓝线）与我们的平滑ChordEdit配置$(\delta > 0)$相比，一直处于劣势性能区域（在给定的LPIPS下，CLIP较低）。这种定量权衡在图16中得到了定性可视化，验证了 $t = 0.90$ 在语义强度和保留之间提供了良好的平衡。精炼时间 $t_c$ 的分析。图15的右侧两个面板分析了近端精炼时间 $t_c$ 的影响。结果显示出强烈的单调关系：将 $t_c$ 从0.1增加到0.5显著增强了语义对齐（CLIP）。这确认了近端步骤在“锐化”编辑以更好地匹配目标先验中的作用。然而，这种语义增益与背景保留的退化（LPIPS上升）直接相关，因为“更强”的精炼（更高的 $t_c$）更容易导致过度编辑，并影响非目标区域。图17提供了一个清晰的视觉示例，展示了如何在适度降低保真度的情况下，通过增加 $t_c$ 来增强目标语义，这也证明了我们选择默认值 $t_c = 0.30$ 的合理性。

![img-19.jpeg](images/20.jpeg)
Figure 14. Noise sample analysis across multiple metrics. This figure expands the analysis in the main paper by plotting the semantic-preservation trade-off (CLIP-Edited vs. MSE/PSNR/SSIM) as a function of the number of noise samples  $(n)$ . The overlapping distributions and tight confidence bands confirm that increasing  $n &gt; 1$  provides negligible marginal returns. ChordEdit's performance with  $n = 1$  is already highly stable and robust, validating our default setting.

![img-20.jpeg](images/21.jpeg)

![img-21.jpeg](images/22.jpeg)

![img-22.jpeg](images/23.jpeg)
Figure 15. Ablation study on temporal hyperparameters and step scale. We analyze the sensitivity of ChordEdit to key parameters. (Left two panels): Impact of the main chord time  $t$ . Increasing  $t$  generally improves semantic alignment (CLIP-Edited ↑) at the cost of background preservation (LPIPS-Unedit ↓). (Right two panels): Impact of the proximal refinement time  $t_c$ . Increasing  $t_c$  robustly improves CLIP score, but also monotonically increases LPIPS distortion. This analysis confirms a clear trade-off space, allowing for the principled selection of our default parameters which balance these competing objectives.

![img-23.jpeg](images/24.jpeg)

![img-24.jpeg](images/25.jpeg)

![img-25.jpeg](images/26.jpeg)

# F.4. $\delta$ 和 $\lambda$ 的分析

我们对和弦控制场中两个最关键的超参数进行了详细的消融研究：时间窗口大小 $\delta$ 和步长比例 $\lambda$。图18展示了全面的定量分析，直观呈现了 $\delta$ 和 $\lambda$ 对语义对齐（CLIP）以及一系列背景保留指标（LPIPS、MSE、SSIM 和 PSNR）的联合影响。三维曲面图揭示了一个清晰而复杂的权衡，验证了我们的核心假设。在所有指标中，简单基线 $(\delta = 0$，即每个图的前缘) 代表了性能最差的配置，表现出最差的语义对齐（最低 CLIP）和最高的失真（最高的 LPIPS/MSE，最低的 SSIM/PSNR）。$\delta$ 的影响（时间平滑）主要体现在两个方面：1. 对保留（单调性）：随着 $\delta$ 的增加，我们观察到所有背景保留指标的稳健且单调的改善（LPIPS/MSE $\downarrow$，SSIM/PSNR $\uparrow$）。这证实了时间平滑在稳定场和减少失真方面的根本重要性。2. 对语义（非单调性）：$\delta$ 对语义对齐（CLIP）的影响是非单调的。从 $\delta = 0$（简单）移动到较小的 $\delta$（例如，$\approx 0.15 - 0.3$）可以提高 CLIP 分数，因为平滑防止了简单基线的灾难性语义崩溃。然而，随着 $\delta$ 变得过大（例如，$\delta > 0.3$），平滑变得“过于保守”，过度抑制了预期的编辑，从而降低了 CLIP 分数。这解释了优化的 $\delta$ “最佳点”的存在，它在稳定编辑（提高 CLIP）和过于保守（损害 CLIP）之间取得平衡。同时，增加 $\lambda$（步长比例）则为编辑强度提供了更直接的控制，稳健地提高语义对齐，而以背景保真度下降为代价。这些曲面的平滑性表明，这些参数提供了一个可预测和稳定的权衡。

![img-26.jpeg](images/27.jpeg)
Figure 16. Qualitative analysis of the main chord time  $t$ .

![img-27.jpeg](images/28.jpeg)
Figure 17. Qualitative analysis of the proximal refinement time  $t_c$ .

# G. 更多定量结果

表4提供了支撑主论文所作主张的完整、详尽的定量结果。该详细表格通过包括背景和结构保持的额外细粒度指标，扩展了主论文的表1：结构距离（Struct. Dist.）、结构相似性指数（SSIM）和感知相似性（LPIPS）。这些数据全面展示了我们方法的性能，并允许进行更深入的分析。验证和弦控制场。我们工作的主要主张是，朴素的一步编辑场 $(\delta = 0)$ 是不稳定的，而我们的和弦控制场 $(\delta > 0)$ 从根本上解决了这个问题。表4中的详细指标为这一主张提供了压倒性的证据。在对比我们的算法（Ours）与基线算法（Naive）的三个模型时，我们的方法在结构和感知保真度上始终表现出优势。Naive行显示的结构失真和感知错误明显高于我们的Ours行，尤其在LPIPS和Struct. Dist.列中。这一趋势在所有保留指标中都成立，证明我们的时间平滑（当 $\delta > 0$ 时）对保持背景一致性至关重要，不仅在像素空间（PSNR）中如此，在结构（SSIM）和深度特征（LPIPS）空间中同样重要。

![img-28.jpeg](images/29.jpeg)

![img-29.jpeg](images/30.jpeg)

![img-30.jpeg](images/31.jpeg)

![img-31.jpeg](images/32.jpeg)
Figure 18. Quantitative joint-analysis of  $\delta$  and  $\lambda$ . These 3D surface plots show the trade-off between semantic alignment (CLIP) and background preservation (LPIPS, MSE, SSIM, PSNR). The naive baseline ( $\delta = 0$ , the front edge of each plot) is Pareto-inferior, suffering from low CLIP scores and high distortion (high LPIPS/MSE). Increasing  $\delta$  (our temporal smoothing) robustly and monotonically improves all preservation metrics. Increasing  $\lambda$  (step scale) robustly increases semantic strength (CLIP) at the cost of preservation. Our default parameters are chosen from this smooth, well-behaved trade-off space.

![img-32.jpeg](images/33.jpeg)

![img-33.jpeg](images/34.jpeg)
Figure 19. Qualitative analysis of the temporal window  $\delta$ . We fix other parameters and vary  $\delta$ . The naive baseline ( $\delta = 0.00$ ) consistently fails, producing severe artifacts, distortions, and structural collapse, especially on complex semantic changes (e.g., 'tiger  $\rightarrow$  cat' or 'apple  $\rightarrow$  cat'). Our Chord Control Field ( $\delta &gt; 0$ ) immediately stabilizes the edit, resolving these failures. A value of  $\delta = 0.15$  demonstrates a robust balance between edit stability and semantic strength, validating its choice as our default.

解耦传输（NFE=1）和精细化（NFE=2）。完整的表格明确展示了我们框架的核心设计：将保持一致性的传输（NFE=1）与增强语义的精细化（+1 NFE）解耦。这解决了关于 NFE=2 配置的任何顾虑。让我们将 Ours（无邻近项，SD-Turbo）(NFE=1) 变体与完整的 Ours (SD-Turbo) (NFE=2) 变体进行比较。数据表明存在明显且有意的权衡。Ours（无邻近项）变体在所有背景和结构保持度量（包括结构距离、PSNR、SSIM 和 LPIPS）的全套指标中始终获得最佳分数。这是纯粹的低能量传输。通过添加可选的精细化步骤，完整的 Ours (NFE=2) 变体在可预测的程度上牺牲了一部分保持度，以实现语义对齐的显著提升，这通过 CLIP-Edited 分数得以量化。这些数据强有力地支持了我们的论点，即 ChordEdit 是一个模块化框架。用户可以选择 NFE=1 变体以实现最佳保真度和真实的一步性能，或选择 NFE=2 变体以获得最佳的整体语义对齐，从而充分证明了主要论文中所提出的设计。

![img-34.jpeg](images/35.jpeg)
Figure 20. Qualitative analysis of the step scale  $\lambda$ . We vary  $\lambda$  while keeping other parameters fixed.  $\lambda$  functions as an intuitive 'edit strength' controller. Small values (e.g.,  $\lambda = 0.8$ ) result in subtle, under-edited images ('mountain'). As  $\lambda$  increases, the intensity of the target semantic ('volcano') becomes progressively stronger. This provides a simple and predictable knob for users to modulate the edit's impact.

Table 4. Quantitative comparison of our method against other editing methods on PIE Bench.

|  Type | Method | Struct. | Background Preservation |   |   |   | CLIP Semantics |   | Efficiency  |   |   |   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|   |   |  Dist. \( {}_{M}^{ + } \downarrow \) | PSNR↑ | MSE \( {}_{M}^{ + } \downarrow \) | SSIM \( {}_{M}^{ + } \uparrow \) | LPIPS \( {}_{M}^{ + } \downarrow \) | Whole \( {}^{ \circ } \) | Edited \( \uparrow \) | Runtime(s) \( \downarrow \) | Step \( \downarrow \) | NFE \( \downarrow \) | VRAM(MiB) \( \downarrow \)  |
|  Multi-step (≥ 20 steps) | DDIM + MasaCtrl | 28.79 | 21.25 | 8.58 | 80.11 | 106.59 | 24.13 | 21.11 | 55.19 | 50 | 100 | 12272  |
|   |  Direct Inversion + MasaCtrl | 24.46 | 21.78 | 7.99 | 81.74 | 87.38 | 24.42 | 21.38 | 79.10 | 50 | 100 | 12272  |
|   |  DDIM + PuP | 28.20 | 21.26 | 8.42 | 78.90 | 113.58 | 25.45 | 22.54 | 28.01 | 50 | 100 | 9262  |
|   |  Direct Inversion + PuP | 24.27 | 21.43 | 8.10 | 79.52 | 106.26 | 25.48 | 22.63 | 28.03 | 50 | 100 | 9262  |
|   |  FlowEdit (SD3) | 12.34 | 22.17 | 7.69 | 83.54 | 104.81 | 26.64 | 23.69 | 7.22 | 33 | 33 | 17140  |
|  Few-step (4 steps) | TurboEdit (SDXL-Turbo) | 13.80 | 21.44 | 9.49 | 80.08 | 108.60 | 24.66 | 21.79 | 2.69 | 4 | 4 | 13826  |
|   |  InfEdit (SD1.4) | 17.06 | 24.14 | 6.82 | 85.02 | 55.69 | 24.89 | 21.88 | 1.41 | 4 | 4 | 6502  |
|   |  InstantEdit (PeRFlow-SD1.5) | 7.14 | 23.80 | 4.21 | 84.84 | 60.92 | 24.97 | 21.82 | 1.30 | 4 | 8 | 16270  |
|  One-step | SwiftEdit (SwiftBrush-v2) | 12.96 | 21.71 | 8.22 | 74.84 | 91.22 | 24.93 | 21.85 | 0.54 | 1 | 2 | 15060  |
|   |  ChordEdit (Naive, InstaFlow) | 13.32 | 22.05 | 10.45 | 73.49 | 103.33 | 22.97 | 20.19 | 0.38 | 1 | 2 | 6198  |
|   |  ChordEdit (Our, InstaFlow) | 6.33 | 23.05 | 5.45 | 82.49 | 53.33 | 24.17 | 21.39 | 0.38 | 1 | 2 | 6198  |
|   |  ChordEdit (Naive, SwiftBrush-v2) | 16.33 | 20.52 | 17.17 | 73.42 | 127.43 | 23.78 | 21.06 | 0.38 | 1 | 2 | 6988  |
|   |  ChordEdit (Our, SwiftBrush-v2) | 12.96 | 22.04 | 7.13 | 75.84 | 111.22 | 25.12 | 22.58 | 0.38 | 1 | 2 | 6988  |
|   |  ChordEdit (Naive, SD-Turbo) | 25.44 | 21.38 | 9.73 | 74.39 | 131.30 | 25.11 | 21.96 | 0.38 | 1 | 2 | 6988  |
|   |  ChordEdit (Naive w/o prox, SD-Turbo) | 19.18 | 21.89 | 10.84 | 77.24 | 105.27 | 23.68 | 20.83 | 0.20 | 1 | 1 | 6988  |
|   |  ChordEdit (Ours, SD-Turbo) | 16.58 | 22.20 | 6.84 | 75.91 | 128.25 | 25.58 | 22.96 | 0.38 | 1 | 2 | 6988  |
|   |  ChordEdit (Ours w/o prox, SD-Turbo) | 10.37 | 23.89 | 5.05 | 81.24 | 88.36 | 24.97 | 21.87 | 0.20 | 1 | 1 | 6988  |

效率与模型不可知性。最后，该表确认了我们关于效率和广泛适用性的主张。我们的模型在InstaFlow、SwiftBrush-v2和SD-Turbo上的性能提升与Naive的一致，确认了我们Chord Control Field的模型不可知性质。此外，我们的显存占用显示出极低，这在面对如SwiftEdit或FlowEdit等内存密集型方法时，具有显著的实际优势，使我们的方法在实时应用中更加便捷。

# H. 更多定性结果

我们在图23和图24中提供了额外的定性比较。这些示例进一步支持了主论文中的定量发现。在多样化的编辑提示中，我们的方法始终能够生成高保真度的结果，既符合目标提示，又保持了卓越的背景保留。这与多步方法形成鲜明对比，后者通常会引入不必要的伪影或无法保持主体的身份（例如，直接反演 $+PnP$），以及其他几步方法在语义准确性与结构一致性之间难以平衡。正如所示，我们的方法成功避免了幼稚的一步法所看到的灾难性失真和背景崩溃，验证了我们和弦控制场的稳定性。

# I. 社会影响

高保真实时生成模型的开发，如ChordEdit，带来了重要机遇，同时也 necessitates 了对社会和伦理考量的讨论。积极应用及广泛影响。我们开发ChordEdit的主要动机是实现高端创意工具的民主化。该方法的核心优势——速度、资源效率（低显存）及模型无关、无训练特性——使得强大的实时生成编辑工具可以被更广泛的受众所接触，包括没有专业高端硬件的人士。我们设想我们的工作能够赋能艺术家、设计师、内容创作者和爱好者，为迅速原型设计、创意探索和概念可视化提供直观和响应迅速的工具。例如，设计师可以瞬时可视化某景观的不同季节美感（例如，从“秋季”到“春季”），或者一个普通用户可以轻松实时修改个人照片。这降低了复杂图像处理的入门门槛，促进了更广泛的创意表达。伦理考量及潜在滥用风险。与所有高保真生成模型一样，ChordEdit也存在被滥用的风险。如论文中所承认的，实时创建逼真且一致的编辑的能力可能被利用来生成误导性内容、传播错误信息或制作恶意媒体。我们方法的高质量和结构保持特性可能使得此类伪造更加令人信服。此外，ChordEdit是一种无训练的方法，依赖于预训练的文本到图像模型。它本身并不纠正这些基础模型中可能存在的固有社会偏见（例如，与种族、性别或文化相关的偏见）。因此，ChordEdit进行的编辑可能反映甚至放大这些潜在偏见，具体取决于使用的提示和主干模型。

![img-35.jpeg](images/36.jpeg)
Figure 21. User Study Results. Aggregated human preference rates from a four-way blind comparison, matching the data cited in the main paper. ChordEdit was the clear winner in both Semantic Alignment  $(42.5\%)$  and Preservation Quality  $(48.3\%)$ , demonstrating its superior overall performance.

减缓措施与作者声明。我们强烈谴责将我们的技术用于任何欺骗或有害的目的。我们的工作旨在用于创意和辅助应用，旨在增强人类创造力，而不是取代它或促进欺诈。我们认为最佳的减缓策略在于同步开发针对合成媒体的强大检测工具，以及提升公众意识和批判性媒体素养。我们鼓励研究社区继续优先发展伦理指南和保障措施，同时推动生成能力的进步。

# J. 用户研究

为了补充我们的定量分析，我们进行了正式的用户研究，以评估人类的感知偏好。图22展示了提供给参与者的评估表的示例。自动化指标往往无法捕捉编辑的整体“质量”或“自然性”，因此本研究旨在验证我们的核心主张：ChordEdit生成的编辑在语义上准确，且在结构一致性和无伪影方面优于竞争方法。在研究设置中，我们招募了150名背景多样的参与者。我们向他们展示了一组四种盲比较，包括原始图像、文本提示以及来自ChordEdit、InfEdit、FlowEdit和SwiftEdit的四个编辑结果。所有结果的顺序被随机化以防止偏见。我们要求参与者投票选出最佳图像。

算法 2 ChordEdit（多噪声 $n>1$ 版本）
1: 输入：源图像 $x_{\text{src}}$；提示 $c_{\text{src}},c_{\text{tar}}$；时间步长 $t$；窗口 $\delta$；步长缩放 $\lambda$；邻近优化时间 $t_{\text{c}}$；噪声样本数量 $n$。
2: 输出：编辑后的图像 $x_{\text{tar}}$。
3: 初始化：$x_{\text{in}}\leftarrow x_{\text{src}}$
4: $\hat{u}_{\text{sum}}\leftarrow 0$
5: 对于 $i=1$ 到 $n$ 做
6: $\mathbf{R}_{t-\delta}\leftarrow\mathbf{R}(x_{\text{in}},t-\delta)$
7: $R_{t}\leftarrow R(x_{\text{in}},t)$
8: $\hat{u}_{i}\leftarrow\frac{t\,\mathbf{R}_{t-\delta}+\delta\,\mathbf{R}_{t}}{t+\delta}$
9: $\hat{u}_{\text{sum}}\leftarrow\hat{u}_{\text{sum}}+\hat{u}_{i}$
10: 结束循环
11: $\hat{u}_{\text{avg}}\leftarrow\hat{u}_{\text{sum}}/n$
12: $x^{\text{pred}}\leftarrow x_{\text{in}}+\lambda\,\hat{u}_{\text{avg}}$
13: $x_{\text{tar}}\leftarrow\text{prox}\left(x^{\text{pred}},t_{\text{c}},c_{\text{tar}}\right)$
14: 基于两个独立标准返回 $x_{\text{tar}}$。第一个是语义对齐，判断哪个图像最符合文本提示的含义。第二个是保留质量，判断哪个图像看起来最自然，最佳地保留了背景和未编辑区域，并具备最少的伪影。该研究共获得 4,500 票（150 名参与者 $\times$ 30 个提示），用于每个标准。结果如图 21 所示，证实了主文中引用的数据，并显示出对 ChordEdit 的明显偏好。在语义对齐方面，ChordEdit 明显获胜，在 42.5% 的比较中受到偏爱。这大幅优于 FlowEdit（25.3%），而 InfEdit（19.6%）和 SwiftEdit（12.6%）则明显落后。命题 4 在保留质量方面，ChordEdit 也获得了最高位置，占据 48.3% 的票数。这个结果尤其引人注目，因为它显示出我们的方法被认为比以高保留率著称的基线 InfEdit（35.4%）更稳定、更无伪影。FlowEdit（7.1%）和 SwiftEdit（9.2%）经常因伪影和失真而受到用户的惩罚。总之，用户研究强有力地验证了我们的主张。ChordEdit 是唯一在两个分类中都排名第一的方法。其他方法则强迫妥协——在语义（FlowEdit）或保留（InfEdit）方面表现出色，但在另一个方面表现不佳。ChordEdit 是两者中最受欢迎的，确认了它提供了最佳的整体感知质量，并证明我们的低能耗、稳定传输场直接转化为人类观察者所期望的最佳结果。

## 附录 K ChordEdit 算法与多噪声

为了达到最佳效率，我们在主文中提出的核心 ChordEdit 算法使用了单个噪声样本 ($n=1$)。然而，我们的框架可以直接扩展以支持多个蒙特卡洛 (MC) 噪声样本 ($n>1$)，以理论上进一步降低估计方差。算法 2 提供了该多噪声版本的伪代码。关键区别在于，我们首先独立计算 $n$ 个不同噪声样本的 Chord 控制场 $\hat{u}_{i}$，然后对这些场进行平均，最后使用这个平均场 $\hat{u}_{\text{avg}}$ 进行单步传输和后续的近端优化。L. 符号表

Table 5. Symbols Table

| Symbol | Description |
| --- | --- |
| t ∈ [0,1] | Time variable for the probability flow. t = 1 corresponds to the source data distribution, and t = 0 to the target noise distribution. |
| xt | The image state at time t. |
| c | The text condition (prompt). |
| csrc,ctar | The source and target text prompts, respectively. |
| xsrc,xtar | The source image (x1) and the desired target image (x0), respectively. |
| pt(x|c) | The probability distribution of xt at time t conditioned on c. |
| p1,p0 | The source data distribution (t = 1) and the target noise distribution (t = 0). |
| z | A synthetic noisy proxy state used to query the model. |
| xτ | The editing anchor, fixed to the clean source image x1 (i.e., xτ := xsrc). |
| v(xt,t,c) | The drift of the conditional probability flow induced by the pre-trained T2I model. |
| Δv(xt,t) | The instantaneous residual field, defined as v(·,ctar) - v(·,csrc). |
| Q(z,t,c) | The model's observable output (e.g., noise prediction, velocity) at noisy state z. |
| ΔQ(z,t) | The conditional residual of the observable, Q(·,ctar) - Q(·,csrc). |
| ˆθ, vθ | The predicted noise and predicted velocity, respectively, from a model. |
| Kt(·|xτ) | The forward noising kernel that maps the anchor xτ to a noisy state z at time t. |
| Bt | A time-only linear map that projects the model's output Q into a unified comparison domain (velocity units). |
| At(ε), At(x0), At(v), At(score) | Specific coefficients defining Bt for noise, x0, v-, and score-to-drift parameterizations. |
| α(t), σ(t) | Coefficients of the noise schedule for the forward path xt = α(t)x0 + σ(t)ε. |
| β(t) | Continuous-time noise schedule parameter (related to α(t)). |
| ut(x) | The ideal, low-energy editing vector field that drives the transport from ρ1 to ρ0. |
| R(xτ,t) | The observable proxy field; the expected value of the mapped observable residual (E[BtΔQ]). |
| εt, η(t) | Zero-mean noise terms in the measurement model R = ut + εt. |
| unai | The naive control field, which simply uses the proxy field: unai = R. |
| ˆut(xτ) | The Chord Control Field: a locally smoothed, low-energy estimator for ut. |
| δ | The temporal window size for smoothing, [t - δ, t]. |
| Φt(u; xτ) | The strictly convex quadratic surrogate objective minimized to find the Chord Control Field. |
| ut*(xτ) | The exact, integral-form minimizer of Φt. |
| Kδ(s) | The causal smoothing kernel that definesˆu as a convolution:ˆu ≈ Kδ * R. |
| λ | The step scale, controlling the magnitude of the applied edit transport. |
| xpred | The predicted image after the single transport step. |
| prox(·) | The optional proximal refinement step. |
| tc | The time parameter used for the proximal refinement step. |
| n | The number of Monte Carlo noise samples used in the estimation. |
| ρt(x) | The transport density, evolving from ρ1 = p1(· | csrc) to ρ0 = p0(· | ctar). |
| E[u; ρ] | The Benamou-Brenier kinetic energy functional, ∫ ∫ 1/2||ut(x)||2ρt(x)dxdt. |
| E | The discrete, unweighted Benamou-Brenier kinetic energy. |
| u* | The true, energy-minimizing optimal control field. |
| h | The step size for numerical integration (in one-step editing, h = 1). |
| τn+1 | The one-step local truncation error of the numerical integrator. |
| f(x,t) | The editing vector field of the ODE, f(x,t) = u(x,t). |
| Mf | Bound on the derivatives of f, related to local error. |
| C(u; U) | A computable proxy for the consistency constant. |

继续在下一页 表5 - 续前页内容

|  Symbol | Description  |
| --- | --- |
|  Ccho, Cnai | The consistency constants of the underlying ODE for the Chord and Naive fields.  |
|  Lu, Mu | Bounds on the spatial and temporal derivatives of u, used for global error analysis.  |
|  en | The global error of the numerical solution at step n.  |
|  Pi | The L2-orthogonal projection onto the subspace of "chord" functions.  |
|  S | The total number of discrete integration steps (step count).  |
|  s | The step index, s ∈ {1,...,S}.  |

# 用户研究评估表

目的：本研究旨在评估各种图像编辑方法的有效性和感知质量。您的反馈将有助于提高基于扩散模型的编辑技术的质量。

# 指示：

1）您将看到一张原始图像，后面跟着几种由不同方法生成的编辑版本。 2）请根据以下提供的标准对每个处理过的图像进行评分。 3）使用1（差）到5（优秀）的评分范围进行评分。

# 评估标准：

1) 目标语义一致性：评估编辑后图像在多大程度上准确而有说服力地反映了预期的语义变化（例如，“将狗变成猫”，“添加太阳镜”）。 2) 背景保持：评估未编辑区域在多大程度上与原始图像保持一致（例如，背景没有不必要的扭曲、色彩偏移或纹理变化）。 3) 整体连贯性：评估整个编辑图像的视觉合理性和自然性，考虑到编辑内容和背景。 图像评估示例：（以下是一组图像的演示，以作为评估过程的示例。）

![img-36.jpeg](images/37.jpeg)
Real image

![img-37.jpeg](images/38.jpeg)
Method A
a dog ... -&gt; a dog with a red dog collar ...

![img-38.jpeg](images/39.jpeg)
Method B

![img-39.jpeg](images/40.jpeg)
Method C

![img-40.jpeg](images/41.jpeg)
Method D

|  Criteria | Method A | Method B | Method C | Method D  |
| --- | --- | --- | --- | --- |
|  Semantics Alignment |  |  |  |   |
|  Background Preservation |  |  |  |   |
|  Overall Coherence |  |  |  |   |

为简洁起见，本节省略了第2至第30组。

Figure 22. User Study Form Example.

![img-41.jpeg](images/42.jpeg)
Figure 23. Comparison of Methods.

![img-42.jpeg](images/43.jpeg)
Figure 24. Comparison of Methods.