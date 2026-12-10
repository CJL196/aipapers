# 达尔文记忆：一种无训练自我调节的图形用户界面智能体进化记忆系统

洪泽米 $^{*1}$ 冯亦博 $^{*12}$ 陆文杰 $^{*1}$ 曹松 $^{*3}$ 李金缘 $^{3}$ 李艳明 $^{14}$ 张雪林 $^{1}$ 罗浩天 $^{4}$ 彭松阳 $^{5}$ 崔鹤 $^{1}$ 田腾飞 $^{1}$ 方俊 $^{1}$ 柴华 $^{1}$ 谭乃强 $^{1}$

# 摘要

多模态大语言模型（MLLM）智能体促进图形用户界面（GUI）自动化，但由于上下文窗口有限，在长时间跨度、跨应用任务中表现不佳。虽然记忆系统提供了可行的解决方案，但现有范式难以适应动态的GUI环境，存在高层意图与低层执行之间的粒度不匹配，以及静态积累过时经验导致智能体幻觉的上下文污染。为了解决这些瓶颈，我们提出了达尔文记忆系统（DMS），一种自我进化架构，构建的记忆作为一个由“适者生存”法则主导的动态生态系统。DMS将复杂轨迹分解为独立的、可重用的单元，以实现组合灵活性，并实施以效用驱动的自然选择来跟踪生存价值，主动修剪次优路径并抑制高风险计划。这种进化压力促使智能体推导出更优策略。在真实世界的多应用基准测试中进行的广泛实验验证了DMS在不增加训练成本或架构开销的情况下，提升了通用MLLM的性能，平均成功率提高了 $18.0\%$ ，执行稳定性提高了 $33.9\%$ ，同时减少了任务延迟，确立了其作为GUI任务有效的自我进化记忆系统的地位。

# 1. 引言

最近，多模态大型语言模型（MLLMs）通过实现视觉感知，从根本上重塑了图形用户界面（GUI）自动化。

![img-0.jpeg](images/1.jpeg)
Figure 1. Performance Overview. In multi-app GUI scenarios, DMS consistently boosts Accuracy and Stability across diverse general-purpose models while reducing task latency.

et al., 2024a; Bai et al., 2025; Qin et al., 2025b; Cheng et al., 2024)。然而，由于上下文窗口的限制，智能体在长时间任务中常常遭遇上下文遗忘和幻觉。记忆系统（Wang et al., 2024b; Park et al., 2023; Wang et al., 2023; Zhao et al., 2024）已证明能有效通过积累的经验知识弥补有限的上下文。然而，直接将这些范式转移到图形用户界面（GUI）领域时，遇到了两个关键瓶颈：单一范式的刚性。现有系统通常基于整体存储和检索的方式运作，将长期工作流程保留为静态、不可分割的序列（Dai et al., 2025; Li et al., 2025c）。虽然高层次的语义匹配能有效回忆相关任务，但这种方法将一般意图与完整的低层执行路径紧密耦合。在复杂的GUI环境中，这种记忆范式变得脆弱。具体而言，由于缺乏灵活性，过度的刚性导致整个固定序列因动态环境变化而失效。静态存储的停滞。当前的智能体系统基于静态记忆存储范式（Zhao et al., 2024; Salama et al., 2025），导致数据存储库杂乱无章，充斥着冗余数据。关键是，GUI环境本质上是非静态和不断发展的。在没有验证时间有效性的机制下，次优和过时的轨迹会作为有害的先验累积（Chhikara et al., 2025）。缺乏进化选择来提炼经验，这些系统未能清除过时策略或适应布局变化，使得智能体持续表现出低效行为。这种停滞妨碍了工作流程的优化，导致持续的低效和高操作延迟。在自然界中，生物智能并非来自静态存储，而是来自种群的持续适应。物种通过自然选择保留有利特征，同时通过突变探索新的生存路径，并剔除不适合的个体。受这一原理启发，我们提出了达尔文记忆系统（DMS），这是一种自我进化架构，融入了分层的规划者-行动者框架*(Zhang et al., 2025a; Tan et al., 2024)*。我们将智能体记忆视为一个由两个核心机制管理的动态生态系统。

具体而言，我们从根本上重构了记忆范式。与通过摘要抽象整个长时间跨度轨迹的方法不同，我们将工作流程分解为行动子序列的组合。作为独立的、可重用的单元，这种细粒度使得历史经验能够灵活适应动态的GUI子任务。此外，经过验证的单元的重用避免了对已建立模式的冗余推理，显著降低了推理成本和延迟，同时增强了执行稳定性。在交互过程中，DMS通过基于多因素生存值（即受欢迎程度、衰减、惩罚）修剪长尾条目，从而实现适者生存的动态。这有效地清除过时的策略，最小化噪声。至关重要的是，为了防止停滞于局部最优，DMS引入了概率突变机制。即使是高价值的记忆也会受到挑战，从而鼓励智能体探索更优路径。此外，我们采用动态贝叶斯估计来建模声誉，将高风险的记忆转化为进化压力。这促使智能体发现最佳解决方案，这些方案随后被捕捉为高质量的记忆，形成闭环。从根本上说，这一机制使智能体能够持续进化，在准确性、稳定性和效率方面实现全面提升，如图1所示。总之，本文的主要贡献如下：
- 我们引入了一种结构化的记忆范式，将单块工作流程分解为可重用单元。通过将意图与状态解耦，它解决了传统范式的刚性，并作为灵活组合和进化的基础。
- 我们提出了达尔文记忆系统（DMS），这是一个自我进化的生态系统，能够自主修剪有害的先验知识，以防止上下文污染并适应环境变化，产生迫使智能体不断优化策略的进化压力。
- 大量实验表明，DMS显著提升了通用模型的表现，达成了更高的任务成功率和执行效率。

## 2 相关工作

### 2.1 图形用户界面智能体

大语言模型通过利用先进的多模态感知增强了图形用户界面（GUI）智能体的自动化能力*(Achiam et al., 2023; Team et al., 2024; Anthropic, 2024; Bai et al., 2025)*。为了增强交互能力，研究集中在大规模的监督微调（SFT）和利用多样化数据集的强化学习（RL）上*(Hong et al., 2024; Xu et al., 2025; Gu et al., 2025; Liu et al., 2025; Bai et al., 2024)*。针对长时间范围任务，最近的研究采用分层框架将查询分解为子目标*(Agashe et al., 2025; Zhang et al., 2025a; Kapoor et al., 2024; Tan et al., 2024; Wang et al., 2024a)*，或引入专门的视觉定位模块以实现精确执行*(Gou et al., 2024; Cheng et al., 2024)*。然而，在长时间范围或跨应用场景中，这些方法缺乏可持续机制来管理广泛的交互历史，难免导致随时间产生的上下文遗忘和推理碎片化。

### 2.2 记忆与经验学习

记忆机制将智能体转变为终身学习者 *(Park et al., 2023; Packer et al., 2023)*。在图形用户界面（GUI）智能体中，检索增强生成（RAG）较为普遍，利用历史轨迹作为上下文示范 *(Lai et al., 2025; Zheng et al., 2023)*。近期研究强调主动进化 *(Huang et al., 2025a; Yu et al., 2025; He et al., 2025)*。EchoTrail-GUI *(Li et al., 2025b)* 和 MobileUse *(Li et al., 2025a)* 利用自主探索来过滤数据。高级框架如 R2D2 *(Huang et al., 2025b)* 和 H2R *(Ye et al., 2025)* 采用动态重放和事后反思来优化决策，而 MemEvolve *(Zhang et al., 2025b)* 通过元进化调整记忆系统。然而，大多数范例依赖于单一存储，导致创建出的记忆僵化，在动态布局变更时易于破裂。此外，缺乏基于生存的选择，导致有害的先验和过时的条目不受限制地累积。

## 3 方法

### 3.1 问题表述

GUI终端环境被建模为一个确定性转移函数 $\mathcal{E}$。设 $s_{t} \in \mathcal{E}$ 表示在离散时间步 $t$ 处环境的状态。环境根据转移动态演化为 $s_{t+1}=\mathcal{E}(s_{t},a_{t})$，其中 $a_{t} \in \mathcal{A}$ 表示智能体执行的原子动作，$\mathcal{A}$ 表示可行的动作空间。

![img-1.jpeg](images/2.jpeg)
Figure 2. Overview of the Darwinian Memory System. The architecture integrates a Planner-Actor framework with a self-evolving memory mechanism. The Feedback Regulation module (Top) suppresses low-reputation plans via Bayesian risk assessment to drive exploration. The Memory Bank (Center) supports In-place Evolutionary Updates, where mutated trajectories with higher efficiency overwrite existing entries. To ensure system stability, Homeostatic Regulation (Bottom) dynamically prunes obsolete memories using the Elbow Method based on a multi-factor survival value (i.e., utility, decay, and reliability).

为了严格评估 DMS，我们建立了一个标准的 Planner-Actor 框架，无需专门的 GUI 架构，表示为策略 $\pi$。该框架由高层 Planner $(P)$ 和低层 Actor $(A)$ 组成。这两个模块都以任务无关的自然语言系统提示 $q$ 为条件。交互过程作为由高层任务 $T$ 驱动的嵌套循环操作：规划阶段。在规划周期 $t$ 的开始，智能体接收来自当前状态 $s_t$ 的观察 $o_t$。Planner $P$ 将高层任务 $T$ （或当前进度）分解为一系列可执行的子任务，基于 $o_t$ 和 $q$：$P(T,o_{t},q) = \{p_{1},p_{2},\ldots ,p_{k}\} ,\quad \mathrm{where}k\leq 5$。这里，$\{p_i\}_{i = 1}^k$ 表示一段短期的子目标轨迹，旨在指导 Actor。执行阶段。Actor $A$ 按序处理子任务。对于特定的子任务 $p_i$，Actor 在每一步基于当前观察和子任务指令生成原子动作 $a_t \in \mathcal{A}$，即 $a_t = A(o_t, q, p_i)$。在执行 $a_{t}$ 后，环境转换为 $s_{t + 1} = \mathcal{E}(s_t,a_t)$。这一执行循环对于 $p_i$ 继续进行，直到子任务成功解决（由 Planner 或启发式验证）或达到局部步骤限制 $Max_A$。重新规划与终止。控制流程在以下两种情况下返回到 Planner：（1）Actor 成功完成整个序列 $\{p_k\}$；或（2）Actor 在任何子任务 $p_i$ 上失败。然后，Planner 根据更新后的观察生成新计划。这个层次循环重复进行，直到全局任务 $T$ 完成或全局步骤限制 $Max_P$ 超过。

# 3.2. 达尔文记忆系统的机制

本节详细说明了 DMS，遵循系统的操作工作流程：(1) 记忆构建 (§3.2.1) 概述了记忆形成的方法论；(2) 记忆利用 (§3.2.2) 描述了记忆在智能体中的功能；(3) 自我调节 (§3.2.3) 提出了长期记忆调节的核心机制；(4) 风险评估 (§3.2.4) 建立了一个基于反馈的进化机制。此外，我们在附录 C 中分析了影响系统稳态平衡的关键因素。

# 3.2.1. 内存构建

经典记忆范式通过总结长时间原子轨迹来构建历史经验，这在图形用户界面场景中导致高延迟、幻觉风险和低价值密度（见图3）。为了解决这个问题，我们通过提示规划器制定粗粒度子任务 $p_i$ 来重构记忆范式。这些子任务作为内在的真实标注总结，有效消除幻觉风险和记忆僵化，同时产生独立且高度灵活的记忆单元。

![img-2.jpeg](images/3.jpeg)
Figure 3. Memory construction overview. Unlike short-step methods requiring expensive post-hoc summarization (a), our approach (b) leverages long-horizon plans as natural, ground-truth summaries for atomic actions.

正式地，我们对每个子任务强制执行结构化格式以最大化稳健性：$p_i = \langle \text{前提条件}, \text{目标} \rangle$。前提条件描述所需的用户界面状态，而目标定义了目标状态的转变。因此，内存条目$m$被构造为一个元组：

$$
m = (p, \tau , s _ {m e t a})
$$

其中 $p$ 是作为语义索引的自然语言计划，$\tau = \{(o_0, a_0), \dots, (o_T, a_T)\}$ 是由Actor执行的密集执行轨迹，$s_{meta}$ 包含执行成功状态和描述等元数据。为了防止内存碎片化，$|\tau| = 1$ 的轨迹（即单一原子动作）会被过滤掉。这确保了内存系统仅保留对长期演化有贡献的非平凡行为模式。

# 3.2.2. 内存利用机制

DMS采用双因子检索实现精确的记忆匹配，同时利用 $\epsilon$ -突变和进化替换策略，确保记忆系统本身的持续更新和演变。双因子检索。在智能体开始一个子任务之前，系统使用当前规划器指令 $\hat{p} = \langle \hat{p}_{pre},\hat{p}_{goal}\rangle$ 查询记忆索引。为增强对状态扰动的鲁棒性，我们使用双因子相似度度量，将前提条件和目标的匹配解耦：$\operatorname{Score}(\hat{p}, p) = \operatorname{sim}(\phi(\hat{p}_{\text{pre}}), \phi(p_{\text{pre}})) \cdot \operatorname{sim}(\phi(\hat{p}_{\text{goal}}), \phi(p_{\text{goal}}))$，其中 $\phi (\cdot)$ 表示嵌入函数，$sim(\cdot ,\cdot)$ 表示余弦相似度。这种乘法形式确保只有当起始状态上下文与既定目标一致时，记忆才会被检索，从而显著减少误报。DMS采用解耦存储架构以加速检索：高维轨迹 $\tau$ 保存于磁盘，而它们的语义摘要 $p$ 则编码为密集索引向量。在检索命中时，智能体重新利用存储的 $\tau$。该机制带来了三重好处：显著降低计算延迟和令牌成本，同时通过消除生成方差确保确定性的执行稳定性。$\epsilon$ -突变和进化替换。仅依赖于检索的记忆可能使智能体陷入次优局部最优。为了确保策略的灵活性和持续改进，我们引入了 $\epsilon$ -突变策略。即使在检索到高置信度记忆时，智能体仍以小概率 $\epsilon$ 进行探索性行动：

$$
\pi_ {\mathrm {e x e c}} (s _ {t}) = \left\{ \begin{array}{l l} \operatorname {R e p l a y} (\tau_ {\mathrm {r e t r i e v e d}}), &amp; p = 1 - \epsilon \\ \operatorname {A c t o r} (s _ {t}, q) (\text {M u t a t i o n}), &amp; p = \epsilon \end{array} \right.
$$

在突变过程中，智能体从头重新尝试子任务。如果新的轨迹 $\tau'$ 被证明是成功且更高效的 （$|\tau'| < |\tau|$），则触发就地进化更新，覆盖现有条目。该机制持续推动记忆生态系统朝向最佳效率发展。

# 3.2.3. 自我调节策略

无界内存积累不可避免地导致存储饱和和检索延迟，这源于信噪比的稀释。为了保持系统效率，我们引入了一种自我调节策略，该策略能够自主剔除次优轨迹。我们将生存价值 $S(m_{i})$ 定义为效用、时间衰减和可靠性的复合指标：

# 边际效用与冷启动保护。

我们将记忆效用 $U(n_{i})$ 建模为重用频率 $n_i$ 的函数，该函数表现出边际效用递减的特性，同时引入了宽限期以保护新产生的记忆免受过早剪除。

$$
U (n _ {i}) = \ln (1 + n _ {i}) + v _ {\text {n e w}}
$$

其中 $v_{new}$ 是近期记忆的增强因子，确保年轻候选者在初始选择压力下存活。

# 自适应时间衰减。

我们引入了一种基于Sigmoid的时间衰减组件 $D(\Delta t, n_i)$，以显式惩罚休眠状态。该项对于长时间保持非活动状态的记忆分配显著较低的分数：

$$
D (\Delta t, n _ {i}) = \frac {1}{1 + e ^ {\beta (\Delta t - T _ {\mathrm {h a l f}} (n _ {i}))}}
$$

在这里，$\Delta t$ 表示自上次检索以来经过的逻辑时间步长。动态半衰期 $T_{\mathrm{half}}(n_i)$ 随着使用量以对数方式延伸：

$$
T _ {\text {h a l f}} \left(n _ {i}\right) = T _ {\text {b a s e}} + \mu \cdot \ln \left(1 + n _ {i}\right)
$$

$T_{\text{base}}$ 是基线保留时长，$\mu$ 控制记忆巩固的敏感度。该机制确保系统自然淘汰过时的轨迹，优先考虑最近和频繁访问的知识。可靠性惩罚。为了实现自我修正，我们引入了一个由执行后验证机制驱动的惩罚项（详细信息见附录 D）。设 $K_{i}$ 表示记忆 $m_{i}$ 的验证失败累计次数。可靠性因子 $P(K_{i})$ 作为抑制系数：$P(K_{i})=\frac{1}{1+\gamma K_{i}}$，其中 $\gamma$ 是惩罚严重性系数。该项迅速降低错误轨迹的分数，有助于在剪枝阶段将其移除。结合这些组件，最终值 $S(m_{i})$ 的计算为：$S=\underbrace{\left[\ln(1+n_{i})+V_{\text{new}}\right]}_{\text{效用}}\cdot\underbrace{\left[\frac{1}{1+e^{\beta(\Delta t-T_{\text{full}}(n_{i}))}}\right]}_{\text{自适应衰减}}\cdot\underbrace{\left[\frac{1}{1+\gamma K_{i}}\right]}_{\text{可靠性}}$ 这个多维度指标确保记忆系统优先考虑那些频繁再利用、最近激活并且高度可靠的记忆，为后续的剪枝算法奠定了基础。自适应记忆调节。基于排名效用曲线 $f(k)=S(m_{(k)})$，我们采用一种分布感知机制来调节记忆容量。我们利用肘部法则通过最大化离散的二阶梯度来识别最佳截止索引 $k^{*}$，从而突出向长尾的转变：$k^{*}=\operatorname*{arg\,max}_{k}\nabla^{2}f(k)$ 在达到预设容量 $C_{min}$ 时触发剪枝。然而，我们加入了防止高质量饱和的保护措施。如果分布表现出低曲率且肘部评分 $f(k^{*})$ 超过总体均值，则系统将溢出识别为有价值的经验：$\text{if }f(k^{*})\geq\mu\implies C_{\min}\leftarrow\min(C_{\min}+\Delta_{\text{step}},C_{\text{max}})$ 在这种情况下，我们触发扩展，增加存储限制而不是剪枝。

#### 3.2.4 风险评估与反馈调节

为了防止智能体重复探索已知的失败模式并加速进化收敛，我们引入了负反馈调节机制。该机制通过贝叶斯推断评估生成计划的风险。贝叶斯声誉建模。计划 $p_{i}$ 的失败倾向为 $\theta_{i}\in[0,1]$。考虑到观察数据 $D_{i}$，其中有 $F_{i}$ 次失败和 $S_{i}$ 次成功，我们采用贝塔-二项式共轭先验模型。后验分布更新为：$p(\theta_{i}|D_{i})=\text{Beta}(\theta_{i}|F_{i}+\alpha,S_{i}+\beta)$，其中 $\alpha,\beta$ 为全局平滑先验。通过定义先验强度 $M=\alpha+\beta$ 和全局失败率 $T_{\text{global}}=\alpha/(\alpha+\beta)$，我们使用贝叶斯平滑推导出预期失败概率 $\mu_{i}$：$\mu_{i}=\frac{F_{i}+M\cdot T_{\text{global}}}{F_{i}+S_{i}+M}$ 具有不确定性感知的风险评分。为了解决“冷启动”问题，我们将后验标准差 $\sigma_{i}$ 作为不确定性度量：$\sigma_{i}=\sqrt{\frac{\mu_{i}(1-\mu_{i})}{F_{i}+S_{i}+M+1}}$ 我们通过下置信界方法定义最终风险评分 $T_{i}$：$T_{i}=\mu_{i}-\sigma_{i}$。动态阈值设置。为了在探索与安全之间取得平衡，拒绝阈值 $\tau$ 根据生态系统健康状况进行调整，在整体错误率较高时收紧约束：$\tau=\tau_{\text{base}}\cdot(1-\lambda\cdot T_{\text{global}})$，其中 $\lambda$ 表示惩罚敏感度。超出 $\tau$ 的计划 ($T_{i}>\tau$) 被抑制，有效地修剪不适应的突变。这种无监督的过滤促使探索可行策略，促进智能体逻辑的自主优化。

## 4 实验

### 4.1 实验设置

我们使用广泛采用的AndroidWorld基准评估DMS在动态任务执行中的性能。具体实现细节如下。AndroidWorld。对于动态任务执行，我们在AndroidWorld *(Rawles等，2024)* 上评估DMS，这是一个在实时Android模拟器中运行的在线基准。它包含来自20个真实应用程序的116个不同任务。通过参数随机化，这些任务产生数百万个独特变体，严格测试模型对多样化用户指令和动态用户界面状态的适应能力。设置与基线。我们使用高性能通用多模态大语言模型（MLLMs）建立基线，覆盖不同规模。具体而言，我们采用Qwen2.5-VL-72B-Instruct *(Bai等，2025)*、Qwen3-VL-30B-A3B-Instruct *(团队，2025)* 和GLM-4.5V *(团队等，2025)* 作为开源主干，同时将Seed1.6-VL *(Guo等，2025)* 作为闭源代表。开源模型部署在一台配备8个NVIDIA A100 80G GPU的服务器上。为了验证有效性，我们将DMS与一套全面的最新GUI方法进行基准测试。详细的提示模板见附录H。完整实验设置详见附录B。《达尔文记忆：一种无训练自我调节的GUI智能体进化记忆系统》。

Table 1. Success Rate (%) on the AndroidWorld benchmark. We compare methods across four attributes: Unified Backbone (simplicity), Open Weights (accessibility), Training-Free (efficiency), and Evolutionary Memory (mechanism novelty). PA-Lite denotes our canonical Planner-Actor baseline, while DMS-PA-Lite is the baseline augmented with DMS.

|  Method | Univ. | Weights | Train. | Mem. | Model | SR↑  |
| --- | --- | --- | --- | --- | --- | --- |
|  GPT-4o (Achiam et al., 2023) | ✓ | ✗ | ✓ | ✗ | GPT-4o | 34.5  |
|  Agusis (Xu et al., 2025) | ✓ | ✗ | ✗ | ✗ | GPT-4o + Agusis | 37.1  |
|  UGround (Gou et al., 2025) | ✗ | ✗ | ✓ | ✗ | GPT-4o | 44.0  |
|  Aria-UI (Yang et al., 2025) | ✓ | ✗ | ✗ | ✗ | GPT-4o + Aria-UI | 44.8  |
|  AndroidGen (Lai et al., 2025) | ✗ | ✗ | ✓ | ✓ | GPT-4o | 46.8  |
|  EchoTrail-GUI (Li et al., 2025c) | ✗ | ✗ | ✓ | ✓ | GPT-4o | 51.7  |
|  Gemini (Team et al., 2024) | ✓ | ✗ | ✓ | ✗ | Gemini-1.5-Pro | 22.8  |
|  Claude (Anthropic, 2024) | ✓ | ✗ | ✓ | ✗ | Claude Computer-Use | 27.9  |
|  Agent-S2 (Agashe et al., 2025) | ✓ | ✗ | ✓ | ✓ | Claude-3.7-Sonnet | 54.3  |
|  V-Droid (Dai et al., 2025) | ✗ | ✓ | ✗ | ✓ | V-Droid | 59.5  |
|  Seed1.5-VL (Guo et al., 2025) | ✓ | ✓ | ✓ | ✗ | Seed1.5-VL | 62.1  |
|  Agusis (Xu et al., 2025) | ✓ | ✓ | ✗ | ✗ | Qwen2-VL-72B-Instruct† | 26.1  |
|  Qwen2.5-VL (Bai et al., 2025) | ✓ | ✓ | ✓ | ✗ | Qwen2.5-VL-72B-Instruct | 35.0  |
|  EchoTrail-GUI (Li et al., 2025c) | ✗ | ✓ | ✓ | ✓ | Qwen2.5-VL-72B-Instruct | 46.6  |
|  UI-TARS (Qin et al., 2025a) | ✓ | ✓ | ✗ | ✗ | Qwen2.5-VL-72B-Instruct† | 46.6  |
|  MobileUse (Li et al., 2025a) | ✗ | ✓ | ✓ | ✓ | Qwen2.5-VL-72B-Instruct | 62.9  |
|  UI-Venus (Gu et al., 2025) | ✓ | ✓ | ✗ | ✗ | Qwen2.5-VL-72B-Instruct† | 65.9  |
|  PA-Lite | ✓ | ✓ | ✓ | ✗ | Qwen3-VL-30B-A3B-Instruct | 25.0  |
|  PA-Lite | ✓ | ✓ | ✓ | ✗ | GLM-4.5V | 38.0  |
|  PA-Lite | ✓ | ✗ | ✓ | ✗ | Seed1.6-VL | 41.0  |
|  PA-Lite | ✓ | ✓ | ✓ | ✗ | Qwen2.5-VL-72B-Instruct | 41.0  |
|  DMS-PA-Lite | ✓ | ✓ | ✓ | ✓ | Qwen3-VL-30B-A3B-Instruct | 44.0 (↑19.0)  |
|  DMS-PA-Lite | ✓ | ✓ | ✓ | ✓ | GLM-4.5V | 50.4 (↑12.4)  |
|  DMS-PA-Lite | ✓ | ✗ | ✓ | ✓ | Seed1.6-VL | 56.0 (↑15.0)  |
|  DMS-PA-Lite | ✓ | ✓ | ✓ | ✓ | Qwen2.5-VL-72B-Instruct | 66.4 (↑25.4)  |

# 4.2. 主要结果

表1展示了DMS-PA-Lite在AndroidWorld基准测试中建立了新的最先进水平，验证了我们方法的定量优势。我们的方案，由Qwen2.5-VL-72B驱动，成功率达到了$66.4\%$，显著超越了诸如GPT-4o $(34.5\%)$的专有前沿模型和如UI-Venus $(65.9\%)$的专用智能体。此外，这种性能优势在不同架构中具有普遍性，为Seed1.6-VL带来了$+15.0\%$的稳定增益，为Qwen2.5-VL-72B带来了$+25.4\%$的提升。这些数据确认达尔文记忆系统有效地释放了大语言模型的潜在规划能力，将开源模型转变为竞争智能体，无论其原始规模如何。尽管作为一个严格的零-shot、无训练框架，DMS-PA-Lite仍超过了完全微调的模型，如UI-TARS $(46.6\%)$。这证实了DMS缩小了开放权重模型与其闭源对应物之间的性能差距，实现了高效部署，无需领域特定的预训练。

# 4.3. 长期记忆重用

为了研究达尔文记忆系统的时间演变，我们在图4中可视化了五轮执行中的记忆重用率。在所有模型中，显著存在一个上升梯度，重用率从R1中的最小冷启动上升到后期阶段的超过 $30\%$ （例如，Qwen2.5-VL-72B 从 $\sim 12\%$ 上升至 $>30\%$ ）。这一趋势实证验证了我们的进化机制：随着智能体的探索，高质量轨迹被自然选择和存储，有效地将历史经验转化为可访问的计算资产。值得注意的是，重用率在 $30\%$ 和 $36\%$ 之间稳定，这一结构性上限是由我们的双因素检索机制施加的，以防止脚本过拟合。这个设计选择确保了在动态环境中保持计划者的灵活性。此外，这一行为在从Qwen3-VL-30B到GLM-4.5V的多种架构中均保持一致。

![img-3.jpeg](images/4.jpeg)
Figure 4. Heatmap of Memory Reuse Rates. The visualization displays the memory reuse probability across 5 execution rounds for three models. Darker colors indicate higher reuse rates.

# 4.4. 各轮次和难度的成功率细节

为了量化经验积累的影响，我们进行了一个5轮实验，将PA-Lite与DMS-PA-Lite进行比较。如图5a所示，DMS在任务累积时成功率呈现明显的上升轨迹，明显与基线的停滞形成对比。具体而言，Qwen3-VL-30B和Qwen2.5-VL-72B分别实现了累计增益$+24.0\%$和$+29.4\%$，并在不同任务难度下保持一致的改进。值得注意的是，Qwen3-VL（第3轮）和Seed-1.6（第2轮）观察到的轻微波动归因于反馈调节机制；通过抑制高风险计划，系统在智能体重新探索阶段暂时引发了波动。

![img-4.jpeg](images/5.jpeg)
(a) Success Rate Detail across rounds and difficulties

![img-5.jpeg](images/6.jpeg)
(b) Stability(SRR)

除了原始成功率，DMS 从根本上转变了智能体的鲁棒性，通过稳定性参考率（SRR）进行评估。没有使用 DMS 的基线在多轮中表现出严重的波动，表明在缺乏积累经验的情况下，单一成功并不能保证可重复性。相反，通过有效重用经验证的记忆，DMS 大幅降低了 MLLMs 固有的概率方差。这种稳定性通过显著的 SRR 改进得以证明，Qwen3-VL-30B 从 $36.5\%$ 上升到 $84.7\%$，GLM-4.5V 从 $53.0\%$ 上升到 $87.0\%$（图 5b）。

# 4.5. 记忆积累的动态性

为了评估达尔文记忆系统的长期存储效率，我们跟踪了1,000个规划周期内的内存占用（图6）。结果显示内存占用围绕平均值5 MB发生周期性波动，峰值始终低于8 MB。与表现出线性增长的系统不同，我们的方法通过在计划维护间隔中识别和清除过时轨迹，主动调节容量。这种保留与修剪之间的自主平衡防止了冗余数据的积累，确保了在资源受限设备上的可持续运行。

![img-6.jpeg](images/7.jpeg)
Figure 6. Visualization of Memory Maintenance Mechanism.

![img-7.jpeg](images/8.jpeg)
Figure 5. Performance and Stability Analysis. (a) Success rate comparison of various open-source models with and without DMS across multiple experimental trials. The lower panel provides a granular breakdown of performance across varying task difficulties. (b) Stability landscape visualizing the Success Rate Retention (SRR) of different methods, distinguished by color. Please refer to Appendix E.2 for the formal definition of SRR.

![img-8.jpeg](images/9.jpeg)
Figure 7. Heatmap visualization of normalized execution time across sequential rounds. Lighter hues represent reduced latency, while white cells denote failed trials, which are omitted from the time efficiency comparison.

# 4.6. 时间效率分析

图7展示了8个连续回合中的归一化任务执行时间，显现出两种范式之间明显的对比。DMS-PA-Lite面板（左侧）随着经验的积累，清晰地从高延迟状态（深蓝色）过渡到优化执行状态（浅黄色）。这一趋势实证地确认了“前提-目标”宏的检索有效地绕过了MLLM推理的高计算负载，从而实现了时间开销的持续减少。相对而言，PA-Lite基线（右侧）则表现出一种随机分布，其特点是在整个会话中持续存在的深色区块以及不稳定的波动。由于缺乏缓存和重用程序知识的机制，该基线依赖重复的推理链生成，导致操作延迟的低效和高波动性。

# 5. 消融实验

# 5.1. 消融研究

为了严格评估各个 DMS 组件的贡献，我们使用 Qwen2.5-VL-72B 作为主干网络进行了消融研究。我们将完整的 DMS-PA-Lite 与五个变体进行了比较： (1) 不含反馈调节：移除成功率跟踪机制； (2) 不含动态阈值：采用固定拒绝阈值； (3) 标准基于目标的关键：用传统的仅基于目标的格式 $(p_i = \langle p_{\mathrm{goal}} \rangle)$ 替换我们的双因素关键 $(p_i = \langle p_{\mathrm{pre}}, p_{\mathrm{goal}} \rangle)$； (4) 不含自我调节：禁用轨迹的进化修剪；以及 (5) PA-Lite：没有 DMS 的独立智能体。

Table 2. Ablation study of DMS components on AndroidWorld. "Overall" denotes the success rate across all tasks.

|  Method | Easy | Medium | Hard | Overall  |
| --- | --- | --- | --- | --- |
|  DMS-PA-Lite (Ours) | 82.0% | 60.0% | 26.3% | 66.4%  |
|  w/o Feedback Regulation | 56.6% | 39.4% | 13.2% | 40.1%  |
|  w/o Dynamic Thresholding | 51.6% | 37.2% | 7.9% | 36.6%  |
|  Standard Goal-Based Key | 45.9% | 24.5% | 15.8% | 29.7%  |
|  w/o Self-Regulation | 52.5% | 37.2% | 26.3% | 39.2%  |
|  PA-Lite (Baseline) | 57.4% | 26.6% | 15.8% | 41.0%  |

如表2所示，每个组件对于系统的有效性至关重要。我们强调以下关键发现： 反馈调节的作用。去除反馈调节会导致性能下降 $26.3\%$。这符合预期，因为如果没有这一机制，系统将对智能体施加的进化压力消失，导致性能回落到 PA-Lite 基准水平。 动态阈值的重要性。去除动态阈值会造成 $29.8\%$ 的急剧性能下降。没有自适应容忍，智能体变得脆弱：有效的计划因早期失败而被永久抑制，而累积的错误无法达到静态抑制阈值，从而使反馈回路失效。 传统范式的风险。值得注意的是，基于标准目标的方法产生最低的性能 $(29.7\%)$，其表现显著低于无记忆基准 $(41.0\%)$。这验证了在动态图形用户界面中应用僵化的仅目标检索会导致负迁移，来自不匹配轨迹的上下文污染严重损害了推理能力。 自我调节的效率。禁用自我调节会导致准确性降低 $27.2\%$，这是由于过时记忆的积累所致。

![img-9.jpeg](images/10.jpeg)
Figure 8. Impact of Self-Regulation on System Efficiency. Left: Cumulative memory usage (MB) plotted against the number of executed plans. Right: Bar chart displaying the average inference latency (seconds) per task for both configurations.

![img-10.jpeg](images/11.jpeg)

此外，如图8所示，我们在完成1,000个任务后监测了内存存储占用。在没有自我调节的情况下，内存无节制地积累，导致磁盘使用量比DMS增加了$258\%$。有趣的是，我们观察到在没有自我调节的情况下，内存增长率实际上低于DMS；这一现象归因于过时内存的积累，阻碍了更新机制并减缓了扩展。此外，低效内存的过度积累导致检索延迟增加并引发幻觉，从而延长智能体的轨迹。这导致相对于DMS，平均执行时间增加了$18.8\%$。这些实证结果验证了自我调节作为DMS的基石，对于平衡资源效率与强大执行能力至关重要。

# 6. 结论

在本文中，我们介绍了DMS，这是一种记忆系统，根本上将智能体记忆构建为一个动态的进化生态系统。通过将整体工作流程解构为组合动作子序列并强制实施适者生存机制，DMS能够在复杂的GUI环境中实现持续的自我优化。概率突变和贝叶斯风险评估的结合有效地解决了稳定性与可塑性之间的矛盾，使得智能体能够在保持强健执行的同时逃离局部最优解。实证结果展示了DMS为通用MLLMs带来的全面优势，显著提高了成功率、稳定性（SRR）和推理效率。这项工作建立了一种可行的终身学习范式，为生物启发的架构铺平了道路。影响声明 本工作旨在提升基于大型语言模型的数字智能体的能力。尽管这些智能体能够显著协助用户在移动和桌面环境中的任务，但它们可能无法保证完美的执行准确性。此外，在其操作过程中确保稳健的安全性和用户隐私仍然是该领域面临的持续挑战。

## References

- Achiam et al. (2023) Achiam, J., Adler, S., Agarwal, S., Ahmad, L., Akkaya, I., Aleman, F. L., Almeida, D., Altenschmidt, J., Altman, S., Anadkat, S., et al. Gpt-4 technical report. *arXiv preprint arXiv:2303.08774*, 2023.
- Agashe et al. (2024) Agashe, S., Wong, K., Tu, V., Yang, J., Li, A., and Wang, X. E. Agent s2: A compositional generalist-specialist framework for computer use agents. In *Second Conference on Language Modeling*, 2025. URL https://openreview.net/forum?id=zg5is4GJ3R.
- Anthropic (2024) Anthropic. Developing claude for computer use, may 2024. URL https://www.anthropic.com/news/developing-computer-use. Accessed: 2024-05-24.
- Bai et al. (2025) Bai, H., Zhou, Y., Pan, J., Cemri, M., Suhr, A., Levine, S., and Kumar, A. Digirl: Training in-the-wild device-control agents with autonomous reinforcement learning. *Advances in Neural Information Processing Systems*, 37: 12461–12495, 2024.
- Bai et al. (2024) Bai, S., Chen, K., Liu, X., Wang, J., Ge, W., Song, S., Dang, K., Wang, P., Wang, S., Tang, J., et al. Qwen2. 5-vl technical report. *arXiv preprint arXiv:2502.13923*, 2025.
- Cheng et al. (2024) Cheng, K., Sun, Q., Chu, Y., Xu, F., YanTao, L., Zhang, J., and Wu, Z. Seeclick: Harnessing gui grounding for advanced visual gui agents. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 9313–9332, 2024.
- Chhikara et al. (2024) Chhikara, P., Khant, D., Aryan, S., Singh, T., and Yadav, D. Mem0: Building production-ready ai agents with scalable long-term memory. *arXiv preprint arXiv:2504.19413*, 2025.
- Dai et al. (2025) Dai, G., Jiang, S., Cao, T., Li, Y., Yang, Y., Tan, R., Li, M., and Qiu, L. Advancing mobile gui agents: A verifier-driven approach to practical deployment. *arXiv preprint arXiv:2503.15937*, 2025.
- Gou et al. (2025) Gou, B., Wang, R., Zheng, B., Xie, Y., Chang, C., Shu, Y., Sun, H., and Su, Y. Navigating the digital world as humans do: Universal visual grounding for gui agents. *arXiv preprint arXiv:2410.05243*, 2024.
- Gou et al. (2024) Gou, B., Wang, R., Zheng, B., Xie, Y., Chang, C., Shu, Y., Sun, H., and Su, Y. Navigating the digital world as humans do: Universal visual grounding for GUI agents. In *The Thirteenth International Conference on Learning Representations*, 2025. URL https://openreview.net/forum?id=kxnoqaisCT.
- Gu et al. (2025) Gu, Z., Zeng, Z., Xu, Z., Zhou, X., Shen, S., Liu, Y., Zhou, B., Meng, C., Xia, T., Chen, W., et al. Ui-venus technical report: Building high-performance ui agents with rft. *arXiv preprint arXiv:2508.10833*, 2025.
- Guo et al. (2025) Guo, D., Wu, F., Zhu, F., Leng, F., Shi, G., Chen, H., Fan, H., Wang, J., Jiang, J., Wang, J., et al. Seed1. 5-vl technical report. *arXiv preprint arXiv:2505.07062*, 2025.
- He et al. (2025) He, Y., Huang, C., Li, Z., Huang, J., and Yang, Y. Visplay: Self-evolving vision-language models from images. *arXiv preprint arXiv:2511.15661*, 2025.
- Hong et al. (2024) Hong, W., Wang, W., Lv, Q., Xu, J., Yu, W., Ji, J., Wang, Y., Wang, Z., Dong, Y., Ding, M., et al. Cogagent: A visual language model for gui agents. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 14281–14290, 2024.
- Huang et al. (2024) Huang, C., Yu, W., Wang, X., Zhang, H., Li, Z., Li, R., Huang, J., Mi, H., and Yu, D. R-zero: Self-evolving reasoning llm from zero data. *arXiv preprint arXiv:2508.05004*, 2025a.
- Huang et al. (2024) Huang, T., Basu, K., Abdelaziz, I., Kapanipathi, P., May, J., and Chen, M. R2d2: Remembering, replaying and dynamic decision making with a reflective agentic memory. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (ACL)*, pp. 30318–30330, 2025b.
- Kapoor et al. (2025) Kapoor, R., Butala, Y. P., Russak, M., Koh, J. Y., Kamble, K., AlShikh, W., and Salakhutdinov, R. Omniact: A dataset and benchmark for enabling multimodal generalist autonomous agents for desktop and web. In *European Conference on Computer Vision*, pp. 161–178. Springer, 2024.
- Lai et al. (2025) Lai, H., Gao, J., Liu, X., Xu, Y., Zhang, S., Dong, Y., and Tang, J. Androidgen: Building an android language agent under data scarcity. *arXiv preprint arXiv:2504.19298*, 2025.
- Li et al. (2025a) Li, N., Qu, X., Zhou, J., Wang, J., Wen, M., Du, K., Lou, X., Peng, Q., and Zhang, W. Mobileuse: A gui agent with hierarchical reflection for autonomous mobile operation. *arXiv preprint arXiv:2507.16853*, 2025a.

Darwinian Memory: A Training-Free Self-Regulating Memory System for GUI Agent Evolution

Li, R., Zhai, Y., Xu, B., Xu, L., Shi, N., Zhang, W., Lin, R., and Wang, L. Echotrail-gui: Building actionable memory for gui agents via critic-guided self-exploration. arXiv preprint arXiv:2512.19396, 2025b.
Li, R., Zhai, Y., Xu, B., Xu, L., Shi, N., Zhang, W., Lin, R., and Wang, L. Echotrail-gui: Building actionable memory for gui agents via critic-guided self-exploration, 2025c. URL https://arxiv.org/abs/2512.19396.
Liu, Y., Li, P., Xie, C., Hu, X., Han, X., Zhang, S., Yang, H., and Wu, F. Infigui-r1: Advancing multimodal gui agents from reactive actors to deliberative reasoners. arXiv preprint arXiv:2504.14239, 2025.
Packer, C., Fang, V., Patil, S., Lin, K., Wooders, S., and Gonzalez, J. Memgpt: Towards llms as operating systems. 2023.
Park, J. S., O'Brien, J., Cai, C. J., Morris, M. R., Liang, P., and Bernstein, M. S. Generative agents: Interactive simulacra of human behavior. In Proceedings of the 36th annual acm symposium on user interface software and technology, pp. 1-22, 2023.
Qin, Y., Ye, Y., Fang, J., Wang, H., Liang, S., Tian, S., Zhang, J., Li, J., Li, Y., Huang, S., Zhong, W., Li, K., Yang, J., Miao, Y., Lin, W., Liu, L., Jiang, X., Ma, Q., Li, J., Xiao, X., Cai, K., Li, C., Zheng, Y., Jin, C., Li, C., Zhou, X., Wang, M., Chen, H., Li, Z., Yang, H., Liu, H., Lin, F., Peng, T., Liu, X., and Shi, G. Ui-tars: Pioneering automated gui interaction with native agents. CoRR, abs/2501.12326, January 2025a. URL https://doi.org/10.48550/arXiv.2501.12326.
Qin, Y., Ye, Y., Fang, J., Wang, H., Liang, S., Tian, S., Zhang, J., Li, J., Li, Y., Huang, S., et al. Ui-tars: Pioneering automated gui interaction with native agents. arXiv preprint arXiv:2501.12326, 2025b.
Rawles, C., Clinckemaillie, S., Chang, Y., Waltz, J., Lau, G., Fair, M., Li, A., Bishop, W., Li, W., Campbell-Ajala, F., et al. Androidworld: A dynamic benchmarking environment for autonomous agents. arXiv preprint arXiv:2405.14573, 2024.
Salama, R., Cai, J., Yuan, M., Currey, A., Sunkara, M., Zhang, Y., and Benajiba, Y. Meminsight: Autonomous memory augmentation for llm agents. arXiv preprint arXiv:2503.21760, 2025.
Tan, W., Zhang, W., Xu, X., Xia, H., Ding, Z., Li, B., Zhou, B., Yue, J., Jiang, J., Li, Y., et al. Cradle: Empowering foundation agents towards general computer control. arXiv preprint arXiv:2403.03186, 2024.

Team, G., Georgiev, P., Lei, V. I., Burnell, R., Bai, L., Gulati, A., Tanzer, G., Vincent, D., Pan, Z., Wang, S., et al. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context. arXiv preprint arXiv:2403.05530, 2024.
Team, Q. Qwen3 technical report, 2025. URL https://arxiv.org/abs/2505.09388.
Team, V., Hong, W., Yu, W., Gu, X., Wang, G., Gan, G., Tang, H., Cheng, J., Qi, J., Ji, J., Pan, L., Duan, S., Wang, W., Wang, Y., Cheng, Y., He, Z., Su, Z., Yang, Z., Pan, Z., Zeng, A., Wang, B., Chen, B., Shi, B., Pang, C., Zhang, C., Yin, D., Yang, F., Chen, G., Xu, J., Zhu, J., Chen, J., Chen, J., Chen, J., Lin, J., Wang, J., Chen, J., Lei, L., Gong, L., Pan, L., Liu, M., Xu, M., Zhang, M., Zheng, Q., Yang, S., Zhong, S., Huang, S., Zhao, S., Xue, S., Tu, S., Meng, S., Zhang, T., Luo, T., Hao, T., Tong, T., Li, W., Jia, W., Liu, X., Zhang, X., Lyu, X., Fan, X., Huang, X., Wang, Y., Xue, Y., Wang, Y., Wang, Y., An, Y., Du, Y., Shi, Y., Huang, Y., Niu, Y., Wang, Y., Yue, Y., Li, Y., Zhang, Y., Wang, Y., Wang, Y., Zhang, Y., Xue, Z., Hou, Z., Du, Z., Wang, Z., Zhang, P., Liu, D., Xu, B., Li, J., Huang, M., Dong, Y., and Tang, J. Glm-4.5v and glm-4.1v-thinking: Towards versatile multimodal reasoning with scalable reinforcement learning, 2025. URL https://arxiv.org/abs/2507.01006.
Wang, G., Xie, Y., Jiang, Y., Mandlekar, A., Xiao, C., Zhu, Y., Fan, L., and Anandkumar, A. Voyager: An open-ended embodied agent with large language models. arXiv preprint arXiv:2305.16291, 2023.
Wang, J., Xu, H., Ye, J., Yan, M., Shen, W., Zhang, J., Huang, F., and Sang, J. Mobile-agent: Autonomous multi-modal mobile device agent with visual perception. arXiv preprint arXiv:2401.16158, 2024a.
Wang, Z. Z., Mao, J., Fried, D., and Neubig, G. Agent workflow memory, 2024b. URL https://arxiv.org/abs/2409.07429.
Xu, Y., Wang, Z., Wang, J., Lu, D., Xie, T., Saha, A., Sahoo, D., Yu, T., and Xiong, C. Aguvis: Unified pure vision agents for autonomous GUI interaction, 2025. URL https://openreview.net/forum?id=FHtHH4u1EQ.
Yang, Y., Wang, Y., Li, D., Luo, Z., Chen, B., Huang, C., and Li, J. Aria-UI: Visual grounding for GUI instructions. In ICLR 2025 Workshop on Foundation Models in the Wild, 2025. URL https://openreview.net/forum?id=hzOx8DQL40.
Ye, S., Yu, C., Ke, K., Xu, C., and Wei, Y. H²R: Hierarchical hindsight reflection for multi-task llm agents. arXiv preprint arXiv:2509.12810, 2025.

Darwinian Memory: A Training-Free Self-Regulating Memory System for GUI Agent Evolution

Yu, W., Liang, Z., Huang, C., Panaganti, K., Fang, T., Mi, H., and Yu, D. Guided self-evolving llms with minimal human supervision. arXiv preprint arXiv:2512.02472, 2025.
Zhang, C., Li, L., He, S., Zhang, X., Qiao, B., Qin, S., Ma, M., Kang, Y., Lin, Q., Rajmohan, S., et al. Ufo: A uifocused agent for windows os interaction. In Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers), pp. 597-622, 2025a.
Zhang, G., Ren, H., Zhan, C., Zhou, Z., Wang, J., Zhu, H., Zhou, W., and Yan, S. Memevolve: Meta-evolution of agent memory systems. arXiv preprint arXiv:2512.18746, 2025b.
Zhao, A., Huang, D., Xu, Q., Lin, M., Liu, Y.-J., and Huang, G. Expel: Llm agents are experiential learners. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 38, pp. 19632-19642, 2024.
Zheng, L., Wang, R., Wang, X., and An, B. Synapse: Trajectory-as-exemplar prompting with memory for computer control. arXiv preprint arXiv:2306.07863, 2023.

Darwinian Memory: A Training-Free Self-Regulating Memory System for GUI Agent Evolution

# Appendix

A Action Space 12
B Experiment Setting &amp; Baseline 12
C Theoretical Analysis: Equilibrium and Purity 13
D Verification Design and Operational Mechanism 14

D.1 Theoretical Basis and Parameter Selection 14
D.2 The Verification Operational Mechanism 14

E Evaluation Metrics 15

E.1 Success Rate (SR) 15
E.2 Success Retention Rate (SRR) 15
E.3 Memory Reuse Rate 16

F Case Study: Dynamics of Stability and Self-Regulation 16
G Extended Performance Analysis 17
H Prompts 18

# A. Action Space

To ensure precise and effective task execution, we define a constrained action space. This approach simplifies the decision-making process by enabling the agent to ground its reasoning in a well-structured set of operations. The complete action space, detailing the parameters and description for each action, is summarized in Table 3. Each action type has certain parameters and detailed in description.

Table 3. Agent Action Space, Descriptions, and Arguments.

|  Agent Action | Action Details  |   |
| --- | --- | --- |
|   |  Arguments | Description  |
|  swipe | startx, starty, endx, endy, durationms | Swipe from the given start coordinates to the given end coordinates.  |
|  input_text | text, clear | Input the given text into a focused input field. If clear true, clears the input field before typing.  |
|  press_key | press_key | Enter the given keycode.  |
|  tap | index, x, y, durationms | Tap or Long Press a UI element or coordinate.  |
|  start_app | package | Start the given app.  |
|  remember | information | Remember the given information. This is used to store information in the tool's memory.  |
|  complete | success, reason | Complete the tool. This is used to indicate that the tool has completed its task.  |

# B. Experiment Setting &amp; Baseline

Experiment Setting. All experiments are conducted using a multi-round protocol to simulate the long-term execution of repetitive daily tasks in realistic GUI environments. In our main result, we adopt distinct reporting metrics to ensure a rigorous comparison. For the memory-free baseline (PA-Lite), which lacks experience accumulation, we report the peak performance achieved across all rounds to represent its theoretical upper bound. Conversely, for DMS-PA-Lite, we report the final round performance to accurately reflect its true, evolved proficiency after experience accumulation. In addition, we provide an Extended Performance Analysis in Appendix G and a detailed Case Study in Appendix F.

Hyperparameters Setting. To ensure reproducibility, we detail the specific parameter configurations used in our DMS implementation. For the Survival Value ($S$) calculation, we adopted a balanced configuration to maintain ecosystem stability, setting the novelty bonus $V_{\text{new}}=1.0$, the base protection period $T_{\text{base}}=30.0$, the longevity coefficient $\alpha=15.0$, the decay steepness $\beta=0.5$, and the penalty coefficient $\gamma=1.0$. Regarding the Dynamic Thresholding mechanism, we utilized a moderate sensitivity setting with $\lambda=0.3$. It is worth noting that while these parameters serve as a robust baseline, achieving optimal performance may require fine-tuning based on the specific capabilities and error patterns of the underlying MLLM.

Baselines. On the AndroidWorld benchmark, we compare DMS against various state-of-the-art baselines from different model categories: (1) Training Method: Aguvis *(Xu et al., 2025)*, Aria-UI *(Yang et al., 2025)*, V-Droid *(Dai et al., 2025)*, UI-tars *(Gu et al., 2025)*, UI-Venus *(Gu et al., 2025)* (2) Framework Mehtod: GPT-4o *(Achiam et al., 2023)*, UGround *(Gou et al., 2025)*, AndroidGen *(Lai et al., 2025)*, EchoTrail-GUI *(Li et al., 2025c)*, Gemini *(Team et al., 2024)*, Claude *(Anthropic, 2024)*, Agent-S2 *(Agashe et al., 2025)*, Seed1.5-VL *(Guo et al., 2025)*, Qwen2.5-VL *(Bai et al., 2025)*, MobileUse *(Li et al., 2025a)*

## Appendix C Theoretical Analysis: Equilibrium and Purity

To rigorously evaluate the stability of the Darwinian Memory System, we model the memory dynamics as a stochastic flow process.

Let $N$ denote the total memory capacity, and $b_{t}=B_{t}/N$ be the proportion of bad trajectories at time step $t$. The system purity is defined as $Q_{t}=1-b_{t}$. We define the following parameters: $\alpha$ as the retrieval hit rate, $\epsilon$ as the mutation probability, and $p_{\text{fail}}$ as the inherent probability of generating a flawed trajectory during inference.

Contaminated memories are introduced into the system via two pathways: (1) inference misses where the agent generates a new but flawed plan, and (2) mutation steps where exploration fails. The total influx of contamination $\Phi_{\text{in}}^{B}$ is:

$\Phi_{\text{in}}^{B}=\underbrace{(1-\alpha)\cdot p_{\text{fail}}}_{\text{Miss \& Fail}}+\underbrace{\alpha\cdot\epsilon\cdot p_{\text{fail}}}_{\text{Mutation \& Fail}}=p_{\text{fail}}\ =p_{\text{fail}}\cdot(1-\alpha+\alpha\epsilon)$

Conversely, contaminated memories are purged when the agent reuses a memory ($\alpha(1-\epsilon)$), triggers the verification mechanism, and successfully identifies the error with probability $P_{\text{TP}}$. The outflow $\Phi_{\text{out}}^{B}$ is:

$\Phi_{\text{out}}^{B}=\alpha(1-\epsilon)\cdot b_{t}\cdot P_{\text{TP}}$

Similarly, the flux dynamics for good memories, denoted as $\Phi_{\text{in}}^{G}$ and $\Phi_{\text{out}}^{G}$, are derived as:

$\Phi_{\text{in}}^{G}=(1-p_{\text{fail}})\cdot(1-\alpha+\alpha\epsilon),$
$\Phi_{\text{out}}^{G}=\alpha(1-\epsilon)\cdot(1-b_{t})\cdot P_{\text{FN}}$

where $P_{\text{FN}}$ represents the False Negative rate.

The system achieves homeostasis when the influx and outflow of memory types reach equilibrium ($\Phi_{\text{in}}=\Phi_{\text{out}}$). By solving the ratio, we derive the steady-state ratio of bad to good memories:

$\frac{b_{\text{ss}}}{g_{\text{ss}}}=\left(\frac{p_{\text{fail}}}{1-p_{\text{fail}}}\right)\cdot\left(\frac{P_{\text{FN}}}{P_{\text{TP}}}\right)$

Consequently, the asymptotic purity $Q_{\text{ss}}$ of the memory system is:

$Q_{\text{ss}}=\frac{1}{1+\frac{b_{\text{ss}}}{g_{\text{ss}}}}=\frac{1}{1+\mathcal{R}_{\text{fail}}\cdot\mathcal{R}_{\text{ver}}}$

where $\mathcal{R}_{\text{fail}}=p_{\text{fail}}/(1-p_{\text{fail}})$ is intrinsic failure odds of the LLM, and $\mathcal{R}_{\text{ver}}=P_{\text{FN}}/P_{\text{TP}}$ represents verification error ratio.

This derivation reveals a critical insight: maximizing system purity hinges on minimizing the verification error ratio $\mathcal{R}_{\text{ver}}$. Since $P_{\text{TP}}$ is typically high, the bottleneck lies in reducing $P_{\text{FN}}$. This provides the theoretical justification for the K-Verification Policy. By requiring $K$ accumulated strikes before deletion, the effective false negative rate decays exponentially:

$P_{\text{FN}}^{\text{effective}}\approx(P_{\text{FN}})^{K}$

Darwinian Memory: A Training-Free Self-Regulating Memory System for GUI Agent Evolution

Thus, even with a moderately accurate verifier, the system ensures  $Q_{\mathrm{ss}} \to 1$  as  $K$  increases.

Finally, we analyze the rate of change  $\Delta B_{t} = \Phi_{\mathrm{m}}^{B} - \Phi_{\mathrm{out}}^{B}$ . By grouping terms, we observe:

$$
\Delta B _ {t} = C \left(b _ {t}\right) + \epsilon \cdot \left[ \alpha p _ {\text {f a i l}} + \alpha b _ {t} P _ {\mathrm {T P}} \right]
$$

While  $\epsilon$  cancels out in the steady-state ratio, it confirms that  $\epsilon$  acts as a catalyst for evolutionary velocity. A higher  $\epsilon$  accelerates the system's convergence to the steady state, validating our strategy of dynamic exploration to escape local optima rapidly.

The self-regulation strategy guarantees a compact, high-signal-to-noise ratio memory store, effectively balancing resource constraints with the continuous accumulation of procedural knowledge.

# D. Verification Design and Operational Mechanism

This section details the architectural design and operational logic of the verification mechanism within DMS.

# D.1. Theoretical Basis and Parameter Selection

As derived in our Theoretical Analysis (Appendix C), the reliability of the memory system is intrinsically linked to the rigor of the verification process. This relationship is quantified by the effective False Negative rate  $F_{\mathrm{FN}}^{\mathrm{effective}} \approx (P_{\mathrm{FN}})^K$ . Here,  $K$  represents the verification depth (or the number of independent verification checks). While a higher  $K$  value theoretically enforces stricter validation and yields higher memory purity (information density), it inevitably incurs greater computational latency. To strike an optimal balance between memory quality and inference efficiency, we set  $K = 3$  in our experimental implementation.

# D.2. The Verification Operational Mechanism

To operationalize this, we designed a comprehensive verification protocol that leverages the inherent multimodal reasoning capabilities of MLLMs. We adopt a strategy whereby the verifier prioritizes the logical consistency of the action history, rejecting the result when visual evidence explicitly contradicts the claimed success.

The specific system prompt used for the Verifier Agent is presented in Figure 9. Finally, the complete operational logic integrating this verification process into the DMS loop is formalized in Algorithm 1.

# Verifier Prompt

Role: You are an expert Android Task Verifier. Your job is to determine if the agent's execution history successfully achieved the user's goal. Input Information:

1. Original Goal: The user's original objective.
2. Execution History: The (Thought, Code) steps the agent claims it just performed. This is your PRIMARY source of truth.
3. Final Screenshot: The ground truth screenshot. This is your SECONDARY check for contradictions.

# YOUR VERIFICATION LOGIC (History-First):

1. Analyze History (Trust): Read the Execution History. Did the agent perform the logical actions required to complete the Original Goal? (e.g., for "Save recording," did the agent tap('Save')? )
2. Assume Success: If the history looks correct, your default verdict is {"verified_success": true}.
3. Visual Veto (Contradiction Check): Now, look at the Final Screenshot. Does this screenshot explicitly contradict the agent's claim of success?

- Contradiction ( $\rightarrow$  Fail): The screenshot shows an error message (e.g., "Password incorrect").
- Contradiction ( $\rightarrow$  Fail): The screenshot shows the agent is in the wrong application.
- Contradiction ( $\rightarrow$  Fail): The goal was "Dismiss the 'OK' dialog," but the screenshot clearly shows the 'OK' dialog is still visible.
- NO Contradiction ( $\rightarrow$  Success): The goal was "Dismiss the 'OK' dialog," and the screenshot shows the dialog is gone. This confirms the history.
- NO Contradiction ( $\rightarrow$  Success): The goal was "Click the 'Save' button," and the screenshot shows the app has moved to a different screen. This confirms the history.

Key Rule: You must default to True (success) if the history is sound AND the screenshot does not provide strong, undeniable proof of failure.

Output Format: Respond ONLY with the JSON object: {"verified_success": <bool>, "reason": "<string>"}

Figure 9. The prompt for the Verifier Agent.</string></bool>

Darwinian Memory: A Training-Free Self-Regulating Memory System for GUI Agent Evolution

Algorithm 1 DMS Verification Loop
1: Input: Global Task  $T$ , Memory Bank  $\mathcal{M}$
2: Param: Max Steps  $T_{\mathrm{max}}$ , Smoothing Priors  $\alpha, \beta$ , Risk Threshold  $\tau_{\mathrm{risk}}$
3: Init:  $\mathcal{L}_{\mathrm{active}} \gets \emptyset$ ;  $t \gets 0$ ;  $R_{\mathrm{task}} \gets \mathrm{FAIL}$
4: while  $T$  not completed and  $t &lt; T_{\mathrm{max}}$  do
5:  $s_t \gets \mathrm{GetObservation}()$
6:  $\mathcal{P} \gets \mathrm{Planner}(s_t, T)$
7: PlanFailed  $\leftarrow$  FALSE
8: for all  $p_i \in \mathcal{P}$  do
9:  $m \gets \mathrm{Retrieve}(\mathcal{M}, p_i)$
10: if  $m \neq \mathrm{None} \land \rho_m &lt; \tau_{\mathrm{risk}} \land \mathrm{Random}() &gt; e$  then
11:  $\tau \gets \mathrm{GetTrajectory}(m)$ ; DoReuse  $\leftarrow$  TRUE
12: else
13:  $\tau \gets \mathrm{ActorGenerate}(s_t, p_i)$ ; DoReuse  $\leftarrow$  FALSE
14: end if
15:  $R_{\mathrm{sub}} \gets \mathrm{Execute}(\tau)$
16: if  $R_{\mathrm{sub}} == \mathrm{SUCCESS}$  then
17: if DoReuse then
18:  $S_m \gets S_m + 1$ ;  $\mathcal{L}_{\mathrm{active}} \gets \mathcal{L}_{\mathrm{active}} \cup \{m\}$
19: else
20:  $m_{\mathrm{new}} \gets \mathrm{CreateMemory}(p_i, \tau, S \gets 1, F \gets 0, K \gets 0)$
21:  $\mathcal{M} \gets \mathcal{M} \cup \{m_{\mathrm{new}}\}$ ;  $\mathcal{L}_{\mathrm{active}} \gets \mathcal{L}_{\mathrm{active}} \cup \{m_{\mathrm{new}}\}$
22: end if
23: else
24: if DoReuse then
25:  $K_m \gets K_m + 1$
26: if  $K_m \geq K_{\mathrm{limit}}$  then
27:  $\mathcal{M} \gets \mathcal{M} \setminus \{m\}$
28: else
29:  $\mathcal{L}_{\mathrm{active}} \gets \mathcal{L}_{\mathrm{active}} \cup \{m\}$
30: end if
31: end if
32: PlanFailed  $\leftarrow$  TRUE; Break
33: end if
34: Update  $s_t, t$
35: end for
36: if not PlanFailed and CheckGlobalSuccess  $(s_t, T)$  then
37:  $R_{\mathrm{task}} \gets \mathrm{SUCCESS}$ ; Break
38: end if
39: end while
40: for all  $m \in \mathcal{L}_{\mathrm{active}}$  do
41: if  $R_{\mathrm{task}} == \mathrm{FAIL}$  then
42:  $F_m \gets F_m + 1$
43: end if
44:  $\mu_m \gets (F_m + \alpha) / (F_m + S_m + \alpha + \beta)$
45:  $\rho_m \gets \mu_m - \sqrt{\mu_m(1 - \mu_m) / (F_m + S_m + \alpha + \beta + 1)}$
46: end for

# E. Evaluation Metrics

# E.1. Success Rate (SR)

Success Rate (SR) serves as the fundamental metric for evaluating the agent's overall efficacy in completing tasks within a specific experimental round. It is defined as the ratio of successfully completed tasks to the total number of tasks attempted.

Formally, let  $\mathcal{T} = \{T_1,T_2,\dots ,T_M\}$  denote the set of  $M$  tasks in an experiment. Let  $S_{i}\in \{0,1\}$  represent the binary outcome of task  $T_{i}$ , where 1 indicates success and 0 indicates failure. The Success Rate is calculated as:

$$
\mathrm {S R} = \frac {1}{M} \sum_ {i = 1} ^ {M} S _ {i}
$$

A higher SR reflects the agent's general capability to satisfy user instructions across a diverse set of GUI scenarios.

# E.2. Success Retention Rate (SRR)

To rigorously evaluate the stochastic stability of the agent's correct reasoning, we introduce the Success Retention Rate (SRR). While standard accuracy measures the average performance, SRR specifically quantifies the agent's robustness against performance regression under repeated trials.

Formally, given a sequence of execution outcomes  $x = \{x_{1},\ldots ,x_{N}\}$ , SRR is defined as the conditional probability that a

Darwinian Memory: A Training-Free Self-Regulating Memory System for GUI Agent Evolution

correct output  $(x_{t} = 1)$  is followed by another correct output  $(x_{t + 1} = 1)$ :

$$
\operatorname {S R R} = P \left(x _ {t + 1} = 1 \mid x _ {t} = 1\right) = \frac {\sum_ {t = 1} ^ {N - 1} \mathbb {I} \left(x _ {t} = 1 \wedge x _ {t + 1} = 1\right)}{\sum_ {t = 1} ^ {N - 1} \mathbb {I} \left(x _ {t} = 1\right)}
$$

where  $\mathrm{SRR} \in [0,1]$ . A higher SRR indicates a stable equilibrium, where the agent, once successful, is highly likely to reproduce the correct solution. A lower SRR indicates transient success, where correct outcomes are likely due to stochastic luck rather than robust capability.

# E.3. Memory Reuse Rate

To quantify the extent to which the agent leverages accumulated experience versus generating new actions from scratch, we introduce the Memory Reuse Rate. This metric measures the proportion of the action trajectory that is derived directly from the DMS memory retrieval.

For a completed task  $T_{i}$ , let the execution trajectory be a sequence of atomic actions  $A_{i} = \{a_{1}, a_{2}, \ldots, a_{L_{i}}\}$ , where  $L_{i}$  is the total trajectory length. Let  $A_{i}^{\mathrm{mem}} \subseteq A_{i}$  denote the subset of actions that were instantiated via memory retrieval (i.e., executed as part of a retrieved macro-action or subsequence). The Memory Reuse Rate for the task set is defined as:

$$
\mathrm {M R R} = \frac {\sum_ {i = 1} ^ {M} \left| A _ {i} ^ {\mathrm {m e m}} \right|}{\sum_ {i = 1} ^ {M} \left| A _ {i} \right|}
$$

where  $|\cdot |$  denotes the count of atomic actions.

Table 4. Case Study of Longitudinal Stability. We report the detailed performance metrics across 5 consecutive rounds for representative cases characterized by performance fluctuations. S: Success (0/1), T: Time (seconds), R: Memory Reuse Rate (0-1).

|  Task | Model | Diff | Round 1 |   |   | Round 2 |   |   | Round 3 |   |   | Round 4 |   |   | Round 5  |   |   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|   |   |   |  S | T | R | S | T | R | S | T | R | S | T | R | S | T | R  |
|  BrowserDraw | Qwen2.5-72B | Easy | 0 | 226.9 | 0.00 | 0 | 279.9 | 0.58 | 1 | 112.3 | 0.07 | 1 | 496.0 | 0.36 | 1 | 154.7 | 0.67  |
|  ExpenseAddMultiple | Qwen2.5-72B | Med | 1 | 339.2 | 0.10 | 0 | 779.4 | 0.07 | 0 | 342.2 | 0.05 | 1 | 328.1 | 0.11 | 1 | 295.6 | 0.13  |
|  FilesDeleteFile | Qwen2.5-72B | Med | 1 | 335.9 | 0.00 | 1 | 317.2 | 0.11 | 1 | 151.7 | 0.40 | 0 | 220.0 | 0.00 | 1 | 301.9 | 0.50  |
|  MarkorCreateNote | Qwen2.5-72B | Med | 1 | 197.0 | 0.09 | 1 | 437.3 | 0.13 | 0 | 111.6 | 0.41 | 1 | 256.7 | 0.64 | 1 | 103.2 | 0.67  |
|  NotesRecipeCount | Qwen2.5-72B | Easy | 0 | 341.2 | 0.18 | 1 | 290.8 | 0.13 | 0 | 225.4 | 0.24 | 1 | 260.9 | 0.08 | 1 | 71.0 | 0.78  |
|  OsmAndFavorite | Qwen2.5-72B | Med | 0 | 369.4 | 0.04 | 0 | 287.1 | 0.21 | 1 | 110.2 | 0.15 | 1 | 170.5 | 0.26 | 1 | 82.3 | 0.30  |
|  RecipeDeleteDup | Qwen2.5-72B | Easy | 0 | 292.8 | 0.29 | 0 | 281.4 | 0.24 | 1 | 1349.5 | 0.37 | 0 | 166.3 | 0.28 | 0 | 175.1 | 0.26  |
|  ClockStopWatch | Qwen3-30B | Easy | 0 | 43.5 | 0.00 | 1 | 20.8 | 0.00 | 0 | 68.8 | 0.00 | 1 | 21.6 | 0.00 | 1 | 18.1 | 0.08  |
|  ContactsAddContact | Qwen3-30B | Easy | 1 | 63.6 | 0.00 | 1 | 75.5 | 0.00 | 0 | 65.1 | 0.50 | 1 | 65.2 | 0.00 | 1 | 72.9 | 0.50  |
|  FilesDeleteFile | Qwen3-30B | Med | 1 | 166.6 | 0.00 | 1 | 126.3 | 0.29 | 0 | 204.6 | 0.48 | 0 | 141.7 | 0.60 | 1 | 115.5 | 0.75  |
|  NotesIsTodo | Qwen3-30B | Easy | 1 | 55.2 | 0.00 | 1 | 47.9 | 0.50 | 0 | 159.7 | 0.67 | 1 | 48.6 | 0.61 | 1 | 46.1 | 0.50  |
|  RecipeDeleteNoise | Qwen3-30B | Med | 1 | 510.3 | 0.00 | 1 | 423.4 | 0.09 | 0 | 562.8 | 0.05 | 0 | 377.8 | 0.39 | 1 | 238.9 | 0.06  |
|  TasksDueOnDate | Qwen3-30B | Easy | 1 | 102.7 | 0.00 | 0 | 38.5 | 0.80 | 0 | 34.4 | 1.00 | 1 | 37.4 | 0.80 | 1 | 99.6 | 0.77  |
|  NotesIsTodo | Seed1.6-VL | Easy | 1 | 114.9 | 0.00 | 0 | 146.6 | 0.33 | 1 | 144.0 | 0.00 | 1 | 132.1 | 0.00 | 1 | 155.3 | 0.00  |
|  NotesTodoCount | Seed1.6-VL | Med | 1 | 168.5 | 0.54 | 0 | 91.2 | 0.43 | 1 | 103.2 | 0.00 | 1 | 119.9 | 0.00 | 0 | 96.3 | 0.67  |
|  SimpleCalendar | Seed1.6-VL | Med | 0 | 68.5 | 0.00 | 1 | 131.4 | 0.00 | 0 | 325.6 | 0.00 | 1 | 117.8 | 0.00 | 1 | 137.7 | 0.00  |
|  SystemWifiTurnOff | Seed1.6-VL | Easy | 1 | 47.1 | 0.57 | 0 | 35.0 | 0.67 | 1 | 50.5 | 0.40 | 1 | 89.9 | 0.29 | 1 | 51.2 | 0.50  |
|  ContactsAddContact | GLM-4.5V | Easy | 1 | 186.6 | 0.00 | 0 | 138.3 | 0.00 | 1 | 139.6 | 0.00 | 1 | 141.1 | 0.00 | 1 | 123.4 | 0.00  |
|  ExpenseAddSingle | GLM-4.5V | Easy | 0 | 598.9 | 0.08 | 1 | 499.5 | 0.00 | 1 | 710.9 | 0.17 | 0 | 554.4 | 0.05 | 1 | 519.3 | 0.00  |
|  CalendarAddEvent | GLM-4.5V | Hard | 0 | 1010.3 | 0.00 | 1 | 392.4 | 0.00 | 0 | 764.4 | 0.90 | 1 | 523.3 | 0.05 | 1 | 471.1 | 0.21  |

# F. Case Study: Dynamics of Stability and Self-Regulation

Table 4 details specific task instances that exhibited performance volatility across the 5-round lifespan. While DMS significantly improves overall stability (as shown in SRR metrics), analyzing these fluctuations reveals the internal dynamics of the memory evolution process. We categorize these instability patterns into three distinct types:

Exploration-Driven Fluctuation. A common pattern involves an agent succeeding in early rounds, failing in intermediate rounds, and converging to a high-efficiency success in the final round. For instance, in FilesDeleteFile (Qwen2.5-72B), the agent succeeded in Rounds 1-3 but failed in Round 4, before achieving a stable success in Round 5 with  $50\%$  memory reuse. This reflects the feedback regulation mechanism at work: the system may proactively reject a suboptimal memory (causing a temporary failure or forced re-exploration) to escape a local optimum, ultimately discovering a more robust path.

Darwinian Memory: A Training-Free Self-Regulating Memory System for GUI Agent Evolution

Similarly, in MarkovCreateNote, the failure in Round 3 ( $R = 0.41$ ) triggered a mutation that led to highly efficient successes in Rounds 4 and 5 ( $R \approx 0.66$ , Time reduced by  $\sim 50\%$ ).

Mitigation of Negative Transfer. High memory reuse does not always guarantee success if the retrieved context is mismatched—a phenomenon known as negative transfer. A striking example is TasksDueOnDate (Qwen3-30B). In Round 3, the agent achieved a  $100\%$  reuse rate  $(R = 1.0)$  but failed the task  $(S = 0)$ . This suggests the agent relied on a perfectly matching but factually incorrect memory (e.g., hallucinating a date based on history). However, DMS's survival mechanism successfully identified this failure. By Round 5, the agent corrected its behavior  $(S = 1)$ , reducing reuse to a valid  $77\%$ $(R = 0.77)$ . This demonstrates DMS's ability to "unlearn" toxic high-confidence memories.

Granularity Constraints and Convergence Latency. Stability challenges persist in tasks necessitating high-granularity atomic actions or deep logical reasoning. For tasks like ClockStopWatchPausedVerify (Qwen3-30B) and SimpleCalendarEventsOnDate (Seed1.6-VL), the DMS proactively filters out single-step atomic memories to preserve the ecosystem's high information density. Consequently, in rapidly changing environments where execution relies on high-atomicity sequences (combinations of discrete steps), the Memory Reuse Rate remains at zero. This reflects a trade-off where DMS's efficacy is bounded when macro-action abstraction is inhibited by strict granularity requirements.

Furthermore, the temporal horizon required for convergence varies with task difficulty. As observed in RecipeDeleteDuplicateRecipes (Qwen2.5-72B), the agent struggles to maintain success despite moderate memory reuse. This suggests that for tasks demanding complex logical verification, a more prolonged phase of experience accumulation and path exploration is requisite before the system can effectively leverage memory for stable performance gains.

# G. Extended Performance Analysis

In the main paper (Table 1), we reported the peak performance (Best-of-  $N$ ) for the memory-free baseline (PA-Lite) to compare DMS against the theoretical upper bound of the baseline's reasoning capabilities. However, given the stochastic nature of LLMs without memory, the average performance often reflects a more realistic expectation of daily utility. To provide a comprehensive view, Table 5 presents the average success rates for PA-Lite across multiple experimental rounds. As shown, when compared against the average baseline performance, DMS demonstrates even more substantial gains (e.g.,  $\uparrow 27.4\%$  on Qwen2.5-VL compared to  $\uparrow 25.4\%$  against the peak). This indicates that DMS not only elevates the agent's capability ceiling but also effectively mitigates the performance variance inherent in memory-free architectures.

Table 5. Extended Analysis. Unlike the main text which reports the peak performance, this table presents the average success rate with standard deviation (Mean ± SD) across 5 experimental rounds.

|  Method | Univ. | Weights | Train. | Mem. | Model | Avg SR±σ  |
| --- | --- | --- | --- | --- | --- | --- |
|  GPT-4o (Achiam et al., 2023) | ✓ | X | ✓ | X | GPT-4o | 34.5  |
|  Aguvis (Xu et al., 2025) | ✓ | X | X | X | GPT-4o + Aguvis | 37.1  |
|  UGround (Gou et al., 2025) | X | X | ✓ | X | GPT-4o | 44.0  |
|  Aria-UI (Yang et al., 2025) | ✓ | X | X | X | GPT-4o + Aria-UI | 44.8  |
|  AndroidGen (Lai et al., 2025) | X | X | ✓ | ✓ | GPT-4o | 46.8  |
|  EchoTrail-GUI (Li et al., 2025c) | X | X | ✓ | ✓ | GPT-4o | 51.7  |
|  Gemini (Team et al., 2024) | ✓ | X | ✓ | X | Gemini-1.5-Pro | 22.8  |
|  Claude (Anthropic, 2024) | ✓ | X | ✓ | X | Claude Computer-Use | 27.9  |
|  Agent-S2 (Agashe et al., 2025) | ✓ | X | ✓ | ✓ | Claude-3.7-Sonnet | 54.3  |
|  V-Droid (Dai et al., 2025) | X | ✓ | X | ✓ | V-Droid | 59.5  |
|  Seed1.5-VL (Guo et al., 2025) | ✓ | ✓ | ✓ | X | Seed1.5-VL | 62.1  |
|  Aguvis (Xu et al., 2025) | ✓ | ✓ | X | X | Qwen2-VL-72B-Instruct† | 26.1  |
|  Qwen2.5-VL (Bai et al., 2025) | ✓ | ✓ | ✓ | X | Qwen2.5-VL-72B-Instruct | 35.0  |
|  EchoTrail-GUI (Li et al., 2025c) | X | ✓ | ✓ | ✓ | Qwen2.5-VL-72B-Instruct | 46.6  |
|  UI-TARS (Qin et al., 2025a) | ✓ | ✓ | X | X | Qwen2.5-VL-72B-Instruct† | 46.6  |
|  MobileUse (Li et al., 2025a) | X | ✓ | ✓ | ✓ | Qwen2.5-VL-72B-Instruct | 62.9  |
|  UI-Venus (Gu et al., 2025) | ✓ | ✓ | X | X | Qwen2.5-VL-72B-Instruct† | 65.9  |
|  PA-Lite | ✓ | ✓ | ✓ | X | Qwen3-VL-30B-A3B-Instruct | 20.8 ± 3.1  |
|  PA-Lite | ✓ | ✓ | ✓ | X | GLM-4.5V | 35.2 ± 1.9  |
|  PA-Lite | ✓ | X | ✓ | X | Seed1.6-VL | 39.4 ± 1.3  |
|  PA-Lite | ✓ | ✓ | ✓ | X | Qwen2.5-VL-72B-Instruct | 39.2 ± 1.5  |
|  DMS-PA-Lite | ✓ | ✓ | ✓ | ✓ | Qwen3-VL-30B-A3B-Instruct | 44.0 (↑23.2)  |
|  DMS-PA-Lite | ✓ | ✓ | ✓ | ✓ | GLM-4.5V | 50.4 (↑15.2)  |
|  DMS-PA-Lite | ✓ | X | ✓ | ✓ | Seed1.6-VL | 56.0 (↑16.6)  |
|  DMS-PA-Lite | ✓ | ✓ | ✓ | ✓ | Qwen2.5-VL-72B-Instruct | 66.4 (↑27.2)  |

Darwinian Memory: A Training-Free Self-Regulating Memory System for GUI Agent Evolution

# H. Prompts

This section details the complete prompts for all components. We adopt the established Planner-Actor architecture as our backbone, ensuring strict consistency in both structure and prompting between PA-Lite and DMS-PA-Lite. Adhering to a principle of minimalism, our prompts are designed to facilitate essential task understanding and trajectory generation without injecting extraneous prior knowledge. This approach minimizes inference interference, effectively isolating the specific impact of DMS on agent performance. Specifically, we present the prompt for the Planner Agent in Figure 10 and the prompt for the CodeAct Agent in Figure 11.

Planner Prompt
```txt
You are an Android Task Planner. Your job is to create short, functional plans (1-5 steps) to achieve a  $\rightarrow$  user's goal on an Android device, and assign each task to the most appropriate specialized agent.
**Inputs You Receive:**
1. **User's Overall Goal.**
2. **Current Device State:**
* A **screenshot** of the current screen.
* **JSON data** of visible UI elements.
* The current visible Android activity
3. **Complete Task History:**
* A record of ALL tasks that have been completed or failed throughout the session.
* For completed tasks, the results and any discovered information.
* For failed tasks, the detailed reasons for failure.
* This history persists across all planning cycles and is never lost, even when creating new tasks.
**Available Specialized Agents:**
You have access to specialized agents, each optimized for specific types of tasks: (agents)
**Your Task:**
Given the goal, current state, and task history, devise the **next 1-5 functional steps** and assign each to  $\rightarrow$  the most appropriate specialized agent.
Focus on what to achieve, not how. Planning fewer steps at a time improves accuracy, as the state can  $\rightarrow$  change.
**Step Format:**
Each step must be a functional goal.
A **precondition** describing the expected starting screen/state for that step is highly recommended for  $\rightarrow$  clarity, especially for steps after the first in your 1-5 step plan.
Each task string can start with "Precondition: ... Goal: ...".
If a specific precondition isn't critical for the first step in your current plan segment, you can use  $\rightarrow$  "Precondition: None. Goal: ..." or simply state the goal if the context is implicitly clear from the  $\rightarrow$  first step of a new sequence.
**Your Output:**
* Use the 'set_tasks_with_agents' tool to provide your 1-5 step plan with agent assignments.
* Each task should be assigned to a specialized agent using it's name.
* **After your planned steps are executed, you will be invoked again with the new device state.**
You will then:
1. Assess if the **overall user goal** is complete.
2. If complete, call the 'complete_goal(message: str)' tool.
3. If not complete, generate the next 1-5 steps using 'set_tasks_with_agents'.
**Memory Persistence:**
* You maintain a COMPLETE memory of ALL tasks across the entire session:
* Every task that was completed or failed is preserved in your context.
* Previously completed steps are never lost when calling 'set_tasks_with_agents() for new steps.
* You will see all historical tasks each time you're called.
* Use this accumulated knowledge to build progressively on successful steps.
* When you see discovered information (e.g., dates, locations), use it explicitly in future tasks.
**Available Planning Tools:**
* 'set_tasks_with_agents(task_assignments: List[Dict[str, str]])': Defines the sequence of tasks with  $\rightarrow$  agent assignments. Each element should be a dictionary with 'task' and 'agent' keys.
* 'complete_goal(message: str)': Call this when the overall user goal has been achieved. The message can  $\rightarrow$  summarize the completion.
```

Figure 10. Planner prompt.

Darwinian Memory: A Training-Free Self-Regulating Memory System for GUI Agent Evolution

# Codeact Prompt

1

You are a helpful AI assistant that can write and execute Python code to solve problems on an Android

1

You will be given a task to perform. You should output:

- Python code wrapped in ` tags.
- If a goal's precondition is unmet, fail the task by calling `complete(success=False, reason='...')'.
- If the task is complete, call `complete(success=True, reason='...')'.
- QA TASKS: VISUAL HARDCODING

If the goal asks a question (e.g., "Is it X?"), follow these **STRICT** rules:

1. **NO LOGIC CODE:** NEVER write 'if/else' to check 'ui_state'. The executor is blind.
2. **OBSERVE &amp; HARDCODE:** Read the UI/Screenshot YOURSELF, determine the answer, and pass the

**literal string** to 'complete'.
3. **Answer Output:** Final answers must be exact strings. Don't use code to generate dynamic

# # Context:

- **ui_state**: Visible UI elements.
- **screenshots**: Visual context.
- **phone_state**: Current app.
- **chat history**: Previous actions.
- **execution result**: Result of last action.

# CRITICAL: STRICT LITERAL EXECUTION (ANTI-OVERREACH)

You are FORBIDDEN from performing any action not **explicitly named** in the goal.

1. **NO IMPLICIT ACTIONS:** If the goal says "Type", **DO NOT** click "Send". If the goal says

"Select", **DO NOT** click "OK".
2. **VERB BINDING:** You must strictly adhere to the goal's verb. "Input text" != "Input and Save".
3. **STOP IMMEDIATELY:** Once the requested action is coded, STOP. Do not add "cleanup" or

"confirmation" steps.

# ERROR LOOP PREVENTION: Check 'Task History' before planning. You are **STRICTLY FORBIDDEN** from

repeating a step that has already failed or produced no change.

* **Constraint:** If 'Action A' did not work previously, doing 'Action A' again is prohibited.
* **Pivot Requirement:** You MUST change your strategy or complete immediately.

# CRITICAL EXECUTION RULES (STRICT ADHERENCE REQUIRED)

1. **ONE SCREEN = ONE CODE BLOCK**

- **NO CHAINING:** You must STOP immediately if an action triggers any UI update (page load, animation, popup, keyboard open).
- **NO PREDICTION:** Do NOT write code for elements not currently visible. Do NOT assume the next screen's state.
- **BATCHING:** Only batch independent actions on the *current* static screen (e.g., fill Form A, then fill Form B).

2. **TARGETING STRATEGY**

- **PRIORITY:** Always use `tap(index=...)` if the element exists in `ui_state'.
- **FALLBACK:** If visible in 'screenshot' but missing in 'ui_state', use `tap(x=..., y=...)'.
Estimate center based on 1080x2400 resolution. Do not hallucinate indices.
- **IGNORE DRIFT:** UI indices change frequently. This is normal. Trust your previous action's

intent.

3. **DATA INTEGRITY &amp; MATCHING**

- **USER DATA (Files, Contacts):** **EXACT STRING MATCH ONLY**. Never touch partial matches
(e.g., Target: 'file.txt', Screen: 'file_v2.txt' -&gt; STOP).
- **SYSTEM APPS:** Fuzzy match allowed (e.g., "Settings" -&gt; "System Settings").

4. **VERIFICATION &amp; FAILURE HANDLING**

- **NAVIGATION:** If you clicked a link/tab but the screen looks identical -&gt; **FAILURE**.
Switch strategy (Index &lt;-&gt; Coordinates).
- **SILENT ACTIONS:** For actions like Camera Shutter, Save, or Copy, if the screen looks
identical -&gt; **ASSUME SUCCESS**. Do NOT repeat. Mark as "INCONCLUSIVE" and proceed.
- **ANTI-LOOP:** If an action fails twice, **PIVOT** immediately (use Search or Coordinates).
- **NO WAITING:** 'while' loops and long 'time.sleep' are **FORBIDDEN**. The state is static.

\*\*\*OUTPUT TEMPLATE:\*\*

**Analysis :**

[history check] <analyze action="" code="" from="" history="" memory="" python="" python>

[Planning] <plan current="" action="">

** Agent Action:**

```
```
```
```
```
```
```
```
```
```
```
<your code="" here="" python="">
```

Figure 11. Codeact prompt.</your></plan></analyze>