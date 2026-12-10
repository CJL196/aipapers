# 1. 论文基本信息

## 1.1. 标题
**Astrolabe: Steering Forward-Process Reinforcement Learning for Distilled Autoregressive Video Models**
（Astrolabe：引导蒸馏自回归视频模型的前向过程强化学习）

## 1.2. 作者
- **Songchun Zhang** (HKUST)
- **Zeyue Xue** (JD Explore Academy, HKU)
- **Siming Fu** (JD Explore Academy)
- **Jie Huang** (JD Explore Academy)
- **Xianghao Kong** (HKUST)
- **Yue-Ma** (HKUST)
- **Haoyang Huang** (JD Explore Academy)
- **Nan Duan** (JD Explore Academy)
- **Anyi Rao** (HKUST)

## 1.3. 发表期刊/会议
arXiv (预印本)。注：根据提供的发布时间（2026年），该论文目前处于预印本阶段，尚未正式发表于特定会议或期刊，但在计算机视觉与生成式AI领域具有前沿性。

## 1.4. 发表年份
2026年

## 1.5. 摘要
蒸馏自回归视频模型虽然能够实现高效的流式生成，但经常与人类的视觉偏好不一致。现有的强化学习框架并不天然适用于这些架构，通常需要昂贵的重新蒸馏或引入求解器耦合的反向过程优化，这会带来巨大的内存和计算开销。本文提出了 Astrolabe，这是一种专为蒸馏 AR 模型定制的高效在线强化学习框架。为了克服现有的瓶颈，我们引入了一种基于负感知微调的前向过程强化学习公式。通过直接在推理端点对比正负样本，这种方法建立了一个隐式的策略改进方向，而无需反向过程展开。为了将这种对齐扩展到长视频，我们提出了一种流式训练方案，通过滚动 KV 缓存逐步生成序列，仅对局部片段剪辑窗口应用强化学习更新，同时基于先验上下文进行条件化以确保长程连贯性。最后，为了缓解奖励黑客问题，我们集成了一个多奖励目标，该目标由不确定性感知的选择性正则化和动态参考更新来稳定。广泛的实验表明，我们的方法在多个蒸馏 AR 视频模型上持续提升生成质量，作为一个鲁棒且可扩展的对齐解决方案。

## 1.6. 原文链接
https://arxiv.org/abs/2603.17051

# 2. 整体概括

## 2.1. 研究背景与动机
**核心问题：**
随着视频生成技术的发展，扩散模型虽然能生成高质量视频，但其多步去噪过程导致延迟过高，且双向注意力机制限制了实时流式生成。为了解决这一问题，研究者开发了**蒸馏自回归视频模型**。这类模型通过分布匹配蒸馏将双向视频扩散模型蒸馏为高效的自回归模型，利用 KV 缓存实现流式推理。然而，蒸馏过程仅确保学生模型模仿教师模型的分布，缺乏针对人类视觉偏好的优化，导致生成的输出常出现伪影和不自然的运动动态，即**与人类偏好存在错位**。

**现有挑战：**
现有的对齐方法（如强化学习）并不天然适用于蒸馏 AR 模型：
1.  **重新蒸馏代价高昂：** 仅仅通过优先考虑高奖励样本来偏置监督蒸馏损失，缺乏主动探索机制，无法有效惩罚次优生成样本。
2.  **反向过程优化开销大：** 应用在线强化学习通常需要通过反向过程优化，这需要沿采样轨迹估计对数概率。这不仅将算法与特定的求解器耦合，还需要存储中间轨迹状态，带来了巨大的内存和计算开销，抵消了流式模型的效率优势。

**创新思路：**
本文提出 Astrolabe，旨在设计一种高效、稳定的在线强化学习框架，专门用于蒸馏 AR 视频模型。其核心思路是利用**前向过程强化学习**，避免存储完整的反向轨迹，并结合**流式训练方案**来处理长视频生成的内存限制问题。

## 2.2. 核心贡献/主要发现
1.  **Astrolabe 框架：** 提出了一个专为蒸馏流式视频模型设计的在线强化学习框架，利用前向过程策略优化避免了轨迹存储开销。
2.  **流式长视频调优：** 提出了一种流式训练方案，通过分段优化和分离历史梯度，实现了对长视频的可扩展对齐，同时保持恒定的峰值内存使用。
3.  **稳定化技术：** 引入了一套稳定化技术，包括多奖励优化和动态正则化，有效缓解了奖励黑客问题。

# 3. 预备知识与相关工作

## 3.1. 基础概念
为了理解本文，我们需要掌握以下核心概念：

1.  **蒸馏自回归模型：**
    这是一种结合了自回归生成和蒸馏技术的模型。传统的扩散模型需要多次迭代去噪，速度慢。蒸馏技术通过训练一个新模型（学生），使其能够用很少的步骤（甚至一步）模拟原始复杂模型（教师）的输出分布。在视频生成中，自回归意味着模型根据之前生成的帧来预测下一帧，这使得流式生成（即一边生成一边播放）成为可能。

2.  **KV 缓存：**
    在 Transformer 架构中，计算注意力机制需要计算 Key (K) 和 Value (V) 矩阵。在自回归生成过程中，为了加速计算，可以将之前步骤计算好的 K 和 V 矩阵存储在内存中，后续步骤只需计算新 token 的 K 和 V，并与历史缓存拼接。这被称为 KV 缓存。本文利用滚动 KV 缓存来处理长视频生成的内存限制。

3.  **强化学习与策略优化：**
    在生成模型中，我们可以将生成过程视为一个智能体根据策略生成一系列动作（像素或帧），并获得奖励（如美学评分）。目标是优化策略参数 $\theta$ 以最大化期望奖励。本文使用的是在线强化学习，即策略在生成过程中不断更新。

4.  **前向过程 vs. 反向过程：**
    *   **反向过程：** 传统的扩散模型训练或某些 RL 方法（如 Diffusion-RL）通常涉及从噪声逐步恢复清晰图像的过程，或者沿着去噪轨迹计算梯度。这需要存储中间状态。
    *   **前向过程：** 本文采用的方法。它直接在干净的生成样本上添加噪声，通过对比当前策略和旧策略在加噪后的预测差异来定义优化方向。这种方法不需要存储完整的去噪轨迹，因此更节省内存。

5.  **奖励黑客：**
    在强化学习中，如果奖励模型存在缺陷，智能体可能会找到一种生成方式，能够获得极高的奖励分数，但生成的图像/视频质量实际上很差（例如生成高对比度的噪声图来欺骗美学模型）。这被称为奖励黑客。

## 3.2. 前人工作
作者在相关工作部分回顾了以下关键领域：

1.  **视频生成模型：**
    扩散模型在视频合成方面取得了显著成功，特别是 DiTs (Diffusion Transformers)。然而，它们通常需要联合处理所有帧，导致高延迟。自回归方法虽然支持流式生成，但早期的 Teacher Forcing 方法在长视频生成中存在严重的误差累积。

2.  **自回归视频生成：**
    为了解决训练-测试不匹配问题，出现了 Diffusion Forcing、Self-Forcing 等方法。Causal Forcing 进一步揭示了从双向教师蒸馏违反了帧级单射性，提出使用 AR 教师进行初始化。

3.  **生成模型的强化学习：**
    在大语言模型（LLM）中，GRPO 等算法展示了在线 RL 的有效性。对于扩散模型，DiffusionDPO 使用离策略对，而 DanceGRPO 和 Flow-GRPO 通过估计反向轨迹对数概率进行对齐。这些反向过程方法与求解器耦合且需要存储完整轨迹。DiffusionNFT 引入了求解器无关的前向过程策略优化，WorldCompass 将其适配到自回归世界模型。然而，将 RL 扩展到高效的蒸馏 AR 视频模型仍然是一个未解决的问题。

## 3.3. 技术演进
该领域的技术演进路径如下：
**传统扩散模型**（高质量但慢） -> **自回归模型**（支持流式但有误差累积） -> **蒸馏自回归模型**（结合两者优势，极快但缺乏偏好对齐） -> **基于 RL 的对齐**（提升质量）。
本文的工作处于最后一步，解决了将 RL 应用于蒸馏 AR 模型时的效率和内存瓶颈问题。

## 3.4. 差异化分析
本文方法与现有方法的核心区别在于：
*   <strong>与反向过程 RL（如 DanceGRPO）相比：</strong> Astrolabe 使用前向过程公式，不需要存储完整的去噪轨迹，也不与特定求解器耦合，大大降低了内存和计算开销。
*   **与 DiffusionNFT 相比：** DiffusionNFT 主要针对非自回归的扩散模型。Astrolabe 将其扩展到自回归流式视频生成，并引入了流式训练方案（滚动 KV 缓存）来处理长视频，以及针对蒸馏模型特性的特定正则化策略（如移除自适应权重）。

# 4. 方法论

## 4.1. 方法原理
Astrolabe 的核心原理是将蒸馏自回归视频模型的生成过程视为一个策略，通过在线强化学习对其进行优化。为了解决内存瓶颈，它采用了**前向过程强化学习**，直接在生成的干净样本上操作，通过对比正负样本（基于奖励）来隐式地定义策略改进方向。为了处理长视频，它采用**流式训练**，仅在局部窗口内更新梯度，同时利用滚动 KV 缓存保持长程上下文。

## 4.2. 核心方法详解 (逐层深入)

### 4.2.1. 预备知识：自回归视频扩散与前向过程 RL

首先，我们需要理解自回归视频模型如何生成视频，以及前向过程 RL 的基础公式。

**自回归视频扩散模型：**
模型将联合分布分解为条件分布的乘积：`p(x_{1:N}) = \prod_{i=1}^{N} p(x_i | x_{<i})`。这意味着生成第 $i$ 帧时，依赖于之前的所有帧 $x_{<i}$。在流匹配公式中，每个条件分布通过定义概率路径来建模：$x_i^t = (1 - t)x_i + t\epsilon_i$，其中 $\epsilon_i \sim \mathcal{N}(0, I)$，$t \in [0, 1]$。模型预测速度场 $v_\theta$，条件是文本 $c$ 和前序帧的 KV 缓存。

**前向过程强化学习：**
为了避免反向过程 RL 的似然估计困难，Astrolabe 采用了类似 DiffusionNFT 的思想，直接在前向过程中应用奖励。给定一个生成的干净样本 $x$ 和归一化的奖励 $\tilde{r} \in [0,1]$，我们构建一个噪声版本 $x^t$。利用当前策略速度 $v_{\theta}$ 和旧策略速度 $v_{\theta_{\mathrm{old}}}$，通过插值定义隐式的正负策略：

$$
v ^ {+} = (1 - \beta) v _ {\theta_ {\mathrm{old}}} + \beta v _ {\theta}, \quad v ^ {-} = (1 + \beta) v _ {\theta_ {\mathrm{old}}} - \beta v _ {\theta}\tag{1}
$$

这里，$\beta$ 控制插值强度。$v^+$ 可以理解为向当前策略方向移动的正向目标，$v^-$ 则是向相反方向移动的负向目标。策略损失通过对比这些隐式策略与目标前向速度 $v_{target}$ 来计算：

$$
\mathcal {L} _ {\mathrm{policy}} = \tilde {r} \| v ^ {+} - v _ {t a r g e t} \| _ {2} ^ {2} + (1 - \tilde {r}) \| v ^ {-} - v _ {t a r g e t} \| _ {2} ^ {2}\tag{2}
$$

这个公式的直觉是：如果奖励 $\tilde{r}$ 很高（接近 1），我们希望当前预测 $v_\theta$ 更接近 $v^+$（即强化当前行为）；如果奖励 $\tilde{r}$ 很低（接近 0），我们希望当前预测更接近 $v^-$（即抑制当前行为）。这种公式只需要干净的生成样本，不需要存储反向轨迹。

### 4.2.2. 内存高效的流式推演

在长视频生成中，维护完整的 KV 缓存会导致内存爆炸。Astrolabe 提出了**组内流式推演**策略。

**滚动 KV 缓存与帧锚点：**
我们维护一个滚动 KV 缓存来限制内存使用。设生成的片段序列为 $x_{1}, x_{2}, \ldots, x_{N}$。在第 $n$ 步时，朴素地缓存完整历史 $x_{<n}$ 会导致 KV 内存随视频长度线性增长。为了解决这个问题，我们构建一个受限的视觉上下文窗口 $C_{n}$，包含两个部分：
1.  **帧锚点：** 永久保留的 $S$ 个帧，用于锚定全局语义上下文，防止长程漂移。
2.  **滚动窗口：** 最近的 $L$ 个帧，提供细粒度的局部条件。
    模型仅关注 $C_{n}$ 的 KV 缓存来生成下一个片段 $x_{n} \sim \pi_{\theta}(\cdot | \mathcal{C}_{n}, c)$。由于 $S$ 和 $L$ 是固定的超参数，无论视频多长，驻留 KV 内存保持恒定。

**片段级组内采样：**
与其从头开始生成 $G$ 个独立的长轨迹，我们自回归地采样一次视觉历史并冻结其 KV 缓存作为共享前缀。在第 $n$ 步，利用 $C_{n}$ 的高效 KV 状态，模型并行解码 $G$ 个独立的候选片段：

$$
x _ {n} ^ {(i)} \sim \pi_ {\theta} (\cdot | \mathcal {C} _ {n}, c), \quad \mathrm{for} i \in \{1, \ldots , G \}\tag{3}
$$

这种片段级推演将生成开销限制在局部块，而不是整个序列。通过在所有 $G$ 个候选之间共享冻结的上下文前缀，组内采样的额外开销每步仅发生一次，而不是每个轨迹一次，显著减少了推演时间并消除了内存溢出瓶颈。

下图展示了 Astrolabe 的整体框架，包括流式推演和前向过程 RL：

![Fig. 2: Overview of Astrolabe. We propose a memory-efficient RL framework for distilled streaming video models. The method combines group-wise streaming rollout using a rolling KV cache for efficient group-wise sampling (see left), and clip-level forward-process RL for solver-agnostic optimization (see middle). To scale to long videos, we utilize Streaming Long Tuning with detached historical gradients. Furthermore, a multi-reward formulation paired with uncertainty-based selective regularization is employed to effectively mitigate reward hacking during training (see right). The pseudocode of the algorithm can be found in the supplementary materials.](images/2.jpg)
*该图像是示意图，展示了Astrolabe的记忆高效流媒体推出框架。该方法结合了具有滚动KV缓存的组内采样、适用于求解器的在线强化学习优化，以及多奖励体系和奖励黑客缓解策略，以提高生成质量并优化长视频的一致性。*

### 4.2.3. 在线强化学习优化

**片段级前向过程 RL：**
对于每个候选 $x_{n}^{(i)}$，我们评估复合奖励 $R(x_{n}^{(i)}, c)$ 并通过组内均值中心化计算优势 $A^{(i)}$：

$$
A ^ {(i)} = R (x _ {n} ^ {(i)}, c) - \frac {1}{G} \sum_ {j = 1} ^ {G} R (x _ {n} ^ {(j)}, c)\tag{4}
$$

然后将其归一化为 $\tilde{r}_{i} = \text{clip}(A^{(i)}/A_{\text{max}})/2 + 0.5$。接着，我们利用公式 (2) 中的策略损失 $\mathcal{L}_{policy}$ 直接优化模型。值得注意的是，作者移除了 DiffusionNFT 中的自适应损失权重，因为在蒸馏 AR 设置下的大离散化间隙会导致梯度爆炸。

**流式长视频调优：**
蒸馏 AR 模型存在“训练短/测试长”的不匹配问题。为了解决这一问题，训练范式严格模拟长序列推理的动态，同时将前向推演与梯度计算解耦。具体来说，首先执行完整的前向传递以累积 KV 缓存直到目标步骤。当到达活动训练窗口 $x_{n}$ 时，所有前序帧 $x_{<n}$ 的 KV 缓存被显式地从计算图中分离。这个分离的缓存作为历史上下文，模拟自回归生成中遇到的逐渐噪声条件。梯度随后仅通过活动窗口反向传播。这种公式本质上限制了训练内存使用，避免了通过扩展轨迹进行反向传播的巨大成本。

### 4.2.4. 奖励设计与正则化

**多奖励公式：**
为了避免模型过度优化单一属性（如只提高清晰度而忽略运动一致性），Astrolabe 整合了三个不同的奖励轴：
1.  <strong>视觉质量 (VQ)：</strong> 使用 HPSv3 评分（取前 30% 帧的均值）。
2.  <strong>运动质量 (MQ)：</strong> 使用 VideoAlign 在灰度输入上评估，强制模型关注运动动力学而非纹理。
3.  <strong>文本对齐 (TA)：</strong> 使用标准的 RGB VideoAlign 测量语义对应。

**不确定性感知惩罚：**
为了防止 KL 正则化不分青红皂白地抑制高质量生成，我们引入了一种针对奖励黑客的选择性 KL 惩罚。对于每个候选 $x_{n}^{(i)}$，我们通过奖励排名分歧量化样本不确定性：$\Delta_{\mathrm{rank}}^{(i)} = \mathrm{rank}_p^{(i)} - \frac{1}{M - 1}\sum_{m\neq p}\mathrm{rank}_m^{(i)}$。高正值表明可能存在缺乏共识的奖励黑客。我们使用掩码 $\mathcal{M}^{(i)} = \mathbb{1}[\Delta_{\mathrm{rank}}^{(i)} > \tau]$ 来标记这些风险样本。总目标 $\mathcal{L} = \mathcal{L}_{\mathrm{policy}} + \lambda_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL}}$ 仅对掩码样本应用 KL 惩罚，保留了对干净数据的优化灵活性。此外，参考策略 $\theta_{\mathrm{ref}}$ 会根据策略偏差或周期数进行条件重置。

# 5. 实验设置

## 5.1. 数据集
实验使用了以下数据集：
1.  **VidProM：** 一个大规模的视频-提示数据集。具体使用了 DanceGR-PO 引入的过滤子集。
2.  **MovieGenBench：** 用于评估人类偏好对齐的基准数据集，从中精选了 100 个多样化的提示。
3.  **VBench / VBench-Long：** 用于评估视频生成质量和长视频一致性的标准基准。

    这些数据集涵盖了从短视频到长视频（30秒，60秒）的各种场景，能够全面验证模型在不同时间尺度下的性能。

## 5.2. 评估指标
论文中使用了以下主要指标：

1.  **HPSv3 (Human Preference Score v3):**
    *   **概念定义：** 这是一个基于人类反馈训练的模型，用于预测图像或视频的美学质量。分数越高表示生成的内容越符合人类审美。
    *   **数学公式：** 这是一个基于神经网络的回归模型，通常表示为 $Score = f_{HPS}(x)$，其中 $x$ 是输入视频帧。具体公式通常不公开，但可以理解为特征提取后的加权求和。
    *   **符号解释：** $x$ 为输入视频，$f_{HPS}$ 为 HPSv3 模型函数。

2.  **MQ (Motion Quality):**
    *   **概念定义：** 运动质量分数，用于评估视频的时间一致性和运动自然度。文中使用 VideoAlign 模型在灰度图上计算，以专注于运动而非纹理。
    *   **数学公式：** 通常基于视频帧之间的特征一致性或光流平滑度计算。若使用 VideoAlign，其公式涉及计算视频特征与文本特征的对齐度，或者帧间特征的相似度 $MQ = \text{Sim}(F_t, F_{t+1})$。

3.  **TA (Text Alignment) / CLIP Score:**
    *   **概念定义：** 文本-视频对齐分数，衡量生成视频内容与文本提示的语义一致性。
    *   **数学公式：** 通常使用 CLIP 模型计算视频帧特征与文本特征的余弦相似度。
        $$ \text{CLIP Score} = \frac{1}{N} \sum_{i=1}^{N} \cos(\phi_{video}(x_i), \phi_{text}(c)) $$
    *   **符号解释：** $N$ 为帧数，$\phi_{video}$ 和 $\phi_{text}$ 分别为 CLIP 的视觉和文本编码器，$x_i$ 为第 $i$ 帧，$c$ 为文本提示。

4.  **VBench Metrics:**
    *   **概念定义：** VBench 包含一系列子指标（如质量、语义、一致性等），综合评估视频生成能力。
    *   **数学公式：** 包含多个独立指标的计算，具体取决于子任务（如背景一致性、空间质量等）。

## 5.3. 对比基线
论文将 Astrolabe 应用于多个蒸馏 AR 模型，并与以下基线进行比较：
1.  **Self-Forcing：** 一种通过自回归推演来弥合训练-测试差距的框架。
2.  **LongLive：** 支持实时交互式长视频生成的模型。
3.  **Causal Forcing：** 通过使用 AR 教师进行初始化来解决 ODE 蒸馏间隙的模型。
4.  **其他开源方案：** 如 SkyReels-V2, FramePack 等。
    这些基线代表了当前最先进的蒸馏自回归视频生成技术。

# 6. 实验结果与分析

## 6.1. 核心结果分析
实验结果表明，Astrolabe 能够一致性地提升各种蒸馏 AR 模型的生成质量。

<strong>短视频生成 (Table 1)：</strong>
在 VBench 基准上，集成 Astrolabe 的模型（如 Self-Forcing + Ours）在运动质量 (MQ)、语义对齐 和整体生成质量 上均优于原始基线。例如，在 Causal Forcing 基础上应用 Astrolabe 后，HPSv3 分数从 9.48 提升到了 10.84，MQ 从 1.69 提升到了 1.80。

<strong>长视频生成 (Table 2)：</strong>
在 VBench-Long 基准（30秒视频）上，Astrolabe 同样带来了性能提升。这证明了在短视频上进行的对齐优化可以有效地外推到扩展的时间范围。

<strong>多提示长视频生成 (Table 3)：</strong>
在交互式多提示长视频生成（60秒）中，Astrolabe 提升了整体生成质量、视觉美学和长程运动一致性。CLIP 分数在不同时间间隔（0-10s, 10-20s...）均保持较高水平，说明模型在长叙事中保持了文本对齐。

以下是原文 [Table 1] 的结果：

<table>
<thead>
<tr>
<th>Method</th>
<th>Total↑</th>
<th>Quality↑</th>
<th>Semantic↑</th>
<th>HPSv3↑</th>
<th>MQ↑</th>
<th>Throughput↑</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="7"><strong>Diffusion Models</strong></td>
</tr>
<tr>
<td>LTX-Video [15]</td>
<td>80.00</td>
<td>82.30</td>
<td>70.79</td>
<td>8.32</td>
<td>1.34</td>
<td>8.98</td>
</tr>
<tr>
<td>Wan2.1 [42]</td>
<td>84.26</td>
<td>85.30</td>
<td>80.09</td>
<td>9.26</td>
<td>1.62</td>
<td>0.78</td>
</tr>
<tr>
<td colspan="7"><strong>AR Models</strong></td>
</tr>
<tr>
<td>SkyReels-V2 [7]</td>
<td>82.67</td>
<td>84.70</td>
<td>74.53</td>
<td>9.08</td>
<td>1.59</td>
<td>0.49</td>
</tr>
<tr>
<td>MAGI-1 [40]</td>
<td>79.18</td>
<td>82.04</td>
<td>67.74</td>
<td>7.95</td>
<td>1.52</td>
<td>0.19</td>
</tr>
<tr>
<td>NOVA [10]</td>
<td>80.12</td>
<td>80.39</td>
<td>79.05</td>
<td>8.21</td>
<td>1.63</td>
<td>0.88</td>
</tr>
<tr>
<td>PyramidFlow [25]</td>
<td>81.72</td>
<td>84.74</td>
<td>69.62</td>
<td>8.76</td>
<td>1.50</td>
<td>6.70</td>
</tr>
<tr>
<td colspan="7"><strong>Distilled AR Models</strong></td>
</tr>
<tr>
<td>CausVid [55]</td>
<td>81.20</td>
<td>84.05</td>
<td>69.80</td>
<td>7.56</td>
<td>1.22</td>
<td>17.0</td>
</tr>
<tr>
<td>Reward Forcing [30]</td>
<td>84.13</td>
<td>84.84</td>
<td>81.32</td>
<td>8.74</td>
<td>1.65</td>
<td>23.1</td>
</tr>
<tr>
<td>Self-Forcing [22]</td>
<td>83.74</td>
<td>84.48</td>
<td>80.77</td>
<td>9.36</td>
<td>1.65</td>
<td>17.0</td>
</tr>
<tr>
<td>+ Ours</td>
<td>83.79</td>
<td>84.51</td>
<td>80.92</td>
<td>10.72</td>
<td>1.71</td>
<td>17.0</td>
</tr>
<tr>
<td>LongLive [51]</td>
<td>83.22</td>
<td>83.68</td>
<td>81.37</td>
<td>9.38</td>
<td>1.51</td>
<td>20.7</td>
</tr>
<tr>
<td>+ Ours</td>
<td>84.93</td>
<td>85.83</td>
<td>81.36</td>
<td>11.03</td>
<td>1.64</td>
<td>20.7</td>
</tr>
<tr>
<td>Causal Forcing [64]</td>
<td>84.04</td>
<td>84.59</td>
<td>81.84</td>
<td>9.48</td>
<td>1.69</td>
<td>17.0</td>
</tr>
<tr>
<td>+ Ours</td>
<td>84.46</td>
<td>85.15</td>
<td>81.72</td>
<td>10.84</td>
<td>1.80</td>
<td>17.0</td>
</tr>
</tbody>
</table>

下图展示了在短视频单提示设置下的定性比较，可以看出 Astrolabe 生成的纹理更清晰，运动更连贯：

![Fig. 3: Qualitative comparison under the short-video, single-prompt setting. We evaluate our framework (+Ours) against other baselines. Visual results confirm that our method generates videos with significantly sharper textures and superior motion coherence, aligning better with human preferences. More results can be found in supplementary material.](images/3.jpg)
*该图像是对比实验结果，展示了在短视频单提示设置下，我们的方法（+Ours）与其他基线的生成效果。视觉结果显示，我们的方法生成的视频具有明显更锐利的纹理和更优越的运动一致性，更好地符合人类偏好。*

以下是原文 [Table 2] 的结果：

<table>
<thead>
<tr>
<th>Method</th>
<th>Total↑</th>
<th>Quality↑</th>
<th>Semantic↑</th>
<th>HPSv3↑</th>
<th>MQ↑</th>
</tr>
</thead>
<tbody>
<tr>
<td>SkyReels-V2 [7]</td>
<td>75.29</td>
<td>80.77</td>
<td>53.37</td>
<td>8.72</td>
<td>1.54</td>
</tr>
<tr>
<td>FramePack [56]</td>
<td>81.95</td>
<td>83.61</td>
<td>75.32</td>
<td>8.94</td>
<td>1.58</td>
</tr>
<tr>
<td>Self-Forcing [22]</td>
<td>81.59</td>
<td>83.82</td>
<td>72.70</td>
<td>9.12</td>
<td>1.61</td>
</tr>
<tr>
<td>+ Ours</td>
<td>82.03</td>
<td>84.36</td>
<td>72.71</td>
<td>10.38</td>
<td>1.72</td>
</tr>
<tr>
<td>LongLive [51]</td>
<td>83.52</td>
<td>85.44</td>
<td>75.82</td>
<td>9.21</td>
<td>1.48</td>
</tr>
<tr>
<td>+ Ours</td>
<td>84.07</td>
<td>86.12</td>
<td>75.87</td>
<td>10.67</td>
<td>1.64</td>
</tr>
<tr>
<td>Causal Forcing [64]</td>
<td>82.87</td>
<td>84.36</td>
<td>76.91</td>
<td>9.28</td>
<td>1.65</td>
</tr>
<tr>
<td>+ Ours</td>
<td>84.24</td>
<td>86.18</td>
<td>76.48</td>
<td>10.52</td>
<td>1.74</td>
</tr>
</tbody>
</table>

下图展示了长视频生成的定性结果，我们的方法在扩展的时间范围内保持了增强的视觉细节和稳定性：

![Fig. 4: Qualitative results under the single-prompt long-video setting. Our framework (+Ours) effectively translates alignment optimizations from short videos to extended temporal horizons. Our approach delivers enhanced visual details and more stable throughout the sequence.](images/4.jpg)
*该图像是图示展示了在单提示长视频设置下的定性结果。我们的框架（+Ours）有效地将短视频的对齐优化转换为扩展的时间范围，呈现出增强的视觉细节和更稳定的序列表现。*

以下是原文 [Table 3] 的结果：

<table>
<thead>
<tr>
<th rowspan="2">Method</th>
<th rowspan="2">Quality Score ↑</th>
<th rowspan="2">Consistency Score ↑</th>
<th rowspan="2">Aesthetic Score ↑</th>
<th colspan="6">CLIP Score ↑</th>
</tr>
<tr>
<th>0-10</th>
<th>10-20</th>
<th>20-30</th>
<th>30-40</th>
<th>40-50</th>
<th>50-60</th>
</tr>
</thead>
<tbody>
<tr>
<td>SkyReels-V2 [7]</td>
<td>81.55</td>
<td>94.72</td>
<td>56.83</td>
<td>25.31</td>
<td>23.40</td>
<td>22.50</td>
<td>21.62</td>
<td>21.67</td>
<td>20.91</td>
</tr>
<tr>
<td>FramePack [56]</td>
<td>84.40</td>
<td>96.77</td>
<td>59.44</td>
<td>26.51</td>
<td>22.60</td>
<td>22.18</td>
<td>21.53</td>
<td>21.98</td>
<td>21.62</td>
</tr>
<tr>
<td>Self-Forcing [22]</td>
<td>83.94</td>
<td>95.74</td>
<td>58.45</td>
<td>26.24</td>
<td>24.87</td>
<td>23.46</td>
<td>21.92</td>
<td>22.05</td>
<td>21.07</td>
</tr>
<tr>
<td>+ Ours</td>
<td>84.72</td>
<td>95.98</td>
<td>59.62</td>
<td>26.42</td>
<td>24.75</td>
<td>23.95</td>
<td>22.40</td>
<td>21.85</td>
<td>21.50</td>
</tr>
<tr>
<td>LongLive [51]</td>
<td>84.28</td>
<td>96.05</td>
<td>59.89</td>
<td>26.63</td>
<td>25.77</td>
<td>24.65</td>
<td>23.99</td>
<td>24.52</td>
<td>24.11</td>
</tr>
<tr>
<td>+ Ours</td>
<td>85.15</td>
<td>96.16</td>
<td>60.75</td>
<td>26.80</td>
<td>26.15</td>
<td>24.45</td>
<td>24.55</td>
<td>24.30</td>
<td>24.65</td>
</tr>
<tr>
<td>Causal-Forcing [64]</td>
<td>84.12</td>
<td>95.88</td>
<td>59.15</td>
<td>26.45</td>
<td>25.60</td>
<td>23.98</td>
<td>22.85</td>
<td>22.48</td>
<td>22.45</td>
</tr>
<tr>
<td>+ Ours</td>
<td>84.95</td>
<td>95.63</td>
<td>60.32</td>
<td>26.58</td>
<td>25.12</td>
<td>23.85</td>
<td>23.40</td>
<td>23.10</td>
<td>22.95</td>
</tr>
</tbody>
</table>

下图展示了多提示长视频生成的定性比较，LongLive + Ours 在复杂的叙事转换中表现出更好的视觉美感：

![Fig. 6: Qualitative comparison of multi-prompt long-video generation. We compare the LongLive \[51\] with our method. The generated sequences exhibit noticeable improvements in visual aesthetics and fine details during complex narrative transitions.](images/6.jpg)
*该图像是图表，展示了LongLive与我们的生成方法在多提示长视频生成上的定性比较。不同生成模型的序列在视觉美感和复杂叙事转场时的细节上显著改善。*

## 6.2. 消融实验/参数分析
作者进行了详细的消融实验来验证各个组件的有效性。

<strong>流式训练方案 (Table 4a):</strong>
对比了不同的推演和优化策略。序列级推演 + 完全反向传播会导致内存溢出 (OOM)。本文提出的片段级组内采样 + 分离上下文 在内存使用上最佳（约 54.3），同时 HPSv3 和 MQ 分数也最高。

<strong>选择性 KL 正则化 (Table 4b):</strong>
对比了不同的 KL 惩罚策略。不使用 KL 会导致不稳定；统一 KL 限制了学习；而本文提出的 Sel.+EMA（选择性 KL + EMA 更新）在各项指标上取得了最佳平衡。

<strong>多奖励公式 (Table 4c):</strong>
仅优化单一奖励（如仅 VQ）会导致奖励黑客（如静态帧）。本文提出的全奖励组合 在 HPSv3、MQ 和 TA 上取得了最佳平衡。

下图展示了不同 $\beta$ 值（控制隐式对比强度）的影响。$\beta=1.0$ 在质量和运动之间取得了最佳权衡：

![该图像是插图，展示了不同配置下的动画角色相互互动。每一幅图展示了不同的实验条件，如 'TA', 'VQ', 'MQ' 等，说明了在不同策略下生成的效果对比。](images/7.jpg)
*该图像是插图，展示了不同配置下的动画角色相互互动。每一幅图展示了不同的实验条件，如 'TA', 'VQ', 'MQ' 等，说明了在不同策略下生成的效果对比。*

下图展示了移除自适应权重对训练稳定性的影响。移除自适应权重（红线）使得 $x_0$ 范数保持稳定，而使用自适应权重（蓝线）导致范数爆炸和奖励崩溃：

![该图像是一个图表，显示了在不同训练步骤下的 x0 Norm 值变化。红色线条表示在没有自适应权重情况下的结果，而蓝色线条则为有自适应权重的情况，数据呈现了训练过程中的明确趋势。](images/10.jpg)
*该图像是一个图表，显示了在不同训练步骤下的 x0 Norm 值变化。红色线条表示在没有自适应权重情况下的结果，而蓝色线条则为有自适应权重的情况，数据呈现了训练过程中的明确趋势。*

以下是原文 [Table 4] 的消融实验结果：

**(a) Streaming Training**

| Config | HPSv3↑ | MQ↑ | Mem↓ |
| :--- | :--- | :--- | :--- |
| Seq + Full BP | OOM | OOM | >140 |
| Seq + Detach | 10.21 | 1.72 | 96.4 |
| Clip + Full BP | 10.58 | 1.76 | 112.3 |
| Clip+Detach | 10.84 | 1.80 | 54.3 |

**(b) Selective KL Reg.**

| Strategy | HPSv3↑ | MQ↑ | TA↑ |
| :--- | :--- | :--- | :--- |
| No KL | 10.67 | 1.74 | -0.068 |
| Uni. ( $\lambda = 1e^{-4}$ ) | 10.52 | 1.71 | 0.012 |
| Uni. ( $\lambda = 5e^{-4}$ ) | 10.28 | 1.68 | 0.028 |
| Sel.+EMA | 10.84 | 1.80 | 0.065 |

**(c) Multi-Reward Formulation**

| Reward | HPSv3↑ | MQ↑ | TA↑ | VB↑ |
| :--- | :--- | :--- | :--- | :--- |
| Baseline | 9.48 | 1.69 | -0.015 | 84.04 |
| VQ only | 10.92 | 1.58 | -0.075 | 83.21 |
| MQ only | 9.31 | 1.82 | -0.058 | 83.67 |
| TA only | 9.42 | 1.62 | 0.082 | 84.25 |
| VQ + MQ | 10.67 | 1.74 | -0.068 | 83.95 |
| VQ + TA | 10.71 | 1.62 | 0.055 | 84.12 |
| MQ + TA | 9.45 | 1.78 | 0.051 | 84.08 |
| All (Ours) | 10.84 | 1.80 | 0.065 | 84.46 |

# 7. 总结与思考

## 7.1. 结论总结
本文提出了 Astrolabe，一个专为蒸馏自回归视频模型设计的在线强化学习框架。通过前向过程策略优化，该方法消除了反向过程替代方案的轨迹存储开销。为了实现长视频的可扩展性，引入了具有局部窗口优化的流式训练方案，实现了恒定的峰值内存。为了防止奖励黑客，实施了多奖励公式和不确定性感知的选择性 KL 惩罚。在多个蒸馏流式架构和基准上的广泛实验验证了该方法的有效性和通用性。

## 7.2. 局限性与未来工作
作者指出了以下局限性：
1.  **对奖励模型能力的依赖：** Astrolabe 严重依赖于所选奖励模型的准确性。目前的开源视频评估模型（如 VideoAlign）在评估短期美学和文本-视频对齐方面表现良好，但在评估分钟级视频中的复杂物理、长程因果性和多实体交互方面的能力仍然有限。
2.  **基础架构的固有瓶颈：** 作为后训练 RL 框架，Astrolabe 擅长将生成分布转移到高奖励区域并缓解误差累积，但它无法凭空创造出基础蒸馏模型完全不具备的能力。如果原始流式模型由于极端蒸馏而缺乏渲染复杂空间几何或特定领域知识的能力，该方法无法克服基础架构的根本能力上限。

## 7.3. 个人启发与批判
这篇论文在视频生成对齐领域提供了一个非常有价值的视角。
*   **启发：** 它证明了高效的 RL 并不一定需要复杂的反向轨迹计算，前向过程结合巧妙的工程优化（如 KV 缓存管理）可以在资源受限的情况下实现强大的对齐效果。这对于实时视频生成应用具有重要意义。
*   **批判：** 虽然方法在现有指标上表现优异，但正如作者所言，奖励模型的质量是天花板。目前的指标可能无法完全捕捉“物理真实性”或“叙事逻辑”。未来的工作可能需要结合更多基于规则的奖励或更强大的世界模型作为奖励信号。此外，移除自适应权重虽然解决了蒸馏模型的梯度爆炸问题，但这可能是一种针对特定架构的“补丁”，其通用性有待在其他类型的蒸馏模型上验证。