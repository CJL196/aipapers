# 1. 论文基本信息

## 1.1. 标题
**HiCoGen: Hierarchical Compositional Text-to-Image Generation in Diffusion Models via Reinforcement Learning**
（HiCoGen：基于强化学习的扩散模型分层组合文本到图像生成）

## 1.2. 作者
**Hongji Yang, Yucheng Zhou, Wencheng Han** (澳门大学 SKL-IOTSC, CIS)
**Runzhou Tao, Zhongying Qiu, Jianfei Yang** (浙江极氪汽车研究开发有限公司)
**Jianbing Shen** (澳门大学 SKL-IOTSC, CIS，通讯作者)

## 1.3. 发表期刊/会议
该论文目前发布在 **arXiv** 上，属于计算机视觉与人工智能领域的预印本论文。arXiv 是该领域最重要的预印本平台之一，用于快速传播最新研究成果。

## 1.4. 发表年份
2025 年（根据 arXiv 编号 2511.19965 推断）

## 1.5. 摘要
现有的扩散模型在生成简单提示词对应的图像时表现出色，但在面对包含多个对象和层次结构的复杂提示词时，往往无法准确遵循指令，导致概念遗漏、混淆和组合性差等问题。为了解决这些局限性，本文提出了 **HiCoGen (Hierarchical Compositional Generative framework)** 框架，该框架构建于一种新颖的 <strong>Chain of Synthesis (CoS, 合成链)</strong> 范式之上。HiCoGen 首先利用大语言模型 (LLM) 将复杂提示词分解为最小的语义单元，然后迭代地合成这些单元，每一步生成的图像都为下一步提供关键的视觉上下文，确保所有文本概念被忠实地构建到最终场景中。为了进一步优化这一过程，本文引入了一个强化学习 (RL) 框架。关键在于，作者发现标准扩散采样器的探索能力有限，阻碍了有效的 RL。作者从理论上证明了通过将随机性集中在生成的早期阶段可以最大化样本多样性，并基于此提出了 <strong>Decaying Stochasticity Schedule (衰减随机性调度)</strong> 来增强探索。RL 算法由一个分层奖励机制指导，该机制在全局、主体和关系层面联合评估图像。此外，作者构建了 **HiCoPrompt**，这是一个包含分层提示词的新文本到图像基准，用于严格的评估。实验表明，该方法在概念覆盖率和组合准确性方面显著优于现有方法。

## 1.6. 原文链接
**ArXiv 链接:** https://arxiv.org/abs/2511.19965
**PDF 链接:** https://arxiv.org/pdf/2511.19965.pdf
**状态:** 预印本

# 2. 整体概括

## 2.1. 研究背景与动机
**核心问题：**
随着文本到图像生成技术的发展，模型在处理简单、短小的提示词时已经能够生成高质量的图像。然而，当输入的提示词变得**长且复杂**，特别是包含**多个对象**以及它们之间复杂的**空间或交互关系**（即“层次结构”）时，现有的最先进模型（如 Stable Diffusion 3, FLUX 等）往往会失效。具体表现为：
1.  **概念遗漏：** 模型忽略了提示词中的部分描述。
2.  **概念混淆：** 模型错误地将属性（如颜色、动作）分配给了错误的对象。
3.  **组合性差：** 无法正确生成对象之间的交互关系。

**现有挑战：**
尽管使用了更强大的文本编码器（如 T5），但文本域和图像域之间的**语义鸿沟**随着文本复杂度的增加而扩大。现有的“整体式生成”方法试图在一个步骤中从复杂的文本直接生成完整的图像，这对模型的推理能力要求过高，容易导致信息过载。

**创新思路：**
本文受到大语言模型中 <strong>Chain-of-Thought (思维链)</strong> 推理范式的启发。LLM 通过将复杂问题分解为一系列中间步骤来解决难题。作者提出，为什么不能将这种“分步处理”的思想引入视觉合成领域？与其一次性生成整张复杂图像，不如像搭积木一样，先分解语义，然后**逐步、迭代地**构建图像。

## 2.2. 核心贡献/主要发现
1.  <strong>Chain of Synthesis (CoS) 范式：</strong> 提出了一种新的生成范式，将复杂的整体生成任务转化为一系列可管理的单主体生成和上下文组合任务。这是首个实现这种逐步处理过程的 T2I 框架。
2.  **基于强化学习的优化框架：** 结合 GRPO 算法和增强的采样器，设计了**分层奖励机制**，在全局、主体和关系三个层面提供细粒度的监督信号。
3.  <strong>Decaying Stochasticity Schedule (衰减随机性调度)：</strong> 识别出标准扩散采样器探索受限是 RL 优化的关键障碍。从理论上证明了将随机性集中在生成早期阶段可以最大化样本多样性，并据此提出了新的采样调度策略。
4.  **HiCoPrompt 数据集：** 构建了一个新的基准数据集，包含具有明确层次结构和组合关系的提示词，填补了现有数据集在复杂组合性评估方面的空白。

# 3. 预备知识与相关工作

## 3.1. 基础概念
为了理解本文，我们需要掌握以下核心概念：

*   **扩散模型：** 一类生成模型，通过学习如何逐步去除添加到数据中的噪声来生成数据。它包含一个前向过程（加噪）和一个反向过程（去噪）。
*   <strong>Rectified Flow (整流流)：</strong> 一种特定类型的生成模型框架，可以被视为连接噪声和数据的常微分方程 (ODE) 或随机微分方程 (SDE)。它通常比传统的扩散模型采样步骤更少。本文基于此模型进行改进。
*   **大语言模型：** 具有强大自然语言理解和推理能力的模型，如 GPT-4 或 Qwen。本文利用 LLM 来解析和重写提示词。
*   **强化学习：** 一种机器学习方法，智能体通过与环境交互并获得奖励信号来学习策略，以最大化累积奖励。
*   <strong>GRPO (Group Relative Policy Optimization)：</strong> 一种强化学习算法，类似于 PPO，但通过计算一组样本内奖励的相对优势来优化策略，常用于大模型的推理对齐。
*   <strong>In-Context Generation (上下文生成)：</strong> 一种生成范式，模型在生成新内容时，参考给定的上下文（如已有的图像块）来保持一致性。

## 3.2. 前人工作
*   **文本到图像扩散模型：** 从基于 UNet 的模型 (LDM, SDXL) 到基于 Transformer 的模型，这些模型在生成高质量图像方面很成功，但在处理复杂多对象提示词时存在局限性。
*   **主体驱动生成：** 如 DreamBooth 和 Textual Inversion，这些方法专注于生成特定用户提供的主体。虽然能保持主体一致性，但在处理多个复杂主体及其关系时仍会遗漏概念。
*   **扩散强化学习：** 受到 LLM 中 RLHF 成功的启发，DDPO 和 Diffusion-DPO 等工作将强化学习引入扩散模型，以对齐人类偏好。Flow-GRPO 和 Dance-GRPO 则进一步应用 GRPO 来增强视觉生成。

## 3.3. 技术演进
该领域经历了从“简单提示生成”到“可控生成（ControlNet等）”，再到“主体一致性生成”的演进。近年来，随着 RL 在 LLM 中的成功，研究者开始尝试将 RL 引入扩散模型以提升生成质量和对齐度。本文的工作处于这一脉络的前沿，它不仅应用了 RL，还改变了生成的基本范式（从整体到分步），并解决了 RL 在扩散模型中应用时的探索效率问题。

## 3.4. 差异化分析
与现有方法相比，最核心的区别在于**生成范式**的改变。
*   **现有方法：** 通常是“端到端”的，即输入完整长文本 -> 输出完整图像。这要求模型在单次前向传播中处理所有复杂的语义绑定。
*   **本文方法：** 采用“分步合成”。输入长文本 -> LLM 分解 -> 生成主体 A -> 生成主体 B (参考 A) -> ... -> 最终图像。这种分步处理大大降低了每一步的认知负荷，使得模型能够更精细地控制每个细节和关系。

# 4. 方法论

## 4.1. 方法原理
HiCoGen 的核心思想是将复杂的视觉生成任务分解为一系列简单的子任务。其背后的直觉是：人类画家在绘制复杂场景时，通常也是先画主体，再画背景，或者逐个添加物体，并时刻考虑新物体与已有画面的关系。HiCoGen 模拟了这一过程。
此外，为了确保每一步的生成都符合预期，作者引入了强化学习。但是，强化学习需要模型尝试多种可能性（探索），而标准的确定性采样器（如 Rectified Flow 的 ODE 路径）探索能力不足。因此，作者提出了“衰减随机性调度”，在生成早期增加随机性以探索不同的构图，在生成后期减少随机性以保证细节清晰。

## 4.2. 核心方法详解

### 4.2.1. 预备知识
首先，论文定义了基础的扩散过程。对于 Rectified Flow，前向过程是线性添加高斯噪声：

$$
\mathbf {z} _ {t} = (1 - t) \mathbf {z} _ {0} + t \epsilon ,\tag{1}
$$

这里，$\mathbf{z}_0$ 是真实数据的潜变量表示，$\epsilon$ 是高斯噪声，$t$ 是时间步（通常从 0 到 1）。$u = \epsilon - z_{0}$ 被定义为“速度”。

要从高噪声时间步 $t$ 去噪到低噪声时间步 $s$，模型使用以下公式：

$$
\mathbf {z} _ {s} = \mathbf {z} _ {t} + \hat {\mathbf {u}} \cdot (s - t)\tag{2}
$$

其中，$\hat{u}$ 是去噪模型在时间步 $t$ 输出的预测速度。通过迭代应用这个公式，最终可以将纯噪声转换为清晰的图像。

### 4.2.2. HiCoGen 框架与 Chain of Synthesis
HiCoGen 的第一步是利用 LLM 将复杂的输入提示词 $O$ 分解为一系列以主体为中心的组件。

$$
\begin{array}{l} \mathcal {O} = \{P ^ {(1)}, P ^ {(2)}, \dots , P ^ {(n)} \}, \\ P ^ {(i)} = \{c ^ {(1)}, c ^ {(2)}, \dots , c ^ {(m)} \}, \end{array}\tag{5}
$$

这里，$P^{(i)}$ 代表第 $i$ 个主体的子提示词，它被进一步分解为 $m$ 个细粒度的组件（如属性）$c^{(j)}$。LLM 不仅分解，还会重写每一层的提示词，使其更适合生成。

**合成链 的执行过程：**
对于基于 Transformer 的文本到图像模型，其输入通常是文本词元 $c$ 和噪声潜变量 $z_t$ 的拼接：

$$
z = \operatorname{concat} (c, z _ {t}),\tag{6}
$$

在 CoS 过程中，当我们已经生成了某些特定内容（即中间步骤的清晰潜变量）$\{z_{0}^{0}, z_{0}^{1}, \cdots, z_{0}^{m}\}$ 后，我们将这些内容作为额外的上下文输入到模型中，指导下一步的生成。新的输入形式变为：

$$
\hat {z} = \mathrm{concat} (P ^ {(i)}, \hat {z _ {t}}, z _ {0} ^ {0}, z _ {0} ^ {1}, \dots z _ {0} ^ {m}),\tag{7}
$$

这个公式表明，模型在生成第 $i$ 个部分时，不仅看当前的文本提示 $P^{(i)}$ 和当前噪声 $\hat{z}_t$，还能“看到”之前已经生成好的部分 $z_0^0 \dots$。这极大地减少了模型对原始长文本描述的依赖，转而依赖具体的视觉上下文。这个过程持续进行，直到所有概念都生成完毕：

$$
z ^ {'} = \operatorname{concat} (\mathcal {O}, z _ {t} ^ {'}, \hat {z} _ {0} ^ {0}, \hat {z} _ {0} ^ {1}, \dots \hat {z} _ {0} ^ {n}),\tag{8}
$$

下图展示了 HiCoGen 的整体流程，它清晰地描绘了如何通过 LLM 分解提示词，并利用上下文生成模型逐步组装图像。

![Figure 2. The overall pipeline of our proposed HiCoGen framework. When facing a complex hierarchical compositional prompt, HiCoGen applies the Chain of Synthesis to progressively construct the image part-by-part and employs in-context generative models to assemble the different components into the final image. This ensures all the concepts in the text domain are present in the image domain.](images/2.jpg)
*该图像是示意图，展示了 HiCoGen 框架的整体流程。它描述了如何通过分步构建图像、采用上下文生成模型将文本中的概念映射至图像，确保文本域中的所有概念在图像域中得以体现。*

### 4.2.3. 分层奖励机制
为了指导强化学习训练，作者设计了一个精细的奖励函数，包含三个部分：

$$
R _ {\mathrm{total}} = R _ {\mathrm{global}} + R _ {\mathrm{subject}} + R _ {\mathrm{relationship}},\tag{9}
$$

1.  <strong>全局奖励 ($R_{global}$)：</strong> 评估整体图像质量。
    $$
    R _ {\text{ global }} = w _ {\text { clip }} \cdot S _ {\text { clip }} + w _ {h p s} \cdot S _ {\text { hps }}\tag{10}
    $$
    这里结合了 CLIP 相似度分数（衡量图文对齐）和 HPS (Human Preference Score) 分数（衡量人类偏好）。

2.  <strong>主体特定奖励 ($R_{subject}$)：</strong> 评估特定主体的保真度。
    首先使用 GroundingDino 定位主体位置并裁剪。然后使用 DINOv2 计算裁剪图像与参考图像的余弦相似度：
    $$
    S _ {\mathrm{DINOv2}} = \cos (\mathrm{DINOv2} (I _ {\text {cropped }}), \mathrm{DINOv2} (I _ {\text {ref}}))\tag{11}
    $$
    此外，还利用 VLM (Vision-Language Model) 检查颜色、姿态等难以通过嵌入相似度捕捉的属性。最终奖励是多个主体分数的聚合：
    $$
    R _ {\text{ subject }} = \frac {1}{N} \sum_ {i = 1} ^ {N} \left(w _ {\text { dino }} \cdot S _ {\text { DINOv2 }} ^ {(i)} + w _ {\text { vlm }} \cdot S _ {\text { vlm }} ^ {(i)}\right)\tag{12}
    $$

3.  <strong>关系奖励 ($R_{relationship}$)：</strong> 评估主体之间的交互是否合理（如是否有悬浮感、比例是否协调）。这主要依靠 VLM 进行规则式的验证：
    $$
    R _ {\text{ relationship }} = \frac {1}{N} \sum_ {i = 1} ^ {N} \left(S _ {\mathrm{vlm}} ^ {(i)}\right)\tag{13}
    $$

### 4.2.4. 衰减随机性调度
这是本文理论贡献的核心。为了在强化学习中增加探索，作者在标准的反向扩散过程中添加了一个可控的随机性项 $\eta(t) \geq 0$。修改后的反向时间随机微分方程 (SDE) 为：

$$
\mathrm{d} \mathbf {z} _ {t} = \left[ \mathbf {f} (\mathbf {z} _ {t}, t) - g (t) ^ {2} \nabla_ {\mathbf {z} _ {t}} \log p _ {t} (\mathbf {z} _ {t}) \right] \mathrm{d} t + g (t) \eta (t) \mathrm{d} \mathbf {w} _ {t}, \tag{14}
$$

其中，$\mathbf{f}$ 是漂移项，`g(t)` 是扩散系数，$\mathbf{w}_t$ 是标准维纳过程。目标是找到最优的 $\eta(t)$ 调度，以最大化样本多样性。

<strong>定理 1 (最优随机性分配)：</strong>
在固定总随机性预算 `\int_{0}^{T}\eta(t)^{2}dt=C>0` 的约束下，为了最大化最终样本多样性 $\mathrm{Tr}(\mathrm{Cov}(\mathbf{z}_{0}))$，最优的调度 $\eta(t)$ 应该是时间 $t$ 的单调递减函数（从 $T$ 到 0）。

**证明概要：**
作者假设 SDE 动力学可以线性化，并且随着 $t \rightarrow 0$，雅可比矩阵变得越来越“收缩”，意味着后期阶段对扰动的抑制能力更强。协方差矩阵的演化遵循李雅普诺夫方程。最终方差是早期扰动通过状态转移矩阵传播的结果。由于后期阶段的收缩性强，早期（$t$ 较大时）的扰动对最终方差的影响更大。因此，为了最大化多样性，应该将随机性预算集中在早期阶段。

基于此定理，作者在 Rectified Flow 上实现了这一原则，使用余弦衰减作为 $\eta(t)$ 的具体形式：

$$
\begin{array}{c} \eta (t) = \eta_ {\min} + \frac {1}{2} (\eta_ {\max} - \eta_ {\min}) \left(1 + \cos \left(\frac {\pi (T _ {\max} - t)}{T _ {\max}}\right)\right), \\ t \in [ 0, T _ {\max} ]. \end{array} \tag {17}
$$

这个公式确保了在生成开始时随机性最大（利于探索不同构图），随着生成进行，随机性逐渐衰减（利于细化细节）。

# 5. 实验设置

## 5.1. 数据集
**HiCoPrompt：**
为了评估模型处理复杂层次结构的能力，作者构建了 HiCoPrompt 数据集。
*   **规模：** 包含 3,000 个测试提示词和 12,000 个用于 RL 训练的提示词。
*   **特点：** 每个提示词描述了多个主体，每个主体都有结构化的具体属性（如穿着、手持物品）。属性被描述性修饰词进一步细化。数据集强调主体间的明确层次关系。
*   **构建过程：**
    1.  **主体生成：** 选择核心主体（如猫、国王），并用 LLM 生成核心属性。
    2.  **属性重写：** 使用 LLM 将简单属性重写为富有想象力的详细描述。
    3.  **子提示重组：** 将多个主体及其属性通过介词或动作连接成最终的复杂提示词。

        下图展示了 HiCoPrompt 数据集的结构，包含了从主体生成到属性重写再到子提示组合的完整层次关系。

        ![Figure 3. Illustration of our proposed HiCoPrompt dataset. It features clearly defined multiple hierarchical relationships, as well as thoroughly described concrete subjects and attributes.](images/3.jpg)
        *该图像是示意图，展示了我们提出的 HiCoPrompt 数据集的结构。图中包括了主题-属性生成、属性重写和子提示组合等多个层次的关系，以及具体的主题和属性描述。*

## 5.2. 评估指标
论文使用了多种指标来全面评估生成结果：

1.  <strong>概念存在准确性 ($Acc_{exist}$)：</strong> 衡量生成的图像是否包含了提示词中描述的所有主体。
2.  <strong>属性准确性 ($Acc_{attribute}$)：</strong> 衡量主体的属性（如颜色、衣物）是否与描述一致。
3.  <strong>关系准确性 ($Acc_{relationship}$)：</strong> 衡量主体之间的交互、比例和空间关系是否正确。
    *   *注：以上三个指标均基于 GPT-4o 进行视觉问答评分。*
4.  **CLIP Score：** 衡量生成图像与文本提示之间的语义相似度。
    *   *公式：* 通常计算图像特征和文本特征的余弦相似度。
5.  **HPSv2 Score：** 人类偏好评分 v2，一个预测人类对图像美学和偏好程度的模型。

## 5.3. 对比基线
论文将 HiCoGen 与以下两类方法进行了对比：
*   **端到端文本到图像模型：** SDXL, Stable-Diffusion-3, FLUX.1-dev, FLUX.1-Krea, Qwen-Image。
*   **主体驱动生成模型：** MS-Diffusion, OminiGen, OminiControl, UNO。

# 6. 实验结果与分析

## 6.1. 核心结果分析
**定量结果：**
下表展示了 HiCoGen 与其他方法在 HiCoPrompt 测试集上的对比结果。HiCoGen 在所有指标上均取得了最佳成绩，特别是在 $Acc_{relationship}$ (0.8203) 和 $Acc_{attribute}$ (0.7673) 上显著优于基线，证明了其在处理复杂组合关系方面的优势。

以下是原文 Table 2 的结果：

<table>
<thead>
<tr>
<th>Methods</th>
<th>$Acc_{exist} \uparrow$</th>
<th>$Acc_{attribute} \uparrow$</th>
<th>$Acc_{relationship} \uparrow$</th>
<th>CLIP Score$\uparrow$</th>
<th>HPSv2$\uparrow$</th>
</tr>
</thead>
<tbody>
<tr>
<td>SDXL [13]</td>
<td>0.2672</td>
<td>0.0825</td>
<td>0.0760</td>
<td>0.2676</td>
<td>0.2379</td>
</tr>
<tr>
<td>Stable-Diffusion-3 [7]</td>
<td>0.3669</td>
<td>0.2991</td>
<td>0.3026</td>
<td>0.2774</td>
<td>0.2810</td>
</tr>
<tr>
<td>FLUX.1-dev [5]</td>
<td>0.4456</td>
<td>0.3805</td>
<td>0.4035</td>

`<td>0.2628</td>
<td>0.2974</td>
</tr>
<tr>
<td>FLUX.1-Krea [6]</td>
<td>0.5172</td>
<td>0.5992</td>
<td>0.6400</td>
<td>0.2641</td>
<td>0.2952</td>
</tr>
<tr>
<td>Qwen-Image [48]</td>
<td>0.6292</td>
<td>0.6907</td>
<td>0.7829</td>
<td>0.2687</td>
<td>0.2913</td>
</tr>
<tr>
<td>MS-Diffusion [23]</td>
<td>0.4552</td>
<td>0.1274</td>
<td>0.1960</td>
<td>0.2556</td>
<td>0.2330</td>
</tr>
<tr>
<td>OminiGen [24]</td>
<td>0.5818</td>
<td>0.6791</td>
<td>0.6789</td>
<td>0.2646</td>
<td>0.2893</td>
</tr>
<tr>
<td>OminiControl [25]</td>
<td>0.4032</td>
<td>0.6583</td>
<td>0.3044</td>
<td>0.2607</td>
<td>0.2886</td>
</tr>
<tr>
<td>UNO [26]</td>
<td>0.4400</td>
<td>0.6923</td>
<td>0.3697</td>
<td>0.2691</td>
<td>0.2698</td>
</tr>
<tr>
<td>HiCoGen(ours)</td>
<td>0.7127</td>
<td>0.7673</td>
<td>0.8203</td>
<td>0.3192</td>
<td>0.3357</td>
</tr>
</tbody>
</table>

**定性结果：**
下图展示了视觉对比结果。可以看到，HiCoGen 成功生成了包含多个复杂主体和精细属性的场景，而其他模型（如 FLUX, Qwen-Image）往往会出现属性错乱（如将衣服穿错人）或概念遗漏的问题。

![Figure 4. The visual result of our HiCoGen. HiCoGen greatly mitigates the issue of concept missing or confusion in image generation. When handling prompts with clear hierarchical relationships and multiple complex subjects, it significantly outperforms other T2I models.](images/4.jpg)
*该图像是插图，展示了使用 HiCoGen 模型生成的视觉效果。图中展现了多种图像生成模型在处理具有层次关系和复杂主题提示时的对比，显示出 HiCoGen 在概念缺失和混淆问题上的显著优势。*

## 6.2. 消融实验/参数分析
**奖励组件消融：**
下表展示了不同奖励组合对性能的影响。结果显示，结合全局、主体和关系三种奖励（第一行）能获得最佳性能。移除主体奖励会导致属性准确性大幅下降（约 14%），而移除关系奖励则会削弱关系构建能力。

以下是原文 Table 3 的结果：

<table>
<thead>
<tr>
<th colspan="3">Reward</th>
<th rowspan="2">$Acc_{exist} \uparrow$</th>
<th rowspan="2">$Acc_{attribute} \uparrow$</th>
<th rowspan="2">$Acc_{relationship} \uparrow$</th>
<th rowspan="2">CLIP Score$\uparrow$</th>
<th rowspan="2">HPSv2$\uparrow$</th>
</tr>
<tr>
<th>Global-Level</th>
<th>Subject-Level</th>
<th>Relationship-Level</th>
</tr>
</thead>
<tbody>
<tr>
<td>$\checkmark$</td>
<td>$\checkmark$</td>
<td>$\checkmark$</td>
<td>0.7128</td>
<td>0.7672</td>
<td>0.8202</td>
<td>0.3192</td>
<td>0.3357</td>
</tr>
<tr>
<td></td>
<td>$\checkmark$</td>
<td>$\checkmark$</td>
<td>0.6828</td>
<td>0.7743</td>
<td>0.7810</td>
<td>0.2670</td>
<td>0.2720</td>
</tr>
<tr>
<td>$\checkmark$</td>
<td></td>
<td>$\checkmark$</td>
<td>0.6924</td>
<td>0.6206</td>
<td>0.7164</td>
<td>0.3208</td>
<td>0.3346</td>
</tr>
<tr>
<td>$\checkmark$</td>
<td>$\checkmark$</td>
<td></td>
<td>0.7038</td>
<td>0.7558</td>
<td>0.7689</td>
<td>0.3106</td>
<td>0.3327</td>
</tr>
</tbody>
</table>

**主体数量影响分析：**
下表分析了随着提示词中主体数量增加，模型性能的变化。虽然所有模型在主体数量增加时性能都有所下降，但 HiCoGen 依然保持领先，尤其是在处理 3 个主体时，其关系准确性 (0.71) 远高于 Qwen-Image (0.61) 和 UNO (0.25)。

以下是原文 Table 4 的结果：

<table>
<thead>
<tr>
<th rowspan="2">Models</th>
<th colspan="3">$Acc_{exist} \uparrow$</th>
<th colspan="3">$Acc_{attribute} \uparrow$</th>
<th colspan="3">$Acc_{relationship} \uparrow$</th>
</tr>
<tr>
<th>1</th>
<th>2</th>
<th>3</th>
<th>1</th>
<th>2</th>
<th>3</th>
<th>1</th>
<th>2</th>
<th>3</th>
</tr>
</thead>
<tbody>
<tr>
<td>Qwen-Image</td>
<td>0.93</td>
<td>0.80</td>
<td>0.36</td>
<td>0.93</td>
<td>0.61</td>
<td>0.54</td>
<td>0.89</td>
<td>0.85</td>
<td>0.61</td>
</tr>
<tr>
<td>UNO</td>
<td>0.62</td>
<td>0.42</td>
<td>0.28</td>
<td>0.94</td>
<td>0.62</td>
<td>0.53</td>
<td>0.52</td>
<td>0.34</td>
<td>0.25</td>
</tr>
<tr>
<td>HiCoGen</td>
<td>0.92</td>
<td>0.81</td>
<td>0.41</td>
<td>0.95</td>
<td>0.74</td>
<td>0.62</td>
<td>0.89</td>
<td>0.86</td>
<td>0.71</td>
</tr>
</tbody>
</table>

**随机性调度分析：**
下图展示了在 RL 训练过程中，使用不同随机性策略采样结果的相似度曲线。通过 SSIM, PSNR 和 LPIPS 指标衡量，可以看到基线方法采样出的图像之间相似度很高（SSIM/PSNR 较高），意味着样本多样性低。而本文提出的调度器采样出的图像相似度更低，即多样性更高，这有助于 RL 探索更好的策略，最终获得更高的 HPSv2 分数。

![该图像是一个图表，展示了在训练迭代中，我们的调度器与基线模型的HPSv2性能比较。随着训练迭代的增加，我们的调度器的性能逐渐提升，最终达到约0.34，而基线模型的性能略低，约为0.32。](images/5.jpg)
*该图像是一个图表，展示了在训练迭代中，我们的调度器与基线模型的HPSv2性能比较。随着训练迭代的增加，我们的调度器的性能逐渐提升，最终达到约0.34，而基线模型的性能略低，约为0.32。*

# 7. 总结与思考

## 7.1. 结论总结
HiCoGen 通过引入 Chain of Synthesis (CoS) 范式，成功解决了复杂文本到图像生成中的概念遗漏和混淆问题。它利用 LLM 分解复杂提示词，并通过迭代合成的方式逐步构建图像，确保了语义的忠实传递。结合基于 GRPO 的强化学习和分层奖励机制，以及理论上证明的最优衰减随机性调度，HiCoGen 在概念覆盖率和组合准确性上显著优于现有的端到端模型和主体驱动模型。新提出的 HiCoPrompt 数据集也为该领域的评估提供了重要基准。

## 7.2. 局限性与未来工作
**局限性：**
1.  **计算成本：** 由于需要迭代生成多个步骤，HiCoGen 的生成时间通常比单次端到端生成要长。
2.  **极多主体场景：** 虽然性能优于基线，但当提示词中主体数量增加到 3 个或更多时，所有模型（包括 HiCoGen）的准确性都有显著下降。这表明超长上下文的处理依然是一个挑战。
3.  **依赖 LLM：** 方法的性能部分依赖于 LLM 解析提示词的准确性，如果 LLM 分解错误，可能会影响后续生成。

**未来工作：**
作者未明确列出未来方向，但根据分析，可能的改进包括：优化迭代速度以减少推理延迟；探索更高效的上下文融合机制以支持更多主体；以及将衰减随机性调度应用到其他基于流的生成模型中。

## 7.3. 个人启发与批判
**启发：**
这篇论文最大的启发在于将 LLM 的“思维链”推理范式迁移到了视觉生成领域。这打破了传统 T2I 模型“黑盒”整体生成的限制，让生成过程变得更加可解释和可控。此外，通过理论分析指导采样策略的设计（衰减随机性），而不是单纯依赖经验调参，这也是一个非常值得借鉴的研究思路。

**批判与思考：**
*   **方法论的通用性：** CoS 范式虽然有效，但其实现依赖于特定的模型架构（如支持多模态输入拼接的 DiT）。对于不支持这种灵活输入的模型，迁移该方法可能较困难。
*   **RL 训练的稳定性：** 引入 RL 虽然提升了对齐度，但也可能导致模式崩溃或训练不稳定。论文中虽然展示了良好的结果，但在实际应用中，RL 训练的难度和成本是需要考虑的因素。
*   **评估的主观性：** 尽管使用了 GPT-4o 进行评估，但 $Acc_{attribute}$ 和 $Acc_{relationship}$ 等指标本质上仍具有一定的主观性，未来可能需要更多人类参与的评估来验证。