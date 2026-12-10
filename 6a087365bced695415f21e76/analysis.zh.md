# 1. 论文基本信息

## 1.1. 标题
**GDPO: Group reward-Decoupled Normalization Policy Optimization for Multi-reward RL Optimization**
（GDPO：用于多奖励强化学习优化的群体奖励解耦归一化策略优化）

## 1.2. 作者
Shih-Yang Liu, Xin Dong, Ximing Lu, Shizhe Diao, Peter Belcak, Mingjie Liu, Min-Hung Chen, Hongxu Yin, Yu-Chiang Frank Wang, Kwang-Ting Cheng, Yejin Choi, Jan Kautz, Pavlo Molchanov

**研究背景与隶属机构：** 所有作者均隶属于 **NVIDIA**。这是一篇来自 NVIDIA 研究团队的工作，聚焦于大语言模型（LLM）的强化学习对齐与优化技术。

## 1.3. 发表期刊/会议
**ArXiv Preprint** (预印本)
该论文目前发布于 ArXiv 计算机科学分类下，属于人工智能与自然语言处理领域的最新研究成果。作为预印本，它代表了该领域的前沿探索，尚未经过正式期刊的同行评审，但通常预示着重要的技术趋势。

## 1.4. 发表年份
2026年（根据论文元数据中的发布时间 UTC 2026-01-08 推断）

## 1.5. 摘要
随着语言模型能力的提升，用户期望它们不仅能提供准确的回答，还能在各种场景下符合多样化的人类偏好。为此，强化学习（RL）流程开始引入多个奖励信号，每个奖励捕捉一种特定的偏好，以引导模型行为。然而，近期的研究默认在多奖励设置下应用 <strong>群体相对策略优化 (Group Relative Policy Optimization, GRPO)</strong>，却未考察其适用性。本文证明，直接将 GRPO 用于归一化不同的推演奖励组合会导致它们坍缩为相同的优势值，降低了训练信号的分辨率，导致次优的收敛，甚至在某些情况下导致早期训练失败。为此，我们提出了 <strong>群体奖励解耦归一化策略优化 (Group reward-Decoupled Normalization Policy Optimization, GDPO)</strong>，这是一种新的策略优化方法，通过解耦单个奖励的归一化来解决这些问题，更忠实地保留了它们的相对差异，实现了更准确的多奖励优化，并显著提高了训练稳定性。我们在工具调用、数学推理和代码推理三个任务上比较了 GDPO 和 GRPO，评估了正确性指标（准确率、错误率）和约束遵守指标（格式、长度）。在所有设置中，GDPO 始终优于 GRPO，证明了其在多奖励强化学习优化中的有效性和通用性。

## 1.6. 原文链接
*   **ArXiv 链接:** https://arxiv.org/abs/2601.05242
*   **PDF 链接:** https://arxiv.org/pdf/2601.05242v1
*   **发布状态:** 预印本

    ---

# 2. 整体概括

## 2.1. 研究背景与动机
**核心问题：**
随着大语言模型（LLM）在各个领域的应用日益广泛，单纯追求回答的准确性已不足以满足用户需求。人们希望模型能够同时满足多种复杂且有时相互冲突的偏好，例如回答的安全性、逻辑连贯性、格式规范性以及特定的长度限制等。为了实现这一目标，多奖励强化学习成为了主流方案，即同时优化多个目标函数。然而，现有的多奖励 RL 流程通常直接套用 **GRPO** 算法，即简单地将所有奖励相加后进行归一化处理。

**现有挑战与空白：**
本文指出了一个被忽视的关键问题：**GRPO 在处理多奖励组合时存在“奖励信号坍缩”现象**。具体来说，当不同的奖励组合（例如“格式正确但内容错误”与“格式错误但内容正确”）被简单相加后，GRPO 的组内归一化机制可能会将这些本质上不同的组合映射到相同的优势值上。这就好比老师批改作业时，只看总分不看单科成绩，导致“数学满分语文零分”和“数学零分语文满分”的学生被给予相同的评价，从而丢失了区分度。这种分辨率的丧失会导致训练信号模糊，模型无法准确学习到各个维度的偏好，进而导致训练不稳定、收敛缓慢甚至失败。

**切入点与创新思路：**
论文的切入点非常犀利：**不重新设计奖励函数，而是重新审视优化算法本身**。作者提出，问题不在于奖励信号本身，而在于 GRPO 的归一化策略不适合多奖励场景。创新思路在于 <strong>“解耦”</strong>：即不再对总和进行归一化，而是先对每个独立的奖励进行归一化，保留它们各自的相对差异，然后再进行聚合。这种思路简单却极其有效，直接解决了信号坍缩的根源。

## 2.2. 核心贡献/主要发现
1.  **揭示 GRPO 的缺陷：** 论文通过理论分析和具体案例（如二进制奖励组合），首次系统性地证明了 GRPO 在多奖励设置下会导致不同奖励组合坍缩为相同的优势值，从而降低了学习信号的分辨率。
2.  **提出 GDPO 方法：** 提出了 **GDPO (Group reward-Decoupled Normalization Policy Optimization)** 算法。该方法通过在每个奖励维度上独立进行组内归一化，然后聚合优势，并引入批量级归一化来保持数值稳定。这种方法有效保留了奖励组合之间的细微差别。
3.  **优先级处理策略：** 论文不仅解决了算法问题，还系统探讨了如何处理不同奖励之间的优先级（特别是当奖励难度差异较大时），提出了基于权重调整和奖励条件化两种策略，并指出条件化奖励往往比单纯调整权重更有效。
4.  **广泛的实验验证：** 在工具调用、数学推理和代码推理三个具有代表性的任务上进行了广泛实验。结果表明，GDPO 在所有任务上均一致性地优于 GRPO，不仅收敛更快、更稳定，而且在准确率、格式合规性和长度约束等指标上均取得了更好的平衡。

    ---

# 3. 预备知识与相关工作

## 3.1. 基础概念
为了理解本文，我们需要掌握以下核心概念：

*   <strong>强化学习 (Reinforcement Learning, RL):</strong> 一种机器学习范式，智能体通过与环境交互，根据获得的奖励或惩罚来学习采取何种行动以最大化累积奖励。在 LLM 领域，这通常用于根据人类反馈调整模型生成策略。
*   <strong>策略优化 (Policy Optimization):</strong> RL 的一类方法，直接优化策略函数 $\pi_\theta(a|s)$，使得在该策略下获得的期望回报最大化。**PPO (Proximal Policy Optimization)** 是其中的经典算法，通过限制策略更新幅度来保证训练稳定性。
*   <strong>群体相对策略优化 (Group Relative Policy Optimization, GRPO):</strong> PPO 的一种变体，专为 LLM 设计。它不需要训练额外的价值模型来估计基准值。相反，它对同一个输入采样一组输出，利用组内输出的相对表现来计算优势。这大大降低了计算复杂度和内存消耗。
*   <strong>推演 (Rollout):</strong> 在强化学习中，智能体根据当前策略执行一系列动作或生成一段序列的过程。在 LLM 中，一个 rollout 通常指针对同一个 prompt 生成的一段完整回答。
*   <strong>优势函数 (Advantage Function):</strong> 在 RL 中，$A(s, a) = Q(s, a) - V(s)$，表示采取动作 $a$ 比平均表现好多少。它是策略梯度更新的核心信号，告诉模型哪些行为是“超出预期”的。
*   <strong>归一化 (Normalization):</strong> 将数据缩放到特定范围（如均值为 0，标准差为 1）的过程。在 GRPO 中，对奖励进行归一化是为了消除不同问题或不同 batch 之间奖励量级差异的影响。

## 3.2. 前人工作
作者在相关工作部分主要提及了两类工作：

1.  **GRPO 的变体：**
    *   **DAPO (Decoupled Clip and Dynamic Sampling Policy Optimization):** 引入了动态采样和更高的裁剪阈值等技术来提升性能。
    *   **DLER (Doing Length Penalty Right):** 专注于在推理任务中平衡准确率和响应长度，提出了一种包含批量级奖励归一化的训练配方。
    *   这些工作主要关注单目标优化或特定的奖励设计，而本文关注的是多奖励场景下的算法基础结构。

2.  **多奖励强化学习：**
    *   **Safe RLHF:** 将安全性（无害性）和有用性解耦，动态调整两者的平衡。
    *   **DeepSeek V3.2:** 集成了规则奖励、长度惩罚等多种奖励。
    *   现有的多奖励工作大多默认使用 GRPO 或 PPO 的标准形式（即先求和再优化），而本文正是挑战了这一默认假设。

## 3.3. 技术演进
该领域的演进路径可以概括为：
*   **早期：** 使用 PPO 进行 RLHF（如 InstructGPT），依赖价值模型，计算昂贵。
*   **近期：** 为了降低成本，提出了 GRPO 等无需价值模型的算法，利用组内相对优势，极大提升了训练效率。
*   **当前：** 随着对模型能力要求的多样化，从单目标（如仅关注准确率）转向多目标（准确率+格式+长度等）。本文的工作处于这一转折点上，指出了直接将单目标高效算法（GRPO）迁移到多目标场景时的不匹配问题，并给出了修正方案。

## 3.4. 差异化分析
本文方法与相关工作（特别是标准 GRPO）的核心区别在于 **归一化的时机**：
*   **标准 GRPO：** 先计算每个样本的总奖励 $r_{sum} = \sum r_i$，然后对这一组 $r_{sum}$ 进行归一化得到优势。
*   **GDPO：** 先对每个独立的奖励维度 $r_i$ 分别进行归一化得到 $A_i$，然后将这些归一化后的优势相加 $A_{sum} = \sum A_i$。
    这种差异使得 GDPO 能够保留不同奖励维度之间的相对关系，避免了 GRPO 中因求和而导致的细节丢失。

---

# 4. 方法论

## 4.1. 方法原理
GDPO 的核心原理基于一个直观的观察：**在多奖励场景下，不同奖励维度的组合代表了模型行为的独特模式，应当被区分对待**。

如果模型生成了两个回答，回答 A 在“格式”上得分很高但在“内容”上得分很低，回答 B 在“格式”上得分很低但在“内容”上得分很高，虽然它们的总分可能相同，但它们犯错的类型完全不同。标准 GRPO 只看总分，会认为这两个回答“一样好”或“一样坏”，从而给予相同的优势值，导致模型无法学习到如何改进具体的维度。

GDPO 的解决思路是：**在归一化之前，不要把不同维度的奖励混在一起**。通过分别归一化，我们保留了“格式好”和“内容好”这两个独立信号，然后再把它们结合起来。这样，模型就能清晰地感知到哪个维度做得好，哪个维度做得差。

## 4.2. 核心方法详解 (逐层深入)

### 4.2.1. GRPO 的局限性分析
首先，我们需要理解 GRPO 是如何处理奖励的，以及为什么它在多奖励设置下会失效。

**步骤 1：奖励聚合**
对于第 $i$ 个问题，行为策略 $\pi_{\theta_{old}}$ 采样了一组 $G$ 个回答 $\{o_j\}_{j=1}^G$。假设有 $n$ 个目标（即 $n$ 种奖励），GRPO 首先计算每个回答的总奖励，即所有维度奖励的加权和：

$$
r_{\mathrm{sum}}^{(i, j)} = r_{1}^{(i, j)} + \cdots + r_{n}^{(i, j)}
$$

*   **符号解释：**
    *   $r_{\mathrm{sum}}^{(i, j)}$：第 $i$ 个问题第 $j$ 个回答的总奖励。
    *   $r_{k}^{(i, j)}$：第 $i$ 个问题第 $j$ 个回答在第 $k$ 个奖励维度上的得分。

**步骤 2：组内归一化计算优势**
然后，GRPO 计算组内相对优势。它通过减去组内均值并除以组内标准差来实现归一化：

$$
A_{\mathrm{sum}}^{(i, j)} = \frac{r_{\mathrm{sum}}^{(i, j)} - \operatorname*{mean}\{r_{\mathrm{sum}}^{(i, 1)}, \dots, r_{\mathrm{sum}}^{(i, G)}\}}{\mathrm{std}\{r_{\mathrm{sum}}^{(i, 1)}, \dots, r_{\mathrm{sum}}^{(i, G)}\}}
$$

*   **符号解释：**
    *   $A_{\mathrm{sum}}^{(i, j)}$：第 $i$ 个问题第 $j$ 个回答的最终优势值。
    *   $\operatorname*{mean}\{\cdot\}$ 和 $\mathrm{std}\{\cdot\}$：分别表示计算均值和标准差的操作。

**问题所在：**
这种做法在多奖励下会导致严重的“坍缩”。论文给出了一个极简的例子：假设有 2 个二元奖励（取值为 0 或 1），采样了 2 个回答。
*   可能的总奖励组合有 $(0, 1), (0, 2), (1, 2)$ 等。
*   但是，经过上述归一化后，$(0, 1)$ 和 $(0, 2)$ 可能会得到相同的优势值，例如 $(-0.707, 0.707)$。
*   这意味着，虽然 $(0, 2)$ 意味着同时满足了两个奖励（比只满足一个的 $(0, 1)$ 更强），但 GRPO 认为它们相对于组内均值的表现是一样的。这丢失了关键的信号强度信息。

    下图直观地展示了 GRPO 和 GDPO 在处理这些组合时的差异：

    ![Figure 2 | Comparison of GRPO and GDPO advantage computation in a two-binary-reward, two-rollout example. GRPO maps different reward combinations into only two distinct advantage groups, whereas GDPO normalizes each reward independently and retains three distinct groups of advantage values. We skip the batch-wise normalization calculation step in GDPO here for simplicity since it does not change the number of distinct advantage groups.](images/2.jpg)
    *该图像是一个示意图，比较了GRPO和GDPO在两种二进制奖励组合下的优势计算。GRPO将不同的奖励组合映射为仅两个不同的优势组，而GDPO独立归一化每个奖励，保留了三个独特的优势组。*

从图中可以看出，GRPO 将不同的奖励组合映射到了极少的优势组上，而 GDPO 则保留了更多的区分度。

### 4.2.2. GDPO 的具体流程
为了解决上述问题，GDPO 修改了归一化的顺序。

**步骤 1：解耦归一化**
GDPO 不再先求和，而是直接对每个独立的奖励维度 $r_k$ 进行组内归一化。对于第 $k$ 个奖励，其优势计算如下：

$$
A_{1}^{(i, j)} = \frac{r_{1}^{(i, j)} - \operatorname*{mean}\{r_{1}^{(i, 1)}, \ldots, r_{1}^{(i, G)}\}}{\operatorname{std}\{r_{1}^{(i, 1)}, \ldots, r_{1}^{(i, G)}\}}, \quad \ldots, \quad A_{n}^{(i, j)} = \frac{r_{n}^{(i, j)} - \operatorname*{mean}\{r_{n}^{(i, 1)}, \ldots, r_{n}^{(i, G)}\}}{\operatorname{std}\{r_{n}^{(i, 1)}, \ldots, r_{n}^{(i, G)}\}}
$$

*   **符号解释：**
    *   $A_{k}^{(i, j)}$：第 $i$ 个问题第 $j$ 个回答在第 $k$ 个奖励维度上的归一化优势。

        这一步确保了每个维度的奖励信号都被独立地标准化，保留了该维度内的相对差异。

**步骤 2：优势聚合**
在得到每个维度的归一化优势后，GDPO 将它们加总，得到总的聚合优势：

$$
\hat{A}_{\mathrm{sum}}^{(i, j)} = \frac{A_{\mathrm{sum}}^{(i, j)} = A_{1}^{(i, j)} + \dots + A_{n}^{(i, j)}}{\mathrm{sum}} \cdot
$$

*   **注：** 原文公式呈现存在排版异常，但其核心意图明确为将各维度归一化后的优势 $A_k$ 进行求和操作，即 $A_{\mathrm{sum}} = \sum_{k=1}^n A_k$。

    通过这种方式，$(0, 2)$ 这种“双优”的组合产生的优势幅度会明显大于 $(0, 1)$ 这种“单优”组合，从而提供更强的学习信号。

**步骤 3：批量级归一化**
最后，GDPO 对聚合后的优势 $\hat{A}_{\mathrm{sum}}$ 进行一次批量级的归一化。

*   **目的：** 随着奖励数量 $n$ 的增加，直接相加会导致优势的数值范围增大（例如 3 个奖励的优势和范围可能比 2 个奖励的大）。批量级归一化确保了无论有多少个奖励，最终用于策略更新的优势值都保持在稳定的数值范围内，防止梯度爆炸或消失，提高训练稳定性。

    下图展示了 GDPO 在不同数量的推演和奖励下，相比 GRPO 能保留更多的独特优势组：

    ![Figure 3 | Comparison of the number of distinct advantage groups produced by GRPO, GRPO without standard deviation normalization (GRPO w/o std), and GDPO. As the number of rollouts (left) or rewards (right) grows, GDPO consistently preserve a substantially larger number ofdistinct advantage groups compared to GRPO and GRPO w/o std. This results in advantage estimations that provide more expressive training signals.](images/3.jpg)
    *该图像是图表，比较了 GRPO、去标准差归一化的 GRPO (GRPO w/o std) 和 GDPO 三种方法在不同滚动次数（左）和奖励数量（右）下生成的不同优势组数量。随着滚动次数或奖励数量的增加，GDPO 始终保持了明显更多的独特优势组，提供了更具表现力的训练信号。*

### 4.2.3. 处理奖励优先级
在实际应用中，不同的奖励往往有不同的重要性。例如，在数学推理中，“答案正确”通常比“回答简短”更重要。GDPO 提供了两种机制来处理这种优先级。

**机制 1：奖励权重**
最直接的方法是对不同维度的优势赋予不同的权重 $w_k$：

$$
A_{\mathrm{sum}}^{(i, j)} = w_{1} A_{1}^{(i, j)} + \cdots + w_{n} A_{n}^{(i, j)}
$$

*   **局限性：** 论文发现，如果不同奖励的难度差异很大（例如“回答简短”很容易达到，而“答案正确”很难），模型倾向于优先优化容易的奖励，即使我们给难奖励赋予了更高的权重。只有当权重差异极其巨大时，才能勉强扭转这一趋势。

**机制 2：条件化奖励**
为了解决难度差异带来的问题，论文建议将简单奖励的条件建立在困难奖励之上。例如，只有当回答正确时，才给予长度奖励：

$$
r_{k} = \begin{cases} 
r_{k}, & \text{if } r_{l} \ge t \\
0, & \text{otherwise}
\end{cases}
$$

*   **符号解释：**
    *   $r_k$：较容易的奖励（如长度奖励）。
    *   $r_l$：较困难且优先级更高的奖励（如正确性奖励）。
    *   $t$：预设的阈值。

        这种设计强制模型必须先满足高优先级的目标，才能获得低优先级的奖励，从而有效地引导优化方向。

---

# 5. 实验设置

## 5.1. 数据集
论文在三个具有代表性的任务上进行了实验：

1.  **工具调用:**
    *   **来源：** ToolACE, Hammar, xLAM。
    *   **内容：** 训练数据包含 4k 个样本，每个样本包含一个问题及其对应的真实工具调用。
    *   **特点：** 模型需要学会按照特定格式（如 JSON）调用外部工具来解决问题。这既要求功能正确性，也要求严格的格式规范性。

2.  **数学推理:**
    *   **来源：** DeepScaleR-Preview。
    *   **内容：** 包含 40k 个竞赛级别的数学问题。
    *   **特点：** 任务极具挑战性。除了要求答案正确外，还引入了长度约束，要求模型在解决问题的同时保持回答简洁（不超过 4000 tokens）。这引入了准确率与效率之间的潜在冲突。

3.  **代码推理:**
    *   **来源：** Eurus-2-RL。
    *   **内容：** 包含 24k 个编程问题，每个问题有多个测试用例。
    *   **特点：** 优化目标扩展到了三个维度：代码通过率、长度约束和代码无 Bug 率（无运行时或编译错误）。

## 5.2. 评估指标
论文使用了多种指标来全面评估模型性能：

1.  **准确率:**
    *   **概念定义：** 模型生成的答案或代码通过测试用例的比例。在数学任务中指最终答案匹配真值的比例；在代码任务中指通过所有测试用例的比例。
    *   **数学公式：** $\text{Accuracy} = \frac{\text{Number of correct responses}}{\text{Total number of responses}}$

2.  **格式正确率:**
    *   **概念定义：** 在工具调用任务中，模型输出是否符合预定义的 JSON 结构和字段顺序的比例。
    *   **数学公式：** $\text{Format Rate} = \frac{\text{Number of valid formatted outputs}}{\text{Total number of outputs}}$

3.  **超出长度比例:**
    *   **概念定义：** 模型生成的响应长度超过预设限制（如 4000 tokens）的比例。用于衡量模型遵守长度约束的能力。
    *   **数学公式：** $\text{Exceed Rate} = \frac{\text{Number of responses with length} > L}{\text{Total number of responses}}$

4.  **Bug 率:**
    *   **概念定义：** 在代码生成任务中，生成的代码出现运行时错误或编译错误的比例。
    *   **数学公式：** $\text{Bug Rate} = \frac{\text{Number of buggy codes}}{\text{Total number of codes}}$

## 5.3. 对比基线
论文主要将 GDPO 与以下基线进行比较：
*   **GRPO:** 标准的群体相对策略优化算法，直接应用于多奖励求和场景。
*   **GRPO w/o std:** 移除了标准差归一化项的 GRPO 变体。这是为了验证“是否仅仅是因为归一化操作导致了问题”这一假设。实验证明，仅仅移除标准差并不能完全解决问题。

    ---

# 6. 实验结果与分析

## 6.1. 核心结果分析
总体而言，实验结果强有力地支持了 GDPO 的有效性。在所有任务中，GDPO 不仅收敛速度更快、更稳定，而且在各项指标上均取得了更优或相当的性能，特别是在平衡多个相互冲突的目标方面表现突出。

### 6.1.1. 工具调用任务
在工具调用任务中，模型需要同时优化“格式正确”和“功能正确”两个奖励。

以下是原文 Table 1 的结果，展示了在 BFCL-v3 基准上的表现：

| Model | Live Overall Acc ↑ | Multi Turn Overall Acc ↑ | Non-Live Overall Acc ↑ | Avg Acc ↑ | Correct Format ↑ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Qwen2.5-Instruct-1.5B | 37.89% | 0.12% | 15.63% | 17.88% | 4.74% |
| GRPO | 50.63% | 2.04% | 37.87% | 30.18% | 76.33% |
| GDPO | 55.36% | 2.50% | 40.58% | 32.81% | 80.66% |
| Qwen2.5-Instruct-3B | 63.57% | 1.38% | 30.75% | 31.90% | 58.37% |
| GRPO | 69.23% | 3.14% | 45.24% | 39.20% | 81.64% |
| GDPO | 71.22% | 4.59% | 46.79% | 40.87% | 82.23% |

**分析：**
*   GDPO 在 1.5B 和 3B 模型上均一致性地优于 GRPO。
*   在 1.5B 模型上，GDPO 的平均准确率比 GRPO 提升了约 2.7%，格式正确率提升了约 4.3%。
*   这表明 GDPO 更好地利用了多奖励信号，使模型在学会正确调用工具的同时，也更严格地遵守了输出格式。

    下图展示了训练过程中的奖励曲线，可以看出 GDPO 在格式和正确性奖励上都收敛到了更高的值：

    ![Figure 4 | Median and IQR reward curves across five runs of Qwen2.5-1.5B on the tool-calling task for GDPO, GRPO, and GRPO w/o std. GDPO consistently converges to higher correctness and format rewards, while GRPO w/o std matches correctness gains but fails to converge on the format reward.](images/4.jpg)
    *该图像是图表，展示了Qwen2.5-1.5B在工具调用任务中GDPO、GRPO和GRPO w/o std的格式奖励和正确性奖励分数的中位数和IQR区间。GDPO在格式奖励和正确性奖励上都显著优于GRPO，展示了较好的收敛性和训练稳定性。*

### 6.1.2. 数学推理任务
数学推理任务引入了“准确率”与“长度约束”的竞争。模型需要在保持高准确率的同时，学会生成简洁的推理过程。

以下是原文 Table 3 的结果，展示了在不同数学基准上的表现：

<table>
<thead>
<tr>
<th rowspan="2"></th>
<th rowspan="2" colspan="2"></th>
<th colspan="3">DeepSeek-R1-1.5B</th>
<th colspan="3">DeepSeek-R1-7B</th>
<th colspan="3">Qwen3-4B-Instruct</th>
</tr>
<tr>
<th></th>
<th>GRPO</th>
<th>GDPO</th>
<th>-</th>
<th>GRPO</th>
<th>GDPO</th>
<th></th>
<th>GRPO</th>
<th>GDPO</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="2">MATH</td>
<td>Acc ↑|</td>
<td>84.3%</td>
<td>83.6%</td>
<td>86.2%</td>
<td>93.6%</td>
<td>94.1%</td>
<td>93.9%</td>
<td>94.6%</td>
<td>93.9%</td>
<td>93.9%</td>
</tr>
<tr>
<td>Exceed ↓</td>
<td>35.0%</td>
<td>1.5%</td>
<td>0.8%</td>
<td>26.0%</td>
<td>0.5%</td>
<td>0.1%</td>
<td>11.3%</td>
<td>0.8%</td>
<td>0.1%</td>
</tr>
<tr>
<td rowspan="2">AIME</td>
<td>Acc ↑</td>
<td>29.8%</td>
<td>23.1%</td>
<td>29.4%</td>
<td>55.4%</td>
<td>50.2%</td>
<td>53.1%</td>
<td>63.7%</td>
<td>54.6%</td>
<td>56.9%</td>
</tr>
<tr>
<td>Exceed ↓</td>
<td>91.5%</td>
<td>10.8%</td>
<td>6.5%</td>
<td>85.6%</td>
<td>2.1%</td>
<td>0.2%</td>
<td>71.3%</td>
<td>2.5%</td>
<td>0.1%</td>
</tr>
<tr>
<td rowspan="2">AMC</td>
<td>Acc ↑</td>
<td>62.0%</td>
<td>64.5%</td>
<td>69.0%</td>
<td>82.9%</td>
<td>83.8%</td>
<td>84.0%</td>
<td>84.5%</td>
<td>85.2%</td>
<td>84.3%</td>
</tr>
<tr>
<td>Exceed ↓</td>
<td>67.5%</td>
<td>3.2%</td>
<td>2.3%</td>
<td>57.2%</td>
<td>0.6%</td>
<td>0.3%</td>
<td>33.9%</td>
<td>0.7%</td>
<td>0.1%</td>
</tr>
<tr>
<td rowspan="2">Minerva</td>
<td>Acc ↑|</td>
<td>38.41.%</td>
<td>43.5%</td>
<td>44.0%</td>
<td>49.8%</td>
<td>53.2%</td>
<td>53.8%</td>
<td>50.7%</td>
<td>52.4%</td>
<td>51.9%</td>
</tr>
<tr>
<td>Exceed ↓</td>
<td>51.4%</td>
<td>1.7%</td>
<td>0.3%</td>
<td>41.8%</td>
<td>0.2%</td>
<td>0.1%</td>
<td>9.1%</td>
<td>0.3%</td>
<td>0.1%</td>
</tr>
<tr>
<td rowspan="2">Olympiad</td>
<td>Acc ↑</td>
<td>44.1%</td>
<td>44.3%</td>
<td>46.6%</td>
<td>58.2%</td>
<td>60.2%</td>
<td>59.7%</td>
<td>65.7%</td>
<td>66.8%</td>
<td>67.5%</td>
</tr>
<tr>
<td>Exceed ↓</td>
<td>70.1%</td>
<td>2.6%</td>
<td>1.9%</td>
<td>60.6%</td>
<td>1.1%</td>
<td>0.4%</td>
<td>41.3%</td>
<td>1.6%</td>
<td>1.0%</td>
</tr>
</tbody>
</table>

**分析：**
*   **准确率：** GDPO 在大多数基准上（如 MATH, AIME, Olympiad）的准确率都高于或等于 GRPO。特别是在 DeepSeek-R1-1.5B 上，GDPO 的 AIME 准确率显著高于 GRPO (29.4% vs 23.1%)。
*   **长度控制：** 这是 GDPO 展现巨大优势的地方。GDPO 的 `Exceed` 比例极低（通常在 1% 以下），而 GRPO 虽然也能降低长度，但在某些情况下（如 DeepSeek-R1-1.5B 的 AIME 任务）仍然有较高的超出率（10.8%）。
*   **训练稳定性：** 下图展示了训练曲线。GRPO 在训练后期（约 400 步后）出现了正确性奖励下降和最大响应长度失控的现象，表明训练发生了部分坍缩。而 GDPO 则持续改进正确性，并稳定地控制响应长度。

    ![Figure 5 | Training behavior of GRPO and GDPO on DeepSeek-R1-1.5B across correctness reward, length reward, and maximum batch response length. Both methods rapidly maximize the length reward, briefly suppressing correctness, yet GDPO subsequently recovers it and surpasses GRPO. After roughly 400 steps, GRPO's correctness score declines and its length-constraint violations increase, as reflected by risingmaximum response lengths. In contrast, GDPO continues to improve correctness while steadily improving the control over response length.](images/5.jpg)
    *该图像是三个图表，展示了GRPO和GDPO在DeepSeek-R1-1.5B训练过程中的行为。左侧图表显示了正确性奖励与训练步骤的关系，GDPO在提升正确性上优于GRPO。中间图表展示了长度奖励与步骤的关系，GDPO稳定保持高水平。右侧图表展示最大响应长度与训练步骤的关系，GDPO有效控制响应长度，避免了GRPO的长度约束违规现象。*

### 6.1.3. 代码推理任务
代码任务进一步验证了 GDPO 在处理三个奖励时的通用性。

以下是原文 Table 5 的结果：

<table>
<thead>
<tr>
<th rowspan="3"></th>
<th rowspan="3"></th>
<th colspan="5">DeepSeek-R1-7B</th>
</tr>
<tr>
<th></th>
<th colspan="2">RPass + Rlength</th>
<th colspan="2">RPass + Rlength + RBug</th>
</tr>
<tr>
<th>-</th>
<th>GRPO2-obj</th>
<th>GDPO2-obj</th>
<th>GRPO3-obj</th>
<th>GDPO3-obj</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="3">Apps</td>
<td>Pass ↑ |</td>
<td>28.1%</td>
<td>67.2%</td>
<td>68.3%</td>
<td>68.1%</td>
<td>67.8%</td>
</tr>
<tr>
<td>Exceed ↓</td>
<td>73.9%</td>
<td>5.2%</td>
<td>5.0%</td>
<td>11.2%</td>
<td>8.5%</td>
</tr>
<tr>
<td>Bug ↓ |</td>
<td>32.9%</td>
<td>25.0%</td>
<td>23.5%</td>
<td>20.3%</td>
<td>18.8%</td>
</tr>
<tr>
<td rowspan="3">Codecontests</td>
<td>Pass ↑|</td>
<td>47.3%</td>
<td>63.2%</td>
<td>65.8%</td>
<td>65.6%</td>
<td>65.6%</td>
</tr>
<tr>
<td>Exceed ↓</td>
<td>83.0%</td>
<td>14.2%</td>
<td>14.3%</td>
<td>19.3%</td>
<td>15.8%</td>
</tr>
<tr>
<td>Bug ↓|</td>
<td>29.7%</td>
<td>14.1%</td>
<td>13.2%</td>
<td>3.9%</td>
<td>2.5%</td>
</tr>
<tr>
<td rowspan="3">Codeforces</td>
<td>Pass ↑ |</td>
<td>46.5%</td>
<td>68.1%</td>
<td>71.2%</td>
<td>69.5%</td>
<td>69.4%</td>
</tr>
<tr>
<td>Exceed ↓</td>
<td>82.8%</td>
<td>18.1%</td>
<td>18.4%</td>
<td>16.9%</td>
<td>13.6%</td>
</tr>
<tr>
<td>Bug ↓|</td>
<td>27.8%</td>
<td>7.0%</td>
<td>5.6%</td>
<td>2.5%</td>
<td>1.8%</td>
</tr>
<tr>
<td rowspan="3">Taco</td>
<td>Pass ↑ |</td>
<td>28.1%</td>
<td>45.1%</td>
<td>48.4%</td>
<td>44.4%</td>
<td>45.1%</td>
</tr>
<tr>
<td>Exceed ↓</td>
<td>78.0%</td>
<td>11.8%</td>
<td>10.8%</td>
<td>14.7%</td>
<td>10.6%</td>
</tr>
<tr>
<td>Bug ↓|</td>
<td>48.9%</td>
<td>37.7%</td>
<td>36.2%</td>
<td>30.0%</td>
<td>28.0%</td>
</tr>
</tbody>
</table>

**分析：**
*   在三目标设置（GRPO3-obj vs GDPO3-obj）下，GDPO 在保持相似 Pass 率的同时，显著降低了 Exceed 率和 Bug 率。
*   例如在 Codeforces 上，GDPO3-obj 的 Bug 率仅为 1.8%，远低于 GRPO3-obj 的 2.5%。
*   这证明了 GDPO 在更复杂的多目标场景下依然能够有效地平衡各项指标。

## 6.2. 消融实验/参数分析

### 6.2.1. GRPO w/o std 的效果
论文测试了移除标准差归一化项的 GRPO 变体。理论上，这能增加优势的区分度。
*   **结果：** 虽然在正确性奖励上有所提升，但它在格式奖励上完全失败（收敛到 0%）。
*   **结论：** 单纯移除归一化项并不能解决 GRPO 的根本缺陷，反而可能引入不稳定性。GDPO 的解耦归一化是更优的解决方案。

### 6.2.2. 奖励权重与条件化奖励的效果
论文探讨了如何处理“长度奖励”（容易）和“正确性奖励”（难）之间的优先级。
*   **仅调整权重：** 即使降低长度奖励的权重，模型依然倾向于优先满足长度约束。只有当权重差异极大时（如 0.25 vs 1.0），效果才显现。
*   **条件化奖励：** 将长度奖励建立在正确性奖励之上（即只有答对了才检查长度），效果显著更好。
*   **结论：** 当奖励难度差异较大时，简单的加权机制往往失效，而基于逻辑的条件化奖励能更可靠地引导模型优化高优先级目标。

    ---

# 7. 总结与思考

## 7.1. 结论总结
本文针对多奖励强化学习中直接应用 GRPO 导致的“奖励信号坍缩”问题，提出了 GDPO 算法。通过将归一化操作从“聚合后”移至“聚合前”，GDPO 成功保留了不同奖励组合之间的细微差异，从而提供了更高分辨率的训练信号。实验表明，GDPO 在工具调用、数学推理和代码推理等多个任务上，均显著优于 GRPO，不仅提升了各项指标的性能，还极大地改善了训练的稳定性和收敛速度。此外，论文还提供了关于如何处理不同优先级奖励的实用建议。

## 7.2. 局限性与未来工作
*   **局限性：** 论文主要在相对较小的模型（1.5B - 7B）上进行了验证。GDPO 在超大规模模型（如 70B+）上的表现和计算开销尚未在文中详细探讨。此外，GDPO 需要对每个奖励维度分别计算统计量，虽然计算量增加不大，但在奖励维度极多时可能会有一定的开销。
*   **未来工作：** 论文暗示可以进一步探索更复杂的奖励聚合函数，或者将 GDPO 与其他先进的 RL 技术（如 PPO 的变体）结合。此外，如何自动学习奖励权重或条件化逻辑，而不是人工设定，也是一个有趣的方向。

## 7.3. 个人启发与批判
这篇论文给我最大的启发在于：**有时候，最强大的改进来自于对基础假设的重新审视，而非堆砌复杂的新模块。**
*   大家都在默认使用 GRPO 做多奖励优化时，作者停下来问了一句“为什么？”，并发现了一个简单的数学缺陷。GDPO 的修改非常小（只是改变了归一化的顺序），但效果却立竿见影。这体现了“第一性原理”思考的重要性。
*   **批判性思考：** 虽然 GDPO 解决了优势坍缩问题，但它本质上仍然是一个线性加权聚合的框架。如果不同奖励之间存在复杂的非线性交互关系（例如，只有当格式正确时，内容正确才有意义），简单的线性聚合可能仍然不是最优解。此外，GDPO 依赖于组内采样，如果组内样本方差本身很小，归一化可能会放大噪声。在实际应用中，如何设置合适的组大小 $G$ 以及如何处理极端异常值，可能需要更细致的调优。