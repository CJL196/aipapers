# 1. 论文基本信息
## 1.1. 标题
论文标题为 *Mem-T: Densifying Rewards for Long-Horizon Memory Agents*，核心主题是解决长视野记忆智能体训练中的奖励稀疏问题，提出了基于奖励密集化的自主记忆智能体框架`Mem-T`和对应的训练方法`MoT-GRPO`。

## 1.2. 作者
作者团队为：Yanwei Yue<sup>1</sup>、Boci Peng<sup>1</sup>、Xuanbo Fan<sup>1</sup>、Jiaxin Guo<sup>1</sup>、Qiankun Li<sup>2†</sup>、Yan Zhang<sup>1†</sup>，隶属机构分别为北京大学（Peking University）和南洋理工大学（Nanyang Technological University），研究方向聚焦大语言模型智能体与记忆系统领域。

## 1.3. 发表期刊/会议
该论文目前为arXiv预印本，尚未正式发表在期刊或会议。

## 1.4. 发表年份
预印本发布时间为2026年1月。

## 1.5. 摘要
现有自主记忆智能体能够内生管理记忆的处理、存储和检索，相比传统预定义流程的方法拥有更好的自主性和适应性，但训练范式存在明显缺陷：智能体需要完成长序列的记忆操作后才能获得稀疏、延迟的奖励，阻碍了记忆管理策略的真正端到端优化。为解决该问题，本文提出`Mem-T`，一个对接轻量分层记忆数据库的自主记忆智能体，支持对流式输入的动态更新和多轮检索；进一步提出`MoT-GRPO`，一种树引导的强化学习框架，通过记忆操作树反向传播和事后信用分配，将稀疏的终端反馈转换为密集的步级监督，实现记忆构建和检索的联合优化。大量实验证明：Mem-T性能超过A-Mem、Mem0等现有框架最多14.92%，同时更经济，处在更优的精度-效率帕累托前沿，相比GAM在不损失性能的前提下，每个查询的推理词元减少约24.45%。

## 1.6. 原文链接
预印本链接：https://arxiv.org/abs/2601.23014，PDF链接：https://arxiv.org/pdf/2601.23014，发布状态为预印本。

# 2. 整体概括
## 2.1. 研究背景与动机
大语言模型驱动的AI智能体受限于有限的上下文窗口，在长周期多轮交互中存在长期不一致、上下文遗忘的问题，因此记忆系统成为现代智能体系统的核心组件。
记忆系统的发展分为两个阶段：
1. 早期框架（如MemGPT、Mem0、A-Mem）依赖手工提示和启发式规则，性能被基模型能力和人类先验限制，容易得到次优结果；
2. 近期可训练记忆智能体（如Memory-R1、Mem-α）使用强化学习训练大语言模型得到自适应记忆管理策略，将记忆管理从静态指令遵守转换为自适应策略优化问题，是范式层面的进步。

   但现有可训练方法存在核心缺陷：**长视野下的时间信用分配问题**——在记忆任务中，智能体可能在百万词元上下文、数百轮交互中执行数百个记忆操作后，才能得到仅基于最终问答准确率的稀疏二元奖励，现有方法将稀疏终端奖励平摊给所有记忆操作，没有过程级的准确归因，导致整个记忆操作轨迹无法有效优化。

本文的核心研究问题是：如何实现全可训练的记忆智能体框架，联合优化记忆构建和检索，获得密集奖励和准确的过程级归因？创新切入点是：利用记忆操作树组织记忆检索过程，将最终奖励从叶子节点反向传播给每个中间节点生成密集监督，再通过事后信用分配将下游信号回传给上游的记忆构建操作，实现全流程的端到端优化。

## 2.2. 核心贡献/主要发现
本文的核心贡献可以总结为三点：
1. **统一记忆框架**：提出Mem-T，一个分层架构的自主记忆管理智能体，整合了工作记忆、事实记忆、经验记忆和原始记忆，覆盖了记忆从形成、演化到检索的全生命周期，由智能体自主编排所有操作。
2. **树引导优化范式**：提出MoT-GRPO，基于记忆操作树的优化范式，通过节点级奖励反向传播和事后信用分配解决了长视野下的时间信用分配问题，将稀疏终端奖励转换为中间操作的密集监督，实现了记忆形成、演化、检索的联合优化。
3. **验证了优异性能**：在四个基准上的 comprehensive 评估证明，Mem-T在域内和域外任务都达到了最先进性能，同时拥有更优的帕累托效率，相比基线最多提升14.92%的F1分数，同时减少24.45%的推理词元开销。

# 3. 预备知识与相关工作
## 3.1. 基础概念
对初学者需要掌握的核心基础概念解释如下：
- <strong>记忆智能体 (Memory Agent)</strong>：不同于传统依赖预定义记忆处理流程的记忆系统，能够自主内生地管理记忆的处理、存储、检索全过程，相比启发式方法拥有更好的自主性和环境适应性。
- <strong>长视野任务 (Long-Horizon Task)</strong>：需要智能体执行多步（通常上百步）交互/操作后才能得到最终结果的任务，本文中特指处理包含数百轮对话、数万以上词元的长输入，最终回答问题的任务。
- <strong>稀疏奖励 (Sparse Reward)</strong>：强化学习中的经典问题，只有任务最终完成后才能获得奖励，所有中间步骤都没有监督信号，导致模型很难学习到正确的策略，长轨迹下该问题尤为严重。
- <strong>时间信用分配 (Temporal Credit Assignment)</strong>：强化学习的核心问题，指如何将最终获得的总奖励合理分配给轨迹中每个中间步骤的动作，判断哪些动作对最终结果有正向/负向贡献，长轨迹下分配难度陡增。
- **GRPO (Group Relative Policy Optimization)**：DeepSeek提出的适合大语言模型的强化学习优化算法，相比传统PPO不需要单独训练价值网络，通过组内相对优势计算优化策略，大幅降低了计算开销。

## 3.2. 前人工作
前人工作可以分为两类：记忆智能体架构和记忆智能体的强化学习。
### 3.2.1 记忆智能体架构
记忆智能体架构从早期的启发式方法逐步发展到可训练方法：
- 早期启发式方法：以MemGPT、Mem0、A-Mem为代表，依赖手工设计的提示和启发式规则，使用冻结的大语言模型操作预定义的记忆结构，性能被基模型的指令跟随能力和人类先验限制，容易出现次优结果。
- 近期可训练方法：以Memory-R1、Mem-α、MemTool为代表，使用强化学习训练大语言模型得到自适应记忆管理策略，将记忆管理重新定义为自适应策略优化问题，是范式层面的进步。

### 3.2.2 记忆智能体的强化学习
强化学习在记忆智能体中的应用分为三个方向：
1. 工作记忆：优化单任务内执行上下文的自主管理，多用于深度研究、网页浏览等任务；
2. 长期事实记忆：优化记忆管理的不同阶段，比如Memory-R1侧重记忆演化，Mem-α侧重形成和演化，MemSearcher侧重检索工具的使用；
3. 长期经验记忆：优化技能的获取、提炼和重复使用，比如LightSearcher、MemRL。

   作者对比了现有方法的功能覆盖，如下表：
以下是原文 Table 1 不同记忆智能体系统的对比：

<table>
<thead>
<tr>
<th rowspan="2">Method</th>
<th colspan="3">Functions</th>
<th colspan="3">Operations</th>
<th rowspan="2">Proc. Attr.</th>
</tr>
<tr>
<td>Fact.</td>
<td>Exp.</td>
<td>Work.</td>
<td>Form.</td>
<td>Evol.</td>
<td>Retr.</td>
<td></td>
</tr>
</thead>
<tbody>
<tr>
<td>MemAgent</td>
<td>×</td>
<td>×</td>
<td>✓</td>
<td>✓</td>
<td>✓</td>
<td>×</td>
<td>×</td>
</tr>
<tr>
<td>Context-Folding</td>
<td>×</td>
<td>×</td>
<td>✓</td>
<td>✓</td>
<td>✓</td>
<td>×</td>
<td>×</td>
</tr>
<tr>
<td>Memory-R1</td>
<td>✓</td>
<td>×</td>
<td>×</td>
<td>×</td>
<td>✓</td>
<td>✓</td>
<td>×</td>
</tr>
<tr>
<td>Mem-α</td>
<td>✓</td>
<td>×</td>
<td>✓</td>
<td>✓</td>
<td>✓</td>
<td>×</td>
<td>×</td>
</tr>
<tr>
<td>MemSearcher</td>
<td>✓</td>
<td>×</td>
<td>×</td>
<td>×</td>
<td>×</td>
<td>✓</td>
<td>×</td>
</tr>
<tr>
<td>LightSearcher</td>
<td>×</td>
<td>✓</td>
<td>×</td>
<td>✓</td>
<td>×</td>
<td>✓</td>
<td>×</td>
</tr>
<tr>
<td>Mem-T</td>
<td>✓</td>
<td>✓</td>
<td>✓</td>
<td>✓</td>
<td>✓</td>
<td>✓</td>
<td>✓</td>
</tr>
</tbody>
</table>

符号说明：×=不包含，✓=包含，Proc. Attr.=过程级归因。可以看到Mem-T是唯一一个覆盖所有功能、所有操作，同时支持过程级归因的方法。

## 3.3. 技术演进
记忆智能体领域的技术演进脉络为：
`固定启发式规则 → 单阶段可训练记忆管理 → 全生命周期可训练 → 全生命周期可训练+过程级归因`，本文工作属于最后一个阶段，解决了之前所有方法都没有解决的长视野稀疏奖励和过程归因问题，推动该领域向完全端到端可训练的方向发展。

## 3.4. 差异化分析
本文和现有方法的核心区别：
1. 功能覆盖：现有方法最多只覆盖部分记忆功能和操作，本文覆盖从形成、演化到检索的全生命周期，同时包含事实、经验、工作、原始四种记忆模块，功能最完整；
2. 训练范式：现有方法都无法解决长视野下的稀疏奖励问题，只能将终端稀疏奖励平摊给所有操作，没有准确的过程级归因，本文通过记忆操作树反向传播和事后信用分配，将稀疏奖励转换为每个步骤的密集监督，是第一个实现全流程联合优化的方法。

# 4. 方法论
## 4.1. 方法原理
核心思想：针对长视野记忆任务的稀疏奖励问题，将检索过程的所有操作组织为记忆操作树，从叶子节点（最终结果）将奖励反向传播给每个中间节点，为每个检索操作生成密集监督；再通过事后信用分配，将下游检索获得的优势信号回传给上游的记忆构建操作，为构建操作提供监督，从而实现记忆构建和检索全流程的端到端优化，从根本上解决奖励稀疏和信用分配模糊的问题。

## 4.2. Mem-T 工作流
### 4.2.1 分层记忆定义
Mem-T处理连续输入流 $X = \{ x_1, x_2, \dots, x_T \}$，每个时间步$t$（处理输入块$x_t$）维护分层记忆状态$\mathcal{M}_t$：
$$
\mathcal { M } _ { t } = \langle \mathcal { M } _ { t } ^ { \mathrm { w o r k } } , \mathcal { M } _ { t } ^ { \mathrm { f a c t } } , \mathcal { M } _ { t } ^ { \mathrm { e x p } } , \mathcal { M } _ { t } ^ { \mathrm { r a w } } \rangle \tag{1}
$$
符号解释：
- $\mathcal{M}_{t}^{\mathrm{work}}$：**工作记忆**，每个步骤迭代更新当前会话的简洁摘要，维护任务内的时间连贯性；
- $\mathcal{M}_{t}^{\mathrm{fact}}$：**事实记忆**，存储陈述性知识，每个单元格式为 $m_{i}^{\mathrm{fact}} = (f_i, t_i^{\mathrm{start}}, t_i^{\mathrm{end}})$，其中$f_i$是具体事实，$[t_i^{\mathrm{start}}, t_i^{\mathrm{end}}]$是该事实的有效时间窗口；
- $\mathcal{M}_{t}^{\mathrm{exp}}$：**经验记忆**，存储过程性知识，每个单元格式为 $m_{j}^{\mathrm{exp}} = (e_j, t_j^{\mathrm{start}}, t_j^{\mathrm{end}})$，其中$e_j$是具体策略/经验；
- $\mathcal{M}_{t}^{\mathrm{raw}}$：**原始记忆**，归档所有原始输入数据，每个单元格式为 $m_{l}^{\mathrm{raw}} = (x_l, t_l^{\mathrm{raw}})$，$x_l$是原始输入块。

  所有记忆单元都绑定了有效时间窗口，支持对时间敏感信息的正确管理。

### 4.2.2 记忆操作流水线
Mem-T的交互分为两个阶段：**连续记忆构建**和**按需记忆检索**。

#### 阶段1：连续记忆构建
处理输入$x_t$时，首先通过**记忆形成策略**$\pi_{\mathrm{form}}$生成新的记忆候选，形成动作空间为：
$\mathcal{A}_{\mathrm{form}} = \{ \mathrm{CrtFact}, \mathrm{CrtExp}, \mathrm{CrtRaw}, \mathrm{UpdWork} \}$，分别对应创建事实记忆、创建经验记忆、创建原始记忆、更新工作记忆。

形成过程的定义为：
$$
\begin{array} { r l r } & { } & { a _ { \mathrm { f o r m } } \sim \pi _ { \mathrm { f o r m } } ( \cdot | x _ { t } , M _ { t } ^ { \mathrm { w o r k } } ) , \quad a _ { \mathrm { f o r m } } \subseteq \mathcal { A } _ { \mathrm { f o r m } } , } \\ & { } & { M _ { t } ^ { \mathrm { c a n d } } = \{ m \mid m = \mathrm { E x e c u t e } ( o p ) , \forall o p \in a _ { \mathrm { f o r m } } \} , } \end{array}\tag{3}
$$
符号解释：$a_{\mathrm{form}}$是从形成策略采样得到的动作集合，$M_{t}^{\mathrm{cand}}$是从当前输入提取出的候选记忆集合，$\mathrm{Execute}(op)$表示执行动作`op`生成对应的记忆单元。

得到候选记忆后，对每个候选$m \in M_{t}^{\mathrm{cand}}$，通过**记忆演化策略**$\pi_{\mathrm{evol}}$将其整合到当前记忆库$\mathcal{M}_t$中，演化动作空间为$\mathcal{A}_{\mathrm{evol}} = \{ \mathrm{ADD}, \mathrm{UPDATE}, \mathrm{DELETE}, \mathrm{IGNORE} \}$，分别对应添加新记忆、更新已有记忆、删除错误/过期记忆、忽略冗余记忆。

演化后得到新增记忆集合$\Delta^+$和删除记忆集合$\Delta^-$：
$$
\begin{array} { r l } & { \Delta ^ { + } = \{ m | a _ { \mathrm { e v o l } } = \mathrm { A D D } \} \cup \{ m _ { \mathrm { r e f i n e d } } | a _ { \mathrm { e v o l } } = \mathrm { U P D A T E } \} , } \\ & { \Delta ^ { - } = \{ m _ { \mathrm { t a r g e t } } | a _ { \mathrm { e v o l } } = \mathrm { D E L E T E } \} \cup \{ m _ { \mathrm { o l d } } | a _ { \mathrm { e v o l } } = \mathrm { U P D A T E } \} . } \end{array}\tag{4}
$$

更新后的记忆库为：
$$
\ M _ { t + 1 } = ( M _ { t } \setminus \Delta ^ { - } ) \cup \Delta ^ { + } .\tag{5}
$$

#### 阶段2：按需记忆检索
当查询$q$到来时，Mem-T通过多轮顺序检索获取相关信息，**检索策略**$\pi_{\mathrm{retr}}$的动作空间为：
$$
\mathcal { A } _ { \mathrm { r e t r } } = \{ \mathtt { S e a r c h } ( r , \mathrm { k e y } , \mathrm { t o p k } ) \ | \ r \in \mathcal { M } _ { t } \} \cup \{ \mathrm { F i n i s h } \} ,\tag{6}
$$
符号解释：$\mathrm{Search}(r, key, topk)$表示检索类型为$r$的记忆，检索关键词为`key`，返回topk个最相关结果；$\mathrm{Finish}$表示检索到足够信息，终止检索生成最终答案。

检索是序贯决策过程，每个步骤$k$，基于查询$q$和历史上下文$h_{k-1}$（包含已检索的相关记忆集合$\mathcal{M}_{k-1}^{\mathrm{rel}}$和当前推理状态$z_{k-1}$）采样动作：
$$
a _ { k } \sim \pi _ { \mathrm { r e t r } } ( \cdot \mid q , M _ { t } , h _ { k - 1 } ) , \quad a _ { k } \in \mathcal { A } _ { \mathrm { r e t r } } .\tag{7}
$$

迭代过程中不断积累相关记忆集合$\mathcal{M}^{\mathrm{rel}}$，直到采样到$\mathrm{Finish}$动作，然后生成最终答案：$y \sim P_{\theta}(\cdot | q, M^{\mathrm{rel}})$。

Mem-T的整体架构如下图：

![Figure 2 | The overall framework of our proposed Mem-T.](images/2.jpg)
*该图像是图示，展示了Mem-T的整体框架，分为记忆构建和记忆检索两部分。记忆构建使用动态更新机制，通过操作树进行高效的记忆管理，而记忆检索则通过迭代查询实现信息获取。公式 $J(\theta) = E_{\pi}D(\hat{r}, 0) + \sum_{t} \sum_{i \in \mathcal{T}} \frac{1}{|\mathcal{T}|} \sum_{v \in \mathcal{V}_{t}} L(\phi)$ 用于优化记忆管理过程。*

## 4.3. MoT-GRPO 用于记忆检索
为解决长视野检索的稀疏奖励问题，MoT-GRPO分为四个步骤：记忆操作树构建、节点级奖励反向传播、双尺度优势估计、优化目标。

### 4.3.1 记忆操作树构建
为了生成有效推演同时获得密集中间信号，使用**迭代分支推演**构建记忆操作树（MoT）。每个树节点定义为$\nu = \langle a_{retr}, h \rangle$，表示一个具体的检索动作$a_{retr}$和对应的推理上下文$h$。

每个查询初始化$G$个独立的MoT$\{ \mathcal{T}_0^{(i)} \}_{i=1}^G$，每个树初始包含一个从根状态（根状态为$(q, \mathcal{M}_t, h_0 = \emptyset)$）完整推演得到的种子轨迹：
$$
\mathcal { T } _ { 0 } ^ { ( i ) } = \{ \tau ^ { ( i ) } \} , \quad i = 1 , \dots , G
$$
$$
\tau ^ { ( i ) } = ( \nu _ { 1 } ^ { ( i ) } , \nu _ { 2 } ^ { ( i ) } , \ldots , \nu _ { L _ { i } } ^ { ( i ) } ) , \mathrm { w h e r e } \nu _ { k } ^ { ( i ) } = \langle a _ { k } ^ { ( i ) } , h _ { k } ^ { ( i ) } \rangle .\tag{8}
$$

之后进行$M$轮扩展，每轮$j \in \{1,...,M\}$，从当前树$\mathcal{T}_{j-1}^{(i)}$随机采样$N_\nu$个非终端枢轴节点$\{ \nu_n^* \}_{n=1}^{N_\nu}$，对每个枢轴节点，从当前策略重新推演生成分支轨迹，然后嫁接到原树上：
$$
\begin{array} { r } { \tau _ { \mathrm { b r a n c h } } \sim \pi _ { \mathrm { r e t r } } ( \cdot \mid q , M _ { t } , h _ { \nu ^ { * } } ) , } \\ { \tau _ { \mathrm { n e w } } = \mathrm { P a t h } ( \nu ^ { * } ) \oplus \tau _ { \mathrm { b r a n c h } } . } \end{array}\tag{9}
$$
$M$轮扩展完成后得到最终的$G$个记忆操作树。

### 4.3.2 节点级奖励反向传播
不只用稀疏的终端奖励，而是给每个节点分配密集奖励$R(\nu)$，结合即时检索质量和未来期望成功概率：
$$
R ( \nu ) = \mathbb { I } _ { \mathrm { f m t } } ( \nu ) \cdot ( \alpha \cdot \mathrm { E v i d } ( \nu ) + \mathrm { P e r f o r m } ( \nu ) )\tag{10}
$$
符号解释：
- $\mathbb{I}_{\mathrm{fmt}}(\nu)$：二值有效掩码，动作格式合法则为1，否则为0，用于过滤格式错误的工具调用；
- $\mathrm{Evid}(\nu)$：即时证据密度，即当前节点检索到的相关记忆中，真实标注证据的占比，衡量当前检索步骤的即时质量；
- $\mathrm{Perform}(\nu)$：节点的期望终端性能，叶子节点（最终步骤）的性能就是最终回答的质量（F1或准确率），内部节点的性能是所有子节点性能的平均值：
  $$
\mathrm { P e r f o r m } ( \nu ) = \left\{ \begin{array} { l l } { \mathrm { F 1 } ( \nu ) , } & { \nu \in \mathcal { V } _ { \mathrm { l e a f } } , } \\ { \frac { 1 } { | \mathrm { Ch } ( \nu ) | } \displaystyle \sum _ { u \in \mathrm { Ch } ( \nu ) } \mathrm { P e r f o r m } ( u ) , } & { \mathrm { o t h e r w i s e } . } \end{array} \right.
$$

通过这种方式，奖励从叶子节点反向传播到根节点，每个中间检索步骤都获得了对应的密集奖励，解决了中间步骤没有监督的问题。

### 4.3.3 双尺度优势估计
为了实现准确的信用分配，在树内和树间两个尺度计算优势：
1. <strong>树内优势$A_{\mathrm{intra}}(\nu)$</strong>：衡量同一个树内节点的相对质量，用当前树所有节点的奖励均值和标准差标准化：
   $$
A _ { \mathrm { i n t r a } } ( \nu ) = \frac { R ( \nu ) - \mu _ { \mathrm { i n t r a } } ^ { ( i ) } } { \sigma _ { \mathrm { i n t r a } } ^ { ( i ) } + \epsilon }\tag{11}
$$
其中$\mu_{\mathrm{intra}}^{(i)}$是第$i$个树的节点奖励均值，$\sigma_{\mathrm{intra}}^{(i)}$是标准差，$\epsilon$是平滑项避免除零。

2. <strong>树间优势$A_{\mathrm{inter}}(\nu)$</strong>：衡量全局范围内节点的相对质量，用所有树所有节点的奖励均值和标准差标准化：
   $$
A _ { \mathrm { i n t e r } } ( \nu ) = \frac { R ( \nu ) - \mu _ { \mathrm { g l o b a l } } } { \sigma _ { \mathrm { g l o b a l } } + \epsilon }\tag{12}
$$

最终优势为两个优势的和：
$$
A _ { \mathrm { t o t a l } } ( \nu ) = A _ { \mathrm { i n t r a } } ( \nu ) + A _ { \mathrm { i n t e r } } ( \nu ) .\tag{13}
$$

这个设计的优势：树内优势支持相同上下文的局部比较，能够有效识别对最终结果影响最大的关键节点；树间优势鼓励跨树竞争，引导优化向全局高质量的方向发展。

### 4.3.4 优化目标
遵循GRPO范式，使用双尺度优势优化检索策略$\pi_\theta$，最大化以下目标：
$$
\mathcal { J } ( \theta ) = \mathbb { E } _ { q \sim \mathcal { D } } \left[ \frac { 1 } { G } \sum _ { i = 1 } ^ { G } \frac { 1 } { | \mathcal { T } ^ { ( i ) } | } \sum _ { \nu \in \mathcal { T } ^ { ( i ) } } \left( \mathcal { L } _ { \mathrm { c l i p } } - \beta \mathbb { D } _ { \mathrm { K L } } \left( \pi _ { \theta } | | \pi _ { \mathrm { r e f } } \right) \right) \right]\tag{14}
$$
符号解释：
- $\mathcal{D}$是训练数据集，$G$是每个查询生成的树数量，$|\mathcal{T}^{(i)}|$是第$i$个树的节点总数；
- $\pi_{\mathrm{ref}}$是参考策略，KL惩罚项$\beta \mathbb{D}_{\mathrm{KL}}$防止更新后的策略偏离参考策略过多，避免奖励黑客问题；
- $\mathcal{L}_{\mathrm{clip}}$是PPO风格的剪裁目标，概率比$\rho_{\nu,t}(\theta) = \pi_{\theta}(a_{\nu,t} | \cdot) / \pi_{\theta_{\mathrm{old}}}(a_{\nu,t} | \cdot)$，剪裁防止更新步长过大，保证训练稳定：
  $$
\mathcal { L } _ { \mathrm { c l i p } } = \operatorname* { m i n } \left( \rho _ { v , t } ( \theta ) A _ { \mathrm { t o t a l } } ( \nu ) , \mathrm { c l i p } ( \rho _ { v , t } ( \theta ) , 1 \pm \epsilon ) A _ { \mathrm { t o t a l } } ( \nu ) \right)\tag{15}
$$

## 4.4. MoT-GRPO 用于记忆构建
记忆构建操作在上游，通常几百个步骤之后才会在下游查询获得奖励，而且大多数查询不依赖特定的构建操作，信用分配歧义比检索更严重，因此本文使用**事后信用分配**，将下游检索的优势信号回传给上游的构建操作。

### 4.4.1 事后信用分配
假设一个记忆操作$a_{\mathrm{mem}}$处理源输入轮次$X_{\mathrm{src}}$生成记忆条目$m$，对于查询$q$，其真值证据为$X_{\mathrm{evi}}^q$，则该操作的事后得分$S(a_{\mathrm{mem}})$为所有终端叶子节点的优势加权和：
$$
S ( a _ { \mathrm { m e m } } ) = \frac { 1 } { | \mathcal { V } _ { \mathrm { l e a v e s } } | } \sum _ { \nu _ { L } \in \mathcal { V } _ { \mathrm { l e a v e s } } } A _ { \mathrm { t o t a l } } ( \nu _ { L } ) \cdot \varrho ( a _ { \mathrm { m e m } } , \nu _ { L } )\tag{16}
$$

信用系数$\varrho$整合两个不同的信号：
$$
\varrho ( a _ { \mathrm { m e m } } , \nu _ { L } ) = \underbrace { \mathbb { I } ( X _ { \mathrm { s r c } } \cap X _ { \mathrm { e v i } } ^ { q } \neq \varnothing ) } _ { \mathrm { E v i d e n c e ~ A l i g n m e n t ~ G a t e } } + \lambda \cdot \underbrace { \mathbb { I } ( m \in \mathcal { M } _ { \nu _ { L } } ) } _ { \mathrm { R e t r i e v a l ~ T r a c e ~ G a t e } }\tag{17}
$$
符号解释：
- **证据对齐门**：如果源输入包含查询需要的真值证据，就给这个操作分配信用，核心逻辑是：成功推理的根源是正确地将真值证据转换为记忆，因此最终答案的优势可以用来评估源步骤构建操作的质量；
- **检索轨迹门**：如果生成的记忆$m$实际出现在终端检索结果中，就给该操作分配信用，权重$\lambda=0.1$，捕捉记忆对实际推理的功能贡献；
- 该设计的泛化性：当没有真值证据时，自动依赖检索轨迹门，仍然可以正常工作。

### 4.4.2 策略优化
首先通过基于排名的采样构建高质量训练集$\mathcal{D}_{\mathrm{mem}}^*$：先过滤掉格式无效的工具调用，然后对每个操作类别的所有候选动作按事后得分$S(a_{\mathrm{mem}})$排序，只保留前50%的动作作为专家示范，之后通过最大化对数似然训练构建策略（包含$\pi_{\mathrm{form}}$和$\pi_{\mathrm{evol}}$），优化目标为：
$$
\mathcal { L } _ { \mathrm { O f f } } ( \theta ) = - \mathbb { E } _ { ( x , a _ { \mathrm { m e m } } ) \sim \mathcal { D } _ { \mathrm { m e m } } ^ { * } } \left[ \log \pi _ { \theta } ( a _ { \mathrm { m e m } } \mid x , \mathcal { M } _ { t } ) \right] .\tag{18}
$$
通过这种方式，下游MoT-GRPO学习到的事后知识被蒸馏到上游的记忆构建策略中，实现了全流程的优化。

# 5. 实验设置
## 5.1. 数据集
本文在四个具有挑战性的长上下文基准上评估方法，覆盖不同类型的长视野记忆任务：
1. **LoCoMo**：面向长周期对话记忆评估的基准，包含10个扩展对话，每个对话平均600轮、约16K词元，问题分为单跳、多跳、开放域、时间推理四类，本文遵循标准设置，使用1:1:8的训练/验证/测试分割，不使用对抗问题。
2. **LongMemEval**：专门测试大模型聊天助手长期交互记忆的基准，包含500个手工标注问题，嵌入在可扩展的聊天历史中，本文使用LONGMEMEVALS配置，每个问题对应约115K词元的上下文。
3. **HotpotQA**：经典多跳推理基准，本文遵循现有工作的设置，将金标准支持文档嵌入到400个无关维基文档中，合成总长度56K词元的长上下文输入，测试长范围检索和推理能力。
4. **NarrativeQA**：长叙事阅读理解基准，测试模型对长文本的全局理解能力，要求整合全文信息回答问题，本文随机采样10个长文档和对应的298个问答对进行评估。

   选择这些数据集的原因：覆盖了对话问答、多跳开放域问答、长叙事阅读理解等不同类型的长视野记忆任务，能够全面验证方法的性能和跨域泛化能力。

## 5.2. 评估指标
本文使用三类评估指标，分别解释如下：
### 5.2.1 F1分数
- **概念定义**：F1分数是精确率和召回率的调和平均，同时衡量预测结果的准确性和完整性，取值范围为0~1，数值越高代表性能越好，是问答和信息提取任务最常用的评估指标。
- **数学公式**：
  $$
F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}
$$
$$
Precision = \frac{TP}{TP + FP}, \quad Recall = \frac{TP}{TP + FN}
$$
- **符号解释**：
  - `TP`：真正例，即预测正确的匹配数量；
  - `FP`：假正例，即预测错误的匹配数量；
  - `FN`：假负例，即漏检的正确匹配数量；
  - 精确率(Precision)衡量预测结果中正确结果的比例，召回率(Recall)衡量所有正确结果中被检出的比例。

### 5.2.2 BLEU-1
- **概念定义**：BLEU原本用于机器翻译评估，现在也广泛用于问答任务，衡量生成答案和真值答案的n元组重叠程度，BLEU-1就是1元组（单字/单词）的重叠度，取值范围0~1，数值越高代表生成结果和真值越匹配。
- **数学公式**：
  $$
BLEU-1 = BP \times \frac{Count_{match}(1-gram)}{Count_{candidate}(1-gram)}
$$
$$
BP = \exp\left(\min\left(0, 1 - \frac{len_{reference}}{len_{candidate}}\right)\right)
$$
- **符号解释**：
  - $Count_{match}(1-gram)$：候选答案和真值中重叠的1元组数量；
  - $Count_{candidate}(1-gram)$：候选答案中总的1元组数量；
  - `BP`是 brevity惩罚项，惩罚过短的生成结果，$len_{reference}$是真值长度，$len_{candidate}$是候选答案长度。

### 5.2.3 准确率 (Accuracy)
- **概念定义**：衡量正确回答的问题占总问题的比例，取值范围0~1，数值越高代表性能越好。
- **数学公式**：
  $$
Acc = \frac{\text{正确回答的问题数量}}{\text{总问题数量}}
$$

## 5.3. 对比基线
本文将方法和两类代表性基线对比：
1. **无训练基线**：包含Vanilla（无记忆的原生大模型）、RAG（检索增强生成）、MemGPT、MemoryBank、Mem0、LightMem、A-Mem、GAM，覆盖了所有主流的无训练记忆系统；
2. **已训练基线**：包含MEM1、MemAgent、Memory-R1-PPO、Memory-R1-GRPO、Mem-α，覆盖了所有现有可训练记忆智能体。

   所有基线都使用官方实现和发布参数，保证比较的公平性。

# 6. 实验结果与分析
## 6.1. 核心结果分析
### 6.1.1 域内（LoCoMo）结果
以下是原文 Table 2 LoCoMo基准上的完整性能对比：

<table>
<thead>
<tr>
<th rowspan="2">Method</th>
<th rowspan="2">Base LLM</th>
<th colspan="2">Single-Hop</th>
<th colspan="2">Multi-Hop</th>
<th colspan="2">Temporal</th>
<th colspan="2">Open Domain</th>
<th colspan="2">Overall</th>
</tr>
<tr>
<th>F1↑</th>
<th>B1↑</th>
<th>F1↑</th>
<th>B1↑</th>
<th>F1↑</th>
<th>B1↑</th>
<th>F1↑</th>
<th>B1↑</th>
<th>F1↑</th>
<th>B1↑</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="12">Training-free Methods</td>
</tr>
<tr>
<td>VANILLA</td>
<td>Qwen3-4B</td>
<td>40.68</td>
<td>31.54</td>
<td>23.23</td>
<td>16.76</td>
<td>18.97</td>
<td>13.42</td>
<td>13.87</td>
<td>10.70</td>
<td>31.50</td>
<td>23.94</td>
</tr>
<tr>
<td>RAG</td>
<td>Qwen3-4B</td>
<td>49.45</td>
<td>44.94</td>
<td>23.50</td>
<td>17.13</td>
<td>43.07</td>
<td>37.35</td>
<td>20.23</td>
<td>14.94</td>
<td>41.59</td>
<td>36.45</td>
</tr>
<tr>
<td>MemGPT</td>
<td>Qwen3-4B</td>
<td>14.00</td>
<td>11.77</td>
<td>16.68</td>
<td>13.99</td>
<td>12.56</td>
<td>10.94</td>
<td>11.61</td>
<td>9.16</td>
<td>14.05</td>
<td>11.84</td>
</tr>
<tr>
<td>MemoryBank</td>
<td>Qwen3-4B</td>
<td>26.65</td>
<td>17.72</td>
<td>25.52</td>
<td>19.44</td>
<td>9.15</td>
<td>7.44</td>
<td>16.42</td>
<td>12.39</td>
<td>22.34</td>
<td>15.66</td>
</tr>
<tr>
<td>Mem0</td>
<td>Qwen3-4B</td>
<td>47.28</td>
<td>40.72</td>
<td>35.40</td>
<td>27.36</td>
<td>46.84</td>
<td>39.48</td>
<td>26.64</td>
<td>21.04</td>
<td>43.71</td>
<td>36.78</td>
</tr>
<tr>
<td>MemoryOS</td>
<td>Qwen3-4B</td>
<td>48.35</td>
<td>42.57</td>
<td>35.24</td>
<td>27.30</td>
<td>40.98</td>
<td>32.68</td>
<td>22.08</td>
<td>17.93</td>
<td>42.83</td>
<td>36.26</td>
</tr>
<tr>
<td>LightMem</td>
<td>Qwen3-4B</td>
<td>43.78</td>
<td>38.84</td>
<td>30.78</td>
<td>25.80</td>
<td>44.71</td>
<td>40.72</td>
<td>18.93</td>
<td>14.42</td>
<td>40.01</td>
<td>35.27</td>
</tr>
<tr>
<td>A-Mem</td>
<td>Qwen3-4B</td>
<td>44.62</td>
<td>38.26</td>
<td>27.24</td>
<td>21.07</td>
<td>43.85</td>
<td>35.97</td>
<td>15.40</td>
<td>12.71</td>
<td>39.43</td>
<td>33.04</td>
</tr>
<tr>
<td>GAM</td>
<td>Qwen3-4B</td>
<td>32.23</td>
<td>25.54</td>
<td>32.23</td>
<td>28.66</td>
<td>26.26</td>
<td>22.52</td>
<td>18.45</td>
<td>14.47</td>
<td>30.17</td>
<td>24.81</td>
</tr>
<tr>
<td>GAM</td>
<td>gpt-4o-mini</td>
<td>57.75</td>
<td>52.10</td>
<td>42.29</td>
<td>34.44</td>
<td>59.45</td>
<td>53.11</td>
<td>29.73</td>
<td>24.74</td>
<td>53.48</td>
<td>47.33</td>
</tr>
<tr>
<td colspan="12">Trained Methods</td>
</tr>
<tr>
<td>MEM1</td>
<td>MEM1-7B</td>
<td>27.48</td>
<td>22.10</td>
<td>18.98</td>
<td>15.56</td>
<td>30.52</td>
<td>23.48</td>
<td>14.21</td>
<td>11.43</td>
<td>25.68</td>
<td>20.50</td>
</tr>
<tr>
<td>MemAgent</td>
<td>MemAgent-14B</td>
<td>35.86</td>
<td>29.64</td>
<td>27.86</td>
<td>22.72</td>
<td>37.93</td>
<td>31.85</td>
<td>20.31</td>
<td>16.47</td>
<td>33.82</td>
<td>27.97</td>
</tr>
<tr>
<td>Memory-R1-PPO‡</td>
<td>Mem-R1-8B‡</td>
<td>32.52</td>
<td>24.47</td>
<td>26.86</td>
<td>23.47</td>
<td>41.57</td>
<td>26.11</td>
<td>45.30</td>
<td>39.18</td>
<td>34.08</td>
<td>25.54</td>
</tr>
<tr>
<td>Memory-R1-GRPO‡</td>
<td>Mem-R1-8B‡</td>
<td>35.73</td>
<td>27.70</td>
<td>35.65</td>
<td>30.77</td>
<td>49.86</td>
<td>38.27</td>
<td>47.42</td>
<td>41.24</td>
<td>39.25</td>
<td>31.21</td>
</tr>
<tr>
<td colspan="12">Our Method Mem-T</td>
</tr>
<tr>
<td>w/o training</td>
<td>Qwen3-4B</td>
<td>53.97</td>
<td>49.15</td>
<td>38.44</td>
<td>31.70</td>
<td>53.99</td>
<td>48.08</td>
<td>26.44</td>
<td>23.37</td>
<td>49.38</td>
<td>44.11</td>
</tr>
<tr>
<td>with GRPO</td>
<td>Qwen3-4B</td>
<td>59.43</td>
<td>54.65</td>
<td>38.40</td>
<td>30.51</td>
<td>60.78</td>
<td>56.10</td>
<td>23.46</td>
<td>20.16</td>
<td>53.56</td>
<td>48.33</td>
</tr>
<tr>
<td>with MoT-GRPO</td>
<td>Qwen3-4B</td>
<td>63.75</td>
<td>57.95</td>
<td>45.09</td>
<td>36.58</td>
<td>65.13</td>
<td>60.12</td>
<td>32.97</td>
<td>28.94</td>
<td>58.65</td>
<td>52.63</td>
</tr>
</tbody>
</table>

结果分析：
- Mem-T使用Qwen3-4B作为主干，整体F1达到58.65，超过现有基线最多14.92%，性能提升非常显著；
- 即使不经过训练，Mem-T的分层架构本身就达到了49.38的F1，比所有现有训练基线都高，证明架构本身的合理性；
- MoT-GRPO比普通GRPO额外提升了5.09的F1，证明密集奖励和过程归因的有效性。

### 6.1.2 域外泛化结果
以下是原文 Table 3 三个域外基准的完整性能对比：

<table>
<thead>
<tr>
<th>Method</th>
<th>HotpotQA F1↑</th>
<th>LongMemEval Acc↑</th>
<th>NarrativeQA F1↑</th>
<th>Avg.</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="5">Training-free Methods</td>
</tr>
<tr>
<td>VANILLA</td>
<td>21.89</td>
<td>38.80</td>
<td>18.09</td>
<td>26.26</td>
</tr>
<tr>
<td>RAG</td>
<td>50.13</td>
<td>56.60</td>
<td>21.17</td>
<td>42.63</td>
</tr>
<tr>
<td>MemGPT</td>
<td>18.24</td>
<td>23.00</td>
<td>8.39</td>
<td>16.54</td>
</tr>
<tr>
<td>MemoryBank</td>
<td>16.90</td>
<td>26.20</td>
<td>9.65</td>
<td>17.58</td>
</tr>
<tr>
<td>A-Mem</td>
<td>30.46</td>
<td>61.30</td>
<td>25.18</td>
<td>38.98</td>
</tr>
<tr>
<td>Mem0</td>
<td>31.96</td>
<td>53.60</td>
<td>27.63</td>
<td>37.73</td>
</tr>
<tr>
<td>MemoryOS</td>
<td>26.86</td>
<td>46.80</td>
<td>23.45</td>
<td>32.37</td>
</tr>
<tr>
<td>LightMem</td>
<td>38.62</td>
<td>63.10</td>
<td>16.78</td>
<td>39.50</td>
</tr>
<tr>
<td>GAM</td>
<td>52.98</td>
<td>61.80</td>
<td>28.32</td>
<td>47.70</td>
</tr>
<tr>
<td colspan="5">Trained Methods</td>
</tr>
<tr>
<td>MEM1</td>
<td>55.36</td>
<td>19.00</td>
<td>13.49</td>
<td>29.28</td>
</tr>
<tr>
<td>Mem-α</td>
<td>58.80</td>
<td>52.00</td>
<td>28.56</td>
<td>46.45</td>
</tr>
<tr>
<td>Mem-T</td>
<td>66.35</td>
<td>65.80</td>
<td>30.29</td>
<td>54.15</td>
</tr>
</tbody>
</table>

结果分析：Mem-T在LoCoMo上训练后，在三个不同类型的域外基准上都达到了最先进性能，平均F1/准确率比现有最好基线高出6.45，证明MoT-GRPO学习到的记忆管理策略可以很好地泛化到不同任务，跨域泛化能力优异。

### 6.1.3 效率分析
Mem-T的性能和推理成本的帕累托对比如下：
LoCoMo数据集：

![Figure 3 | The comparison of the performance and inference cost on the LoCoMo dataset. Different shapes of the scatter points represent various types of baselines.](images/3.jpg)
*该图像是图表，展示了在LoCoMo数据集上不同方法的F1得分与推理成本的比较。图中的散点代表了各种基线方法，各种形状的散点对应不同的基线。红色虚线表示Pareto前沿，体现了准确性与效率之间的权衡。*

HotpotQA数据集：

![Figure 4 | The comparison of the performance and inference cost on the HotpotQA dataset. Different shapes of the scatter points represent various types of baselines.](images/4.jpg)
*该图像是图表，展示了在 HotpotQA 数据集上各种方法的 F1 分数与推理成本的比较。不同形状的散点代表了不同类型的基线方法，Pareto 前沿以红星标出，体现了准确性与效率的权衡关系。*

结果分析：Mem-T处于所有方法中最优的帕累托前沿，相比现有SOTA GAM，Mem-T不仅F1提升了5.17~28.48，还将每个查询的推理词元减少了约24.45%，证明Mem-T同时拥有高性能和高效率，比现有方法更经济。

## 6.2. 消融实验/参数分析
### 6.2.1 消融实验
以下是原文 Table 4 LoCoMo上的消融实验结果：

<table>
<thead>
<tr>
<th>Method</th>
<th>Single</th>
<th>Multi</th>
<th>Temporal</th>
<th>Open</th>
<th>Overall</th>
</tr>
</thead>
<tbody>
<tr>
<td>Vanilla Mem-T</td>
<td>63.75</td>
<td>45.09</td>
<td>65.13</td>
<td>32.97</td>
<td>58.65</td>
</tr>
<tr>
<td colspan="6">Ablation of Memory Modules</td>
</tr>
<tr>
<td>w/o $M_{\mathrm{work}}$</td>
<td>63.24</td>
<td>43.42</td>
<td>63.38</td>
<td>30.90</td>
<td>57.59</td>
</tr>
<tr>
<td>w/o $\mathcal{M}_{\mathrm{fact}}$</td>
<td>60.80</td>
<td>40.10</td>
<td>64.23</td>
<td>22.39</td>
<td>55.25</td>
</tr>
<tr>
<td>w/o $M_{\mathrm{exp}}$</td>
<td>61.94</td>
<td>43.96</td>
<td>62.64</td>
<td>27.42</td>
<td>56.60</td>
</tr>
<tr>
<td>w/o $M_{\mathrm{raw}}$</td>
<td>62.19</td>
<td>42.84</td>
<td>62.41</td>
<td>29.38</td>
<td>56.61</td>
</tr>
<tr>
<td colspan="6">Ablation of MoT-GRPO</td>
</tr>
<tr>
<td>w/o Retr. Opt.</td>
<td>57.91</td>
<td>43.85</td>
<td>56.69</td>
<td>30.73</td>
<td>53.37</td>
</tr>
<tr>
<td>w/o Cons. Opt.</td>
<td>61.41</td>
<td>41.15</td>
<td>61.17</td>
<td>25.24</td>
<td>55.36</td>
</tr>
<tr>
<td>w/o $A_{\mathrm{intra}}$</td>
<td>62.08</td>
<td>43.08</td>
<td>63.52</td>
<td>31.53</td>
<td>56.95</td>
</tr>
<tr>
<td>w/o $A_{\mathrm{inter}}$</td>
<td>58.33</td>
<td>43.52</td>
<td>59.58</td>
<td>30.59</td>
<td>54.09</td>
</tr>
</tbody>
</table>

结果分析：
1. **记忆模块消融**：去掉任何一个模块都会带来性能下降，其中事实记忆的影响最大，整体F1下降3.4，证明在长对话信息提取任务中，事实记忆是最核心的组件，四个模块都对最终性能有贡献。
2. **MoT-GRPO组件消融**：去掉检索优化，整体F1下降5.28，去掉构建优化下降3.29，证明两个阶段的优化都非常关键，去掉任何一个性能都会大幅下降。
3. **优势项消融**：去掉树间优势$A_{\mathrm{inter}}$带来更大的性能下降（4.56），去掉树内优势下降1.7，证明跨树优势估计对RL训练的稳定性非常重要，两个信号结合才能得到最好结果。

### 6.2.2 参数敏感性分析
对核心超参数的敏感性分析结果如下：
- **最大检索步骤**：检索步骤从2增加到6，F1从53.45提升到58.65，进一步增加到10，F1提升不到0.5%，但每个查询的词元消耗从~9k增加到~21k，因此选择6步作为最优设置，平衡性能和效率。
- **每个查询的操作树数量G**：G从1增加到3，LoCoMoF1从54.20提升到58.65，HotpotQAF1从62.49提升到66.54，进一步增加到5，平均提升只有0.35，计算量增加67%，因此选择G=3作为最优设置。
- **分支扩展节点数量**：节点数从1增加到3，F1明显提升，进一步增加性能饱和，因此选择3个节点作为最优设置。

  所有参数的选择都平衡了性能和计算效率，验证了设计的合理性。

# 7. 总结与思考
## 7.1. 结论总结
本文针对长视野记忆智能体训练中的稀疏奖励和时间信用分配问题，提出了Mem-T分层自主记忆智能体框架，以及MoT-GRPO树引导强化训练方法，通过记忆操作树反向传播和事后信用分配，将稀疏的终端奖励转换为每个步骤的密集监督，实现了记忆构建和检索全流程的联合优化。大量实验证明：Mem-T在域内和域外多个基准上都达到了最先进性能，相比现有基线最多提升14.92%的F1，同时拥有更优的效率，在不损失性能的前提下减少24.45%的推理词元，处在更优的精度-效率帕累托前沿。本文推动记忆智能体从启发式存储向完全可训练、归因中心的方向发展，为终身学习自主智能体的发展铺平了道路。

## 7.2. 局限性与未来工作
本文没有明确指出自身的局限性，从方法设计来看，潜在的局限性和未来方向包括：
1. **局限性**：构建记忆操作树会带来一定的额外训练计算开销；方法目前只在单智能体单任务场景验证，没有在终身持续学习场景测试效果。
2. **未来方向**：
  - 将该密集奖励框架推广到终身记忆学习场景，支持智能体的持续自主学习；
  - 进一步优化记忆操作树的构建效率，降低训练的计算开销；
  - 拓展到多智能体场景中的共享记忆管理任务。

## 7.3. 个人启发与批判
本文的核心思路非常有启发性：将树搜索和强化学习结合，把稀疏的终端奖励转换为过程级的密集监督，这个思路不仅可以用于记忆管理，还可以迁移到所有长视野多步决策任务，比如网页浏览、深度研究、代码生成、工具调用等，这些任务都存在同样的稀疏奖励问题，都可以用类似的思路解决。

潜在可改进的点：
1. 目前对记忆构建的优化是基于事后得分的离线蒸馏，未来可以改成端到端的联合优化，进一步提升性能；
2. 方法目前在4B/8B模型上验证，未来可以测试在更大规模模型上的效果，验证 scalability；
3. 可以进一步测试在百万词元以上的极端长上下文场景下的鲁棒性。