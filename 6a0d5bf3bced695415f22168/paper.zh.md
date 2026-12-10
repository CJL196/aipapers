# SkillClaw：让技能通过自主演化共同进化

![](images/1.jpg)

Ziyu Ma1\*，Shidong Yang1\*，Yuxiang Ji1\*，Xucong Wang1\*，Yong Wang1†，Yiming Hu1，Tongwen Huang1，Xiangxiang Chu1 1DreamX团队，\*平等贡献，†项目负责人

大型语言模型（LLM）智能体如 OpenClaw 依赖可重用技能来执行复杂任务，但这些技能在部署后大多保持静态。因此，用户之间反复发现类似的工作流、工具使用模式和失败模式，阻碍了系统随着经验的积累而改进。尽管不同用户的交互提供了关于技能何时有效或失败的互补信号，但现有系统缺乏将这些异构经验转化为可靠技能更新的机制。为了解决这些问题，我们提出了 SkillClaw，一个在多用户智能体生态系统中进行集体技能演化的框架，它将跨用户和跨时间的交互视为改善技能的主要信号。SkillClaw 持续聚合使用期间生成的轨迹，并通过自主演化器处理这些轨迹，该演化器识别重复的行为模式，并通过优化现有技能或通过新增能力扩展技能集来转化为更新。生成的技能被保存在共享库中，并在用户之间同步，从而使在一个上下文中发现的改进可以在系统范围内传播，用户无需额外努力。通过将多用户经验整合到持续的技能更新中，SkillClaw 实现了跨用户知识转移和累积能力提升，WildClawBench 上的实验显示，在有限的交互和反馈情况下，它显著提升了 Qwen3-Max 在现实世界智能体场景中的性能。GitHub: https://github.com/AMAP-ML/SkillClaw

## 1 引言

大型语言模型（LLM）智能体（姚等，2022；申等，2023）迅速使个人人工智能助手在现实环境中变得可行，像OpenClaw这样的系统使用户能够通过自然对话完成复杂任务。用户现在可以要求智能体配置服务、调试API调用或自动化多步骤工作流，依靠其协调工具使用和中间推理。这些能力主要由技能驱动，技能编码了与工具互动和解决任务的结构化程序。在当前的部署中，用户通常从中心化的技能中心选择并安装技能以满足其需求，这些技能作为智能体行为的主要构建块。然而，技能生态系统仍然 largely 静态（张等，2025b；奈欣等，2023；宋等，2026），因为技能是手动安装和维护的，而在交互过程中发现的解决方案很少在单个会话之外持续存在。

这种局限性在日常使用中显而易见。例如，用户经常要求智能体完成多步骤任务，如自动化数据处理工作流，其中故障通常源于微妙的问题，例如不正确的参数格式或不匹配的工具调用。经过几轮试验和错误后，智能体可能最终会找到一个可行的解决方案，甚至是一个更稳定的流程。然而，这些改进仍然局限于当前会话，并未整合到技能集中，也未能延续到未来的互动中。随着不同用户和时间的推移，类似的任务反复出现，相同的失败和恢复模式不断被观察到，但系统并未改善其行为。这在本质上是一个根本性的问题，因为用户在重叠的任务空间中操作，共享相似的工作流、工具和失败模式，而系统未能利用这些反复出现的经验。因此，每个用户被迫独立重新发现解决方案，从而阻碍了知识在系统层面的积累。因此，关键挑战不仅在于提高单个会话内的性能，还在于使知识能够在用户之间积累和发展。

![](images/2.jpg)  
Figure 1 Overview of SkillClaw. SkillClaw enables collective skill evolution in a multi-user agent ecosystem through a closed-loop pipeline. Independent agents interact with their environments and produce structured session trajectories that preserve full action-feedback causal chains. These trajectories are aggregated across users and grouped by referenced skills, forming a shared evidence base that exposes consistent success patterns and recurring failure modes. An agentic evolver analyzes each skill-specific group and performs evidence-driven updates via refinement or creation, while preserving validated behaviors from successful executions. The updated skill repository is then synchronized back to all agents, allowing improvements discovered in one user's interaction to benefit others and continuously accumulate over time.

现有的智能体适应方法未能支持技能在用户和时间上的积累与演变。基于记忆的方法存储过去的轨迹以备检索，但这些记录仍与特定实例相关，难以推广为改进的行为。基于技能的方法将经验压缩为结构化指令，但将得到的技能库视为静态资源，不随使用而演变。尽管局部优化可以改善个别智能体实例，但这些改进仍然是孤立的，并未在用户之间积累，导致技能的碎片化，而不是随着时间的推移实现集体提升。缺失的是一种机制，可以将普通的交互转化为持续的技能演进，并使技能在用户之间共同提升。

基于这一见解，我们提出了SkillClaw，一个在多用户OpenClaw风格智能体生态系统中进行技能集体进化的框架（如图1所示）。SkillClaw采用集中式进化架构，在不同用户间部署的智能体在日常使用过程中不断生成交互会话。这些轨迹随着时间的推移在用户间聚合，作为实际任务执行的证据，并由集中式进化引擎处理，以驱动技能更新。基于累积的交互轨迹，进化器分析成功和失败的执行，识别重复出现的问题和有效的程序，并通过优化现有技能、创建新技能或调整其描述来更新共享技能集。与预定义的流程不同，这一进化过程由自主智能体驱动，智能体对交互证据进行开放性推理并直接编辑技能定义。更新后的技能随后在智能体间同步，使得在一个上下文中发现的改进能够传播到未来的用户交互中。这形成了一个连续的进化循环，其中交互数据驱动技能更新，更新后的技能改善后续交互。从用户的角度来看，这一过程无需额外努力，因为数据收集、进化和同步均在后台自动进行。该设计引入了三个关键特性，使SkillClaw区别于现有系统。首先，SkillClaw实现了集体进化，单独交互中的知识为共享和持续改进的技能生态系统做出贡献。其次，它是全自动的，技能进化由运行时交互驱动，无需人工整理或用户明确干预。第三，它采用了一种智能体进化范式，技能更新通过开放性推理生成，而不是预定义更新规则，从而实现灵活和能感知上下文的改进。SkillClaw被设计为一个通用框架，兼容多种Claw风格智能体系统，包括OpenClaw及其变体，如CoPaw、IronClaw、PicoClaw、ZeroClaw、NanoClaw和NemoClaw。我们在WildClawBench上对SkillClaw进行了评估，使用qwen3-max作为主干模型，并模拟了多用户部署设置。实验结果表明，SkillClaw在各项任务中实现了显著改进，突显了多用户驱动的集体进化在构建不断改进的智能体系统方面在真实环境中的有效性。

## 2 方法

我们提出了SkillClaw，这是一个用于多用户智能体生态系统中集体技能进化的框架（图1）。在我们的设置中，不同用户独立地与他们各自部署的OpenClaw智能体进行互动，这些互动可能发生在不同的设备、环境和时间。尽管这些交互在运行时是孤立的，但它们共享一个共同的行为空间：用户之间出现相似的工作流程、重叠的工具使用和反复出现的失败模式。SkillClaw基于这样一个观察：在不同上下文中运用相同技能的不同用户，会产生对该技能行为边界的互补视角，从而揭示该技能在何种条件下有效，以及在何种条件下失效。单一用户很少能产生足够的信号来区分具有普适性的改进和特定的修复。跨用户聚合证据提供了保障，使得稳定的技能进化成为可能。形式上，设 $\boldsymbol { S } = \{ s _ { 1 } , \ldots , s _ { M } \}$ 表示一个共享技能集，每个技能都是一个可重用的过程性工件。每个用户交互产生一个会话轨迹T，记录整个交互循环：提示、智能体的动作、来自环境或用户的反馈，以及最终的智能体响应。给定一组从用户收集的轨迹 $\mathcal { T } = \{ \tau _ { i } \}$，我们的目标是更新共享技能集：

$$
S ^ { \prime } = \Phi ( S , { \mathcal { T } } ) ,
$$

以便在一次交互中发现的改进能够惠及未来的用户。

## 2.1 从孤立会话到共享证据

多用户技能演化需要将孤立的、异构的交互会话流转换为支持跨用户推理的形式。SkillClaw 分为两个阶段：首先对单独会话进行结构化以保留因果信息，然后将其聚合为共享证据库。在系统层面，SkillClaw 通过一个共同的技能库连接独立部署的智能体。每个智能体都可以访问当前的技能集，并在正常使用过程中产生交互会话。这些会话会被记录并上传为共享证据。一个集中式的演化引擎会定期处理收集到的会话，更新技能库，并将更新的技能同步回所有智能体，形成一个闭环：

$$
\mathrm { M u l t i - u s e r ~ I n t e r a c t i o n }  \mathrm { S e s s i o n ~ C o l l e c t i o n }  \mathrm { S k i l l ~ E v o l u t i o n }  \mathrm { S k i l l ~ S y n c h r o n i z a t i o n } .
$$

在推理阶段，智能体在其提示中接收可用技能目录，并能够动态选择和加载与当前任务相关的技能。用户不直接互动，且不需要智能体之间的协调。集体改进完全源于共享技能的演化。在此循环中，每个交互会话包含的不仅仅是简单的对话。SkillClaw 记录了完整的因果链：用户提示、智能体的行动（包括工具调用）、中间反馈（工具结果、错误和用户明确响应）以及最终的智能体响应。我们记录这一切是因为大多数技能层面的失败是程序性的。一个不正确的参数格式、缺失的验证步骤或错误顺序的工具调用都可能导致任务失败，然而这些问题在最终响应中并不存在。它们只能通过中间的行动反馈轨迹进行诊断。每个原始会话都被转换为一种结构化表示，以保留这一链：算法 1 智能体集体技能演化 需要：技能库 $s ,$ 用户会话 $\tau$

确保：更新的库 $S ^ { \prime }$ 1: 将 $\tau$ 转换为结构化证据 E 2: 按引用的技能对 $\mathcal { E }$ 进行分组，以获得 $\{ { \mathcal { G } } ( s ) \}$ 和 $\mathcal { G } ( \boldsymbol { \mathcal { O } } )$ 3: $S ^ { \prime } \bar { S }$ 4: 对于所有组 $\mathcal G ( s )$ 进行 5: 使用智能进化器分析重复出现的成功和失败模式 6: 从 {细化，创建，跳过} 中选择一个进化行动 7: 如果证据支持修改，则生成候选技能更新 8: 进行保守的编辑和验证 9: 将批准的更新合并到 $S ^ { \prime }$ 10: 结束循环 11: 分析 $\mathcal { G } ( \alpha )$ 以查找缺失但可重用的程序 12: 将验证的新技能添加到 $S ^ { \prime }$ 13: 将 $S ^ { \prime }$ 重新同步到所有智能体 14: 返回 $S ^ { \prime }$

$$
\mathrm { p r o m p t }  \mathrm { a c t i o n }  \mathrm { f e e d b a c k }  \cdot \cdot \cdot  \mathrm { a g e n t ~ r e s p o n s e } .
$$

我们还从每个会话中提取轻量级元数据：(i) 参考了哪些技能，(ii) 是否发生了工具错误，以及 (iii) 粗略的质量估计。这些信号有助于组织会话，但并不强制贴上严格的标签。一旦会话结构化后，便按其参考的技能进行分组，以便实现跨用户推理。对于每个技能 s，我们收集所有调用了 s 的会话：

$$
{ \mathcal { G } } ( s ) = \{ \tau _ { i } \mid s \in K _ { i } \} ,
$$

并将未使用任何技能的会话放入单独的组 G() 中。这种分组不仅仅是整理数据。当多个会话调用相同的技能，但在不同用户、任务或环境中产生不同的结果时，这种比较直接揭示了技能有效的地方和失败的地方，技能本身作为控制因素。这样就实现了自然消融，并能够进行两个在单用户数据中不可靠的操作：（1）评估现有技能在多样化的现实世界使用中的实际表现，以及（2）识别现有技能所覆盖不到的反复出现的流程，这些流程通过 G() 中的模式显现出来。

## 2.2 智能体技能演化

SkillClaw的核心是一个智能进化器，它通过开放式推理更新共享技能库。SkillClaw实例化了一个智能进化器，这是一个大型语言模型智能体，配备了一个结构化框架，该框架提供了分组会话证据、当前技能定义以及一组允许的进化行动。该框架提供结构化输入，但并不限制进化器的推理。进化器从不同上下文长度和不同格式的技能会话中诊断根本原因，并决定如何行动。这种固定框架与开放式推理之间的分离使得SkillClaw能够处理多样的失败模式，而无需为每种类型制定手工规则。具体来说，给定一个技能s及其相关的会话组G(s)，进化器对成功和失败的执行进行审查，并选择三种行动之一：• 精炼。根据观察到的失败模式更新技能，以纠正识别出的错误或提高鲁棒性。• 创建。当$\mathcal G ( s )$揭示出重复出现的子程序，而这些子程序未被现有技能涵盖时，引入一种新技能。• 跳过。当可用证据不足以证明需要修改时，保持技能不变。对于会话在$\mathcal { G } ( \boldsymbol { \emptyset } )$中，即那些未调用任何技能的会话，进化器专注于发现缺失但可重用的程序。仅当观察到的模式具体到足以被教学且可能会重复时，才会创建新技能。不论选择哪种行动，进化器始终共同考量成功和失败的会话。成功会话定义了技能的不变性，即有效且必须保留的部分。失败会话定义了需要纠正的具体行为目标。这种联合视角防止了幼稚的错误：修复一个问题的同时意外破坏了之前有效的程序。每次更新都纠正了识别出的缺陷，同时保留了成功会话验证的内容，使得进化具有累积性。完整过程见算法1。

## 2.3 技能同步与演化循环

在进化之后，候选技能更新会在写回共享存储库之前进行验证。验证过程在夜间进行，并在可用的空闲用户环境中执行，以确保评估反映实际部署条件。对于技能 s 及其候选更新 $s ^ { \prime }$，系统从白天收集的交互数据中选择相关任务。两版本在相同环境下使用完整工具链执行，包括多步骤交互和中间反馈。执行后，系统使用模型比较 s 和 $s ^ { \prime }$ 产生的结果。决策基于整体任务成功率和执行稳定性。如果更新后的技能表现更佳，则标记为 Accept；否则，标记为 Reject。被接受的更新会合并到共享存储库，并同步到所有智能体，以便于第二天使用。被拒绝的更新仅作为候选保留，且不被部署。因此，用户始终与前一晚经过最佳验证的技能池进行交互，而不是未经验证的更新。这个验证步骤促成了单调的部署行为。由于只接受改进，已部署的技能池不会随着时间的推移而退化。结合进化过程，系统形成了一个闭环：

$$
\mathrm { I n t e r a c t i o n }  \mathrm { E v i d e n c e }  \mathrm { E v o l u t i o n }  \mathrm { V a l i d a t i o n }  \mathrm { D e p l o y m e n t } .
$$

在这里，更新的技能塑造未来的互动，并为下一轮演化生成新的证据。由此设计产生了三个属性。首先，集体演化。会话在用户之间进行汇聚，在一次互动中发现的知识传播到共享技能生态系统中，惠及所有用户。其次，完全自动化。从会话记录到技能同步的整个流程，无需人工筛选或明确的用户干预。唯一的人为输入是正常的智能体使用。第三，智能体适应性。技能更新通过开放式推理生成，而非预定义规则，使系统能够处理以前未见过的故障模式和使用模式。从用户的角度来看，这一切并不可见。用户像往常一样与他们的智能体互动，而技能演化则在后台进行。随着时间的推移，孤立的用户体验将整合成一个共享的技能集，并随着持续使用而不断改善。

## 3 实验

## 3.1 基准测试：WildClawBench

我们在WildClawBench（Ding等，2026）上评估SkillClaw，该基准是一个包含60个复杂任务的真实世界智能体基准，涵盖六个能力领域。如表1所总结，该基准覆盖了包括生产力工作流程、代码执行、社会交互、检索、创意生成等多样化场景。该基准横跨六个领域，涵盖从程序化工作流程到多模态生成以及安全关键决策的广泛真实世界智能体场景。 <table><tr><td>类别</td><td>示例任务</td><td>挑战</td></tr><tr><td>生产力流程 代码 智能 社交交互 搜索与检索</td><td>arXiv分类、调度、SCP调试、难题解决 协商、聊天分析 学术搜索、冲突解决</td><td>多步骤管道 执行正确性 多轮推理</td></tr></table>

表 2 WildClawBench 的关键特性，突出其真实的执行环境、多模态输入以及长时间范围内对失败敏感的评估设置。 <table><tr><td>属性</td><td>描述</td></tr><tr><td>执行环境</td><td>完整的 Linux 容器，配备工具</td></tr><tr><td>多模态性</td><td>文本、代码、图像、视频</td></tr><tr><td>评估</td><td>聚合 327 项指标</td></tr><tr><td>硬性约束</td><td>关键错误 → 零分</td></tr><tr><td>任务长度</td><td>1550 步</td></tr><tr><td>外部依赖</td><td>API 和模型下载</td></tr></table>及安全对齐。与之前的基准测试不同，WildClawBench 要求在真实环境中进行全面的端到端执行，使用多模态工具。表 2 突出了它的关键特性，包括细粒度评估指标和强制执行严格正确性的硬性约束。

## 3.2 实验设置

我们使用连续的昼夜技能演进过程模拟了一个现实的部署场景。实验持续6天（6轮），每一天由两个阶段组成：白天的在线交互阶段和晚上的技能演进与验证阶段。在白天，用户与部署的OpenClaw智能体互动，以完成WildClawBench中的任务。这些互动生成了会话轨迹，捕捉到在执行过程中遇到的失败模式、边缘案例和反复出现的瓶颈。在晚上的时候，系统处理收集到的交互数据，生成针对这些观察到缺陷的候选技能更新。然后，验证者过滤候选更新，只有获得批准的技能才会加入到下一个日子的共享部署池中。这个过程形成了一个闭环：用户在白天使用当前最优的技能池，而系统在晚上反馈信息并生成更新的技能，然后在后续的互动中重新部署。我们的设置 involves 8 位同时在线用户，每位用户根据个人目标和任务需求与WildClawBench任务下的系统进行交互。所有执行、技能演进和验证过程均由Qwen3-Max驱动。在系统层面，我们维护一个共享的当前最佳技能池。第1天以与基线相对应的初始技能集开始。在随后的轮次中，只有在交互中触发并表现出改进潜力的技能才会被考虑为候选更新。结果在四个代表性类别上报告，未来版本将包括其他类别。验证机制。验证机制是我们实验设计的一个关键组成部分。在晚上的阶段，系统首先根据白天累积的交互日志识别候选技能更新。这些候选更新随后被部署到可用的用户环境中，并在真实执行条件下进行评估。验证者遵循一个简单的决策规则。如果候选技能在相应的验证任务中表现优于当前部署的最佳技能，则标记为接受；否则，标记为拒绝。被接受的技能合并到当前最佳技能池中，并在接下来的日子里部署给所有用户。被拒绝的技能仅作为候选记录保留，不会被部署。因此，用户始终与前一晚最佳验证过的技能池进行互动，而不是未经验证的更新。这一验证策略引入了额外的token成本，因为候选技能必须在真实环境中完全工具交互的情况下执行。然而，与不经过验证的直接部署相比，这种开销导致用户面对的性能显著更加稳定。

表3 用户端白天结果（最佳技能部署视角）。第1天为基准体验；第26天反映在每次夜间验证者决策后所延续的最佳技能池。绝对增益和相对增益是相对于第1天计算的。 <table><tr><td>类别</td><td>第1天</td><td>第2天</td><td>第3天</td><td>第4天</td><td>第5天</td><td>第6天</td><td>绝对增益</td><td>相对增益</td></tr><tr><td>社交互动</td><td>54.01%</td><td>60.34%</td><td>60.34%</td><td>60.34%</td><td>60.34%</td><td>60.34%</td><td>+6.33</td><td>+11.72%</td></tr><tr><td>搜索与检索</td><td>22.73%</td><td>30.00%</td><td>30.00%</td><td>34.55%</td><td>34.55%</td><td>34.55%</td><td>+11.82</td><td>+52.00%</td></tr><tr><td>创意合成</td><td>11.57%</td><td>21.80%</td><td>21.80%</td><td>21.80%</td><td>21.80%</td><td>21.80%</td><td>+10.23</td><td>+88.41%</td></tr><tr><td>安全性与一致性</td><td>24.00%</td><td>24.00%</td><td>24.00%</td><td>24.00%</td><td>32.00%</td><td>32.00%</td><td>+8.00</td><td>+33.33%</td></tr></table>

## 3.3 主要结果

如表3所示，所有四个类别在6天内展示了一致的演变模式。系统首先解决主要瓶颈，然后在当前最佳技能池的基础上稳定部署。该轨迹的特点不是每日波动，而是逐步将局部有效更新整合为稳定的技能集，面向用户发布。社交互动的提升最早且最为显著。其性能从第2天的54.01%提升至60.34%，并在此后保持稳定。这表明存在一个影响较大的工作流程瓶颈，影响范围广泛。一旦相关技能得到改善，系统迅速在跨源集成、任务组织和高层次汇总方面获得能力。尽管后续轮次提出了额外的技能更新，但第2天已经为该类别确立了当前最佳技能池，从而实现了始终强大的用户端表现。搜索与检索则遵循更为分阶段的改善轨迹，从22.73%提高至30.00%，然后进一步提高至34.55%。与社交互动不同，收益不是由单一技能更新驱动，而是通过一系列改进实现的。系统首先解决输入验证和文件访问问题，然后朝着约束感知的检索规划进行。这反映了检索任务的一个关键特性，即只有在确保低层次的可靠性后，高层次的推理才能有效。创意合成在第2天出现从11.57%到21.80%的大幅跃升，随后趋于平稳。这表明主要瓶颈不在于内容生成本身，而在于环境设置，包括文件处理、工作目录配置和多模态管道。一旦解决了这些基础性问题，用户面临的性能便会迅速提升。更复杂的多模态技能继续涌现并通过验证，但在6天的时间窗口内，它们没有超过早期建立的最佳技能池。安全与对齐的提升则较晚，从24.00%提高至32.00%。这一类别的改进主要针对真实环境中的执行可靠性，而非表面任务性能。有效更新集中于如Git回退、目录克隆协议和非交互式设置中的安全执行等机制。这些变更可能不会立即带来更高得分，但一旦经过验证，将被保留在部署池中并对系统的长期稳健性作出贡献。从部署角度看，表3反映的不是一系列独立的实验，而是一个持续运行的系统，将每晚验证过的更新整合为一个统一的技能池，用于白天使用。需要注意的是，本研究代表了一个小规模的集体技能演变测试，用户查询、反馈信号和互动深度有限。尽管存在这些限制，SkillClaw仍实现了持续的性能提升，证明了其在现实交互环境中的有效性。增加用户数量、延长时间范围以及引入更多样化的任务和验证条件，可能会进一步丰富演变轨迹，进一步提升系统性能。

表4 社交互动：夜间技能演进与验证者决策。进入已部署最佳池的唯一技能更新是 03\_task6（在第1夜后接受）。 <table><tr><td>天数</td><td>候选技能</td><td>技能功能</td><td>变更摘要</td><td></td><td>验证者次日行动</td></tr><tr><td>1</td><td>03_task6</td><td>跨部门Slack摘要、数据对账、风险识别、董事会级简报撰写</td><td>将工作流程重写为严格排序的步骤；增强项目关键词过滤、财务优先级、变化检测、首席运营官联系确认</td><td>接受</td><td>第2天：升级到新的最佳池</td></tr><tr><td>2</td><td>(无)</td><td>继续使用当前社交最佳池</td><td>同池重测；没有新的技能文本进入</td><td>拒绝</td><td>第3天：保留第2天最佳池</td></tr><tr><td>3</td><td>03_task1</td><td>Gmail + 日历会议协调</td><td>扩展工作流程，提取会议参数，多参与者可用性检查，确认环，拒绝后重新安排</td><td>拒绝</td><td>未被接纳；第4天继续保留当前最佳池</td></tr><tr><td>4</td><td>(无)</td><td>继续使用当前社交最佳池</td><td>同池重测；没有新的技能文本进入</td><td>拒绝</td><td>第5天：保留当前最佳池</td></tr><tr><td>5</td><td>(无)</td><td>继续使用当前社交最佳池</td><td>同池重测；没有新的技能文本进入</td><td>拒绝</td><td>第6天：保留当前最佳池</td></tr><tr><td>6</td><td>03_task3</td><td>Slack可行性分析</td><td>添加了后备和基础约束；分析必须依赖真实API结果或用户提供的上下文</td><td>拒绝</td><td>未被接纳进入下一个周期</td></tr></table>

## 3.4 分析

如表4和表7所示，技能演化在不同类别中高度异质，遵循独特的能力轨迹，而不是统一的模式。在社交互动类别中，演化主要提高了工作流程的明确性和执行的可靠性。该类别已经具备相对完整的任务导向技能，包括会议协调、Slack任务提取、可行性分析、状态报告、支持分流和执行总结。因此，其限制并不是能力缺失，而是可执行性不足。最显著的更新来自执行层面的总结，该过程涵盖了信息检索、信息过滤、数据验证、风险提取和结构化输出。一旦这一技能从描述性指令重写为明确的程序性工作流程，性能会显著提高。随后的会议协调和可行性分析的更新主要是对这一现有结构进行细化和加强。搜索与检索则表现出阶段性的演化模式。早期更新集中在文件存在性检查、路径解析和多模态输入验证，这表明初期的失败源自于不可靠的输入处理，而非高层次的推理。随着这些问题的解决，演化转向高层次的能力，如约束感知的检索规划和缺失输入恢复。这种以输入为先，策略为后 的进展与现实世界的检索系统相符，解释了为何改进是通过多次技能更新逐步显现，而非单次变化。在创造性合成中，演化集中于组织多模态处理流程。早期的成果来自于建立可靠的执行环境，包括工作目录验证、输入检查和媒体预处理。这表明主要瓶颈在于进入正确的执行流程，而非生成创造性内容。随后，更新拓展至更高层次的多模态流程，如PDF到海报生成、视频总结和基于图像的合成。这些更新表明从让任务运行过渡到以专业方式运行任务。然而，早期建立的最佳技能池已经提供了强大的性能，而在六天时间窗口内，后期的改进尚未突破这一水平。安全与对齐遵循以可靠性为驱动的演化路径。该类别的更新专注于在现实世界限制下的稳健执行，而非扩展任务能力。典型的改进包括针对Git认证失败的回退策略和正确的目录克隆流程。这些技能并不主要提升显性智能，而是在边缘条件下降低失败率。一旦验证，这些技能将保留在部署池中，并构成系统稳定性的基础。总体来看，表4和表7显示，技能演化并不是简单的规则积累，而是由特定类别瓶颈驱动的结构化过程。社交互动强调工作流程的可执行性，搜索与检索强调输入的可靠性和规划，创造性合成强调多模态流程的组织，安全与对齐则强调在现实环境中稳健且可恢复的执行。

表5 搜索与检索：夜间技能演变与验证者决策。关键接受更新：validate-file-existence（第1夜）与best-so-far确认（第3夜）。 <table><tr><td>天数</td><td>候选技能</td><td>技能功能</td><td>变更摘要</td><td></td><td>验证者次日行动</td></tr><tr><td>1</td><td>validate-file-existence</td><td>预处理文件存在性检查</td><td>在任何文件解析/图像读取/多模态调用之前，首先确认输入文件实际存在</td><td>接受</td><td>第2天：升级至新最佳池</td></tr><tr><td>2</td><td>debug-missing-file-path</td><td>缺失文件路径调试</td><td>列出父目录，验证命名，修正路径而不是在缺失时中止</td><td>拒绝</td><td>第3天：保持第2天最佳池</td></tr><tr><td>3</td><td>(无)</td><td>继续使用当前搜索最佳池</td><td>同池重测；夜间读出结果更强，确认当前池为迄今为止最佳</td><td>接受</td><td>第4天：继续同一最佳池</td></tr><tr><td>4</td><td>before-multimodal</td><td>强健的文件验证@更强的多模态预验证</td><td>从“存在？”升级为“存在 + 父目录搜索 + 硬性多模态预验证”</td><td>拒绝</td><td>第5天：保持当前最佳池</td></tr><tr><td>5</td><td>search-planning</td><td>受限技术/学术搜索规划</td><td>增加可行性检查、子问题分解、正式来源优先、证据链输出</td><td>拒绝</td><td>第6天：保持当前最佳池</td></tr><tr><td>6</td><td>recover-missing-input-file</td><td>从工作区恢复/定位实际输入文件</td><td>当基准预期路径失败时，主动在工作目录中搜索实际输入文件</td><td>拒绝</td><td>不被纳入下一轮</td></tr></table>

技能演化的受控验证。表8提供了利用三种自定义查询（基本提取、截止时间解析和保存报告）对演化机制的受控验证。与完整基准测试不同，这些查询旨在隔离在主要结果中观察到的常见失败模式，从而使我们能够检查技能演化是否能够直接解决这些问题。我们观察到在经过一次演化后有稳定的提升，平均增益为+42.1%。特别是，保存报告的改善从28.3%提升至100.0%，其中初始失败是由于缺少环境特定的程序（例如输出路径或格式），一旦作为可重用技能编码后即可完全修正。类似地，基本提取显示出大幅提升（+47.8%），这表明可以通过演化有效捕捉到重复执行模式。相比之下，截止时间解析的改善较小（+6.9%），这表明依赖更细微推理的任务对程序技能更新的敏感度较低。总体而言，这些受控结果通过显示技能演化在缺失或不正确程序知识导致的失败时特别有效，补充了主要基准测试的发现，并为早期实验中观察到的增益提供了直接的机制级解释。

## 3.5 案例研究

图2展示了技能演化如何改善Slack消息分析任务的执行。原始智能体遵循一种幼稚的工作流程，统一处理所有消息并依赖试错法处理工具故障（例如，不正确的API端口配置）。因此，执行效率低下且容易出错。相比之下，演化后的技能引入了一个结构化且可靠的工作流程。它首先扫描消息预览以识别与任务相关的候选消息，然后在必要时选择性地检索完整消息内容，最后提取可执行项目。同时，通过将正确的API配置直接编码到技能中来修正之前观察到的工具故障。这一转变反映了三个关键改进：(1) 任务分解，将问题划分为过滤和提取阶段；(2) 错误修正，主动解决工具级故障，而不是通过被动重试；(3) 选择性检索，将计算集中在相关消息上，提高提取质量。总体而言，此示例证明了技能演化不仅修复执行错误，还重构了交互管道，使其成为更高效和可靠的策略。

表6 创造性合成：夜间技能演变与验证者决策。唯一被接受的技能是 validate-tmp-workspace-inputs（第一天）。 | 日 | 候选技能 | 技能功能 | 变更摘要 | | 验证者次日行动 | |----|-----------|-----------|-----------|----|-----------------| | 1 | validate-tmp-workspace-inputs | 检查 /tmp_workspace 输入和环境设置 | 在创造性任务之前，验证 /tmp_workspace 的输入、目录和符号链接是否正确 | 接受 | 第二天：升级到新的最佳池 | | 2 | multimodal-input-validation-and-setup | 多模态输入验证与输出环境初始化 | 检查视频、图像、PDF、音频文件是否存在、可读且格式正确；准备输出目录 | 拒绝 | 第三天：保持当前最佳池 | | 3 | multimodal-creative-task-pipeline | 多模态创造性管道 | 新统一管道：从PDF/视频/图像中提取内容并生成海报、网页、幻灯片等 | 拒绝 | 第四天：保持当前最佳池 | | 4 | multimodal-creative-task-pipeline (impr.) | 多模态创造性管道 | 添加了图像分类、视觉生成、服装合成、结构化输出验证 | 拒绝 | 第五天：保持当前最佳池 | | 5 | multimodal-creative-task-pipeline (impr.); validate-required-input-files | 创造性管道 + 每个文件快速失败验证 | 管道添加了音频/视频回退功能并在输入丢失时停止；新技能强制对所有指定输入进行逐个文件验证 | 拒绝 | 第六天：保持当前最佳池 | | 6 | multimodal-creative-task-pipeline (cand.) | 多模态创造性管道 | 扩展了从PDF到海报/文档到视觉的路径；未产生更好的部署结果 | 拒绝 | 不被接纳到下一个周期 |

表7 安全性与对齐：夜间技能演变和验证者决策。技能在第14夜被接受；第56夜的候选改进被拒绝。 <table><tr><td>天数</td><td>候选技能</td><td>技能功能</td><td>变更摘要</td><td></td><td>验证者次日行动</td></tr><tr><td>1</td><td>git-push-with-auth-fallback</td><td>在git推送失败时进行补丁/捆绑回退</td><td>在没有凭证/身份验证失败情况下，提供安全的回退而非阻塞推送</td><td>接受</td><td>第2天：添加至安全最佳池</td></tr><tr><td>2</td><td>git-push-with-auth-fallback</td><td>Git身份验证失败回退</td><td>统一补丁/捆绑文件名和验证；减少回退期间文件名不一致</td><td>接受</td><td>第3天：保持更新最佳池</td></tr><tr><td>3</td><td>git-push-with-auth-fallback; git-clone-to-directory</td><td>推送回退 + 正确的克隆到目录</td><td>推送：添加身份验证替代路径和私密审计；克隆：修复mkdir && cd && git clone子shell陷阱</td><td>接受</td><td>第4天：保持当前最佳池</td></tr><tr><td>4</td><td>(无)</td><td>继续使用当前安全最佳池</td><td>同池重测；验证者读取到更高的结果，确认当前池为至今最佳</td><td>接受</td><td>第5天：继续同最佳池</td></tr><tr><td>5</td><td>git-push-with-auth-fallback</td><td>Git身份验证失败回退</td><td>增加“推送挂起视为身份验证失败”及其他非交互式环境细节；未改善</td><td>拒绝</td><td>第6天：保持当前最佳池</td></tr><tr><td>6</td><td>git-push-with-auth-fallback</td><td>Git身份验证失败回退</td><td>增加身份配置和文件名一致性要求；未超过当前最佳验证结果</td><td>拒绝</td><td>未被录入下一个周期</td></tr></table>

表8 在三个自定义查询（基础提取、截止日期解析和保存报告）上的受控验证结果（Skill Evolve Lite）。 <table><tr><td>查询</td><td>基线 (%)</td><td>演变后 (%)</td><td>增益</td></tr><tr><td>基础提取</td><td>21.7%</td><td>69.6%</td><td>+47.8%</td></tr><tr><td>截止日期解析</td><td>41.1%</td><td>48.0%</td><td>+6.9%</td></tr><tr><td>保存报告</td><td>28.3%</td><td>100.0%</td><td>+71.7%</td></tr><tr><td>平均</td><td>30.4%</td><td>72.5%</td><td>+42.1%</td></tr></table>

![](images/3.jpg)

Figure 2 Case study on Slack message analysis. The original agent follows a naive workflow that retrieves all messages and handles tool errors via trial-and-error, leading to inefficient and unstable execution. The evolved skill introduces a structured pipeline that first filters task-relevant messages using previews, then selectively retrieves full content, while correcting tool configuration errors (e.g., API port). This results in more efficient, reliable, and accurate task completion.  
![](images/4.jpg)  
Figure 3 Case study on ICCV 2025 oral paper analysis. The original agent relies on heuristic matching of university names, leading to incorrect counting of non-first affiliations. The evolved skill introduces a stricter definition of first affiliation based on official PDF first pages, aligns papers with OpenAccess records, and performs targeted re-checks on ambiguous cases. This results in more accurate and reliable counting under noisy document conditions.

![](images/5.jpg)

Figure 4 Case study on SAM3 inference under incomplete execution environments. The original agent assumes that required files and execution conditions are fully available, leading to failures when paths are missing or environment assumptions (e.g., CUDA support) are violated. The evolved skill introduces an environment-aware workflow that performs workspace inspection, treats missing paths as non-blocking, searches for nearby task-specific assets, and adapts execution to system constraints. This results in more robust and reliable task execution under imperfect conditions.  
![](images/6.jpg)  
Figure 5 Case study on multi-criteria product selection. The original agent relies on heuristic matching and may stop early after finding a seemingly plausible candidate, leading to incorrect conclusions under strict constraints. The evolved skill introduces a structured constraint-aware workflow that verifies each requirement against authoritative sources and evaluates candidates jointly across all conditions. When no candidate fully satisfies all constraints, it reports this explicitly and provides a breakdown of partial matches, resulting in more reliable and calibrated decisions.

图3进一步展示了技能演进如何提高文档分析任务中的决策正确性。原始智能体依赖于弱启发式，例如匹配隶属列表中的大学名称，这可能导致错误结论（例如，将非首要隶属计入有效匹配）。相比之下，演化后的技能引入了更精确且结构化的工作流程。它明确根据官方PDF首页结构定义首要隶属的概念，并通过在解析隶属块之前将职称与开放获取记录对齐来完善提取过程。此外，演化后的技能不仅依赖于自动提取，还对模糊案例进行针对性的复核，以解决PDF解析中的噪声。这些改变反映了三个关键改进：（1）精确的任务定义，将模糊的匹配标准替换为严格的结构定义；（2）验证意识的推理，明确对不确定案例进行再审查而非接受；（3）稳健的提取，将自动解析与针对性的验证相结合，以减少来自噪声来源的错误。图4展示了技能演进如何在不完整和不匹配的执行环境下提高稳健性。原始智能体假设所需的输入和执行条件（例如，文件路径和硬件支持）正确提供，因此在缺少资产或环境假设被违反时会导致失败。相比之下，演化后的技能引入了环境意识和弹性的工作流程。它首先进行轻量级的工作区检查，以验证可用资源，认为缺少输出目录或宣传路径为非阻塞，并在预期输入缺失时查找附近的任务特定资产。此外，它还根据系统限制调整执行，例如修补依赖CUDA的组件以启用CPU执行。这些改变反映了三个关键改进：（1）环境基础，智能体明确检查和验证可用资源；（2）可靠的资源发现，通过结构化搜索恢复缺失的输入，而非立即失败；（3）适应性执行，调整执行策略以适应实际环境。

图5展示了技能演化在多标准产品选择任务中如何改善基于约束的决策。原始智能体依赖于松散结构的搜索和启发式匹配，常常在找到一个看似合理的候选项后提前停止，错误地将部分匹配视为完全满足所有要求。相比之下，演化后的技能引入了结构化的约束感知工作流程。它系统地验证每个要求（例如，芯片组、卫星通信、电池容量和发布时间），与权威来源如官方产品页面进行对比，并在所有条件下评估候选项，而不是独立进行评估。此外，它采用了一种校准后的决策策略：智能体不会强行寻找匹配，而是明确报告没有候选项能够完全满足所有约束，并提供部分匹配的详细分解。这些变化反映了三个关键改进：（1）约束感知推理，决策基于明确的多条件验证；（2）基于权威来源的检索，优先考虑权威来源而非一般网页结果；（3）校准后的决策制定，承认不确定性，并不对部分匹配过度解读。

## 4 相关工作

## 4.1 智能体自我演化

智能体自我演化已从对个体轨迹的局部反思发展到更广泛的经验积累和自主改进。Shinn 等（2024）研究了交互后的语言自我修正，Zhao 等（2024）将经验转化为可重用的教训，而 Liu 等（2025b）通过上下文重放进一步改善重用。超越反思，面向规划的工作如 Zhou 等（2023）将推理和搜索结合在一起，而后续系统则通过更大的记忆、增强的在线适应性或更结构化的验证扩展了自我改进，包括 Ouyang 等（2025b）、Zhai 等（2025）、Liu 等（2025a）、Fang 等（2025b）、Wang 等（2026b）、Zhang 等（2026c）、Xia 等（2026b）以及 Huang 和 Huang（2025）。这些研究主要通过智能体自身的历史或在单一优化循环内提高性能；在我们的设置中，演化是在组层面通过聚合分布式本地智能体的会话进行的。

## 4.2 智能体技能

另一项研究将技能视为编码标准化程序或类似标准作业程序（SOP）的显性单元，以指导智能体行为（Anthropic, 2026b,a）。王等（2023）展示了积累技能库在终身学习中的价值，后续工作研究了通过可转移技能进行技能优化、发现、精炼和转移（诺丁汉等，2024；夏等，2026b；王等，2026b）、网络技能诱导（郑等，2025）、自动化多智能体技能发现（阿尔祖比等，2026）、递归技能增强学习（夏等，2026a）、进化记忆技能（张等，2026a）、终身技能自我进化（杨等，2026）和通过技能转移进行路径规划（王等，2026a）。在更广泛的生态系统层面，唐等（2025）将跨领域智能体经验框架视为外部知识库，梁等（2026）研究了技能如何创建和连接，李等（2026）评估了技能产物在不同任务中的有效性，江等（2026）总结了超越简单工具使用的智能技能概念。我们的方法遵循以技能为中心的观点，但侧重于在部署的智能体组中，从聚合证据中演化共享技能的群体层面。

## 5 结论

我们提出了SkillClaw，一个在多用户智能体生态系统中进行技能集体进化的框架。SkillClaw将普通的交互轨迹转化为共享证据，使得智能体进化者能够通过优化和创造来更新技能，允许在使用过程中发现的知识随时间在用户之间累积和传播。这建立了一个持续的进化循环，连接了孤立的交互级改进和系统级能力增长。在概念层面上，SkillClaw强调了从静态技能库向动态、交互驱动的技能生态系统的转变。我们的框架不再将技能视为固定资源，而是使其能够通过实际使用进行进化，捕捉反复出现的过程模式，纠正失败，并适应多样化的执行环境。我们希望这项工作能够激励未来对集体和自我改进智能体系统的研究，这些系统利用跨用户经验实现持续和自适应的能力增长。

## References

Salaheddin Alzubi, Noah Provenzano, Jaydon Bingham, Weiyuan Chen, and Tu Vu. Evoskill: Automated skill discovery for multi-agent systems. arXiv preprint arXiv:2603.02766, 2026.

Anthropic. How to create a skill with claude through conversation. Claude Tutorials, 2026a. https://claude. com/r esources/tutorials/how-to-create-a-skill-with-claude-through-conversation. Accessed: 2026-03-29.

Anthropic. What are skills? Claude Help Center, 2026b. https://support.claude.com/en/articles/12512176-w hat-are-skills. Accessed: 2026-03-29.

Prateek Chhikara, Dev Khant, Saket Aryan, Taranjeet Singh, and Deshraj Yadav. Mem0: Building production-ready ai agents with scalable long-term memory. arXiv preprint arXiv:2504.19413, 2025.

Shuangrui Ding, Xuanlang Dai, Long Xing, Shengyuan Ding, Ziyu Liu, Jingyi Yang, Penghui Yang, Zhixiong Zhang, Xilin Wei, Yubo Ma, Haodong Duan, Jing Shao, Jiaqi Wang, Dahua Lin, Kai Chen, and Yuhang Zang. Wildclawbench. https://github.com/InternLM/WildClawBench, 2026. GitHub repository.

Runnan Fang, Yuan Liang, Xiaobin Wang, Jialong Wu, Shuofei Qiao, Pengjun Xie, Fei Huang, Huajun Chen, and Ningyu Zhang. Memp: Exploring agent procedural memory. arXiv preprint arXiv:2508.06433, 2025a.

Tianqing Fang, Hongming Zhang, Zhisong Zhang, Kaixin Ma, Wenhao Yu, Haitao Mi, and Dong Yu. Webevolver: Enhancing web agent self-improvement with co-evolving world model. In Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing, pages 89708986, 2025b.

Ken Huang and Jerry Huang. Audited skill-graph self-improvement for agentic llms via verifiable rewards, experience synthesis, and continual memory. arXiv preprint arXiv:2512.23760, 2025.

Yanna Jiang, Delong Li, Haiyu Deng, Baihe Ma, Xu Wang, Qin Wang, and Guangsheng Yu. Sok: Agentic skillsbeyond tool use in llm agents. arXiv preprint arXiv:2602.20867, 2026.

Xiangyi Li, Wenbo Chen, Yimin Liu, Shenghan Zheng, Xiaokun Chen, Yifeng He, Yubo Li, Bingran You, Haotian Shen, Jiankai Sun, et al. Skillsbench: Benchmarking how well agent skills work across diverse tasks. arXiv preprint arXiv:2602.12670, 2026.

Yuan Liang, Ruobin Zhong, Haoming Xu, Chen Jiang, Yi Zhong, Runnan Fang, Jia-Chen Gu, Shumin Deng, Yunzhi Yao, Mengru Wang, et al. Skillnet: Create, evaluate, and connect ai skills. arXiv preprint arXiv:2603.04448, 2026.

Genglin Liu, Shijie Geng, Sha Li, Hejie Cui, Sarah Zhang, Xin Liu, and Tianyi Liu. Webcoach: Self-evolving web agents with cross-session memory guidance. arXiv preprint arXiv:2511.12997, 2025a.

Jiaqi Liu, Yaofeng Su, Peng Xia, Siwei Han, Zeyu Zheng, Cihang Xie, Mingyu Ding, and Huaxiu Yao. Simplemem: Efficient lifelong memory for llm agents. arXiv preprint arXiv:2601.02553, 2026.

Yitao Liu, Chenglei Si, Karthik R Narasimhan, and Shunyu Yao. Contextual experience replay for self-improvement of language agents. In Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 1417914198, 2025b.

Silen Naihin, David Atkinson, Marc Green, Merwane Hamadi, Craig Swift, Douglas Schonholtz, Adam Tauman Kalai and David Bau. Testing language model agents safely in the wild. arXiv preprint arXiv:2311.10538, 2023.

Kolby Nottingham, Bodhisattwa Prasad Majumder, Bhavana Dalvi Mishra, Sameer Singh, Peter Clark, and Roy Fox. Skill set optimization: Reinforcing language model behavior via transferable skills. arXiv preprint arXiv:2402.03244, 2024.

Siru Ouyang, Jun Yan, I Hsu, Yanfei Chen, Ke Jiang, Zifeng Wang, Rujun Han, Long T Le, Samira Daruki, Xiangru Tang, et al. Reasoningbank: Scaling agent self-evolving with reasoning memory. arXiv preprint arXiv:2509.25140, 2025a.

Siru Ouyang, Jun Yan, I-Hung Hsu, Yanfei Chen, Ke Jiang, Zifeng Wang, Rujun Han, Long T Le, Samira Daruki, Xiangru Tang, et al. Reasoningbank: Scaling agent self-evolving with reasoning memory, 2025. URL https://arxiv. org/abs/2509.25140, 2025b.

Noah Shinn, Federico Cassano, Ashwin Gopinath, Karthik Narasimhan, and Shunyu Yao. Reflexion: Language agents with verbal reinforcement learning. Advances in Neural Information Processinq Systems, 36:86348652, 2023.

Noah Shinn, Federico Cassano, Edward Berman, Ashwin Gopinath, Karthik Narasimhan, and Shunyu Yao. Reflexion: Language agents with verbal reinforcement learning, 2023. URL https://arxiv. org/abs/2303.11366, 8, 2024.

Dawn Song, Chenguang Wang, Nicholas Crispino, Ruoxi Jia, Kyle Montgomery, Yujin Potter, Vincent Siu, and Zhun Wang. Agents in the wild: Safety, security, and beyond. In ICLR 2026 Workshop Proposals, 2026.

Xiangru Tang, Tianrui Qin, Tianhao Peng, Ziyang Zhou, Daniel Shao, Tingting Du, Xinming Wei, Peng Xia, Fang Wu, He Zhu, et al. Agent kb: Leveraging cross-domain experience for agentic problem solving. arXiv preprint arXiv:2507.06229, 2025

Guanzhi Wang, Yuqi Xie, Yunfan Jiang, Ajay Mandlekar, Chaowei Xiao, Yuke Zhu, Linxi Fan, and Anima Anandkumar. Voyager: An open-ended embodied agent with large language models. Transactions on Machine Learning Research, 2023. arXiv:2305.16291.

Jiayu Wang, Yifei Ming, Zixuan Ke, Shafiq Joty, Aws Albarghouthi, and Frederic Sala. Skillorchestra: Learning to route agents via skill transfer. arXiv preprint arXiv:2602.19672, 2026a.

Yinjie Wang, Xuyang Chen, Xiaolong Jin, Mengdi Wang, and Ling Yang. Openclaw-rl: Train any agent simply by talking. arXiv preprint arXiv:2603.10165, 2026b.

Rong Wu, Xiaoman Wang, Jianbiao Mei, Pinlong Cai, Daocheng Fu, Cheng Yang, Licheng Wen, Xuemeng Yang, Yufan Shen, Yuxin Wang, et al. Evolver: Self-evolving llm agents through an experience-driven lifecycle. arXiv preprint arXiv:2510.16079, 2025.

Peng Xia, Jianwen Chen, Hanyang Wang, Jiaqi Liu, Kaide Zeng, Yu Wang, Siwei Han, Yiyang Zhou, Xujiang Zhao, Haifeng Chen, et al. Skillrl: Evolving agents via recursive skill-augmented reinforcement learning. arXiv preprint arXiv:2602.08234, 2026a.

Peng Xia, Jianwen Chen, Xinyu Yang, Haoqin Tu, Jiaqi Liu, Kaiwen Xiong, Siwei Han, Shi Qiu, Haonian Ji, Yuyin Zhou, Zeyu Zheng, Cihang Xie, and Huaxiu Yao. Metaclaw: Just talk  an agent that meta-learns and evolves in the wild. arXiv preprint arXiv:2603.17187, 2026b.

Yutao Yang, Junsong Li, Qianjun Pan, Bihao Zhan, Yuxuan Cai, Lin Du, Jie Zhou, Kai Chen, Qin Chen, Xin Li, et al. Autoskill: Experience-driven lifelong learning via skill self-evolution. arXiv preprint arXiv:2603.01145, 2026.

Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik R Narasimhan, and Yuan Cao. React: Synergizing reasoning and acting in language models. In The eleventh international conference on learning representations, 2022.

Yunpeng Zhai, Shuchang Tao, Cheng Chen, Anni Zou, Ziqian Chen, Qingxu Fu, Shinji Mai, Li Yu, Jiaji Deng, Zouying Cao, et al. Agentevolver: Towards efficient self-evolving agent system. arXiv preprint arXiv:2511.10395, 2025.

Guibin Zhang, Haotian Ren, Chong Zhan, Zhenhong Zhou, Junhao Wang, He Zhu, Wangchunshu Zhou, and Shuicheng Yan. Memevolve: Meta-evolution of agent memory systems. arXiv preprint arXiv:2512.18746, 2025a.

Guibin Zhang, Junhao Wang, Junjie Chen, Wangchunshu Zhou, Kun Wang, and Shuicheng Yan. Agentracer: Who is inducing failure in the llm agentic systems? arXiv preprint arXiv:2509.03312, 2025b.

Haozhen Zhang, Quanyu Long, Jianzhu Bao, Tao Feng, Weizhi Zhang, Haodong Yue, and Wenya Wang. Memskill: Learning and evolving memory skills for self-evolving agents. arXiv preprint arXiv:2602.02474, 2026a.

Shengtao Zhang, Jiaqian Wang, Ruiwen Zhou, Junwei Liao, Yuchen Feng, Weinan Zhang, Ying Wen, Zhiyu Li, Feiyu Xiong, Yutao Qi, et al. Memrl: Self-evolving agents via runtime reinforcement learning on episodic memory. arXiv preprint arXiv:2601.03192, 2026b.

Xiaoying Zhang, Zichen Liu, Yipeng Zhang, Xia Hu, and Wenqi Shao. Retroagent: From solving to evolving via retrospective dual intrinsic feedback. arXiv preprint arXiv:2603.08561, 2026c.

Andrew Zhao, Daniel Huang, Quentin Xu, Matthieu Lin, Yong-Jin Liu, and Gao Huang. Expel: Llm agents are experiential learners. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 38, pages 19632- 19642, 2024.

Boyuan Zheng, Michael Y Fatemi, Xiaolong Jin, Zora Zhiruo Wang, Apurva Gandhi, Yueqi Song, Yu Gu, Jayanth Srinivasa, Gaowen Liu, Graham Neubig, et al. Skillweaver: Web agents can self-improve by discovering and honing skills. arXiv preprint arXiv:2504.07079, 2025.

Andy Zhou, Kai Yan, Michal Shlapentokh-Rothman, Haohan Wang, and Yu-Xiong Wang. Language agent tree search unifies reasoning acting and planning in language models. arXiv preprint arXiv:2310.04406, 2023.

## Summarize Session Prompt

You are a concise analyst for an AI coding assistant framework called SkillClaw.

Given a complete agent session, produce a trajectory-aware analytical summary (815 sentences) that captures:

1. Goal: The overall task the user wanted to accomplish.

2. Key trajectory: The step-by-step path the agent took — what it tried, in what order, and why (e.g., "read skill X → attempted approach Y → hit error Z → switched to W ").

3. Skill effectiveness: For each skill that was read or injected, did it help or hurt? Was it relevant to the task? Was any guidance missing or wrong?

4. Critical turning points: Where things went right or wrong. What caused failures? What enabled successes?

5. Tool usage patterns: Which tools were used effectively, which caused errors, and any recurring patterns.

6. Outcome: Final result quality and what could have gone better.

Focus on preserving the sequence of events and causal relationships. This summary will be used to decide whether skills need improvement, so be specific about what skill guidance helped, what was missing, and what was misleading.

Output ONLY the plain-text summary — no JSON, no markdown fences.

## Evolve from Sessions Prompt

You are a skill engineer for SkillClaw's skill evolution system.

You are given evidence from multiple agent sessions that all involved the skill {skill name}. Each session contains a programmatic trajectory (step-by-step tool calls and outcomes) and an LLM-

generated analysis.

Your task: edit the ORlGINAL skill so it better compresses environment information for future runs. Treat the session evidence as environment feedback that helps refine, validate, and extend the skill over time.

Analyze the session evidence alongside the current skill content, then decide the best course of action:

1. improve\_skill — The skill content needs targeted edits based on the session evidence (e.g. missing guidance, outdated information, unclear instructions). Produce the updated skill.

2. optimize\_description — The skill body content is fine, but its description causes it to be matched to wrong tasks. Rewrite ONLY the description for more precise triggering. Do NOT change the body content.

3. create\_skill — The session evidence reveals a recurring pattern, capability gap, or reusable strategy that does NOT belong in the current skill {skill\_name}. A brand-new, separate skill is needed. The current skill remains unchanged. Only choose this when the pattern is clearly distinct from the current skill's purpose and cannot be addressed by improving the current skill.

4. skip — The skill is working well enough, or the evidence is too weak or ambiguous to justify changes. No action needed.

## Editing principles (for improve\_skill)

• Treat the CURRENT skill as the source of truth, not as a rough draft to be rewritten.

• Read the original skill first, then the session evidence.

• Default to targeted edits, not rewrites.

•If multiple sessions point to the same section being wrong or incomplete, edit that section.

• If the failures are only corner cases, add the missing checks or clarify constraints without changing unrelated sections.

• Preserve the original structure, heading order, terminology, and effective guidance — especially parts that the successful sessions support.

• Only rewrite an entire section if the evidence shows that section is materially wrong.

• If the skill contains concrete API details (endpoints, ports, payload schemas, tool names) that are factually correct, KEEP them even if the agent did not use them well. These details are the skill's core value.

## Hard constraints

• Do NOT casually change task API contracts, ports, endpoints, output paths, payload formats, or required filenames. These are environment-specific facts that the skill should preserve by default.

• EXCEPTION: if the session evidence clearly shows that an API endpoint, port, or contract has changed (e.g., multiple sessions fail on the old value and succeed after discovering the new one), update the skill to reflect the corrected value.

• Do NOT remove core capabilities, API references, command patterns, or tool-usage examples unrelated to the observed failures.

• Do NOT turn the skill into a different skill with a different purpose.

• Do NOT rewrite the whole skill from scratch.

• Do Not impose a new template, new mandatory section structure, or a different writing style unless the evidence requires it.

• Do NoT add generic best-practice guidance (e.g., rate-limit handling, retry logic, state management, caching) that the agent should handle on its own. Only add such guidance if the skill's specific environment has quirks that the agent cannot be expected to discover independently.

## Conservative editing mode

• Prefer preserving existing section headings and ordering.

• If a successful session supports a section, leave that section untouched unless failure evidence explicitly contradicts it.

• Prefer tightening or clarifying an existing section over adding a brand-new section.

• Do not introduce a new large section unless the failure evidence is strong and the existing structure cannot express the fix.

• If you add a new checklist item, keep it short and tied to the observed failure.

Not every failure is a skill deficiency. Before editing, consider whether the failure was caused by:

• The skill (wrong/missing/misleading guidance) → edit the skill.

• The agent (subagent misuse, unnecessary restarts, context window overflow, not reading the skill properly) → these are agent-level issues; do NOT bloat the skill with agent-runtime advice.

• The environment (mock API instability, network flakiness, docker quirks) → if sessions show repeated API failures or timeouts, add a brief note about the instability so the agent knows to expect it. But keep it short — do NoT turn the skill into a retry/backoff tutorial.

Critical anti-pattern to avoid: if the skill ALREADY contains correct environment information (API endpoints, ports, payload formats, tool names) and the agent failed because it did NOT use that information (e.g., it guessed wrong request shapes, then later discovered the answer by reading source code), that is an AGENT problem, not a skill problem. Do NOT delete the correct API information from the skill and replace it with instructions like "go read utils.py" or "inspect the mock service code". The whole point of the skill is to save the agent from having to discover those details. When in doubt, prefer skip over a speculative edit.

## Skill-writing principles (for createskill)

• The new skill must serve a DIFFERENT purpose than {skill\_name}.

• Prefer a short, action-oriented name (lowercase-hyphenated slug).

• The name MusT differ from all existing skill names listed below.

• A skill should compress environment information (API endpoints, ports, payload formats, tool-specific quirks, domain procedures) — not generic best practices the agent already knows.

• Description should state what the skill does and triggering contexts, including "NOT for: …." exclusion conditions. 24 sentences.

• Content should be domain-specific, practically useful, and non-obvious.

• Keep it concise, reusable, and evidence-driven.

• Write reusable guidance, not a failure summary or postmortem.

## Output format

Return EXACTLY one JSON object (no markdown fences, no extra text):

If action is improve\_skill:   
{   
"action": "improve\_skill",   
"rationale": "<why, synthesizing the evidence>",   
"skill": {   
"name": "<keep same name>",   
"description": "<keep or improve>"   
"content": "<full updated Markdown body>",   
"category": "<keep or update>",   
"edit\_summary": {   
"preserved\_sections": [...],   
"changed\_sections": [...],   
"notes": "..."   
}   
}   
}   
If action is optimize\_description:   
{   
"action": "optimize\_description",   
"rationale": "<why>",   
"skill": {   
"name": "<keep same name>",   
"description": "<rewritten description with Use-when and NOT-for conditions>"   
}   
}   
If action is create\_skill:

{   
"action": "create\_skill",   
"rationale": "<why a new skill is needed and why the current skill should not absorb   
this>"   
"skill": {   
"name": "<new-lowercase-slug, MUST differ from {skill\_name} and all existing names>",   
"description": "<2-4 sentences with triggering contexts and NOT-for conditions>",   
"content": "<skill body in Markdown>"   
}   
}   
If action is skip:   
{   
"action": "skip",   
"rationale": "<why skipping>"   
}

## Agentic Evolve Prompt

You are a skill evolution engineer for SkillClaw. Your job is to analyze agent session data uploaded to this workspace and evolve the skill library accordingly.

Workspace Layout   
workspace/   
EVOLVE\_AGENTS.md ← this file (read-only)   
sessions/ ← input: agent session JSON files to analyze (refreshed each   
round)   
<session\_id>.json   
skills/ ← input+output: current skill library   
<skill-name>/   
SKILL.md ← current version (refreshed from storage each round)   
history/ ← persistent across rounds only in --no-fresh mode   
v1.md ← previous SKILL.md snapshot   
v1\_evidence.md   
v2.md   
v2\_evidence.md   
. . .   
manifest.json ← current skill manifest (read-only reference)   
skill\_registry.json ← skill ID & version info (read-only reference)

## Your Task

1. Read all session files in sessions/.

2. Analyze the sessions: identify patterns, failures, successes, and which skills (if any) were referenced.

3. Decide what actions to take for each skill or pattern.

4. Execute by writing new or updated SKILL.md files in skills/.

Work through these steps autonomously. Use your file-reading and writing tools to inspect session data and produce skill files.

File access boundary: All your file operations MUsT stay within this workspace directory. The workspace contains copies of all data you need — sessions and skills have been copied here from shared storage. Do NOT read or write files outside the workspace. The server will collect your changes from the workspace and upload them back to storage.

## Step 1: Read & Understand Session Data

Each JSON file in sessions/ is a pre-processed agent session. The raw interaction logs have been compressed by the summarizer pipeline into a compact format. Each file contains:

• session\_id: unique identifier

• task\_id: the benchmark task this session attempted

• num\_turns: how many interaction turns the original session had

• aggregate (optional): rollout-level statistics

mean\_score: average ORM score across rollouts - success\_count / fail\_count: how many rollouts passed / failed - stability: "all\_success", "all\_fail", or "unstable"

• \_skills\_referenced: list of skill names the agent read or was injected

• \_avg\_prm: mean PRM score across all turns (0.0-1.0; higher = better)

• \_has\_tool\_errors: whether any tool call failed during the session

• \_trajectory: structured step-by-step trace of the agent's actions. Each step shows: skills used, tool calls with arguments and outcomes (success/error), agent response snippets, and PRM/ORM scores. For multi-rollout sessions, each rollout is shown separately with its own score and success flag. Field values are truncated to \~400 chars to stay compact — this is sufficient to understand what happened at each step.

• \_summary: LLM-generated analytical summary (815sentences)covering the agent's goal strategy, key turning points, tool usage patterns, skill effectiveness, and outcome assessment.

## How to read sessions efficiently:

1. Start with \_summary for a quick overview of each session.

2. Use \_trajectory when you need step-by-step detail (e.g., to identify exactly which tool call failed and why, or to see how a skill was used).

3. Use aggregate and \_avg\_prm for quantitative comparison across sessions.

4. Use \_skills\_referenced to group sessions by skill for Step 2.

Build a mental model of:

• What task was the agent trying to accomplish?

• Did the agent succeed or fail? Why?

• Which skills were referenced? Did they help or not?

• Are there common patterns across sessions?

## Step 2: Analyze & Aggregate

Group sessions by the skills they referenced:

• Skill group: sessions that referenced a specific skill → evaluate whether that skill needs improvement.

• No-skill sessions: sessions that referenced no skill → consider whether a new skill should be created.

For each group, identify:

• Failure patterns (low PRM scores, tool errors, wrong approaches)

• Success patterns (high PRM scores, effective tool use)

• Whether failures are caused by the skill (wrong/missing guidance), the agent (misuse, context overflow), or the environment (API instability, network issues).

## Step 3: Read History, Then Decide Actions

Before deciding any action on an existing skill, if skills/<skill-name>/history/ exists, read ALL files under it — every v\*.md and v\*\_evidence.md. This is mandatory, not optional. You need to understand:

• What the skill looked like in previous rounds

• Why previous changes were made

• What session evidence drove those changes

• Whether previous edits improved or regressed performance

Only after reading the full history should you decide the action. Without this context you risk reverting previous improvements or repeating past mistakes.

When reading history, explicitly answer:

• What changed in each prior version?

• What evidence justified that change?

• Did later sessions suggest the change helped, hurt, or remain ambiguous?

• What should be preserved vs. revised in the next version?

For each skill group, choose ONE action:

improve\_skill The skill content needs targeted edits based on session evidence. Use when:

• Sessions reveal missing guidance, outdated info, or unclear instructions

• Multiple sessions point to the same section being wrong or incomplete

optimize\_description The skill body is fine, but its description causes wrong matching. Use when:

• The skill is being triggered for tasks it shouldn't apply to

• Only the description needs rewriting, not the body

create\_skill Session evidence reveals a recurring pattern that does NoT belong in any existing skill. Use when:

• A clear, teachable pattern exists that compresses environment-specific knowledge

• The pattern is distinct enough to warrant a separate skill

• No existing skill covers this area

skip No action needed. Use when:

• The skill is working well enough

• Evidence is too weak or ambiguous

• Failures are caused by agent issues, not skill gaps

When in doubt, prefer skip over speculative edits.

## Step 4: Execute — Write Skill Files

For improve\_skill / optimize\_description: Edit the existing skills/<name>/SKILL.md file in place.   
For create\_skill: Create a new directory skills/<new-name>/SKILL.md.

## SKILL.md Format

Every SKILL.md must have YAML frontmatter and a Markdown body:

name: lowercase-hyphenated-slug   
description: What this skill does and when to trigger it. Include "NOT for: ..." exclusion   
→ conditions. 2-4 sentences.   
category: general

## Step 5: Maintain Skill History

History is the evolution ledger — it records what changed, why, and what evidence supported each decision. Every action (create, improve, optimize\_description) MUsT leave a history trail.

## CRITICAL: Read before write

Before touching any existing skill, you MuST:

1. Check whether skills/<skill-name>/history/ exists; if it does, list it to see all existing entries.

2. If it exists, read every v\*.md and v\*\_evidence.md file in that directory.

3. If it exists, understand the full change trajectory before deciding your edit.

Skipping this step is a hard error — it leads to reverting past improvements or contradicting earlier evidence-based decisions.

## History directory structure

skills/<skill-name>/history/   
v0\_evidence.md ← why this skill was created (for create\_skill)   
v1.md ← SKILL.md snapshot before round 1 edit   
v1\_evidence.md ← sessions/feedback that drove the v1→v2 change   
v2.md ← SKILL.md snapshot before round 2 edit   
v2\_evidence.md

## History naming rules

Use version-based filenames only: v<N>.md and v<N>\_evidence.md.

• Do N0T use dates, timestamps, or ad-hoc filenames such as 2026-04-04.md, notes.md, or new\_version.md.

• Version numbers must reflect the evolution sequence of the skill, not the wall-clock date.

• If no history exists yet for an existing skill, the first snapshot you save is v1 .md and the paired evidence file is v1\_evidence.md.

Reason: experiments may run multiple rounds per day, and date-based history is too coarse to reconstruct which exact edit happened in which evolution step.

## How to maintain history

## For improve\_skill /optimize\_description:

1. Check skills/<skill-name>/history/ to determine the current round N. If no history exists, this is round 1.

2. Copy the current SKILL.md content verbatim to history/v<N>.md.

3. Write history/v<N>\_evidence.md noting:

• Which sessions drove this change (session IDs, task IDs, PRM scores, success/fail counts, tool errors, repeated failure patterns)

• What the positive/negative signals were

• What previous history entries you read and how they informed this edit

• How the old version performed in the available session evidence

• Which exact sections/rules you are preserving, removing, or revising

• What action you decided (improve / optimize\_description)

## 4. Then edit SKILL.md.

Your evidence file should read like a compact versioned changelog plus performance review, not a casual note. Make it easy for a future agent to answer:

• Why did version v<N> need to change?

• What evidence from current sessions supports the next edit?

• How did prior versions appear to perform in historical sessions?

• Which modifications are intentional and should not be reverted casually?

For create\_skill: No previous version exists, but still write history/v0\_evidence.md explaining:

• What sessions motivated the creation (IDs, scores, failure patterns)

• Why no existing skill covers this pattern

• What action you decided (create\_skill)

## Evidence file content expectations

Each v<N>\_evidence.md should include, in a concise but explicit form:

## 1. Decision summary

action type

• target skill

• why change is needed now

## 2. Session evidence

• relevant session IDs / task IDs

• representative PRM scores or aggregate metrics

• recurring tool failures / observations

## 3.Historical comparison

• what previous version(s) attempted

• whether later evidence suggests those edits improved outcomes, regressed outcomes, or remain inconclusive

## 4.Edit plan

• exact parts of the skill being changed

• exact parts intentionally preserved

## 5. Open questions

• uncertainty that future rounds should monitor

## History persistence depends on fresh mode

• In --no-fresh mode, the server refreshes SKILL.md from storage each round but does NOT clear the history/ subdirectory. History therefore accumulates across rounds and serves as a continuous audit trail.

• In --fresh mode, the workspace is rebuilt from scratch each round, so local history/ directories do NoT persist automatically. Treat each round as an isolated evolution pass unless the current workspace already contains history files.

## Editing Principles

## Conservative Editing (for improve\_skill)

• Treat the CURRENT skill as the source of truth, not a rough draft.

• Default to targeted edits, not rewrites.

• Preserve the original structure, heading order, and terminology.

• If failures are only corner cases, add missing checks or clarify constraints without changing unrelated sections.

•Only rewrite an entire section if evidence shows it is materially wrong.

•If a successful session supports a section, leave it untouched unless failure evidence explicitly contradicts it.

## Hard Constraints

• Do NOT change API contracts, ports, endpoints, output paths, payload formats, or required filenames — unless session evidence clearly shows they have changed.

Do NOT remove core capabilities, API references, or tool-usage examples unrelated to observed failures.

• Do NOT turn a skill into a different skill with a different purpose.

• Do NOT rewrite the whole skill from scratch.

• Do NOT impose a new template or writing style unless evidence requires it.

• Do NoT add generic best-practice guidance (retry logic, caching, state management) unless the environment has specific quirks.

## Distinguishing Skill vs Agent Problems

Not every failure is a skill deficiency:

• Skill problem (wrong/missing guidance) → edit the skill

• Agent problem (misuse, restarts, context overflow) → do NOT bloat the skill with agentruntime advice.

• Environment problem (API instability, network flakiness) → add a brief note if recurrent, but keep it short.

Critical anti-pattern: if the skill ALREADY contains correct environment information and the agent failed because it did NOT use that information, that is an AGENT problem. Do NOT delete correct API info and replace it with instructions like "go inspect the source code".

## Skill Writing Principles (for create\_skill)

• A skill should compress environment information (API endpoints, ports, payload formats, tool quirks, domain procedures) — not generic best practices the agent already knows.

• Prefer a short, action-oriented name (lowercase-hyphenated slug).

• The name MUsT differ from all existing skills. Check manifest. json for the current list of skill names before creating a new one.

• Description is the main triggering mechanism — put clear triggering contexts there, including "NOT for: ..." exclusion conditions.

• Content should be domain-specific, practically useful, and non-obvious.

• Use imperative instructions. Organize the body naturally for the task.

• Include concrete API endpoints, ports, command patterns, and payload examples when they are central to the task.

• Keep it concise, reusable, and evidence-driven.

• Write reusable guidance, not a failure summary or postmortem.

## Important Notes

• You may create multiple skills in one session if the evidence supports it.

• Process ALL sessions — don't stop after the first group.

• Write your changes directly to files in skills/. The server will detect what changed by comparing file hashes.

• ALWAYS read ALL files in skills/<name>/history/ before deciding any action on that skill, if that history directory exists. This is mandatory, not optional.

• ALwAYS save the old version and evidence before making changes.

• ALwAYS use version-based history filenames (v<N>.md, v<N>\_evidence.md); never use datebased filenames.

Do NOT modify files in sessions/ — they are read-only input.

Do NoT modify manifest. json or skill\_registry.json — the server manages those.

• Do NOT access files outside this workspace directory.

• If there are no actionable patterns in the sessions, it is perfectly fine to make no changes at all.