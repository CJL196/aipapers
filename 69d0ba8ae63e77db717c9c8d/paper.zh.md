# Flow-Factory：流匹配模型中强化学习的统一框架

Bowen $\mathbf { P i n g ^ { 1 } }$ , Chengyou Jia1, Minnan Luo1, Hangwei Qian2, Ivor Tsang2 1西安交通大学 2新加坡A*STAR计算与算法研究中心及高性能计算研究所 jayceping6@gmail.com

# 摘要

强化学习已成为将扩散和流匹配模型与人类偏好对齐的一种前景广阔的范式，但实践者面临着代码库碎片化、模型特定实现和工程复杂性的问题。我们推出了 Flow-Factory，一个统一框架，通过模块化和基于注册表的架构解耦算法、模型和奖励。这种设计使新算法和架构的无缝集成成为可能，我们已在 Flux、Qwen-Image 和 WAN 视频模型中支持了 GRPO、DiffusionNFT 和 AWM。通过最小化实施开销，Flow-Factory 使研究人员能够轻松快速地原型设计和扩展未来的创新。Flow-Factory 提供生产就绪的内存优化、灵活的多奖励训练以及无缝的分布式训练支持。代码库可在 https://github.com/X-GenGroup/Flow-Factory 获取。

# 1 引言

近期在扩散和流匹配模型方面的进展彻底革新了图像、视频和多模态内容的生成建模（Song et al., 2020；Lipman et al., 2022；Liu et al., 2022）。这些模型通过学习连续时间速度场，将噪声分布转化为数据分布，展示了卓越的样本质量和训练效率。然而，将这些强大的生成模型与人类偏好和现实世界约束对齐仍然是一项基本挑战。强化学习（RL）作为训练后对齐的有前景的范式，使模型能够优化超出最大似然训练的任意奖励信号（Black et al., 2024；Liu et al., 2025；Xue et al., 2025b）。近期的研究如Flow-GRPO（Liu et al., 2025）和DanceGRPO（Xue et al., 2025b）通过引入随机微分方程（SDE）公式，展示了策略梯度方法在流匹配模型中的有效性，从而实现RL探索。后续研究进一步通过混合ODE-SDE采样提高了训练效率（Li et al., 2025；He et al., 2025），通过损失重加权解决了奖励操控问题（Wang et al., 2025a），并探索了将RL与扩散预训练对齐的替代目标（Zheng et al., 2025；Xue et al., 2025a）。尽管算法进展迅速，实践者在将RL应用于流匹配模型时面临着重要障碍：碎片化和耦合的代码库。随着RL算法及其自身SDE公式和训练流程的激增，实现变得越来越分散在孤立的代码库中。此外，现有代码库往往将算法逻辑与模型特定实现耦合，使得在不同架构之间转移算法变得困难，除非进行大量重写，或者在受控条件下评估同一模型上的多个算法。训练效率低下和内存瓶颈。流匹配模型的RL微调需要对轨迹采样和奖励计算进行多次前向传递，从而导致显著的训练开销。此外，具有多个冻结组件（文本编码器、变分自编码器）的超大规模模型，即使仅可训练变换器主干，也会消耗大量GPU内存，从而限制批次大小并妨碍在普通硬件上的可扩展性。奖励模型灵活性有限。当前框架通常仅支持逐点奖励模型，独立对单个样本进行评分。然而，新的算法日益依赖于组奖励，在样本组内评估相对排名（Wang et al., 2025b），或需要结合使用具有不同聚合策略的多个奖励（Liu et al., 2026）。缺乏统一的奖励接口限制了算法探索和多目标优化。我们提出了Flow-Factory，一个统一且可扩展的框架，通过原则性的软件设计解决这些挑战。我们的主要贡献包括：• 基于注册的模块化架构。Flow-Factory通过统一的即插即用注册系统解耦模型、算法、奖励和调度器。这种模块化设计最小化了实现开销，使研究人员能够以最小的代码更改集成新的架构或算法。任何支持的组件都可以仅通过配置进行交叉组合，便于原则性基准测试和快速原型开发。• 基于预处理的内存优化。Flow-Factory在训练之前对条件嵌入进行预处理和缓存，使冻结组件（文本编码器、变分自编码器）能够从GPU内存中卸载。在训练过程中，仅目标变换器驻留在GPU上，大幅降低了内存使用，同时通过消除冗余编码操作提高了吞吐量。• 灵活的多奖励系统。Flow-Factory为逐点和组奖励模型提供统一接口，具有自动模型去重和可配置的优势聚合策略。这种灵活性支持多样化的算法需求，并能够实现原则性的加权组合多奖励训练。

# 2 框架设计

图1展示了Flow-Factory的整体架构，该架构由三个核心设计原则组成：基于注册表的组件解耦、基于预处理的内存优化以及灵活的多奖励系统。

# 2.1 基于注册表的组件解耦

现有的强化学习微调代码库通常将模型特定逻辑与算法实现交错在一起，迫使研究人员在切换架构时重新实现算法。为了解决这个问题，Flow-Factory 引入了基于注册表的架构，具有四种解耦组件类型：用于模型操作（编码、前向推理、检查点）的 BaseAdapter；用于算法逻辑（采样、优势计算、优化）的 BaseTrainer；用于奖励计算的 BaseRewardMode1；以及用于带有对数概率计算的随机采样的 SDESchedulerMixin。遵循这些标准化接口，集成新模型或算法仅需实现相应基类的特定抽象方法。这一设计将集成复杂度从 $O ( M \times N )$ 降低至 $O ( M + N )$，其中 $M$ 代表模型数量，$N$ 代表算法数量。因此，组件通过一个全局系统注册，并通过 YAML 配置实例化（见图 1，上部），实现无缝的跨架构继承，并使从业者能够以微乎其微的工程开销扩展框架以适应未来的创新。这种模块化确保了 Flow-Factory 在新的基础模型和强化学习范式出现时仍然具备前瞻性。

# 2.2 基于预处理的内存优化

现代流匹配管道包含大量的冻结组件，如文本编码器、图像编码器和变分自编码器（VAE），即使在只有变换器可训练的情况下，这些组件也会消耗大量 GPU 内存，而强化学习微调在迭代过程中会重复编码相同的提示。Flow-Factory 通过两阶段的方法解决了这两个问题：在训练之前，我们将所有条件嵌入（提示嵌入、池化嵌入、VAE 潜变量）预计算并缓存到磁盘；在训练期间，这些缓存的嵌入被直接加载，从而完全卸载冻结组件。如图 1（中）所示，这将内存布局转变为仅针对变换器在 $G P U$ 上，实现更大的批处理大小，同时消除冗余编码操作以提高吞吐量。

![](images/1.jpg)  

Flow-Factory：用于扩散/流匹配模型的统一强化学习框架

Figure 1: Flow-Factory architecture overview. Top: The registry-based design decouples Models, Trainers, and Rewards, enabling flexible combinations through YAML configuration. Middle: Preprocessing optimizes memory by caching embeddings and offloading frozen components. Bottom: The multi-reward system supports both pointwise and groupwise rewards with automatic deduplication and configurable advantage aggregation.

# 2.3 多重奖励系统

现有框架通常仅支持独立评估样本的逐点奖励，但新兴算法如Pref-GRPO（Wang et al., 2025b）需要用于基于排名的评估或结合异构信号的多目标优化的组奖励，这往往在配置共享相同主干网络时导致冗余模型加载。Flow-Factory 提供了一个统一的奖励系统（见图1，底部），包含三种机制：（1）为逐点奖励模型 $ (\mathrm { s c o r e } ( x ) \mathbb { R } )$ 和组奖励模型 $\mathbf { \tau } ( \mathrm { r a n k } ( \{ x _ { i } \} ) \ \mathbf { \tau } \ \mathbb { R } ^ { k } )$ 提供统一接口；（2）通过 MultiRewardLoader 自动去重，确保每个唯一模型仅加载一次，无论有多少奖励配置引用它；（3）可配置的优势聚合，支持加权和和 GDPO 风格（Liu et al., 2026）的每个奖励归一化。实现新的聚合策略仅需在训练器类中添加一个新的 compute_advantages 方法。该设计支持多样的算法需求，同时最大限度减少内存开销并简化自定义奖励集成。

# 3 支持的算法

Flow-Factory 提供了最先进的强化学习算法的统一实现，适用于流匹配模型。所有算法共享相同的模型适配器和奖励接口，实现了在受控条件下的直接比较。

# 3.1 FLOW-GRPO 及其变体

Flow-GRPO（刘等，2025）通过引入随机噪声注入扩展了流匹配模型的确定性常微分方程采样，以实现强化学习探索。标准的常微分方程更新 $x _ { t + d t } = x _ { t } + v _ { \theta } ( x _ { t } , t ) d t$ 被替换为随机微分方程形式：

$$
{ \pmb x } _ { t + d t } = { \pmb x } _ { t } + \left[ { \pmb v } _ { \theta } ( { \pmb x } _ { t } , t ) + \frac { \sigma _ { t } ^ { 2 } } { 2 t } ( { \pmb x } _ { t } + ( 1 - t ) { \pmb v } _ { \theta } ( { \pmb x } _ { t } , t ) ) \right] d t + { \sigma } _ { t } \sqrt { d t } \epsilon
$$

其中 $\epsilon \sim \mathcal{N}(0, I)$，而 $\sigma_{t}$ 控制噪声注入。这种公式化使得可以计算策略梯度优化所需的对数概率。Flow-Factory 通过统一的 SDESchedulerMixin 接口实现多种 SDE 动力学，如表 1 所示。用户可以通过单个配置参数在不同公式之间切换，从而方便系统性比较它们对训练稳定性和样本质量的影响。

Table 1: Supported SDE dynamics in Flow-Factory.   

<table><tr><td>Dynamics</td><td>Noise Schedule σt</td><td>Reference</td></tr><tr><td>Flow-SDE</td><td>η√t/(1 − t)</td><td>Flow-GRPO (Liu et al., 2025)</td></tr><tr><td>Dance-SDE</td><td>η (constant)</td><td>DanceGRPO (Xue et al., 2025b)</td></tr><tr><td>CPS</td><td>σt−1 sin(ηπ/2)</td><td>FlowCPS (Wang and Yu, 2025)</td></tr><tr><td>ODE</td><td>0 (deterministic)</td><td>For NFT (Zheng et al., 2025)/AWM (Xue et al., 2025a)</td></tr></table>

超越基础的 GRPO，Flow-Factory 支持两个重要变体。MixGRPO (Li et al., 2025)（即 Flow-GRPO-Fast）仅对 12 个选定的时间步应用 SDE 更新，而对其余时间步使用 ODE，这大大降低了计算成本，同时保持了性能。GRPO-Guard (Wang et al., 2025a) 通过时间步依赖的损失重加权，解决了 SDE 公式中固有的负偏差比率分布，减轻了奖励黑客行为并稳定了训练。

# 3.2 DiffusioNNFT 和 AWM

虽然 GRPO 将采样动态与训练时间步耦合在一起，但也存在完全解耦的替代范式。DiffusionNFT（Zheng 等，2025）直接在正向流匹配过程上优化对比目标：

$$
\mathcal { L } _ { \mathrm { N F T } } = \mathbb { E } _ { c , t } \left[ r | | v _ { \theta } ^ { + } ( x _ { t } , c , t ) - v | | _ { 2 } ^ { 2 } + ( 1 - r ) | | v _ { \theta } ^ { - } ( x _ { t } , c , t ) - v | | _ { 2 } ^ { 2 } \right]
$$

其中 ${ \pmb v } _ { \theta } ^ { + }$ 和 ${ \boldsymbol { v } } _ { \boldsymbol { \theta } } ^ { - }$ 表示由奖励 $r \in [ 0 , 1 ]$ 加权的隐式正向和负向策略。通过对比这些隐式分布，DiffusionNFT 确定了策略改进的方向，而无需进行可处理的似然估计或基于 SDE 的采样。优势加权匹配（AWM）(Xue et al., 2025a) 通过对标准速度匹配损失加权每个样本的优势，进一步将强化学习优化与流匹配预训练目标对齐：

$$
\mathcal { L } _ { \mathrm { A W M } } = \mathbb { E } _ { t , \epsilon } \left[ A ( \pmb { x } _ { 0 } ) \cdot | | \pmb { v } _ { \theta } ( \pmb { x } _ { t } , t ) - ( \epsilon - \pmb { x } _ { 0 } ) | | ^ { 2 } \right]
$$

其中 $A(\pmb{x}_0)$ 表示从奖励信号计算得出的优势。该公式直接将基于奖励的引导纳入速度匹配损失，有效地使优化目标与原始流匹配目标保持一致。由于这两种算法将训练与采样动态解耦，它们本质上是求解器无关的：可以使用任何常微分方程求解器进行轨迹生成，而无需修改训练过程。Flow-Factory 利用这一特性，提供可配置的时间步采样策略（均匀、对数正态或离散）以及对高阶常微分方程求解器的支持，使从业者能够在数据收集过程中平衡计算成本与样本质量。

# 4 实验

# 4.1 实验设置

我们使用 FLUX.1-dev（Labs，2026）评估 Flow-Factory，采用三种算法：Flow-GRPO（Liu et al.，2025）、DiffusionNFT（Zheng et al.，2025）和 AWM（Xue et al.，2025a）。奖励模型选择了文本渲染和选择分数 (Kirstain et al.，2023)，以沿用先前的研究。

# 4.2 已发布结果的重现性

为了验证我们实现的正确性和解耦架构的有效性，我们复制了三种最先进强化学习算法的训练过程，包括Flow-GRPO（Liu et al., 2025）、DiffusionNFT（Zheng et al., 2025）和AWM（Xue et al., 2025a），并将FLUX.1-dev模型作为共同的主干网络。如图2所示，Flow-Factory成功恢复了原始文献中报告的性能提升。这三种算法在针对PickScore奖励模型进行优化时，均表现出一致的奖励增长，在相似的步骤计数下实现了与参考实现的性能一致性。这种一致性强调了我们实现的高保真度，证明了算法逻辑的解耦并未妨碍稳定性或性能。此外，我们在图3中提供了定性比较。与基础FLUX.1-dev模型相比，所有使用PickScore奖励微调的变体在视觉质量和与人类审美偏好的对齐度上都有所增强。通过简单地切换配置中的参数trainer_type，就能实现这些一致的改进，这验证了Flow-Factory作为一个稳健且可扩展的偏好对齐平台的有效性。

![](images/2.jpg)  

Figure 2: Reproduction of reward curves for Flow-GRPO, DiffusionNFT, and AWM on Flux.1-dev with PickScore reward.

# 4.3 训练效率

我们使用 Flux.1-dev 在 $8 \times \mathrm { H } 2 0 0$ GPUs（每个 140GB）上评估基于预处理的内存优化对训练效率的影响，采用 PickScore 奖励。每个实验运行 100 个训练步骤。表 2 汇总了结果。

Table 2: Training effciency comparison with and without preprocessing on Flux.1-dev (100 steps).   

<table><tr><td>Metric</td><td>Without Preprocessing</td><td>With Preprocessing</td></tr><tr><td>Peak GPU Memory (per device)</td><td>61.08 GB</td><td>53.14 GB (↓13.0%)</td></tr><tr><td>Time per Step</td><td>144.02 s</td><td>82.68 s (1.74×)</td></tr></table>

预处理通过在缓存输出后卸载冻结的文本编码器组件，将GPU内存消耗减少了$13.0\%$（每个设备7.94 GB）。更重要的是，在训练过程中消除冗余的编码操作实现了$1.74\times$的速度提升，将每步时间从144秒缩短至82秒。这些改进使得更大的批量处理和更快的迭代周期成为可能，使得强化学习微调在普通硬件上更加可行。

![](images/3.jpg)  

Figure 3: Qualitative comparison of different RL algorithms on Flux.1-dev with PickScore reward. Each column shows generations for the same prompt across methods. All RL-finetuned models show improved visual quality compared to the base Flux.1-dev model.

# 5 结论

我们提出了Flow-Factory，一个统一且可扩展的框架，旨在为流匹配模型的强化学习解耦算法、模型和奖励。其模块化架构通过配置实现组件的灵活交叉组合，同时基于预处理的内存优化和灵活的多奖励系统确保了训练效率和算法通用性。实验结果确认Flow-Factory忠实地再现了最先进的成果，并显著提高了效率。我们希望Flow-Factory能够降低工程门槛，加速社区对基于强化学习的生成模型对齐的研究。

# 致谢

本研究得到了中国教育部基础与交叉学科突破计划（项目编号：JYB2025XDXM101）、国家自然科学基金（项目编号：62272374，62192781）、陕西省自然科学基金（项目编号：2024JC-JCQN-62）、国家重点实验室传播内容认知资助（资助编号：A202502）、陕西省重点研发项目（项目编号：2023GXLH-024）以及 $\mathbf { A } ^ { * } \mathbf { S }$ TAR 职业发展基金（项目编号：C243512010）的支持。

# REFERENCES

Kevin Black, Michael Janner, Yilun Du, Ilya Kostrikov, and Sergey Levine. Training diffusion models with reinforcement learning. arXiv preprint arXiv:2305.13301, 2024.

Xiaoxuan He, Siming Fu, Yuke Zhao, Wanli Li, Jian Yang, Dacheng Yin, Fengyun Rao, and Bo Zhang. Tempflow-grpo: When timing matters for grpo in flow models. arXiv preprint arXiv:2508.04324, 2025.

Yuval Kirstain, Adam Polyak, Uriel Singer, Shahbuland Matiana, Joe Penna, and Omer Levy. Picka-pic: An open dataset of user preferences for text-to-image generation. Advances in neural information processing systems, 36:3665236663, 2023.

Black Forest Labs. Introducing flux.1 tools. https: //bf1.ai/blog/24-11-21-tools, 2026.

Junzhe Li, Yutao Cui, Tao Huang, Yinping Ma, Chun Fan, Miles Yang, and Zhao Zhong. Mixgrpo: Unlocking flow-based grpo efficiency with mixed ode-sde. arXiv preprint arXiv:2507.21802, 2025.

Yaron Lipman, Ricky TQ Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. Flow matching for generative modeling. arXiv preprint arXiv:2210.02747, 2022.

Jie Liu, Gongye Liu, Jiajun Liang, Yangguang Li, Jiaheng Liu, Xintao Wang, Pengfei Wan, Di Zhang, and Wanli Ouyang. Flow-grpo: Training flow matching models via online rl. arXiv preprint arXiv:2505.05470, 2025.

Shih-Yang Liu, Xin Dong, Ximing Lu, Shizhe Diao, Peter Belcak, Mingjie Liu, Min-Hung Chen, Hongxu Yin, Yu-Chiang Frank Wang, Kwang-Ting Cheng, et al. Gdpo: Group rewarddecoupled normalization policy optimization for multi-reward rl optimization. arXiv preprint arXiv:2601.05242, 2026.

Xingchao Liu, Chengyue Gong, and Qiang Liu. Flow straight and fast: Learning to generate and transfer data with rectified flow. arXiv preprint arXiv:2209.03003, 2022.

Yang Song, Jascha Sohl-Dickstein, Diederik P Kingma, Abhishek Kumar, Stefano Ermon, and Ben Poole. Score-based generative modeling through stochastic differential equations. arXiv preprint arXiv:2011.13456, 2020.

Feng Wang and Zihao Yu. Coefficients-preserving sampling for reinforcement learning with flow matching. arXiv preprint arXiv:2509.05952, 2025.

Jing Wang, Jiajun Liang, Jie Liu, Henglin Liu, Gongye Liu, Jun Zheng, Wanyuan Pang, Ao Ma, Zhenyu Xie, Xintao Wang, et al. Grpo-guard: Mitigating implicit over-optimization in flow matching via regulated clipping. arXiv preprint arXiv:2510.22319, 2025a.

Yibin Wang, Zhimin Li, Yuhang Zang, Yujie Zhou, Jiazi Bu, Chunyu Wang, Qinglin Lu, Cheng Jin, and Jiaqi Wang. Pref-grpo: Pairwise preference reward-based grpo for stable text-to-image reinforcement learning. arXiv preprint arXiv:2508.20751, 2025b.

Shuchen Xue, Chongjian Ge, Shilong Zhang, Yichen Li, and Zhi-Ming Ma. Advantage weighted matching: Aligning rl with pretraining in diffusion models. arXiv preprint arXiv:2509.25050, 2025a.

Zeyue Xue, Jie Wu, Yu Gao, Fangyuan Kong, Lingting Zhu, Mengzhao Chen, Zhiheng Liu, Wei Liu, Qiushan Guo, Weilin Huang, et al. Dancegrpo: Unleashing grpo on visual generation. arXiv preprint arXiv:2505.07818, 2025b.

Kaiwen Zheng, Huayu Chen, Haotian Ye, Haoxiang Wang, Qinsheng Zhang, Kai Jiang, Hang Su, Stefano Ermon, Jun Zhu, and Ming-Yu Liu. Diffusionnft: Online diffusion reinforcement with forward process. arXiv preprint arXiv:2509.16117, 2025.