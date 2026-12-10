# VISTA：面向交互式世界的视觉推理框架

Qiushi Han $^{*}$ Keya Hu $^{*}$ Linlu Qiu $^{*}$ Cathy Wu Kaiming He 麻省理工学院 代码：https://github.com/joshhhhhan/VISTA

## 摘要

我们表明，多模态模型具备强大的推理能力，且恰当的框架能够释放其在多样化交互环境中解决任务的潜力。我们提出VISTA，一种赋予通用多模态模型长程视觉感知能力的视觉框架。VISTA使模型能够通过视觉观测直接感知环境，并维护一个无损视觉记忆，以原始形式完整保留历史观测数据。该模型可在推理过程中主动检索这些观测数据，并随推理进程动态重组其视觉输入。在ARC-AGI-3基准上，VISTA将Claude Opus 5.0的相对人类动作效率得分从40.68提升至满分100.00；模型完成全部25个公开关卡所使用的动作数比初次参与的人类玩家减少57.4%。VISTA简洁的设计使其能够以极低的适配成本自然扩展至各类视觉环境。在涵盖多样化视觉游戏与谜题的三个附加基准测试中，其性能显著优于仅配备简易框架的同底座模型基线。实验结果彰显了VISTA作为通用视觉框架的潜力，为在复杂视觉环境中赋能多模态智能体提供了关键路径。

## 1 引言

我们生活在一个动态且高维的世界中。作为人类，我们会感知周围环境，对观察到的信息进行推理，并基于自身认知与过往经验采取行动 $[48, 56]$ 。然而，现有的 AI 系统是否具备类似能力，尤其在陌生环境中能够稳健地理解并实现交互，目前仍不明晰。为探究这一问题，我们采用 ARC-AGI-3 [4]，这是一组交互式视觉游戏，其中的智能体需通过交互探索陌生世界的规则与目标。该基准测试通常被当作基于语言的问题来处理，即由大语言模型（LLM）接收环境的文本或结构化表示，如图 1a 所示。在此基础上，常见策略是采用基于代码的方法，借助符号程序构建可执行的世界模型 [11, 25, 39, 62]。我们反其道而行之，将 ARC-AGI-3 重新界定为基于视觉的问题，并利用多模态模型予以解决。然而，如图 1b 所示，现有的视觉语言模型（VLMs）通常仅对每张图像进行一次编码以生成视觉表征 [2, 28]。随着推理的推进，这类表征可能无法保留所需的细粒度细节。此外，为满足模型的上下文长度限制，早期观测信息可能被移出上下文，或被替换为文本摘要 [27, 29, 36]。这些局限性会制约模型在长时序交互过程中的推理能力。

![](images/1.jpg)  

Figure 1: Comparison of different agent designs. (a) Language agents reason over textual observations. (b) Multimodal agents encode images into visual representations only once, but these representations may be compressed, lossy, and insufficient for subsequent reasoning, potentially limiting the models' reasoning capabilities. (c) VISTA allows the multimodal model to iteratively call visual tools to retrieve past visual observations and reorganize its visual input as it reasons. For simplicity, we show the VLM as a vision transformer (ViT) encoder followed by an LLM. The two VLM blocks represent the same underlying model.

![](images/2.jpg)  

Figure 2: VISTA trajectories on ARC-AGI-3 (left) and GameWorld (right). The harness allows the agent to directly observe the visual states, reason in natural language, and inspect its lossless visual memory at the original level of detail when needed.

为此，我们提出 VISTA，一种视觉交互框架，使模型能够在长程交互过程中主动重新组织其视觉输入（图 1c）。模型接收环境中的视觉观测，这些数据完整保留了物体的外观及其空间关系。模型通过自由形式语言推理[42, 55]构建对环境的认知，并据此预测执行动作的结果以规划后续策略[59]。不同于传统方法仅依赖模型上下文窗口中可能被压缩、存在信息衰减且不足以支撑后续推理的视觉表征，VISTA 维护了一套无损视觉记忆库。该记忆库以原始格式存储环境返回的每一帧画面，包含所有中间过渡动画帧。基于当前推理需求，模型可通过视觉核查机制从该记忆库中按需检索观测数据，自主选取待对比的画面帧以及需在不同精细度下探查的空间区域[47, 48]。图 2 展示了两个采用 VISTA 的智能体运行轨迹示例，直观呈现了观测、推理、核查与执行动作之间的交替循环过程。借助 VISTA，Claude Opus 5.0 模型[3]在 xhigh 推理投入状态下成功通关全部 25 个公开 ARC-AGI-3 任务，取得相对人类行动效率（RHAE）满分 100.00，其动作次数较人类首次测试基线减少 $57.4\%$。搭载 VISTA 的 GPT-5.6 Sol 模型[33]同样通关全部 25 个任务，在 max 推理投入状态下取得 RHAE 得分 99.00。据我们所知，VISTA 是首个无需依赖程序生成，即在 ARC-AGI-3 基准上达成完美或近乎完美表现的全视觉架构系统。相比之下，赛事主办方提供的官方基线（均未使用代码生成）在同一设置下，分别仅取得 Opus 5.0（high）40.68 分与 GPT-5.6 Sol（max）13.33 分的 RHAE 成绩[5, 34]。VISTA 架构的轻量化特性使其能够通过极少量的适配，自然地迁移至其他视觉交互环境。我们将同一套视觉接口直接应用于来自 GameWorld [35] 的 34 款网页游戏、AI GameStore [60] 的 10 款网页游戏，以及 BabyVision [12] 的 39 项视觉追踪任务。综合而言，上述基准测试覆盖了大量需具备复杂逻辑推理、空间定位导航及战略规划能力的多样化游戏与视觉推理场景。搭载 VISTA 的 GPT-5.6 Sol 性能大幅超越仅配备基础视觉接口的同模型基线。同时，该方案在 GameWorld 基准上超越了人类新手基线，并在 AI GameStore 基准上突破了人类中位水平基线。综上所述，实验结果充分验证了 VISTA 在多样化视觉环境中的有效性与泛化能力，并凸显出优化视觉交互接口设计将是提升多模态智能体能力的重要研究方向。

## 相关工作

ARC-AGI 基准测试。ARC-AGI-1 [14] 和 ARC-AGI-2 [15] 是旨在评估静态输入输出网格上抽象推理能力的基准测试 [16]。针对这些基准测试的方法通常采用预训练大语言模型 [1, 8, 9, 19, 26, 37]、循环模型 [23, 50] 或基于视觉的模型 [22]。ARC-AGI-3 [4] 将该设定调整为交互式：智能体必须探索新环境，从交互过程中持续适应，并采取行动以实现目标 [24]。现有的 ARC-AGI-3 方法主要依赖程序合成 [11, 25, 39, 40, 62]，即智能体通过文本或符号表示感知环境，并将其抽象为可执行、可验证且可供搜索以指导行动的程序。尽管此类方法在 ARC-AGI-3 上成效显著，但它们依赖于构建环境的显式程序化抽象。随着环境视觉复杂度的提升，使用显式程序来表征其状态、转移动态及目标条件将变得愈发困难。相比之下，VISTA 直接基于视觉观测进行运作，并采用自然语言进行推理。 计算机操作智能体。近期研究探索了能够与计算机及图形用户界面交互以完成复杂任务的智能体。现有方法在观测空间的设计上存在广泛差异。基于文本的方法处理接口的结构化表示（如 HTML、DOM 树、无障碍树或元素标识符），利用语言模型对这些表示进行推理并执行符号动作 $[17, 32, 64]$。基于视觉的计算机操作智能体直接与屏幕截图交互，并执行接地动作（如点击、鼠标移动和键盘输入）$[13, 30, 38, 52, 57]$。VISTA 遵循基于视觉的范式：智能体直接从视觉观测中推理，而非依赖环境的文本或符号表示。该架构专注于构建一个以视觉为中心的工具框架，用于在交互式环境中进行推理，并为智能体提供了一套简洁的环境观测与交互接口。

游戏博弈智能体。长期以来，游戏一直作为开发能在交互式环境中学习感知、推理与行动的智能体的测试平台。经典方法通过强化学习 $[31, 43, 44]$ 学习策略，或学习环境动力学以支持预测与规划 $[21, 41]$ 。尽管这些方法提供了通用的学习算法，但它们通常需要为每个游戏单独训练一个智能体。近年来，基础模型使得能够在更丰富的游戏环境中运行的通用型智能体成为可能。Voyager 结合大语言模型、结构化的《我的世界》观测数据以及可执行技能库 $[51]$ ，而 JARVIS-1 则整合视觉观测信息，并通过检索相似的历史经验来实现《我的世界》中的规划 $[53]$ 。诸如 SIMA 与 SIMA 2 $[45, 46]$ 、Cradle $[49]$ 以及 Game-TARS $[54]$ 等通用智能体，进一步实现了直接基于多环境下的视觉观测进行操作。此类系统的核心挑战在于如何在长程交互跨度中保留信息：现有智能体通常仅维持有限的视觉上下文，或有选择性地存储并压缩过往经验。VISTA 则采用无损方式完整保存整个视觉交互历史，并允许智能体在推理过程中主动重访任意的历史帧与区域。

## 3 VISTA：视觉框架

VISTA 允许模型通过视觉输入直接感知环境。然而，现有的多模态系统通常仅对视觉观测进行一次编码，随后便丢弃原始输入。随着上下文逐渐占满，这些表征可能会被移除或替换为文本摘要，且模型无法控制哪些内容被保留。更重要的是，模型在编码时往往无法预知后续哪些视觉信息将至关重要：当前阶段已足够充分的表征，可能会遗漏后续推理步骤所需的细节。这些局限性直接催生了 VISTA 的设计，该系统通过无损视觉记忆保留原始观测数据，并为模型提供在交互过程中检索与检视这些数据的工具。这使得模型能够在推理过程中回溯视觉证据并重新组织视觉输入，而无需在初始视觉编码阶段捕获全部相关信息并将其长期驻留于模型上下文中。

## 3.1 视觉框架组件

本文引入三个核心的视觉交互框架组件：视觉观测，使智能体能够通过渲染图像感知环境；无损视觉记忆，以原始形态保全视觉观测数据；以及视觉探查，使模型能够按需回溯视觉证据并查验细节。上述组件共同为模型构建了面向交互历史的显式注意力机制，使其在推理过程中能够自主甄选待查阅的画面帧与空间区域。视觉观测。模型从环境中接收视觉观测数据（图3a）。此类数据完整保留了物体的外观特征与空间相对位姿，使模型能够调用其已习得的视觉先验知识对环境态势进行解析与推理。无损视觉记忆。该框架将环境输出的所有画面帧（含中间过渡动画帧）均以原始格式存档（图3b）。各帧均按交互回合数与帧序号建立索引，并在整个交互周期内保持可访问状态，其留存逻辑独立于模型当前上下文窗口的容量限制。视觉探查。依托前述视觉记忆，我们赋予智能体在时空维度主动探查视觉信息的工具（图3c）。在空间维度上，智能体可请求调取原图任意矩形区域的局部放大视图，从而精细查验全景视图中难以捕捉的细粒度细节；在时间维度上，智能体可检索并审阅历史任意回合的多张画面帧，借此回溯既往视觉线索、比对前后状态差异，并利用中间动画帧完整重放动作的演进轨迹。在各交互回合中，模型均可自主决策是否调用视觉记忆，以及聚焦查阅的具体画面帧或空间区域。

![](images/3.jpg)  

Figure 3: VISTA's key design components and per-turn pipeline. We use ARC-AGI-3 as an example. (a) Visual observations: The model receives rendered visual states. (b) Lossless visual memory: Every returned frame is stored in its original form. (c) Model-directed visual inspection: The model selects frames and regions to examine during reasoning. (d) Per-turn pipeline: The agent observes, reasons, and acts, while each returned frame is preserved in visual memory. Revisiting past observations and updating notes are optional steps directed by the model.

## 3.2 流水线

在我们的流程中，模型与执行器通过多轮对话进行交互（图2）。该执行器为纯机械式设计，不涉及任何训练模型：它负责执行模型请求的工具调用，返回图像或像素值等输出，并对无效请求报错。模型基于这些输出进行推理，并在必要时向执行器发起下一次请求。在整个运行周期内，单一智能体负责与各个游戏进行交互。每个游戏回合内，智能体在执行单次游戏操作前，可能与执行器进行多次交互（图3d）。回合开始时，智能体接收当前视觉状态与可用操作。它还可查阅自身维护的两份笔记：GUIDE.md，用于记录其对游戏的理解以及可能跨关卡持续有效的信息；WORKING.md，则作为当前状态的临时草稿区。借助 inspect，智能体可回溯早期观测结果，包括先前操作生成的中间动画帧。它还可使用 read\_pixels 检测选定区域内的像素值。查阅笔记与使用检视工具均为可选项，由智能体自主决定。智能体采用自由文本语言进行推理与规划。它会预测计划操作的执行结果，修订笔记以更新对环境的认知，并调用 play 执行所选动作，从而推进至下一游戏回合。当上下文接近上限时，智能体会生成一份简明的交接摘要，并在新的上下文中从当前状态继续运行。其笔记（GUIDE.md 和 WORKING.md）、视觉记忆与操作历史记录均会保留并可供后续使用。所有游戏均采用附录 A.5 所示的统一界面与简短提示词。可用工具（如 inspect、read\_pixels 和 play）及其伪代码和对应说明已提供给智能体，详见附录 A.4。

![](images/4.jpg)  

Figure 4: Example trajectory in ARC-AGI-3. Each frame is labeled with its turn and action; $\times N$ denotes repeated actions. Boxes mark targets, and rings mark the agent's clicks. The agent must infer the rules: black pieces move together with their reflections across the mirror line, and all yellow targets must be covered. Level 3 introduces a movable horizontal mirror line and selectable pieces.

## 4 VISTA在ARC-AGI-3上的实验

## 4.1 实验设置

数据集。ARC-AGI-3 [4] 由一系列交互式视觉游戏构成，其规则与目标均未显式提供。我们在 25 款公开游戏上进行评估。在每一交互步中，智能体观测当前视觉状态，选取一个可用动作，并基于所得观测结果推断对象角色、状态转移规则、隐藏状态及潜在目标。每款游戏包含多个关卡，各关卡共享底层运行机制，但会引入新概念、新物品、新布局或新约束。因此，智能体需跨关卡保留并运用先前推断的知识，同时通过持续交互不断修正自身认知。图 4 展示了示例智能体轨迹。评估指标。性能通过相对人类动作效率（RHAE）[6] 进行衡量，该指标将智能体的动作效率与首次游玩的人类玩家进行对比。已完成关卡若动作数与人类基线持平，则获 $100\%$ 的得分；若动作数更少，最高可达 $115\%$；若动作数更多，则按规则给予部分得分。未完成关卡计为零分。后续关卡权重更高，且每款游戏的最终得分受限于按权重计算的已完成关卡占比。详见附录 A.3。模型。我们采用两款在前人工作中广泛使用的通用闭权重重多模态模型作为 VISTA 的后端。在相同的交互协议下，对每个后端进行独立评估。我们使用通过 Claude Code CLI 以极高推理强度运行的 Claude Opus 5.0 [3]，以及通过 Codex CLI 以最大推理强度运行的 GPT-5.6 Sol [33]。

## 4.2 结果

表1展示了（除非另有说明）在25个公开ARC-AGI-3游戏上的系统级对比结果。基于Claude Opus 5.0，VISTA取得了100.00的完美RHAE得分，达到了其他最先进系统的水平。其累计动作为7,302次，较人类参考解法的17,135次减少了57.4%。多数对比系统源自同期相关工作。此类方法通常将观测结果表示为基于文本的数值网格，并普遍采用基于代码的世界模型进行推理：智能体将环境抽象为符号程序，以便在探索阶段执行与校验。据我们所知，VISTA是首个无需程序合成即可在ARC-AGI-3基准上达到完美或近乎完美性能的体系。作为对照，该基座模型在官方实现下的得分仅为40.68。图6进一步对比了文本网格与本文默认的图像观测方式。结果表明，视觉观测不仅能以更少动作达成相当的性能表现，且消耗的token数量显著降低。

Table 1: System-level comparison on 25 public games of ARC-AGI-3. VISTA is, to our knowledge, the first system to achieve perfect or near-perfect performance without program synthesis.

<table><tr><td>System</td><td>Program</td><td>Model</td><td>Effort</td><td>RHAE</td></tr><tr><td rowspan="2">Official impl. [4]</td><td rowspan="2">No</td><td>GPT-5.6 Sol [34]</td><td>max</td><td>13.33</td></tr><tr><td> $Opus 5.0^†$ </td><td>high</td><td>40.68</td></tr><tr><td rowspan="2">Schema [62]</td><td rowspan="2">Yes</td><td>GPT-5.6 Sol</td><td>xhigh → max</td><td>95.35</td></tr><tr><td>Opus 4.8 → Fable 5</td><td>max</td><td>98.98</td></tr><tr><td>ewma_sv_v1.6 [39]</td><td>Yes</td><td>GPT-5.6 Sol</td><td>xhigh</td><td>98.97</td></tr><tr><td>Retrodict [11]</td><td>Yes</td><td>GPT-5.6 Sol</td><td>max</td><td>99.86</td></tr><tr><td rowspan="2">Tycho [25]</td><td rowspan="2">Yes</td><td>GPT-5.6 Sol</td><td>max</td><td>100.00</td></tr><tr><td>Opus 5.0</td><td>xhigh</td><td>100.00</td></tr><tr><td rowspan="2">VISTA</td><td rowspan="2">No</td><td>GPT-5.6 Sol</td><td>max</td><td>99.00</td></tr><tr><td>Opus 5.0</td><td>xhigh</td><td>100.00</td></tr></table>

$^{\dagger}$ 根据官方公布的25场公开比赛每场得分计算得出[7]。

![](images/5.jpg)  
(a)

![](images/6.jpg)  
(b)

![](images/7.jpg)  
(c)

Figure 5: Harness configurations on ARC-AGI-3. GPT-5.6 Sol under progressively richer harness configurations, evaluated using (a) RHAE, (b) the total number of actions taken across the 25 games, and (c) the percentage of the 25 games completed. For reference, the official implementation using textual grids (hatched gray bars) achieves a reported RHAE score of 13.33 with 10,619 actions [5, 34]. (i) The official implementation with PNG images replacing its textual grid observations. (ii) Increases the action and time limits to match our evaluation protocol (up to 2,000 actions per game) instead of the official stopping criteria. (iii) Adds a continuous conversation, using the model's native compaction to continue past its context limit. (iv) Adds the two notes, GUIDE.md and WORKING.md, and encourages the agent to build a compact and revisable model of the game. (v) Adds lossless visual memory and inspection. (vi) Adds exact pixel readout, completing VISTA. Configurations (i)-(iv) automatically receive up to seven frames per action, following the official protocol; configurations (v)-(vi) introduce VISTA's key visual components: the agent automatically receives only the final frame and can actively inspect its visual memory as it reasons. See Appendix A.2 for details.  
![](images/8.jpg)  
(a)

![](images/9.jpg)

![](images/10.jpg)  
(b)

![](images/11.jpg)  

Figure 6: Comparison of observation representations on ARC-AGI-3. (a) An example game state shown as a flattened text grid and a 2D image; the displayed text grid is cropped from the full $64 \times 64$ grid. (b) RHAE, total actions across the 25 games, and average token usage per game for the two observation representations.

## 4.3 消融实验

对于所有消融实验，我们以 GPT-5.6 Sol 配合最大推理力度与 200K 词元上下文长度限制作为默认设置。智能体接收一张 $512 \times 512$ PNG 格式的当前渲染状态图像，该图像由官方 $64 \times 64$ 帧经 $8\times$ 最近邻上采样获得。

VISTA各组件的效果。图5比较了GPT-5.6 Sol在不同丰富程度的交互框架配置下的表现。官方实现采用文本网格，报告的RHAE得分为13.33，累计执行10,619次动作[5, 34]。将这些文本网格替换为渲染后的PNG图像（i）后，得分提升至47.32，这印证了视觉观测的重要性。该配置下动作数量偏低，部分原因在于单次运行往往在游戏完成前即触发动作或时间上限约束，这也与较低的完成率相符。提高动作与时间上限后，得分进一步提升至51.66（ii）。在（iii）中，我们引入了一个最简智能体交互框架，该框架维持持续对话，并利用原生压缩机制突破上下文限制继续运行，得分提升至65.82。配置（iv）增加了两个笔记文件GUIDE.md和WORKING.md，并附带指令鼓励智能体构建紧凑且可修订的游戏内部模型，得分进一步提高至70.05（参见附录A.5中的提示词）。最后，配置（v）至（vi）引入了VISTA的核心视觉交互组件：新增无损视觉记忆与模型引导的探查（v）使得分跃升至94.10；而提供选定像素精确RGB数值的精确像素读取功能（vi）则补全了VISTA的交互架构，将得分推高至99.00。直接从图像推理。以往针对ARC-AGI-3的方法通常将每一帧表示为文本网格，并将观测编码为整数颜色索引的行（例如 [11, 25, 39, 62]）。相比之下，VISTA直接基于渲染图像进行推理。为验证这一设计选择，我们在保持其余交互组件不变的情况下，将VISTA的图像观测替换为文本网格进行消融实验。如图6所示，使用文本网格保持了相当的性能，但略微增加了总动作次数。文本网格的词元消耗也显著更高：一个 $64 \times 64$ 的网格大约需要4,000个词元，而相比之下我们默认的 $512 \times 512$ 观测仅需约308个图像词元。使用文本网格时，每局游戏的词元消耗量为71.9M，采用图像观测时为30.7M。

![](images/12.jpg)

![](images/13.jpg)  
(a)

![](images/14.jpg)

![](images/15.jpg)

![](images/16.jpg)  
(b)

![](images/17.jpg)  

Figure 7: Ablations on ARC-AGI-3. Left column: RHAE. Middle column: the total number of actions taken across the 25 games. Right column: the average number of tokens per game. (a): maximum context size, which sets when context compaction occurs. (b): input image scale relative to the official $64 \times 64$ frame; scales of $2\times, 4\times, 8\times$ , and $16\times$ correspond to 128, 256, 512, and 1,024 pixels per side and roughly 20, 77, 308, and 1,229 image tokens per frame, respectively.

最大上下文长度的影响。我们调整 VISTA 的最大上下文长度，该参数决定了智能体在压缩历史数据并切换至全新上下文继续运行之前，所能保留的交互历史信息量。如图 7a 所示，默认的 200K 设置取得了最高的 RHAE 分数 99.00。更大的上下文会显著增加开销：780K 配置每局游戏消耗 105.7M 个词元，而 200K 配置仅为 30.7M 个词元。将上下文长度降至 100K 仅使 RHAE 下降 0.4，同时词元使用量几乎减半，这表明即使上下文较短，该评测框架依然有效。 输入图像缩放比例的影响。我们调整输入图像的缩放比例，以探究视觉分辨率与图像词元消耗之间的权衡关系。$2\times$、$4\times$、$8\times$ 和 $16\times$ 的缩放比例分别对应单边像素数为 128、256、512 和 1,024 的图像，每帧大约需要 20、77、308 和 1,229 个图像词元。如图 7b 所示，$4\times$ 配置的图像词元用量比默认的 $8\times$ 减少了 75%，且性能相当。将缩放比例降至 $2\times$ 会导致性能下降，而提升至 $16\times$ 则无法带来额外收益，反而会增加每局的词元消耗；这很可能是因为额外的图像词元占据了上下文空间，却未能提升视觉推理能力。 开放权重模型下的结果。我们还使用了开放权重的后端大模型 GLM-5.3 Flash 320B [20, 63] 对 VISTA 进行了额外评估。由此构建了一个完全开源且可复现的系统。图 8 比较了三种配置的 RHAE 分数：组织方的官方实现（我们采用其基础版评测框架运行）、移除视觉评测框架的 VISTA（仅卸载了 `inspect` 和 `read_pixels` 工具），以及完整版 VISTA。VISTA 取得了 66.93 的 RHAE 分数，大幅超越官方基线。这些结果进一步验证了 VISTA 在不同模型后端下的有效性。 3D 渲染的影响。通过将相同的游戏渲染为 3D 形式，我们在更具挑战性的视觉条件下对 VISTA 进行了评估。如图 9 所示，该模型在累积执行 20,640 次动作后取得了 84.12 的 RHAE 分数。尽管 VISTA 在与这些 3D 渲染内容交互时所需的步骤远多于处理默认 2D 图像的情况，但它仍展现出强劲的性能，并大幅领先于官方的纯文本基线。这些结果证明了其对更复杂视觉表征的鲁棒性，以及超越 2D 表征的泛化能力。正如第 5 节进一步展示的，VISTA 在更广泛的视觉环境中均保持有效，其中包括 3D 游戏。

![](images/18.jpg)  

Figure 8: Results on ARC-AGI-3 using the open-weight GLM-5.3 Flash 320B model. We compare VISTA against the official implementation using a minimal harness, as well as a VISTA variant with inspect and read\_pixels removed. VISTA's visual harness leads to a significant performance improvement.

(b)  
![](images/19.jpg)

![](images/20.jpg)

![](images/21.jpg)

Figure 9: 3D renderings of ARC-AGI-3. (a) Two games rendered in 3D. (b) RHAE scores and total action counts for VISTA using 2D images and 3D renderings.  
![](images/22.jpg)  

Figure 10: Model-directed use of visual memory. (a) Inspect across space and time: after the board resets, the model retrieves four frames from the preceding 22 turns in a single inspect call to reconstruct the map. (b) Inspect local visual details: the model uses inspect to zoom in on three small blocks by about $13 \times$ . The enlarged views reveal which side of each block carries a purple marker, allowing the model to identify each block's orientation.

## 4.4 定性分析

VISTA框架的关键组件包括无损视觉记忆与视觉检视，使智能体得以在交互过程中的任意阶段回顾已存储的视觉信息。这些组件为交互历史提供了一种显式的注意力机制。此处我们展示了智能体如何从该回溯性注意力机制中获益的定性示例。图10a展示了跨时空的回溯性注意力。智能体回顾早期帧以恢复当前观测中已不可见的信息。本例中，它检阅轨迹上不同阶段的帧，并整合其信息以重建全局地图。图10b展示了对局部视觉细节的回溯性注意力。智能体选择性放大查看已存储观测中的特定小区域，从而判断方块的朝向，而该特征在完整的$512 \times 512$画面中难以清晰辨认。综上，这些示例展现了由无损视觉记忆启发的两种互补的回溯性注意力形式：整合整个交互历史中的视觉证据，以及按当前任务所需粒度检视局部细节。--- 此前最优结果 官方实现

![](images/23.jpg)

![](images/24.jpg)

![](images/25.jpg)

![](images/26.jpg)

![](images/27.jpg)

![](images/28.jpg)

![](images/29.jpg)

![](images/30.jpg)  

Figure 11: Evaluation environments and results. Top: examples from the three benchmarks. GameWorld and AI GameStore are interactive, while BabyVision is static. Bottom: VISTA with GPT-5.6 Sol compared with human players and the official implementation using a minimal harness. We report success rate and progress for GameWorld, the geometric mean of human-normalized scores (human median = 100) for AI GameStore, and accuracy for BabyVision. The dashed line marks the best previously reported result.

## 5 通用视觉环境

VISTA的通用设计使得我们只需极小程度的调整，即可自然地将同一视觉评估框架迁移至其他基准任务。我们在两个交互式游戏基准（GameWorld [35] 与 AI GameStore [60]）上对VISTA进行了评估。我们还基于静态视觉推理基准BabyVision [12]开展评测，旨在考察脱离动态环境交互时，单纯视觉观测所扮演的角色。针对各项基准，我们将VISTA与采用相同模型结构的官方实现进行对比。此外，本文还列出人类基准表现及以往文献中的最优成绩作为参考。具体细节参见附录A.3与A.6。图11对上述评测环境进行了整体概述。附录图14展示了VISTA在交互型与静态型任务中的典型执行轨迹。

## 5.1 实验设置

GameWorld。GameWorld [35] 包含 34 款网页游戏，共计 170 项任务，涵盖五种类型：街机、平台跳跃、益智、跑酷与模拟。智能体仅接收官方任务提示、可用操作方式及游戏截图。我们采用计算机使用接口对 VISTA 进行评估，智能体借此通过键鼠操作直接与游戏进行交互。我们报告成功率（SR），即完成的 170 项任务所占比例，以及进度（PG），该指标同样计入部分完成的贡献。两项指标均由该基准测试的官方评估程序计算得出。AI GameStore。AI GameStore [60] 收录了 10 款公开的网页游戏。智能体仅获取游戏的公开说明、操作方式及视觉观测信息。通过交互，智能体需推断游戏内在机制，并确定实现目标的具体路径。各游戏均采用独立的计分体系。遵循基准测试的官方协议，我们将各项原始得分进行归一化，使对应已公布的人类成绩中位数统一设为 100，随后计算这十款游戏归一化得分的几何平均值。BabyVision。BabyVision [12] 包含 388 项静态视觉推理任务，涵盖 22 个子类。每项任务由单张静态图像与一个问题构成。智能体可感知图像内容，并能自主决定巡检哪些视觉区域以及读取哪些特定像素点。我们针对来自两种视觉追踪子类型的 39 道题目进行评估，其中包括 20 道迷宫题与 19 道连线题。我们报告上述任务的准确率。

## 5.2 结果

图11展示了我们的实验结果。在所有三项基准测试中，VISTA均持续优于对应的基线方法，且仅需极少的外部依赖与干预。VISTA在GameWorld和AI GameStore上的表现亦超越了新手人类玩家的已报告成绩。在BabyVision上，鉴于观测为静态且不涉及交互历史，VISTA将官方实现的准确率由41.0%提升至63.2%，这突显了视觉探查的益处：该机制使智能体能够有选择地探查单幅图像中的特定区域。

## 6 局限性

我们承认，模型现有的能力仍是实现此次成功的关键因素，而VISTA提供了一种简单且高效的方法来激发这些能力[18, 58, 61]。该方法相较于基线模型所取得的显著增益，凸显了视觉利用设计是作为模型能力提升的有效补充方向。此外，由于我们所采用的模型均晚于公开基准测试的发布时间，故无法排除这些游戏任务已被纳入其训练数据的可能性。在如ARC-AGI-3私有测试集中的未见游戏上开展评估，将为检验本系统的泛化能力提供更严格的测试。

## 7 结论

VISTA表明，一个简洁的视觉接口框架足以激发现有多模态模型在交互式视觉环境中解决复杂任务的潜力。该系统向模型提供原始视觉观测数据，将其保存于无损视觉记忆中，并允许模型在交互过程中以原始细节水平回溯过往的视觉经验。实验证明，仅凭此简洁设计，智能体即可在全部25项公开的ARC-AGI-3游戏中取得满分成绩。相同的接口框架只需极少量适配，即可自然拓展至其他涵盖多样视觉游戏与谜题的环境。总体而言，VISTA的简洁架构及其在多元基准测试中展现的优异表现，预示了其作为通用接口框架应用于游戏之外任务的巨大潜力。未来工作可进一步在更复杂且贴近现实的场景下评估VISTA的性能，例如在更逼近真实物理世界的新型环境中执行具身任务[10]。

## 致谢

感谢 Itamar Pres 和 Alan Sun 提供的宝贵意见与深入探讨，以及 Yung-Sung Chuang 和 Zhaofeng Wu 的大力支持。

## References

[1] Ekin Akyürek, Mehul Damani, Adam Zweiger, Linlu Qiu, Han Guo, Jyothish Pari, Yoon Kim, and Jacob Andreas. The surprising effectiveness of test-time training for few-shot learning. In ICML, 2025.

[2] Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur Mensch, Katie Millican, Malcolm Reynolds, Roman Ring, Eliza Rutherford, Serkan Cabi, Tengda Han, Zhitao Gong, Sina Samangooei, Marianne Monteiro, Jacob Menick, Sebastian Borgeaud, Andrew Brock, Aida Nematzadeh, Sahand Sharifzadeh, Mikolaj Binkowski, Ricardo Barreira, Oriol Vinyals, Andrew Zisserman, and Karen Simonyan. Flamingo: A visual language model for few-shot learning. In NeurIPS, 2022.

[3] Anthropic. Introducing Claude Opus 5. https://www.anthropic.com/news/claude-opus-5, 2026.

[4] ARC Prize Foundation. ARC-AGI-3: A new challenge for frontier agentic intelligence. arXiv preprint arXiv:2603.24621, 2026.

[5] ARC Prize Foundation. GPT-5.6 Sol - ARC-AGI results. https://arcprize.org/results/openai-gpt-5-6-sol, 2026.

[6] ARC Prize Foundation. ARC-AGI-3 scoring methodology. https://docs.arcprize.org/methodology, 2026.

[7] ARC Prize Foundation. Claude Opus 5 - ARC-AGI results. https://arcprize.org/results/anthropic-claude-opus-5, 2026.

[8] Jeremy Berman. How I came in first on ARC-AGI-Pub using Sonnet 3.5 with evolutionary test-time compute. https://jeremyberman.substack.com/p/how-i-got-a-record-536-on-arc-agi, 2024.

[9] Jeremy Berman. How I got the highest score on ARC-AGI again swapping Python for English. https://jeremyberman.substack.com/p/how-i-got-the-highest-score-on-arc-agi-again, 2025.

[10] Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Xi Chen, Krzysztof Choromanski, Tianli Ding, Danny Driess, Avinava Dubey, Chelsea Finn, Pete Florence, Chuyuan Fu, Montse Gonzalez Arenas, Keerthana Gopalakrishnan, Kehang Han, Karol Hausman, Alexander Herzog, Jasmine Hsu, Brian Ichter, Alex Irpan, Nikhil Joshi, Ryan Julian, Dmitry Kalashnikov, Yuheng Kuang, Isabel Leal, Lisa Lee, Tsang-Wei Edward Lee, Sergey Levine, Yao Lu, Henryk Michalewski, Igor Mordatch, Karl Pertsch, Kanishka Rao, Krista Reymann, Michael Ryoo, Grecia Salazar, Pannag Sanketi, Pierre Sermanet, Jaspiar Singh, Anikait Singh, Radu Soricut, Huong Tran, Vincent Vanhoucke, Quan Vuong, Ayzaan Wahid, Stefan Welker, Paul Wohlhart, Jialin Wu, Fei Xia, Ted Xiao, Peng Xu, Sichun Xu, Tianhe Yu, and Brianna Zitkovich. RT-2: Vision-language-action models transfer web knowledge to robotic control. In CoRL, 2023.

[11] Ryan Brown. Retrodict: Frontier ARC-AGI-3 agent. https://github.com/ryanbbrown/Retrodict, 2026.

[12] Liang Chen, Weichu Xie, Yiyan Liang, Hongfeng He, Haozhe Zhao, Zhibo Yang, Zhiqi Huang, Haoning Wu, Haoyu Lu, Y. Charles, Yiping Bao, Yuantao Fan, Guopeng Li, Haiyang Shen, Xuanzhong Chen, Wendong Xu, Shuzheng Si, Zefan Cai, Wenhao Chai, Ziqi Huang, Fangfu Liu, Tianyu Liu, Baobao Chang, Ming Wu, Xiaobo Hu, Kaiyuan Chen, Yixin Ren, Yang Liu, Yuan Gong, and Kuan Li. BabyVision: Visual reasoning beyond language. In ICML, 2026.

[13] Kanzhi Cheng, Qiushi Sun, Yougang Chu, Fangzhi Xu, Yantao Li, Jianbing Zhang, and Zhiyong Wu. SeeClick: Harnessing GUI grounding for advanced visual GUI agents. In ACL, 2024.

[14] François Chollet. On the measure of intelligence. arXiv preprint arXiv:1911.01547, 2019.

[15] François Chollet, Mike Knoop, Gregory Kamradt, Bryan Landers, and Henry Pinkard. ARC-AGI-2: A new challenge for frontier AI reasoning systems. arXiv preprint arXiv:2505.11831, 2025.

[16] François Chollet, Mike Knoop, Gregory Kamradt, and Bryan Landers. ARC Prize 2025: Technical report. arXiv preprint arXiv:2601.10904, 2026.

[17] Xiang Deng, Yu Gu, Boyuan Zheng, Shijie Chen, Samuel Stevens, Boshi Wang, Huan Sun, and Yu Su. Mind2Web: Towards a generalist agent for the web. In NeurIPS Datasets and Benchmarks, 2023.

[18] Siqi Fan, Minghao Li, Xiaoqian Ma, Wenhui Tan, Xiusheng Huang, Juntong Wu, Liujie Zhang, Shuo Shang, and Weihang Chen. Screenshots or tools? eliciting tool use and managing multimodal context in hybrid GUI-MCP computer-use agents. arXiv preprint arXiv:2608.03327, 2026.

[19] Daniel Franzen, Jan Disselhoff, and David Hartmann. Product of experts with LLMs: Boosting performance on ARC is a matter of perspective. In ICML, 2025.

[20] GLM-5 Team. GLM-5: from vibe coding to agentic engineering. arXiv preprint arXiv:2602.15763, 2026.

[21] Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, and Timothy Lillicrap. Mastering diverse control tasks through world models. Nature, 2025.

[22] Keya Hu, Ali Cy, Linlu Qiu, Xiaoman Delores Ding, Runqian Wang, Yeyin Eva Zhu, Jacob Andreas, and Kaiming He. ARC is a vision problem! In CVPR, 2026.

[23] Alexia Jolicoeur-Martineau. Less is more: Recursive reasoning with tiny networks. arXiv preprint arXiv:2510.04871, 2025.

[24] Solim LeGris, Wai Keen Vong, Brenden M. Lake, and Todd M. Gureckis. H-ARC: A robust estimate of human performance on the abstraction and reasoning corpus benchmark. arXiv preprint arXiv:2409.01374, 2024.

[25] Jens Lehmann, Andrei Aioanei, and Sahar Vahdati. Tycho: Active abstraction with programmatic world models for ARC-AGI-3. arXiv preprint arXiv:2607.28287, 2026.

[26] Wen-Ding Li, Keya Hu, Carter Larsen, Yuqing Wu, Simon Alford, Caleb Woo, Spencer M. Dunn, Hao Tang, Michelangelo Naim, Dat Nguyen, Wei-Long Zheng, Zenna Tavares, Yewen Pu, and Kevin Ellis. Combining induction and transduction for abstract reasoning. In ICLR, 2025.

[27] Chen Liu, Ling Chen, Hanzhang Zhou, Xu Zhang, Quyu Kong, Panrong Tong, Wenhao Wang, Xin Yu, Steven Hoi, and Yue Wang. What memory do GUI agents really need? from passive records to active task-driving states. arXiv preprint arXiv:2606.31612, 2026.

[28] Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning. In NeurIPS, 2023.

[29] Nelson F. Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni, and Percy Liang. Lost in the middle: How language models use long contexts. TACL, 2024.

[30] Dunjie Lu, Shuai Bai, Tianyi Bai, Sicheng Fan, Chang Gao, Jian Guan, Feng Hu, Mianqiu Huang, Xingyang Huang, Yizhen Jiang, Yuheng Jing, Dehui Kong, Ning Li, Dayiheng Liu, Shixuan Liu, Zheng Liu, Que Shen, Bowen Wang, Junli Wang, Chencan Wu, Rui Xie, Tianbao Xie, Zhihui Xie, Haiyang Xu, An Yang, Tao Yu, Wenzhen Yuan, Xi Zhang, Zhenru Zhang, Mingkang Zhu, Zhaoqing Zhu, Yizhong Cao, Kai Dang, Binyuan Hui, Kaixin Li, Junyang Lin, Haiquan Wang, Zekun Wang, Yiheng Xu, Fan Yan, Mengqi Yuan, Danyang Zhang, Jia-jun Zhang, Zhipeng Zhang, Fan Zhou, and Fan Zhou. Qwen-CUA: Native computer use for (almost) everything. arXiv preprint arXiv:2608.02352, 2026.

[31] Volodymyr Mnih, Koray Kavukcuoglu, David Silver, Andrei A. Rusu, Joel Veness, Marc G. Bellemare, Alex Graves, Martin Riedmiller, Andreas K. Fidjeland, Georg Ostrovski, Stig Petersen, Charles Beattie, Amir Sadik, Ioannis Antonoglou, Helen King, Dharshan Kumaran, Daan Wierstra, Shane Legg, and Demis Hassabis. Human-level control through deep reinforcement learning. Nature, 2015.

[32] Reiichiro Nakano, Jacob Hilton, Suchir Balaji, Jeff Wu, Long Ouyang, Christina Kim, Christopher Hesse, Shantanu Jain, Vineet Kosaraju, William Saunders, Xu Jiang, Karl Cobbe, Tyna Eloundou, Gretchen Krueger, Kevin Button, Matthew Knight, Benjamin Chess, and John Schulman. WebGPT: Browser-assisted question-answering with human feedback. arXiv preprint arXiv:2112.09332, 2021.

[33] OpenAI. GPT-5.6: Frontier intelligence that scales with your ambition. https://openai.com/index/gpt-5-6/, 2026.

[34] OpenAI. How enabling two settings tripled our scores on the ARC-AGI-3 benchmark. https://openai.com/index/how-two-settings-tripled-our-arc-agi-3-scores/, 2026.

[35] Mingyu Ouyang, Siyuan Hu, Kevin Qinghong Lin, Hwee Tou Ng, and Mike Zheng Shou. GameWorld: Towards standardized and verifiable evaluation of multimodal game agents. In ECCV, 2026.

[36] Charles Packer, Sarah Wooders, Kevin Lin, Vivian Fang, Shishir G. Patil, Ion Stoica, and Joseph E. Gonzalez. MemGPT: Towards LLMs as operating systems. arXiv preprint arXiv:2310.08560, 2023.

[37] Jean-Francois Puget. A 2D nGPT model for ARC Prize. https://github.com/jfpuget/ARC-AGI-Challenge-2024, 2024.

[38] Yujia Qin, Yining Ye, Junjie Fang, Haoming Wang, Shihao Liang, Shizuo Tian, Junda Zhang, Jiahao Li, Yunxin Li, Shijue Huang, Wanjun Zhong, Kuanye Li, Jiale Yang, Yu Miao, Woyu Lin, Longxiang Liu, Xu Jiang, Qianli Ma, Jingyu Li, Xiaojun Xiao, Kai Cai, Chuang Li, Yaowei Zheng, Chaolin Jin, Chen Li, Xiao Zhou, Minchao Wang, Haoli Chen, Zhaojian Li, Haihua Yang, Haifeng Liu, Feng Lin, Tao Peng, Xin Liu, and Guang Shi. UI-TARS: Pioneering automated GUI interaction with native agents. arXiv preprint arXiv:2501.12326, 2025.

[39] Sergey Rodionov. Do coding agents need executable world models, simplification, and verification to solve ARC-AGI-3? arXiv preprint arXiv:2607.15439, 2026.

[40] Sergey Rodionov. Executable world models for ARC-AGI-3 in the era of coding agents. In AGI, 2026.

[41] Julian Schrittwieser, Ioannis Antonoglou, Thomas Hubert, Karen Simonyan, Laurent Sifre, Simon Schmitt, Arthur Guez, Edward Lockhart, Demis Hassabis, Thore Graepel, Timothy Lillicrap, and David Silver. Mastering Atari, Go, chess and shogi by planning with a learned model. Nature, 2020.

[42] Noah Shinn, Federico Cassano, Ashwin Gopinath, Karthik Narasimhan, and Shunyu Yao. Reflexion: Language agents with verbal reinforcement learning. In NeurIPS, 2023.

[43] David Silver, Aja Huang, Chris J. Maddison, Arthur Guez, Laurent Sifre, George van den Driessche, Julian Schrittwieser, Ioannis Antonoglou, Veda Panneershelvam, Marc Lanctot, Sander Dieleman, Dominik Grewe, John Nham, Nal Kalchbrenner, Ilya Sutskever, Timothy Lillicrap, Madeleine Leach, Koray Kavukcuoglu, Thore Graepel, and Demis Hassabis. Mastering the game of Go with deep neural networks and tree search. Nature, 2016.

[44] David Silver, Thomas Hubert, Julian Schrittwieser, Ioannis Antonoglou, Matthew Lai, Arthur Guez, Marc Lanc-tot, Laurent Sifre, Dharshan Kumaran, Thore Graepel, Timothy Lillicrap, Karen Simonyan, and Demis Hass-abis. Mastering chess and shogi by self-play with a general reinforcement learning algorithm. arXiv preprint arXiv:1712.01815, 2017.

[45] SIMA Team, Maria Abi Raad, Arun Ahuja, Catarina Barros, Frederic Besse, Andrew Bolt, Adrian Bolton, Bethanie Brownfield, Gavin Buttimore, Max Cant, Sarah Chakera, Stephanie C. Y. Chan, Jeff Clune, Adrian Collister, Vikki Copeman, Alex Cullum, Ishita Dasgupta, Dario de Cesare, Julia Di Trapani, Yani Donchev, Emma Dunleavy, Martin Engelcke, Ryan Faulkner, Frankie Garcia, Charles Gbadamosi, Zhitao Gong, Lucy Gonzales, Kshitij Gupta, Karol Gregor, Arne Olav Hallingstad, Tim Harley, Sam Haves, Felix Hill, Ed Hirst, Drew A. Hudson, Jony Hudson, Steph Hughes-Fitt, Danilo J. Rezende, Mimi Jasarevic, Laura Kampis, Rosemary Ke, Thomas Keck, Junkyung Kim, Oscar Knagg, Kavya Kopparapu, Rory Lawton, Andrew Lampinen, Shane Legg, Alexander Lerchner, Marjorie Limont, Yulan Liu, Maria Loks-Thompson, Joseph Marino, Kathryn Martin Cussons, Loic Matthey, Siobhan Mcloughlin, Piermaria Mendolicchio, Hamza Merzic, Anna Mitenkova, Alexandre Moufarek, Valeria Oliveira, Yanko Oliveira, Hannah Openshaw, Renke Pan, Aneesh Pappu, Alex Platonov, Ollie Purkiss, David Reichert, John Reid, Pierre Harvey Richemond, Tyson Roberts, Giles Ruscoe, Jaume Sanchez Elias, Tasha Sandars, Daniel P. Sawyer, Tim Scholtes, Guy Simmons, Daniel Slater, Hubert Soyer, Heiko Strathmann, Peter Stys, Allison C. Tam, Denis Teplyashin, Tayfun Terzi, Davide Vercelli, Bojan Vujatovic, Marcus Wainwright, Jane X. Wang, Zhengdong Wang, Daan Wierstra, Duncan Williams, Nathaniel Wong, Sarah York, and Nick Young. Scaling instructable agents across many simulated worlds. arXiv preprint arXiv:2404.10179, 2024.

[46] SIMA Team, Adrian Bolton, Alexander Lerchner, Alexandra Cordell, Alexandre Moufarek, Andrew Bolt, Andrew Lampinen, Anna Mitenkova, Arne Olav Hallingstad, Bojan Vujatovic, Bonnie Li, Cong Lu, Daan Wierstra, Daniel P. Sawyer, Daniel Slater, David Reichert, Davide Vercelli, Demis Hassabis, Drew A. Hudson, Duncan Williams, Ed Hirst, Fabio Pardo, Felix Hill, Frederic Besse, Hannah Openshaw, Harris Chan, Hubert Soyer, Jane X. Wang, Jeff Clune, John Agapiou, John Reid, Joseph Marino, Junkyung Kim, Karol Gregor, Kaustubh Sridhar, Kay McKinney, Laura Kampis, Lei M. Zhang, Loic Matthey, Luyu Wang, Maria Abi Raad, Maria Loks-Thompson, Martin Engelcke, Matija Kecman, Matthew Jackson, Maxime Gazeau, Ollie Purkiss, Oscar Knagg, Peter Stys, Piermaria Mendolicchio, Raia Hadsell, Rosemary Ke, Ryan Faulkner, Sarah Chakera, Satinder Singh Baveja, Shane Legg, Sheleem Kashem, Tayfun Terzi, Thomas Keck, Tim Harley, Tim Scholtes, Tyson Roberts, Volodymyr Mnih, Yulan Liu, Zhengdong Wang, and Zoubin Ghahramani. SIMA 2: A generalist embodied agent for virtual worlds. arXiv preprint arXiv:2512.04797, 2025.

[47] Alex Su, Haozhe Wang, Weiming Ren, Fangzhen Lin, and Wenhu Chen. Pixel reasoner: Incentivizing pixel space reasoning via curiosity-driven reinforcement learning. In NeurIPS, 2025.

[48] Zhaochen Su, Peng Xia, Hangyu Guo, Zhenhua Liu, Yan Ma, Xiaoye Qu, Jiaqi Liu, Yanshu Li, Kaide Zeng, Zhengyuan Yang, Linjie Li, Yu Cheng, Heng Ji, Junxian He, and Yi R. Fung. Thinking with images for multimodal reasoning: Foundations, methods, and future frontiers. arXiv preprint arXiv:2506.23918, 2025.

[49] Weihao Tan, Wentao Zhang, Xinrun Xu, Haochong Xia, Ziluo Ding, Boyu Li, Bohan Zhou, Junpeng Yue, Jiechuan Jiang, Yewen Li, Ruyi An, Molei Qin, Chuqiao Zong, Longtao Zheng, Yujie Wu, Xiaoqiang Chai, Yifei Bi, Tianbao Xie, Pengjie Gu, Xiyun Li, Ceyao Zhang, Long Tian, Chaojie Wang, Xinrun Wang, Börje F. Karlsson, Bo An, Shuicheng Yan, and Zongqing Lu. Cradle: Empowering foundation agents towards general computer control. In ICML, 2025.

[50] Guan Wang, Jin Li, Yuhao Sun, Xing Chen, Changling Liu, Yue Wu, Meng Lu, Sen Song, and Yasin Abbasi Yadkori. Hierarchical reasoning model. arXiv preprint arXiv:2506.21734, 2025.

[51] Guanzhi Wang, Yuqi Xie, Yunfan Jiang, Ajay Mandlekar, Chaowei Xiao, Yuke Zhu, Linxi Fan, and Anima Anandkumar. Voyager: An open-ended embodied agent with large language models. TMLR, 2024.

[52] Xinyuan Wang, Bowen Wang, Dunjie Lu, Junlin Yang, Tianbao Xie, Junli Wang, Jiaqi Deng, Xiaole Guo, Yiheng Xu, Chen Henry Wu, Zhennan Shen, Zhuokai Li, Ryan Li, Xiaochuan Li, Junda Chen, Boyuan Zheng, Peihang Li, Fangyu Lei, Ruisheng Cao, Yeqiao Fu, Dongchan Shin, Martin Shin, Jiarui Hu, Yuyan Wang, Jixuan Chen, Yuxiao Ye, Danyang Zhang, Dikang Du, Hao Hu, Huarong Chen, Zaida Zhou, Haotian Yao, Ziwei Chen, Qizheng Gu, Yipu Wang, Heng Wang, Diyi Yang, Victor Zhong, Flood Sung, Y. Charles, Zhilin Yang, and Tao Yu. OpenCUA: Open foundations for computer-use agents. In NeurIPS, 2025.

[53] Zihao Wang, Shaofei Cai, Anji Liu, Yonggang Jin, Jinbing Hou, Bowei Zhang, Haowei Lin, Zhaofeng He, Zilong Zheng, Yaodong Yang, Xiaojian Ma, and Yitao Liang. JARVIS-1: Open-world multi-task agents with memory-augmented multimodal language models. IEEE TPAMI, 2025.

[54] Zihao Wang, Xujing Li, Yining Ye, Junjie Fang, Haoming Wang, Longxiang Liu, Shihao Liang, Junting Lu, Zhiyong Wu, Jiazhan Feng, Wanjun Zhong, Zili Li, Yu Wang, Yu Miao, Bo Zhou, Yuanfan Li, Hao Wang, Zhongkai Zhao, Faming Wu, Zhengxuan Jiang, Weihao Tan, Heyuan Yao, Shi Yan, Xiangyang Li, Yitao Liang, Yujia Qin, and Guang Shi. Game-TARS: Pretrained foundation models for scalable generalist multimodal game agents. arXiv preprint arXiv:2510.23691, 2025.

[55] Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Brian Ichter, Fei Xia, Ed Chi, Quoc V. Le, and Denny Zhou. Chain-of-thought prompting elicits reasoning in large language models. In NeurIPS, 2022.

[56] Penghao Wu and Saining Xie. V\*: Guided visual search as a core mechanism in multimodal LLMs. In CVPR, 2024.

[57] Yiheng Xu, Zekun Wang, Junli Wang, Dunjie Lu, Tianbao Xie, Amrita Saha, Doyen Sahoo, Tao Yu, and Caiming Xiong. Aguvis: Unified pure vision agents for autonomous GUI interaction. In ICML, 2025.

[58] John Yang, Carlos E. Jimenez, Alexander Wettig, Kilian Lieret, Shunyu Yao, Karthik Narasimhan, and Ofir Press. SWE-agent: Agent-computer interfaces enable automated software engineering. In NeurIPS, 2024.

[59] Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, and Yuan Cao. ReAct: Synergizing reasoning and acting in language models. In ICLR, 2023.

[60] Lance Ying, Ryan Truong, Prafull Sharma, Kaiya Ivy Zhao, Nathan Cloos, Kelsey R. Allen, Thomas L. Griffiths, Katherine M. Collins, José Hernández-Orallo, Phillip Isola, Samuel J. Gershman, and Joshua B. Tenenbaum. AI Gamestore: Scalable, open-ended evaluation of machine general intelligence with human games. arXiv preprint arXiv:2602.17594, 2026.

[61] Xiao Yu, Baolin Peng, Ruize Xu, Hao Zou, Qianhui Wu, Hao Cheng, Wenlin Yao, Nikhil Singh, Zhou Yu, and Jianfeng Gao. OpenForgeRL: Train harness-native agents in any environment. arXiv preprint arXiv:2607.21557, 2026.

[62] Guanning Zeng, Jiani Wang, Wenjie Ma, Shaofeng Yin, Chenyang Wang, Shichen Liu, Angjoo Kanazawa, Wode Ni, Xiuyu Li, Andrea Zanette, and Haiwen Feng. [schema]: Frontier models with the right harness achieve $\sim99\%$ on ARC-AGI-3 public. https://schema-harness.github.io/, 2026.

[63] Zhipu AI. GLM-5.3-Flash. https://huggingface.co/zai-org/GLM-5.3-Flash, 2026.

[64] Shuyan Zhou, Frank F. Xu, Hao Zhu, Xuhui Zhou, Robert Lo, Abishek Sridhar, Xianyi Cheng, Tianyue Ou, Yonatan Bisk, Daniel Fried, Uri Alon, and Graham Neubig. WebArena: A realistic web environment for building autonomous agents. In ICLR, 2024.

## A Experimental Details

## A.1 Baselines: Official Implementations

For each benchmark, we use the authors' reported results when available. Otherwise, we rerun the official implementation following the reported agent configuration. We use the models through their subscription-based CLI interfaces (Claude Opus 5.0 through the Claude Code CLI and GPT-5.6 Sol through the Codex CLI) rather than through direct API calls. For the open-weight GLM-5.3 Flash 320B, we also use the Codex CLI, with GLM as the model backend.

ARC-AGI-3. On ARC-AGI-3, the organizers' minimal agent interface represents each observation as a textual grid and provides a list of available actions. When an action produces multiple frames, it retains up to seven intermediate states. It maintains a 175K-token context window; once the window is exceeded, the earliest turns are discarded, so the agent has no long-term memory. We limit the number of actions per game to 2,000 for Claude Opus 5.0 and GPT-5.6 Sol, and to 3,000 for GLM-5.3 Flash 320B. Table 1 reports the organizers' published results for Claude Opus 5.0 and GPT-5.6 Sol [5, 7, 34]. Figure 8 shows our results for GLM-5.3 Flash 320B, obtained using the original codebase.

GameWorld. On GameWorld [35], we reproduce the official computer-use agent with GPT-5.6 Sol, following the official interaction and evaluation protocols. The agent operates directly from screenshots using keyboard and mouse actions, with each model request including the screenshots, reasoning, and actions from the two preceding steps. Each task is limited to 100 actions.

AI GameStore. On AI GameStore [60], we reproduce the official evaluation loop. The agent makes one decision per game second, receiving five frames sampled at 0.2 s intervals. Each model request includes only these current frames as visual input, together with the scratchpad, action, and result from the preceding decision. A run has 120 decisions, with the game paused during model inference.

BabyVision. On BabyVision [12], the baseline is the official one-shot setting: the model receives the image and question in a single request and answers without additional visual inspection or interaction. We extract the final answer using the benchmark's reference code.

## A.2 Ablation Details

We incrementally modify the official ARC-AGI-3 implementation to examine the contributions of VISTA's components (Figure 5). The official implementation accesses the model through the API, whereas our experiments use the Codex CLI through the subscription interface. Therefore, the officially reported result should be treated as an external reference. However, we use the same underlying model and reasoning effort to match the official configuration as closely as possible. All configurations (i)-(vi) use the same model access interface and are directly comparable with one another.

(i): Image observations. We first replace the textual grid observations with rendered images. This leads to an RHAE score of 47.32, demonstrating the importance of visual observations. We hypothesize that improved token efficiency contributes to this gain: each image observation requires approximately 308 image tokens, compared with roughly 4K text tokens for an equivalent $64 \times 64$ textual grid. A request containing seven frames therefore uses roughly 28K tokens for textual observations, compared with about 2.2K for images. Image observations leave more of the model's limited context window available for reasoning within each request.

(i)→(ii): Increased action and time limits. The official implementation uses a per-section action limit of $5 \times$ the human baseline and a 12-hour runtime limit. We find that many runs terminate upon reaching these limits, leaving the games unfinished. We therefore increase the limits to 2,000 total actions and 48 hours per game, improving the RHAE score to 51.66. We do not observe substantial additional benefits from further increasing these limits.

(ii)→(iii): Continuous conversation. We next allow the agent to interact with the environment through a continuous conversation. In the official implementation, each model request produces at most one environment action, and the interaction history is provided again with the next request. When this history exceeds the context limit, the oldest interactions are truncated, leaving only a sliding window of recent experience. Our setting allows multiple play calls within the same conversation and uses native context compaction when the context limit is reached. This preserves a compressed representation of earlier interactions, allowing information from past turns to remain available for subsequent reasoning.

(iii)→(iv): Add notes. We introduce a minimal memory mechanism by adding two note files: GUIDE.md and WORKING.md. GUIDE.md stores reusable knowledge about the game across levels and sessions, while WORKING.md stores temporary state and plans for the current level. When the context approaches its limit, the agent writes a handoff summary in WORKING.md before resuming in a fresh context. These notes remain available across context boundaries, allowing the agent to carry forward its understanding of the game and its current state.

(iv)→(vi): Add VISTA's visual harness. Finally, we add VISTA's key visual harness components: lossless visual memory, model-directed inspection (inspect), and exact pixel readout (read\_pixels). The agent receives only the final frame after each action and can decide when to use these tools to revisit its visual memory as it reasons. These additions complete the VISTA harness.

## A.3 Evaluation Metrics

ARC-AGI-3. We report Relative Human Action Efficiency (RHAE) using the official ARC-AGI-3 scorer $[4, 6]$ . For a completed level $\ell$ in game g, the level score is

$$
S _ {\ell , g} = \min \left(1. 1 5, \left(\frac {h _ {\ell , g}}{a _ {\ell , g}}\right) ^ {2}\right),\tag{1}
$$

where $a_{\ell,g}$ is the agent's action count and $h_{\ell,g}$ is the upper-median action count among first-time human players who completed that level. Unfinished levels receive a score of zero.

For a game with $n$ levels, each level $\ell$ is assigned a weight $w_{\ell} = \ell$ , giving later levels greater weight. If the agent completes the first $k$ levels, the game score is

$$
S _ {g} = \min \left(\frac {\sum_ {\ell = 1} ^ {k} w _ {\ell}}{\sum_ {\ell = 1} ^ {n} w _ {\ell}}, \frac {\sum_ {\ell = 1} ^ {n} w _ {\ell} S _ {\ell , g}}{\sum_ {\ell = 1} ^ {n} w _ {\ell}}\right).\tag{2}
$$

The second term is the weighted average of the level scores, while the first caps the game score by the weighted fraction of levels completed. We report the mean $S_{g}$ across the 25 public games, multiplied by 100. We additionally report total actions to distinguish the efficiency of runs that receive the same RHAE score.

GameWorld. GameWorld reports success rate (SR) and progress (PG) [35]. Success rate is the fraction of tasks completed successfully, while progress averages the benchmark's per-task progress scores, providing credit for partial completion:

$$
\mathrm{SR} = \frac {1}{N} \sum_ {i = 1} ^ {N} \mathbb {I} [ \text { task   } i \text {   succeeded } ],\tag{3}
$$

$$
\mathrm{PG} = \frac {1}{N} \sum_ {i = 1} ^ {N} p _ {i}.\tag{4}
$$

Here, $p_i \in [0,1]$ denotes the highest normalized progress reached during the run for task $i$ . We average both metrics over all $N = 170$ tasks. Task success and progress are computed by the benchmark's official evaluator from serialized game-state fields.

AI GameStore. Following AI GameStore's evaluation protocol [60], we normalize each game's raw score $r_g$ by its published human median $m_g$ , such that median human performance corresponds to 100. We clip the normalized scores to $[1, 10^4]$ :

$$
n _ {g} = \operatorname{clip} \left(\frac {1 0 0 \times r _ {g}}{m _ {g}}, 1, 1 0 ^ {4}\right).\tag{5}
$$

We report the geometric mean of these normalized scores across the ten public games used in our evaluation:

$$
\text { Score } = \left(\prod_ {g = 1} ^ {1 0} n _ {g}\right) ^ {1 / 1 0}.\tag{6}
$$

BabyVision. We report accuracy on the evaluated visual tracking questions $[12]$ , using exact matching and an LLM judge to assess correctness. Failed runs are counted as incorrect.

## A.4 Agent Tools

The agent accesses tools only through structured function calls; plain text generated by the model cannot trigger tool execution. In Claude Code, we expose these tools through an MCP server and disable all built-in tools, preventing direct shell or file-system access. In Codex, we register the same tools directly with the app server. In both cases, the agent runs in a sandboxed container without access to environment credentials.

A single host-side controller handles all tool calls. The controller maintains the environment connection, archived frames, GUIDE.md, and WORKING.md, and is the only component allowed to advance the game. It also enforces sequential interaction: a new play call is accepted only after the result of the previous action has been returned to the agent. Each returned image is labeled with its turn and frame index. Claude Code receives these images directly in the MCP result. In our Codex integration, tool outputs are text-only, and the controller provides the corresponding images separately as part of the same turn.

When the context is nearly full, the controller pauses normal tool use until the agent saves the state needed to continue. In Codex, the agent uses save\_compact\_checkpoint; in Claude Code, a pre-compaction hook requests a write\_working call. The agent then resumes in a fresh context containing GUIDE.md, WORKING.md, the action history, and the current frame.

The VISTA tool interface in pseudocode. play is the only tool that changes the game environment, note-writing tools update only the agent's stored notes, and all other tools are read-only.

```prolog
# ---- Action ----
play(action, x=None, y=None) -> (frame, n_frames, available_actions)
    # Execute exactly one game action. The action set is defined by each
    # benchmark and game (e.g. ARC-AGI-3: RESET, ACTION1..7, where ACTION6
    # is a click at (x, y); GameWorld and AI GameStore use their own inputs).
    # Returns the final frame. All intermediate frames are archived.

# ---- Visual memory ----
inspect(question, views) -> images
    # question: the visual question the views should answer
    # view = {label, turn, frame=final, region=full},
    # region = {x, y, w, h}, each view returns one image
    # Retrieve any archived frame, crop the region, and enlarge it

read_pixels(question, views) -> (palette, samples[])
    # question: the visual question the views should answer
    # view = {label, turn, frame=final, region=full},
    # region = {x, y, w, h}, each view returns one image
    # Split the region into rows x columns cells and read the pixel value
    # of each cell. Return the values as a list of numbers.

# ---- History ----
history(view, start_turn=None, end_turn=None, limit=64) -> records[]
    # view = "events": exact action/result records for turns [start, end]
    # view = "attempts": one summary for each attempt in the current level. An
    # attempt starts when the level is entered or RESET is
    # issued, and ends at GAME_OVER, WIN, or TERMINAL.

# ---- Notes ----
# GUIDE.md stores reusable knowledge about the game across levels and sessions.
# WORKING.md stores temporary state and plans for the current level.
# It is retained across RESETs and context restarts, cleared when the level advances

read_guide() -> text    # read GUIDE.md
write_guide(content)    # replace GUIDE.md
read_working() -> text    # read WORKING.md
write_working(content)    # replace WORKING.md

save_compact_checkpoint(guide, working_memory)
    # Atomically save the state needed to resume after context compaction.
    # Write WORKING.md with working_memory. If guide is not null, also
    # write GUIDE.md; otherwise leave it unchanged.
```

## A.5 Agent Prompts

Each benchmark uses a short prompt following the same template, differing only in benchmark-specific instructions for the action space, task objective, and notes.

ARC-AGI-3. The same prompt is used for every ARC-AGI-3 game.

Prompt 1 ARC-AGI-3.

```txt
# Visual game task
Complete the game with as few game actions as possible.
Build and use a compact, revisable model of the game and its current state. Update it as new evidence changes what is supported.
Before each 'play', briefly state what you expect to see. Afterward, briefly state all visible changes, expected or not.
Keep concise, durable, revisable game understanding in 'GUIDE.md'; use 'WORKING.md' as a scratchpad when useful.
```

GameWorld and AI GameStore. GameWorld and AI GameStore use the same environment-neutral prompt. We replace play with act and use the benchmark-provided task objective. On GameWorld, the system prompt includes the benchmark-provided task prompt verbatim, specifying the objective for each task.

Prompt 2 GameWorld and AI GameStore.

```txt
# Interactive world task
Pursue the supplied objective.
Build and use a compact, revisable model of the environment and its current state. Update it as new evidence changes what is supported.
Before each 'act', briefly state what you expect to observe. Afterward, briefly state all observable changes, expected or not.
Keep concise, durable, revisable understanding in 'GUIDE.md'; use 'WORKING.md' as a scratchpad when useful.
```

BabyVision. We use a shorter prompt for BabyVision because each task consists of a single static image. Since tasks are independent, we omit the persistent notes. The agent can gather visual evidence through inspect and read\_pixels before answering.

Prompt 3 BabyVision.

```txt
# Visual question task
Before answering, gather the evidence the question actually needs from the supplied image. Use 'inspect' to view enlarged regions where detail matters, and 'read_pixels' to measure exact colors where a judgement depends on them. Say what each view is meant to settle, then check whether it did.
Build a short, revisable account of what the image shows and update it as the evidence changes what is supported. Answer only when the evidence supports one answer.
```

## A.6 Human References

ARC-AGI-3. The organizers' study involved 486 participants from the general public with diverse demographics. Participants were not selected for specialized training or skills [4]. Each game was tested by ten participants encountering it for the first time, without task-specific instructions. Testing took place in 90-minute sessions, with a soft time limit of 20 minutes and a hard cutoff of 30 minutes per game. A game was included only if at least two participants independently completed all levels. For each level, the official RHAE human baseline is the upper-median action count among first-time human players who completed that level [6].

GameWorld. GameWorld reports results for two human players, both computer science graduate students, each of whom attempted all 170 tasks under the same budget of 100 actions per task as the agents [35]. The novice player had no prior exposure to the games or tasks, while the expert player had studied the rules and practiced the controls beforehand. We use the novice player's performance as our reference for first-time human play.

AI GameStore. The benchmark's human study recruited 106 participants through Prolific (mean age = 38.81) [60] to play each game over a customized game interface. Each participant was randomly assigned ten games, and was given two minutes per game. We use the median score among participants who played each game as the human reference, normalized to 100 as described above.

BabyVision. BabyVision's human evaluation involved 16 adult participants, each holding at least a bachelor's degree, who completed all 388 questions [12]. The reported human accuracy is $95.0\%$ on the Maze subtype and $89.5\%$ on Connect the Lines. We compute the human reference in Figure 11, $92.3\%$ , as the weighted mean of these subtype scores, using the 20 maze and 19 connecting-lines questions in our evaluation.

## B Additional Results

## B.1 Run-to-run Variation

We repeat our main evaluations three times to measure run-to-run variation. On ARC-AGI-3, VISTA with GPT-5.6 Sol at maximum reasoning effort achieves RHAE scores of 99.00, 98.90, and 99.23 across the three runs, corresponding to $99.04 \pm 0.17$ (mean $\pm$ standard deviation). On GameWorld, the three runs achieve success rates of $64.7\%$ , $64.7\%$ , and $60.6\%$ , and progress scores of $81.0\%$ , $80.0\%$ , and $76.9\%$ , corresponding to $63.33 \pm 2.37\%$ success rate and $79.30 \pm 2.14\%$ progress. On BabyVision, the three runs achieve $61.5\%$ , $61.5\%$ , and $66.7\%$ , corresponding to $63.23 \pm 3.00\%$ .

For AI Game Store, the three runs obtain aggregate scores of 119.99, 148.58, and 140.06. We follow the benchmark's official multi-run evaluation protocol rather than averaging these three final aggregate scores directly: for each game, we first average its raw score across the three runs, and then apply the benchmark's normalization and aggregation procedure to these per-game means.

## B.2 Per-game Results on ARC-AGI-3

Table 2 reports per-game results for VISTA with Claude Opus 5.0 and GPT-5.6 Sol, alongside the first-time human action reference.

## B.3 Interaction trajectories

We show additional VISTA trajectories on BP35 from ARC-AGI-3 in Figures 12 and 13. We also show trajectories from visual environments beyond ARC-AGI-3 in Figure 14, including two interactive games from GameWorld and two static visual reasoning tasks from BabyVision.

Table 2: Per-game results on the 25 public ARC-AGI-3 games. We evaluate VISTA with Claude Opus 5.0 and GPT-5.6 Sol. For each game, human actions are the sum of the per-level human baselines, each defined as the upper-median action count among first-time human players who completed that level. The action ratio is the agent's total actions divided by this reference. Claude Opus 5.0 achieves an RHAE score of 100.00 on every game. GPT-5.6 Sol completes every game and achieves a mean RHAE score of 99.00.

<table><tr><td rowspan="2">Game</td><td rowspan="2">Human actions</td><td colspan="3">Claude Opus 5.0</td><td colspan="3">GPT-5.6 Sol</td></tr><tr><td>Score</td><td>Actions</td><td>Ratio</td><td>Score</td><td>Actions</td><td>Ratio</td></tr><tr><td>ar25</td><td>748</td><td>100.00</td><td>256</td><td>0.34×</td><td>100.00</td><td>260</td><td>0.35×</td></tr><tr><td>bp35</td><td>651</td><td>100.00</td><td>521</td><td>0.80×</td><td>100.00</td><td>534</td><td>0.82×</td></tr><tr><td>cd82</td><td>171</td><td>100.00</td><td>112</td><td>0.65×</td><td>100.00</td><td>100</td><td>0.58×</td></tr><tr><td>cn04</td><td>789</td><td>100.00</td><td>225</td><td>0.29×</td><td>100.00</td><td>200</td><td>0.25×</td></tr><tr><td>dc22</td><td>1,228</td><td>100.00</td><td>547</td><td>0.45×</td><td>100.00</td><td>560</td><td>0.46×</td></tr><tr><td>ft09</td><td>208</td><td>100.00</td><td>75</td><td>0.36×</td><td>100.00</td><td>77</td><td>0.37×</td></tr><tr><td>g50t</td><td>879</td><td>100.00</td><td>338</td><td>0.38×</td><td>100.00</td><td>486</td><td>0.55×</td></tr><tr><td>ka59</td><td>730</td><td>100.00</td><td>303</td><td>0.42×</td><td>100.00</td><td>396</td><td>0.54×</td></tr><tr><td>lf52</td><td>1,339</td><td>100.00</td><td>1,008</td><td>0.75×</td><td>100.00</td><td>936</td><td>0.70×</td></tr><tr><td>lp85</td><td>388</td><td>100.00</td><td>104</td><td>0.27×</td><td>100.00</td><td>97</td><td>0.25×</td></tr><tr><td>ls20</td><td>776</td><td>100.00</td><td>458</td><td>0.59×</td><td>75.03</td><td>1,135</td><td>1.46×</td></tr><tr><td>m0r0</td><td>1,107</td><td>100.00</td><td>219</td><td>0.20×</td><td>100.00</td><td>224</td><td>0.20×</td></tr><tr><td>r111</td><td>233</td><td>100.00</td><td>75</td><td>0.32×</td><td>100.00</td><td>93</td><td>0.40×</td></tr><tr><td>re86</td><td>1,255</td><td>100.00</td><td>628</td><td>0.50×</td><td>100.00</td><td>582</td><td>0.46×</td></tr><tr><td>s5i5</td><td>638</td><td>100.00</td><td>254</td><td>0.40×</td><td>100.00</td><td>293</td><td>0.46×</td></tr><tr><td>sb26</td><td>213</td><td>100.00</td><td>125</td><td>0.59×</td><td>100.00</td><td>124</td><td>0.58×</td></tr><tr><td>sc25</td><td>350</td><td>100.00</td><td>153</td><td>0.44×</td><td>100.00</td><td>228</td><td>0.65×</td></tr><tr><td>sk48</td><td>1,070</td><td>100.00</td><td>413</td><td>0.39×</td><td>100.00</td><td>605</td><td>0.57×</td></tr><tr><td>sp80</td><td>518</td><td>100.00</td><td>119</td><td>0.23×</td><td>100.00</td><td>184</td><td>0.36×</td></tr><tr><td>su15</td><td>361</td><td>100.00</td><td>99</td><td>0.27×</td><td>100.00</td><td>123</td><td>0.34×</td></tr><tr><td>tn36</td><td>317</td><td>100.00</td><td>143</td><td>0.45×</td><td>100.00</td><td>225</td><td>0.71×</td></tr><tr><td>tr87</td><td>414</td><td>100.00</td><td>140</td><td>0.34×</td><td>100.00</td><td>209</td><td>0.50×</td></tr><tr><td>tu93</td><td>462</td><td>100.00</td><td>193</td><td>0.42×</td><td>100.00</td><td>197</td><td>0.43×</td></tr><tr><td>vc33</td><td>447</td><td>100.00</td><td>182</td><td>0.41×</td><td>100.00</td><td>272</td><td>0.61×</td></tr><tr><td>wa30</td><td>1,843</td><td>100.00</td><td>612</td><td>0.33×</td><td>100.00</td><td>986</td><td>0.53×</td></tr><tr><td>Total (25 games)</td><td>17,135</td><td>100.00</td><td>7,302</td><td>0.43×</td><td>99.00</td><td>9,126</td><td>0.53×</td></tr></table>

t12←
the shaft opens

t13 the pink goal appears

![](images/31.jpg)  
Agent, GUIDE.md (turn 7) ← “BUBBLE RISES AUTOMATICALLY: after any action, player floats up until blocked by rock (black) or a green blob ... Click on a green blob pops/removes it. Click on water = no-op (wasted action).”

Figure 12: A full VISTA trajectory on an ARC-AGI-3 task (ID BP35), one frame per action (level 1). The player begins under upward gravity and can move left or right. Clicking a green block removes it, allowing the player to clear obstacles and navigate through otherwise blocked passages. The goal is to reach the pink object. Each frame shows the state after the labeled action; rings indicate clicks. Read left to right, top to bottom.

![](images/32.jpg)  
Agent, turn 73: “Confirmed—clicking an X spawns an orange block (toggle: click block → X, click X → block). That's the tool I need: build ceilings to stop fatal rises.”

Figure 13: A full VISTA trajectory on an ARC-AGI-3 task (ID BP35), one frame per action (level 3). Level 3 introduces an orange block that disappears when clicked and reappears when clicked again. The agent can remove it to pass through a blocked path, or restore it to prevent the player from rising into the deadly purple spikes.

![](images/33.jpg)  
Figure 14: Four VISTA trajectories beyond ARC-AGI-3 with GPT-5.6 Sol. The top row shows GameWorld games, and the bottom row shows BabyVision tasks. Top left: in Minecraft Clone, the agent inspects across space, magnifying the hotbar and ore vein to distinguish iron from stone. Top right: in Pac-Man, it inspects across time, revisiting the current and initial frames to view the full maze. Bottom left: in Connect the Lines, the agent magnifies two regions to trace a path that is difficult to follow at the supplied image resolution, then reads exact pixel values before answering. Bottom right: in Maze, it renders the board at $2 \times$ scale and then reads the wall grid as pixel values.