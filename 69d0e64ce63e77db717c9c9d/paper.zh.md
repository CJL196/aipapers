# 3D-VLA：一个三维视觉-语言-动作生成世界模型

Haoyu Zhen 1 2 Xiaowen Qiu 1 Peihao Chen 3 Jincheng Yang 2 Xin Yan 4 Yilun Du 5 Yining Hong 6 Chuang Gan 1 7 https://vis-www.cs.umass.edu/3dvla

# 摘要

近期的视觉-语言-行动（VLA）模型依赖于二维输入，缺乏与三维物理世界广泛领域的整合。此外，它们通过学习从感知到行动的直接映射来进行动作预测，忽视了世界的广泛动态及动作与动态之间的关系。相比之下，人类具备世界模型，能够描绘未来场景的想象，从而相应地规划行动。为此，我们提出了3D-VLA，通过引入一类新的具身基础模型，巧妙地将三维感知、推理和行动通过生成世界模型链接在一起。具体而言，3D-VLA建立在基于三维的大型语言模型（LLM）之上，并引入一组交互词元以与具身环境进行交互。此外，为了将生成能力注入模型，我们训练了一系列具身扩散模型，并将其与LLM对齐，以预测目标图像和点云。为了训练我们的3D-VLA，我们通过从现有机器人数据集中提取大量三维相关信息，策划了一个大规模的三维具身指令数据集。我们在保留数据集上的实验表明，3D-VLA显著提升了具身环境中的推理、多模态生成和规划能力，展示了其在现实应用中的潜力。

# 1. 引言

近年来，视觉-语言模型的激增（Liu等，2023；Alayrac等，2022；Li等，2023b）能够将图像作为输入并在二维空间中执行一系列推理任务，反映了人脑的多功能性。这类二维基础模型也为最近的具身基础模型奠定了基础，例如RT-2（Brohan等，2023）和PALM-E（Driess等，2023a），它们能够根据图像生成高层次的计划或低层次的动作。然而，它们忽视了人类置身于超越二维图像的更丰富的三维物理世界的事实——人类根据对环境的三维理解进行推理、规划和行动（Palmer，1975；Pylyshyn，2003；Marr，2010）。具有人类特征的智能具身体需要具备相同的三维理解能力。向前迈出一步，最近的研究（Huang等，2023b；Hong等，2024）开发了能够在三维环境中进行规划和行动的具身基础模型。然而，这些模型主要学习从感知到行动的直接映射，缺乏对世界动态及其与行动之间关系的更广泛理解。另一方面，人类拥有世界模型，可以基于三维内部表征模拟未来事件。通过描绘对未来状态的想象和预期，人类可以更好地规划朝向预期目标的行动。构建此类具有人类特征的三维世界模型存在不可避免的挑战。首先，现有的基础模型主要关注语言生成，无法想象超出语言范围的模态，也无法模拟未来状态以促进行动生成，这正是世界模型的一个关键方面。其次，现有的具身数据集主要包含二维图像或视频，缺乏用于三维空间中推理和规划的三维相关注释。

为此，我们提出了3D-VLA，通过引入一系列新的具身基础模型，在生成世界模型的支持下，无缝连接3D感知、推理和行动。具体而言，我们在一个3D大语言模型（Hong et al., 2023）的基础上构建3D-VLA，以赋予模型3D理解能力。由于具身任务无法仅通过语言生成来完成，且需要深入挖掘动态场景、操控物体以及与场景互动的动作，我们在LLM词汇中添加了特殊的交互词元（例如，场景、物体和动作词元）。这些添加的词元使我们的模型能够执行更广泛的具身任务，并支持交错的3D-文本数据。意识到具身基础模型在多模态生成能力上的不足，我们提出将目标生成能力注入3D-VLA。我们首先为RGBD到RGBD和点对点生成分别预训练了一组具身扩散模型。为了高效连接不同模态的扩散解码器与LLM嵌入空间，我们采用了一个投影器，以对齐3D-VLA中的多模态目标生成。它战略性地整合多模态信号，以指定生成的模态类型。

![](images/1.jpg)  
Figure 1. Examples from our 3D Embodied Instruction Tuning Dataset

构建这样一个生成性世界模型的另一个挑战在于数据的缺乏。目前使用的具身数据集（Padalkar et al., 2023；Brohan et al., 2022；Jang et al., 2022）主要由二维图像组成，缺乏与三维相关的信息。因此，我们策划了一个大规模的三维具身指令微调数据集。具体来说，我们首先收集了一个多样化的数据集，包含真实和合成的数据，涵盖了机器人操控和人类与物体的交互。对于缺乏深度数据的数据集，我们利用深度估计器添加必要的三维细节，并将其投影到三维点云中。此外，我们设计了一个流程，使用现成模型提取与三维相关的注释，并丰富语言描述。通过这种方式，我们收集了200万对三维-语言-动作数据对，涵盖了任务字幕生成、动作预测、定位、多模态目标生成等多种任务，如图1所示。总之，我们有以下贡献：•我们提出了3D-VLA，一种新的三维视觉-语言-动作具身基础模型家族，将三维感知、推理和动作与生成性世界模型统一起来。•我们创建了一个大规模的三维具身指令微调数据集，解决了现有具身数据集中缺乏与三维相关信息的问题。•我们添加了交互词元，以更好地与环境互动。我们进一步训练扩散模型，用于目标图像和点云生成。我们利用投影器高效对齐LLM输出特征和扩散模型。

![](images/2.jpg)

我们的3D-VLA可以执行一系列任务，包括目标生成（涉及图像、深度和点云）、基于目标的规划以及具体行动预测。在这些新颖的具身任务中，它的表现远超基线模型。在传统的基于语言的任务中，它的表现同样优于基线模型。

# 2. 相关工作

多模态语言模型 最近的多模态语言模型在视觉和语言理解等多个领域取得了显著进展（Li et al., 2022；2023b；Liu et al., 2023；Huang et al., 2023c；Peng et al., 2023；Zhu et al., 2023）、图像与文本交互理解（Alayrac et al., 2022）、图像与文本交互生成（Dong et al., 2023）。一些更加统一的模型能够以任意组合的文本、图像、视频和音频来感知输入和生成输出（Wu et al., 2023；Lu et al., 2023）。然而，这些模型都无法感知三维输入或根据三维输入输出动作。 视觉-语言-动作模型 之前的视觉-语言模型在处理动作输出时主要依赖于二维特征，因此缺乏三维空间理解的能力（Driess et al., 2023b；Brohan et al., 2022；2023）。相比之下，我们的模型以三维特征为指导，这些特征按照我们通用世界模型中的目标进行预测。我们首次利用三维特征如点云生成动作词元，显著提高了动作规划的准确性。此外，这一流程具备扩展至现实场景应用的潜力。 3D基础模型 我们的论文与将三维特征整合到多模态语言模型中的三维基础模型密切相关（Hong et al., 2023；Chen et al., 2023b；Qi et al., 2023；Xu et al., 2023；Huang et al., 2023a；Zhou et al., 2023；Guo et al., 2023；Li et al., 2024）。这些研究成功利用基础模型来理解三维特征。然而，它们主要集中于分析和推理当前可观察的三维场景状态，因此在预测超出即时感知的未来特征时存在局限。与之形成对比的是，我们不仅力求理解可感知场景，还能根据特定目标预测不可感知的多模态特征。这一能力使我们的模型能够进一步生成与三维世界交互的动作词元。

# 3. 3D沉浸式指令调优数据集

最近，得益于互联网亿级数据集，视觉语言模型（VLMs）在各种任务中表现出色。同样，以百万级数据集构成的视频-动作对为机器人控制的具身 VLMs奠定了基础。然而，它们大多没有提供深度或 3D 注释，且在机器人操作中需要精确控制，而这就 necessitate the 包含 3D 空间推理和交互。没有 3D 信息，机器人很难理解和执行需要 3D 空间推理的命令，例如“将最远的杯子放入中间抽屉”。为了解决这个问题，我们建立了一个大规模 3D 具身指令调优数据集，该数据集提供足够的 3D 相关信息以及成对的文本指令，以训练我们的模型。我们设计了一个管道，从现有的具身数据集中提取 3D-语言-动作对，获得点云、深度图、3D 边界框、机器人的 7D 动作和文本描述的注释。具体细节如下。

# 3.1. 数据集收集

我们的数据来自多个来源。在此我们提供一个概述，详细信息可在附录中找到：

机器人数据集：我们从 Open-X Embodiment Dataset (Padalkar et al., 2023) 中选择了 12 个数据集（Brohan et al., 2022; Jang et al., 2022; Walke et al., 2023; Lynch et al., 2023; Feng et al., 2023; Chen et al., 2023a; Dass et al., 2023; Mandlekar et al., 2019; Mees et al., 2023; Shah et al., 2023; Sawhney et al., 2021; Sermanet et al., 2023）。这些数据集包含高质量的图像和现实世界中的语言指令，但缺乏更深入的信息和 3D 注释。我们还选择了具有出色深度信息的数据集，例如 Dobb-E (Shafiullah et al., 2023) 和 RH20T (Fang et al., 2023)。此外，我们使用了从两个模拟环境中收集的数据集，分别是 RLBench (James et al., 2020) 和 CALVIN (Mees et al., 2022)。人类物体交互数据集：人类/手与物体的交互可以提供有助于机器人决策和模仿的示范。因此，我们利用了多个人类物体交互数据集，包括不包含深度信息的数据集，例如 Epic-Kitchens (Damen et al., 2018)，以及具有更好 3D 注释的数据集，例如 HOI4D (Liu et al., 2022)。

# 3.2. 视觉标注

深度和光流估计。鉴于超过95%的具象任务视频数据集未提供3D信息，我们在这些数据集的每一帧视频上应用ZoeDepth（Bhat等，2023）。此外，为了更好地利用视频数据，我们使用RAFT（Teed & Deng，2020）进行光流估计。光流有助于细化我们生成的数据。因此，对于相机位姿不变的视频片段，我们使用光流来估计哪些像素是未移动的背景。我们对同一视频不同帧的这些背景深度图进行对齐，通过乘以系数来确保深度的一致性。在获取深度图后，我们可以直接利用相机内参和位姿将RGB-D图像提升为3D点云。生成3D注释。我们旨在生成几种与3D相关的注释：物体的3D边界框、目标图像、深度或点云作为想象结果，以及机器人在3D空间中的动作。我们首先提取场景中物体的3D边界框。这些信息可以促进3D模型捕捉能力的发展。

3D 信息并关注被操作的物体以实现更好的决策。作为来源的具身数据集提供文本指令，描述机器人执行的命令。我们使用 spaCy（Honnibal & Montani，2017）对指令进行解析，以获取所有名词短语，包括被操作的物体。我们利用一个预训练的基础模型（例如，Grounded-SAM（Ren et al.，2024））来获取每个物体的 2D 面具。这些 2D 面具在升维到 3D 后，与点云的部分对应，使我们能够获取空间中所有物体的 3D 边界框。在选择面具时，被操作的物体根据显著光流区域中的最高置信值进行选择。由于我们重建了深度和点云，因此可以在未来帧中使用图像、深度和点云作为真实目标。对于动作，我们使用来自提供数据集的 7 自由度动作。

# 3.3. 语言注释

受（Li et al., 2023a；Peng et al., 2023）的启发，我们提出生成密集语言注释，包含代币（例如，<image></image>; $< p { \tt c d } > < / \tt p c d >）以涵盖之前生成的3D注释（边界框、目标图像/深度/点云、动作），如图2中的提示所示。我们使用预定义的语言模板和代币将这些3D注释构造成提示和答案。根据（Hong et al., 2023），我们使用基于ChatGPT的提示来多样化提示内容。具体而言，我们向ChatGPT提供指令，以及我们的标注对象和边界框。我们还提供2-3个少量人类编写的示例，以指导GPT生成所需类型的数据。ChatGPT被要求总结信息，并将模板生成的提示改写为更具多样性的形式。对于没有预定义模板的任务，ChatGPT还被要求自行生成这些任务的提示和答案，作为语言输入和输出。我们在附录中展示了生成所有类型数据的详细模板和提示。

# 4. 方法

# 4.1. 概述

在本节中，我们介绍了3D-VLA，一种用于在具身环境中进行3D推理、目标生成和决策的世界模型。如图2所示，我们首先在3D-LLM（Hong et al., 2023）的基础上构建我们的主干网络，并通过添加一系列交互词元进一步增强模型与3D世界的交互能力。接下来，我们通过首先预训练具身扩散模型并使用投影器对齐LLM和扩散模型，将目标生成能力注入到3D-VLA中。

# 4.2. 3D-VLA

# 4.2.1. 主干网络

在第一阶段，我们遵循3D-LLM（Hong et al., 2023）的方法论开发3D-VLA基础模型。由于我们收集的数据集未达到从头开始训练多模态LLM所需的十亿级规模，我们借鉴3D-LLM的方法，通过利用多视角特征生成3D场景特征。这使得视觉特征可以无缝地集成到一个预训练的VLM中，而无需进行适配。同时，3D-LLM的训练数据集主要由物体（Deitke et al., 2022）和室内场景（Dai et al., 2017；Ramakrishnan et al., 2021）构成，这与我们的具身设置并不直接对应。因此，我们选择不加载3D-LLM的预训练模型。相反，我们使用BLIP2-Flan' $\Gamma 5 _ { \mathrm { X L } }$（Li et al., 2023b）作为我们的预训练模型。在训练过程中，我们解冻了词元的输入和输出嵌入以及Q-Former的权重。

# 4.2.2. 交互词元

为了增强模型对3D场景的理解并促进在这些环境中的交互，我们引入了一组新的交互词元。首先，我们引入了对象词元 $< \mathrm { o b j } > < / \mathrm { o b j } >$，它们将解析句子中的对象名词括起来（例如，<obj> 一块巧克力 $< / \mathrm { o b j } >$ [位置词元] 在桌子上），以便模型能够更好地捕捉到被操控或提及的对象。其次，为了更好地通过语言表示空间信息，我们设计了一组位置词元 $< \mathrm { 1 0 c 0 } - 2 5 5 >$，用于对被提及的对象进行定位，这些位置通过六个词元表示为AABB形式的3D边界框。第三，为了更好地利用我们的框架编码动态信息，我们引入了 <scene> </scene> 词元，以括住静态场景的嵌入。通过对场景词元的组合，3D-VLA能够理解动态场景并管理交错的3D场景和文本输入。我们进一步通过扩展一组专门的词元来增强架构，这些词元表示机器人的动作。机器人的动作具有7个自由度，通过离散词元如 $< \mathsf { a } \mathsf { l o c } 0 - 2 5 5 >$，<arot $0 - 2 5 5 >$ 和 <gripper $0 / 1 >$ 来表示机械臂的预期绝对位置、旋转和夹爪开合。 这些动作通过词元 <ACT_SEP> 进行分隔。

# 4.3. 将目标生成能力注入3D-VLA

在本节中，我们将介绍我们的3D-VLA如何根据图像、深度和点云进行目标生成。

人类预先想象场景的最终状态，以便于动作预测或决策，这是构建世界模型的关键方面。此外，在初步实验中，我们还发现提供真实标注的最终状态可以增强模型的推理和规划能力。然而，训练一个多模态大语言模型以生成图像、深度和点云并不是一件简单的事情。首先，最先进的视频扩散模型并未针对具身设置进行调整。例如，当请求Runway（Esser等，2023）根据指令“打开抽屉”生成未来帧时，整个场景在视角变化、意外物体变形、奇怪的纹理替换以及布局扭曲等方面都会发生很大程度的改变。同样，使用DreamLLM（Dong等，2023）的方法直接冻结在互联网数据上训练的稳定扩散，可能导致输出崩溃。其次，如何将各种模态的扩散模型整合到一个基础模型中仍然是一项挑战。因此，我们提出将生成图像、深度和点云的能力注入到3D-VLA中。我们首先针对图像、深度和点云等不同模态预训练具身扩散模型，然后通过对齐阶段将这些扩散模型的解码器对齐到3D-VLA的嵌入空间。

# 4.3.1. 用于目标生成的预训练具身扩散模型

为了应对当前扩散模型在具身环境中的目标生成限制，我们训练了RGB-D到RGB-D和点云到点云的扩散模型。我们利用精心策划的3D-语言视频数据来训练一个条件扩散模型，该模型根据指令编辑初始状态模态，以生成相应的最终状态模态。以下是这些模型的具体训练细节：对于RGB-D到RGB-D的生成，我们采用Stable Diffusion V1.4（Rombach等，2022）作为预训练模型，因为在预训练的变分自编码器（VAE）（Kingma & Welling，2013）的潜在空间中，潜在扩散在图像生成的效率和质量方面表现出色。我们将RGB潜在和深度潜在作为图像条件进行连接。同样，对于点对点生成，我们使用Point-E（Nichol等，2022）作为预训练模型，并增加一个点云条件输入。

# 4.3.2. LLM 和目标生成的桥接

在对扩散模型进行预训练后，我们配备了各种解码器，能够通过条件化其模态的潜在空间生成目标。如何将预训练的解码器无缝地整合到大语言模型（LLM）中，以便3D-VLA能够根据输入指令生成与任何预训练模态相关的目标仍然面临挑战。为了解决LLM与不同模态扩散模型之间的差距，我们在3D-VLA中开发了对齐阶段。我们首先引入额外的特殊标记，例如<image> </image>和$< _ { \mathrm { p c d } } > ~ < / _ { \mathrm { p c d } } >$。这些标记被精心设计用来通知解码器应输出何种模态内容。在封闭标记之间，我们监督LLM生成指令，供机器人执行，这些指令可能包括物体标记和位置标记，例如<image> 拿起 <obj> 苹果 ${ < } / { \circ } \mathrm { { b } } { \mathrm { { j } } } { > }$ [loc tokens] </image>。基于此，我们可以应用基于变换器的投影器，该投影器能够将解码器特征和大语言模型（LLM）的嵌入映射到DM框架的空间。这在增强模型理解和生成多模态数据的能力方面至关重要，建立了高层语言理解与多模态目标生成之间的连接。为了使3D-VLA的训练更加高效，避免灾难性遗忘，我们利用LoRA（Hu等，2021）对不同的扩散模型进行了微调。同时，我们仅训练新引入的特殊标记嵌入、相应的嵌入输出线性层和整个投影器。我们最小化LLM和DM的去噪损失。

<table><tr><td>Tasks</td><td>Models</td><td>BLEU-1</td><td>BLEU-2</td><td>BLEU-3</td><td>BLEU-4</td><td>METEOR</td><td>ROUGH-L</td><td>EM@1</td></tr><tr><td rowspan="6">Embodied QA</td><td>3D-LLM*</td><td>1.05</td><td>0.38</td><td>0.15</td><td>0.02</td><td>12.96</td><td>0.91</td><td>0.00</td></tr><tr><td>BLIP2 OPT2.7B*</td><td>7.39</td><td>3.17</td><td>0.03</td><td>0.02</td><td>3.87</td><td>7.40</td><td>3.03</td></tr><tr><td>BLIP2 FlanT5xL*</td><td>22.84</td><td>16.17</td><td>12.50</td><td>10.11</td><td>11.41</td><td>32.01</td><td>10.31</td></tr><tr><td>OpenFlaming04B*</td><td>9.50</td><td>6.51</td><td>5.14</td><td>4.29</td><td>6.84</td><td>10.40</td><td>1.21</td></tr><tr><td>LLaVA7B*</td><td>11.66</td><td>8.06</td><td>6.01</td><td>4.58</td><td>12.59</td><td>14.17</td><td>5.67</td></tr><tr><td>BLIP2 FlanT5xL</td><td>37.31</td><td>27.20</td><td>20.32</td><td>15.48</td><td>17.80</td><td>38.92</td><td>15.35</td></tr><tr><td rowspan="6">Task Caption</td><td>3D-VLA</td><td>48.34</td><td>38.55</td><td>31.72</td><td>26.80</td><td>23.72</td><td>49.33</td><td>24.53</td></tr><tr><td>3D-LLM*</td><td>0.78</td><td>0.16</td><td>0.07</td><td>0.05</td><td>0.57</td><td>1.33</td><td>0.00</td></tr><tr><td>BLIP2 FlanT5xL* *</td><td>8.50</td><td>2.07</td><td>0.35</td><td>0.00</td><td>3.40</td><td>8.45</td><td>0.00</td></tr><tr><td>OpenFlaming04B*</td><td>7.61</td><td>1.64</td><td>0.37</td><td>0.00</td><td>4.74</td><td>9.36</td><td>0.00</td></tr><tr><td>LLaVA7B*</td><td>2.63</td><td>0.69</td><td>0.16</td><td>0.00</td><td>2.63</td><td>4.65</td><td>0.00</td></tr><tr><td>BLIP2 FlanT5xL 3D-VLA</td><td>22.05</td><td>11.40 45.88</td><td>5.72</td><td>3.16</td><td>8.72</td><td>26.12</td><td>7.75</td></tr><tr><td rowspan="2">What-if QA</td><td>BLIP2 FlanT5xL</td><td>55.69 28.23</td><td>11.47</td><td>39.39 4.49</td><td>34.88 0.06</td><td>27.57</td><td>62.01</td><td>29.34</td></tr><tr><td>3D-VLA</td><td>53.09</td><td>40.94</td><td>34.34</td><td></td><td>8.27</td><td>28.41</td><td>5.85</td></tr><tr><td rowspan="3">Dense Caption</td><td>3D-LLM*</td><td>0.52</td><td>0.22</td><td>0.16</td><td>29.38</td><td>26.83</td><td>52.82</td><td>14.7</td></tr><tr><td>BLIP2 FlanT5xL</td><td>36.17</td><td>24.72</td><td>18.06</td><td>0.13 13.96</td><td>0.34 17.83</td><td>0.64 40.56</td><td>0.00</td></tr><tr><td>3D-VLA</td><td>51.90</td><td>42.83</td><td>38.11</td><td>34.62</td><td>25.25</td><td>55.91</td><td>13.10 39.49</td></tr></table>

# 5. 实验

3D-VLA 是一种多功能的三维生成世界模型，能够在三维世界中进行推理和定位，想象多模态目标内容，并生成机器人操作的动作。在本节中，我们从三个方面评估 3D-VLA：三维推理与定位、多模态目标生成，以及具身行动规划。

# 5.1. 三维推理与定位

任务。我们的主要关注点是涉及机器人场景，这些场景具有更大的动态性和更高的交互程度，要求更强的推理和定位能力。我们在3D具身指令调优数据集上构建了多个任务，以学习这些能力在机器人领域的应用。这些任务包括：1) 在RoboVQA数据集上的具身问答（Sermanet等，2023）；2) 在11个Open-X数据集上的任务描述，其中我们输入初始场景和最终场景，并要求智能体推理发生了什么；3) 在RT-1数据集上的假设问答（Brohan等，2022），智能体被问及如果执行某些特定动作（由动作词元表示）会发生什么；4) 在11个Open-X数据集上的密集描述，智能体需要描述由3D边界框指定的内容；5) 在11个Open-X数据集上的定位，智能体需定位在机器人操作指令中提到的物体。我们使用保留数据集对3D-VLA在这些任务上的表现进行评估。

Table 1. Evaluation on reasoning ability using held-in data. $^ *$ denotes zero-shot transfer results without training on our pre-train datasets   

<table><tr><td>Methods</td><td>IoU</td><td>Acc@25</td><td>Acc@50</td></tr><tr><td>Kosmos-2 (w/ GT Depth)</td><td>10.92</td><td>12.73</td><td>3.85</td></tr><tr><td>CoVLM (w/ GT Depth)</td><td>19.81</td><td>25.39</td><td>16.61</td></tr><tr><td>3D-VLA</td><td>29.33</td><td>42.26</td><td>27.09</td></tr></table>

Table 2. Localization results on held-in robotics datasets.

基线。我们将3D-VLA与3D-LLM（Hong等，2023）和2D视觉语言模型进行比较，包括BLIP2（Li等，2023b）、OpenFlamingo（Alayrac等，2022）和LLaVA（Liu等，2023）。我们以两种方式实现这些基线：1) 零样本迁移，在这些新任务上测试发布的训练模型；2) 夹持评估，在二维图像-动作-语言对（即，从Open中选出的11个数据集）上训练发布的模型。

Table 3. RGB image goal generation results. $^ *$ denotes the model is trained on our pretrained dataset.   

<table><tr><td>Method</td><td>PSNR ↑</td><td>CLIP Sim ↑</td><td>SSIM↑</td><td>FID ↓</td></tr><tr><td>Instruct-P2P</td><td>14.41</td><td>0.909</td><td>0.389</td><td>0.309</td></tr><tr><td>SuSIE</td><td>15.20</td><td>0.898</td><td>0.549</td><td>0.182</td></tr><tr><td>NeXT-GPT</td><td>8.86</td><td>0.199</td><td>0.153</td><td>0.432</td></tr><tr><td>Instruct-P2P*</td><td>16.67</td><td>0.941</td><td>0.628</td><td>0.178</td></tr><tr><td>3D-VLA w/o Pred BBox</td><td>17.02</td><td>0.919</td><td>0.632</td><td>0.173</td></tr><tr><td>3D-VLA</td><td>17.21</td><td>0.920</td><td>0.636</td><td>0.177</td></tr></table>

<table><tr><td>Models</td><td>P-FID ↓</td><td>Chamfer-L1 ↓</td></tr><tr><td>Point-E*</td><td>5.241</td><td>0.159</td></tr><tr><td>3D-VLA w/o Pred BBox</td><td>4.914</td><td>0.143</td></tr><tr><td>3D-VLA</td><td>4.796</td><td>0.139</td></tr></table>

Table 4. Point Cloud goal generation results. $^ *$ denotes the model is trained on our pretrained dataset.

X 和 RoboVQA 数据集). 对于定位任务，我们将其与2D 定位的多模态大模型进行比较，即 Kosmos-2 (Peng et al., 2023) 和 CoVLM (Li et al., 2023a)。具体来说，我们使用这些模型以零样本的方式检测2D边界框，然后通过深度投影将其转换为3D边界框。结果分析。在表1中，3D-VLA 在语言推理任务上优于所有2D VLM 方法。我们将这一结果归因于3D信息的利用，这为推理提供了更准确的空间信息。此外，由于我们的数据集中包含大量3D定位标注，3D-VLA 学会定位相关物体，这帮助模型更专注于关键物体进行推理。此外，我们发现3D-LLM在这些机器人推理任务上的表现不佳，这表明收集和在与机器人相关的3D数据集上进行训练的必要性。在表2中，3D-VLA 在定位性能上显著优于2D基线方法。该发现是我们标注过程有效性的有力证据，提供了大量3D标注，从而促进了我们模型中稳健的3D定位能力的获取。

# 5.2. 多模态目标生成

任务。我们在Open-X测试集上定量评估3D-VLA的RGB目标和点云目标生成能力。我们随机从Open-X测试集中抽取4000个实验，这些实验在训练过程中未被3D-VLA见过。基线。对于图像生成，我们将3D-VLA与三种类型的图像生成方法进行比较：1）图像编辑方法Instruct-P2P（Brooks等，2023）；2）目标图像/视频生成方法SuSIE（Black等，2023）；3）具备图像生成能力的LLM NeXT-GPT（Wu等，2023）。对于点云生成，我们与文本到3D扩散模型Point-E（Nichol等，2022）进行了比较。

定性结果。图像目标生成结果显示在表3中。与现有的直接将零-shot 转移到机器人领域的方法（表3中的第1、2、3行）相比，3D-VLA在大多数指标上取得了令人期待的性能。这凸显了使用专门为机器人应用设计的数据集进行世界模型训练的重要性。即使在与同样使用我们采用的机器人数据集训练的 Instruct- $\mathbf { \nabla } \cdot \mathbf { P } 2 \mathbf { P } ^ { * }$ 的直接比较中（表中第4行），3D-VLA也始终表现优于其。这进一步强调了将大型语言模型集成到3D-VLA中，能够更全面和深入地理解机器人操作指令，从而提高目标图像生成的性能。此外，当我们从输入提示中去除预测的边界框（第5行）时，我们观察到性能略有下降。这个观察结果确认了使用这些中间预测边界框的有效性，因为它们帮助模型理解整体场景，使模型能够将更多注意力分配到给定指令中提到的具体对象上，最终增强其想象最终目标图像的能力。点云生成结果呈现在表4中。使用中间预测边界框的3D-VLA表现最佳。这个结果进一步强化了在理解指令和场景中，整合大型语言模型和精确物体定位的重要性。定量结果。在图3的第一行中，我们可视化了在RT-1（Brohan et al., 2022）和Jaco Play（Dass et al., 2023）数据集测试集上生成的RGB-D目标图像。这些样本在训练过程中未曾见过。给定初始场景和指令，3D-VLA模型始终展示了保持背景元素不变的能力，同时准确识别目标互动对象，并根据提供的指令正确修改这些识别对象的状态。生成的RGB-D目标图像在视觉外观和语义内容上与真实目标紧密对齐。除了我们的控制实验设置外，我们还将测试扩展到从互联网或日常生活中捕获的场景。在这些多样且不受控的环境中，我们的3D-VLA模型始终表现出其有效性和稳健性。

# 5.3. 具身行动规划

任务 我们在两个基准上评估3D-VLA在机器人手臂动作预测方面的能力，即RL-Bench（James等，2020）和CALVIN（Mees等，2022）。我们从RLBench中选择三个任务进行评估。此外，我们还选择了pick-up-cup任务中的var1作为未见任务，以测试模型的泛化能力。对于CALVIN，我们在长时间跨度的多任务语言控制设置下评估我们的模型，其中智能体需要顺序执行5个任务。我们在场景A、B、C、D上训练智能体，并在场景D上进行测试。

![](images/3.jpg)  
while the second row is the unseen environments gathered from the Internet or daily life.

Table 5. Evaluation of action planning on RLBench dataset.   

<table><tr><td></td><td>Put Knife</td><td>Take Umbrella</td><td>Pick up Cup</td><td>Pick up Cup (unseen)</td></tr><tr><td>LanCon-Learn</td><td>28.8</td><td>45.6</td><td>23.2</td><td>-</td></tr><tr><td>LanCon-Learn w/ His.</td><td>32.2</td><td>50.8</td><td>44.2</td><td>-</td></tr><tr><td>3D-VLA</td><td>68</td><td>52</td><td>40</td><td>24</td></tr></table>

基准对比。对于 RLBench，我们将我们的模型 3D-VLA 与 LanCon-Learn（Silva 等，2021）进行比较，后者是一种多任务方法，可以基于条件指令输入预测动作。对于 CALVIN，我们与 MCIL（Lynch & Sermanet，2020）进行比较，后者是一种条件序列到序列变分自编码器。

Table 6. Evaluation of action planning on CALVIN dataset.   

<table><tr><td rowspan="2"></td><td colspan="5">Tasks completed in a row</td></tr><tr><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td></tr><tr><td>MCIL</td><td>28.2</td><td>2.5</td><td>0.3</td><td>0</td><td>0</td></tr><tr><td>3D-VLA</td><td>44.7</td><td>16.3</td><td>8.1</td><td>1.6</td><td>0</td></tr></table>

结果分析。如表5所示，3D-VLA在RLBench动作预测的大多数任务中超越或匹配了基线性能，展现了其规划能力。值得注意的是，基线方法使用了历史观测、物体状态和当前状态信息，而我们仅通过开环控制执行。此外，我们在拾取杯子任务中的泛化能力得到了验证。在表6中，3D-VLA在CALVIN任务中也取得了可喜的结果。我们将其优越性归因于定位感兴趣物体和想象目标状态的能力，这为推断动作提供了丰富的信息。

# 6. 结论

在本文中，我们介绍了3D-VLA，一种能够在具身环境中推理、理解、生成和规划的生成世界模型。我们设计了一种新颖的数据生成管道，以构建一个包含200万个3D-语言行为数据对的数据集来训练我们的模型。这些数据使其能够执行多种任务，例如任务描述、定位、目标图像/点云生成、动作预测等。我们的模型使用3D-LLM作为主干网络，并引入交互词元以与环境进行交互。我们为具身人工智能训练了一个图像到图像和点到点的扩散模型。它们通过一个投影器与LLM进一步对齐，以增强LLM的多模态生成能力。实验进一步表明，我们的3D-VLA在具身任务中比2D基线具有更强的能力。

# 影响声明

本文介绍了旨在推动机器人操作领域机器学习边界的研究。由于机器人在物理世界中操作，当机器人系统未进行适当配置时，可能会与物体和人类发生碰撞。为了解决这一问题，我们的方法是首先在模拟器环境中进行初步训练，随后在人工监督下进行真实世界的部署，以尽量减少任何不良影响。

# References

Alayrac, J.-B., Donahue, J., Luc, P., Miech, A., Barr, I., Hasson, Y., Lenc, K., Mensch, A., Millican, K., Reynolds, M., et al. Flamingo: a visual language model for few-shot learning. Advances in Neural Information Processing Systems, 35:2371623736, 2022.

Bhat, S. F., Birkl, R., Wofk, D., Wonka, P., and Müller, M. Zoedepth: Zero-shot transfer by combining relative and metric depth. arXiv preprint arXiv:2302.12288, 2023.

Black, K., Nakamoto, M., Atreya, P., Walke, H., Finn, C., Kumar, A., and Levine, S. Zero-shot robotic manipulation with pretrained image-editing diffusion models, 2023.

Brohan, A., Brown, N., Carbajal, J., Chebotar, Y., Dabis, J. Finn, C., Gopalakrishnan, K., Hausman, K., Herzog, A., Hsu, J., et al. Rt-1: Robotics transformer for real-world control at scale. arXiv preprint arXiv:2212.06817, 2022.

Brohan, A., Brown, N., Carbajal, J., Chebotar, Y., Chen, X., Choromanski, K., Ding, T., Driess, D., Dubey, A. Finn, C., et al. Rt-2: Vision-language-action models transfer web knowledge to robotic control. arXiv preprint arXiv:2307.15818, 2023.

Brooks, T., Holynski, A., and Efros, A. A. Instructpix2pix: Learning to follow image editing instructions, 2023.

Chen, L., Bahl, S., and Pathak, D. Playfusion: Skill acquisition via diffusion from language-annotated play. In Conference on Robot Learning, pp. 20122029. PMLR, 2023a.

Chen, S., Chen, X., Zhang, C., Li, M., Yu, G., Fei, H., Zhu, H., Fan, J., and Chen, T. Ll3da: Visual interactive instruction tuning for omni-3d understanding, reasoning, and planning, 2023b.

Dai, A., Chang, A. X., Savva, M., Halber, M., Funkhouser, T., and NieBner, M. Scannet: Richly-annotated 3d reconstructions of indoor scenes, 2017.

Damen, D., Doughty, H., Farinella, G. M., Fidler, S., Furnari, A., Kazakos, E., Moltisanti, D., Munro, J., Perrett, T., Price, W., et al. Scaling egocentric vision: The epic-kitchens dataset. In Proceedings of the European conference on computer vision (ECCV), pp. 720736, 2018.

Dass, S., Yapeter, J., Zhang, J., Zhang, J., Pertsch, K., Nikolaidis, S., and Lim, J. J. Clvr jaco play dataset, 2023. URL https://github.com/ clvrai/clvr_jaco_play_dataset.

Deitke, M., Schwenk, D., Salvador, J., Weihs, L., Michel, O., VanderBilt, E., Schmidt, L., Ehsani, K., Kembhavi, A., and Farhadi, A. Objaverse: A universe of annotated 3d objects, 2022.

Dong, R., Han, C., Peng, Y., Qi, Z., Ge, Z., Yang, J., Zhao, L., Sun, J., Zhou, H., Wei, H., Kong, X., Zhang, X., Ma, K., and Yi, L. Dreamllm: Synergistic multimodal comprehension and creation. arXiv preprint arXiv:2309.11499, 2023.

Driess, D., Xia, F., Sajjadi, M. S., Lynch, C., Chowdhery, A., Ichter, B., Wahid, A., Tompson, J., Vuong, Q., Yu, T., et al. Palm-e: An embodied multimodal language model. arXiv preprint arXiv:2303.03378, 2023a.

Driess, D., Xia, F., Sajjadi, M. S. M., Lynch, C., Chowdhery, A., Ichter, B., Wahid, A., Tompson, J., Vuong, Q., Yu, T., Huang, W., Chebotar, Y., Sermanet, P., Duckworth, D., Levine, S., Vanhoucke, V., Hausman, K., Toussaint, M., Greff, K., Zeng, A., Mordatch, I., and Florence, P. Palm-e: An embodied multimodal language model, 2023b.

Esser, P., Chiu, J., Atighehchian, P., Granskog, J., and Germanidis, A. Structure and content-guided video synthesis with diffusion models, 2023.

Fang, H.-S., Fang, H., Tang, Z., Liu, J., Wang, J., Zhu, H., and Lu, C. Rh20t: A robotic dataset for learning diverse skills in one-shot. arXiv preprint arXiv:2307.00595, 2023.

Feng, Y., Hansen, N., Xiong, Z., Rajagopalan, C., and Wang, X. Finetuning offline world models in the real world. arXiv preprint arXiv:2310.16029, 2023.

Guo, Z., Zhang, R., Zhu, X., Tang, Y., Ma, X., Han, J., Chen, K., Gao, P., Li, X., Li, H., and Heng, P.-A. Point-bind & point-llm: Aligning point cloud with multi-modality for 3d understanding, generation, and instruction following, 2023.

Hong, Y., Zhen, H., Chen, P., Zheng, S., Du, Y., Chen, Z., and Gan, C. 3d-llm: Injecting the 3d world into large language models. arXiv preprint arXiv:2307.12981, 2023.

Hong, Y., Zheng, Z., Chen, P., Wang, Y., Li, J., and Gan, C. Multiply: A multisensory object-centric embodied large language model in 3d world. arXiv preprint arXiv:2401.08577, 2024.

Honnibal, M. and Montani, I. spaCy 2: Natural language understanding with Bloom embeddings, convolutional neural networks and incremental parsing. To appear, 2017.

Hu, E. J., Shen, Y., Wallis, P. Allen-Zhu, Z. Li, Y. Wang, S., Wang, L., and Chen, W. Lora: Low-rank adaptation of large language models. arXiv preprint arXiv:2106.09685, 2021.

Huang, H., Wang, Z., Huang, R., Liu, L., Cheng, X., Zhao, Y., Jin, T., and Zhao, Z. Chat-3d v2: Bridging 3d scene and large language models with object identifiers, 2023a.

Huang, J., Yong, S., Ma, X., Linghu, X., Li, P., Wang, Y., Li, Q., Zhu, S.-C., Jia, B., and Huang, S. An embodied generalist agent in 3d world. arXiv preprint arXiv:2311.12871, 2023b.

Huang, S., Dong, L., Wang, W., Hao, Y., Singhal, S., Ma, S., Lv, T., Cui, L., Mohammed, O. K., Liu, Q., et al. Language is not all you need: Aligning perception with language models. arXiv preprint arXiv:2302.14045, 2023c.

James, S., Ma, Z., Arrojo, D. R., and Davison, A. J. Rlbench: The robot learning benchmark & learning environment. IEEE Robotics and Automation Letters, 5(2):30193026, 2020.

Jang, E., Irpan, A., Khansari, M., Kappler, D., Ebert, F., Lynch, C., Levine, S., and Finn, C. Bc-z: Zero-shot task generalization with robotic imitation learning. In Conference on Robot Learning, pp. 9911002. PMLR, 2022.

Kingma, D. P. and Welling, M. Auto-encoding variational bayes. arXiv preprint arXiv:1312.6114, 2013.

Li, J., Li, D., Xiong, C., and Hoi, S. Blip: Bootstrapping language-image pre-training for unified vision-language understanding and generation. In International Conference on Machine Learning, pp. 1288812900. PMLR, 2022.

Li, J., Chen, D., Hong, Y., Chen, Z., Chen, P., Shen, Y. and Gan, C. Covlm: Composing visual entities and relationships in large language models via communicative decoding. arXiv preprint arXiv:2311.03354, 2023a.

Li, J., Li, D., Savarese, S., and Hoi, S. Blip-2: Bootstrapping language-image pre-training with frozen image encoders and large language models. arXiv preprint arXiv:2301.12597, 2023b.

Li, Z., Zhang, C., Wang, X., Ren, R., Xu, Y., Ma, R., and Liu, X. 3dmit: 3d multi-modal instruction tuning for scene understanding, 2024.

Liu, H., Li, C., Wu, Q., and Lee, Y. J. Visual instruction tuning. arXiv preprint arXiv:2304.08485, 2023.

Liu, Y., Liu, Y., Jiang, C., Lyu, K., Wan, W. Shen, H., Liang, B., Fu, Z., Wang, H., and Yi, L. Hoi4d: A 4d egocentric dataset for category-level human-object interaction. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 2101321022, 2022.

Lu, J., Clark, C., Zellers, R., Mottaghi, R., and Kembhavi, A. UNIFIED-IO: A unified model for vision, language, and multi-modal tasks. In The Eleventh International Conference on Learning Representations, 2023. URL ht tps : //openreview.net/forum?id $\underline { { \underline { { \mathbf { \Pi } } } } } =$ E01k9048soZ.

Lynch, C. and Sermanet, P. Language conditioned imitation learning over unstructured data. arXiv preprint arXiv:2005.07648, 2020.

Lynch, C., Wahid, A., Tompson, J., Ding, T., Betker, J., Baruch, R., Armstrong, T., and Florence, P. Interactive language: Talking to robots in real time. IEEE Robotics and Automation Letters, 2023.

Mandlekar, A., Booher, J., Spero, M., Tung, A., Gupta, A., Zhu, Y., Garg, A., Savarese, S., and Fei-Fei, L. Scaling robot supervision to hundreds of hours with roboturk: Robotic manipulation dataset through human reasoning and dexterity. In 2019 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), pp. 1048 1055. IEEE, 2019.

Marr, D. Vision: A Computational Investigation into the Human Representation and Processing of Visual Information. The MIT Press, 07 2010. ISBN

9780262514620. doi: 10.7551/mitpress/9780262514620. 001.0001. URL https://doi.org/10.7551/ mitpress/9780262514620.001.0001.

Mees, O., Hermann, L., Rosete-Beas, E., and Burgard, W. Calvin: A benchmark for language-conditioned policy learning for long-horizon robot manipulation tasks. IEEE Robotics and Automation Letters (RA-L), 7(3):73277334, 2022.

Mees, O., Borja-Diaz, J., and Burgard, W. Grounding language with visual affordances over unstructured data. In Proceedings of the IEEE International Conference on Robotics and Automation (ICRA), London, UK, 2023.

Nichol, A., Jun, H., Dhariwal, P., Mishkin, P., and Chen, M. Point-e: A system for generating 3d point clouds from complex prompts. arXiv preprint arXiv:2212.08751, 2022.

Padalkar, A., Pooley, A., Jain, A., Bewley, A., Herzog, A. Irpan, A., Khazatsky, A., Rai, A., Singh, A., Brohan, A., et al. Open x-embodiment: Robotic learning datasets and rt-x models. arXiv preprint arXiv:2310.08864, 2023.

Palmer, S. The effects of contextual scenes on the identification of objects. Memory & Cognition, 3:519526, 01 1975.

Peng, Z., Wang, W., Dong, L., Hao, Y., Huang, S., Ma, S., and Wei, F. Kosmos-2: Grounding multimodal large language models to the world. arXiv preprint arXiv:2306.14824, 2023.

Pylyshyn, Z. Seeing and Visualizing: It's Not What You Think. 01 2003. ISBN 9780262316316. doi: 10.7551/ mitpress/6137.001.0001.

Qi, Z., Fang, Y., Sun, Z., Wu, X., Wu, T., Wang, J., Lin, D., and Zhao, H. Gpt4point: A unified framework for point-language understanding and generation, 2023.

Ramakrishnan, S. K., Gokaslan, A., Wijmans, E., Maksymets, O., Clegg, A., Turner, J., Undersander, E., Galuba, W., Westbury, A., Chang, A. X., Savva, M., Zhao, Y., and Batra, D. Habitat-matterport 3d dataset (hm3d): 1000 large-scale 3d environments for embodied ai, 2021.

Ren, T., Liu, S., Zeng, A., Lin, J., Li, K., Cao, H., Chen, J. Huang, X., Chen, Y., Yan, F., Zeng, Z., Zhang, H., Li, F., Yang, J., Li, H., Jiang, Q., and Zhang, L. Grounded sam: Assembling open-world models for diverse visual tasks, 2024.

Rombach, R., Blattmann, A., Lorenz, D., Esser, P., and Ommer, B. High-resolution image synthesis with latent diffusion models. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pp. 1068410695, 2022.

Sawhney, A., Lee, S., Zhang, K., Veloso, M., and Kroemer, O. Playing with food: Learning food item representations through interactive exploration. In Experimental Robotics: The 17th International Symposium, pp. 309 322. Springer, 2021.

Sermanet, P., Ding, T., Zhao, J., Xia, F., Dwibedi, D., Gopalakrishnan, K., Chan, C., Dulac-Arnold, G., Maddineni, S., Joshi, N. J., Florence, P., Han, W., Baruch, R., Lu, Y., Mirchandani, S., Xu, P., Sanketi, P., Hausman, K., Shafran, I., Ichter, B., and Cao, Y. Robovqa: Multimodal long-horizon reasoning for robotics. In arXiv preprint arXiv:2311.00899, 2023.

Shafullah, N. M. M., Rai, A., Etukuru, H., Liu, Y., Misra, I., Chintala, S., and Pinto, L. On bringing robots home. arXiv preprint arXiv:2311.16098, 2023.

Shah, R., Martín-Martín, R., and Zhu, Y. MUTEX: Learning unified policies from multimodal task specifications. In 7th Annual Conference on Robot Learning, 2023. URL https://openreview.net/forum? id ${ \mathrm { = } } \mathrm { { P } }$ wqiqaaEzJ.

Silva, A., Moorman, N., Silva, W., Zaidi, Z., Gopalan, N., and Gombolay, M. Lancon-learn: Learning with language to enable generalization in multi-task manipulation. IEEE Robotics and Automation Letters, 7(2):16351642, 2021.

Teed, Z. and Deng, J. Raft: Recurrent all-pairs field transforms for optical flow. In Computer VisionECCV 2020: 16th European Conference, Glasgow, UK, August 2328, 2020, Proceedings, Part II 16, pp. 402419. Springer, 2020.

Walke, H. R., Black, K., Zhao, T. Z., Vuong, Q., Zheng, C., Hansen-Estruch, P., He, A. W., Myers, V., Kim, M. J., Du, M., et al. Bridgedata v2: A dataset for robot learning at scale. In Conference on Robot Learning, pp. 17231736. PMLR, 2023.

Wu, S., Fei, H., Qu, L., Ji, W., and Chua, T.-S. Nextgpt: Any-to-any multimodal llm. arXiv preprint arXiv:2309.05519, 2023.

Xu, R., Wang, X., Wang, T., Chen, Y., Pang, J., and Lin, D. Pointllm: Empowering large language models to understand point clouds, 2023.

Zhou, J., Wang, J., Ma, B., Liu, Y.-S., Huang, T., and Wang, X. Uni3d: Exploring unified 3d representation at scale, 2023.

Zhu, D., Chen, J., Shen, X., Li, X., and Elhoseiny, M. Minigpt-4: Enhancing vision-language understanding with advanced large language models. arXiv preprint arXiv:2304.10592, 2023.

# A. Model Implementation Details

We use pretrained BLIP-2 FlanT5 as backbone. In the pretrain stage, we train 3D-VLAs for 30 epochs on $6 \times 3 2 \mathrm { V } 1 0 0 \mathrm { s }$ , the learning rate during the initial 1K steps, increasing from $1 0 ^ { - 8 }$ to $1 0 ^ { - 5 }$ , followed by a cosine decay with a minimum learning rate of $1 0 ^ { - 6 }$ . In the alignment stage, we train 3D-VLAs for a maximum of epochs of 20 on $6 \times 6 4$ V100s. The batch size is set to 2 on each node for training. The AdamW optimizer is used, with $b e t a _ { 1 } = 0 . 9 , b e t a _ { 2 } = 0 . 9 9 9$ , and a weight decay of 0.05. We use Distributed Data Parallel to train our models.

# B. Datasets Details

# B.1. Details on Question Templates

I  o tasks. We desig the templats for six tasks, and we replace the NSTRUCTI,JE, LOCATION, andATI in each template with the information processed from each sample.

Table 7. Detailed on Question Templates.   

<table><tr><td>Tasks</td><td>Templates</td></tr><tr><td>Verification</td><td>The initial scene is &lt;scene&gt;&lt;/scene&gt; and the current scene is &lt;scene&gt; &lt;/scene&gt;. Instruction: INSTRUCTION. Finished? Answer: [yes/no]</td></tr><tr><td>Task Caption</td><td>The initial scene is &lt;scene&gt;&lt;/scene&gt; and the final scene is &lt;scene&gt;&lt;/scene&gt;. Describe the task. Answer: INSTRUCTION.</td></tr><tr><td>Localization</td><td>The scene is &lt;scene&gt;&lt;/scene&gt;. Locate: OBJECT. Answer: LOCATION</td></tr><tr><td>Dense Caption</td><td>The scene is &lt;scene&gt;&lt;/scene&gt;. What is located at LOCAT ION? Answer: OBJECT</td></tr><tr><td>Image or Point</td><td>The initial scene is &lt;scene&gt; &lt;/scene&gt;. Instruction: INSTRUCTION.</td></tr><tr><td>Cloud Generation</td><td>Generate the goal image (or point cloud). Answer: &lt;image&gt; (&lt;pcd&gt;) INSTRUCTION &lt;/image&gt; (&lt;/pcd&gt;)</td></tr><tr><td>Action Prediction</td><td>&lt;scene&gt;&lt;/scene&gt;. INSTRUCTION. Predict {key/dense} actions. Answer: ACTION.</td></tr></table>

# B.2. Details on ChatGPT-based Prompting

I ti ectn  howe rot useha-as at etiurThe ha versi pape-0ask n Anal  propt e roi anly  mp  ian r a wa natural data generation.

# B.3. Details on Dataset Construction

W o e i n o heb  W   t, t revent h Gronde-AModetctcec je atns However withihem obotidata, th the diffusion model to learn diverse scenes, object interaction methods, etc.

# C. More Visualization Results about Goal Generation

We show more qualitative examples in Figure 5, 6.

20   

<table><tr><td rowspan="2">Dataset</td><td rowspan="2"># of Used Episodes</td><td colspan="5">Reasoning and Perception</td><td colspan="2">Goal Generation</td><td rowspan="2">Decision Making Action Prediction</td></tr><tr><td>Embodied QA</td><td>Task Caption (w/ Object Grounding)</td><td>Dense Caption Verification Detection</td><td></td><td></td><td>Image Depth</td><td>Point Cloud</td></tr><tr><td>Robotics Datasets</td><td>305k</td><td>What-if QA</td><td></td><td></td><td>√</td><td>√</td><td>√</td><td>√</td><td></td></tr><tr><td>BC-Z</td><td>40k</td><td>✓</td><td>✓</td><td></td><td>✓</td><td>✓</td><td>✓ ✓</td><td>✓</td><td>✓</td></tr><tr><td>Bridge</td><td>25k</td><td></td><td></td><td></td><td>✓</td><td>✓</td><td>✓ ✓</td><td>✓</td><td>✓</td></tr><tr><td>CALVIN</td><td>10k</td><td></td><td></td><td></td><td>✓</td><td>✓</td><td>✓ ✓</td><td>✓</td><td>✓</td></tr><tr><td>Dobb-E</td><td>20k</td><td>✓</td><td>V</td><td></td><td>✓</td><td></td><td>✓</td><td>✓</td><td>✓</td></tr><tr><td>Fractal</td><td>70k</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td></tr><tr><td>Jaco Play</td><td>0.9k</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td><td>V</td><td></td><td>✓</td><td>✓</td></tr><tr><td>Lang Table</td><td>13k</td><td>✓</td><td>✓</td><td></td><td></td><td></td><td>✓</td><td></td><td></td></tr><tr><td>Mutex</td><td>1.5k</td><td>✓</td><td>✓</td><td></td><td></td><td>✓</td><td></td><td>✓</td><td></td></tr><tr><td>Pick&amp;Place</td><td>1.3k</td><td>✓</td><td>✓</td><td></td><td>✓</td><td>✓</td><td></td><td></td><td></td></tr><tr><td>Play Fusion</td><td>0.5k</td><td>✓</td><td>✓</td><td></td><td></td><td></td><td>✓</td><td>✓</td><td></td></tr><tr><td>Playing Food</td><td>4.2k</td><td>✓</td><td>✓</td><td></td><td></td><td></td><td>✓</td><td>✓</td><td></td></tr><tr><td>RH20T</td><td>2.0k</td><td></td><td>✓</td><td></td><td>✓</td><td></td><td></td><td>✓</td><td></td></tr><tr><td>RLBench</td><td>50k</td><td></td><td></td><td></td><td></td><td>V</td><td>✓</td><td>✓</td><td></td></tr><tr><td>Roboturk</td><td>2.0k</td><td></td><td></td><td></td><td>✓</td><td></td><td></td><td></td><td></td></tr><tr><td>RoboVQA</td><td>61k</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Taco Play</td><td>3.2k</td><td>✓</td><td>✓</td><td></td><td></td><td>✓</td><td>✓</td><td>✓</td><td></td></tr><tr><td>HOI Datasets</td><td>11k</td><td></td><td></td><td></td><td></td><td></td><td>√ √</td><td>√</td><td></td></tr><tr><td>Epic Kitchen</td><td>6k</td><td></td><td></td><td></td><td></td><td></td><td>✓</td><td>✓</td><td></td></tr><tr><td>HOI4D</td><td>5k</td><td></td><td></td><td></td><td></td><td></td><td>✓ ✓</td><td>V</td><td></td></tr><tr><td>All Datasets</td><td>316k</td><td>√</td><td>√</td><td>√</td><td>√</td><td>√</td><td>√ √</td><td>√</td><td>√</td></tr></table>

messages $=$ [{"role": "system" , "content": "

You are an AI visual assistant and a question-answering generator capable of analyzing dynamic 3D scenes.

Suppose you have observed a robotic arm successfully executing an instruction: [instruction].   
T definitely not completed in the first 2/3 of the time.   
You have the action sequence <action> of the robot arm.   
In thison, te pos  he ject  [ $^ +$ location]Note that he lcation  the centr point ots represented by a 3D coordinate $( \mathbf { x } , \mathbf { y } , z )$ with units of meters.

U o        .

VatGivenheil saten amistarame skherobot has cpethest   
2. Task Caption: Given the initial and final states, ask what task the robot performed.   
3. Embodied QA: Please conduct some questions and answers about the current dynamic scene.   
4. Localization: Detect where objects are, answer the location of the objects.   
5. Dense Caption: Given the location of objects, answer with a description of those objects.   
Ifco h ask ecs ht i <a <></>ok .

task decomposition, but the length of the decomposition must not exceed 3.

![](images/4.jpg)  
Figure 4. Prompt for ChatGPT-based data generation.   
while the second row are the unseen environments gathered from daily life.

![](images/5.jpg)  
Grasping the umbrella by its handle, ift it up and out of the stand   
Figure 6. Visualization of generated RGB-D goal images and goal point cloud. (RLBench)