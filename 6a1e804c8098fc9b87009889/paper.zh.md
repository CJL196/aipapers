# VIDEOTREE：用于长视频的自适应树状视频表示以支持大型语言模型推理

Ziyang Wang* Shoubin Yu* Elias Stengel-Eskin* Jaehong Yoon Feng Cheng Gedas Bertasius Mohit Bansal 北卡罗来纳大学教堂山分校 [https://videotree2024.github.io/](https://videotree2024.github.io/)

# 摘要

长视频理解受到视频数据高度冗余和大量与查询无关信息的影响。为了解决这些挑战，我们提出了VIDEOTREE，这是一种无训练框架，构建了一个查询自适应的层次化视频表示，以便进行长视频的LLM推理。首先，VIDEOTREE通过迭代过程从输入视频中提取与查询相关的信息，逐步基于关键帧与查询的相关性来优化选择。此外，VIDEOTREE利用了长视频数据固有的层次结构，而这一点常常被现有基于LLM的方法所忽视。具体而言，我们将多粒度信息融入树形表示，使VIDEOTREE能够以粗到细的方式从长视频中提取与查询相关的细节。这使得模型能够有效处理具有不同细节级别的各种视频查询。最后，VIDEOTREE在树结构内聚合层次化的查询相关信息，并将其输入到LLM推理模型中以回答查询。我们的实验表明，该方法提高了推理的准确性和效率。具体而言，VIDEOTREE在EgoSchema和NExT-QA上超越了现有的无训练方法，推理时间更短，在测试集上的准确率分别达到了$61.1\%$和$75.6\%$，且无需额外的视频特定训练。此外，在Video-MME的长分割（平均44分钟）中，VIDEOTREE的性能优于GPT-4V和许多其他大量训练于视频数据的多模态语言模型。

# 1. 引言

随着可获取的长视频内容激增，以及长形式人类行为分析和电影分析等应用的重要性日益增加，开发能够对长视频进行推理并回答相关问题的模型变得愈发关键。最近，出现了几种方法，利用大语言模型（LLM）在长序列推理方面的能力，以无训练方式应对长视频理解的挑战。通常，这些方法利用视觉-语言模型（VLM）对密集采样的帧进行描述，从而以文本形式表示视频。随后，这种文本表示被输入到LLM中，由其对视频进行推理并响应所提供的查询。尽管这一策略在长视频理解基准上展示了巨大的潜力，但仍面临两个主要限制：

![img-0.jpeg](images/1.jpeg)
Figure 1. Overview of VIDEOTREE for LLM reasoning on long videos. Given the long video input, we first apply adaptive breadth expansion to identify the first-level keyframes for VIDEOTREE. Next, we use relevance-guided depth expansion to explore the inherent hierarchical structure of the video, forming a tree-based representation. Finally, the coarse-to-fine information extracted by VIDEOTREE is fed into the LLM reasoner to answer the query.

1) 信息过载：长视频固有地包含高水平的信息冗余，而目前的方法缺乏有效应对这一挑战的原则性方法。冗余和无关的信息泛滥可能会压倒大型语言模型，导致在长视频推理中出现错误，并降低效率。 2) 无法捕捉粗到细的视频结构：现有方法通常将视频内容简化为一个没有结构的字幕列表，未能考虑视频信息的层次特性。尤其是在长视频中，某些区域的信息密集——需要细粒度的时间理解——而其他区域则与查询无关或信息稀疏。因此，现有方法不仅存在上述过载问题，还遗漏字幕中的关键信息，导致细节丢失。这些局限性突显了对新型长视频理解方法的迫切需求。为此，我们介绍了 VideoTree，一种无需训练的长视频理解框架。VideoTree 以粗到细的方式动态提取与查询相关的关键帧，并将其组织在树形结构中，子节点代表更细粒度的信息。VideoTree 是 *自适应的*，这意味着我们的方法根据给定查询为相关视频区域分配更多帧，而对无关区域分配较少帧。VideoTree 也是 *层次性的*。与现有方法将视频视为一系列帧不同，我们探讨视频数据内在的结构（例如事件、场景），以提取与查询相关的细粒度信息。

VideoTree 依赖于三个关键步骤：自适应广度扩展（图 1a）、基于相关性引导的深度扩展（图 1b）和基于大语言模型的推理（图 1c）。为了应对长视频中的冗余问题，VideoTree 首先利用自适应广度扩展模块提取与查询相关的信息，形成初始的表示层次。我们采用视觉聚类、关键帧标注和相关性评分的迭代过程，直到收集到足够的与查询相关的信息。与现有的方法*[19, 89]*（依赖于密集的帧标注）相比，VideoTree 仅选择稀疏的关键帧进行标注，这显著提高了推理效率，并有助于避免干扰准确视频推理的无关信息。为了捕获更细粒度的信息，我们引入了基于相关性引导的深度扩展步骤，以分层结构添加更细致的查询特定细节，形成基于树的表示。最后，我们使用标注生成器从结构化表示中生成视频描述，并将其与查询一起提供给大语言模型，以进行长视频推理。

我们通过在两个主流的长视频问答（LVQA）数据集上评估 VideoTree，展示了其有效性和效率，数据集为 EgoSchema *[42]* 和 NExT-QA *[81]*。与现有的无训练方法相比，VideoTree 在 EgoSchema（子集）和 NExT-QA 验证集上分别实现了 $2.1\%$ 和 $4.3\%$ 的提升，并且在推断时间或 LLM 调用次数上更为节省。为了进一步验证 VideoTree 在非常长视频上的有效性，我们在最近的 Video-MME 基准测试 *[10]* 的长分割上测试了我们的方法，VideoTree 的性能优于强大的专有 GPT-4V 模型。我们的消融研究表明，VideoTree 在所有标题数量下均优于同类方法（VideoAgent *[67]* 和 LLoVi *[89]*），并观察到更好的效率与效果的权衡。我们还提供了开源 LLM 的额外结果，VideoTree 在不同语言主干模型之间显示出强大的泛化能力，相比 LangRepo 方法 *[19]* 实现了 $4.8\%$ 的提升。

## 2 相关工作

结构化视频表示。视频理解在理解能力和效率方面显示出了显著的进展。最近，一些视频语言方法进一步引入了对视频帧的结构化理解，以实现场景上下文的紧凑和高效识别。例如，HierVL提出了一种自底向上的层次视频语言嵌入，捕捉短时间和长时间段的视频表示。VideoReCap引入了一种渐进的视频字幕生成方法，该方法生成短视频片段的字幕并将其总结为更长的段落。这些方法通过逐步从局部时间信息构建高级知识来处理长视频，即以自底向上的方式，首先捕捉所有低级细节，然后进行聚合。这导致了显著的计算和时间开销。相比之下，受现有粗到细视频理解工作的启发，VideoTree提出了一种新颖的自顶向下的方法，采用树结构，使得通过动态提取与查询相关的关键帧进行 LLM 推理，从而实现高效且有效的长视频理解。

视频理解与大语言模型。受到大语言模型强大推理能力的启发，近期的研究探索了使用大语言模型来解决复杂的视频相关任务。由于大语言模型主要处理文本，已经开发出多种方法 *[2, 12, 18, 22, 25, 27, 29, 31, 40, 44, 59, 71, 75, 90]*，以高效训练多模态投影器，连接视觉编码器和大语言模型或利用以字幕为中心的信息。以往的研究 *[6, 9, 19, 21, 58, 60, 65, 67, 72]* 探索了字幕生成器与大语言模型的无训练组合以实现视频理解。具体来说，LLoVi *[89]* 提出了一个简单的语言引导视频理解方法。首先，它通过字幕生成模型提取短期视频描述，然后大语言模型对这些密集的字幕进行总结并回应给定的提示。VideoAgent *[67]* 引入了一种使用大语言模型智能体的多轮帧搜索策略。与现有方法不同，我们提出了一种新颖的方法，以自适应且粗到细的方式从视频中提取关键信息，提升了长视频理解任务的效率和表现。此外，VideoTree 通过其人类可读的树结构突出关键视觉线索，增强了大语言模型推理的可解释性。

## 3 VideoTree 方法

我们提出了 VideoTree，这是一种构建查询自适应层次视频表示的框架，以便在长视频上进行高效的 LLM 推理。如图 2 所示，VideoTree 框架由三个主要步骤组成：自适应宽度扩展、基于相关性的深度扩展和 LLM 视频推理。鉴于长视频具有高度冗余的特性，VideoTree 首先利用自适应宽度扩展模块从视频中提取与查询相关的信息，形成初始的表示层次（第 3.1 节）。为了捕捉更细粒度的细节，我们提出了一种基于相关性的深度扩展模块，以层次化的方式逐步添加更细粒度的、特定于查询的细节，从而形成基于树的表示（第 3.2 节）。最后，我们通过使用字幕生成模型为选定的帧生成描述，从构建的树表示中提取视频描述。我们将其与查询一起输入到 LLM 中，以进行长视频推理（第 3.3 节）。

### 3.1 自适应广度扩展

视频数据往往高度冗余，且较长的视频可能包含与给定视频查询相对的 substantial 大量无关信息。解决这一冗余问题并过滤掉无关内容，对于高效且有效的长视频理解至关重要。现有方法*[66, 86]*选择固定数量的关键帧作为关键信息。然而，如第1节所讨论的，这种固定的关键帧选择对于通用的长视频-语言理解框架来说是次优的，因为信息密度在不同视频间存在差异——有些视频包含大量场景变化，而有些则相对静态。为此，我们提出了一种自适应宽度扩展模块，通过动态识别与给定查询相关的关键帧来构建树表示的第一层级。具体而言，如图2左侧所示（步骤1），给定视频及其查询，我们通过迭代三个操作构建树的第一层级：视觉聚类、聚类标注和相关性评分。这些操作首先将相似帧分组，然后为每个聚类生成标注，并使用大型语言模型来判断每个聚类与查询的相关性。VideoTree迭代这些操作，以自适应的方式从长视频中获取足够的与查询相关的信息。在接下来的段落中，我们将详细介绍每个操作的动机和介绍。

#### 视觉聚类。

为了减少冗余，我们首先提出了一种视觉聚类操作，该操作根据语义相似性对视频帧进行分组，使得模型能够集中于每个聚类中的代表帧，同时丢弃重复或不相关的内容。具体来说，给定视频序列 $V=(F_{1},F_{2}...,F_{n})$，其中 $F_{i}$ 是时间步 $i$ 处的帧，$n$ 是视频的长度，我们使用预训练的视觉编码器 *[57]* $E$ 为每帧提取视觉特征，满足 $f_{i}=E(F_{i})$，其中 $f_{i}\in\mathbb{R}^{d}$ 是由帧 $F_{i}$ 提取的视觉特征。这些特征作为每帧视觉内容的紧凑表示，捕捉每帧的多样化语义，例如场景和物体。然后，我们使用 K-Means 聚类 *[41]* 根据相似性将帧特征分组为 $k$ 个不同的聚类，表示为：$(C_{1},\ldots,C_{k}),\,(c_{1},\ldots,c_{k})=\text{K-Means}((f_{1},\ldots,f_{n}),k)$ (1) 其中，$C_{i}$ 是第 $i$ 个聚类，包含多个帧，$c_{i}$ 是第 $i$ 个聚类的质心向量，$k$ 是聚类的数量。此聚类过程通过将输入从 $n$ 帧转换为 $k$ 个相似帧的聚类（其中 $n\gg k$），有效地总结视频为 $k$ 个关键帧（聚类中心帧），提取出基本语义。

#### 集群标题生成。

为了更好地提取每个簇的关键语义，我们利用一个标题生成器将每个簇的关键帧信息（围绕关键帧的单帧或短片段）转换为文本描述。具体来说，对于簇 $C_{i}$，我们找到最接近质心向量 $c_{i}$ 的关键帧 $F_{i}$，并将其视为第 $i$ 个簇的关键帧。然后，我们将提取的关键帧（或关键片段）输入基于视觉语言模型的标题生成器 $Cap(\cdot)$ *[36, 93]*，为每个簇获取文本标题 $t_{i}=Cap(F_{i})$。这些文本标题作为相应簇的关键语义的详细描述。

#### 相关性评分。

为了鼓励模型提取与查询相关的信息，在获得聚类标题 $t$ 之后，我们利用大语言模型的推理能力评估提取的信息是否足以回答给定的查询。为此，我们首先将所有聚类标题 $\{t_{i}\;\forall i\in[1,\ldots,k]\}$ 和视频查询 $Q$ 输入大语言模型，并为每个聚类输出一组相关性评分 $\{r_{i}\;\forall i\in[1,\ldots,k]\}$，其中 $r_{i}$ 是第 $i_{th}$ 个聚类的相关性。具体来说，为了获得每个 $r_{i}$，我们将标题和查询作为提示输入给大语言模型，要求其为每个标题分配一个相关性评分，分为三个级别：1（不相关）、2（有些相关）和 3（高度相关）。详见表 16 的所有提示。

然后，我们通过迭代聚类、字幕生成和相关性评分操作，自适应地提取视频中的查询相关信息。具体而言，针对每个聚类的相关性评分列表，我们设置高度相关聚类的数量阈值 $rele\_num\_thresh$ 来决定自适应过程的停止。我们还设置聚类数量的最大值（max_breadth）以避免无限循环。如果高度相关聚类的数量低于要求，则表明从当前聚类分配中提取的信息不足以让大型语言模型回答视频查询。在这种情况下，我们将聚类数量 $k$ 加倍，并重复聚类、字幕生成和相关性评分操作。如果高相关聚类的数量达到了阈值 $rele\_num\_thresh$ 或聚类数量达到了 max_breadth，我们将提取的聚类及其关键帧附加到树的第一层，并继续进行下一步（详见算法 1，第 2-11 行）。

![img-1.jpeg](images/2.jpeg)
Figure 2. A detailed view of VIDEOTREE. To construct the tree structure, we begin with Adaptive Breadth Expansion (Step 1), which dynamically extracts query-relevant key information, considering both video and question inputs. Then, starting from the highly relevant root nodes, we explore deeper into the tree branches with Relevance-guided Depth Expansion (Step 2), re-clustering at each level to capture finer visual cues. Finally, we gather the selected nodes (keyframes), caption them, and arrange them in temporal order for LLM reasoning (Step 3).

# 3.2. 关联引导的深度扩展

在获得了第一层聚类及其关键帧后，VIDEOTREE 从视频输入中捕获与查询相关的高层信息。然而，一些视频区域信息密集且对回答查询至关重要，这需要对关键帧进行更详细的选择。现有方法，如 SeViLA 和 VideoAgent，通常将选择的帧视为一个无结构列表，忽视了视频数据内部潜在的结构。为了解决这个问题，如图 2 的步骤 2 所示，我们在先前广度扩展步骤的聚类基础上构建了层次视频表示，利用视频数据中的语义关系高效提取与查询相关的细节。具体而言，我们通过对第一步中相关性得分较高的聚类进行子聚类来扩展树的深度。我们的直觉是，对于高相关性的聚类，LLM 需要更详细、粒度更细的信息，而对于低相关性的聚类，过多信息实际上可能导致无关细节的引入，从而淹没 LLM，导致错误推理。

为了构建层级结构，我们利用顶级集群的相关性来确定从中提取多少级更具体的信息。由于相关性评分 $r$ 落在三个级别之一，我们根据其分配的相关性级别对每个第一层集群进行不同处理。对于“较相关”集群，我们将第一层集群重新聚类为 $w$ 个子集群，其中 $w$ 代表树的分支宽度，确保有更多关键帧分配给这些中等相关的集群。对于“高度相关”集群，我们使用层次聚类将其重新聚类为一个两层树，分支宽度为 $w$，同时保留之前 K-Means 步骤中的第一层集群信息。这种由粗到细的探索策略允许详细提取相关信息，支持对复杂查询的全面视频分析。我们对所有第一层中等和高度相关的集群重复此过程，并构建 VideoTree 的层级结构（算法 1 中的第 12-15 行）。经过广度和深度扩展步骤后，我们获得了用于长视频上的 LLM 推理的基于树的视频表示。

### 3.3 大语言模型视频推理

最后，为了利用大语言模型在视频推理上的能力，我们需要向大语言模型提供基于文本的视频描述。为此，我们从树的根节点开始遍历树的节点，扩展到叶子节点，在所有层级的树聚类中提取关键帧，并将其传递给标题生成器以获取关键帧（短视频片段）标题。然后，我们按时间顺序对这些关键帧（短视频片段）标题进行排序，并将它们连接成视频的文本描述。最后，我们将此描述和输入查询传递给大语言模型，并输出最终答案（见算法 1 的第 16-18 行）。我们的完整提示见表 17。

## 4 实验设置

#### 任务与数据集。

我们在三个多样的长视频问答基准上测试 VideoTree：（1）EgoSchema *[42]*，这是一个长距离视频问答基准，由5000个多项选择题问答对组成，涵盖250小时的视频，涉及广泛的人类活动。我们的消融研究是在 EgoSchema 的官方验证集上进行的，该验证集包含500个问题（称为 EgoSchema 子集）。视频平均时长为180秒。（2）NExT-QA *[81]*，一个用于因果和时间推理的视频问答基准。它包含5440个视频，平均时长为44秒，约有52000个问题。NExT-QA 包含3种不同的问题类型：时间型（Tem.）、因果型（Cau.）和描述型（Des.）。 （3）Video-MME *[10]* 是一个最近提出的视频分析综合评估基准。我们在数据集的“长期视频”划分（长划分）上测试 VideoTree，平均视频时长为44分钟，范围为30-60分钟。

#### 实施细节。

我们采用 GPT-4 *[46]* 作为所有主要结果中的大语言模型。我们还提供了开源大语言模型的结果（第 5.2 节）和其他专有大语言模型的结果（第 9 节）。遵循 VideoAgent *[67]*，我们利用 EVA-CLIP-8B *[57]* 作为我们的视觉编码器，并在第 5.2 节提供了较小视觉编码器的实验分析。遵循 VideoAgent *[67]*，我们利用 CogAgent *[13]* 作为 NExT-QA 基准的标题生成器，并因其以自我为中心的视频预训练而使用 LaViLa *[93]* 作为 EgoSchema 基准的标题生成器（我们在表 14 中还展示了使用统一标题生成器（LLaVA1.6-7B *[36]*）的所有基准的结果）。对于 Video-MME，我们直接使用默认的统一 LLaVA1.6-7B 标题生成器。我们通过在 EgoSchema 和 NExT-QA 基准中以每秒 1 帧的速度简单取样原始帧，和在 Video-MME 中以每秒 0.125 帧的速度预处理视频。在 EgoSchema 子集、NExT-QA 和 Video-MME 中，表现最佳的平均标题数分别为 $62.4$、$12.6$ 和 $128$。我们在第 9 节对超参数选择进行了消融实验。

#### 评估指标。

我们在所有数据集上以多项选择问答的设置评估 VideoTree。所有实验均采用标准准确性指标。

## 5 结果

### 5.1 与现有方法的比较

#### 与无训练方法的比较。

第5.1节展示了在EgoSchema和NExT-QA基准上，现有无训练工作与VideoTree的比较。我们将我们的方法与三种类型的系统进行比较：使用所有开源大型语言模型（LLM）的系统 *[19, 51, 54]*，使用专有多语言模型（MLLM）的系统 *[20, 49]*，以及与我们最相似的一类方法，即使用开源描述生成器和专有LLM的方法 *[6, 9, 43, 65, 67, 72, 89]*。具体而言，与利用相同视觉语言模型（VLM，描述生成器）和LLM的方法 *[67, 72, 89]* 相比，VideoTree在EgoSchema和NExT-QA基准上显著优于这些方法。与同样使用视频特定模型（Video-LLaVA *[30]*，InternVid的Vi-CLIP *[69]*）且经过大量视频数据训练的VideoAgent *[9]*相比，VideoTree在EgoSchema上仍表现更佳。此外，与利用强多模态LLM的方法相比，VideoTree在EgoSchema和NExT-QA基准上显著优于IG-VLM *[20]*（基于GPT-4V *[45]*），并在EgoSchema完整测试集上取得了与近期的LVNet *[49]*（使用更强大的GPT-4o作为描述生成器和LLM）相当的结果，同时在NExT-QA基准上超越了LVNet。此外，我们观察到VideoTree与基于开源LLM的方法之间的显著差距，突显了我们方法中强大LLM推理模块的必要性。为了进行公平比较，我们在表4中展示了使用开源LLM的VideoTree的能力，在EgoSchema子集上获得了$4.8\%$的提升。这些结果展示了VideoTree相较于现有无训练方法的有效性。此外，VideoTree也更高效：我们在图3中展示了对比图像数量的分析，并在表3中展示了推理时间，其中VideoTree相比相关基线表现出更高的效率。

|  Model | (M)LLM | EgoSchema |   | NExT-QA  |   |   |   |
| --- | --- | --- | --- | --- | --- | --- | --- |
|   |   |  Sub. | Full | Tem. | Cau. | Des. | Avg.  |
|  Based on Open-source Captioners and LLMs  |   |   |   |   |   |   |   |
|  MVU [51] | Mistral-13B | 60.3 | 37.6 | 55.4 | 48.1 | 64.1 | 55.2  |
|  LangRepo [19] | Mixtral-8×7B | 66.2† | 41.2 | 51.4 | 64.4 | 69.1 | 60.9  |
|  Video-LLaVA+INTP [54] | Vicuna-7B v1.5 | - | 38.6 | 58.6 | 61.9 | 72.2 | 62.7  |
|  Based on Proprietary MLLMs  |   |   |   |   |   |   |   |
|  IG-VLM [20] | GPT-4V | 59.8 | - | 63.6 | 69.8 | 74.7 | 68.6  |
|  LVNet [49]2 | GPT-4o | 68.2 | 61.1 | 65.5 | 75.0 | 81.5 | 72.9  |
|  Based on Open-source Captioners and Proprietary LLMs  |   |   |   |   |   |   |   |
|  ProViQ [6] | GPT-3.5 | 57.1 | - | - | - | - | 64.6  |
|  LLoVi [89] | GPT-3.5 | 57.6 | 50.3 | - | - | - | -  |
|  MoReVQA [43] | PaLM-2 | - | 51.7 | 64.6 | 70.2 | - | 69.2  |
|  Vamos [65] | GPT-4 | 51.2 | 48.3 | - | - | - | -  |
|  LLoVi [89] | GPT-4 | 61.2 | - | 61.0 | 69.5 | 75.6 | 67.7  |
|  VideoAgent [67] | GPT-4 | 60.2 | 54.1 | 64.5 | 72.7 | 81.1 | 71.3  |
|  VideoAgent [9] | GPT-4 | 62.8 | 60.2 | - | - | - | -  |
|  LifelongMemory [72]3 | GPT-4 | 64.1 | 58.6 | - | - | - | -  |
|  VIDEOTREE (Ours) | GPT-4 | 66.2 | 61.1 | 70.6 | 76.5 | 83.9 | 75.6  |

Table 1. Comparison with other training-free methods on EgoSchema and NExT-QA. VIDEOTREE outperforms the existing approaches on all evaluation metrics.

|  Method | Acc  |
| --- | --- |
|  Proprietary MLLM  |   |
|  GPT-4V | 53.5  |
|  GPT-4o | 65.3  |
|  Gemini 1.5 Pro | 67.4  |
|  Open-Source MLLM  |   |
|  LongVA | 46.2  |
|  VITA | 48.6  |
|  InternVL2-34B | 52.6  |
|  VILA-1.5-40B | 53.8  |
|  Oryx-1.5-34B | 59.3  |
|  LLaVA-NeXT-Video-72B | 61.5  |
|  Qwen2-VL-72B | 62.2  |
|  Training-free Approach  |   |
|  LLoVi | 48.8  |
|  VIDEOTREE (Ours) | 54.2  |

Table 2. Video-MME long split results. VIDEOTREE outperforms the strong proprietary GPT-4V model and many other specially-trained open-source video MLLMs (e.g. InternVL2-34B, VILA-1.5-40B) despite being training-free.

在很长的视频上进行评估。为了进一步突出我们方法在更长视频上的优势，我们包含了 Video-MME 的长分割结果，该分割包含了一组多样的非常长的视频（最长可达 1 小时，平均时长 44 分钟）。我们将我们无训练的方法与三种类型的模型进行了比较，包括专有的 MLLMs 和开源的 MLLM，这些模型均在大规模视频（图像）数据上进行训练，以及无训练基线 LLoVi。正如第 5.1 节所示，与无训练基线 LLoVi 相比，VIDEOTREE 在 Video-MME 基准的长分割上取得了显著的 $5.4\%$ 改进，证明了其在理解长时间尺度视频方面的有效性。与专有 MLLMs 相比，VIDEOTREE 超越了强大的 GPT-4V 模型，提升了 $0.7\%$。然而，VIDEOTREE 与强大的长上下文专有 MLLMs （如 GPT-4o 和 Gemini 1.5 Pro）之间仍存在差距。在与经过广泛视频数据训练的开源 MLLMs 进行比较时，我们的无训练 VIDEOTREE 方法超越了一些强大的 MLLMs，包括 ViLA-1.5-40B 和 Intern-VL2。VIDEOTREE 在长视频数据上无需额外训练便取得了强劲的表现。

# 5.2. 分析

下面，我们对 VIDEOTREE 框架进行了详细分析。所有定量分析均在 EgoSchema 数据集的验证子集中进行。首先，我们分析了效率与效果之间的权衡，显示我们的方法在所有设置下相较于现有方法具有更好的效率和性能。接着，我们针对 VIDEOTREE 的不同设计选择提供了全面的消融研究。最后，我们可视化了 VIDEOTREE 的树形结构，并展示了 VIDEOTREE 选择扩展的聚类，定性支持其定量提升。

# 5.2.1. 效率-有效性分析

在表3中，我们展示了我们的方法与现有方法之间的效率-效果权衡。具体而言，我们使用与LLoVi [89]相同的GPT-4模型作为大语言模型（LLM）对VIDEOTREE进行比较（并使用相同的字幕生成器）。与最佳模型LLoVi相比，VIDEOTREE-fast（通过调整超参数使用更少的帧）在EgoSchema子集上实现了$2.4\%$的改进，且时间成本仅为$33\%$。此外，我们的最佳模型在总体推理时间上相较于两个LLoVi模型获得了$5.0\%$的改进。通过对不同模块的推理时间（包括帧字幕生成、关键帧提取/字幕摘要、实施问答）的分析，我们发现我们的层次关键帧选择消耗了合理的时间，同时显著减少了字幕生成阶段的时间成本，并提升了长视频理解性能。我们还在表9中提供了平均LLM调用次数的消融实验，并与VideoAgent [67]进行了比较，结果表明VIDEOTREE所需的LLM调用次数更少，同时性能更优。这些结果表明

|  Method | Captions | Captioner (s) | Keyfr. (s) | QA (s) | Overall (s) | Acc.  |
| --- | --- | --- | --- | --- | --- | --- |
|  LLoVi-fast | 16 | 2.0 | 0 | 1.9 | 3.9 | 57.8  |
|  LLoVi-best | 180 | 22.4 | 0 | 2.4 | 24.8 | 61.2  |
|  VIDEOTREE-fast | 13.6 | 1.6 | 4.4 | 1.8 | 7.8 | 63.6  |
|  VIDEOTREE-best | 62.4 | 7.8 | 10.2 | 2.1 | 20.1 | 66.2  |

Table 3. Efficiency-Effectiveness comparison between LLoVi and our approach. We benchmark the time cost of VIDEOTREE and LLoVi [89], split into seconds spend in frame captioning, extracting keyframes, performing QA, and also report overall time. Using only  $33\%$  inference time, VIDEOTREE(fast) already achieves both better performance compared to LLoVi(best).

|  Method | # Caption | Acc. | Inf Time (s)  |
| --- | --- | --- | --- |
|  Based on Mistral-7B  |   |   |   |
|  LLoVi | 180 | 50.8 | -  |
|  LangRepo | 180 | 60.8 | 87.2  |
|  VIDEOTREE (ours) | 32 | 63.0 | 24.3  |
|  Based on Mistral-8×7B (12B)  |   |   |   |
|  LangRepo | 180 | 66.2 | 162.1  |
|  VIDEOTREE (ours) | 32 | 71.0 | 50.3  |

Table 4. Accuracy on the EgoSchema subset when using open-source LLM Reasoners and log-likelihood classifier. VIDEOTREE obtains better performance with less inference time on both 7B and 12B LLMs comparing to the LangRepo baseline [19].

|  Module | ES Acc.  |
| --- | --- |
|  VIDEOTREE | 66.2  |
|  - Depth Expansion | 64.4  |
|  - Adaptive Breadth Expansion | 61.2  |

Table 5. Effect of different VIDEOTREE components. Both Adaptive Breadth Expansion and Depth Expansion modules contribute significantly to the effectiveness of VIDEOTREE.

VIDEOTREE 相较于现有方法具有更好的效果和效率。

# 5.2.2. 消融研究

在本节中，我们对EgoSchema子集上的VIDEOTREE进行不同部分的消融实验。我们消融了三个特征：标题数量、应用开源大语言模型以及不同的VIDEOTREE组件。我们在附录第9节中包含了更广泛的消融实验（包括超参数以及标题生成器/大语言模型/视觉编码器的设计）。标题数量。在图3中，我们在不同的标题设置下将VIDEOTREE与现有方法进行了比较。在类似的平均帧标题设置（7、9、11）下，VIDEOTREE在三个设置上的平均准确率分别比LLoVi [89]和VideoAgent [67]提高了 $6.5\%$ 和 $2.0\%$。此外，与在11帧标题后性能下降的非层级VideoAgent基线不同（在14帧标题时表现更差），我们的方法继续改进，推广到62.4帧标题，并在其峰值时实现了 $6\%$ 的提升。这突显了VIDEOTREE层级特性的重要性。

![img-2.jpeg](images/3.jpeg)
Figure 3. Ablating the number of captions. Given approximately the same number of frames, VIDEOTREE substantially outperforms LLoVi and VideoAgent. Our hierarchical nature also allows it to generalize better to more frames and perform better overall.

开源大语言模型推理器。为了验证 VIDEOTREE 在开源大语言模型推理器上的有效性（而非 GPT4），在表 4 中，我们报告了使用 7B 和 12B 版本的 Mistral 模型作为大语言模型推理器时 VIDEOTREE 的性能。我们与 LLoVi 和 LangRepo 进行了比较。为实现最大程度的公平比较，我们遵循 LangRepo 的评估流程，使用对数似然分类器对所有选项进行评分并选择得分最高的选项。VIDEOTREE 在 7B 和 12B Mistral 模型上显著优于基线方法，同时仅需 $20\%$ 的帧字幕。具体来说，与使用复杂文本摘要模块的 LangRepo 相比，VIDEOTREE 在 EgoSchema 子集性能上分别提高了 $2.2\%$ 和 $4.8\%$，同时在 Mistral 7B 和 12B 大语言模型上所需推理时间分别减少了约 $72.5\%$ 和 $69.0\%$。这些结果确认了 VIDEOTREE 的有效性和效率可以转移到开源模型上。VIDEOTREE 组件。在表 5 中，我们报告了 VIDEOTREE 中不同组件的有效性。具体而言，去除深度扩展模块导致性能下降 $1.8\%$，这显示了 VIDEOTREE 分层设计的重要性。去除自适应宽度扩展又带来了 $3.2\%$ 的性能下降，验证了 VIDEOTREE 自适应特性的有效性。

![img-3.jpeg](images/4.jpeg)
Figure 4. Qualitative examples of VIDEOTREE. Red options are answered wrongly with uniformly sampled 32 frames. Green options are answered correctly with VIDEOTREE. Best viewed in color.

# 5.2.3. 定性分析

在图 4 中，我们可视化了 VIDEOTREE 的定性结果。具体而言，我们展示了通过我们的自适应树表示从视频查询中提取的关键帧及其标题。此示例来自 EgoSchema，显示了查询格式，该格式由一个查询和多个选择答案组成。采用提出的 VIDEOTREE 策略，我们通过视觉聚类将一个复杂的多场景视频（例如在多个房间清洁房屋）拆分为几个关键场景，并通过相关性得分确定最相关的场景。然后，通过深入到每个相关聚类中（图 4 中的第 2 和第 3 级），我们获取更细粒度的视觉线索。例如，“C 打开洗衣机”被认为与询问事件顺序的问题高度相关。与此同时，“C 四处移动”等帧被认为与查询无关，因此没有扩展。最终，VIDEOTREE 展现了动态选择相关片段的能力，仅用基线 32 个输入标题的 $50\%$ 就能正确回答给定问题。而 LLoVi（固定统一采样）未能正确回答该问题，抽取了大量冗余且无关的帧。我们还在补充材料第 12 节中提供了更多定性结果。

# 6. 结论

在本研究中，我们提出了VIDEOTREE，一个自适应的层次框架，用于大语言模型（LLM）在长视频中的推理。VIDEOTREE以粗到细的方式自适应地从视频输入中提取与查询相关的关键帧，并将其组织成层次化的表示，使LLM能够有效处理复杂查询。VIDEOTREE在三个流行数据集（EgoSchema、NExT-QA 和 Video-MME）上取得了优秀的性能，同时通过减少推理时间和LLM调用提高了效率。在我们的定性分析中，我们显示出在给定复杂的多场景视频及其查询时，VIDEOTREE能够提取关键场景，并深入获取与查询高度相关的详细信息。未来，随着更先进的字幕生成器和更强大的LLM的出现，VIDEOTREE的模块化设计具有更大的性能和适应性潜力。致谢我们感谢Ce Zhang、David Wan 和 Jialu Li 的有效讨论，以及审稿人的反馈。本研究得到了DARPA ECOLE项目（编号 HR00112390060）、NSF-AI Engage Institute（编号 DRL-2112635）、DARPA机器常识（MCS）资助（编号 N66001-19-2-4031）、ARO奖（编号 W911NF2110220）、ONR资助（编号 N00014-23-1-2356）、索尼教师创新奖、通过北卡罗来纳州立大学的分析科学实验室和加速基础模型研究项目的支持。本文中所表达的观点仅代表作者，非资助机构的观点。

## References

- [1] Kumar Ashutosh, Rohit Girdhar, Lorenzo Torresani, and Kristen Grauman. Hiervl: Learning hierarchical video-language embeddings. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 23066–23078, 2023.
- [2] Jun Chen, Deyao Zhu, Kilichbek Haydarov, Xiang Li, and Mohamed Elhoseiny. Video ChatCaptioner: Towards enriched spatiotemporal descriptions, 2023.
- [3] Zhe Chen, Jiannan Wu, Wenhai Wang, Weijie Su, Guo Chen, Sen Xing, Muyan Zhong, Qinglong Zhang, Xizhou Zhu, Lewei Lu, Bin Li, Ping Luo, Tong Lu, Yu Qiao, and Jifeng Dai. Internvl: Scaling up vision foundation models and aligning for generic visual-linguistic tasks. arXiv preprint arXiv:2312.14238, 2023.
- [4] Zhe Chen, Weiyun Wang, Hao Tian, Shenglong Ye, Zhangwei Gao, Erfei Cui, Wenwen Tong, Kongzhi Hu, Jiapeng Luo, Zheng Ma, et al. How far are we to gpt-4v? closing the gap to commercial multimodal models with open-source suites. arXiv preprint arXiv:2404.16821, 2024.
- [5] Zesen Cheng, Sicong Leng, Hang Zhang, Yifei Xin, Xin Li, Guanzheng Chen, Yongxin Zhu, Wenqi Zhang, Ziyang Luo, Deli Zhao, and Lidong Bing. Videollama 2: Advancing spatial-temporal modeling and audio understanding in video-llms. arXiv preprint arXiv:2406.07476, 2024.
- [6] Rohan Choudhury, Koichiro Niinuma, Kris M. Kitani, and Laszlo A. Jeni. Zero-shot video question answering with procedural programs. arXiv preprint arXiv:2312.00937, 2023.
- [7] Jiwan Chung and Youngjae Yu. Long Story Short: a summarize-then-search method for long video question answering, 2023.
- [8] Machel Reid et al. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context. ArXiv, abs/2403.05530, 2024.
- [9] Yue Fan, Xiaojian Ma, Rujie Wu, Yuntao Du, Jiaqi Li, Zhi Gao, and Qing Li. Videoagent: A memory-augmented multimodal agent for video understanding. arXiv preprint arXiv:2403.11481, 2024.
- [10] Chaoyou Fu, Yuhan Dai, Yondong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, et al. Video-mme: The first-ever comprehensive evaluation benchmark of multi-modal llms in video analysis. arXiv preprint arXiv:2405.21075, 2024.
- [11] Chaoyou Fu, Haojia Lin, Zuwei Long, Yunhang Shen, Meng Zhao, Yifan Zhang, Shaoqi Dong, Xiong Wang, Di Yin, Long Ma, Xiawu Zheng, Ran He, Rongrong Ji, Yunsheng Wu, Caifeng Shan, and Xing Sun. Vita: Towards open-source interactive omni multimodal llm, 2024.
- [12] Bo He, Hengduo Li, Young Kyun Jang, Menglin Jia, Xuefei Cao, Ashish Shah, Abhinav Shrivastava, and Ser-Nam Lim. Ma-lmm: Memory-augmented large multimodal model for long-term video understanding, 2024.
- [13] Wenyi Hong, Weihan Wang, Qingsong Lv, Jiazheng Xu, Wenmeng Yu, Junhui Ji, Yan Wang, Zihan Wang, Yuxuan Zhang, Juanzi Li, Bin Xu, Yuxiao Dong, Ming Ding, and Jie Tang. CogAgent: A visual language model for GUI agents, 2023.
- [14] Gabriel Ilharco, Mitchell Wortsman, Ross Wightman, Cade Gordon, Nicholas Carlini, Rohan Taori, Achal Dave, Vaishaal Shankar, Hongseok Namkoong, John Miller, Hannaneh Hajishirzi, Ali Farhadi, and Ludwig Schmidt. Openclip, 2021. If you use this software, please cite it as below.
- [15] Md Mohaiminul Islam, Ngan Ho, Xitong Yang, Tushar Nagarajan, Lorenzo Torresani, and Gedas Bertasius. Video ReCap: Recursive captioning of hour-long videos. arXiv preprint arXiv:2402.13250, 2024.
- [16] Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Florian Bressand, Gianna Lengyel, Guillaume Lample, Lucile Saulnier, Lélio Renard Lavaud, Marie-Anne Lachaux, Pierre Stock, Teven Le Scao, Thibaut Lavril, Thomas Wang, Timothée Lacroix, and William El Sayed. Mistral 7b, 2023.
- [17] Albert Q. Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, Blanche Savary, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Emma Bou Hanna, Florian Bressand, Gianna Lengyel, Guillaume Bour, Guillaume Lample, Lélio Renard Lavaud, Lucile Saulnier, Marie-Anne Lachaux, Pierre Stock, Sandeep Subramanian, Sophia Yang, Szymon Antoniak, Teven Le Scao, Théophile Gervet, Thibaut Lavril, Thomas Wang, Timothée Lacroix, and William El Sayed. Mixtral of experts, 2024.
- [18] Peng Jin, Ryuichi Takanobu, Wancai Zhang, Xiaochun Cao, and Li Yuan. Chat-UniVi: Unified visual representation empowers large language models with image and video understanding, 2024.
- [19] Kumara Kahatapitiya, Kanchana Ranasinghe, Jongwoo Park, and Michael S Ryoo. Language repository for long video understanding. arXiv preprint arXiv:2403.14622, 2024.
- [20] Wonkyun Kim, Changin Choi, Wonseok Lee, and Wonjong Rhee. An image grid can be worth a video: Zero-shot video question answering using a vlm. arXiv preprint arXiv:2403.18406, 2024.
- [21] Dohwan Ko, Ji Soo Lee, Wooyoung Kang, Byungseok Roh, and Hyunwoo J. Kim. Large language models are temporal and causal reasoners for video question answering, 2023.
- [22] Bruno Korbar, Yongqin Xian, Alessio Tonioni, Andrew Zisserman, and Federico Tombari. Text-conditioned resampler for long form video understanding, 2024.

[23] Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Peiyuan Zhang, Yanwei Li, Ziwei Liu, and Chunyuan Li. Llava-onevision: Easy visual task transfer, 2024.
- [24] Jiapeng Li, Ping Wei, Wenjuan Han, and Lifeng Fan. Intentqa: Context-aware video intent reasoning. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 11963–11974, 2023.
- [25] KunChang Li, Yinan He, Yi Wang, Yizhuo Li, Wenhai Wang, Ping Luo, Yali Wang, Limin Wang, and Yu Qiao. VideoChat: Chat-centric video understanding, 2024.
- [26] Kunchang Li, Xinhao Li, Yi Wang, Yinan He, Yali Wang, Limin Wang, and Yu Qiao. Videomamba: State space model for efficient video understanding. arXiv preprint arXiv:2403.06977, 2024.
- [27] Kunchang Li, Yali Wang, Yinan He, Yizhuo Li, Yi Wang, Yi Liu, Zun Wang, Jilan Xu, Guo Chen, Ping Luo, Limin Wang, and Yu Qiao. MVBench: A comprehensive multi-modal video understanding benchmark, 2024.
- [28] Linjie Li, Yen-Chun Chen, Yu Cheng, Zhe Gan, Licheng Yu, and Jingjing Liu. HERO: Hierarchical encoder for video+language omni-representation pre-training, 2020.
- [29] Yunxin Li, Xinyu Chen, Baotain Hu, and Min Zhang. LLMs meet long video: Advancing long video comprehension with an interactive visual adapter in LLMs, 2024.
- [30] Bin Lin, Yang Ye, Bin Zhu, Jiaxi Cui, Munan Ning, Peng Jin, and Li Yuan. Video-llava: Learning united visual representation by alignment before projection, 2023.
- [31] Bin Lin, Bin Zhu, Yang Ye, Munan Ning, Peng Jin, and Li Yuan. Video-llava: Learning united visual representation by alignment before projection. arXiv preprint arXiv:2311.10122, 2023.
- [32] Ji Lin, Chuang Gan, and Song Han. Tsm: Temporal shift module for efficient video understanding. In Proceedings of the IEEE/CVF international conference on computer vision, pages 7083–7093, 2019.
- [33] Ji Lin, Hongxu Yin, Wei Ping, Yao Lu, Pavlo Molchanov, Andrew Tao, Huizi Mao, Jan Kautz, Mohammad Shoeybi, and Song Han. Vila: On pre-training for visual language models, 2023.
- [34] Kevin Lin, Faisal Ahmed, Linjie Li, Chung-Ching Lin, Ehsan Azarnasab, Zhengyuan Yang, Jianfeng Wang, Lin Liang, Zicheng Liu, Yumao Lu, Ce Liu, and Lijuan Wang. MMVID: Advancing video understanding with GPT-4V(ision), 2023.
- [35] Daizong Liu, Xiaoye Qu, Yinzhen Wang, Xing Di, Kai Zou, Yu Cheng, Zichuan Xu, and Pan Zhou. Unsupervised temporal video grounding with deep semantic clustering, 2022.
- [36] Haotian Liu, Chunyuan Li, Yuheng Li, Bo Li, Yuanhan Zhang, Sheng Shen, and Yong Jae Lee. Llava-next: Improved reasoning, ocr, and world knowledge, 2024.
- [37] Zuyan Liu, Yuhao Dong, Ziwei Liu, Winston Hu, Jiwen Lu, and Yongming Rao. Oryx mllm: On-demand spatial-temporal understanding at arbitrary resolution. arXiv preprint arXiv:2409.12961, 2024.
- [38] Haoyu Lu, Mingyu Ding, Nanyi Fei, Yuqi Huo, and Zhiwu Lu. Lgdn: Language-guided denoising network for video-language modeling, 2022.
- [39] Fan Ma, Xiaojie Jin, Heng Wang, Yuchen Xian, Jiashi Feng, and Yi Yang. Vista-LLaMA: Reliable video narrator via equal distance to visual tokens, 2023.
- [40] Muhammad Maaz, Hanoona Rasheed, Salman Khan, and Fahad Shahbaz Khan. Video-ChatGPT: Towards detailed video understanding via large vision and language models. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL 2024), 2024.
- [41] James MacQueen et al. Some methods for classification and analysis of multivariate observations. In Proceedings of the fifth Berkeley symposium on mathematical statistics and probability, pages 281–297. Oakland, CA, USA, 1967.
- [42] Karttikeya Mangalam, Raiymbek Akshulakov, and Jitendra Malik. Egoschema: A diagnostic benchmark for very long-form video language understanding. Advances in Neural Information Processing Systems, 36, 2024.
- [43] Juhong Min, Shyamal Buch, Arsha Nagrani, Minsu Cho, and Cordelia Schmid. MoReVQA: Exploring modular reasoning models for video question answering. arXiv preprint arXiv:2404.06511, 2024.
- [44] Shehan Munasinghe, Rusiru Thushara, Muhammad Maaz, Hanoona Abdul Rasheed, Salman Khan, Mubarak Shah, and Fahad Khan. Pg-video-llava: Pixel grounding large video-language models. arXiv preprint arXiv:2311.13435, 2023.
- [45] OpenAI. Gpt-4v(ision) system card, 2023.
- [46] OpenAI. GPT-4 technical report, 2023.
- [47] OpenAI. GPT-4o blog, 2024.
- [48] Maxime Oquab, Timothée Darcet, Théo Moutakanni, Huy Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel Haziza, Francisco Massa, Alaaeldin El-Nouby, Mahmoud Assran, Nicolas Ballas, Wojciech Galuba, Russell Howes, Po-Yao Huang, Shang-Wen Li, Ishan Misra, Michael Rabbat, Vasu Sharma, Gabriel Synnaeve, Hu Xu, Hervé Jegou, Julien Mairal, Patrick Labatut, Armand Joulin, and Piotr Bojanowski. Dinov2: Learning robust visual features without supervision, 2024.
- [49] Jongwoo Park, Kanchana Ranasinghe, Kumara Kahatapitiya, Wonjeong Ryoo, Donghyun Kim, and Michael S. Ryoo. Too many frames, not all useful:efficient strategies for long-form video qa, 2024.
- [50] Zhiwu Qing, Shiwei Zhang, Ziyuan Huang, Yi Xu, Xiang Wang, Mingqian Tang, Changxin Gao, Rong Jin, and Nong Sang. Learning from untrimmed videos: Self-supervised video representation learning with hierarchical consistency, 2022.
- [51] Kanchana Ranasinghe, Xiang Li, Kumara Kahatapitiya, and Michael S. Ryoo. Understanding long videos in one multi-modal language model pass, 2024.
- [52] Shuhuai Ren, Linli Yao, Shicheng Li, Xu Sun, and Lu Hou. TimeChat: A time-sensitive multimodal large language model for long video understanding, 2024.
- [53] Kate Sanders, Nathaniel Weir, and Benjamin Van Durme. TV-TREES: Multimodal entailment trees for neuro-symbolic video reasoning, 2024.

[54] Yuzhang Shang, Bingxin Xu, Weitai Kang, Mu Cai, Yuheng Li, Zehao Wen, Zhen Dong, Kurt Keutzer, Yong Jae Lee, and Yan Yan. Interpolating video-llms: Toward longer-sequence lmms in a training-free manner, 2024.
- [55] Xiaoqian Shen, Yunyang Xiong, Changsheng Zhao, Lemeng Wu, Jun Chen, Chenchen Zhu, Zechun Liu, Fanyi Xiao, Balakrishnan Varadarajan, Florian Bordes, Zhuang Liu, Hu Xu, Hyunwoo J. Kim, Bilge Soran, Raghuraman Krishnamoorthi, Mohamed Elhoseiny, and Vikas Chandra. Longvu: Spatiotemporal adaptive compression for long video-language understanding, 2024.
- [56] Enxin Song, Wenhao Chai, Guanhong Wang, Yucheng Zhang, Haoyang Zhou, Feiyang Wu, Haozhe Chi, Xun Guo, Tian Ye, Yanting Zhang, Yan Lu, Jenq-Neng Hwang, and Gaoang Wang. Moviechat: From dense token to sparse memory for long video understanding, 2024.
- [57] Quan Sun, Jinsheng Wang, Qiying Yu, Yufeng Cui, Fan Zhang, Xiaosong Zhang, and Xinlong Wang. EVA-CLIP-18B: Scaling clip to 18 billion parameters. arXiv preprint arXiv:2402.04252, 2024.
- [58] Dídac Surís, Sachit Menon, and Carl Vondrick. Vipergpt: Visual inference via python execution for reasoning. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 11888–11898, 2023.
- [59] Reuben Tan, Ximeng Sun, Ping Hu, Jui hsien Wang, Hanieh Deilamsalehy, Bryan A. Plummer, Bryan Russell, and Kate Saenko. Koala: Key frame-conditioned long video-LLM, 2024.
- [60] Jue Wang, Gedas Bertasius, Du Tran, and Lorenzo Torresani. Long-short temporal contrastive learning of video transformers, 2022.
- [61] Junke Wang, Dongdong Chen, Chong Luo, Xiyang Dai, Lu Yuan, Zuxuan Wu, and Yu-Gang Jiang. ChatVideo: A tracklet-centric multimodal and versatile video understanding system, 2023.
- [62] Jiawei Wang, Liping Yuan, Yuchen Zhang, and Haomiao Sun. Tarsier: Recipes for training and evaluating large video description models, 2024.
- [63] Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Yang Fan, Kai Dang, Mengfei Du, Xuancheng Ren, Rui Men, Dayiheng Liu, Chang Zhou, Jingren Zhou, and Junyang Lin. Qwen2-vl: Enhancing vision-language model’s perception of the world at any resolution. arXiv preprint arXiv:2409.12191, 2024.
- [64] Rui Wang, Dongdong Chen, Zuxuan Wu, Yinpeng Chen, Xiyang Dai, Mengchen Liu, Lu Yuan, and Yu-Gang Jiang. Masked video distillation: Rethinking masked feature modeling for self-supervised video representation learning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 6312–6322, 2023.
- [65] Shijie Wang, Qi Zhao, Minh Quan Do, Nakul Agarwal, Kwonjoon Lee, and Chen Sun. Vamos: Versatile action models for video understanding, 2023.
- [66] Xijun Wang, Junbang Liang, Chun-Kai Wang, Kenan Deng, Yu Lou, Ming Lin, and Shan Yang. Vila: Efficient video-language alignment for video question answering, 2024.
- [67] Xiaohan Wang, Yuhui Zhang, Orr Zohar, and Serena Yeung-Levy. VideoAgent: Long-form video understanding with large language model as agent. arXiv preprint arXiv:2403.10517, 2024.
- [68] Yi Wang, Kunchang Li, Yizhuo Li, Yinan He, Bingkun Huang, Zhiyu Zhao, Hongjie Zhang, Jilan Xu, Yi Liu, Zun Wang, et al. Internvideo: General video foundation models via generative and discriminative learning. arXiv preprint arXiv:2212.03191, 2022.
- [69] Yi Wang, Yinan He, Yizhuo Li, Kunchang Li, Jiashuo Yu, Xin Ma, Xinhao Li, Guo Chen, Xinyuan Chen, Yaohui Wang, Conghui He, Ping Luo, Ziwei Liu, Yali Wang, Limin Wang, and Yu Qiao. Internvid: A large-scale video-text dataset for multimodal understanding and generation, 2024.
- [70] Yi Wang, Kunchang Li, Xinhao Li, Jiashuo Yu, Yinan He, Guo Chen, Baoqi Pei, Rongkun Zheng, Jilan Xu, Zun Wang, et al. Internvideo2: Scaling video foundation models for multimodal video understanding. arXiv preprint arXiv:2403.15377, 2024.
- [71] Yuxuan Wang, Yueqian Wang, Pengfei Wu, Jianxin Liang, Dongyan Zhao, and Zilong Zheng. LSTP: Language-guided spatial-temporal prompt learning for long-form video-text understanding, 2024.
- [72] Ying Wang, Yanlai Yang, and Mengye Ren. LifelongMemory: Leveraging LLMs for answering queries in long-form egocentric videos, 2024.
- [73] Ziyang Wang, Yi-Lin Sung, Feng Cheng, Gedas Bertasius, and Mohit Bansal. Unified coarse-to-fine alignment for video-text retrieval. In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), pages 2816–2827, 2023.
- [74] Zhanyu Wang, Longyue Wang, Zhen Zhao, Minghao Wu, Chenyang Lyu, Huayang Li, Deng Cai, Luping Zhou, Shuming Shi, and Zhaopeng Tu. Gpt4Video: A unified multimodal large language model for lnstruction-followed understanding and safety-aware generation, 2023.
- [75] Yuetian Weng, Mingfei Han, Haoyu He, Xiaojun Chang, and Bohan Zhuang. Longvlm: Efficient long video understanding via large language models, 2024.
- [76] Chao-Yuan Wu, Yanghao Li, Karttikeya Mangalam, Haoqi Fan, Bo Xiong, Jitendra Malik, and Christoph Feichtenhofer. MeMViT: Memory-augmented multiscale vision transformer for efficient long-term video recognition, 2022.
- [77] Rujie Wu, Xiaojian Ma, Hai Ci, Yue Fan, Yuxuan Wang, Haozhe Zhao, Qing Li, and Yizhou Wang. Longvitu: Instruction tuning for long-form video understanding, 2025.
- [78] Wenhao Wu. Freeva: Offline mllm as training-free video assistant, 2024.
- [79] Zuxuan Wu, Caiming Xiong, Yu-Gang Jiang, and Larry S. Davis. Liteeval: A coarse-to-fine framework for resource efficient video recognition, 2019.
- [80] Fanyi Xiao, Kaustav Kundu, Joseph Tighe, and Davide Modolo. Hierarchical self-supervised representation learning for movie understanding, 2022.
- [81] Junbin Xiao, Xindi Shang, Angela Yao, and Tat-Seng Chua. Next-qa: Next phase of question-answering to explaining temporal actions. In Proceedings of the IEEE/CVF conference on

computer vision and pattern recognition, pages 9777–9786, 2021.
- [82] Junbin Xiao, Pan Zhou, Tat-Seng Chua, and Shuicheng Yan. Video graph transformer for video question answering, 2022.
- [83] Jiaqi Xu, Cuiling Lan, Wenxuan Xie, Xuejin Chen, and Yan Lu. Retrieval-based video language model for efficient long video question answering. arXiv preprint arXiv:2312.04931, 2023.
- [84] Mingze Xu, Mingfei Gao, Zhe Gan, Hong-You Chen, Zhengfeng Lai, Haiming Gang, Kai Kang, and Afshin Dehghan. Slowfast-llava: A strong training-free baseline for video large language models, 2024.
- [85] Zongxin Yang, Guikun Chen, Xiaodi Li, Wenguan Wang, and Yi Yang. DoraemonGPT: Toward understanding dynamic scenes with large language models (exemplified as a video agent), 2024.
- [86] Shoubin Yu, Jaemin Cho, Prateek Yadav, and Mohit Bansal. Self-chained image-language model for video localization and question answering. Advances in Neural Information Processing Systems, 36, 2024.
- [87] Abhay Zala, Jaemin Cho, Satwik Kottur, Xilun Chen, Barlas Oguz, Yashar Mehdad, and Mohit Bansal. Hierarchical video-moment retrieval and step-captioning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 23056–23065, 2023.
- [88] Bowen Zhang, Hexiang Hu, and Fei Sha. Cross-modal and hierarchical modeling of video and text. In Proceedings of the european conference on computer vision (ECCV), pages 374–390, 2018.
- [89] Ce Zhang, Taixi Lu, Md Mohaiminul Islam, Ziyang Wang, Shoubin Yu, Mohit Bansal, and Gedas Bertasius. A simple LLM framework for long-range video question-answering. arXiv preprint arXiv:2312.17235, 2023.
- [90] Hang Zhang, Xin Li, and Lidong Bing. Video-llama: An instruction-tuned audio-visual language model for video understanding, 2023.
- [91] Peiyuan Zhang, Kaichen Zhang, Bo Li, Guangtao Zeng, Jingkang Yang, Yuanhan Zhang, Ziyue Wang, Haoran Tan, Chunyuan Li, and Ziwei Liu. Long context transfer from language to vision. arXiv preprint arXiv:2406.16852, 2024.
- [92] Yuanhan Zhang, Bo Li, haotian Liu, Yong jae Lee, Liangke Gui, Di Fu, Jiashi Feng, Ziwei Liu, and Chunyuan Li. Llavanext: A strong zero-shot video understanding model, 2024.
- [93] Yue Zhao, Ishan Misra, Philipp Krähenbühl, and Rohit Girdhar. Learning video representations from large language models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 6586–6597, 2023.

# VIDEOTREE: Adaptive Tree-based Video Representation for LLM Reasoning on Long Videos

Supplementary Material

In this supplementary materials, we present the following: limitations (Sec. 7), additional quantitative results (Sec. 8), additional ablation study for VIDEOTREE framework (Sec. 9), the detailed algorithm for VIDEOTREE (Sec. 10), additional implementation details (Sec. 11), additional qualitative analysis (Sec. 12).

# 7. Limitations

Like all LLM-based video-reasoning systems (including dense sampling) our method is limited by the ability of the captioner to accurately capture the contents of sampled frames. However, our method's modular nature means that as captioners improve, we can easily include them into the VIDEOTREE framework; similarly, we can use increasingly strong LLMs as the reasoning backbone of VIDEOTREE. While VIDEOTREE is training-free, it includes a small number of hyperparameters. In Sec. 9, we ablate these hyperparameters, showing that VIDEOTREE outperforms the uniform-sampling baseline regardless of the choice of max depth and branch width. Thus, while better hyperparameters can benefit the method, even with sub-optimal settings VIDEOTREE outperforms the uniform baseline.

# 8. Additional Quantitative Results

# 8.1. Comparison with advanced VideoLLMs on EgoSchema and NExT-QA.

In Tab. 6, we compare VIDEOTREE with advanced VideoLLMs [5, 23, 55, 62, 68, 70] on EgoSchema and NExTQA benchmarks. Without any video-specific training, VIDEOTREE gets comparable performance on EgoSchema fullset and slightly worse results on NExT-QA results, comparison with the methods was trained on large-scale video data and massive GPU hours.

# 8.2. Additional evaluation benchmarks.

IntentQA Results. We report the IntentQA [24] results of VIDEOTREE and compare with existing methods. We first introduce IntentQA [24], which contains 4,303 videos and 16K multiple-choice question-answer pairs focused on reasoning about people's intent in the video. We perform a zero-shot evaluation on the test set containing 2K questions. The videos are more than 44s in average length. We compare our methods with both training-free [19, 20, 86, 89] and finetuned baseline [65, 82].

As shown in Tab. 7, our training-free VIDEOTREE approach achieves  $66.9\%$  zero-shot accuracy on the test set,

surpassing the existing training-free approaches LLoVi [89] with  $2.7\%$  improvements and even closing the gap with finetuned method Vamos [65]. This result shows that VIDEOTREE improves performance in answering questions about intent, which is challenging since intent understanding [24] requires the model to understand the various video contexts, including the immediate communicative context, the shared experience, and the commonsense.

|  Method | ES | NExT-QA  |
| --- | --- | --- |
|  InternVideo | 32.1 | -  |
|  Tarsier-34B | 61.7 | 79.2  |
|  VideoChat2 | 60.2 | 61.7  |
|  VideoLLaMA 2 | 63.9 | -  |
|  LLaVA-OV-72B | 62.0 | -  |
|  LongVU | 67.6 | -  |
|  Training-free Methods  |   |   |
|  VIDEOTREE (ours) | 61.1 | 75.6  |

Table 6. Comparison with advanced VideoLLMs on EgoSchema and NExT-QA benchmarks.

|  Method | Accuracy  |
| --- | --- |
|  Fine-tuned Method  |   |
|  VGT | 51.3  |
|  Vamos | 68.5  |
|  Training-free Methods  |   |
|  LangRepo | 59.1  |
|  SeViLA | 60.9  |
|  LLoVi | 64.0  |
|  IG-VLM | 64.2  |
|  VIDEOTREE (ours) | 66.9  |

Table 7. IntentQA Results

Video-MME Short and Medium Split Results. In Tab. 8, we test VIDEOTREE on the short and medium splits of Video-MME benchmark as well. We apply the recent LLaVA-OV-7B model [23] as the frame captioner. Specifically, VIDEOTREE achieves  $67.8\%$  and  $59.9\%$  on Video-MME short and medium split, a more than  $5.7\%$  and  $6.7\%$  improvement compared to LLoVi [89] and LongVA [91].

|  Model | V-MME Short/Med | MLVU-Avg  |
| --- | --- | --- |
|  LLoVi | 62.1/53.2 | 55.1  |
|  LongVA | 61.4/50.9 | 56.3  |
|  VIDEOTREE | 67.8/59.9 | 60.4  |

Table 8. Results on Video-MME (short and medium splits) and MLVU with LlaVA-OV-7B as captioner.

|  Caption Number | Avg LLM Calls | ES Subset Acc  |
| --- | --- | --- |
|  VideoAgent  |   |   |
|  6.4 | 10.2 | 58.4  |
|  8.4 | 10.2 | 60.2  |
|  11.0 | 9.0 | 57.4  |
|  VIDEOTREE (ours)  |   |   |
|  7.1 | 2.3 | 61.0  |
|  9.7 | 2.5 | 61.6  |
|  11.3 | 2.8 | 62.2  |

MLVU Results. In Tab. 8, we test VIDEOTREE on the MLVU validation set. We again use LLaVA-OV-7B [23] as the frame captioner. Results show that VIDEOTREE achieves a  $5.3\%$  and  $4.1\%$  gain over LLoVi [89] and LongVA [91], respectively.

# 9. Additional Ablation Study

In this section, we report additional ablation studies for VIDEOTREE framework. First, we ablate the LLM calls and vision encoder size for our method. Then, we show the effect of the different hyperparameter settings for VIDEOTREE. Finally, we analyze the effect of different VLM/LLM designs for VIDEOTREE.

LLM Calls. In Tab. 9, we report the number of average LLM calls of VIDEOTREE and compare with VideoAgent [67]. VIDEOTREE achieves better results on much less LLM calls under similar caption numbers (only about  $30\%$  LLM calls are needed). This is due to the adaptive and hierarchical structure of VIDEOTREE which could extracts more keyframes faster instead of searching one frame a time. This results highlight the advantage of the hierarchical nature of VIDEOTREE in both efficiency and effectiveness, comparing to the non-hierarchical approaches.

Visual Encoder. In Tab. 10, we study the effect of the visual encoder used in the visual clustering operation. We report the results of VIDEOTREE on three different scales

of visual encoder: OpenCLIP-B, OpenCLIP-G [14] and EVA-CLIP-8B [57] and compare to VideoAgent [67]  $^{2}$ . VIDEOTREE outperforms VideoAgent by an average of  $6.9\%$  across both encoders. Comparing different visual encoders ranging from 88M to 8B parameters, we see only a marginal drop in performance for VIDEOTREE as the visual encoders decrease in size, indicating that our approach generalizes well to much smaller vision encoders (i.e. only a  $0.2\%$  drop when going from 8B to 88M), making the model more efficient while maintaining strong performance. Additionally, we test the performance of a self-supervised vision encoder for VIDEOTREE. Specifically, we apply DINOv2-base [48] to VIDEOTREE and get  $64.2\%$  on EgoSchema subset, which is  $1.8\%$  lower than the same size of CLIP model.

Table 9. The comparison of average LLM calls for VIDEOTREE and VideoAgent [67] (estimated) under similar frame settings on EgoSchema subset. Results show that VIDEOTREE achieves better results on much less LLM calls.

|  Visual Encoder | Params | Method | Acc.  |
| --- | --- | --- | --- |
|  OpenCLIP-ViT-B | 88M | VideoAgent | -  |
|   |   |  VIDEOTREE | 66.0  |
|  OpenCLIP-ViT-G | 1B | VideoAgent | 59.2  |
|   |   |  VIDEOTREE | 66.2  |
|  EVA-CLIP-8B | 8B | VideoAgent | 59.4  |
|   |   |  VIDEOTREE | 66.2  |

Table 10. Testing different visual encoder design choices in VIDEOTREE. We also compare with VideoAgent[67] to show the effectiveness of our method.

|  Branch Width | ES Acc↑ | #Frame↓  |
| --- | --- | --- |
|  2 | 64.4 | 43.5  |
|  3 | 65.0 | 54.6  |
|  4 | 66.2 | 62.4  |
|  5 | 64.2 | 72.5  |
|  Uniform Baseline | 61.2 | 180  |

Table 11. The effect of different settings for branch width of VIDEOTREE. When the branch width is set to 4, VIDEOTREE achieves the best performance on the EgoSchema subset. Reducing the branch width makes the model more efficient while retaining performance, outperforming all existing approaches.

Hyperparameter Analysis. In Tab. 11, we study the effect of the branch width of the tree-based representation for the VIDEOTREE. The best performance is obtained when the branch width is set to 4. As with depth, excessive branch width reduces the VIDEOTREE performance due to the information overwhelming to the LLM; however, even with the

worst branch width setting, VIDEOTREE still outperforms the baseline.

In Tab. 12, we study the effect of the max breadth of the adaptive tree-based representation. The results indicate that even with a smaller max tree breadth, VIDEOTREE achieves good performance while using much fewer frames. Increasing the breadth generally increases performance, with the best performance when the max breadth is set to 32. However, having an excessive max breadth leads to worse results, suggesting that incorporating too much information in the adaptive tree-based representation limits the LLM reasoning ability. This links back to the intuition of having an efficient representation for the LLM reasoning over long videos.

In Tab. 13, we study the effect of the threshold on the number of highly relevant clusters, which controls the iterative process of the adaptive breadth expansion process. The best performance is obtained when the branch threshold is set to 4. Reducing the threshold improves the efficiency while retaining strong performance compared to the baseline results.

|  Max Breadth | ES Acc | #Frame  |
| --- | --- | --- |
|  8 | 63.0 | 26.9  |
|  16 | 64.0 | 49.0  |
|  32 | 66.2 | 62.4  |
|  64 | 63.2 | 94.6  |
|  Uniform Baseline | 61.2 | 180  |

Table 12. The effect of different settings for the max breadth of the first level of the tree. Results show that when the max breadth is set to 32, VIDEOTREE obtains the best performance. Reducing the max breadth improves efficiency while retaining performance.

|  Threshold | ES Acc | #Frame  |
| --- | --- | --- |
|  2 | 63.6 | 13.9  |
|  3 | 64.4 | 32.2  |
|  4 | 66.2 | 62.4  |
|  5 | 64.8 | 79.2  |
|  Uniform Baseline | 61.2 | 180  |

VLM Captioner. In Tab. 14, we compares the performance of the best captioner (LaViLA for EgoSchema and CogAgent for NExT-QA) with using a LLaVA-1.6-7B [36]

Table 13. The effect of different settings for the threshold on the number of highly relevant clusters. Results show that when the threshold is set to 4, VIDEOTREE obtains the best performance. Reducing the threshold improves efficiency while retaining performance.

|  Captioner | EgoSchema Sub | NExT-QA  |
| --- | --- | --- |
|  LLaVA-1.6-7B | 59.2 | 73.6  |
|  Best Model | 66.2 | 75.6  |

Table 14. Comparing accuracy with VIDEOTREE using the same captioner throughout (LLaVA1.6-7B) and best captioner for each benchmarks.

captioner everywhere. We observe a comparable performance on NExT-QA compared with the best captioner, while still outperforming all other existing methods in Sec. 5.1. We also observe a drop in performance on the EgoSchema subset while using LLaVA-1.6 captioner, this is likely due to a lack of egocentric data during LLaVA training, which is needed for strong performance on EgoSchema. In the future, we would like to see strong unified captioner that operate well across datasets; these would fit seamlessly into the VIDEOTREE framework, further boosting the performance. Additionally, we test the performance of the question-prompted captioner by adding the video query into the prompt of the LLaVA-1.6 captioner. The results show that on EgoSchema subset, VIDEOTREE with a question-prompted captioner achieves  $63.2\%$  accuracy,  $3.0\%$  lower than the direct captioner.

LLM Reasoner. We ablate the design choice of captioner and LLM for the VIDEOTREE framework in Tab. 15. With a better LLM, VIDEOTREE can achieve better performance on long video understanding tasks, indicating the potential VIDEOTREE to improve as its modules become more advanced. Notably, our GPT-3.5 variant substantially outperforms existing methods with the same LLM and standard QA prompts (VideoAgent [67]  $48.8\%$ , LLoVi [89]  $51.8\%$ ), achieving  $57.6\%$  accuracy on EgoSchema subset.

Tree structure. We first note that our ablation (Tab. 5,  $1.8\%$  improvements) highlights the importance of the tree structure to keyframe selection. To test its utility as a representation for the reasoner LLM, we conducted additional ablations, giving the reasoner a version of the tree's caption linearized in a top-down left-right traversal. On EgoSchema subset, this new version scores  $64.8\%$  while the temporal ordering one scores  $66.2\%$ ; thus, while the tree is key to keyframe selection, the reasoner benefits from temporal order in video tasks.

# 10. Detailed Algorithm

In Algorithm 1, we present the algorithm behind VIDEOTREE.

# Algorithm 1VIDEOTREE

Require: Video frames  $V$ , query  $Q$ , number of clusters  $k$ , threshold for the number of high-relevance cluster  $rele\_num\_thresh$ , maximum number of clusters allowed  $max\_breadth$ , branch width  $w$ , visual encoder  $E$ , LLM  $F_{llm}$ , captioner  $F_{vlm}$ , cluster information  $C$ , relevance score  $R$ , tree-based video representation  $Tree$

1:  $k\gets k\_init$
2: while  $k \leq \max\_breadth$  do
3:  $C\gets$  VisualClustering  $(E,V,k)$
4:  $Cap \gets$  ClusterCaptioning  $(F_{vlm}, V, C)$
5:  $R\gets$  RelevanceScoring  $(F_{llm},C,Q,Cap)$
6: if count  $(r\in R\mid r = high)\geq$  rele_num_thresh then
7: Tree  $\leftarrow$  Tree.append(C)
8: break
9: end if
10:  $k\gets k*2$
11: end while
12: for  $C_i \in C$  do
13:  $\hat{C}_i\gets$  DepthExpansion  $(E,C_i,R_i,w)$
14: Tree  $\leftarrow$  Tree.append  $(C_i)$
15: end for
16: Cap  $\leftarrow$  GetCaptions  $(F_{vlm}, V, Tree)$
17: pred_answer  $\leftarrow$  LLMReasoning  $(F_{llm}, Cap, Q)$
18: return pred_answer

$\triangleright$  Adaptive breadth expansion
$\triangleright$  First level of VIDEOTREE
$\triangleright$  Relevance-guided depth expansion
$\triangleright$  Adding hierarchy of VIDEOTREE
$\triangleright$  LLM Reasoning

|  Method | LLM | ES Acc  |
| --- | --- | --- |
|  LLoVi | GPT-3.5 | 51.2  |
|  VideoAgent | GPT-3.5 | 48.8  |
|  VIDEOTREE (Ours) | GPT-3.5 | 57.6  |
|  LLoVi | GPT-4 | 61.2  |
|  VideoAgent | GPT-4 | 60.2  |
|  VIDEOTREE (Ours) | GPT-4 | 66.2  |

Table 15. The effect of different design choices of the LLM Reasoner for VIDEOTREE.

# 11. Additional Implementation Details

Additional VIDEOTREE Implementation Details. For clustering, we use the kmeans_pytorch library. The hyper-parameter setting for max_breadth, max_depth, branch_width and rele_num_thresh on the EgoSchema and Video-MME benchmark is 32, 3, 4 and 4 and for NExTQA, we set the hyper-parameter as 8, 3, 2, and 3. The initial  $k$  depends on the average video length, and is set to 4 for NExT-QA and 8 for EgoSchema and VideoMME.

Lifelong Memory Reproduce Details. In Sec. 5.1, we report the main results of LifelongMemory [72] which is lower than the number than they reported in their paper. Here, we introduce our reproduce process in detail. For captions, since LifelongMemory authors do not provide the exact caption data/path, we directly utilize the same cap

tioner from VIDEOTREE method and all other existing works (LaViLA) and extract the captions by 0.5FPS according to LifelongMemory paper. We then use their code to run the experiments on EgoSchema, however, the results are low and we observed a low success rate of the QA process (only about  $80\%$  success samples). We then update their output format/process code, which boost performance by about  $10\%$  and get the results in Sec. 5.1, but still lower than their paper results. Thus, for fair comparison, we directly reported the reproduced results.

Prompt Details. We provide detailed prompts for the relevance scoring prompt in Tab. 16 and LLM reasoning prompt in Tab. 17 on the EgoSchema benchmark.

Experiments Compute Resources. All experiments are conducted on 4 (or less) NVIDIA-A6000 GPU and Azure Cloud APIs (for OpenAI models). The minimal GPU memory requirement is 24GB.

# 12. Additional Qualitative Analysis

Additional Visualization. In Fig. 5 we show another visualization from VIDEOTREE. Here, VIDEOTREE localizes a single key activity (embroidering a cloth) taking place in the video and dynamically expands its constituent frames to answer the question correctly using a minimal number of frames. As shown in Figs. 4 and 5, the chosen keyframe distribution depends on the query: general queries yield sparser keyframes that extend to distant parts of the video. Queries with detailed actions/objects yield more concen

![img-4.jpeg](images/5.jpeg)
Figure 5. Qualitative examples of VIDEOTREE keyframes and captions selection. Red options are answered wrongly with uniformly sampled frames. Green options are answered correctly by VIDEOTREE. Best viewed in color.

trated keyframes.

Failure Case. We provide the qualitative visualization of a failure case in Fig. 6. Here, we find that the failure was due to the following factors: A) The video had little scene change and multiple similar repeated actions (washing dishes). B) As a result, when VIDEOTREE expands down to more fine-grained details, the captioners give detailed description that contain some hallucinations. These captions miss the correct higher-level keyword (dish) in the selected captions. With stronger captioners, this failure case could potentially be resolved.

Human study. We conduct a human study on the accuracy of the keyframe scoring module to measure the quality of the LLM-based keyframe selection. Specifically, we ask a human annotator to judge the relevance of all 1st-level keyframes to the query, and we compare these decisions to the GPT4-based score used to evaluate this feature in VIDEOTREE. On 345 keyframes from 20 EgoSchema videos, results show that the GPT4-based keyframe scoring achieves  $90.7\%$  agreement with our human annotator, suggesting it captures human preferences well.

Table 16. VIDEOTREE with relevance scoring prompt on EgoSchema.

|  User You are presented with a textual description of a first view video clip, it consists of about caption_number frame captions sparsely sampled from the video (#C means the first person view, and #O indicates another). The ultimate goal is to answer a question related to this video, choosing the correct option out of five possible answers. It is crucial that you imagine the visual scene as vividly as possible to enhance the accuracy of your response. After selecting your answer, rate your confidence level in this choice on a scale from 1 to 100, where 1 indicates low confidence and 100 signifies high confidence. Please provide a concise one-sentence explanation for your chosen answer. If you are uncertain about the correct option, select the one that seems closest to being correct. Meanwhile, could you provide a relevance score for each frame caption to evaluate their relevance with the query-answering process. The score is between 1,2,3, where 1 indicates low relevance and 3 signifies high relevance. Please return the relevance score in the format of a list of caption_number scores. Examples: Examples Description: Captions Question: Question Options: A: Option-A. B: Option-B. C: Option-C. D: Option-D. E: Option-E. The prediction, explanation, confidence and frame relevance are (please response in the format of 'prediction:, explanation:, confidence:, frame relevance:')  |
| --- |
|  Assistant prediction, explanation, confidence, frame relevance  |

# User

You are presented with a textual description of a first view video clip, it consists of frame captions sparsely sampled from the video (#C means the first person view, and #O indicates another). The ultimate goal is to answer a question related to this video, choosing the correct option out of five possible answers.

It is crucial that you imagine the visual scene as vividly as possible to enhance the accuracy of your response. After selecting your answer, rate your confidence level in this choice on a scale from 1 to 100, where 1 indicates low confidence and 100 signifies high confidence. Please provide a concise one-sentence explanation for your chosen answer. If you are uncertain about the correct option, select the one that seems closest to being correct.

Examples: Examples

Description: Captions

Question: Question

Options: A: Option-A. B: Option-B. C: Option-C. D: Option-D. E: Option-E.

The prediction, explanation, and confidence is (please response in the format of 'prediction:, explanation: ,confidence:')

# Assistant

prediction, explanation, confidence

![img-5.jpeg](images/6.jpeg)
Figure 6. Failure case of VIDEOTREE.