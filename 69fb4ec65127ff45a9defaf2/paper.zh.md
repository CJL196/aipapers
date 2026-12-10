# Seedance 2.0：推动视频生成应对世界复杂性

# 字节跳动种子

# 1 引言

视频生成模型已经成为现代数字内容基础设施和生成式人工智能生态系统的核心技术，在专业内容制作和面向消费者的创意场景中被迅速广泛采用。经过多年的迭代研究和工程优化，字节跳动的Seed团队构建了完整的生成媒体技术堆栈—— 包括之前的Seedance视频生成系列、Seedream图像生成和编辑系列、Seed-VL多模态视觉-语言模型以及其他关键组件，这些技术现已广泛整合进我们的庞大产品生态系统，支持亿级日活跃用户的视频生成服务。在此工作中，我们推动了视频生成技术的前沿，进行了显著的范式转变：从生成可控性有限的短视频剪辑，转向强大且高度可控的视频合成，原生支持多样化的控制信号。这一行业趋势推动了Seedance 2.0的发展，该新模型专门设计以提供增强的生成质量和丰富的多模态可控性，适用于大规模创意引擎平台。Seedance 2.0是一种新的原生多模态音视频生成模型，于2026年2月初在中国正式发布。与其前身Seedance 1.0和1.5 Pro相比，Seedance 2.0采用统一、高效的大规模架构进行多模态音视频联合生成。这使其能够支持四种输入模态：文本、图像、音频和视频，通过整合业内最全面的多模态内容参考和编辑能力。它在视频和音频生成的所有关键子维度上都实现了实质性的、全面的改进。在专家评估和公众用户测试中，该模型的表现已达到该领域领先水平。Seedance 2.0在其多模态框架内配备了一整套多模态参考和编辑能力，支持独立和组合任务，包括主体控制、运动操控、风格转移、特效设计和创意内容生成，以及视频扩展。这套能力使得该模型适用于多种创意制作场景。该模型在满足复杂指令的准确性和运动表现的稳定性方面表现出色，使其能够适应更复杂的制作工作流程。结合其原生的专业多镜头叙事能力、生动的运动和面部表情细节以及提升的帧间一致性，该模型在实际生产环境中达到竞争性的可用率。Seedance 2.0支持直接生成时长为4到15秒的音视频内容，原生输出分辨率为480p和720p。对于作为参考的多模态输入，其当前开放平台支持最多3个视频剪辑、9张图像和3个音频剪辑。此外，我们还提供Seedance 2.0 Fast版本，这是一个加速变体，旨在提升低延迟场景下的生成速度。Seedance 2.0在其基础生成能力和多模态生成性能方面实现了显著改进，为最终用户带来了增强的创意体验。其关键模型能力如下。真实复杂性的生成。Seedance 2.0在生成质量上取得了显著提升，尤其是在人体运动建模方面，相较于之前的版本，提供了显著增强的自然性、时间一致性和物理合理性。它能够合成时间精确、复杂的交互场景，高保真度地遵循现实运动规律，从而有效减轻了近期视频生成模型中常见的伪影。在详细特写镜头中，生成的帧展现了高度真实的细节和严谨的一致性——无论是光线折射的细微变化，还是角色与环境之间的自然、流畅的互动——都与真实世界的实拍画面视觉保真度非常接近。凭借强大的运动稳定性和物理一致性，该模型在多主体交互和复杂运动场景中表现出色，其可用率明显高于近期商业模型。

强大的多模态能力。首先，Seedance 2.0 接受综合的多模态参考输入，允许您结合文本、图像、视频和音频来源。该模型能够准确解读多模态输入内容，并生成参考用户指定元素的输出，包括画面构图、电影设计、动作节奏和声学特征，以符合用户指令。它还可以直接参考基于文本的故事板，增强传统视频生成工作流程的灵活性，拓展创作自由度。其次，Seedance 2.0 在视频生成中具有显著提高的可控性。它展现出强大的指令跟随性能，准确生成指定内容，并在处理复杂剧本、大量角色互动和精细化动作描述时维持一致的主体身份保留。同时，该模型展现了基本的导演和摄影推理能力，使其能够自主规划镜头顺序并设计视觉呈现模板。此外，Seedance 2.0 引入了新的视频编辑功能，可以对指定的片段、角色、动作或情节元素进行有针对性的修改。它还提供视频延续功能，生成与用户提示一致的连续镜头，支持从头生成新视频和对现有镜头的无缝扩展。 高保真音视频生成。Seedance 2.0 具有双耳音频功能，能够同步生成高保真沉浸式声音。它配备了升级版音频生成模块，集成了双耳音频技术，支持高保真、沉浸式声音生成。该模型支持音频内容的多轨同步输出，包括背景音频、环境音效和角色旁白，并与生成镜头的视觉节奏精确对齐。模型生成的音频内容具有高度自然的声音设计，忠实再现微妙的自然环境声音，以增强场景的沉浸感。结合严格的视听时间控制，该模型确保音轨与视觉动作之间的紧密同步，为专业级音视频内容创作提供强大支持。 在生产场景中的应用。它表现出强大的跨场景适应能力，降低了专业内容制作的门槛。为了应对视频内容制作的多样化需求，Seedance 2.0 展现出高跨场景适应性。在商业广告、电影和电视视觉特效、游戏动画以及解说视频等多种用例中，提供高质量的生成结果。通过用 AI 生成替代复杂的视觉特效制作和现场拍摄工作流程，Seedance 2.0 可以显著降低制作成本，缩短专业音视频内容的制作周期，帮助创作者和企业实现创意构想。从 Seedance 1.5 实现的音视频同步生成到 Seedance 2.0 建立的统一多模态音视频联合生成框架，Seedance 系列始终围绕统一的架构构建，核心承诺是高保真地重构真实世界的复杂性。我们承认 Seedance 2.0 仍然不完美，其生成输出仍有改进的空间。未来，我们将继续深入探索生成模型与物理世界之间的深度对齐，推进对真实世界动态的准确建模，加深对物理和语义规则的理解，使技术更好地服务于每位创作者。安全是我们工作的核心考虑。在模型迭代生命周期中，我们实施了结构化安全评估框架，并持续努力评估和降低潜在风险，旨在支持负责任、合规和伦理一致的发展。我们邀请读者探索 Seedance 2.0 的能力。 Seedance 2.0 目前可以在 Doubao1、Jimeng2 和火山引擎上访问，模型 ID 为：doubao-seedance-2-0-260128。 该模型可以在 https://www.volcengine.com/experience/ark?mode $=$ vision& modelId $\equiv$ doubao-seedance-2-0-260128&tab $=$ GenVideo 访问。更多细节请见官方网站：https://seed.bytedance.com/seedance2_0。

# 2 评估

# 2.1 概述

为了客观和全面地评估Seedance 2.0在多模态场景中的整体能力，我们的团队与媒体行业的专家合作，建立了一套综合评估基准和相应的评估协议。该基准涵盖音视频生成、基于参考生成和视频编辑场景。此次评估重点关注模型在核心维度上的表现：多模态基于参考的生成、复杂音视频指令跟随、复杂运动稳定性、专业的电影语言表达、音视频表现力和视听综合对齐。如图1所示，Seedance 2.0在文本转视频（T2V）、图像转视频（I2V）和参考转视频（R2V）任务中的各评估维度上都取得了最高分，展现出在当前竞争模型中的全面领先表现。

![](images/1.jpg)  
Figure1 Overall performance comparison across T2V, I2V, and R2V tasks. Seedance 2.0 achieves comprehensive leading performance over all competing models across every evaluated dimension inal three generation tasks.

文本到视频和图像到视频评估。在视频生成任务中，Seedance 2.0 在行业中展现出了具有竞争力的领先性能。在运动稳定性、指令遵循能力和视觉美学方面取得了显著改进。该模型有效减轻了常见的结构性不准确和视觉伪影，生成平滑且细腻的复杂动作。它能够准确呈现高张力的大规模动作和细微的微表情，同时支持专业水平的组合镜头运动和叙事节奏控制。对于长脚本和开放式指令，该模型能够作出适当回应并提供合理的生成输出。同时，生成的视频展现了显著的电影美学，具有良好渲染的物体纹理、照明和构图，以及服装、化妆和道具设计。在音频领域，Seedance 2.0 维持了强劲的性能，并在音频表现力方面有显著改进。其双声道音频输出呈现出丰富且细腻的层次，并能生成与提示描述的上下文相符的音效或旋律。与前一版本相比，该模型提供了增强的视听一体化体验，对话、音效、背景音频与视觉内容之间的对齐更加紧密。同时，在中国方言、传统戏曲和唱歌场景的指令遵循准确性方面有了显著提升。 多模态参考基础生成评估。Seedance 2.0 在基于参考的生成任务中实现了具有竞争力的综合表现。该模型支持更全面的参考基础任务，涵盖多种创意场景，包括多模态参考基础生成、视频编辑和视频续集。同时，它在对参考内容的理解深度和响应准确性方面显示出优势。具体而言，在视频编辑任务中，Seedance 2.0 相较于同类模型提供了更完整的指令遵循和更具照片现实感的视觉输出。在生成一致性方面，该模型在主体外观和声音还原方面表现良好，尤其在保持动作逻辑、特定风格和情节叙述的参考一致性方面有显著优势。尽管具备这些优势，但在多主体一致性、文本还原准确性和复杂编辑任务的性能方面仍有优化空间。 我们在三项生成任务—T2V（文本到视频）、I2V（图像到视频）和R2V（参考到视频）—上评估了 Seedance 2.0，并与当前商业视频生成模型进行了对比。Seedance 2.0 在每项任务的所有视频和音频维度中都排名第一。在视频方面，主要进展包括：（1）稳定性——变形和结构性问题较少；复杂动作流畅；多语言文本生成和保留能力相对较强。（2）生动性——运动、战斗等高幅度动作带来强大的动感；面部表情和目光情感引人入胜；该模型可制作专业级别的镜头运动、动态编辑和叙事节奏。（3）指令遵循——长脚本提示被合理精确地执行，多镜头和多角度指令被准确跟随，开放式提示得到适当的创意解读；支持多种艺术风格；在I2V中，参考图像中的特定艺术风格被保留，同时调整主体运动以进行匹配。（4）视觉真实感——对象材质看起来真实，照明、构图和角色纹理显著改善，服装和道具设计更加精致。在音频方面：（1）表现力——音频细致且层次丰富，支持双声道；旋律和音调与提示上下文相匹配，音频维度增强了视频的情感影响。（2）视听同步——嘴型动作与视觉同步，对话、音效和背景音频良好对齐，音频与视频之间的节拍匹配较强。（3）音频指令遵循——中国方言（四川、东北、粤语）、戏曲和唱歌相比前一版本有显著改善；唱歌、说唱和乐器表演一致，旋律根据提示上下文进行调整。仍需改进的领域包括：小的变形伪影、边缘情况下的运动可能性、高频视觉噪声、音频失真与噪声，以及多声道场景中的对齐错误。以下各小节将呈现每项任务的详细结果。

# 2.2 评估框架

为了将模型准备好进行生产部署，我们将评估框架升级到 SeedVideoBench 2.0。新版本增加了多模态生成、叙事质量和多语言覆盖范围，并改进了音频表现力的评估方法。同时，我们还邀请了广告和游戏制作领域的专家评估人员来提供主观评分，重点关注叙事和美学质量。

# 2.2.1 SeedVideoBench 2.0

两个主要变化定义了新的框架。首先，引入了一个多模态任务评估系统，正式定义了多模态任务的跟踪和生成一致性，同时也涵盖了多模态设置下的基线生成质量（提示跟踪、运动质量）。其次，我们将评估分为客观和主观两个部分。客观指标如运动稳定性——使用自动化流程。主观指标如美学——通过盲评专家审查。我们还进行了一项真实感研究：评估者试图区分Seedance 2.0的输出与真实视频片段。结果反馈到我们的美学调整过程中。多模态任务评估模块和叙事评估模块与之前版本相比变化最大。多模态任务跟踪衡量跨参考、推理和扩展场景中的指令跟踪准确性，具体细分为数十种精细任务类型（主体身份、运动、风格等）。大多数模型的多模态覆盖能力有限，这使用户通过反复试验探测能力边界；这些问题明确指出了评估的价值所在：参考任务：主体、运动、视觉效果和风格参考生成。编辑任务：主体、风格、场景和音频内容编辑。扩展任务：情节延续和无缝扩展，包括时间线上的前向和后向延伸。组合任务：配对评估与真实工作流程匹配——例如，用参考图像替换视频主体（参考+编辑结合）。一致性衡量生成内容与参考输入的匹配程度（参考对齐）及编辑过程中未编辑区域的保留程度（编辑一致性）。我们构建了覆盖主体、运动、场景、风格和音频的专业数据集，样本分布经过调优，以最小化小型评估预算下的方差。在视频指标方面，SeedVideoBench 1.5已经追踪了生动性；版本2.0在现有生动性和美学维度的基础上增加了更细致的叙事质量指标。不同于运动质量的客观测量，叙事质量本质上是主观的——它询问整体叙事是否连贯，角色表演和视觉效果是否具有情感分量，以及美学选择是否与内容相符。我们从三个子维度进行评估：电影语言：摄影是否支持故事？我们评估镜头逻辑和表现力，寻找冗余覆盖、交叉轴（180度规则违反）、镜头大小不匹配和节奏不均等问题。情节设计：模型能否从模糊或简短的提示中生成既连贯又引人入胜的内容？ 风格美学：视觉效果是否经过精心设计？这包括照明、构图、构图和色彩分级，以及角色、服装、道具和布景是否在美学上协调。除非另有说明，以下部分报告的所有评估结果均使用Seed VideoBench 2.0获得。

# 2.2.2 Arena.Al 结果

![](images/2.jpg)  
Figure 2 Leaderboards on Arena.AI (Accessed: April 8, 2026, Eastern Time).

Arena（前身为LMArena）[2]是由加州大学伯克利分校的研究人员创建的一个社区驱动的平台，通过真实用户的偏好评估AI模型。在视频生成方面，用户会看到两个匿名模型的输出并进行并排比较，投票选择他们更喜欢的一个，从而生成一个符合Elo体系的排行榜，反映大规模真实的人类判断。与依赖于FVD或CLIPScore等指标的自动化基准不同，Arena捕捉到的整体人类偏好涵盖了视觉质量、运动真实性、时间连贯性和提示符合度，并在一个统一的排名中体现。

如图2所示，我们的Dreamina Seedance 2.0 720p在文本到视频（Text-to-Video）和图像到视频（Image-to-Video）排行榜上均排名第一，Elo分数分别为1450（$\pm$ 15）和1449（$\pm$ 11）。在文本到视频（图2a）中，它领先第二名的veo-3.1-audio-1080p达79分；在图像到视频（图2b）中，它领先grok-imagine-video-720p达29分。值得注意的是，该模型在720p分辨率下取得了这些成绩，超越了在1080p下运行的竞争对手，这表明我们在运动动态和视觉一致性方面的改进相比于单纯的分辨率更具感知重要性。两个排行榜上的排名跨度为1←→1，表明在评估维度中始终保持顶尖表现。这些结果补充了我们的SeedVideoBench2.0发现，证明在客观指标上观察到的增益直接转化为更强的用户偏好。

# 2.3 基于 SeedVideoBench 2.0 的文本到视频评估

# 2.3.1 总体结果

表1 T2V在六个维度上的总体评估结果（评分范围15分）。

<table><tr><td>Model</td><td>Motion</td><td>Video Prompt Following</td><td>Aesthetics</td><td>Audio Qualy</td><td>Audio-Visual Sync</td><td>Audio Prompt Following</td></tr><tr><td>Kling 2.6 [10]</td><td>2.72</td><td>2.39</td><td>3.21</td><td>2.46</td><td>2.67</td><td>2.00</td></tr><tr><td>Kling 3.0 [12]</td><td>3.10</td><td>2.78</td><td>3.36</td><td>2.74</td><td>2.78</td><td>2.54</td></tr><tr><td>Sora2 Pro [14]</td><td>2.69</td><td>2.81</td><td>2.82</td><td>2.76</td><td>2.65</td><td>2.92</td></tr><tr><td>Veo3.1 [8]</td><td>2.73</td><td>2.59</td><td>2.88</td><td>2.62</td><td>2.54</td><td>2.24</td></tr><tr><td>Seedance 1.5 [16]</td><td>2.39</td><td>2.59</td><td>3.19</td><td>2.88</td><td>2.91</td><td>2.69</td></tr><tr><td>Seedance 2.0</td><td>3.75</td><td>3.43</td><td>3.67</td><td>3.63</td><td>3.75</td><td>3.56</td></tr></table>

表2 T2V 在六个评估维度上的可用性、满意度和愉悦度评分。

<table><tr><td></td><td>Motion Quality</td><td>Video Prompt Following</td><td>Aesthetics</td><td>Audio Quality</td><td>Audio-Visual Sync</td><td>Audio Prompt Following</td></tr><tr><td colspan="7">Usability Rate (score ≥ 3)</td></tr><tr><td>Kling 2.6 [10]</td><td>70.55%</td><td>41.72%</td><td>90.80%</td><td>45.98%</td><td>58.04%</td><td>29.02%</td></tr><tr><td>Kling 3.0 [12]</td><td>82.82%</td><td>58.90%</td><td>91.10%</td><td>66.52%</td><td>66.96%</td><td>54.02%</td></tr><tr><td>Sora2 Pro [14]</td><td>65.08%</td><td>62.54%</td><td>63.17%</td><td>66.82%</td><td>59.35%</td><td>63.08%</td></tr><tr><td>Veo3.1 [8]</td><td>67.13%</td><td>53.63%</td><td>74.39%</td><td>60.51%</td><td>54.36%</td><td>37.44%</td></tr><tr><td>Seedance 1.5 [16]</td><td>46.93%</td><td>54.29%</td><td>96.93%</td><td>82.59%</td><td>69.64%</td><td>56.70%</td></tr><tr><td>Seedance 2.0</td><td>97.55%</td><td>84.97%</td><td>96.32%</td><td>93.75%</td><td>93.30%</td><td>83.93%</td></tr><tr><td colspan="7">Satisfaction Rate (score ≥ 4)</td></tr><tr><td>Kling 2.6 [10]</td><td>3.99%</td><td>9.20%</td><td>29.75%</td><td>2.75%</td><td>18.75%</td><td>8.04%</td></tr><tr><td>Kling 3.0 [12]</td><td>28.22%</td><td>21.47%</td><td>43.56%</td><td>9.59%</td><td>15.18%</td><td>17.86%</td></tr><tr><td>Sora2 Pro [14]</td><td>6.98%</td><td>22.54%</td><td>20.00%</td><td>9.81%</td><td>19.16%</td><td>31.78%</td></tr><tr><td>Veo3.1 [8]</td><td>6.57%</td><td>12.11%</td><td>13.84%</td><td>4.10%</td><td>13.33%</td><td>14.87%</td></tr><tr><td>Seedance 1.5 [16]</td><td>1.23%</td><td>12.27%</td><td>21.78%</td><td>5.36%</td><td>25.45%</td><td>25.45%</td></tr><tr><td>Seedance 2.0</td><td>67.18%</td><td>51.23%</td><td>61.66%</td><td>62.05%</td><td>68.30%</td><td>57.94%</td></tr><tr><td colspan="7">Delight Rate (score = 5)</td></tr><tr><td>Kling 2.6 [10]</td><td>0.00%</td><td>0.31%</td><td>1.53%</td><td>0.00%</td><td>1.34%</td><td>0.45%</td></tr><tr><td>Kling 3.0 [12]</td><td>0.61%</td><td>2.76%</td><td>1.53%</td><td>0.00%</td><td>1.34%</td><td>2.23%</td></tr><tr><td>Sora2 Pro [14]</td><td>0.00%</td><td>2.86%</td><td>0.63%</td><td>0.00%</td><td>0.47%</td><td>11.68%</td></tr><tr><td>Veo3.1 [8]</td><td>0.00%</td><td>0.69%</td><td>0.35%</td><td>0.00%</td><td>0.00%</td><td>0.51%</td></tr><tr><td>Seedance 1.5 [16]</td><td>0.00%</td><td>0.31%</td><td>0.00%</td><td>0.00%</td><td>1.79%</td><td>1.79%</td></tr><tr><td>Seedance 2.0</td><td>10.43%</td><td>8.28%</td><td>9.20%</td><td>6.70%</td><td>13.84%</td><td>26.92%</td></tr></table>

表1总结了T2V的结果。Seedance 2.0在所有六个维度上均排名第一，是唯一一个在每个维度上均超过3.4的模型，平均提高了0.86分，相较于Seedance 1.5 [16]，在运动质量上获得最大增幅 (+1.36)。在运动质量和音视频同步方面，Seedance 2.0达到3.75，至少领先第二名0.65分。音频维度是竞争对手最薄弱的地方——大多数模型的得分低于2.9，而Seedance 2.0在所有三个音频维度上均超过3.5。在竞争对手中，Kling 3.0 [12]整体平衡性最佳，Sora 2 Pro [14]在提示跟随方面表现突出，而Veo 3.1 [8]在音频表现上较弱。

表2中的可用性分析进一步明确了这一情况。Seedance 2.0 是唯一在所有维度上可用性超过 $8 3 \%$ 的模型，其中运动质量达到 $9 7 . 5 5 \%$。更具说服力的是，Seedance 2.0 在每个维度上的满意度均超过 $5 1 \%$，其大多数输出评分达到4分或以上，而没有任何竞争者在任何单一维度上超过 $4 4 \%$。在音频方面差距尤为明显：音频质量满意度为 $6 2 . 0 5 \%$，而所有竞争者均低于 $1 0 \%$，音视频同步满意度达到 $6 8 . 3 0 \%$，而竞争者最高为 $2 5 . 4 5 \%$。在愉悦水平（5分）上，只有Seedance 2.0 产生了任何愉悦评分的音频质量输出（6.70%），其音频提示的愉悦评分率为 26.92%，远超第二名的 Sora 2 Pro（11.68%）。

![](images/3.jpg)  
(a) Ad Scene

![](images/4.jpg)

![](images/5.jpg)  
(b) Fiction Scene

![](images/6.jpg)  
(d) Consumer Effects Scene

![](images/7.jpg)  
Figure 3 T2V performance comparison across six scenarios.

![](images/8.jpg)  
(f) Basic Scene

# 2.3.2 动作质量

表3 T2V 细微运动评估结果在各领域类别中的表现。评分范围为 5，越高表示性能越好。

<table><tr><td>Category</td><td>Kling 2.6 [10]</td><td>Kling 3.0 [12]</td><td>Sora2 Pro [14]</td><td>Veo3.1 [8]</td><td>Seedance 1.5 [16]</td><td>Seedance 2.0</td></tr><tr><td>Holidays / Festivals</td><td>2.57</td><td>2.57</td><td>2.69</td><td>3.00</td><td>2.71</td><td>3.29</td></tr><tr><td>Consumer Visual Effects</td><td>2.64</td><td>3.00</td><td>2.77</td><td>2.82</td><td>2.43</td><td>3.71</td></tr><tr><td>Counter-Reality Instructions</td><td>2.86</td><td>3.00</td><td>2.67</td><td>3.00</td><td>3.00</td><td>3.71</td></tr><tr><td>Cinematic Visual Effects</td><td>3.00</td><td>3.00</td><td>2.57</td><td>2.82</td><td>2.57</td><td>3.79</td></tr><tr><td>Same-Type Interaction</td><td>2.57</td><td>3.29</td><td>2.64</td><td>2.62</td><td>2.29</td><td>3.79</td></tr><tr><td>Cross-Type Interaction</td><td>2.79</td><td>3.14</td><td>2.79</td><td>2.77</td><td>2.43</td><td>3.57</td></tr><tr><td>Group Coordinated Motion</td><td>2.71</td><td>3.29</td><td>2.57</td><td>2.33</td><td>2.57</td><td>3.29</td></tr><tr><td>Advanced Camera Movement</td><td>3.00</td><td>3.23</td><td>2.58</td><td>2.80</td><td>2.31</td><td>3.77</td></tr><tr><td>Special Camera Shots</td><td>2.85</td><td>3.08</td><td>2.75</td><td>2.64</td><td>2.08</td><td>3.92</td></tr><tr><td>Editing Rhythm</td><td>2.86</td><td>3.14</td><td>2.93</td><td>2.69</td><td>2.43</td><td>4.21</td></tr><tr><td>Combined Shot Instructions</td><td>2.86</td><td>3.00</td><td>2.29</td><td>2.67</td><td>2.29</td><td>3.86</td></tr><tr><td>Physical Feedback</td><td>2.69</td><td>3.00</td><td>2.69</td><td>2.83</td><td>1.69</td><td>3.46</td></tr><tr><td>Physical Phenomena</td><td>2.46</td><td>3.08</td><td>2.77</td><td>2.58</td><td>2.23</td><td>3.38</td></tr><tr><td>Natural Phenomena</td><td>2.56</td><td>3.11</td><td>2.78</td><td>2.57</td><td>2.00</td><td>3.78</td></tr><tr><td>Text Overlay</td><td>2.46</td><td>2.85</td><td>2.64</td><td>2.67</td><td>2.38</td><td>3.69</td></tr><tr><td>Short Text</td><td>3.00</td><td>3.14</td><td>3.00</td><td>2.67</td><td>2.57</td><td>3.71</td></tr><tr><td>Creative Text</td><td>2.43</td><td>2.86</td><td>2.86</td><td>2.83</td><td>2.57</td><td>3.57</td></tr><tr><td>Long Script</td><td>3.00</td><td>3.29</td><td>2.57</td><td>2.83</td><td>2.57</td><td>3.57</td></tr><tr><td>Abstract Challenges</td><td>3.00</td><td>3.57</td><td>3.33</td><td>2.57</td><td>2.57</td><td>4.00</td></tr><tr><td>Multi-Entity Feature Match</td><td>3.00</td><td>3.43</td><td>3.00</td><td>2.50</td><td>2.29</td><td>4.43</td></tr><tr><td>Knowledge Assessment</td><td>2.62</td><td>3.38</td><td>2.62</td><td>2.91</td><td>2.62</td><td>3.69</td></tr><tr><td>Compound Multi-Instructions</td><td>2.57</td><td>2.86</td><td>2.29</td><td>2.40</td><td>2.57</td><td>3.71</td></tr><tr><td>Surreal Motion</td><td>2.43</td><td>2.86</td><td>2.00</td><td>2.43</td><td>2.43</td><td>3.71</td></tr><tr><td>Intense Sports Motion</td><td>2.43</td><td>2.86</td><td>2.21</td><td>2.43</td><td>2.00</td><td>3.79</td></tr><tr><td>Fine Hand Motion</td><td>2.64</td><td>3.00</td><td>2.57</td><td>2.69</td><td>2.36</td><td>3.71</td></tr><tr><td>Anthropomorphic Motion</td><td>2.57</td><td>2.71</td><td>2.43</td><td>2.71</td><td>2.29</td><td>3.29</td></tr><tr><td>Emotion &amp; Expression</td><td>2.86</td><td>3.64</td><td>2.93</td><td>3.00</td><td>2.64</td><td>4.00</td></tr><tr><td>Visual Style</td><td>2.71</td><td>3.14</td><td>2.77</td><td>2.62</td><td>2.50</td><td>4.00</td></tr><tr><td>Lighting &amp; Color Tone</td><td>2.71</td><td>3.29</td><td>2.92</td><td>2.93</td><td>2.36</td><td>3.71</td></tr><tr><td>Framing / Composition</td><td>3.13</td><td>3.38</td><td>3.00</td><td>3.25</td><td>2.63</td><td>4.25</td></tr></table>

Seedance 2.0 在运动稳定性、编辑节奏和多实体交互方面表现突出，主观变形和物理上不合理的动作案例远低于 Seedance 1.5。Kling 3.0 排名第二，但在高难度动作和复杂镜头运用方面受到限制。Veo 3.1 和 Sora 2 Pro 对基本动作的处理较为合理，但在细腻的动态表现和长镜头稳定性方面有所欠缺。表 3 的细致分解证实了这一点：Seedance 2.0 在 30 个类别中有 29 个排名第一（与 Kling 3.0 仅在群体协调动作上并列），得分为 3.294.43。多实体特征匹配（4.43）、构图（4.25）和编辑节奏（4.21）均超过 4.0。Seedance 1.5 在物理反馈（1.69）、自然现象（2.00）和激烈运动（2.00）上得分较低；Seedance 2.0 在每个方面均提高了超过 1.5 分。Kling 3.0 在情感与表情（3.64）、抽象挑战（3.57）和多实体特征匹配（3.43）方面表现良好，但在激烈运动（2.86）、超现实运动（2.86）和特殊镜头（3.08）上得分下滑。Sora 2 Pro 在超现实运动（2.00）和激烈运动（2.21）上得分最低；Veo 3.1 在多实体特征匹配（2.50）和群体协调动作（2.33）方面表现最弱。

# 2.3.3 视频提示跟随

与 Seedance 1.5 相比，版本 2.0 在文本渲染、物理现象、意图理解和风格跟随方面有所改进，表现出更精确的动作跟随和合理的创意解读，超越了核心指令。Kling 3.0 在情感表达和物理反馈方面沿用了 Kling 2.6 的优势，但在文本跟随方面仍然较弱。Veo 3.1 的主要短板在于文本生成和指令响应不佳。Sora 2 Pro 在大多数类别上表现良好，创意解读能力强，尤其在抽象挑战中领先，但在超现实动作方面得分最低，位于第二梯队。表 4 显示 Seedance 2.0 在 30 个类别中有 27 个名列第一，总分为 2.714.29。与 Seedance 1.5 相比，最大的提升出现在与文本相关的类别——创意文本（$1.863.43$）、短文本（$2.003.57$）、文本叠加（$2.153.31$）——以及物理现象（$1.923.31$）和自然现象（$2.563.89$）。反现实指令（4.29）和情感与表达（4.00）是其两个最高得分类别。Sora 2 Pro 在抽象挑战（4.17 对 3.86）和构图/框架（3.50 对 3.13）方面表现突出，但在超现实动作方面降至 1.86。Veo 3.1 在类人动作（3.00）方面领先，但在文本叠加（2.17）、短文本（2.17）和创意文本（1.67）方面得分低于 2.2。Kling 3.0 在情感与表达方面得分 3.43，在物理反馈方面得分 3.23，但在文本叠加和创意文本方面降至 2.00。表 T2V 详细展示了在不同类别下的视频提示跟随评估结果。评分从 1 开始，分数越高表示性能越好。

<table><tr><td>Category</td><td>Kling 2.6 [10]</td><td>Kling 3.0 [12]</td><td>Sora2 Pro [14</td><td>Veo3.1 [8]</td><td>Seedance 1.5 [16]</td><td>Seedance 2.0</td></tr><tr><td>Holidays / Festivals</td><td>2.14</td><td>2.50</td><td>3.08</td><td>2.57</td><td>2.50</td><td>3.57</td></tr><tr><td>Consumer Visual Effects</td><td>2.14</td><td>2.93</td><td>3.00</td><td>2.55</td><td>2.79</td><td>3.36</td></tr><tr><td>Counter-Reality Instructions</td><td>2.43</td><td>3.00</td><td>3.17</td><td>3.40</td><td>3.00</td><td>4.29</td></tr><tr><td>Cinematic Visual Effects</td><td>2.71</td><td>3.00</td><td>2.50</td><td>3.09</td><td>3.00</td><td>3.64</td></tr><tr><td>Same-Type Interaction</td><td>2.29</td><td>3.07</td><td>2.36</td><td>2.62</td><td>2.36</td><td>3.64</td></tr><tr><td>Cross-Type Interaction</td><td>2.64</td><td>2.79</td><td>2.57</td><td>2.69</td><td>2.79</td><td>3.50</td></tr><tr><td>Group Coordinated Motion</td><td>2.86</td><td>3.14</td><td>2.86</td><td>2.50</td><td>2.57</td><td>3.86</td></tr><tr><td>Advanced Camera Movement</td><td>2.69</td><td>2.85</td><td>2.50</td><td>2.40</td><td>2.77</td><td>3.46</td></tr><tr><td>Special Camera Shots</td><td>2.00</td><td>2.62</td><td>2.75</td><td>2.27</td><td>2.46</td><td>3.00</td></tr><tr><td>Editing Rhythm</td><td>2.57</td><td>2.50</td><td>2.93</td><td>2.62</td><td>2.43</td><td>3.14</td></tr><tr><td>Combined Shot Instructions</td><td>2.71</td><td>2.57</td><td>2.29</td><td>2.33</td><td>2.43</td><td>3.29</td></tr><tr><td>Physical Feedback</td><td>3.08</td><td>3.23</td><td>2.77</td><td>2.75</td><td>2.46</td><td>3.62</td></tr><tr><td>Physical Phenomena</td><td>2.23</td><td>2.77</td><td>2.77</td><td>2.33</td><td>1.92</td><td>3.31</td></tr><tr><td>Natural Phenomena</td><td>2.33</td><td>3.11</td><td>3.22</td><td>2.71</td><td>2.56</td><td>3.89</td></tr><tr><td>Text Overlay</td><td>1.85</td><td>2.00</td><td>2.91</td><td>2.17</td><td>2.15</td><td>3.31</td></tr><tr><td>Short Text</td><td>1.86</td><td>2.29</td><td>3.33</td><td>2.17</td><td>2.00</td><td>3.57</td></tr><tr><td>Creative Text</td><td>1.71</td><td>2.00</td><td>3.00</td><td>1.67</td><td>1.86</td><td>3.43</td></tr><tr><td>Long Script</td><td>2.00</td><td>2.86</td><td>3.00</td><td>2.67</td><td>2.43</td><td>3.29</td></tr><tr><td>Abstract Challenges Multi-Entity Feature Match</td><td>2.00</td><td>3.14</td><td>4.17</td><td>2.86</td><td>2.86</td><td>3.86</td></tr><tr><td></td><td>2.14</td><td>3.14</td><td>3.00</td><td>2.17</td><td>2.43</td><td>3.86</td></tr><tr><td>Knowledge Assessment</td><td>2.23</td><td>2.54</td><td>2.77</td><td>3.00</td><td>3.00</td><td>3.23</td></tr><tr><td>Compound Multi-Instructions</td><td>2.71</td><td>3.14</td><td>2.14</td><td>2.40</td><td>2.57</td><td>3.71</td></tr><tr><td>Surreal Motion</td><td>2.43</td><td>2.71</td><td>1.86</td><td>2.00</td><td>2.14</td><td>2.71</td></tr><tr><td>Intense Sports Motion</td><td>2.64</td><td>2.79</td><td>2.36</td><td>2.43</td><td>2.71</td><td>3.21</td></tr><tr><td>Fine Hand Motion</td><td>2.29</td><td>2.93</td><td>2.86</td><td>2.38</td><td>2.57</td><td>3.50</td></tr><tr><td>Anthropomorphic Motion</td><td>2.00</td><td>2.14</td><td>2.86</td><td>3.00</td><td>2.57</td><td>2.86</td></tr><tr><td>Emotion &amp; Expression</td><td>2.64</td><td>3.43</td><td>3.21</td><td>3.40</td><td>2.93</td><td>4.00</td></tr><tr><td>Visual Style</td><td>2.36</td><td>2.21</td><td>2.62</td><td>2.54</td><td>2.14</td><td>2.93</td></tr><tr><td>Lighting &amp; Color Tone</td><td>2.50</td><td>2.79</td><td>3.00</td><td>2.79</td><td>2.50</td><td>3.21</td></tr><tr><td>Framing / Composition</td><td>2.88</td><td>3.25</td><td>3.50</td><td>3.00</td><td>2.63</td><td>3.13</td></tr></table>

# 2.3.4 视频美学

美学是竞争最激烈的维度。Seedance 2.0 在视觉效果、场景设计、照明与色彩以及现实细节方面领先；而 Kling 3.0 在风格化和色彩表现上相对较强，其他竞争者在摄影真实感和细节表现上较弱。在表 5 中，Seedance 2.0 在 30 个类别中排名第一或并列第一的有 28 个，得分为 2.794.14。它的最高得分为视觉风格（4.14）、长剧本（4.14）、构图/构架（4.13），以及四个类别得分为 4.00（电影视觉效果、剪辑节奏、自然现象、多实体特征匹配）。Seedance 2.0 在消费者视觉效果上并未领先（Seedance 1.5: 3.00 对比 2.79），也在超现实运动上落后（Kling 3.0: 3.86 对比 3.57），并在拟人化运动（3.71，三方并列）和高级摄像机运动（3.54，与 Kling 2.6 并列）上持平。Kling 3.0 在 13 个类别中的得分均高于 3.5，最佳得分在超现实运动（3.86）、相同类型互动（3.79）和构图/构架（3.75）上。Sora 2 Pro 和 Veo 3.1 表现落后：Sora 2 Pro 在假期（2.38）、消费者视觉效果（2.38）和自然现象（2.33）上的得分低于 2.5；Veo 3.1 在假期（2.36）、消费者视觉效果（2.45）和多实体特征匹配（2.50）上得分最低。表 5 T2V 详细美学评估结果跨多个筛选类别，评分范围为 1 到 5，得分越高表明表现越好。

<table><tr><td>Category</td><td>Kling 2.6 [10]</td><td>Kling 3.0 [12]</td><td>Sora2 Pro [14]</td><td>Veo3.1 [8]</td><td>Seedance 1.5 [16]</td><td>Seedance 2.0</td></tr><tr><td>Holidays / Festivals</td><td>2.71</td><td>2.71</td><td>2.38</td><td>2.36</td><td>3.00</td><td>3.00</td></tr><tr><td>Consumer Visual Effects</td><td>2.71</td><td>2.64</td><td>2.38</td><td>2.45</td><td>3.00</td><td>2.79</td></tr><tr><td>Counter-Reality Instructions</td><td>3.43</td><td>3.57</td><td>3.00</td><td>3.20</td><td>3.29</td><td>3.86</td></tr><tr><td>Cinematic Visual Effects</td><td>3.64</td><td>3.64</td><td>3.00</td><td>2.73</td><td>3.14</td><td>4.00</td></tr><tr><td>Same-Type Interaction</td><td>3.29</td><td>3.79</td><td>2.79</td><td>2.85</td><td>3.29</td><td>3.86</td></tr><tr><td>Cross-Type Interaction</td><td>3.36</td><td>3.14</td><td>3.14</td><td>3.15</td><td>3.36</td><td>3.43</td></tr><tr><td>Group Coordinated Motion</td><td>2.86</td><td>3.00</td><td>2.43</td><td>2.50</td><td>3.00</td><td>3.29</td></tr><tr><td>Advanced Camera Movement</td><td>3.54</td><td>3.38</td><td>2.83</td><td>3.00</td><td>2.92</td><td>3.54</td></tr><tr><td>Special Camera Shots</td><td>3.08</td><td>3.46</td><td>2.67</td><td>3.09</td><td>3.15</td><td>3.85</td></tr><tr><td>Editing Rhythm</td><td>3.21</td><td>3.57</td><td>3.29</td><td>3.08</td><td>3.29</td><td>4.00</td></tr><tr><td>Combined Shot Instructions</td><td>3.29</td><td>3.57</td><td>3.00</td><td>2.67</td><td>3.29</td><td>3.57</td></tr><tr><td>Physical Feedback</td><td>3.31</td><td>3.31</td><td>2.46</td><td>3.33</td><td>3.23</td><td>3.54</td></tr><tr><td>Physical Phenomena</td><td>3.00</td><td>3.23</td><td>2.77</td><td>2.92</td><td>3.00</td><td>3.54</td></tr><tr><td>Natural Phenomena</td><td>3.33</td><td>3.67</td><td>2.33</td><td>2.57</td><td>3.00</td><td>4.00</td></tr><tr><td>Text Overlay</td><td>2.92</td><td>3.15</td><td>3.00</td><td>2.75</td><td>3.15</td><td>3.31</td></tr><tr><td>Short Text</td><td>3.43</td><td>3.14</td><td>3.00</td><td>3.00</td><td>3.00</td><td>3.86</td></tr><tr><td>Creative Text</td><td>2.57</td><td>3.00</td><td>2.86</td><td>3.17</td><td>3.00</td><td>3.57</td></tr><tr><td>Long Script</td><td>3.29</td><td>3.57</td><td>2.86</td><td>3.17</td><td>3.14</td><td>4.14</td></tr><tr><td>Abstract Challenges</td><td>3.29</td><td>3.57</td><td>3.17</td><td>2.57</td><td>3.29</td><td>3.86</td></tr><tr><td>Multi-Entity Feature Match</td><td>3.71</td><td>3.43</td><td>3.14</td><td>2.50</td><td>3.43</td><td>4.00</td></tr><tr><td>Knowledge Assessment</td><td>3.23</td><td>3.31</td><td>2.62</td><td>3.09</td><td>3.31</td><td>3.54</td></tr><tr><td>Compound Multi-Instructions</td><td>3.29</td><td>3.57</td><td>2.86</td><td>2.80</td><td>3.29</td><td>3.86</td></tr><tr><td>Surreal Motion</td><td>3.14</td><td>3.86</td><td>2.86</td><td>2.57</td><td>3.57</td><td>3.57</td></tr><tr><td>Intense Sports Motion</td><td>3.07</td><td>3.21</td><td>2.64</td><td>2.71</td><td>3.00</td><td>3.79</td></tr><tr><td>Fine Hand Motion</td><td>3.43</td><td>2.93</td><td>2.57</td><td>3.00</td><td>3.21</td><td>3.43</td></tr><tr><td>Anthropomorphic Motion</td><td>3.71</td><td>3.71</td><td>3.29</td><td>3.29</td><td>3.43</td><td>3.71</td></tr><tr><td>Emotion &amp; Expression</td><td>3.21</td><td>3.71</td><td>2.93</td><td>3.10</td><td>3.29</td><td>3.86</td></tr><tr><td>Visual Style</td><td>3.29</td><td>3.50</td><td>3.15</td><td>2.92</td><td>3.21</td><td>4.14</td></tr><tr><td>Lighting &amp; Color Tone</td><td>3.00</td><td>3.50</td><td>2.62</td><td>2.79</td><td>3.36</td><td>3.86</td></tr><tr><td>Framing / Composition</td><td>3.38</td><td>3.75</td><td>3.38</td><td>2.88</td><td>3.25</td><td>4.13</td></tr></table>

# 2.3.5 音频质量

TaTV 详细音频质量评估结果跨越多个类别。评分越高表明性能越好。

<table><tr><td>Category</td><td>Kling 2.6 [10]</td><td>Kling 3.0 [12]</td><td>Sora2 Pro [14]</td><td>Veo3.1 [8]</td><td>Seedance 1.5 [16]</td><td>Seedance 2.0</td></tr><tr><td>Chinese Dialect / Accent</td><td>2.05</td><td>2.41</td><td>2.29</td><td>2.10</td><td>2.32</td><td>2.82</td></tr><tr><td>Chinese Multi-Person Dialogue</td><td>2.36</td><td>2.93</td><td>2.79</td><td>2.20</td><td>3.00</td><td>3.71</td></tr><tr><td>Chinese Variety Show Voice</td><td>2.14</td><td>2.57</td><td>2.71</td><td>2.14</td><td>2.57</td><td>3.14</td></tr><tr><td>Chinese Opera</td><td>2.13</td><td>2.88</td><td>2.17</td><td>2.00</td><td>2.50</td><td>3.75</td></tr><tr><td>English</td><td>3.08</td><td>3.17</td><td>2.82</td><td>3.10</td><td>3.00</td><td>4.17</td></tr><tr><td>Minority Languages</td><td>2.03</td><td>2.59</td><td>2.85</td><td>2.89</td><td>3.09</td><td>3.82</td></tr><tr><td>Singing / Rap</td><td>3.14</td><td>2.71</td><td>3.67</td><td>3.00</td><td>2.71</td><td>3.71</td></tr><tr><td>Spatial Scene</td><td>2.57</td><td>3.14</td><td>2.71</td><td>2.67</td><td>2.86</td><td>3.43</td></tr><tr><td>Off-Screen Voice</td><td>2.29</td><td>3.00</td><td>3.00</td><td>2.50</td><td>3.00</td><td>3.29</td></tr><tr><td>Non-Verbal Voice</td><td>2.44</td><td>2.44</td><td>2.78</td><td>2.56</td><td>2.67</td><td>3.56</td></tr><tr><td>Voice + Action Interaction</td><td>2.71</td><td>3.14</td><td>3.17</td><td>2.67</td><td>3.00</td><td>4.00</td></tr><tr><td>Object Interaction Sound</td><td>2.59</td><td>2.47</td><td>2.65</td><td>2.76</td><td>3.06</td><td>3.76</td></tr><tr><td>Animal Sound</td><td>2.36</td><td>2.57</td><td>2.54</td><td>2.57</td><td>2.79</td><td>3.57</td></tr><tr><td>Ambient / Background Sound</td><td>2.78</td><td>2.33</td><td>2.44</td><td>2.63</td><td>3.00</td><td>3.78</td></tr><tr><td>Special Effects (ASMR, etc.)</td><td>2.59</td><td>2.76</td><td>3.12</td><td>2.79</td><td>3.00</td><td>3.71</td></tr><tr><td>Instruments &amp; Audio</td><td>2.79</td><td>3.00</td><td>2.78</td><td>2.89</td><td>2.95</td><td>3.68</td></tr><tr><td>Dual-Channel Audio</td><td>3.00</td><td>3.00</td><td>2.57</td><td>2.50</td><td>3.14</td><td>3.43</td></tr></table>

在音频方面，Seedance 2.0 在人声和唱歌表现、背景音乐与视觉匹配以及音频分层方面优于 Seedance 1.5。Kling 3.0 在唱歌/说唱和环境背景音方面较 Kling 2.6 退步。Sora 2 Pro 生成生动的音频，在唱歌方面表现突出，但仅限于较窄的类别。竞争对手普遍存在音频模糊、噪音明显以及分层效果弱的问题，特别是在复杂音效和人声清晰度方面。根据表 6，Seedance 2.0 在所有 17 个类别中排名第一，得分为 2.824。英语（4.17）、语音 $^ +$ 动作互动（4.00）、少数民族语言（3.82）和环境/背景音（3.78）表现最强。相较于 Seedance 1.5 的改进在中国戏曲（$2.50 3.75$）、英语（3.00 $4.17$）和唱歌/说唱（$2.71 3.71$）方面最大。尽管在其它方面有所提升，Kling 3.0 在唱歌/说唱（2.71 vs. 3.14）和环境/背景音（2.33 vs. 2.78）方面低于 Kling 2.6。Sora 2 Pro 在唱歌/说唱上的得分为 3.67（仅次于 Seedance 2.0），在语音 $^ +$ 动作互动上的得分为 3.17，但在中国戏曲和环境音方面分别降至 2.17 和 2.44。除了 Sora 2 Pro 的唱歌/说唱（3.67）之外，没有竞争对手在任何类别中超过 3.2。

# 2.3.6 音视频同步

TaTVeaiudvisali vali eul cosneicatRatf 5，分数越高表示性能越好。

<table><tr><td>Category</td><td>Kling 2.6 [10]</td><td>Kling 3.0 [12]</td><td>Sora2 Pro [14]</td><td>Veo3.1 [8]</td><td>Seedance 1.5 [16]</td><td>Seedance 2.0</td></tr><tr><td>Chinese Dialect / Accent</td><td>2.68</td><td>3.14</td><td>2.67</td><td>2.50</td><td>3.00</td><td>3.64</td></tr><tr><td>Chinese Multi-Person Dialogue</td><td>2.36</td><td>2.93</td><td>2.64</td><td>2.10</td><td>2.36</td><td>3.86</td></tr><tr><td>Chinese Variety Show Voice</td><td>2.29</td><td>2.71</td><td>2.29</td><td>2.43</td><td>2.86</td><td>3.14</td></tr><tr><td>Chinese Opera</td><td>2.38</td><td>2.63</td><td>2.50</td><td>2.71</td><td>2.63</td><td>3.63</td></tr><tr><td>English</td><td>2.83</td><td>3.00</td><td>3.00</td><td>2.40</td><td>3.50</td><td>4.17</td></tr><tr><td>Minority Languages</td><td>2.88</td><td>2.97</td><td>2.53</td><td>2.68</td><td>2.74</td><td>3.88</td></tr><tr><td>Singing / Rap</td><td>3.00</td><td>2.57</td><td>3.50</td><td>3.00</td><td>3.29</td><td>4.14</td></tr><tr><td>Spatial Scene</td><td>2.71</td><td>3.14</td><td>2.43</td><td>1.67</td><td>3.00</td><td>3.86</td></tr><tr><td>Off-Screen Voice</td><td>2.29</td><td>2.43</td><td>2.33</td><td>2.33</td><td>2.86</td><td>2.86</td></tr><tr><td>Non-Verbal Voice</td><td>2.67</td><td>2.56</td><td>2.44</td><td>2.56</td><td>2.89</td><td>4.00</td></tr><tr><td>Voice + Action Interaction</td><td>2.64</td><td>2.36</td><td>2.42</td><td>2.33</td><td>3.14</td><td>3.71</td></tr><tr><td>Object Interaction Sound</td><td>2.65</td><td>2.53</td><td>2.53</td><td>2.82</td><td>2.65</td><td>3.82</td></tr><tr><td>Animal Sound</td><td>2.21</td><td>2.64</td><td>2.77</td><td>2.36</td><td>2.79</td><td>3.93</td></tr><tr><td>Ambient / Background Sound</td><td>2.67</td><td>2.89</td><td>2.89</td><td>2.38</td><td>3.00</td><td>3.56</td></tr><tr><td>Special Effects (ASMR, etc.)</td><td>2.65</td><td>2.53</td><td>2.53</td><td>2.86</td><td>3.18</td><td>3.53</td></tr><tr><td>Instruments &amp; Audio</td><td>3.00</td><td>2.79</td><td>2.72</td><td>2.78</td><td>2.89</td><td>3.63</td></tr><tr><td>Dual-Channel Audio</td><td>2.86</td><td>3.00</td><td>3.43</td><td>2.17</td><td>3.29</td><td>4.00</td></tr></table>

Seedance 2.0在唇音同步和动作音频对齐方面表现强劲，几乎没有延迟或错误对齐的情况。竞争对手通常会出现唇语不匹配和动作音效偏差，尤其在快速对话和复杂动作场景中表现更差。在表7中，Seedance 2.0在17个类别中有16个排名第一，其在屏幕声表现上的得分为2.86，最终得分为2.864。英语（4.17）、唱歌/说唱（4.14）、双声道音频（4.00）和非语言声音（4.00）表现最强。相比Seedance 1.5，最大的进步出现在中文多人对话（$2 . 3 6 3 . 8 6$）、物体互动声音（$2 . 6 5 3 . 8 2$）和动物声音（$2 . 7 9 3 . 9 3$）方面。除Sora 2 Pro在唱歌/说唱（3.50）和Seedance 1.5在英语（3.50）外，没有竞争对手在任何类别中得分超过3.5。Ve0 3.1表现最弱，在空间场景上下降至1.67，在中文多人对话上下降至2.10。Kling 3.0在唱歌/说唱（2.57对比3.00）和乐器及音频（2.79对比3.00）方面较Kling 2.6有所回落，但在中文方言方面有所提升（3.14对比2.68）。

# 2.3.7 音频提示跟随

音频提示是竞争对手得分最低的维度。Seedance 2.0 在复杂音频指令方面表现出色，涉及多语言对话、方言特定的语音以及动物声音等多样音频特征。Sora 2 Pro 在乐器和自然音效的跟随能力上占优势，而其他模型在生成特定音色和语言准确的音频方面较弱。表 8 显示 Seedance 2.0 在 17 个类别中有 16 个类别排名第一（在屏幕外语音上与 Kling 3.0 平分秋色，得分为 3.14），总得分为 2.914.25。英语（4.25）、乐器与音频（3.89）、环境/背景音效（3.89）、语音与动作交互（3.86）以及动物声音（3.86）是表现最强的。相较于 Seedance 1.5，最大的提升出现在京剧（ $1.75 3.50$ ）、歌唱/说唱（$2.14 3.71$ ）和动物声音（$2.50 3.86$）。五个模型中的五个在中文方言得分低于 2.0，中文京剧得分在五个模型中低于 2.4。Sora 2 Pro 是最强的竞争对手，在歌唱/说唱方面得分 3.67，英语 3.64，乐器与音频 3.61，语音与动作交互 3.50，但在中文方言中降低至 1.86。Kling 3.0 在物体交互声音方面下降，从 Kling 2.6 的 2.00 降至 2.41，以及双声道音频（2.57 对比 2.71）。Ve0 3.1 在中文方言（1.20）、中文综艺节目声音（1.57）、京剧（1.29）和屏幕外声音（1.83）上的得分均低于 2.0。表 8 T2 V 详细列出了音频提示评估结果，评分满分为 5，得分越高表示性能越好。

<table><tr><td>Category</td><td>Kling 2.6 [10]</td><td>Kling 3.0 [12]</td><td>Sora2 Pro [14]</td><td>Veo3.1 [8]</td><td>Seedance 1.5 [16]</td><td>Seedance 2.0</td></tr><tr><td>Chinese Dialect / Accent</td><td>1.23</td><td>1.86</td><td>1.86</td><td>1.20</td><td>1.82</td><td>2.91</td></tr><tr><td>Chinese Multi-Person Dialogue</td><td>2.00</td><td>2.79</td><td>2.21</td><td>1.80</td><td>2.36</td><td>3.29</td></tr><tr><td>Chinese Variety Show Voice</td><td>2.00</td><td>2.29</td><td>2.71</td><td>1.57</td><td>2.43</td><td>3.29</td></tr><tr><td>Chinese Opera</td><td>1.63</td><td>2.13</td><td>2.33</td><td>1.29</td><td>1.75</td><td>3.50</td></tr><tr><td>English</td><td>2.25</td><td>3.33</td><td>3.64</td><td>3.00</td><td>3.25</td><td>4.25</td></tr><tr><td>Minority Languages</td><td>1.03</td><td>2.18</td><td>3.12</td><td>2.61</td><td>3.26</td><td>3.74</td></tr><tr><td>Singing / Rap</td><td>3.14</td><td>3.43</td><td>3.67</td><td>2.17</td><td>2.14</td><td>3.71</td></tr><tr><td>Spatial Scene</td><td>2.71</td><td>2.86</td><td>2.71</td><td>2.50</td><td>2.86</td><td>3.29</td></tr><tr><td>Off-Screen Voice</td><td>2.57</td><td>3.14</td><td>3.00</td><td>1.83</td><td>2.71</td><td>3.14</td></tr><tr><td>Non-Verbal Voice</td><td>2.00</td><td>2.00</td><td>2.89</td><td>2.33</td><td>3.00</td><td>3.67</td></tr><tr><td>Voice + Action Interaction</td><td>2.57</td><td>3.21</td><td>3.50</td><td>2.33</td><td>3.21</td><td>3.86</td></tr><tr><td>Object Interaction Sound</td><td>2.41</td><td>2.00</td><td>2.53</td><td>2.53</td><td>2.53</td><td>3.29</td></tr><tr><td>Animal Sound</td><td>1.64</td><td>2.64</td><td>2.77</td><td>2.21</td><td>2.50</td><td>3.86</td></tr><tr><td>Ambient / Background Sound</td><td>2.44</td><td>2.67</td><td>3.22</td><td>2.38</td><td>2.78</td><td>3.89</td></tr><tr><td>Special Effects (ASMR, etc.)</td><td>2.18</td><td>2.35</td><td>3.29</td><td>2.14</td><td>2.94</td><td>3.47</td></tr><tr><td>Instruments &amp; Audio</td><td>2.58</td><td>3.11</td><td>3.61</td><td>3.06</td><td>2.79</td><td>3.89</td></tr><tr><td>Dual-Channel Audio</td><td>2.71</td><td>2.57</td><td>2.86</td><td>2.17</td><td>2.43</td><td>3.29</td></tr></table>

# 2.4 SeedVideoBench 2.0上的图像到视频评估

# 2.4.1 总体结果

表9 I2V在视频和音频维度上的整体评估结果（评分范围为1到5）。

<table><tr><td rowspan="3" colspan="2">Model</td><td colspan="3">Video</td><td colspan="3">Audio</td></tr><tr><td>Motion Quality</td><td>Video Prompt Fllowing</td><td>Image Preservation</td><td>Quality &amp; Expressiveness</td><td>Audio-Visual Sync</td><td>Audio Prompt Folowing</td></tr><tr><td>Wan 2.6 [1]</td><td>2.32</td><td></td><td></td><td>2.61</td><td>2.20</td><td>2.18</td><td>2.55</td></tr><tr><td>Kling 2.6 [10]</td><td></td><td>2.52</td><td>2.74 2.55</td><td>2.98</td><td>2.21</td><td>2.27</td><td>2.21</td></tr><tr><td>Veo3.1 [8]</td><td></td><td>2.65</td><td>2.87</td><td>2.69</td><td>2.68</td><td>2.69</td><td>2.79</td></tr><tr><td>Seedance 1.5 Pro [16]</td><td></td><td>2.53</td><td>2.77</td><td>2.92</td><td>3.07</td><td>2.95</td><td>3.10</td></tr><tr><td>Kling 3.0 [12]</td><td></td><td>2.80</td><td>2.78</td><td>3.18</td><td>2.89</td><td>2.83</td><td>2.85</td></tr><tr><td>Seedance 2.0</td><td></td><td>3.35</td><td>3.46</td><td>3.31</td><td>3.61</td><td>3.54</td><td>3.70</td></tr></table>

表 9 概述了 I2V 结果。Seedance 2.0 在六个维度中排名第一，得分为 3.313.70，而没有竞争者超过 3.18。三个视频维度的得分分别为 3.35（运动质量），3.46（视频提示跟随）和 3.31（图像保留）。源图像保留的竞争最为激烈——Kling 3.0 仅落后 0.13，而运动质量则与亚军有 0.55 分的差距。三个音频维度是竞争者表现最差的地方：Seedance 2.0 的得分为 3.61、3.54 和 3.70，而 Kling 2.6（2.21）和 Wan 2.6 [1]（2.182.55）都远低于 3.0。Seedance 1.5 Pro 在音频上排第二（3.07、2.95、3.10），但仍落后 0.540.60。音频提示跟随（3.70）是 Seedance 2.0 最高的 I2V 得分。两层模式显而易见：Seedance 2.0 在视频和音频上均领先，而竞争者在音频方面表现弱于视频。

表10进一步详细阐述了这一点。Seedance 2.0 是唯一一个在所有六个维度上的可用性超过87%的模型。在运动质量方面，其43.88%的满意度是亚军Kling 3.0的$3 \times$（12.00%）；在视频提示跟随方面，Seedance 2.0的满意度为$47.48\%$，而Veo 3.1为$20.54\%$。源图像保留方面，Seedance 2.0同样表现接近：可用性为$91.37\%$，而Kling 3.0为$90.55\%$，尽管满意度差距更大（$38.85\%$对比 $27.27\%$）。音频对比则更加明显。在音频质量方面，Seedance 2.0的可用性达到$97.42\%$，满意度为$57.08\%$；而Kling 2.6和Wan 2.6的可用性低于$28\%$，这意味着它们的大部分音频被评为不可接受。在音频提示跟随方面，Seedance 2.0的满意度为$63.52\%$，是Seedance 1.5 Pro的$37.77\%$的$1.7 \times$，是Kling 2.6的$5.70\%$的超过$10 \times$。表10展示了视频和音频维度上的I2V可用性和满意度率。

<table><tr><td rowspan="3">Model</td><td colspan="3">Video</td><td colspan="3">Audio</td></tr><tr><td>Motion Quality</td><td>Video Prompt Following</td><td>Image Preservation</td><td>Quality &amp; Expressiveness</td><td>Audio-Visual Sync</td><td>Audio Prompt Following</td></tr><tr><td colspan="7">Usability Rate (score ≥ 3)</td></tr><tr><td>Wan 2.6 [1]</td><td>32.71%</td><td>59.02%</td><td>59.77%</td><td>27.03%</td><td>25.68%</td><td>51.80%</td></tr><tr><td>Kling 2.6 [10]</td><td>48.72%</td><td>48.72%</td><td>80.59%</td><td>27.19%</td><td>31.14%</td><td>30.26%</td></tr><tr><td>Veo3.1 [8]</td><td>59.69%</td><td>65.50%</td><td>67.05%</td><td>60.75%</td><td>59.35%</td><td>56.54%</td></tr><tr><td>Seedance 1.5 Pro [16]</td><td>51.44%</td><td>58.99%</td><td>80.58%</td><td>93.99%</td><td>80.26%</td><td>70.39%</td></tr><tr><td>Kling 3.0 [12]</td><td>68.00%</td><td>60.00%</td><td>90.55%</td><td>77.39%</td><td>68.70%</td><td>66.52%</td></tr><tr><td>Seedance 2.0</td><td>87.05%</td><td>88.85%</td><td>91.37%</td><td>97.42%</td><td>91.85%</td><td>92.27%</td></tr><tr><td colspan="7">Satisfaction Rate (score  4)</td></tr><tr><td>Wan 2.6 [1]</td><td>2.63%</td><td>16.54%</td><td>7.52%</td><td>0.45%</td><td>1.80%</td><td>9.91%</td></tr><tr><td>Kling 2.6 [10]</td><td>5.86%</td><td>9.52%</td><td>19.05%</td><td>1.32%</td><td>2.19%</td><td>5.70%</td></tr><tr><td>Veo3.1 [8]</td><td>7.36%</td><td>20.54%</td><td>6.20%</td><td>7.48%</td><td>10.28%</td><td>24.30%</td></tr><tr><td>Seedance 1.5 Pro [16]</td><td>3.60%</td><td>18.71%</td><td>12.59%</td><td>13.30%</td><td>15.45%</td><td>37.77%</td></tr><tr><td>Kling 3.0 [12]</td><td>12.00%</td><td>18.91%</td><td>27.27%</td><td>12.61%</td><td>15.22%</td><td>20.87%</td></tr><tr><td>Seedance 2.0</td><td>43.88%</td><td>47.48%</td><td>38.85%</td><td>57.08%</td><td>54.94%</td><td>63.52%</td></tr></table>

超越评分，对生成视频的人类评估揭示了额外的模式。Seedance 2.0 产生了动态运动，具有明确的动量感——战斗和舞蹈序列将慢动作亮点与快速行动相结合，方式是竞争对手所无法比拟的，而且面部表情和目光比 Seedance 1.5 Pro 更加生动。摄影工作紧密跟踪主体运动，采用多种角度和顺畅的推拉过渡。第一人称和第三人称的游戏跟随视角，以及手持设备的呼吸效果，在这一版本中是新的，增加了沉浸感。该模型能够处理特定的艺术风格（毛毡、油画、中国工笔），而不会破坏视觉一致性，使主体运动与所引用的风格相匹配。现实和三维视觉效果流畅呈现。在音频方面，中文和非中文语言的对话声音传递出情感细腻的变化。声音、音效和音频层次分明——输出听起来像是经过编排的音频，而不是孤立的音轨堆叠在一起。常见的中文方言（四川话、东北话、粤语）都准确呈现。跨语言的唱歌、说唱和器乐音频表现强劲，旋律符合提示背景。

# 2.4.2 详细视觉评估结果

表11 精细化I2V视觉评估于提示抽象任务。评级范围为1到5。MQ表示监视质量，IP表示图像保留，VPF表示视频提示跟随。

<table><tr><td rowspan="2">Model</td><td colspan="3">UGC Creative / Portrait</td><td colspan="3">Script-Controlled (15s)</td></tr><tr><td>MQ</td><td>IP</td><td>VPF</td><td>MQ</td><td>IP</td><td>VPF</td></tr><tr><td>Kling 2.6 [10]</td><td>2.33</td><td>3.00</td><td>2.33</td><td>2.47</td><td>2.73</td><td>2.13</td></tr><tr><td>Wan 2.6 [1]</td><td>2.60</td><td>3.00</td><td>3.13</td><td>2.14</td><td>2.36</td><td>2.50</td></tr><tr><td>Veo 3.1 [8]</td><td>2.53</td><td>2.87</td><td>3.87</td><td>2.58</td><td>2.33</td><td>2.33</td></tr><tr><td>Seedance 1.5 Pro [16]</td><td>2.87</td><td>3.07</td><td>3.13</td><td>2.80</td><td>2.87</td><td>2.53</td></tr><tr><td>Kling 3.0 [12]</td><td>3.07</td><td>3.27</td><td>2.73</td><td>3.07</td><td>2.87</td><td>3.00</td></tr><tr><td>Seedance 2.0</td><td>3.40</td><td>3.40</td><td>3.53</td><td>3.40</td><td>3.13</td><td>3.87</td></tr></table>

提示抽象。这一类别测试用户生成内容（UGC）风格的创意提示和脚本控制生成。Seedance 2.0 在脚本控制（15秒）生成的所有三项指标上都领先，同时在用户生成内容创意/人像方面的 MQ 和 IP 也表现优异（见表 11）。在脚本控制（15秒）生成中，差距最大：VPF 评分为 3.87，而 Kling 3.0 为 3.00，Wan 2.6 为 2.50。Veo 3.1 在用户生成内容创意/人像的 VPF 中得分为 3.87，是该子类别中的最佳评分，但其 MQ（2.53）和 IP（2.87）则低得多。Kling 2.6 在两个子类别的 MQ 评分均低于 2.5，Wan 2.6 在脚本控制的 MQ 中降至 2.14。开放式和基于脚本的提示对大多数模型来说仍然很困难；只有 Seedance 2.0 和 Kling 3.0 在 MQ 上始终超过 3.0。表 12 复杂指令跟随的细粒度 I2V 视觉评估。评分范围从 1 到

<table><tr><td rowspan="2">Model</td><td colspan="3">New Entity (Size Rel.)</td><td colspan="3">Compound Multi-Instr.</td><td colspan="3">Degree Adverbs</td></tr><tr><td>MQ</td><td>IP</td><td>VPF</td><td>MQ</td><td>IP</td><td>VPF</td><td>MQ</td><td>IP</td><td>VPF</td></tr><tr><td>Kling 2.6 [10]</td><td>2.50</td><td>2.88</td><td>3.13</td><td>2.38</td><td>2.88</td><td>2.00</td><td>2.47</td><td>2.87</td><td>2.33</td></tr><tr><td>Wan 2.6 [1]</td><td>2.63</td><td>2.63</td><td>2.75</td><td>2.29</td><td>2.43</td><td>2.57</td><td>2.38</td><td>3.00</td><td>2.77</td></tr><tr><td>Veo 3.1 [8]</td><td>2.50</td><td>2.88</td><td>3.38</td><td>2.57</td><td>2.29</td><td>2.29</td><td>2.79</td><td>2.64</td><td>2.79</td></tr><tr><td>Seedance 1.5 Pro [16]</td><td>3.25</td><td>2.75</td><td>2.63</td><td>2.13</td><td>2.63</td><td>2.25</td><td>2.80</td><td>3.00</td><td>3.07</td></tr><tr><td>Kling 3.0 [12]</td><td>2.75</td><td>3.00</td><td>3.00</td><td>2.88</td><td>3.25</td><td>2.50</td><td>2.60</td><td>3.07</td><td>2.67</td></tr><tr><td>Seedance 2.0</td><td>3.75</td><td>3.25</td><td>3.88</td><td>4.00</td><td>3.38</td><td>3.75</td><td>3.20</td><td>3.40</td><td>3.40</td></tr></table>

复杂指令。复合多指令是 Seedance 2.0 表现最突出的领域：在 MQ 上得分 4.00，VPF 为 3.75，领先 Kling 3.0 超过 1.0 分（见表 12）。Seedance 1.5 Pro 在这一子类别中，MQ/VPF 得分为 2.13/2.25，因此在 2.0 代中复杂指令处理的提升接近 2 分。Veo 3.1 在新实体任务的 VPF 得分为 3.38——接近 Seedance 2.0 的 3.88——但其 MQ 为 2.50，表明它能遵循指令但产生较弱的动作。程度副词是最紧凑的子类别：Seedance 2.0 的得分为 3.20/3.40/3.40，而 Seedance 1.5 Pro 的得分也不远，分别为 2.80/3.00/3.07。表 13 复杂摄像工作的细粒度 I2V 视觉评估。评分范围为 1 到 5。

<table><tr><td rowspan="2">Model</td><td colspan="3">Combined Shot Instr.</td><td colspan="3">Adv. Camera Movement</td><td colspan="3">Difficult Shots &amp; Special Tech.</td></tr><tr><td>MQ</td><td>IP</td><td>VPF</td><td>MQ</td><td>IP</td><td>VPF</td><td>MQ</td><td>IP</td><td>VPF</td></tr><tr><td>Kling 2.6 [10]</td><td>2.43</td><td>2.93</td><td>2.43</td><td>2.29</td><td>2.57</td><td>2.86</td><td>2.50</td><td>3.25</td><td>3.38</td></tr><tr><td>Wan 2.6 [1]</td><td>2.33</td><td>2.93</td><td>2.93</td><td>2.14</td><td>2.14</td><td>2.71</td><td>2.25</td><td>2.50</td><td>3.00</td></tr><tr><td>Veo 3.1 [8]</td><td>2.80</td><td>3.00</td><td>3.00</td><td>2.67</td><td>2.50</td><td>2.33</td><td>2.75</td><td>2.38</td><td>2.75</td></tr><tr><td>Seedance 1.5 Pro [16]</td><td>2.67</td><td>3.07</td><td>3.07</td><td>2.43</td><td>2.71</td><td>2.57</td><td>2.50</td><td>2.63</td><td>3.00</td></tr><tr><td>Kling 3.0 [12]</td><td>3.20</td><td>3.27</td><td>2.93</td><td>2.71</td><td>2.71</td><td>2.43</td><td>2.63</td><td>3.25</td><td>2.38</td></tr><tr><td>Seedance 2.0</td><td>3.47</td><td>3.27</td><td>3.53</td><td>2.71</td><td>3.00</td><td>3.14</td><td>3.50</td><td>3.88</td><td>3.00</td></tr></table>

复杂相机。Seedance 2.0 在所有三个相机子类别的 MQ 指标上领先，并在结合拍摄指导和高级相机运动的 VPF 指标上表现突出（见表 13）。在困难镜头与特殊技巧方面，其 IP 得分为 3.88，是该表中最高的单一值，而 Kling 3.0 的得分为 3.25。Kling 2.6 在困难镜头的 VPF 得分为 3.38，是该子类别中的最佳，处理特殊技巧的表现优于一般相机工作。高级相机运动是最具挑战性的子类别：Seedance 2.0 和 Kling 3.0 在 MQ 上打平（2.71），且无模型在任何指标上超过 3.14。相机灵活性是所有模型都有提升空间的领域；高级运动的得分普遍低于 3.2。 复杂动作。Seedance 2.0 在此领域的最佳结果为体育（MQ 3.73，VPF 3.93）和微表情与情感（VPF 4.00），如表 14 所示。战斗视觉效果的差距最为显著：Seedance 2.0 的 MQ 得分为 3.63，而 Kling 3.0 和 Seedance 1.5 Pro 的得分均为 2.25，差距达到 1.38 分。相比 Seedance 1.5 Pro，表情和视线生动性显著提高（微表情 MQ：2.88 → 3.63）。Kling 3.0 在细微动作 IP 上具有竞争力（3.47，与 Seedance 2.0 持平）以及微表情 IP（3.50），即使其运动质量滞后，仍能很好地保持图像识别。Wan 2.6 在战斗 IP 上得分为 1.86，是所有视觉表格中最低的值。表 14 复杂动作的细致 I2V 视觉评估。评分范围为 1 到 5。

<table><tr><td rowspan="3" colspan="2">Model</td><td colspan="3">Sports</td><td colspan="3">Fine Motion</td><td colspan="3">Micro-Expr. &amp; Emotion</td><td colspan="3">Combat Visual Effects</td></tr><tr><td>MQ</td><td>IP</td><td>VPF</td><td>MQ</td><td>IP</td><td>VPF</td><td>MQ</td><td>IP</td><td>VPF</td><td>MQ IP</td><td></td><td>VPF</td></tr><tr><td>Kling 2.6 [10]</td><td></td><td>3.00</td><td>3.07</td><td>2.53</td><td>2.40</td><td>3.27</td><td>2.47</td><td>2.88</td><td>3.38</td><td>2.63</td><td>2.63</td><td>2.75</td><td>2.50</td></tr><tr><td>Wan 2.6 [1]</td><td></td><td>2.00</td><td>2.64</td><td>2.29</td><td>2.57</td><td>2.86</td><td>3.00</td><td>2.38</td><td>2.38</td><td>3.13</td><td>2.14</td><td>1.86</td><td>2.14</td></tr><tr><td>Veo 3.1 [8]</td><td></td><td>2.54</td><td>2.92</td><td>2.69</td><td>2.57</td><td>3.00</td><td>2.79</td><td>3.00</td><td>3.00</td><td>3.00</td><td>2.50</td><td>2.75</td><td>2.88</td></tr><tr><td>Seedance 1.5 Pro [16]</td><td></td><td>2.40</td><td>3.07</td><td>2.53</td><td>2.33</td><td>3.20</td><td>2.73</td><td>2.88</td><td>3.13</td><td>3.13</td><td>2.25</td><td>2.63</td><td>2.50</td></tr><tr><td>Kling 3.0 [12]</td><td></td><td>2.71</td><td>3.29</td><td>3.00</td><td>2.80</td><td>3.47</td><td>3.00</td><td>3.13</td><td>3.50</td><td>2.88</td><td>2.25</td><td>2.88</td><td>2.13</td></tr><tr><td>Seedance 2.0</td><td></td><td>3.73</td><td>3.47</td><td>3.93</td><td>3.33</td><td>3.47</td><td>3.53</td><td>3.63</td><td>3.63</td><td>4.00</td><td>3.63</td><td>3.25</td><td>3.13</td></tr></table>

表15 复杂交互的细粒度 I2V 视觉评估。评分范围为1到5。

<table><tr><td rowspan="2" colspan="2">Model</td><td colspan="3">Group Motion</td><td colspan="3">Same-Type Interaction</td><td colspan="3">Cross-Type Interaction</td></tr><tr><td>MQ</td><td>IP</td><td>VPF</td><td>MQ</td><td>IP</td><td>VPF</td><td>MQ</td><td>IP</td><td>VPF</td></tr><tr><td>Kling 2.6 [10]</td><td>2.38</td><td>2.50</td><td></td><td>2.75</td><td>2.91</td><td>3.36</td><td>2.45</td><td>2.88</td><td>3.13</td><td>2.75</td></tr><tr><td>Wan 2.6 [1]</td><td></td><td>2.13</td><td>2.25</td><td>2.50</td><td>2.45</td><td>2.82</td><td>2.91</td><td>2.38</td><td>3.13</td><td>2.88</td></tr><tr><td>Veo 3.1 [8]</td><td></td><td>2.63</td><td>2.50</td><td>2.75</td><td>2.40</td><td>2.50</td><td>2.90</td><td>3.00</td><td>2.88</td><td>3.00</td></tr><tr><td>Seedance 1.5 Pro [16]</td><td>2.50</td><td>2.63</td><td></td><td>2.88</td><td>2.45</td><td>2.91</td><td>3.18</td><td>2.88</td><td>3.25</td><td>3.13</td></tr><tr><td>Kling 3.0 [12]</td><td>2.50</td><td>3.00</td><td></td><td>2.50</td><td>2.73</td><td>3.27</td><td>2.55</td><td>3.38</td><td>3.13</td><td>3.63</td></tr><tr><td>Seedance 2.0</td><td>3.00</td><td>3.00</td><td></td><td>2.88</td><td>3.64</td><td>3.82</td><td>3.91</td><td>3.50</td><td>3.25</td><td>4.00</td></tr></table>

复杂交互。同类交互（MQ 3.64，IP 3.82，VPF 3.91）和跨类交互（VPF 4.00）是 Seedance 2.0 在表 15 中的最高成绩。群体运动对每个人来说都很困难——Seedance 2.0 的得分为 3.00/3.00/2.88，而大多数竞争对手的得分徘徊在 2.5 附近。Kling 3.0 在跨类 VPF 上得分 3.63，接近 Seedance 2.0 的 4.00，在 MQ 上得分 3.38，对跨物种或人-物体交互处理得相当不错。Kling 2.6 在同类 IP 上得分 3.36，但在 MQ（2.91）和 VPF（2.45）上落后。表 16 对创意生成的细粒度 I2V 视觉评估，评分范围从 1 到 5。

<table><tr><td rowspan="2">Model</td><td colspan="3">Counter- Reality</td><td colspan="3">Design Instructions</td><td colspan="3">Visual Effects (Transformation)</td><td colspan="3">Holidays</td></tr><tr><td>MQ</td><td>IP</td><td>VPF</td><td>MQ</td><td>IP</td><td>VPF</td><td>MQ</td><td>IP</td><td>VPF</td><td>MQ</td><td>IP</td><td>VPF</td></tr><tr><td>Kling 2.6 [10]</td><td>2.36</td><td>2.71</td><td>2.57</td><td>2.20</td><td>2.80</td><td>2.20</td><td>2.43</td><td>2.57</td><td>2.71</td><td>2.43</td><td>2.86</td><td>2.71</td></tr><tr><td>Wan 2.6 [1]</td><td>2.08</td><td>2.08</td><td>2.54</td><td>2.47</td><td>2.60</td><td>2.53</td><td>2.13</td><td>2.50</td><td>2.75</td><td>2.00</td><td>2.25</td><td>2.75</td></tr><tr><td>Veo 3.1 [8]</td><td>2.43</td><td>2.57</td><td>2.86</td><td>2.67</td><td>2.60</td><td>2.93</td><td>3.00</td><td>2.50</td><td>3.38</td><td>2.50</td><td>2.00</td><td>2.38</td></tr><tr><td>Seedance 1.5 Pro [16]</td><td>2.27</td><td>2.80</td><td>2.40</td><td>2.33</td><td>2.60</td><td>2.20</td><td>2.75</td><td>2.88</td><td>3.25</td><td>2.38</td><td>2.88</td><td>2.38</td></tr><tr><td>Kling 3.0 [12]</td><td>2.27</td><td>3.07</td><td>2.47</td><td>2.60</td><td>2.87</td><td>2.33</td><td>2.63</td><td>3.13</td><td>2.50</td><td>2.71</td><td>2.86</td><td>3.00</td></tr><tr><td>Seedance 2.0</td><td>2.93</td><td>3.07</td><td>3.07</td><td>3.13</td><td>2.87</td><td>2.87</td><td>3.50</td><td>3.38</td><td>3.50</td><td>3.00</td><td>3.00</td><td>3.38</td></tr></table>

创意。Seedance 2.0 在所有四个创意子类别上领先于 MQ（见表16），其视觉效果（变换）表现最佳，得分为 3.50/3.38/3.50。逼真和 3D 视觉效果流畅呈现，模型保留了特定的艺术风格（毛毡、油画、中国工笔），同时将运动与风格相匹配。Veo 3.1 在视觉效果（3.38）和设计说明（2.93）的 VPF 上接近，但其 MQ 落后。假期对于大多数模型来说表现不佳—Veo 3.1 的 IP 降至 2.00，Wan 2.6 降至 2.00/2.25。除 Seedance 2.0 外，没有任何模型在该类别的任何指标上超过 3.50。表17 物理法则的细粒度 I2V 视觉评估，评分范围为 1 到 5。

<table><tr><td rowspan="2">Model</td><td colspan="3">Natural Phenomena</td><td colspan="3">Physical Phen. (Prof.)</td><td colspan="3">Physical Feedback (Daily)</td></tr><tr><td>MQ</td><td>IP</td><td>VPF</td><td>MQ</td><td>IP</td><td>VPF</td><td>MQ</td><td>IP</td><td>VPF</td></tr><tr><td>Kling 2.6 [10]</td><td>2.67</td><td>3.11</td><td>2.67</td><td>2.57</td><td>3.50</td><td>2.50</td><td>2.29</td><td>2.86</td><td>2.50</td></tr><tr><td>Wan 2.6 [1]</td><td>2.38</td><td>2.00</td><td>2.88</td><td>2.38</td><td>2.77</td><td>2.54</td><td>2.27</td><td>2.80</td><td>2.67</td></tr><tr><td>Veo 3.1 [8]</td><td>2.67</td><td>2.56</td><td>2.78</td><td>2.79</td><td>3.00</td><td>3.07</td><td>2.46</td><td>2.92</td><td>2.69</td></tr><tr><td>Seedance 1.5 Pro [16]</td><td>2.33</td><td>2.89</td><td>2.56</td><td>2.14</td><td>3.07</td><td>2.36</td><td>2.13</td><td>2.93</td><td>2.80</td></tr><tr><td>Kling 3.0 [12]</td><td>3.00</td><td>3.56</td><td>3.00</td><td>2.64</td><td>3.36</td><td>2.93</td><td>2.73</td><td>3.13</td><td>2.73</td></tr><tr><td>Seedance 2.0</td><td>3.33</td><td>3.44</td><td>3.33</td><td>3.14</td><td>3.36</td><td>3.36</td><td>2.87</td><td>3.07</td><td>2.93</td></tr></table>

物理法则。Seedance 2.0 在所有三个物理法则子类别中的 MQ 评分领先（表 17，得分 2.87）。Kling 3.0 在自然现象的 IP 上超越 Seedance 2.0（3.56 vs. 3.44），在专业现象上平局（3.36）——这是一项竞争对手在具体指标上超越 Seedance 2.0 的少数领域之一。Kling 2.6 在专业现象的 IP 上得分 3.50，这是其在任何视觉表格中的最高值，但其 MQ（2.57）和 VPF（2.50）依然较低。物理法则在各个方面都很困难：Seedance 1.5 Pro 在所有三个子类别的 MQ 中得分低于 2.4，而物理模拟中的运动稳定性对每个模型来说仍然是一个挑战。表 18 复杂参考图像的细粒度 I2V 视觉评估。评分范围从 1 到 5。

<table><tr><td rowspan="2">Model</td><td colspan="3">High Information Density</td><td rowspan="2"></td><td colspan="2">Multi-Ethnicity I Skin Tone</td></tr><tr><td>MQ</td><td>IP</td><td>VPF MQ</td><td>IP</td><td>VPF</td></tr><tr><td>Kling 2.6 [10]</td><td>2.67</td><td>3.07</td><td>3.00</td><td>2.60</td><td>3.07</td><td>2.73</td></tr><tr><td>Wan 2.6 [1]</td><td>2.20</td><td>2.53</td><td>3.00</td><td>2.57</td><td>3.00</td><td>2.71</td></tr><tr><td>Veo 3.1 [8]</td><td>2.67</td><td>2.80</td><td>2.87</td><td>2.82</td><td>2.45</td><td>2.64</td></tr><tr><td>Seedance 1.5 Pro [16]</td><td>2.67</td><td>3.00</td><td>3.13</td><td>2.73</td><td>3.00</td><td>3.00</td></tr><tr><td>Kling 3.0 [12]</td><td>2.87</td><td>3.33</td><td>3.13</td><td>3.21</td><td>3.43</td><td>2.93</td></tr><tr><td>Seedance 2.0</td><td>3.40</td><td>3.40</td><td>3.73</td><td>3.47</td><td>3.33</td><td>3.53</td></tr></table>

复杂参考。Seedance 2.0 在复杂参考子类别的 MQ 和 VPF 上领先，同时在高信息密度的 IP 上也表现出色（见表 18）。高信息密度的 VPF（3.73）比 Kling 3.0（3.13）高出 0.60 分。Kling 3.0 在多种族 IP 方面领先于 Seedance 2.0（3.43 对 3.33），这是竞争对手取得优势的少数指标之一。视觉平均值证实了整体排名：Seedance 2.0 在 MQ（3.35）、IP（3.31）和 VPF（3.46）上领先。Kling 3.0 在 IP（3.18）上排名第二，在 VPF（2.78）上排名第三，领先于 Seedance 1.5 Pro（2.77）。Wan 2.6 在 MQ（2.32）和 IP（2.61）上排名最后。

# 2.4.3 详细音频评估结果

Seedance 2.0 在表19中所有四个中文语音子类别的 AQ 上领先，得分为 3.133.92。中文对话传达了情感细腻，常见的方言和口音表现得非常清晰。中文对话是其最强项（AQ 3.92，APF 4.08），比 Kling 3.0 领先 0.83 分，领先 Seedance 1.5 Pro 1.67 分。综艺节目语音在 AVS 和 APF 上均达到 4.00，是该表中最高的同步得分。中文歌剧是所有模型在提示跟随方面的弱点——Seedance 2.0 在 APF 上仅得 2.50，尽管其 AQ（3.75）是最好的。Kling 3.0 是方言/口型同步（AQ 3.17 对比 3.23）和歌剧同步（AVS 3.00 对比 3.38）上最接近的竞争者。Ve0 3.1、Wan 2.6 和 Kling 2.6 在大多数子类别的 AQ 得分均低于 2.5，Kling 2.6 在方言上的 AQ 为 2.00，是该表中最低的 AQ 分数。

非中文语音。Seedance 2.0 在表20中六种非中文语言的 AQ 分数均达到至少 3.50，西班牙语（AQ 4.14，AVS 4.14）和英语（AQ 4.00，APF 4.20）最高。英语的提示跟随分数达到 4.20，这是该表中的最高 APF。印尼语的 APF（4.14）同样表现出色，提供了第二高的提示跟随分数。Seedance $1 . 5 \mathrm { P r o }$ 总体排名第二，在葡萄牙语 APF（4.00）和日语 APF（3.63）上有竞争力的分数，偶尔在提示跟随方面与 Seedance 2.0 持平或超过。Veo 3.1 在西班牙语 APF 上得分 3.83，是其在所有音频表中的最佳结果，但 AQ 和 AVS 保持在 2.73 到 3.0 之间。Wan 2.6 和 Kling 2.6 远远落后：Kling 2.6 在日语和韩语的 APF 分数为 1.00，而 Wan 2.6 在印尼语的 AVS 和 APF 上下降至 1.71。表 19 细粒度 I2V 音频评估中文语音。$\mathrm { A Q = }$ 音频质量与表现力，$\mathrm { A V S } =$ 音频-视觉同步，APF $=$ 音频提示跟随。评分范围为 1 到 5。

<table><tr><td rowspan="2" colspan="2">Model</td><td colspan="3">Chinese Dialect I Lip Sync</td><td colspan="3">Chinese Conversation</td><td colspan="3">Variety Show Voice</td><td colspan="3">Chinese Opera</td></tr><tr><td>AQ</td><td>AVS</td><td>APF</td><td>AQ</td><td>AVS</td><td>APF</td><td>AQ</td><td>AVS</td><td>APF</td><td>AQ</td><td>AVS</td><td>APF</td></tr><tr><td>Kling 2.6 [10]</td><td>2.00</td><td>2.25</td><td></td><td>2.25</td><td>2.33</td><td>2.08</td><td>2.33</td><td>2.13</td><td>2.13</td><td>2.25</td><td>2.50</td><td>2.38</td><td>2.13</td></tr><tr><td>Wan 2.6 [1]</td><td></td><td>2.46</td><td>2.15</td><td>2.92</td><td>2.33</td><td>2.08</td><td>2.75</td><td>2.43</td><td>3.00</td><td>3.00</td><td>2.38</td><td>2.38</td><td>2.13</td></tr><tr><td>Veo 3.1 [8]</td><td></td><td>2.09</td><td>2.45</td><td>2.18</td><td>2.20</td><td>2.50</td><td>2.10</td><td>2.14</td><td>2.29</td><td>1.86</td><td>2.25</td><td>2.75</td><td>1.75</td></tr><tr><td>Seedance 1.5 Pro [16]</td><td>2.92</td><td></td><td>3.00</td><td>2.92</td><td>2.25</td><td>2.83</td><td>3.08</td><td>3.00</td><td>2.75</td><td>3.13</td><td>3.00</td><td>2.88</td><td>2.38</td></tr><tr><td>Kling 3.0 [12]</td><td></td><td>3.17</td><td>3.08</td><td>3.08</td><td>3.09</td><td>2.73</td><td>3.00</td><td>2.75</td><td>2.88</td><td>3.13</td><td>2.88</td><td>3.00</td><td>1.88</td></tr><tr><td>Seedance 2.0</td><td></td><td>3.23</td><td>3.46</td><td>3.31</td><td>3.92</td><td>3.42</td><td>4.08</td><td>3.13</td><td>4.00</td><td>4.00</td><td>3.75</td><td>3.38</td><td>2.50</td></tr></table>

表20 非中文语音的细粒度 I2V 音频评估。评分范围为 1 到 5。

<table><tr><td>Model</td><td colspan="3">English</td><td colspan="3">Japanese</td><td colspan="3">Korean</td><td colspan="3">Indonesian</td><td colspan="3">Portuguese</td><td colspan="3">Spanish</td></tr><tr><td></td><td>AQ</td><td>AVS</td><td>APF</td><td>AQ</td><td>AVS</td><td>APF</td><td>AQ</td><td>AVS</td><td>APF</td><td>AQ</td><td>AVS</td><td>APF</td><td>AQ</td><td>AVS</td><td>APF</td><td>AQ</td><td>AVS</td><td>APF</td></tr><tr><td>Kling 2.6 [10]</td><td>2.40</td><td>2.33</td><td>2.40</td><td>1.88</td><td>2.25</td><td>1.00</td><td>1.57</td><td>2.29</td><td>1.00</td><td>2.29</td><td>2.00</td><td>1.29</td><td>2.38</td><td>2.38</td><td>1.38</td><td>2.29</td><td>2.29</td><td>1.57</td></tr><tr><td>Wan 2.6 [1]</td><td>2.33</td><td>2.40</td><td>2.40</td><td>2.25</td><td>2.25</td><td>2.13</td><td>2.13</td><td>2.25</td><td>2.75</td><td>2.29</td><td>1.71</td><td>1.71</td><td>2.13</td><td>2.13</td><td>2.38</td><td>2.20</td><td>2.20</td><td>2.20</td></tr><tr><td>Veo 3.1 [8]</td><td>3.21</td><td>2.71</td><td>2.93</td><td>3.00</td><td>2.57</td><td>2.71</td><td>2.88</td><td>2.75</td><td>3.13</td><td>2.83</td><td>2.33</td><td>3.00</td><td>2.86</td><td>2.86</td><td>3.00</td><td>3.00</td><td>3.00</td><td>3.83</td></tr><tr><td>Seedance 1.5 Pro [16]</td><td>3.33</td><td>3.13</td><td>3.40</td><td>3.13</td><td>3.13</td><td>3.63</td><td>3.13</td><td>3.00</td><td>3.50</td><td>3.14</td><td>3.14</td><td>3.00</td><td>2.88</td><td>3.13</td><td>4.00</td><td>3.29</td><td>3.14</td><td>3.43</td></tr><tr><td>Kling 3.0 [12]</td><td>3.07</td><td>3.00</td><td>2.80</td><td>2.88</td><td>2.88</td><td>2.50</td><td>2.63</td><td>2.88</td><td>3.25</td><td>3.00</td><td>3.57</td><td>1.71</td><td>2.88</td><td>2.88</td><td>3.00</td><td>3.00</td><td>3.00</td><td>3.00</td></tr><tr><td>Seedance 2.0</td><td>4.00</td><td>3.93</td><td>4.20</td><td>4.00</td><td>3.63</td><td>3.13</td><td>3.75</td><td>3.38</td><td>3.38</td><td>3.71</td><td>3.71</td><td>4.14</td><td>3.50</td><td>3.63</td><td>3.63</td><td>4.14</td><td>4.14</td><td>4.00</td></tr></table>

表21 细粒度 I2V 音频在复合语音任务上的评估。评分范围为1到5。

<table><tr><td rowspan="2">Model</td><td colspan="3">Singing / Rap</td><td colspan="3">Off-Screen Voice</td><td colspan="3">Spatial Scene</td><td colspan="3">Non-Verbal Voice</td></tr><tr><td>AQ</td><td>AVS</td><td>APF</td><td>AQ</td><td>AVS</td><td>APF</td><td>AQ</td><td>AVS</td><td>APF</td><td>AQ</td><td>AVS</td><td>APF</td></tr><tr><td>Kling 2.6 [10]</td><td>2.67</td><td>2.33</td><td>3.22</td><td>2.50</td><td>2.38</td><td>2.50</td><td>2.20</td><td>2.20</td><td>2.40</td><td>2.23</td><td>2.38</td><td>2.46</td></tr><tr><td>Wan 2.6 [1]</td><td>2.50</td><td>2.30</td><td>3.00</td><td>2.43</td><td>2.14</td><td>2.57</td><td>2.20</td><td>2.30</td><td>2.40</td><td>2.08</td><td>2.15</td><td>2.54</td></tr><tr><td>Veo 3.1 [8]</td><td>3.30</td><td>3.20</td><td>3.80</td><td>3.00</td><td>2.67</td><td>1.83</td><td>2.88</td><td>3.00</td><td>2.50</td><td>2.45</td><td>2.73</td><td>2.73</td></tr><tr><td>Seedance 1.5 Pro [16]</td><td>2.80</td><td>2.90</td><td>2.90</td><td>3.13</td><td>2.50</td><td>2.88</td><td>3.10</td><td>3.00</td><td>2.40</td><td>2.85</td><td>2.85</td><td>3.23</td></tr><tr><td>Kling 3.0 [12]</td><td>3.30</td><td>3.10</td><td>3.30</td><td>2.88</td><td>2.50</td><td>2.88</td><td>2.90</td><td>2.80</td><td>2.30</td><td>2.69</td><td>2.62</td><td>3.15</td></tr><tr><td>Seedance 2.0</td><td>3.90</td><td>3.60</td><td>4.10</td><td>3.75</td><td>3.75</td><td>3.88</td><td>3.30</td><td>3.20</td><td>3.30</td><td>3.54</td><td>3.54</td><td>3.54</td></tr></table>

VoiceComposite.Seedance 2.0 在表21中的所有四个复合声类别中均领先。跨语言的歌唱、说唱和器乐音频表现良好，旋律与提示的上下文相匹配。歌唱/说唱在APF上得分4.10——该模型生成的歌词和旋律与提示的风格相符。非屏幕声音的得分为3.75/3.75/3.88，即使在说话者不可见时，音频-视觉节奏依然紧凑。Veo 3.1 在歌唱APF上表现突出（3.80），是其在所有复合任务中的最佳结果，但在非屏幕声音APF上降至1.83。Kling 3.0 在歌唱AQ上得分为3.30，但在空间场景APF上仅为2.30。非屏幕叙述的音频-视觉同步是大多数竞争者的难点——Kling 3.0 和 Seedance 1.5 Pro 的AVS得分均为2.50。

声音效果。Seedance 2.0 在所有五个声音效果子类别的 AVS 中领先，并在表 22 中有四个 AQ 评分上表现优秀；Seedance 1.5 Pro 在背景/环境 AQ 上略占优势（3.30 对比 3.20）。语音、声音效果和音频层次分明——输出的音效听起来像是组合音轨，而非孤立的音轨堆叠在一起。背景/环境音在 APF 上达到 4.00——模型将背景音乐和环境音与视频节奏相匹配。物体-物理事件在 APF 上得分 3.86，动作音效与屏幕上的运动同步。Seedance 1.5 Pro 在背景音（APF 3.60）和动物声音（AQ 3.11）上具有竞争力，在多个子类别中排名第二。Kling 2.6 在动物声音 APF 上得分 0.56——几乎没有遵循提示——是所有音频表中最低的值。Wan 2.6 也面临困难，在动物声音 AQ 上得分 2.00，在物体-物理事件 AQ 上降至 1.92。表 22 声音效果的细粒度 I2V 音频评估。评分范围为 1 到 5。

<table><tr><td rowspan="2">Model</td><td colspan="3">Dialogue- nteraction</td><td colspan="3">Object-Physical vents</td><td colspan="3">Animal Sound</td><td colspan="3">Background / Ambient</td><td colspan="3">Special Effects (ASMR, etc.)</td></tr><tr><td>AQ</td><td>AVS</td><td>APF</td><td>AQ</td><td>AVS</td><td>APF</td><td>AQ</td><td>AVS</td><td>APF</td><td>AQ</td><td>AVS</td><td>APF</td><td>AQ</td><td>AVS</td><td>APF</td></tr><tr><td>Kling 2.6 [10]</td><td>2.00</td><td>2.00</td><td>2.00</td><td>2.46</td><td>2.38</td><td>2.62</td><td>2.00</td><td>1.89</td><td>0.56</td><td>1.60</td><td>1.90</td><td>2.30</td><td>2.25</td><td>2.44</td><td>2.38</td></tr><tr><td>Wan 2.6 [1]</td><td>1.86</td><td>2.14</td><td>2.86</td><td>1.92</td><td>2.23</td><td>2.23</td><td>2.00</td><td>1.89</td><td>2.89</td><td>2.22</td><td>2.33</td><td>2.89</td><td>2.00</td><td>2.00</td><td>2.33</td></tr><tr><td>Veo 3.1 [8]</td><td>2.50</td><td>2.50</td><td>2.75</td><td>2.79</td><td>2.57</td><td>3.14</td><td>2.33</td><td>2.44</td><td>2.78</td><td>2.50</td><td>2.50</td><td>3.20</td><td>2.86</td><td>2.71</td><td>3.14</td></tr><tr><td>Seedance 1.5 Pro [16]</td><td>3.00</td><td>2.75</td><td>3.13</td><td>2.86</td><td>2.86</td><td>3.07</td><td>3.11</td><td>3.00</td><td>3.11</td><td>3.30</td><td>3.00</td><td>3.60</td><td>3.13</td><td>3.19</td><td>2.94</td></tr><tr><td>Kling 3.0 [12]</td><td>2.88</td><td>2.25</td><td>3.00</td><td>2.77</td><td>2.69</td><td>3.00</td><td>2.78</td><td>2.78</td><td>3.00</td><td>2.80</td><td>2.90</td><td>3.30</td><td>2.75</td><td>2.75</td><td>2.63</td></tr><tr><td>Seedance 2.0</td><td>3.50</td><td>3.00</td><td>3.88</td><td>3.57</td><td>3.50</td><td>3.86</td><td>3.56</td><td>3.22</td><td>3.44</td><td>3.20</td><td>3.50</td><td>4.00</td><td>3.44</td><td>3.56</td><td>3.81</td></tr></table>

表23 精细化的 I2V 音频评估，涉及乐器、双通道音频和用户生成内容创意任务。

<table><tr><td rowspan="2">Model</td><td colspan="3">Instruments &amp; Audio</td><td colspan="3">Dual-Channel Audio</td><td colspan="3">UGC Creative / Portrait</td></tr><tr><td>AQ</td><td>AVS</td><td>APF</td><td>AQ</td><td>AVS</td><td>APF</td><td>AQ</td><td>AVS</td><td>APF</td></tr><tr><td>Kling 2.6 [10]</td><td>2.50</td><td>2.86</td><td>2.57</td><td>2.00</td><td>2.07</td><td>2.07</td><td>2.27</td><td>2.36</td><td>2.45</td></tr><tr><td>Wan 2.6 [1]</td><td>2.29</td><td>2.36</td><td>2.64</td><td>2.08</td><td>1.92</td><td>2.38</td><td>2.09</td><td>2.45</td><td>2.73</td></tr><tr><td>Veo 3.1 [8]</td><td>2.87</td><td>3.07</td><td>3.00</td><td>2.43</td><td>2.71</td><td>2.36</td><td>2.64</td><td>2.55</td><td>3.00</td></tr><tr><td>Seedance 1.5 Pro [16]</td><td>3.13</td><td>3.07</td><td>2.73</td><td>3.13</td><td>2.93</td><td>2.87</td><td>3.00</td><td>2.64</td><td>3.45</td></tr><tr><td>Kling 3.0 [12]</td><td>3.00</td><td>2.67</td><td>3.00</td><td>2.67</td><td>2.80</td><td>2.47</td><td>2.91</td><td>2.91</td><td>3.00</td></tr><tr><td>Seedance 2.0</td><td>3.60</td><td>3.27</td><td>3.80</td><td>3.47</td><td>3.53</td><td>3.27</td><td>3.64</td><td>3.64</td><td>3.82</td></tr></table>

其他音频。在表23中，Seedance 2.0 在乐器与音频 APF 上得分为 3.80，生成与提示匹配的乐器声音和旋律。双通道 AVS 得分为 3.53，其立体声分离能够跟踪视觉场景。UGC 创意/肖像分别得分为 3.64/3.64/3.82，是该表中最强的子类别。Seedance 1.5 Pro 在 UGC APF 中名列第二（3.45）和乐器 AQ（3.13）。双通道音频在竞争对手中普遍表现较弱：Wan 2.6 在 AVS 上得分 1.92，Kling 2.6 得分 2.07，均低于可用性标准。音频平均行确认了整体排名：Seedance 2.0（3.61/3.54/3.70），Seedance 1.5 Pro（3.07/2.95/3.10），Kling 3.0（2.89/2.83/2.85），Ve0 3.1（2.68/2.69/2.79），Kling 2.6（2.21/2.27/2.21），Wan 2.6（2.20/2.18/2.55）。

# 2.5 Reference-to-Video Evaluation on SeedVideoBench 2.0

# 2.5.1 Quantitative Results

Table Reference-to-vido (R2V) evaluation results.Multimodal Task Following and Prompt Following are rated 13, other dimensions are rated 15.   

<table><tr><td>Model</td><td>Multimodal Task Following</td><td>Editing Consistency</td><td>Reference Alignment</td><td>Motion Quality</td><td>Prompt Following</td></tr><tr><td>Vidu Q2 Pro [18]</td><td>2.13</td><td>2.29</td><td>1.79</td><td>2.38</td><td>2.08</td></tr><tr><td>Kling 01 [11]</td><td>2.30</td><td>2.89</td><td>2.32</td><td>2.30</td><td>1.95</td></tr><tr><td>Kling 3.0 [12]</td><td>2.32</td><td>3.37</td><td>2.37</td><td>2.36</td><td>1.95</td></tr><tr><td>Seedance 2.0</td><td>2.50</td><td>3.54</td><td>3.03</td><td>3.24</td><td>2.52</td></tr></table>

Seedance 2.0 leads all evaluated models on R2V, outperforming Kling 3 Omni [12], Kling O1 [11], and Vidu Q2 Pro [18] across every dimension. It supports more multi-modal task types with higher accuracy—beyond subject, style, motion reference, and video editing supported by competitors, Seedance 2.0 also handles creative and visual-effects reference, video continuation and extension, and combined tasks such as motion reference $^ +$ subject reference, with fewer issues of missing or confused input materials. Reference alignment is best across subject appearance and voice, motion, and style, with clear advantages in subject identity and style preservation. Motion quality—vividness, physical plausibility, and structural stability—is uniformly stronger, with stability as thelargest lead Prompt folowing is alsostrongest, particularly on long-text and complex narratives, visual effects, dialogue, text rendering, and open-ended instructions. Table 24 quantifies this: Seedance 2.0 ranks first on all five dimensions, scoring 2.50 and 2.52 on multimodal task following and prompt following (13 scale), and 3.54, 3.03, 3.24 on editing consistency, reference alignment, and motion quality (15 scale). The gaps are smallest on editing consistency (Kling 3.0 trails by 0.17) and largest on motion quality (0.860.94 behind across al competitors) and reference alignment (0.661.24 behind). Vidu Q2 Pro scores lowest on three of five dimensions. Kling 3.0 and Kling O1 trade second and third depending on the dimension, but neither approaches Seedance 2.0 on motion quality or prompt following.

Table 25 R2V multi-modal task support across models. $\checkmark =$ supported, $\pmb { x } = \mathrm { n o t }$ supported.   

<table><tr><td>Task</td><td>Input Modality</td><td></td><td>Seedance 2.0 Kling 3 Omni [12] Vidu Q2 Pro [18] Kling 01 [1]</td><td></td><td></td></tr><tr><td rowspan="4">Subject Reference</td><td>Image Reference</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td></tr><tr><td>Video Reference</td><td>✓</td><td></td><td>✓</td><td>X</td></tr><tr><td>Audio-Visual Reference</td><td>✓</td><td>✓</td><td>✓</td><td>X</td></tr><tr><td>Audio + Image Reference</td><td>✓</td><td>✓</td><td>✓</td><td>X</td></tr><tr><td rowspan="3">Motion Reference</td><td>Video Motion Reference</td><td>:</td><td></td><td></td><td></td></tr><tr><td>Video Motion Reference + Image Reference</td><td></td><td>:</td><td>:</td><td>;</td></tr><tr><td>Video Motion Reference + First Frame</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td></tr><tr><td rowspan="3">Visual Effects Creative Ref.</td><td>Visual Effects / Creative Reference</td><td>✓</td><td>X</td><td>X</td><td>X</td></tr><tr><td>Visual Effects / Creative Reference + Image Reference</td><td>✓</td><td>X</td><td>X</td><td>X</td></tr><tr><td>Visual Effects / Creative Reference + First Frame</td><td>✓</td><td>X</td><td>X</td><td>X</td></tr><tr><td rowspan="4">Style Reference</td><td>Style Image Reference</td><td>√</td><td>X</td><td></td><td></td></tr><tr><td>Style Image + Subject Image Reference</td><td>✓</td><td>X</td><td>:</td><td>✓ ✓</td></tr><tr><td>Style Video Reference</td><td>✓</td><td>X</td><td>✓</td><td>✓</td></tr><tr><td>Style Video + Subject Image Reference</td><td>✓</td><td>X</td><td>✓</td><td></td></tr><tr><td>Video</td><td>Video Instruction Editing</td><td></td><td>✓</td><td>✓</td><td>✓</td></tr><tr><td>Editing</td><td>Video Reference Image Editing</td><td>;</td><td>✓</td><td>✓</td><td>✓</td></tr><tr><td rowspan="4">Continuation / Extension</td><td>Continuation</td><td>✓</td><td>X</td><td>X</td><td>X</td></tr><tr><td>Continuation + Subject Image Reference</td><td>✓</td><td>X</td><td>X</td><td>X</td></tr><tr><td>Extension</td><td>✓</td><td>X</td><td>X</td><td>X</td></tr><tr><td>Extension + Subject Image Reference</td><td></td><td>X</td><td>×</td><td>X</td></tr></table>

Table 25 compares multi-modal task support. Seedance 2.0 supports 20 of 22 input modalities—the broadest of any model. The two unsupported tasks (subject audio-visual $^ +$ audio reference, video audio editing) are unsupported by every model. Three task groups are exclusive to Seedance 2.0:all three visual effects / creative reference variants and all four continuation /extension variants, totaling 7 tasks no competitor can handle. Kling 3 Omni supports 9 of 22, lacking style reference, visual effects / creative reference, and continuation /extension. Vidu Q2 Pro supports 13 of 22, covering style reference but missing visual effects/ creative reference and continuation extension. Klin O1s the most limited at 10 of 22, additionally lacking video-based subject reference and audio-visual inputs.

Seedance 2.0 achieves the best overall subject reference quality in both appearance and voice across all multi-modal competitors, with a clear lead in appearance consistency. As shown in Table 26, on image-based subject reference, Seedance 2.0 scores 2.80 on task following (13 scale) with $1 0 0 \%$ 2-point rate and $8 0 \%$ 3-point rate, ahead of Kling O1 (2.71, $7 3 . 6 8 \%$ ), Vidu Q2 Pro (2.58, $6 9 . 7 0 \%$ ), and Kling 3 Omni (2.50, 50%). The reference alignment gap is wider: Seedance 2.0 scores 3.18 vs. Kling O1 at 2.71 and Vidu Q2 Pro at 1.91, a 1.27-point deficit for the latter. On video-based subject reference, Seedance 2.0 scores 2.95 on task following with 95% of outputs reaching 3 points, and 3.35 on reference alignment—Vidu Q2 Pro trails at 2.00, a 1.35-point gap. For first-video reference, Sora 2 leads on task following (3.00, with $1 0 0 \%$ 3-point rate), while Seedance 2.0 (2.89) and Kling 3 Omni (2.91) are close behind; on reference alignment, Seedance 2.0 and Sora

Table 26 R2V subject reference evaluation results.  denotes unsupported tasks. Task Fol. (Multimodal Task Following) is rated 13, Ref. Align. (Reference Alignment) is rated 15.   

<table><tr><td rowspan="2">Model</td><td colspan="2">Subject Ref. Image</td><td colspan="2">Subject Ref. Video</td><td colspan="2">Subject Ref. First Video</td><td colspan="2">Subject Ref. Image &amp; Audio</td></tr><tr><td>Task Fol.</td><td>Ref. Align.</td><td>Task Fol.</td><td>Ref. Align.</td><td>Task Fol.</td><td>Ref. Align.</td><td>Task Fol.</td><td>Ref. Align.</td></tr><tr><td>Veo 3.1 [8]</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Sora 2 [14]</td><td></td><td></td><td></td><td></td><td>3.00</td><td>3.27</td><td></td><td></td></tr><tr><td>Wan 2.6 [1]</td><td></td><td></td><td></td><td></td><td>2.68</td><td>2.42</td><td></td><td></td></tr><tr><td>Kling O1 [11]</td><td>2.71</td><td>2.71</td><td></td><td></td><td>−</td><td>−</td><td></td><td></td></tr><tr><td>Vidu Q2 Pro [18]</td><td>2.58</td><td>1.91</td><td>2.50</td><td>2.00</td><td>—</td><td></td><td></td><td></td></tr><tr><td>Kling 3 Omni [12]</td><td>2.50</td><td>2.55</td><td>2.67</td><td>2.50</td><td>2.91</td><td>2.82</td><td>2.11</td><td>2.05</td></tr><tr><td>Seedance 2.0</td><td>2.80</td><td>3.18</td><td>2.95</td><td>3.35</td><td>2.89</td><td>3.27</td><td>2.29</td><td>2.37</td></tr></table>

2 tie at 3.27. Image & audio combined reference is supported only by Seedance 2.0 and Kling 3 Omni, with Seedance 2.0 scoring 2.29 vs. 2.11 on task following—the low absolute scores for both models indicate that joint image-audio conditioning remains a difficult problem.

Table 27 R2V motion and style reference evaluation results. denotes unsupported tasks. Task Fol. (Multimodal Task Following) is rated 13, Ref. Align. (Reference Alignment) and First Frame Pres. are rated 15.   

<table><tr><td rowspan="2">Model</td><td colspan="3">Motion Reference</td><td colspan="2">Style Reference</td></tr><tr><td>Task Fol.</td><td>Ref. Align.</td><td>First Frame Pres.</td><td>Task Fol.</td><td>Ref. Align.</td></tr><tr><td>Veo 3.1 [8]</td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Sora 2 [14]</td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Wan 2.6 [1]</td><td></td><td>−</td><td></td><td></td><td>—</td></tr><tr><td>Kling O1 [11]</td><td>2.19</td><td>1.68</td><td>3.46</td><td>1.96</td><td>1.84</td></tr><tr><td>Vidu Q2 Pro [18]</td><td>1.92</td><td>1.14</td><td>2.57</td><td>2.15</td><td>1.85</td></tr><tr><td>Kling 3 Omni [12]</td><td>2.20</td><td>1.97</td><td>4.31</td><td>−</td><td>−</td></tr><tr><td>Seedance 2.0</td><td>2.60</td><td>2.64</td><td>2.71</td><td>2.57</td><td>2.37</td></tr></table>

Seedance 2.0 produces the best reference alignment for body motion, visual effects, and creative sequences, whilecompetitors frequently fail to reproduce referenced effects or capture complete body movements.Table 27 shows Seedance 2.0 scoring 2.60 on motion reference task following, ahead of Kling 3 Omni (2.20), Kling O1 (2.19), and Vidu Q2 Pro (1.92). On reference alignment, the gap widens: Seedance 2.0 scores 2.64, while all competitors fall below 2.0—Vidu Q2 Pro scores only 1.14, meaning most outputs bear little resemblance to the reference motion. One exception: on first-frame preservation, Kling 3 Omni scores 4.31, well above Seedance 2.0's 2.71. Kling 3 Omni tends to keep the first frame nearly unchanged but produces weaker subsequent motion, while Seedance 2.0 generates more dynamic video at the cost of lower first-frame fidelity. On style reference, Seedance 2.0 leads with 2.57 on task following ( $6 0 \%$ 3-point rate) vs. Vidu Q2 Pro (2.15, $3 3 . 3 3 \%$ ) and Kling O1 (1.96, 10.71%). Kling 3 Omni does not support style reference at all. Reference alignment follows the same order: 2.37, 1.85, 1.84. When combining style and subject reference, Seedance 2.0 produces more accurate responses and better generation quality; competitors frequently misinterpret the task as reference-image editing or produce artifacts, with Kling 3 Omni exhibiting this issue most often.

Video editing is the most competitive R2V task. In Table 28, Kling O1 slightly leads on task following (2.29 vs. Seedance 2.0's 2.20), and Kling 3 Omni is close at 2.24—all three within 0.09 points. However, Seedance 2.0 pulls ahead on reference alignment (3.79 vs. Kling O1's 3.03) and editing consistency (3.75 vs. Kling 3 Omni's 3.09). Seedance 2.0 responds better to long-text and multi-edit instructions and handles complex editing tasks more completely, while also producing more acurate results for well-known IP references. All models share common failure modes: unresponsive edits and unintended modifications to non-edit regions.

Video continuation is currently supported only by Seedance 2.0, which scores 2.88 on task following and 3.18 on reference alignment. It handles complex narratives and long-text continuation prompts wel, though issues remain with color consistency, multi-subject omission, and subject duplication.

For video extension, Seedance 2.0 and Veo 3.1 are the only two models evaluated, but they differ in scope

Table RV video editing, continuation, and extension evaluation results  denotes unsupported tasks.Task Fol (Multimodal TaskFollowing) is rated 3, Ref.Align.(ReferenceAlignment), Edit.Consist. Editig Consisency), and other dimensions are rated 15.   

<table><tr><td rowspan="2">Model</td><td colspan="3">Video Editing</td><td colspan="2">Video Continuation</td><td colspan="2">Video Extension</td></tr><tr><td>Task Fol.</td><td>Ref. Align.</td><td>Edit. Consist.</td><td>Task Fol.</td><td>Ref. Align.</td><td>Task Fol.</td><td>Ref. Align.</td></tr><tr><td>Veo 3.1 [8]</td><td></td><td></td><td></td><td></td><td></td><td>2.78</td><td>3.44</td></tr><tr><td>Sora 2 [14]</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Wan 2.6 [1]</td><td>2.29</td><td>3.03</td><td>2.78</td><td></td><td></td><td></td><td></td></tr><tr><td>Kling O1 [11] Vidu Q2 Pro [18]</td><td>2.02</td><td>2.58</td><td>2.22</td><td></td><td></td><td></td><td></td></tr><tr><td>Kling 3 Omni [12]</td><td>2.24</td><td>2.71</td><td>3.09</td><td></td><td></td><td></td><td></td></tr><tr><td>Seedance 2.0</td><td>2.20</td><td>3.79</td><td>3.75</td><td>2.88</td><td>3.18</td><td>1.93</td><td>3.28</td></tr></table>

Seedance 2.0 accepts arbitrary uploaded videos for extension and supports combining extension with subject ima input, whileVeo3. can ly extendvideos  generateitsel. Despite broader input support, Seedance 2.0's extension quality trails $\mathrm { V e o ~ 3 . 1 }$ notably—Veo 3.1 scores 2.78 on task following $( 8 8 . 8 9 \%$ 3-point rate) vs. Seedance 2.0's 1.93 $( 3 1 . 8 2 \% )$ ), and 3.44 vs. 3.28 on reference alignment, making extension Seedance 2.0's weakest R2V task.

# 2.6 Visualization Results

Leveraging significant advancements in foundational capabilities and Multimodal Task Performance, Seedance 2.0 will deliver an entirely new creative experience for users. It is capable of synthesizing temporally precise and complex interactive scenes with high fidelity. As shown in the first and second row of Figure 4, the generation process maintains exceptional motion quality by strictly adhering to real-world physical laws of motion, avoiding physical anomalies commonly observed in earlier AI-generated videos. For example, in the skating scenario, the model effectively renders a series of highly demanding maneuvers—such as synchronized take-offs, mid-air rotations, and precise landings. In response to the diversified demands of video content production, Seedance 2.0 demonstrates exceptional scenario adaptability in the third row o Figure 4. Whether applied to commercial advertising, television visual effects, video game animation, or explainer videos, the model consistently delivers high-quality generation results and robust multimodal task performance. By replacing complex visual effects pipelines and live-action workflows with AI-driven generation, Seedance 2.0 significantly reduces the production costs of professional audio and video content, shortens production cycles, and empowers both creators and enterprises to more effectively realize their creative visions.

![](images/9.jpg)  
black backgrounde ottome ramestylized artistisubtite appear alongside oiceover:   
Figure 4 Visualization of text-to-video (T2V) and image-to-video (I2V) generation.

# References

[1] Alibaba Group. Wan2.6. https://wan.video/introduction/wan2.6, 2025.   
[2] Arena AI. Arena ai leaderboard. https://arena.ai/leaderboard.   
[3] ByteDance Seed Team. Seed2.0 Model Card: Towards Intelligence Frontier for Real-World Complexity.https://lf3-static.bytednsdoc.com/obj/eden-cn/lapzild-tss/ljhwZthlaukjlkulzlp/seed2/0214/ Seed2.0%20Mode1%20Card.pdf, 2026.   
[4] Chaorui Deng, Deyao Zhu, Kunchang Li, Chenhui Gou, Feng Li, Zeyu Wang, Shu Zhong, Weihao Yu, Xiaonan Nie, Ziang Song, et al. Emerging properties in unifed multimodal pretraining. arXiv preprint arXiv:2505.14683, 2025.   
[5] Yu Gao, Lixue Gong, Qiushan Guo, Xiaoxia Hou, Zhichao Lai, Fanshi Li, Liang Li, Xiaochen Lian, Chao Liao, Liyang Liu, et al. Seedream 3.0 technical report. arXiv preprint arXiv:2504.11346, 2025.   
[6] Yu Gao, Haoyuan Guo, Tuyen Hoang, Weilin Huang, Lu Jiang, Fangyuan Kong, Huixia Li, Jashi Li, Liang Li, Xiaojie Li, et al. Seedance 1.0: Exploring the boundaries of video generation models. arXiv preprint arXiv:2506.09113, 2025.   
[] Lixue Gong, Xiaoxia Hou, Fanshi Li, Liang Li, Xiochen Lian, Fei Liu, Liyang Liu, Wei Liu, Wei Lu, Yichun Shi,et al. Seedream 2.0:A native chinese-english bilingual imagegeneration foundation model. arXiv preprint arXiv:2503.07703, 2025.   
[8] Google DeepMind. Veo 3.1. https://deepmind.google/models/veo, 2025.   
[9] Dong Guo, Famng Wu, Feida Zhu, Fuxing Leng, Guang Shi, Haobn Chen, Hoqi Fan, Jan Wang, Jianyu Jiang, Jiawei Wang, et al. Seed1. 5-vl technical report. arXiv preprint arXiv:2505.07062, 2025.   
[10] Kuaishou Technology. Kling video 2.6. https://kling.ai, 2025.   
[11] Kuaishou Technology. Kling o1. https://kling.ai, 2025.   
[12] Kuaishou Technology. Kling 3.0. https://kling. ai, 2026.   
[13] Chao Liao, Liang Liu, Xun Wang, Zhengxiong Luo, Xinyu Zhang, Wenlang Zhao, Jie Wu, Liang Li, Zhi Tan, and Weilin Huang. Mogao: An omni foundation model for interleaved multi-modal generation. arXiv preprint arXiv:2505.05472, 2025.   
[14] OpenAI. Sora 2. https://openai.com/index/sora-2/, 2025.   
[15] Team Seawead, Ceyuan Yang, Zhijie Lin, Yang Zhao, Shanchuan Lin, Zhibei Ma, Haoyuan Guo, Hao Chen, Lu Qi Sen Wang, e l. Seawee7b:Cost-efective traiing of video generation oundation modelarXiv preprnt arXiv:2504.08685, 2025.   
[16] Team Seedance, Heyi Chen, Siyan Chen, Xin Chen, Yanfei Chen, Ying Chen, Zhuo Chen, Feng Cheng, Tianheng Cheng, Xinqi Cheng, et al. Seedance 1.5 pro: A native audio-visual joint generation foundation model. arXiv preprint arXiv:2512.13507, 2025.   
[17] Team Seedream, Yunpeng Chen, Yu Gao, Lixue Gong, Meng Guo, Qiushan Guo, Zhiyao Guo, Xiaoxia Hou, Weilin Huang, Yixuan Huang, et al. Seedream 4.0 Toward next-generation multimodal image generation. arXiv preprint arXiv:2509.20427, 2025.   
[18] ShengShu Technology. Vidu q2 pro. https://www.vidu. com, 2026.   
[9] Ycu hi en Wang, nd WHuan. ededi:Agageeeeai itrXiv arXiv:2411.06686, 2024.   
[20] Peng Wang, Yichun Shi, Xiaochen Lian, Zhonghua Zhai, Xin Xia, Xuefeng Xiao, Weilin Huang, and Jianchao Yang. Seededit 3.0: Fast and high-quality generative image editing. arXiv preprint arXiv:2506.05083, 2025.   
[1] Jie Wu, Yu Gao, Zilyu Ye, Ming Li, Liang Li, Han Guo, Jie Liu, Zyue Xue, Xii Hou, Wei Li  l. Rewarddance: Reward scaling in visual generation. arXiv preprint arXiv:2509.08826, 2025.   
[2] Zeyue Xue, Je Wu,Yu Gao, Fanu Kong, Lngtin Zhu, MengChen, Zhihg Li, Wi Lu, Qushu, Weilin Huang, et al. Dancegrpo: Unleashing grpo on visual generation. arXiv preprint arXiv:2505.07818, 2025.

# 3 Contributions and Acknowledgments

All authors of Seedance-2.0 are listed in alphabetical order by their last names.

# Team Seedance

De Chen   
Liyang Chen   
Xin Chen   
Ying Chen   
Zhuo Chen   
Zhuowei Chen   
Feng Cheng   
Tianheng Cheng   
Yufeng Cheng   
Mojie Chi   
Xuyan Chi   
Jian Cong   
Qinpeng Cui   
Fei Ding   
Qide Dong   
Yujiao Du   
Haojie Duanmu   
Junliang Fan   
Jiarui Fang   
Jing Fang   
Zetao Fang   
Chengjian Feng   
Yu Gao   
Diandian Gu   
Dong Guo   
Hanzhong Guo   
Qiushan Guo   
Boyang Hao   
Hongxiang Hao   
Haoxun He   
Jiaao He   
Qian He   
Tuyen Hoang   
Heng Hu   
Ruoqing Hu   
Yuxiang Hu   
Jiancheng Huang   
Weilin Huang   
Zhaoyang Huang   
Zhongyi Huang   
Jishuo Jin   
ing Jing   
Ashley Kim   
Shanshan Lao   
Yichong  Leng   
Bingchuan Li   
Gen Li   
Haiteng LI   
Huixia Li   
Jiashi Li   
Ming Li   
Xiaojie Li   
Xingxing Li   
ameng Li   
Yiying Li   
Yu Li   
Yueyan Li   
Chao Liang   
Han Liang   
Jianzhong Liang   
ing Liang   
Wang Liao   
J. H. Lien   
Shanchuan Lin   
Xi Lin   
Feng Ling   
Yue Ling   
Fangfang Liu   
Jiawei Liu   
Jihao Liu   
Jingtuo Liu   
Shu Liu   
Sichao Liu   
Wei Liu   
Xue Lu   
Zuxi Liu   
Ruijie Lu   
Lecheng Lyu   
Jingting Ma   
Tianxiang Ma   
Xiaonan Nie   
Jingzhe Ning   
Junjie Pan   
Xiitong Pan   
Ronggui Peng   
Xueqiong Qu   
Yuxi Ren   
Yuchen Shen   
Guang Shi   
Lei Shi   
Yinglong Song   
Fan Sun   
Li Sun   
Renfei Sun   
Wenjing Tang   
Boyang Tao   
Zirui Tao   
Dongliang Wang   
Feng Wang   
Hlin Wang   
Ke Wang   
Qingyi Wang   
u Wang   
Shuai Wang   
Shulei Wang   
Weichen Wang   
Xuaad Wang   
Yanhui Wang   
Yue Wang   
Yuping Wang   
Yuxn Wang   
Ziji Wang   
iyu Wang   
Guoqiang Wei   
Meng Wei   
Di Wu   
Guohong Wu   
Hanjie Wu   
Huachao Wu   
Jian Wu   
Jie Wu   
Ruolan Wu   
Shaojin Wu   
Xiaohu Wu   
Xinglong Wu   
Yoonghui Wu   
Ruiqi Xia   
Xin Xia   
Xuefeng Xiao   
Shuang Xu   
Bangbang Yang   
Jiaqi Yang   
unki Yang   
Tao Yang   
Yihang Yang   
Zhixiian Yang   
Ziyan Yang   
Fulong Ye   
Bingqian Yi   
Xing Yin   
Yongbin You   
Linxiao Yuan   
Weihong Zeng   
Xuejiao Zeng   
Yan Zeng   
Siyu Zhai   
Zhonghua Zhai

Bowen Zhang Chenlin Zhang Heng Zhang Jun Zhang Manlin Zhang Peiyuan Zhang Shuo Zhang Xiaohe Zhang

Xiaoying Zhang Xinyan Zhang Xinyi Zhang Yichi Zhang Zixiang Zhang Haiyu Zhao Huating Zhao Liming Zhao

Yian Zhao   
Guangcong Zheng   
Jianbin Zheng   
Xiaozheng Zheng   
Zerong Zheng   
Kuan Zhu   
Feilong Zuo