# 2026 年 Inter-X 文本生成双人交互论文与指标

检索截至 2026 年 12 月 22 日。会议按正式主会年份、期刊按卷期年份筛选。主表要求从交互描述生成双方三维动作，允许指定时长和使用模型自身已生成的历史。排除给定一人动作的反应生成、真实动作前缀续写、动作编辑、重建、检索和仅有预印本的论文。结果取自公开论文或项目表，未经本地重跑。

## Inter-X 原始评估体系下的文本生成

按 FID 均值从小到大排列。在查到的五篇中，InterCMDM 的 FID 和文本匹配距离最低，三项 R-Precision 最高。InterDist 的 R@1 与它相差 0.012，FID 相差 0.030。两者来自不同研究，不能由均值断言差异显著。

| 论文 | 发表 | R@1 ↑ | R@2 ↑ | R@3 ↑ | FID ↓ | MM Dist ↓ | Diversity → | MModality ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 真实动作参照 | 多篇共用 | 0.429 | 0.626 | 0.736 | 0.002 | 3.536 | 9.734 | — |
| [InterCMDM][cmd] | ECCV | 0.523±.009 | 0.721±.008 | 0.820±.007 | 0.215±.014 | 3.154±.021 | 9.490±.120 | 2.391±.136 |
| [InterDist][dist] | TVCG 32(3) | 0.511 | — | — | 0.245 | 3.175 | — | — |
| [ARMS 流式版][arms] | ECCV | 0.479±.005 | 0.679±.005 | 0.780±.003 | 0.279±.010 | 3.405±.016 | 9.399±.064 | — |
| [DHVAE][dh] | ICLR | 0.442±.005 | 0.638±.005 | 0.745±.004 | 0.339±.015 | 3.604±.020 | 9.378±.065 | 2.505±.047 |
| [HiTMM][hit] | TVCG 32(7) | 0.425±.003 | 0.614±.004 | 0.727±.003 | 0.373±.012 | 3.677±.013 | 9.371±.064 | 2.316±.065 |

R@k 是 R-Precision 的 Top-k 比例。MM Dist 衡量文本与生成动作的匹配距离。Diversity 越接近真实动作的 9.734 越好。MModality 衡量同一文本下多次生成的差异。± 保留各表所列不确定度，— 表示不适用或未在核对的来源中取得。不同作者的训练、采样与评估实现可能存在差异。

### 逐篇核对

- **InterCMDM**，Yu 和 Fujiwara，[*Block-Causal Diffusion for Autoregressive Human Interaction Generation*][cmd]，第 10 页表 2。第 3.4 节说明首块从高斯噪声开始，后续块使用已生成的历史。取双人生成结果，排除反应生成和其他数据集上的消融。
- **InterDist**，Zhang 等，[Generating Distance-Aware Human-to-Human Interaction Motions From Text Guidance][dist]，2615–2627 页。[作者代码](https://github.com/Jiaqi-zhang/InterDist)确认 Inter-X 文生成双人任务。数值来自[清华计图项目介绍](https://cg.cs.tsinghua.edu.cn/jittor/news/2026-6-19-11-36-00-00-InterDist/)的[表 1 原图](https://cg.cs.tsinghua.edu.cn/jittor/images/download/InterDist-4.jpg)。该页另外列出的 0.653、0.732 属于 InterHuman。未取得 IEEE 完整结果表。
- **ARMS**，Liu 等，[Anchor–Relational Motion Streaming for Seamless Solo-Social Motion Transitions][arms]，第 11 页表 2。Inter-X 仅列流式生成，评估时还原为数据集原生表示。未填入 InterHuman 全窗口成绩。
- **DHVAE**，Geng 等，[Disentangled Hierarchical VAE for 3D Human-Human Interaction Generation][dh]，第 7 页表 1 下半部。报告 20 次生成评估，取完整生成模型一行。
- **HiTMM**，Jiao 等，[Generative Temporal Masked Modeling of Human Interactive Motions][hit]，6857–6870 页。[作者公开论文](https://yunliansun.github.io/papers/HiTMM.pdf#page=8)表 II 的 InterX 部分报告 20 次生成评估，未使用编辑结果。

## 引用时需区分的条件和评估器

**[Interact2Ar，CVPR 2026][ia]** 的[补充材料表 A][supp]使用原始评估器，主文表 2 使用重新训练的全局关节位置评估器。两表均报告 20 次评估。下表列出均值，方便对照不同表格。每一行都保留原来的评估范围。

| 评估器 | 版本 | R@1 ↑ | R@2 ↑ | R@3 ↑ | FID ↓ | MM Dist ↓ | Diversity → | MModality ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 原始全身，表 A | 非自回归 * | 0.433 | 0.623 | 0.727 | 0.255 | 3.618 | 9.066 | 2.820 |
| 原始全身，表 A | 自回归 | 0.441 | 0.631 | 0.737 | 0.148 | 3.581 | 9.147 | 1.529 |
| 关节全身，表 2 | 非自回归 * | 0.436 | 0.643 | 0.757 | 0.556 | 3.246 | 8.916 | 2.743 |
| 关节全身，表 2 | 自回归 | 0.453 | 0.661 | 0.773 | 0.277 | 3.095 | 9.305 | 1.427 |
| 关节身体，表 2 | 非自回归 * | 0.426 | 0.611 | 0.710 | 5.728 | 4.190 | 10.67 | 3.967 |
| 关节身体，表 2 | 自回归 | 0.469 | 0.672 | 0.779 | 0.352 | 3.173 | 9.271 | 1.421 |
| 关节手部，表 2 | 非自回归 * | 0.382 | 0.566 | 0.678 | 0.906 | 3.563 | 8.273 | 3.206 |
| 关节手部，表 2 | 自回归 | 0.422 | 0.629 | 0.745 | 0.257 | 3.111 | 8.614 | 1.439 |

[官方主表评测命令](https://github.com/pabloruizponce/Interact2Ar/blob/a0e053be793ee55414dad458b2d62f3ad9f378f7/README.md#L156-L169)启用 `--first_frame`。[评测代码](https://github.com/pabloruizponce/Interact2Ar/blob/a0e053be793ee55414dad458b2d62f3ad9f378f7/src/evaluation/diff_model_dataset.py#L85-L92)从真实序列开头随机取一帧作为条件。[InterCMDM 表 2][cmd]也将 0.148 标为使用真实起始动作。非自回归版的星号只说明生成方式，未找到独立的评测命令能确认其初始化，故单列。用 HHC 的三套关节评估器比较时，应逐项引用主文表 2，并注明初始条件。

**[CoShMDM，TVCG 32(7)](https://doi.org/10.1109/TVCG.2026.3675725)** 在[项目说明](https://alimanjotho.github.io/coshmdm/)中明确使用文本与体型双条件。其[InterX 结果表原图](https://alimanjotho.github.io/coshmdm/images-paper/fig-quant-eval-interx.png)报告 R@1/2/3 为 0.411/0.610/0.718，FID 0.013±.009，MM Dist 3.628，Diversity 9.488，MModality 3.917，MMPE 0.184，CSim 0.783。表注只明确真实参照行为未修正穿透的原始 InterX。未确认纯文本独立结果。

**[InterMamba，TVCG 32(2)](https://pubmed.ncbi.nlm.nih.gov/41269833/)** 已核实 2026 年 2 月卷期和 1928–1940 页。公开期刊摘要未列 Inter-X 逐项结果，未取得正式版表格，故不从预印本或二手摘要补数。

## 检索边界

查阅 [ICLR](https://proceedings.iclr.cc/paper_files/paper/2026)、[ICML](https://icml.cc/virtual/2026/papers.html)、[NeurIPS](https://neurips.cc/virtual/2026/papers.html)、[CVPR](https://openaccess.thecvf.com/CVPR2026?day=all)、[ECCV](https://eccv.ecva.net/virtual/2026/papers.html) 主会目录。ICCV 在 2026 年无主会。图形学检索涉及 SIGGRAPH、SIGGRAPH Asia、Eurographics、SCA、TOG、CGF，另查 TVCG、TPAMI、IJCV 等期刊。基于题名、摘要、全文及项目材料交叉检索，不能保证覆盖所有未公开全文或未完成索引的工作。

[Text2Interact](https://proceedings.iclr.cc/paper_files/paper/2026/file/a99f732df9b668284b449da0214a3286-Paper-Conference.pdf) 的定量测试使用 InterHuman。[GNOCHI](https://onlinelibrary.wiley.com/doi/10.1111/cgf.70561) 研究近距离交互姿态生成。两者均未查到所需的 Inter-X 文本生成双人动作序列指标。

[cmd]: https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/1102.pdf#page=10
[arms]: https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/11382.pdf#page=11
[dh]: https://proceedings.iclr.cc/paper_files/paper/2026/file/ffd4f5a2ea6b93e9bf5af9264d568cf2-Paper-Conference.pdf#page=7
[hit]: https://doi.org/10.1109/TVCG.2026.3689798
[dist]: https://doi.org/10.1109/TVCG.2026.3651382
[ia]: https://openaccess.thecvf.com/content/CVPR2026/papers/Ruiz-Ponce_Interact2Ar_Full-Body_Human-Human_Interaction_Generation_via_Autoregressive_Diffusion_Models_CVPR_2026_paper.pdf#page=7
[supp]: https://openaccess.thecvf.com/content/CVPR2026/supplemental/Ruiz-Ponce_Interact2Ar_Full-Body_Human-Human_CVPR_2026_supplemental.zip
