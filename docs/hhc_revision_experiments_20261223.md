# HHC 新版论文实验记录

2026 年 12 月 23 日，时间均为 UTC。[工作清单](hhc_revision_plan_20261222.md)中的 Inter-X 生成主表不变。[数值和原始报告 SHA-256](hhc_revision_metrics_20261223.json)可用于核对下列表格。

## InterHuman 的训练准确率与验证结果

**在同一组掩码上，在线模型从 5 万步训到 19.9 万步，训练准确率提高 13.17 个百分点，验证准确率下降 0.73 个百分点。** 选择检查点应看验证生成质量。单独追求训练准确率会偏向更晚的检查点。

| 训练方法 | 步数 | 训练掩码准确率 | 验证掩码准确率 | 验证错配文本准确率 | 验证掩码 NLL ↓ | 验证生成 FID ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 在线裁剪 | 40,000 | 57.24% | 5.35% | 0.57% | 8.061 | 8.591 |
| 固定缓存 | 40,000 | 59.55% | 6.91% | 0.31% | 9.106 | 9.372 |
| 在线裁剪 | 50,000 | 58.84% | 6.29% | 0.88% | 8.247 | 8.488 |
| 在线裁剪 | 199,000 | 72.01% | 5.56% | 0.62% | 8.670 | 待评 |

前四个统计列由 [CPU 脚本](../tools/interhuman_mgt_masked_probe.py)重算。固定 seed 20261223，训练与验证各随机抽 64 条不重合序列，一条一次在线裁剪、镜像和交换，逐人落地。每个模型共用同一批目标、体型、文本和历史随机替换及掩码，pkeep 为 0.5。只统计掩码内的 1,990 个训练 token 和 1,925 个验证 token，不含 END 和 PAD。错配将同批文本循环移动一位，其他输入保持相同。NLL 用自然对数。缓存模型也接受在线裁剪，因此不能直接与其训练日志比。多种动作可能符合相同文本，精确索引命中率只衡量复原这一条参考动作的能力。

最后一列来自原训练内 480 条生成验证，输入参考体型。在线模型最后一次完整验证为 190k / 9.06594，最佳为 50k / 8.48816。缓存模型最后为 40k / 9.37218，最佳为 30k / 9.18200。两者训练 seed 114514。199k 是已保存状态，199600 是旧训练最后一条更新日志。均未用于正式测试。

### 为什么继续用双分支 VQ

[复合表示](interhuman_composite128_20261221.md)已完成 300,999 次更新，含 999 次预热。60 次固定训练内验证中，FK 和直接解码均在 170k 最好，FID 分别为 3.10693 和 3.01040，最终为 3.14199 和 3.11569。原单编码器最佳 190k / 3.24692，双分支最佳 235k / 1.74534。保留双分支。以下结果用[固定验证集脚本](../tools/interhuman_composite_vq_panel.py)独立在 CPU 上复算，同一 480 条、seed 123、裁剪 seed 20260130、原生 Y 轴向上 FK、含末帧、不额外对齐，共 94,216 人帧。训练内部的 InterCLIP FID 与关节 FID 分开报告。

| 指标 | 复合 170k | 复合 300k |
|---|---:|---:|
| 坐标 RMSE，mm | 308.15 | 310.33 |
| Full MPJPE，mm | 348.40 | 349.29 |
| Body MPJPE 不计根关节、不对齐，mm | 349.09 | 349.99 |
| Hands MPJPE | 不适用 | 不适用 |
| 根误差，mm | 333.95 | 334.47 |
| Full joint FID | 待评 | 待评 |
| Body joint FID | 待评 | 待评 |
| Hands joint FID | 不适用 | 不适用 |
| 滑步，mm/帧 | 9.80 | 9.65 |
| 10 cm 跨人关节接触 F1 代理 | 0.5343 | 0.5478 |

### 新对照

只改变历史训练中丢弃文本的方式。原来仅丢弃句向量，matched 以相同的 20% 概率同时置零句向量和词向量，与推理的无文本分支一致。独立体型丢弃、双分支 235k、在线裁剪、batch 64、microbatch 4、seed 114514、学习率 0.0002 和采样设置不变。每 10k 记录 480 条生成验证，到 50k 与历史各同一步对照。正式比较前仍需让各方法只使用相同文本与长度，不能将带真值体型的分数直接并表。

Edmond 运行目录为 `/mnt/8T-HDD/wenning/hhc_migration_20261020/workspace/HHC`。02:28 启动用户服务 `hhc-mgt-floor16-matched-20261223`，主 PID 3609006，Python 3609011，birth 47476963。02:30 GPU 1 被另一项目占用，余量 4,961 MiB 低于历史峰值 5.71 GiB，CLIP 初始化期间首步前暂停。服务 `hhc-mgt-continue-matched-20261223` 的 3610077 持有原 PID 的 pidfd，在竞争进程退出且显存充足后继续同一进程。首个进程在 02:46 继续，02:52 初始化 Adam 状态时，另一进程 3612430 已占 18.51 GiB。首次更新因显存不足失败，退出码 1，step 0，未产生检查点。原 199k、旧 A4000 和旧 InterGen 队列均未重放。训练目录 `output/hhc_mgt_floor16_vq235k_matched_50k_20261223`，控制目录 `output/revision_20261223`，含 matched.log、continue.log、mgt_probe.json 和 usage{170000,300000}.json。

02:54 在空闲 GPU 0 用同一训练配置重新开始。服务 `hhc-mgt-floor16-matched-gpu0-20261223`，主 PID 3613526，Python 3613532，birth 47632708，运行目录下的新输出为 `output/hhc_mgt_floor16_vq235k_matched_50k_gpu0_20261223`。新旧训练 manifest 的 contract 逐字段一致。日志见 `output/revision_20261223/matched_gpu0.log`。03:00:58 已实际更新 2 步，loss 为 9.6829、9.6071，梯度范数 4.7434、2.3287，显存峰值 5.69 GiB。13:42 UTC 正常完成 50k，同一步训练内 FID 为 10.60723，最佳为 40k / 9.95234。详见[五次同一步比较](interhuman_50k_protocol_20261223.md#matched-组的同一步比较)。

## Inter-X 三组增强训练

**两组各有 4,148 条配对增强数据，按现有 MGT 最短 20 token 筛选后实际可抽到各 3,908 条。** [原交付](shape_augmentation_full6238_results_20260930.md)从 6,238 个换形请求中筛选。直接使用另一份旧随机组会同时改变体型来源、样本量和动作组成。

1. [重建对照](../tools/prepare_ssp62_paired_control.py)采用与修复组完全相同的原训练动作、裁剪、SSP-3D 双人体型和性别，读取优化前以完整序列估计的两人网格地面高度。只做常量落地平移和共同首人原点变换，保留源姿态。匹配的处理组额外应用原有物理优化，涵盖接触、穿透、支撑与平滑，不能把组间差异单独归给其中一项。
2. 通过两组完整数据校验，训练、验证和全集划分顺序一致，逐条核对动作名、长度、文本、时段和体型。独立缓存只编码新增动作，原始的 9,664 对训练和验证 token 与时段文件沿用相同历史缓存。
3. [真实加载器检查](../tools/audit_ssp62_training_pairs.py)验证增强组可抽样 ID 和顺序完全一致。去除随机首尾丢弃前，对每条取前至多 37 个 token，共 129,617 个位置，身体、手和根索引分别改变 30.00%、6.82% 和 22.86%。这是输入差异，不代表训练收益。

| 组别 | 训练名单 | 缓存可用 | 至少 20 token | 每轮完整批次 |
|---|---:|---:|---:|---:|
| 原始 | 9,110 | 9,095 | 8,617 | 134 |
| 原始加随机换形 | 13,258 | 13,243 | 12,525 | 195 |
| 原始加换形修复 | 13,258 | 13,243 | 12,525 | 195 |

[训练入口](../tools/run_interx_ssp62_ablation.sh)复用 no-MGT-shape 配置和 175k VQ，VQ 解码器保留体型。三个全新训练从同一 seed 114514 开始，batch 64，保持 300k 的优化器日程，统一在 50k 验证后停止，比较相同更新数。训练沿用项目在线 W&B 记录，未使用旧测试分数选点。生成质量与未见体型泛化分开验证，后者需要未参与训练或调参的体型。

03:01 在确认 GPU 1 空闲后，启动[三组单次队列](../tools/queue_interx_ssp62_ablation.py)。InterHuman 单独使用 GPU 0，两项实验没有数据依赖。Edmond 服务 `hhc-interx-ssp62-gpu1-20261223`，Restart=no，PID 3614351。原始组 Python 3614357，birth 47675525，实际设备 UUID 为 GPU-18c32806-9a72-2f47-9298-3487ed0102d5。已读到第 12 批，训练 loss 9.23，[W&B](https://wandb.ai/edmond_gla/NewInter/runs/wahvzmxg) 已连接。原始组和随机组随后正常完成 50k，修复组 13:05 启动。详见[配对结果](hhc_revision_paired_validation_20261223.md#随机换体型组)。执行顺序固定，每组退出码为零且存在 50k 验证检查点后才进入下一组。每 10k 验证一次。

队列与日志在本项目 `output/revision_20261223`，检查 queue.json、train_original.log、train_random.log 和 train_repaired.log。缓存验收见 paired_control.json 和 training_pairs.json。模型输出为 `output/t2i_trans/*_ssp62_*_train_seed114514_20261223`。原等待器 3610504 随前序显存错误退出 1，后继等待器 3613583 在启动独立队列前核实无训练、无子进程后主动停止。原状态分别归档到 queue_first_predecessor_failed 和 queue_before_parallel。两者均未启动训练，不要重新执行旧等待命令。

### 为什么要单独验证体型泛化

[逐条检查](../tools/audit_interx_shape_overlap.py)原划分全部样本，以性别和十个 float32 SMPL-X 体型系数完全相等为准。9,110 条训练动作中有 118 种体型、59 个有序组合。570 条验证和 1,708 条测试均来自这 59 对，零条包含新体型。4,148 条增强带来 62 种与训练集无重合的体型和 2,174 个有序组合。原划分保持不变，分数用于比较新动作的生成质量。两组增强模型训练后均见过这些新增体型，也不能直接用它们证明未见体型泛化。

## CHI3D 接触验证

[CHI3D 协议](chi3d_protocol_audit.md)限定本地可用数据为官方训练集。重新读取 373 段、64,685 帧，G2/G3/G4 各 120/126/127 段。没有官方测试数据。以下两类实验的输入和分母不同，必须分开解释。

### 给定真实动作的重建

[重建诊断](../tools/chi3d_contact_reconstruction.py)用 Inter-X 冻结模型分别重建完整序列。共同移动两人的原点到第一人首帧，不做逐人对齐。给定 CHI3D 的真实 β，解码器没有中性性别选项，因此对四种二元组合的 6D 输出取均值，统一用中性 SMPL-X 还原网格。仅在注释的 fr_id 上计算跨人 R75 区域间最近顶点距离，保留人物顺序。1,648 处标注在各片段内去重后为 1,574 个区域对。阈值 20 mm，另列 10 和 50 mm 的敏感性。未标注的近邻不一定都是错误接触，精度和 F1 仅反映与稀疏标注的一致性。

| 冻结重建 | 10 mm 召回 | 20 mm 命中 | 20 mm 召回 | 20 mm F1 | 50 mm 召回 |
|---|---:|---:|---:|---:|---:|
| 真实动作同流程 | 50.19% | 969 | 61.56% | 0.1956 | 81.07% |
| MMM 8096 | 0.44% | 11 | 0.70% | 0.0036 | 1.91% |
| HHC 12288 | 0.70% | 17 | 1.08% | 0.0058 | 2.41% |
| MMM 8096，三关节置均值 | 1.97% | 39 | 2.48% | 0.0153 | 4.64% |
| HHC 12288，三关节置均值 | 2.22% | 51 | 3.24% | 0.0190 | 5.72% |

Inter-X 训练标准差小于 0.0001 的通道集中在两脚尖和头部，关节 10、11、15。CHI3D 输入归一化后最大绝对值为 19,717。看到原始结果后增加了探索性对照，将这三处的输入旋转设为 Inter-X 均值，参考帧和评分保持原样。两版的召回率均有所提高，绝对水平仍很低。G2 上 MMM 调整后召回 3.82% 高于 HHC 的 2.07%，G3 和 G4 相反。

只保留 HHC 调整后的预测平移、换回真实旋转时，20 mm 召回为 22.05%。只保留预测旋转为 3.81%，再换回真实根朝向为 6.23%。标注帧的平均平移误差 94.95 mm，根角误差 49.15°，局部身体角误差 22.64°。多个误差共同影响接触，替换实验使用真值，不能当作生成结果。详见 chi_paired.json 和 chi_isolate.json。

### 只给动作描述和长度的生成对照

[生成脚本](../tools/generate_chi3d_action_probe.py)固定抓取、握手、击打、牵手、拥抱、踢、摆姿势和推这 8 类，每类一条英文提示，每条 100 帧。两种方法各用 seed 1234、1235、1236 生成 24 条。生成阶段不读取 CHI3D 动作、体型、接触时刻或区域。HHC 用 300k 无 MGT 体型条件模型和 175k VQ，50 步，CFG 3.5，温度 0.5，根运动排序扰动从 0.25 衰减到 0，体型系数为零，对四种性别编码的解码结果取均值。InterMask 用 Inter-X 的 trans_default 和 vq_default，20 步，CFG 2，温度 1，top-k 过滤阈值 0.9。两者分别使用各自的采样设置，未匹配计算量。

[评分](../tools/score_chi3d_action_probe.py)统一使用零体型中性 SMPL-X。没有逐动作的角色对应，故将 R75 区域对视为无序对。取距离不超过 20 mm 的接触帧数最多的至多 5 对，帧数相同时按最近距离、区域编号排序。一次预测与该类每一条标注分别计算召回和 F1，先在类内取平均，再对 8 类和 3 个种子等权平均。异类 F1 是对其余七类逐类平均。命中率指至少匹配一对的参考片段比例。靠得近也可能是穿透，此处未施加接触后处理。

[只用标签的对照](../tools/chi3d_action_frequency.py)在现有三折划分中每次留出一个受试者组，在其余组仅统计训练子集，不用内部验证。每段内重复的无序区域对只计一次，取频率前五，平局按区域编号排序。每折 8 类等权，再对三折等权。

| 留出组 | 全训练子集高频对 F1 | 分动作高频对 F1 |
|---|---:|---:|
| G2 | 0.0406 | 0.1347 |
| G3 | 0.0334 | 0.1304 |
| G4 | 0.0226 | 0.0958 |
| 平均 | 0.0322 | 0.1203 |

只凭类别就能提高与标注的一致性。这组对照用到了 CHI3D 的其他组标注，未生成任何动作，不能当作生成模型或性能上限。生成实验每类仅一条提示，且没有逐条配对真值，只报告探索性结果。

| 生成方法 | 平均预测对数 | 同类召回 | 同类 F1 | 异类 F1 | 同类命中率 |
|---|---:|---:|---:|---:|---:|
| InterMask | 4.54 | 1.31% | 0.01367 | 0.00259 | 5.64% |
| HHC | 4.25 | 2.08% | 0.01774 | 0.00318 | 6.95% |

| 同类 F1 | 抓取 | 握手 | 击打 | 牵手 | 拥抱 | 踢 | 摆姿势 | 推 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| InterMask | 0 | 0.08647 | 0.00094 | 0 | 0.01678 | 0.00206 | 0.00214 | 0.00100 |
| HHC | 0.01693 | 0.09823 | 0 | 0 | 0.01255 | 0 | 0.00640 | 0.00783 |

两种方法都在握手上得分最高。事后排除握手，其余七类 F1 均值为 InterMask 0.00327、HHC 0.00624。按三次种子顺序，八类 F1 分别为 InterMask 0.02085、0.00419、0.01598，HHC 0.01008、0.02198、0.02117。首个种子下排序反转。现有证据不支持稳定领先，也不能从中推断对接触时刻或人物角色的预测能力。

### 固定动作只改变网格体型

[敏感性对照](../tools/chi3d_shape_sensitivity.py)将每段生成结果的关节旋转与平移固定，依次替换为 G2、G3、G4 两人的体型参数，每种方法 72 次比较。用相同的 20 mm 规则重新选最多 5 对。保留率为两次均出现的区域对总数除以原区域对总数，Jaccard 为交集总数除以并集总数。两组均空不增加分数。没有用接触标注选最佳体型。

| 方法 | 原区域对总数 | 换形后总数 | 保留对数 | 保留率 | Jaccard | 两组均空 |
|---|---:|---:|---:|---:|---:|---:|
| InterMask | 327 | 323 | 198 | 60.55% | 0.4381 | 3 |
| HHC | 306 | 287 | 194 | 63.40% | 0.4862 | 9 |

这个实验只衡量更换网格时接触区域集合是否稳定。即使原接触全错也可能稳定，且空集较多会改变分母。模型未根据新体型重新解码。增强训练的实际收益仍待三组检查点做独立比较。

## 复核入口

在 Edmond 项目根目录使用 New_MMM 环境，从空的输出子目录开始。生成文件排他创建。InterMask 读取同级 InterMask 项目中的作者权重和现有导出器，仅将加载期间硬编码在 CUDA 上的初始空码本改在 CPU 上分配，随即加载训练好的码本。下列命令只做 CPU 验证。

```bash
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
dest=output/revision_20261223/reproduction
mkdir -p "$dest"
python tools/chi3d_contact_reconstruction.py --out "$dest/chi_paired.json"
python tools/chi3d_contact_reconstruction.py --isolate --out "$dest/chi_isolate.json"
python tools/chi3d_action_frequency.py --out "$dest/chi_frequency.json"
for method in intermask hhc
do
    python tools/generate_chi3d_action_probe.py "$method" --out "$dest/actions"
    python tools/score_chi3d_action_probe.py "$method" --directory "$dest/actions" --out "$dest/${method}_actions.json"
    python tools/chi3d_shape_sensitivity.py "$method" --directory "$dest/actions" --reference "$dest/${method}_actions.json" --out "$dest/${method}_swap.json"
done
python -m unittest discover -s tests -p test_revision_20261223.py
```

InterHuman 在 Edmond 的运行目录和现有 /workspace 命名空间执行。下面的命令使用原验证策略，四个历史检查点的实际步数分别取自模型内容。

```bash
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH=/opt/hhc-vq-deps:.
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
dest=output/revision_20261223/reproduction
mkdir -p "$dest"
online=output/hhc_mgt_floor16_vq235k_historical_40k_20261212
cached=output/hhc_mgt_cached_vq235k_historical_40k_20261213
/usr/bin/python3 ../../edmond_runtime_namespace.py /opt/hhc-env/bin/python tools/interhuman_composite_vq_panel.py --out "$dest"
/usr/bin/python3 ../../edmond_runtime_namespace.py /opt/hhc-env/bin/python tools/interhuman_mgt_masked_probe.py "$online/best_fid.pth" "$online/latest.pth" "$online/step040000_best.pth" "$cached/latest.pth" --out "$dest/mgt_probe.json"
```
