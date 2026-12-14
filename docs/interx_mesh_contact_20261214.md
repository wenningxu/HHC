# Inter-X 手部网格精修和稀疏监督实验

2026-12-14，Edmond CPU。以原 SSP62 换体型、旧流程已优化和筛选的训练动作为输入。本轮验证的是对旧结果的二次精修。InterHuman、原始数据、冻结权重、验证集与测试集保持原样。

## 观察

两名 GPT-6.3 Astra 子代理直接读取关节坐标、腕距、分区最近顶点距和时序。每类各抽查 16 条，未按总体比例随机抽样。击掌 6 条、掰手腕 4 条进入求解，另外 22 条未选用。双手击掌按两对手分别计一次，共 11 个接触事件。下表包括所有进入求解的事件，未按训练筛选结果缩小分母。每个事件只计代理圈定的时段。

|动作|接触帧次|两人局部网格有相交，处理前 → 后|任一手自交，前 → 后|目标分区间隙均值，前 → 后|通过训练筛选|
|---|---:|---:|---:|---:|---:|
|击掌|50|49 → 9|19 → 16|4.39 → 3.44 mm|23|
|掰手腕|215|168 → 44|157 → 143|5.58 → 3.29 mm|48|

间隙按指定分区双向各取最近 4 个顶点到对方三角面的距离，方向和部位等权，再对帧次取平均。较小的间隙可能伴随相交。每个分区按 SMPL-X 最大蒙皮权重划分，至少两个顶点属于该区的面纳入距离目标。palm 包含腕部主导的手背区域，掌心朝向需要结合指根和腕部判断。相交由 libigl/CGAL 对带前臂边缘的局部网格逐帧检测。多例仍有自交，部分最坏帧变差。未检查帧间连续碰撞、受力、桌面或完整身体自交，不能认定所有握姿自然。

G047T003A016R007 的 LR 击掌为掌外缘接触。43–56 帧小指、无名指对应区域平均距离 4.02 → 1.29 mm。含前后过渡的 22 帧局部相交与自交均为零，目标手与对方全身三角面相交为零。完整运行的 NPZ 及逐帧 JSON 在 `output/mesh_contact_dec14/release/`。G002T003A016R006 解开交叉后距离约 11.89 mm，未入训练。G014 的双手靠近但自交仍多，也未入训练。

## 方法和复跑

在本仓库根目录使用 New_MMM。额外依赖为带 CGAL 绑定的 libigl 2.6.3。以下示范使用新目录，已安装的依赖在 `output/mesh_contact_dec14/deps`。

```bash
conda activate New_MMM
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=.:output/mesh_contact_dec14/deps
# 在新环境安装依赖时执行 python -m pip install --target output/mesh_contact_dec14/deps --no-deps libigl==2.6.3
out=output/contact_reproduction
python tests/test_mesh_contact.py -v
python tools/interx_mesh_contact.py inspect "$out/evidence" G047T003A016R007__shapeaug_s00000123
for plan in configs/mesh_contact/*.json; do
  python tools/interx_mesh_contact.py solve "$out/solve" --plan "$plan"
done
python tools/build_mesh_contact_pairs.py "$out/solve" "$out/data" configs/mesh_contact/*.json
python tools/train_interx_contact_decoder.py "$out/data/pairs.h5" "$out/pose"
python tools/train_interx_contact_decoder.py "$out/data/pairs.h5" "$out/fk" --geometry
for run in pose fk; do
  python tools/eval_interx_contact_decoder.py "$out/data" "$out/$run"
done
```

也可用 `--input sample.npz` 代替训练样本名，输入含 raw[T,56,6]、betas[2,10]、gender[2]。raw 为双人各 55 关节轴角与末行平移，弧度、米、flat_hand_mean。inspect 输出四种手别组合和 90 mm 内逐帧细节。新动作需让代理重新看几何，固定 JSON 按文件 stem 匹配，脚本不会自行调用模型服务。给代理的任务如下。

> 先读 joint_mm 和 part_min_mm。相对坐标原点是人 1 目标腕，按腕、食指、中指、小指、无名指、拇指排列，每指三关节。分区矩阵行属于人 1、列属于人 2。依据腕轨迹、掌面朝向、各指走向、持续时间和分离时刻判断接触。避免用文字指定手别。输出同 configs/mesh_contact 的事件、零起点左闭右开区间、目标分区和几何依据。角色不明、翻越或多次交错时留空。当前每只手最多一个区间。

原姿态先用 45 步 Adam 粗对齐，再做 12 次双精度阻尼最小二乘。每帧对双方共 102 个局部轴角分量求数值雅可比，结合最近三角面的重心坐标、双侧有符号距离、边中点、指间约束及相邻帧变化。最后沿实际相交三角面的外法向试算小幅修正。仅调整目标肘、腕、手指，保留根部及下肢。阈值为本轮试验设定，未作外部标定。

solve 输出的 candidate.npy 仅供审计。整段 NPZ 仅在全部编辑窗口无局部交叉、自交、负向穿透，目标时段各分区间隙不超过 5 mm，且编辑手与对方全身无三角面相交时返回修正，否则回退输入。训练构建器另行从 train 读取原动作，复核未编辑区域及旋转上限，逐帧复测。76 帧次过局部检查，完整 SMPL-X LBS 与对方全身复核再剔除 5 帧次。只把合格关节写入 target，保留 input、mask、contacts、betas、gender。该稀疏监督不能当成整段平滑动作播放。

## 模型实验

模型使用既有 Inter-X HHC VQ 175k、12288 码本。保持编码器、码本和解码主干冻结，只训练最后一层卷积。输入仍为旧动作 token，监督直接作用于解码后的关节。7 条共 223 个时间 token，替换合格帧后重新编码仅 20 个手部 token 改变，2 条动作的手部 token 完全不变。归一化输入与原 loader 核对一致。末帧重复补齐 4 的倍数。

固定种子 123，每组 50 步 Adam，学习率 1e-5。五条训练 49 帧，两条留出 G031 和 G059 共 22 帧。留出仅针对本次微调，原预训练可能见过对应人物。对照在完全相同输入和掩码上用旧标签训练。第二轮追加形状相关 FK 的双手相对位置与世界位置损失，沿用同一留出组，属于探索。测量重建输出，未做再次后处理。

|训练方式|留出关节角误差 °|击掌目标间隙 mm，3 帧|掰手腕目标间隙 mm，19 帧|合格接触帧|
|---|---:|---:|---:|---:|
|原冻结模型|16.361|597.38|137.65|0/22|
|旋转监督，旧标签|15.441|663.52|146.64|0/22|
|旋转监督，精修标签|15.422|663.95|142.86|0/22|
|追加 FK，旧标签|15.427|657.33|186.44|0/22|
|追加 FK，精修标签|15.544|642.70|184.95|0/22|

关节角改善没有转化成可靠接触。保留原模型。后续应先验证动作解码阶段双手整体可达性和时序对齐，再扩大精修数据。没有启动全量 VQ、MGT 或正式生成评分。审计、训练对、两组层权重和结果在 `output/mesh_contact_dec14/verified/`。原始候选由分阶段求解生成，G047 另经最终统一命令复跑。代码和标注可随 Git 同步，人体资产、训练数据及权重留在 Edmond。
