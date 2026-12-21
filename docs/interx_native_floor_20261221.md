# Inter-X 两人原体型共同落地

2026-12-21，页面在 `output/floor21/results.html`。旧入口 phase21 和 palm15 同步打开新版，旧页面分别备份在各自的 before-floor.html。页面默认打开 G053T003A016R007。全身画面左边为落地后的原动作，右边为相同根轨迹上的击掌修复。点击“平视脚底 · 落地前后”切到同一帧的足部对照，左边按旧方法显示采集原动作，右边为新结果，上排蓝方，下排橙方。这个视图单独水平跟踪每人，纵轴和比例始终相同。横线为地面，读数为该人全身网格最低点的有符号高度。

## 原因和改动

旧渲染器用两人合并后的逐帧网格最低点的第 8 百分位画地面。两人各自的脚底到地面的偏差没有写回动作。70 段中有 47 段两人最低脚底的逐帧高度差绝对值中位数超过 50 mm。例如 04 号 G005T003A016R004 第 60 帧，蓝方旧高度 119.0 mm，修复后 0.6 mm。

1. 从原始训练数据读回两人的 betas、gender、姿态和位移，分别生成全长 SMPL-X 网格。按踝和足部蒙皮权重分左右脚，先用完整序列做每人常量竖直平移，再用一、二阶时间差分约束调整残余高度漂移。支撑时只约束最低脚，允许另一脚迈步。双脚同时抬高并伴随骨盆上升、或跑动文字下双脚快速移动且抬升的时段允许腾空。第 19、50 段的腾空峰值分别为 119 和 228 mm。支撑与腾空是推断，未测力。坐姿没有恢复座椅几何，不验证座面支撑和水平滑步。
2. 在相同的 Y=0 平面上重新求两人肩肘腕和掌面。沿用 [原时段分析](interx_contact_phases_20261221.md) 的文字类别、手对和帧区间，使用上一版手姿作初值。落地后按两臂可达位置移动接触点，平滑接回前后轨迹。原先通过的 06、44、52 出现手腕位移偏大，二次求解时平衡双方位移并减小非接触期偏差。保留原检查标准。
3. release 每段 NPZ 的 unaligned 为原始采集数据，original 只改变两人的根 Y，raw 为落地后修手，airborne 为逐人逐帧腾空标记。没有改写数据集。对原数据逐项核对体型、性别、原动作、水平位置和旋转。修手只允许改接触附近的相关上肢与手指，根轨迹保持一致。手部旋转可经姿态形变影响足底网格，故两版分别重算全身最低点并核对其属于足部。

## 复核

70 段共 8636 帧，按人物计有 17215 个推断支撑帧和 57 个腾空帧。支撑帧最低脚底离地绝对值的第 95 百分位，旧画面参考为 135.89 mm，落地原动作为 2.375 mm，落地并修手后为 2.379 mm。修手后支撑帧高度范围为 −1.73 至 +8.11 mm。第 40 段两人中位数为 1.01 和 1.00 mm。

65 段有拟合，5 段仅落地。103 个计划手对区间中含 69 个保持，1083 个手对帧逐帧通过掌面检测。4 个未确认时刻未强配。27 段通过所有自动检查，38 段拟合结果仍有方向、连贯性、穿插或语义等问题。G053T003A016R007 第 85–101 帧接触，中点双腕朝向变化 54.9° 和 41.7°，仍待复核。不开启体型增强。

## 重建

在 New_MMM 环境，原数据、模型文件和 output/phase21 的 intervals.json 与 release 目录须可读。按以下顺序执行，脚底渲染复用全身渲染编译的 shading.so。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.:output/mesh_contact_dec14/deps
python tools/ground_contact_phases.py output/floor21
python tools/ground_contact_phases.py output/floor21 --rebalance --ids 6 44 52
python tools/polish_contact_phases.py output/floor21
python tools/check_contact_phases.py output/floor21
python tools/render_native_strikes.py output/floor21 --workers 12
python tools/render_floor_comparison.py output/floor21
python tools/render_native_strikes.py output/floor21 --page
```

summary.json 记录逐段检查。checked-phases.zip 仅含 27 段通过检查的动作与报告。InterX-floor-review.zip 含全部对照媒体、页面及检查报告。两个 ZIP 均已校验。离线包解压后打开 results.html，保留 media 目录。网页、视频和动作数据仅在当前工作区保留。
