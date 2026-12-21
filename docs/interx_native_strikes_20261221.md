# Inter-X 原体型击掌修复

> 当前版见[原体型接触时段与连贯性](interx_contact_phases_20261221.md)。下文是之前固定短窗口的实验记录。

2026-12-21，Edmond CPU。暂停换体型实验。上次在换体型序列上调整了击掌朝向，原体型的手仍会挥空。本轮按原始时间轴修复现有 70 段 A016 训练样本，共 8,636 帧。仅沿用既有审核中的片段 ID、手对、时刻和不确定标记。时间加回裁剪起点，按零起点编号。原动作、两人体型和性别直接读自 `dataset/interx`。不改原始 HDF5，不写训练标签，不启动 augmentation。

## 回放与结果

- 在 `output/native21/results.html` 打开原动作与修复同步回放。原入口 `output/palm15/results.html` 同步更新，旧页备份为 `before-native.html`。离线包 `output/native21/InterX-native-review.zip` 包含网页、视频、定格图和汇总。解压后打开 results.html。
- `output/native21/checked-native.zip` 只含通过自动检查的 49 段，各自包含 NPZ 和 JSON。NPZ 中 original 是原动作，raw 是修复结果，两者均为原长度的 [T,56,6]。betas、gender 和所有未授权关节均与原始数据逐元素比对。候选留在 release 以便排查，状态见 summary.json。
- 118 个计划手对时刻中修复 115 个，同一时窗内原动作满足下述连续接触条件的为 0。该统计无法说明原片其他时刻有无触碰。69 个时刻连续 2 帧，46 个连续 3 帧。115 个中 91 个同时通过局部运动与碰撞检查。49 段整段通过，涵盖 71 个时刻。
- 21 段待复核。14 段有挥向、手腕位置或朝向偏差，8 段加速度偏高，4 段过渡穿插，另 3 段在全片其他位置有穿插，3 段手对或时序不确定，1 段关节角或角速度偏大，原因可重叠。G012T003A016R010 的 LL@253、G004T007A016R011 的 LR@57 与 RL@80 证据不足，未将这些时刻强行拟合为击掌。G004T007A016R009 在击掌后还有抓握转身，不能把全部靠近都按击掌推开。

## G053T003A016R007

回放编号 40，双右手，125 帧。原始第 85 帧，蓝、橙双方掌心样本到对方纯掌面三角形的最近距离约 44.88 和 35.86 mm。修复后第 84、85 帧双方近掌点数分别为 28 / 28 和 26 / 28，最大压入约 2.21 和 1.77 mm。第 85.25 帧过渡采样最大压入 4.25 mm。原始帧率下对应手对全片最大 2.35 mm。仍有少量压入。

蓝、橙手腕从第 80 到第 85 帧的位移方向相对原动作分别变化 7.2° 和 10.1°，第 85 帧手腕世界旋转变化 1.8° 和 7.1°。接触前后 7 帧内两侧腕位移修正峰值均约 109 mm。橙方局部峰值加速度从 59.5 增到 74.9 mm/帧²。保留原来的侧向挥入和上下迎击，流畅度仍需结合慢放与原速判断。

## 求解与检查

1. 各自保留原手腕在掌面内的指向，以原掌心法向和手臂可达范围拟合双侧掌面。局部调整参与击掌的肩、肘、腕与手指。对移动中的旋转修正做时序平滑，锁住接触帧，在靠近与分开时用分离平面、腕位移和加速度约束做逆运动学。按原手相交时长扩展过渡。最终接触中心与原标记相差至多 3 帧。
2. 至少连续两帧，每侧至少 15 个内掌点到对方纯掌面三角形距离不超过 3 mm，且两侧各有非正有符号距离，手部压入不超过 3 mm。检查手部自交和击掌时碰到对方其他部位的情况。按实际全身渲染网格独立重算 276 帧，最少 16 点，最大压入 2.9473 mm，与求解用手部网格峰值最大差 0.00026 mm 以内。
3. 在接触前后各 10 帧按关节最短旋转弧插值，每四分之一帧检查目标手对的穿插，峰值上限 5 mm。接触区间内另查掌面覆盖。全片按原 30 fps 复查目标手对。该检查不能证明连续时间全身零穿插。
4. 中心帧腕朝向差至多 30°，前后各 7 帧内至多 45°、腕位移修正至多 110 mm。原来 5 帧内移动超过 75 mm 时，分别检查挥入和挥出偏角不超过 40°。腕加速度峰值不超过原值的 1.45 倍与 35 mm/帧² 的较大值，肩肘腕局部转动不超过每帧 40°，击掌时腕旋转不超过 80°。这些是本轮自动筛查阈值，不能代替人工验收。

## 复算

在项目根目录使用 New_MMM CPU 环境、已有 SMPL-X 文件和 libigl 依赖。选择空输出目录。下列步骤中第一次 verify 会从完整序列中筛选后续平滑输入，第二次负责最终结果。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=.:output/mesh_contact_dec14/deps
dest=output/native-replay
python tools/repair_native_strikes.py "$dest/r1"
python tools/refine_native_strikes.py "$dest/r1" "$dest/r2"
python tools/refine_native_strikes.py "$dest/r2" "$dest/r3" --polish
python tools/verify_native_strikes.py "$dest"
python tools/smooth_native_strikes.py "$dest"
python tools/verify_native_strikes.py "$dest" --source r4
python tools/render_native_strikes.py "$dest"
python tools/render_native_strikes.py "$dest" --page
```

本轮第一阶段复用了同一原体型、同一时刻和同一求解器预先计算的部分锚点。独立从头复算编号 40 与最终动作逐元素相同。第二阶段一名进程报 corrupted double-linked list，主进程等待缺失任务，核实后中止并仅补算编号 53，原生异常根因未确认。后续求解改用会报告工作进程退出的 ProcessPoolExecutor。最终 70 条逐一从保存文件重验，22 项相关单测通过。两个入口的桌面与移动布局、定格、切换手对、未修复帧定位、完整播放及筛选均通过浏览器检查。185 个视频共 12,003 帧通过逐视频解码计数。
