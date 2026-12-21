"""Canonicalised + augmented native-SMPL InterHuman data for the HHC VQ and MGT.

Fixes found in the 2026-12-10 audit of the legacy pipeline:

* Legacy data kept raw world position/heading; the frozen VQ170k reconstruction
  error doubled under a 90 degree world yaw or a 1 m shift.  Every training
  window (and every validation crop) is now expressed in a canonical frame:
  person 1's first-frame pelvis at the horizontal origin, its root facing +z in
  the Y-up model view.  Person 2 receives the same rigid transform.
* Left/right mirror (captions swapped too) and random person order, as in the
  released InterMask/InterGen loaders.
* MGT keeps every train motion with >=15 frames (official min_gt_length) with no
  upper bound; motions longer than 300 frames get a uniformly random 300-frame
  window per draw instead of always the head.  Tokens are encoded online by the
  frozen VQ, so crops/augmentations differ every epoch.

Archive layout ``[T,23,12]`` (z-up, native SMPL translation); rows 0..21 hold the
two persons' 6D local rotations ([:6] person 1, [6:] person 2), row 22 holds
``[p1 trans, p1 vel, p2 trans, p2 vel]``.  The model view (``fk.from_archive``)
is Y-up with pelvis positions and zero velocity slots.
"""
# 中文说明（2026-12-10）：
# 本文件是 --data-policy canonical_aug 的唯一数据实现；legacy 路径
# （dataset/interhuman_interx_raw.py + utils/interhuman_smpl_mgt.py:build_tokens）
# 未被修改。所有几何变换都在 archive 坐标系（z-up、SMPL 原生 trans）中做，
# 最后才通过 to_view 转为模型使用的 Y-up/骨盆位置表示。
# 增强顺序固定为：镜像 -> 人物交换 -> 规范化（canonicalize 永远最后，
# 所以无论是否增强，模型看到的窗口都以“当前第1人首帧骨盆为原点、朝 +z”）。
# 对照说明见 docs/interhuman_dataloader_comparison_20261210.md。
import copy
import math
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from dataset.interhuman_smpl_mirror import JOINT_PERMUTATION, mirror_caption
from dataset.interhuman_smpl_pair import SCHEMA
from utils.rotation_conversions import matrix_to_rotation_6d, rotation_6d_to_matrix

MAX_FRAMES = 300  # MGT 单次抽样最多 300 帧（30fps，=75 token），与官方 InterGen 一致
MIN_FRAMES = 15  # MGT 最短动作帧数，对齐官方 min_gt_length=15（legacy 为 30）
PAD_TOKEN, END_TOKEN = 12289, 12288  # codebook 12288：END=nb_code，PAD=nb_code+1
_MIRROR = torch.tensor([-1., 1., 1.])  # 关于 x=0 平面反射，M=diag(-1,1,1)
_TARGET_HEADING = -math.pi / 2  # archive -y == view +z
# 说明：archive 是 z-up；fk.basis 把 archive (x,y,z) 映射到 view (x,z,-y)，
# 因此 archive 中朝 -y（heading=-pi/2）对应模型 view 中的 +z。


def _rot(motion):
    """[...,T,23,12] -> local rotation matrices [...,T,22,2,3,3]."""
    # 前 22 行每行 12 维 = 两人各 6D；拆成 [22 关节, 2 人, 6D] 后转旋转矩阵
    return rotation_6d_to_matrix(motion[..., :22, :].reshape(*motion.shape[:-2], 22, 2, 6))


def _set_rot(motion, matrices):
    # _rot 的逆：旋转矩阵写回 6D（原地写入 motion 的前 22 行）
    motion[..., :22, :] = matrix_to_rotation_6d(matrices).reshape(*motion.shape[:-2], 22, 12)


def _trans(motion):
    """[...,T,23,12] -> translations [...,T,2,3]."""
    # 第 22 行 = [p1 trans(3), p1 vel(3), p2 trans(3), p2 vel(3)]，取每人的前 3 维
    return motion[..., 22, :].reshape(*motion.shape[:-2], 2, 6)[..., :3]


def _set_row22(motion, trans, vel):
    # 把两人的 trans/vel 重新拼回第 22 行
    motion[..., 22, :] = torch.cat([trans, vel], dim=-1).reshape(*motion.shape[:-2], 12)


def pelvis_rest(beta, fk):
    """beta [...,2,10] -> rest pelvis [...,2,3] (archive frame)."""
    # SMPL 世界骨盆 = trans + J0(beta)；旋转/镜像必须绕骨盆而不是绕 trans 原点做，
    # 否则不同体型的人会被错误平移。
    return fk.rest(beta)[..., 0, :]


def mirror(motion, beta, fk):
    """Batched left/right mirror through x=0 (archive).  Betas unchanged."""
    sign = _MIRROR.to(motion)
    out = motion.clone()
    # 每个局部旋转 R -> M R M（sign[:,None]*sign[None,:] 即 M 左右乘的逐元素形式）
    rot = _rot(motion) * sign[:, None] * sign[None, :]
    # 左右关节互换槽位（L/R 对见 interhuman_smpl_mirror.LEFT/RIGHT）
    _set_rot(out, rot[..., JOINT_PERMUTATION, :, :, :])
    rest = pelvis_rest(beta, fk)[..., None, :, :]
    vel = motion[..., 22, :].reshape(*motion.shape[:-2], 2, 6)[..., 3:]
    # 骨盆世界位置做反射，再减回 rest 得到新 trans；速度直接反射
    # 注：SMPL 模板非严格对称，镜像后 FK 与“镜像的关节”有约 5.6mm 均值偏差（已测量）
    _set_row22(out, (_trans(motion) + rest) * sign - rest, vel * sign)
    return out


def swap_persons(motion, beta):
    # 交换两人：每行 12 维的前/后 6 维对调（包括第 22 行的 trans/vel），betas 同步翻转
    out = motion.clone()
    out[..., :6], out[..., 6:] = motion[..., 6:], motion[..., :6]
    return out, beta.flip(-2)


def rigid_yaw(motion, beta, fk, angle, shift):
    """Rotate the scene about the archive z axis by ``angle`` [...], then
    subtract horizontal ``shift`` [...,2] from both pelvises."""
    # 整个双人场景的刚体变换：绕竖直轴(z)旋转 angle，再水平平移 -shift。
    # 只改根关节（关节 0）的全局旋转；其余关节是局部旋转，不受影响。高度(z)不变。
    cos, sin = torch.cos(angle), torch.sin(angle)
    zero, one = torch.zeros_like(cos), torch.ones_like(cos)
    rz = torch.stack([cos, -sin, zero, sin, cos, zero, zero, zero, one], -1).reshape(*angle.shape, 3, 3)
    out = motion.clone()
    rot = _rot(motion)
    root = rz[..., None, None, :, :] @ rot[..., 0, :, :, :]  # 两人所有帧的根旋转左乘 Rz
    rot = torch.cat([root[..., None, :, :, :], rot[..., 1:, :, :, :]], dim=-4)
    _set_rot(out, rot)
    rest = pelvis_rest(beta, fk)[..., None, :, :]
    offset = torch.cat([shift, torch.zeros_like(shift[..., :1])], -1)[..., None, None, :]
    rzt = rz[..., None, None, :, :].transpose(-1, -2)
    # 行向量形式：p' = p @ Rz^T = Rz p；先转骨盆世界位置，再减 rest 与水平 shift
    trans = ((_trans(motion) + rest)[..., None, :] @ rzt)[..., 0, :] - rest - offset
    vel = motion[..., 22, :].reshape(*motion.shape[:-2], 2, 6)[..., 3:]
    _set_row22(out, trans, (vel[..., None, :] @ rzt)[..., 0, :])
    return out


def canonicalize(motion, beta, fk):
    """Person 1 frame-0 pelvis to horizontal origin, root facing view +z."""
    # 以“当前第 1 人”（交换后的第 1 人）第 0 帧为锚点：
    #   1) 取其根旋转矩阵第 3 列 = SMPL 身体 +z（前向）在 archive 中的方向；
    #   2) heading = 前向在水平面(x,y)的角度，旋转 angle 使其指向 archive -y（view +z）；
    #   3) 第 1 人首帧骨盆经同一旋转后的水平坐标作为 shift，使其落到水平原点。
    # 两人共用同一刚体变换，人际相对位置/朝向保持不变（测试<0.001mm）；高度不改。
    root = _rot(motion)[..., 0, 0, 0, :, :]  # [...,3,3] person1 frame0 root
    forward = root[..., :, 2]  # SMPL body +z
    heading = torch.atan2(forward[..., 1], forward[..., 0])
    angle = _TARGET_HEADING - heading
    pelvis = _trans(motion)[..., 0, 0, :] + pelvis_rest(beta, fk)[..., 0, :]
    cos, sin = torch.cos(angle), torch.sin(angle)
    rotated = torch.stack([cos * pelvis[..., 0] - sin * pelvis[..., 1],
                           sin * pelvis[..., 0] + cos * pelvis[..., 1]], -1)
    return rigid_yaw(motion, beta, fk, angle, rotated)


def put_on_floor(motion, beta, fk):
    """Official InterGen 'Put on Floor': per person, shift so the lowest of its
    22 joints over the given frames is at height 0 (archive z == view y)."""
    # 照官方 process_motion_np：每人单独落地（两人相对高度不保留），按传入的帧（裁剪窗口）求最低点。
    # MGT 的 padding 是末帧复制，不改变最低点。
    lead, frames = motion.shape[:-3], motion.shape[-3]
    view = to_view(motion, beta, fk).reshape(-1, frames, 23, 12)
    j1, j2 = fk(view, beta.reshape(-1, 20))
    height = torch.stack([j1[..., 1].amin((1, 2)), j2[..., 1].amin((1, 2))], -1).reshape(*lead, 2)
    out = motion.clone()
    out[..., 22, 2] -= height[..., None, 0]
    out[..., 22, 8] -= height[..., None, 1]
    return out


def to_view(motion, beta, fk):
    """Batched ``fk.from_archive``: [...,T,23,12] -> [...,T,276]."""
    # 与 legacy 的 fk.from_archive 逐元素相同（测试 max_abs=0），只是支持 batch：
    # 根旋转左乘 basis 变 Y-up；第 22 行改为 Y-up 骨盆世界位置，速度槽置 0。
    # 276 = 23 行 x 12 维。
    out = motion.clone()
    basis = fk.basis.to(motion)
    root = rotation_6d_to_matrix(motion[..., 0, :].reshape(*motion.shape[:-2], 2, 6))
    out[..., 0, :] = matrix_to_rotation_6d(basis @ root).reshape(*motion.shape[:-2], 12)
    rest = pelvis_rest(beta, fk)[..., None, :, :]
    pelvis = (_trans(motion) + rest) @ basis.T
    _set_row22(out, pelvis, torch.zeros_like(pelvis))
    return out.reshape(*motion.shape[:-2], 276)


def augment(motion, beta, fk, do_mirror, do_swap, floor=False):
    """Batched mirror (per-item bool) -> person swap -> canonicalisation."""
    # do_mirror/do_swap 为逐样本 bool [B]；两种变换先对整批算出，再用 where 逐样本选择。
    # 无论 flag 如何，最后都做 canonicalize（val 也走规范化，只是 flag 全 False）。
    if do_mirror.any():
        mirrored = mirror(motion, beta, fk)
        motion = torch.where(do_mirror[:, None, None, None], mirrored, motion)
    if do_swap.any():
        swapped, swapped_beta = swap_persons(motion, beta)
        motion = torch.where(do_swap[:, None, None, None], swapped, motion)
        beta = torch.where(do_swap[:, None, None], swapped_beta, beta)
    motion = canonicalize(motion, beta, fk)
    return (put_on_floor(motion, beta, fk) if floor else motion), beta


def _load(root, split, min_frames, need_text):
    # 从 motions.h5 读取 split 中的动作（30fps 的 motion30，archive 布局）与 betas[2,10]。
    # 过滤：缺失 / 帧数 < min_frames；need_text=True 时再过滤无有效描述的条目（MGT 用）。
    # 不设上限帧数（legacy MGT 丢弃 >=1000 帧）。数据全部常驻 CPU 内存（float32）。
    root = Path(root)
    ids, motions, betas, texts = [], [], [], []
    with h5py.File(root / 'motions.h5', 'r') as h:
        assert h.attrs['schema'] == SCHEMA and h.attrs['status'] == 'complete'
        for name in (root / 'split' / f'{split}.txt').read_text().splitlines():
            if name not in h or 'motion30' not in h[name] or len(h[name]['motion30']) < min_frames:
                continue
            lines = []
            if need_text:
                path = root / 'texts_processed' / f'{name}.txt'
                lines = [x.strip() for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
                if not lines:
                    continue
            ids.append(name)
            motions.append(torch.from_numpy(h[name]['motion30'][:]).float())
            betas.append(torch.from_numpy(h[name]['betas'][:]).float().reshape(2, 10))
            texts.append(lines)
    return ids, motions, betas, texts


class CanonicalVQWindows(Dataset):
    """64-frame VQ windows, canonicalised per window, mirror/swap p=.5 (train).

    Train: ``batch(indices, epoch, device)`` returns normalised [B,64,276],
    betas [B,20], gender [B,2]; augmentation is a deterministic function of
    (seed, epoch, index).  Val (``window=None``): ``motions[i]`` holds an
    InterGen-style crop (random 300-frame window with a fixed seed if longer,
    else from frame 0; floored to a multiple of 4), canonicalised, in the model
    view, so the legacy ``validate`` re-crop is the identity.
    """
    # 与 legacy InterHumanInterXRaw 的区别：
    #  - 存 archive 原始动作而非预先 from_archive 的世界坐标 view；变换在取 batch 时做；
    #  - 窗口枚举为每条动作所有起点 range(T-64+1)（legacy 继承 Inter-X 的 off-by-one：
    #    少最后一个起点、首起点重复）；train 562357 窗 vs legacy 559094；
    #  - 不走 __getitem__/default_collate，而是 batch() 一次性在 GPU 上批量增强；
    #  - 归一化统计量来自全部训练窗口（未增强、仅规范化），而非整段世界坐标动作；
    #  - val 裁剪同官方 InterGen（长的随机 300 帧窗口、短的从头取），而非 legacy 的中心裁剪。

    feature_dim = 276
    interval_start = 276  # subclasses may append channels defined only on t -> t+1

    def features(self, motion, beta, fk):
        return to_view(motion, beta, fk)

    def normalize(self, x):
        x = (x - self.mean.to(x)) / self.std.to(x)
        if self.interval_start < self.feature_dim:
            x[..., -1, self.interval_start:] = 0
        return x

    def __init__(self, root, split, fk, window=64, stats=None, augment=True, seed=123, floor=False, min_frames=None, stats_device=None):
        self.root, self.window, self.augment, self.seed, self.fk = Path(root), window, augment, seed, fk
        # floor=True：官方逐人落地；min_frames<window：16..63 帧短动作取整段 floor4 作为一个窗口
        self.floor = floor
        self.min_frames = window if min_frames is None else min_frames
        # train：只保留 >=64 帧（3263/6021 条；更短的动作 VQ 训练看不到，与 legacy 相同）
        # val：>=15 帧（官方 min_gt_length=15），取前 480 条做验证
        ids, archive, betas, _ = _load(root, split, self.min_frames if window else MIN_FRAMES, need_text=False)
        self.ids, self.archive = ids, archive
        self.betas = [b.reshape(20) for b in betas]  # 给 validate() 用的 [20] 形式
        self._beta2 = betas  # 内部批处理用的 [2,10] 形式
        if window:
            # 全部合法起点 (动作序号, 起始帧)
            self.starts = [(i, s) for i, m in enumerate(archive) for s in range(len(m) - window + 1)]
            # 短动作条目 (动作序号, 起点, 长度W=floor4(T))；每条按帧数 T 次重复（循环所有起点），
            # 使每帧曝光与长动作（约每帧一个 64 窗）一致，即按帧数加权。
            self.short = []
            for i, m in enumerate(archive):
                if len(m) < window:
                    w = len(m) // 4 * 4
                    starts = range(len(m) - w + 1)
                    self.short += [(i, starts[k % len(starts)], w) for k in range(len(m))]
        else:
            # val：裁剪方式同官方 InterGen（>300 帧随机取 300 帧窗口，否则从头取整段），
            # 随机起点用固定种子，保证每次验证完全相同；尾部截到 4 的倍数（VQ 需要）。
            # 然后规范化 + to_view；val 不做镜像/交换。
            self.motions = []
            rng = np.random.default_rng(20260130)
            with torch.no_grad():
                for m, b in zip(archive, betas):
                    s = int(rng.integers(0, len(m) - MAX_FRAMES)) if len(m) > MAX_FRAMES else 0
                    n = min(len(m), MAX_FRAMES) // 4 * 4
                    clip = canonicalize(m[s:s + n], b, fk)
                    if floor:
                        clip = put_on_floor(clip, b, fk)
                    self.motions.append(self.features(clip, b, fk))
        if stats is None:
            assert split == 'train' and window
            self.mean, self.std = self._statistics(device=stats_device)
        else:
            self.mean, self.std = stats  # val 复用 train 的统计量

    @torch.no_grad()
    def _statistics(self, chunk=512, device=None):
        # 统计量只用未增强数据（不镜像、不交换），对全部训练窗口统一处理：
        # 每个 64 帧窗口规范化（这是表示本身的定义，不是增强）-> to_view，
        # 逐维 float64 累计 mean/std；std<1e-6 的维度（如恒 0 的速度槽）置 1。
        # 增强只发生在训练取 batch 时，统计量是固定的数据集属性。
        total = torch.zeros(self.feature_dim, dtype=torch.float64)
        square = torch.zeros_like(total)
        count = torch.zeros_like(total)
        groups = [self.starts[b:b + chunk] for b in range(0, len(self.starts), chunk)]
        by_length = {}
        for e in self.short:  # 短动作按同样的帧数加权计入统计量
            by_length.setdefault(e[2], []).append(e)
        groups += [g[b:b + chunk] for g in by_length.values() for b in range(0, len(g), chunk)]
        # device：可选在 GPU 上算（落地需要 FK）；结果在 CPU float64 累计
        fk = copy.deepcopy(self.fk).to(device) if device is not None else self.fk
        for picks in groups:
            motion, beta = self._gather(picks)
            if device is not None:
                motion, beta = motion.to(device), beta.to(device)
            motion = canonicalize(motion, beta, fk)
            if self.floor:
                motion = put_on_floor(motion, beta, fk)
            v = self.features(motion, beta, fk)
            if self.interval_start < self.feature_dim:
                # Exclude unavailable last-frame deltas and labels from both moments.
                v[:, -1, self.interval_start:] = 0
                count[self.interval_start:] -= len(v)
            v = v.reshape(-1, self.feature_dim).double().cpu()
            total += v.sum(0)
            square += v.square().sum(0)
            count += len(v)
        mean = total / count
        std = (square / count - mean.square()).clamp_min(0).sqrt()
        std[std < 1e-6] = 1
        return mean.float(), std.float()

    def _gather(self, picks):
        # 按 (动作序号, 起点) 切 64 帧，堆叠为 [B,64,23,12]，betas [B,2,10]
        # pick 为 (i,s)（长度 window）或 (i,s,W)；同一批必须等长
        motion = torch.stack([self.archive[p[0]][p[1]:p[1] + (p[2] if len(p) > 2 else self.window)] for p in picks])
        beta = torch.stack([self._beta2[p[0]] for p in picks])
        return motion, beta

    def __len__(self):
        return len(self.starts) if self.window else len(self.motions)

    def entry(self, index):
        # 统一索引：[0,len(starts)) 为 64 帧窗口，其后为短动作条目
        return self.starts[index] if index < len(self.starts) else self.short[index - len(self.starts)]

    def entry_length(self, index):
        return self.window if index < len(self.starts) else self.short[index - len(self.starts)][2]

    @torch.no_grad()
    def batch(self, indices, epoch, device, keys=None, *, with_gender=True):
        # 训练入口（tools/train_hhc_native_vq_cloud.py 在 canonical_aug 下调用）：
        #   indices 来自 ResumableWindowBatches.draw()（每 epoch 一次 randperm，drop_last）；
        #   每个窗口的镜像/交换由 default_rng([seed, epoch, window_index]) 的两个均匀数决定，
        #   与 batch 组成、进程 RNG 无关，因此断点续训可逐位复现。
        # keys：增强随机源的键（canonical_floor16 用 epoch 内位置，因短动作条目会重复）；默认=窗口序号
        picks = [self.entry(i) for i in indices]
        motion, beta = self._gather(picks)
        if self.augment:
            draws = np.stack([np.random.default_rng([self.seed, epoch, i]).random(2) for i in (indices if keys is None else keys)])
            do_mirror, do_swap = torch.from_numpy(draws[:, 0] < .5), torch.from_numpy(draws[:, 1] < .5)
        else:
            do_mirror = do_swap = torch.zeros(len(indices), dtype=torch.bool)
        motion, beta = motion.to(device), beta.to(device)
        fk = self.fk.to(device)
        # GPU 上：镜像 -> 交换 -> 每窗口规范化 -> Y-up view -> 标准化
        x, beta = augment(motion, beta, fk, do_mirror.to(device), do_swap.to(device), floor=self.floor)
        x = self.normalize(self.features(x, beta, fk))
        if not with_gender:
            return x, beta.reshape(-1, 20)
        # gender 恒为 1（InterHuman 无性别标注，与 legacy 一致；Inter-X 用真实性别）
        return x, beta.reshape(-1, 20), torch.ones(len(indices), 2, dtype=torch.long, device=device)


class LengthBucketBatches:
    """Resumable batches over CanonicalVQWindows entries (64-frame windows +
    frame-weighted short entries), grouped by window length so no padding.

    The epoch plan is a pure function of (seed, epoch): shuffle each length
    bucket, cut into full batches (drop_last per bucket), shuffle batch order.
    State is just (epoch, cursor)."""
    SCHEMA = 'hhc_length_bucket_batches_v1'

    def __init__(self, data, batch_size=256, seed=123):
        self.batch, self.seed = batch_size, seed
        total = len(data.starts) + len(data.short)
        buckets = {}
        for index in range(total):
            buckets.setdefault(data.entry_length(index), []).append(index)
        self.buckets = {k: np.asarray(v, dtype=np.int64) for k, v in sorted(buckets.items())}
        self.size = total
        self.epoch, self.cursor, self._plan = 0, 0, None

    def plan(self, epoch):
        rng = np.random.default_rng([self.seed, epoch, 20261211])
        batches = []
        for length, members in self.buckets.items():
            order = members[rng.permutation(len(members))]
            usable = len(order) // self.batch * self.batch
            batches += list(order[:usable].reshape(-1, self.batch))
        return [batches[i] for i in rng.permutation(len(batches))]

    def draw(self):
        if self._plan is None:
            self._plan = self.plan(self.epoch)
        if self.cursor >= len(self._plan):
            self.epoch, self.cursor = self.epoch + 1, 0
            self._plan = self.plan(self.epoch)
        indices = self._plan[self.cursor].tolist()
        keys = [self.cursor * self.batch + j for j in range(self.batch)]
        self.cursor += 1
        return indices, keys

    def state_dict(self):
        return {'schema': self.SCHEMA, 'size': self.size, 'batch': self.batch, 'seed': self.seed,
                'epoch': self.epoch, 'cursor': self.cursor}

    def load_state_dict(self, state):
        expected = {'schema': self.SCHEMA, 'size': self.size, 'batch': self.batch, 'seed': self.seed}
        for key, value in expected.items():
            if state.get(key) != value:
                raise ValueError(f'incompatible {key}')
        self.epoch, self.cursor, self._plan = int(state['epoch']), int(state['cursor']), None


class CanonicalMGTData(Dataset):
    """Per-draw crop/augmentation of train motions for online VQ tokenisation.

    ``dataset[(index, seed)]`` -> (archive motion padded to 300 frames,
    frames, caption, mirror flag, swap flag); feed a batch through
    ``tokenize_batch`` with the frozen VQ.  ``records`` matches
    ``InterHumanMGTDrawBatchSampler``.
    """
    # 与 legacy（utils/interhuman_smpl_mgt.py:build_tokens + TokenData）的区别：
    #  - legacy：30<=T<1000（4565 条）、每条动作只做一次固定裁剪并离线编码成 token 缓存，
    #    训练时只截前 75 token（>300 帧永远取开头）；无镜像、无交换、世界坐标未规范化；
    #  - 现在：T>=15、无上限（5635 条），每次抽样重新随机裁剪/增强/规范化，
    #    并用冻结 VQ 在线编码（tokenize_batch），每个 epoch 的 token 都不同。

    def __init__(self, root, split='train'):
        self.ids, self.archive, self.betas, self.texts = _load(root, split, MIN_FRAMES, need_text=True)
        # records 供 InterHumanMGTDrawBatchSampler 使用：每条动作一条记录（不像官方式加 _swap 倍增，
        # 镜像改为每次抽样 p=.5 决定）
        self.records = [(name, False) for name in self.ids]
        self.base_seed = 0

    def __len__(self):
        return len(self.ids)

    def captions(self):
        """Every caption the loader can emit (original and mirrored)."""
        # 训练脚本据此预先缓存 CLIP 文本特征（含镜像后的描述）
        return sorted({c for lines in self.texts for t in lines for c in (t, mirror_caption(t))})

    def crop(self, length, rng):
        # 帧数选择：>300 帧 -> 300 帧随机起点窗口；否则 floor(T/4)*4，起点在 [0, T%4] 随机。
        if length > MAX_FRAMES:
            frames = MAX_FRAMES
        else:
            frames = length // 4 * 4
        start = int(rng.integers(0, length - frames + 1))
        # Historical token augmentation: with p=1/3 drop one token (4 frames)
        # at the head or tail.
        # （对应 legacy TokenData / Inter-X 的“1/3 概率去掉首或尾 1 个 token”，
        #  这里在帧域实现：少编码 4 帧，而不是在已编码 token 上删除）
        if rng.random() < 1 / 3 and frames >= 8:
            frames -= 4
            if rng.random() < .5:
                start += 4
        return start, frames

    def __getitem__(self, key):
        # key=(动作序号, draw seed)；seed 由 sampler 按 sha256(base_seed:epoch:position:id) 生成。
        # 本地 RNG 抽取顺序固定：起点 -> (去 token 及其方向) -> 描述 -> 镜像 -> 交换。
        index, seed = key
        rng = np.random.default_rng([int(seed), 20261210])
        motion = self.archive[index]
        start, frames = self.crop(len(motion), rng)
        caption = self.texts[index][int(rng.integers(len(self.texts[index])))]
        do_mirror, do_swap = bool(rng.random() < .5), bool(rng.random() < .5)
        if do_mirror:
            caption = mirror_caption(caption)  # left<->right、clockwise<->counterclockwise 整词互换
        # Pad by repeating the last frame (valid rotations; never encoded).
        # （补到 300 帧只是为了能 collate；编码时只取前 frames 帧，padding 不进入 VQ）
        padded = motion[start + frames - 1].expand(MAX_FRAMES, 23, 12).clone()
        padded[:frames] = motion[start:start + frames]
        return padded, frames, caption, self.betas[index], do_mirror, do_swap


@torch.no_grad()
def tokenize_batch(batch, vq, fk, mean, std, device, floor=False):
    """Collated CanonicalMGTData batch -> (target [B,76,2], token lengths,
    captions, betas [B,20]) using the frozen VQ, one sequence at a time so
    padding never enters the encoder's receptive field."""
    # 在训练循环里、每个 step 调用一次（tools/train_hhc_smpl_cfg_ablation.py）：
    #   GPU 批量 增强+规范化 -> to_view -> 用冻结 VQ 的 mean/std 标准化
    #   -> 逐条只编码有效 n 帧 -> token 序列 [n/4, 2]（root/body 两路 codebook）
    #   -> 写入 76 长度目标，第 n/4 位放 END，其余 PAD。
    # 最长 300 帧 -> 75 token + END = 76，恰好占满容量（legacy 截断到 75 同样容量）。
    motion, frames, captions, beta, do_mirror, do_swap = batch
    motion, beta = motion.to(device), beta.to(device)
    fk = fk.to(device)
    # floor=True：与 canonical_floor16 VQ 一致的官方逐人落地（padding 为末帧复制，不影响最低点）
    x, beta = augment(motion, beta, fk, do_mirror.to(device), do_swap.to(device), floor=floor)
    view = (to_view(x, beta, fk) - mean) / std
    target = torch.full((len(frames), 76, 2), PAD_TOKEN, dtype=torch.long)
    gender = torch.ones(1, 2, dtype=torch.long, device=device)
    lengths = []
    for i, n in enumerate(frames.tolist()):
        tokens = vq(view[i:i + 1, :n], beta[i:i + 1].reshape(1, 20), gender, type='encode')[0].cpu()
        target[i, :len(tokens)] = tokens
        target[i, len(tokens)] = END_TOKEN
        lengths.append(len(tokens))
    # 返回的 betas 是交换后的（与动作人物顺序一致），作为 MGT 的 shape 条件
    return target, torch.tensor(lengths), list(captions), beta.reshape(-1, 20).cpu()


class CanonicalMGTCache(Dataset):
    """Offline token cache (original paradigm) with canonical frame/floor.

    Each train motion (>=15 frames, with text) is cropped once and fixed:
    frame 0, min(T,300) floored to 4 (no random crop).  Four variants are
    encoded with the frozen VQ up front: (mirror, swap) in {0,1}^2.  A draw
    picks one variant uniformly, a caption (mirrored for mirror variants) and,
    as in legacy TokenData, drops the head or tail token with p=1/3.
    ``dataset[(index, seed)]`` -> (target [76,2], token length, caption, betas [20]).
    """
    # 与 CanonicalMGTData（在线）的区别：不随机裁剪、不在训练中编码；镜像/交换 4 种版本提前算好。

    def __init__(self, root, vq, fk, mean, std, device, floor=False, split='train'):
        self.ids, archive, betas, self.texts = _load(root, split, MIN_FRAMES, need_text=True)
        self.records = [(name, False) for name in self.ids]
        self.tokens, self.betas = [], []
        fk = fk.to(device)
        gender = torch.ones(1, 2, dtype=torch.long, device=device)
        flags = [(False, False), (True, False), (False, True), (True, True)]  # variant = mirror + 2*swap
        with torch.no_grad():
            for m, b in zip(archive, betas):
                n = min(len(m), MAX_FRAMES) // 4 * 4
                motion = m[:n].to(device)[None].expand(4, -1, -1, -1)
                beta = b.to(device)[None].expand(4, -1, -1)
                dm = torch.tensor([f[0] for f in flags], device=device)
                ds = torch.tensor([f[1] for f in flags], device=device)
                x, vb = augment(motion, beta, fk, dm, ds, floor=floor)
                view = (to_view(x, vb, fk) - mean) / std
                self.tokens.append([vq(view[v:v + 1], vb[v:v + 1].reshape(1, 20), gender, type='encode')[0].cpu()
                                    for v in range(4)])
                self.betas.append([vb[v].reshape(20).cpu() for v in range(4)])

    def __len__(self):
        return len(self.ids)

    def captions(self):
        return sorted({c for lines in self.texts for t in lines for c in (t, mirror_caption(t))})

    def __getitem__(self, key):
        index, seed = key
        rng = np.random.default_rng([int(seed), 20261213])
        variant = int(rng.integers(4))
        caption = self.texts[index][int(rng.integers(len(self.texts[index])))]
        if variant & 1:
            caption = mirror_caption(caption)
        tokens = self.tokens[index][variant]
        if rng.random() < 1 / 3 and len(tokens) > 1:
            tokens = tokens[:-1] if rng.random() < .5 else tokens[1:]
        tokens = tokens[:75]
        target = torch.full((76, 2), PAD_TOKEN, dtype=torch.long)
        target[:len(tokens)] = tokens
        target[len(tokens)] = END_TOKEN
        return target, len(tokens), caption, self.betas[index][variant]
