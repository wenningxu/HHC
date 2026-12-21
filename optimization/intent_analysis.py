"""Agent-specified priorities on native SMPL-X joint tracks, in mm at 30 Hz."""

from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

JOINTS = "骨盆 左髋 右髋 腰 左膝 右膝 脊柱 左踝 右踝 胸椎 左足 右足 颈 左锁骨 右锁骨 头 左肩 右肩 左肘 右肘 左腕 右腕".split()
FACETS = {
    "swing": "挥入与收回",
    "reach": "伸展",
    "pose": "朝向",
    "bend": "屈伸",
    "respond": "响应",
    "turn": "转身",
    "balance": "支撑与抬脚",
    "height": "骨盆升降",
    "travel": "整体位移",
    "pulse": "往复节奏",
    "hold": "相对保持",
    "grip": "手指弯曲",
}


def angle(a, b):
    length = np.linalg.norm(a) * np.linalg.norm(b)
    return (
        float(np.degrees(np.arccos(np.clip(a @ b / length, -1, 1))))
        if length > 1e-6
        else None
    )


def rotate_deg(a, b):
    return np.degrees(Rotation.from_matrix(a @ b.swapaxes(-1, -2)).magnitude())


def assignments(joint, tags, parents):
    """Return joint -> {feature: prior}. Anatomy and intent only, no action IDs."""
    if not tags or set(tags) - FACETS.keys() or not 0 <= joint < 22:
        raise ValueError((joint, tags))
    selected = defaultdict(dict)

    def add(k, feature, w):
        selected[k][feature] = max(w, selected[k].get(feature, 0))

    add(joint, "path", 3)
    parent = int(parents[joint])
    if parent >= 0:
        add(parent, "path", 1)
    for key in tags:
        if key in ("height", "travel"):
            add(0, key, 4)
        elif key == "turn":
            for k, w in [(9, 4), (0, 3), (15, 2)]:
                add(k, "turn", w)
        elif key == "balance":
            for k in (7, 8):
                add(k, key, 3)
            add(0, "height", 2)
        elif key == "bend":
            hinge = parent if joint in (7, 8, 20, 21) else joint
            if hinge not in (4, 5, 18, 19):
                raise ValueError("bend needs a knee or elbow")
            add(hinge, key, 4)
        elif key == "grip":
            if joint not in (20, 21):
                raise ValueError("grip needs a wrist")
            add(joint, key, 4)
        elif key == "respond":
            add(joint, key, 4)
            add(9, "turn", 2)
        else:
            add(joint, key, 5)
    return selected


def arm_angle(p, k):
    a, b = {18: (16, 20), 19: (17, 21), 4: (1, 7), 5: (2, 8)}[k]
    return np.array([angle(x[a] - x[k], x[b] - x[k]) for x in p])


def stats(pos, rot, k, features, l, h, other):
    """World-space trajectory plus relative and articulated measures on demand."""
    lo, hi = max(l - 12, 0), min(h + 12, len(pos))
    p = pos[lo:hi, k]
    a, b = l - lo, h - lo
    core = p[a:b]
    r = rot[lo:hi, k]
    result = {}
    for f in features:
        if f == "swing":
            for name, start, end in [
                ("in", max(0, a - 6), a),
                ("out", b - 1, min(len(p) - 1, b + 5)),
            ]:
                d = p[end] - p[start]
                result[name + "_mm"] = d.tolist()
        elif f == "hold":
            d = core - other[l:h]
            result["relative_rms_mm"] = (
                float(np.sqrt(np.mean(np.sum((d - d.mean(0)) ** 2, axis=1))))
                if len(d) > 1
                else None
            )
            result["shared_travel_mm"] = float(
                np.linalg.norm((core[-1] + other[h - 1] - core[0] - other[l]) / 2)
            )
        elif f == "reach":
            origin = pos[lo:hi, 16 + k - 20 if k in (20, 21) else 0]
            result["max_reach_mm"] = float(np.linalg.norm(p - origin, axis=1).max())
        elif f in ("pose", "turn"):
            result["rotation_deg"] = float(rotate_deg(r, r[0]).max())
            result["orientation_world"] = r[(a + b) // 2].tolist()
        elif f == "path":
            result["path_mm"] = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
            result["position_mm"] = p[(a + b) // 2].tolist()
        elif f == "travel":
            result["travel_mm"] = (p[-1] - p[0]).tolist()
        elif f == "respond":
            result["response_mm"] = (p[-1] - p[a]).tolist()
            result["speed_peak_frame"] = int(
                lo
                + np.argmax(
                    np.linalg.norm(
                        np.gradient(gaussian_filter1d(p, 1, axis=0), axis=0), axis=1
                    )
                )
            )
        elif f == "height":
            result["height_range_mm"] = float(np.ptp(p[:, 1]))
        elif f == "balance":
            result["ankle_rise_mm"] = float(np.ptp(p[:, 1]))
            result["ankle_min_y_mm"] = float(p[:, 1].min())
        elif f == "bend":
            values = arm_angle(pos[lo:hi], k)
            result["angle_range_deg"] = [float(values.min()), float(values.max())]
        elif f == "grip":
            # Relative flexion against each finger's parent, excluding thumb.
            first = 25 + (k - 20) * 15
            child = first + np.array([1, 2, 4, 5, 7, 8, 10, 11])
            rr = rot[l:h]
            result["finger_rotation_deg"] = float(
                np.median(
                    rotate_deg(
                        rr[:, child].reshape(-1, 3, 3),
                        rr[:, child - 1].reshape(-1, 3, 3),
                    )
                )
            )
        elif f == "pulse":
            from scipy.signal import find_peaks

            speed = np.linalg.norm(
                np.gradient(gaussian_filter1d(p, 1, axis=0), axis=0), axis=1
            )
            peaks = find_peaks(speed, prominence=max(5, 0.2 * speed.max()), distance=4)[
                0
            ]
            result["speed_peaks"] = (peaks + lo).tolist()
            result["peak_mm_frame"] = float(speed.max())
    return result


def analyze(source, parents, joints, tags, span, candidate=None):
    """Select original priorities once. A repaired candidate cannot change its weights."""
    j, a = source
    l, h = span
    if not 0 <= l < h <= j.shape[1] or j.shape[1] < 2:
        raise ValueError("invalid span")
    rows = []
    for i in range(2):
        mapping = assignments(joints[i], tags[i], parents)
        for k, features in mapping.items():

            def measure(data):
                return stats(
                    data[0][i],
                    data[1][i],
                    k,
                    features,
                    l,
                    h,
                    data[0][1 - i, :, joints[1 - i]],
                )

            original = measure(source)
            # Modest boost for motion local to the joint. Static supports keep their prior.
            xy = j[i, max(0, l - 12) : h + 12]
            local = xy[:, k] - xy[:, 0] if k else xy[:, k]
            excursion = np.linalg.norm(local - local.mean(0), axis=1)
            weight = sum(features.values()) * (
                1 + 0.25 * min(1.0, np.percentile(excursion, 90) / 100)
            )
            row = dict(
                actor=i + 1,
                joint=int(k),
                label=JOINTS[k],
                features=features,
                weight=float(weight),
                original=original,
            )
            if candidate is not None:
                after = measure(candidate)
                row["after"] = after
                row["max_shift_mm"] = float(
                    np.linalg.norm(candidate[0][i, l:h, k] - j[i, l:h, k], axis=1).max()
                )
                row["center_rotation_deg"] = float(
                    rotate_deg(candidate[1][i, (l + h) // 2, k], a[i, (l + h) // 2, k])
                )
                for key in ("in", "out"):
                    if key + "_mm" in original:
                        v = np.asarray(original[key + "_mm"])
                        row[key + "_deg"] = (
                            angle(v, np.asarray(after[key + "_mm"]))
                            if np.linalg.norm(v) > 75
                            else None
                        )
            rows.append(row)
    total = sum(r["weight"] for r in rows)
    for row in rows:
        row["weight"] /= total
    return sorted(rows, key=lambda r: -r["weight"])
