"""Fit contact in the two original hand frames, never to a shared upright pose."""

import igl
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from optimization.contact_retry import mirrored_seed, polish, pose_at
from optimization.palm_events import InPose, reachable_center
from optimization.palm_grip import fit, ik, mag, skeleton, smooth, unit


def fk(x, b, g):
    return tuple(
        map(
            np.array,
            zip(*(skeleton(x[:, :, i * 3 : i * 3 + 3], b[i], g[i]) for i in range(2))),
        )
    )


def contact_frame(rot, sides, reach=61.0):
    # Only the palm normals need to oppose. Each actor keeps their own
    # in-plane direction, including for a glancing strike or opposing fingers.
    normals = -rot[:, :, 1]
    axis = normals[0] - normals[1]
    if mag(axis) < 0.5:
        raise ValueError("ambiguous palm normals")
    n = unit(axis)
    fingers = rot[:, :, 0] * (1 - 2 * np.asarray(sides))[:, None]
    tangents = fingers - (fingers @ n)[:, None] * n
    if min(mag(tangents)) < 0.4:
        raise ValueError("ambiguous finger directions")
    tangents = unit(tangents)
    u = tangents[0]
    base = np.stack((n, u, np.cross(n, u)), axis=1)
    # Rotations around the contact normal in the canonical pair frame.
    local = tangents @ base
    turns = R.from_rotvec(
        np.arctan2(local[:, 2], local[:, 1])[:, None] * np.array([1.0, 0, 0])
    ).as_matrix()
    pos = np.array([[-41.0, 0, 0], [41.0, 0, 0]]) - reach * (local - local.mean(0))
    return base, pos, turns


def anchors(x, j, a, source_a, hs, event, reach=61.0, mode=1):
    pair, lo, hi = event
    k = (lo + hi) // 2
    sides = [h.side for h in hs]
    rotations = np.stack([source_a[i, k, h.wrist] for i, h in enumerate(hs)])
    base, pos, turns = contact_frame(rotations, sides, reach)
    _, mats, f = mirrored_seed(hs, False)
    mats = turns @ mats
    w, e, s = [
        np.stack([j[i, :, h.wrist - d] for i, h in enumerate(hs)]) for d in (0, 2, 4)
    ]
    geo = (w, e, s, w.mean(0), e - s, None, np.tile(base, (len(x), 1, 1)))

    def pose(params):
        return pose_at(x, k, hs, j, a, geo, params, twist_share=0.25)

    ref = pose((pos, mats, f))
    corrected = [
        InPose(h, ref[:, 3 * i : 3 * i + 3], base @ mats[i]) for i, h in enumerate(hs)
    ]
    params = fit(corrected, False, context=True, retry=mode, strike_frame=(pos, mats))
    params = polish(params, x, k, hs, j, a, geo, twist_share=0.25)
    p = pose(params)
    adjust = fit(hs, False, p, context=True, retry=mode)
    params = (params[0], params[1], params[2] + adjust)
    result = []
    for t in range(lo, hi):
        # Transport the fitted pair with the common component of the two
        # measured wrist rotations, preserving relative twist at contact.
        rot = np.stack([source_a[i, t, h.wrist] for i, h in enumerate(hs)])
        geo[-1][t] = (
            R.from_matrix(rot @ rotations.transpose(0, 2, 1)).mean().as_matrix() @ base
        )
        result.append((pair, t, pose_at(x, t, hs, j, a, geo, params, twist_share=0.25)))
    return result


def compose(x, anchors, spans):
    """Blend only the correction, not the pose itself, over the moving input."""
    out = x.copy()
    for i in range(2):
        sl = slice(i * 3, i * 3 + 3)
        for side in (0, 1):
            ids = [
                16 + side,
                18 + side,
                20 + side,
                *range(25 + side * 15, 40 + side * 15),
            ]
            keys = sorted(
                ((t, p, spans[s, t]) for (s, t, p) in anchors if s[i] == "LR"[side]),
                key=lambda z: z[0],
            )
            weights = np.zeros(len(x))
            turns = np.zeros((len(x), len(ids), 3))
            for a, (k, p, (approach, release)) in enumerate(keys):
                if a and keys[a - 1][0] >= k:
                    raise ValueError("overlapping anchors")
                left = keys[a - 1][0] if a else -len(x)
                right = keys[a + 1][0] if a + 1 < len(keys) else len(x) * 2
                ts = np.arange(
                    max(0, k - int(np.ceil(approach)) + 1, left + 1),
                    min(len(x), k + int(np.ceil(release)), right),
                )
                fade = smooth(
                    1
                    - abs(ts - k)
                    / np.where(ts < k, min(approach, k - left), min(release, right - k))
                )
                delta = (
                    R.from_rotvec(p[ids, sl]) * R.from_rotvec(x[k, ids, sl]).inv()
                ).as_rotvec()
                weights[ts] += fade
                turns[ts] += fade[:, None, None] * delta
            for t in np.flatnonzero(weights):
                out[t, ids, sl] = (
                    R.from_rotvec(turns[t] / max(1, weights[t]))
                    * R.from_rotvec(x[t, ids, sl])
                ).as_rotvec()
            for k, p, _ in keys:
                out[k, ids, sl] = p[ids, sl]
    return out


def strike_window(source_j, event):
    s, l, h = event
    k = (l + h) // 2
    if not (0 <= l < k < h - 1 < len(source_j[0]) and h - l == 3):
        raise ValueError("expected a three-frame review window")
    peak = max(
        mag(
            source_j[i, k + d, 20 + int(side == "R")]
            - source_j[i, k, 20 + int(side == "R")]
        )
        for i, side in enumerate(s)
        for d in (-1, 1)
    )
    return [s, k, k + 1] if peak > 70 else event


def errors(source, initial, solution, event):
    """World hand frame and motion deviations, separately for each person."""
    pair, l, h = event
    k = (l + h) // 2
    ref, rot = source
    j, a = solution
    m = initial[0]
    stats = []
    for i, side in enumerate(pair):
        w = 20 + int(side == "R")
        start, end = max(0, k - 7), min(j.shape[1], k + 8)
        dr = a[i, start:end, w] @ rot[i, start:end, w].transpose(0, 2, 1)
        deg = np.degrees(R.from_matrix(dr).magnitude())
        distances = mag(j[i, start:end, w] - m[i, start:end, w])
        directions = []
        for t in (max(0, k - 5), min(j.shape[1] - 1, k + 5)):
            d = ref[i, t, w] - ref[i, k, w]
            e = j[i, t, w] - j[i, k, w]
            if mag(d) > 75:
                directions.append(
                    float(
                        np.degrees(
                            np.arccos(np.clip(unit(d) @ e / max(1.0e-6, mag(e)), -1, 1))
                        )
                    )
                )
        stats.append(
            dict(
                center_deg=float(deg[k - start]),
                max_deg=float(deg.max()),
                shift_mm=float(distances.max()),
                swing_deg=max(directions, default=0.0),
            )
        )
    return stats


def faithful(stats):
    return all(
        v["center_deg"] <= 30
        and v["max_deg"] <= 45
        and v["shift_mm"] <= 110
        and v["swing_deg"] <= 40
        for v in stats
    )


def clear_transition(y, b, g, hs, event):
    """Separate intersecting hands without turning the wrists or freezing the approach."""
    s, l, h = event
    j, a = fk(y, b, g)
    k = (l + h) // 2
    axis = unit(a[1, k, hs[1].wrist, :, 1] - a[0, k, hs[0].wrist, :, 1])
    ts = np.r_[max(0, l - 5) : l, h : min(len(y), h + 5)]
    z = y.copy()
    vertices = [
        hand(torch.tensor(y[ts, :, 3 * i : 3 * i + 3]).double())[0].numpy() * 1000
        for i, hand in enumerate(hs)
    ]
    for idx, t in enumerate(ts):

        def peak(offset):
            depth = 0
            for i, hand in enumerate(hs):
                other = hs[1 - i]
                p = vertices[i][idx, hand.active] + (2 * i - 1) * offset * 2 * axis
                q = vertices[1 - i][idx]
                d = igl.signed_distance(
                    p, q, other.faces, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
                )[0]
                depth = max(depth, -d.min())
            return depth

        gap = 0.0
        depth = peak(0)
        if depth < 3.0:
            continue
        while gap < 48 and depth > 0.8:
            gap += max(2.0, min(10.0, 0.5 * depth + 1))
            depth = peak(gap)
        if depth > 3.0:
            continue
        wrists = np.array([j[i, t, hand.wrist] for i, hand in enumerate(hs)])
        elbows = np.array([j[i, t, hand.wrist - 2] for i, hand in enumerate(hs)])
        shoulders = np.array([j[i, t, hand.wrist - 4] for i, hand in enumerate(hs)])
        radius = mag(wrists - elbows) + mag(elbows - shoulders) - 0.5
        goals = wrists + np.array([[-1], [1]]) * gap * axis
        try:
            goals += reachable_center(np.zeros(3), shoulders, goals, radius)
            for i, hand in enumerate(hs):
                w = hand.wrist
                rot = ik(
                    j[i, t], a[i, t], goals[i], a[i, t, w], hand.side, twist_share=0.0
                )
                z[t, [w - 4, w - 2, w], 3 * i : 3 * i + 3] = R.from_matrix(
                    rot
                ).as_rotvec()
        except ValueError:
            z[t] = y[t]
    return z
