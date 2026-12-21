"""Local, temporally coupled repairs of high fives on native Inter-X bodies."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from optimization.palm_events import reachable_center
from optimization.palm_grip import ik, mag
from optimization.strike_intent import fk


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


def smooth_track(x, y, fixed, movable):
    """Minimize deviation, velocity change and acceleration with hard contacts."""
    n = len(x)
    eye = np.eye(n)
    d1 = np.diff(eye, axis=0)
    d2 = np.diff(d1, axis=0)
    q = eye + 7 * d1.T @ d1 + 5 * d2.T @ d2
    delta = y - x
    rhs = -q @ delta - 4 * d2.T @ (d2 @ x)
    ids = np.flatnonzero(movable & ~fixed)
    delta[ids] += np.linalg.solve(q[np.ix_(ids, ids)], rhs[ids])
    return x + delta


def blend(x, poses, radius=9):
    y = x.copy()
    for i in range(2):
        sl = slice(i * 3, i * 3 + 3)
        for side in range(2):
            keys = [(t, p) for s, t, p in poses if s[i] == "LR"[side]]
            if not keys:
                continue
            if len(set(t for t, _ in keys)) != len(keys):
                raise ValueError("overlap")
            ts = np.array([t for t, _ in keys])
            lo = max(0, ts.min() - radius - 2)
            hi = min(len(x), ts.max() + radius + 3)
            ids = [
                16 + side,
                18 + side,
                20 + side,
                *range(25 + 15 * side, 40 + 15 * side),
            ]
            delta = np.zeros((hi - lo, len(ids), 3))
            fixed = np.zeros(hi - lo, bool)
            for t, p in keys:
                fixed[t - lo] = True
                delta[t - lo] = (
                    R.from_rotvec(p[ids, sl]) * R.from_rotvec(x[t, ids, sl]).inv()
                ).as_rotvec()
            movable = abs(np.arange(lo, hi)[:, None] - ts).min(1) < radius
            # Integrate local angular increments for a branch-cut independent track.
            source = (
                R.from_rotvec(x[lo:hi, ids, sl].reshape(-1, 3))
                .as_matrix()
                .reshape(hi - lo, -1, 3, 3)
            )
            velocity = (
                R.from_matrix(
                    (source[1:] @ source[:-1].transpose(0, 1, 3, 2)).reshape(-1, 3, 3)
                )
                .as_rotvec()
                .reshape(hi - lo - 1, -1)
            )
            angles = np.cumsum(
                np.vstack([np.zeros(velocity.shape[1]), velocity]), axis=0
            )
            turn = (
                smooth_track(
                    angles, angles + delta.reshape(hi - lo, -1), fixed, movable
                )
                - angles
            )
            for t in np.flatnonzero(movable):
                y[t + lo, ids, sl] = (
                    R.from_rotvec(turn[t].reshape(-1, 3))
                    * R.from_rotvec(x[t + lo, ids, sl])
                ).as_rotvec()
            for t, p in keys:
                y[t, ids, sl] = p[ids, sl]
    return y


def mesh(y, hs):
    return [
        h(torch.tensor(y[:, :, i * 3 : i * 3 + 3]).double())[0].numpy() * 1000
        for i, h in enumerate(hs)
    ]


def separate(
    y,
    b,
    g,
    hs,
    event,
    locked,
    radius,
    original,
    strength=15,
    forearm=False,
    margin=3.0,
    guide=0.0,
    limit=109.0,
):
    """Find separating planes and distribute wrist corrections over the approach and release."""
    pair, l, h = event
    first, last = max(0, l - radius - 1), min(len(y), h + radius + 1)
    frames = np.arange(first, last)
    z = y[first:last].copy()
    j, a = fk(z, b, g)
    vs = mesh(z, hs)

    palms = [v[:, hand.palm].mean(1) for hand, v in zip(hs, vs)]
    moving = np.array(
        [not any((i, s, t) in locked for i, s in enumerate(pair)) for t in frames]
    )
    dt = np.maximum(l - frames, frames - h + 1)
    # Keep the original five-frame swing on both sides of impact.
    swing = np.zeros(len(frames))
    if guide:
        center = (l + h) // 2
        for sign in [-1, 1]:
            t = center + sign * 5
            if first <= t < last:
                swing[t - first] = guide
    free = np.flatnonzero(moving & (dt < radius))
    if not len(free):
        return y
    # The outward-facing normal and finger direction are independent for the two hands.
    normals = unit(a[1, :, hs[1].wrist, :, 1] - a[0, :, hs[0].wrist, :, 1])
    direction = normals[np.clip(frames, l, h - 1) - first]
    grid = np.arange(72)
    az = grid * (np.pi * (3 - np.sqrt(5)))
    yaxis = (grid + 0.5) / 36 - 1
    disk = np.sqrt(1 - yaxis**2)
    unit_grid = np.column_stack([disk * np.cos(az), yaxis, disk * np.sin(az)])
    eye = np.eye(len(frames))
    d1 = np.diff(eye, axis=0)
    d2 = np.diff(d1, axis=0)
    q = eye + 3 * d1.T @ d1 + strength * d2.T @ d2 + np.diag(swing)
    cov = np.linalg.inv(q[np.ix_(free, free)])
    offsets = []
    for i, hand in enumerate(hs):
        wrist = j[i, :, hand.wrist]
        reference = original[i, frames, hand.wrist]
        cost = (
            (wrist - reference)
            + 1.5 * d1.T @ (d1 @ (wrist - reference))
            + strength * d2.T @ (d2 @ wrist)
        )
        if guide:
            k = (l + h) // 2 - first
            cost += swing[:, None] * (wrist - reference - (wrist[k] - reference[k]))
        offsets.append(-cov @ cost[free])
    offsets = np.stack(offsets)
    directions = []
    gaps = []
    for u, t in enumerate(free):
        n = direction[t]
        disp = offsets[1, u] - offsets[0, u]
        d = palms[1][t] - palms[0][t] + disp
        axes = np.vstack(
            [
                unit(
                    np.stack(
                        [n, normals[t], n + normals[t], n + d / 100, n + d / 40, d]
                    )
                ),
                unit_grid,
            ]
        )
        # Smallest supporting translation, with the impact side fixed near contact.
        p, q = [v[t] @ axes.T for v in vs]
        if forearm:
            gap = np.maximum(
                p[hs[0].active].max(0) - q.min(0), p.max(0) - q[hs[1].active].min(0)
            )
        else:
            gap = p[hs[0].active].max(0) - q[hs[1].active].min(0)
        gap += margin - axes @ disp
        restrict = (axes @ n < (0.68 if guide else 0.1)) & (dt[t] <= 1)
        axis = np.argmin(gap + (restrict | (mag(axes) < 0.99)) * 1e4)
        directions.append(axes[axis])
        gaps.append(gap[axis] * 0.5)
    directions = np.array(directions)
    gaps = np.array(gaps)
    shift = np.zeros((len(free), 3))
    dual = np.zeros(len(free))
    for _ in range(24):
        for k, n in enumerate(directions):
            step = max(-dual[k], (gaps[k] - shift[k] @ n) / cov[k, k])
            dual[k] += step
            shift += cov[:, k, None] * step * n
    for u, (t, delta) in enumerate(zip(free, shift)):
        w, e, s = [
            np.stack([j[i, t, hand.wrist - k] for i, hand in enumerate(hs)])
            for k in [0, 2, 4]
        ]
        goals = w + offsets[:, u] + np.array([-delta, delta])
        source = np.stack(
            [original[i, frames[t], hand.wrist] for i, hand in enumerate(hs)]
        )
        goals = (
            source
            + (goals - source)
            * np.minimum(1.0, limit / np.maximum(mag(goals - source), 1.0e-6))[:, None]
        )
        goals += reachable_center(np.zeros(3), s, goals, mag(w - e) + mag(e - s) - 0.5)
        for i, hand in enumerate(hs):
            wrist = hand.wrist
            rot = ik(
                j[i, t], a[i, t], goals[i], a[i, t, wrist], hand.side, twist_share=0.0
            )
            z[t, [wrist - 4, wrist - 2, wrist], 3 * i : 3 * i + 3] = R.from_matrix(
                rot
            ).as_rotvec()
    out = y.copy()
    out[first:last] = z
    return out


def interpolate(y, parts=4):
    """Sample actual pose interpolation. Linear translations, shortest SO(3) arc per joint."""
    out = np.empty(((len(y) - 1) * parts + 1, 56, 6), dtype=y.dtype)
    out[::parts] = y
    for i in range(2):
        sl = slice(3 * i, 3 * i + 3)
        a = R.from_rotvec(y[:-1, :55, sl].reshape(-1, 3))
        b = R.from_rotvec(y[1:, :55, sl].reshape(-1, 3))
        delta = (b * a.inv()).as_rotvec()
        for k in range(1, parts):
            out[k::parts, :55, sl] = (
                (R.from_rotvec(delta * k / parts) * a).as_rotvec().reshape(-1, 55, 3)
            )
    for k in range(1, parts):
        out[k::parts, 55] = (1 - k / parts) * y[:-1, 55] + k / parts * y[1:, 55]
    return out


def depth_trace(y, hs):
    import igl

    values = []
    for vv in zip(*mesh(y, hs)):
        peak = 0.0
        for i, h in enumerate(hs):
            p, q = vv[i][h.active], vv[1 - i]
            if ((p.min(0) > q.max(0)) | (p.max(0) < q.min(0))).any():
                continue
            other = hs[1 - i]
            d, f, *_ = igl.signed_distance(
                p, q, other.faces, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
            )
            peak = max(peak, -d.min())
        values.append(peak)
    return np.array(values)
