"""Fit a prehensile hand to a moving forearm in its material frame."""

import igl
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

from optimization.intent_geometry import region
from optimization.palm_events import InPose
from optimization.palm_grip import block, fingers, ik, mag, unit


def pads(h):
    name = "right" if h.side else "left"
    inner = np.setdiff1d(region(name + " hand (palm)"), region(name + " hand (back)"))
    return [np.flatnonzero(np.isin(h.ids, inner) & (h.part == k)) for k in range(1, 6)]


def bind(h, actor, tgt, j, a, v, iv, roll, along=0):
    lo, hi = iv
    other = 1 - actor
    s = slice(lo, hi)
    e = j[other, :, 18 + tgt]
    d = j[other, :, 20 + tgt] - e
    axis = unit(d)
    wrist = j[actor, :, h.wrist]
    palm = v[:, actor, h.ids[h.palm]].mean(1)
    u = np.clip(
        np.median(((palm - e) * axis).sum(1)[s] / mag(d[s])) + along, 0.12, 0.88
    )
    mid = e + u * d
    radial = palm - mid
    radial -= axis * (radial * axis).sum(1, keepdims=True)
    origin = a[other, :, 18 + tgt]
    local = np.einsum("tji,tj->ti", origin, radial)
    normal = unit(np.median(local[s], axis=0))
    n = origin @ normal
    n = unit(n - axis * (n * axis).sum(1, keepdims=True))
    n = np.einsum("tij,tj->ti", R.from_rotvec(axis * np.deg2rad(roll)).as_matrix(), n)
    across = unit(np.cross(n, axis))
    sign = 1 - 2 * h.side
    # Choose the tangent with the smallest change to the source finger direction.
    toward = sign * a[actor, :, h.wrist, :, 0]
    if ((across * (toward + (mid - wrist) * 0.01))[s]).sum() < 0:
        across *= -1
    x = sign * across
    mat = np.stack([x, n, np.cross(x, n)], axis=2)
    return mid, mat, u


def arm_rows(h, cloud, deriv, q, faces, padsets, wrap):
    d, _idx, _contact, normals = igl.signed_distance(
        cloud, q, faces, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
    )
    obs = []

    def add(ids, goal, weight):
        if not len(ids):
            return
        jac = np.einsum("ij,ijk->ik", normals[ids], deriv[ids])
        obs.append((jac * weight, (goal - d[ids]) * weight))

    # The open cut at the elbow must not constrain the source forearm.
    add(h.active[(d[h.active] < -0.3) & (d[h.active] > -65)], 0.35, 4.5)
    # Each region contributes its own samples. Keep both edges of the palm engaged.
    for subset in np.array_split(h.palm[np.argsort(h.coord[h.palm, 2])], 3):
        order = subset[np.argsort(d[subset])]
        add(order[:7], 0.6, 1.6)
    for ids in padsets:
        distal = ids[(h.lab[ids] - h.start) % 3 > 0]
        near = distal[np.argsort(d[distal])[:6]]
        add(near, 0.55, wrap)
    # Avoid intersecting neighboring fingers during flexion.
    for k in range(1, 6):
        fs = h.faces[(h.part[h.faces] == k).all(1)]
        src = np.flatnonzero(
            (h.part > 0) & (h.part != k) & ((h.lab - h.start) % 3 != 0)
        )
        gap, ind, c, n = igl.signed_distance(
            cloud[src], cloud, fs, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
        )
        bad = (
            (gap > -9)
            & (gap < 0.7)
            & (abs(((cloud[src] - c) * n).sum(1)) > 0.95 * abs(gap))
        )
        if not bad.any():
            continue
        tri = fs[ind[bad]]
        bary = igl.barycentric_coordinates(c[bad], *[cloud[z] for z in tri.T])
        jac = deriv[src[bad]] - np.einsum("nk,nkij->nij", bary, deriv[tri])
        obs.append((np.einsum("ni,nij->nj", n[bad], jac) * 3, (0.7 - gap[bad]) * 3))
    return [np.concatenate(x) for x in zip(*obs)]


def project(h, q, faces, position, mat, digits, steps=26, small=False):
    sc = np.r_[
        [6, 6, 6],
        [0.1] * 3,
        np.tile([0.035, 0.045, 0.13, 0.03, 0.03, 0.14, 0.02, 0.025, 0.12], 4),
        [0.17, 0.15, 0.16, 0.12, 0.1, 0.12, 0.09, 0.11, 0.12],
    ]
    if small:
        sc *= 0.36
    p = np.zeros(51)
    groups = pads(h)
    for i in range(steps):
        cloud, jac = block(h, position, mat, digits, p, sc)
        J, b = arm_rows(
            h,
            cloud,
            jac,
            q,
            faces,
            groups,
            min(1.0, 0.25 + i * 0.1) if not small else 0.8,
        )
        step = np.linalg.solve(J.T @ J + 4 * np.eye(51), J.T @ b - 1.2 * p)
        p += step * min(0.7, 0.52 / max(0.0001, np.abs(step).max()))
        p = np.clip(p, -2.8, 2.8)
    dp = p * sc
    return (
        position + dp[:3],
        R.from_rotvec(dp[3:6]).as_matrix() @ mat,
        digits + dp[6:].reshape(15, 3),
    )


def arm_pose(x, actor, h, j, a, t, goal, rot, finger):
    pose = x[t].copy()
    sl = slice(3 * actor, 3 * actor + 3)
    w = h.wrist
    p = j[actor, t]
    s, e, f = p[[w - 4, w - 2, w]]
    reach = mag(s - e) + mag(e - f) - 0.6
    goal = s + (goal - s) * min(1, reach / mag(goal - s))
    result = ik(p, a[actor, t], goal, rot, h.side, twist_share=0.55)
    pose[[w - 4, w - 2, w], sl] = R.from_matrix(result).as_rotvec()
    pose[h.start : h.start + 15, sl] = finger
    return pose


def forearm(x, h, actor, side, j, a, v, iv, roll, along, other):
    lo, hi = iv
    t = (lo + hi) // 2
    mid, frame, u = bind(h, actor, side, j, a, v, iv, roll, along)
    local = np.searchsorted(other.ids, other.faces).astype("i")
    q = v[t, 1 - actor, other.ids].astype(float)
    mat = frame[t]
    sign = 1 - 2 * h.side
    radius = np.percentile(mag(q - mid[t])[np.abs((q - mid[t]) @ mat[:, 2]) < 12], 50)
    position = mid[t] + mat @ np.array([-sign * 49, radius + 28, 0])
    digits = fingers(True)
    digits[:12:3, 2] *= 0.65
    digits[1:12:3, 2] *= 0.8
    if not h.side:
        digits[:, 1:] *= -1
    position, rot, digits = project(h, q, local, position, mat, digits)
    sl = slice(3 * actor, 3 * actor + 3)
    posed = arm_pose(x, actor, h, j, a, t, position, rot, digits)
    posedhand = InPose(h, posed[:, sl], rot)
    position, rot, digits = project(
        posedhand, q, local, position, rot, digits, 10, True
    )
    offset = mat.T @ (position - mid[t])
    relative = mat.T @ rot
    return mid + frame @ offset, frame @ relative, digits, u


def reach_together(x, b, g, actor, targets):
    """Smallest spine rotation that makes both original shoulders reach their bindings."""
    from scipy.ndimage import maximum_filter1d

    from optimization.multicontact import filter_delta
    from optimization.strike_intent import fk

    y = x.copy()
    sl = slice(3 * actor, 3 * actor + 3)
    for _ in range(4):
        j, a = [v[actor] for v in fk(y, b, g)]
        turn = np.zeros((len(x), 3))
        weight = np.zeros(len(x))
        for h, (lo, hi), goals, *_ in targets:
            s, e, w = [j[:, h.wrist - i] for i in (4, 2, 0)]
            length = mag(s - e) + mag(e - w) - 3
            for t in range(lo, hi):
                d = goals[t] - s[t]
                axis = np.cross(s[t] - j[t, 3], unit(d))
                gap = mag(d) - length[t] - axis @ turn[t]
                if gap > 0:
                    turn[t] += axis * gap / (axis @ axis + 25**2)
                    weight[t] = 8
        if not weight.any():
            break
        motion = filter_delta(turn[:, None, :], weight[:, None])[:, 0]
        motion *= np.minimum(1, 0.15 / np.maximum(1e-6, mag(motion)))[:, None]
        active = maximum_filter1d(weight, 31) > 0
        motion *= gaussian_filter1d(active.astype(float), 3)[:, None]
        delta = R.from_rotvec(np.einsum("tji,tj->ti", a[:, 0], motion))
        y[:, 3, sl] = (delta * R.from_rotvec(y[:, 3, sl])).as_rotvec()
    j, a = fk(y, b, g)
    for h, (lo, hi), goals, mats, digits, _ in targets:
        for t in range(lo, hi):
            y[t] = arm_pose(y, actor, h, j, a, t, goals[t], mats[t], digits)
    return y


def soften_edges(x, y, actor, h, lo, hi):
    """Minimize acceleration on the approach and release with all grip samples held fixed."""
    sl = slice(3 * actor, 3 * actor + 3)
    ids = [h.wrist - 4, h.wrist - 2, h.wrist, *range(h.start, h.start + 15)]
    for k, sign in ((lo, -1), (hi - 1, 1)):
        t = k + np.arange(-1, 16) * sign
        t = t[(t >= 0) & (t < len(x))]
        if len(t) < 5:
            continue
        u = np.arange(2, len(t) - 2)
        diff = np.diff(np.eye(len(t)), 2, axis=0)
        a = R.from_rotvec(x[t[:, None], ids, sl].reshape(-1, 3))
        r = R.from_rotvec(y[t[:, None], ids, sl].reshape(-1, 3))
        d = (r * a.inv()).as_rotvec().reshape(len(t), -1)
        d[2:] = 0
        q = diff.T @ diff
        d[u] = np.linalg.solve(0.006 * np.eye(len(u)) + q[np.ix_(u, u)], -(q @ d)[u])
        # A sharp motion on the first locked frame must not extrapolate without bound.
        limit = np.maximum(0.24, np.linalg.norm(d[1].reshape(-1, 3), axis=1) + 0.12)
        free = d[u].reshape(len(u), -1, 3)
        free *= np.minimum(1, limit / np.maximum(mag(free), 1e-8))[:, :, None]
        base = R.from_rotvec(x[t[u, None], ids, sl].reshape(-1, 3))
        y[t[u, None], ids, sl] = (
            (R.from_rotvec(free.reshape(-1, 3)) * base)
            .as_rotvec()
            .reshape(len(u), -1, 3)
        )


def thumb_clearance(y, h, actor, lo, hi, side):
    """Keep a single smooth thumb shape across the entire binding. Score on actual skin."""
    from itertools import product

    import torch
    from igl.copyleft import cgal

    sl = slice(3 * actor, 3 * actor + 3)
    samples = np.unique(np.linspace(lo, hi - 1, 7, dtype=int))
    pose = torch.tensor(y[samples, :, sl]).double()
    initial = h(pose)[0].numpy() * 1000

    def count(m):
        return len(cgal.remesh_self_intersections(m, h.faces, detect_only=True)[2])

    if not any(map(count, initial)):
        return
    target = side[0]
    surfaces = side[1]
    faces = np.searchsorted(target.ids, target.faces).astype("i")
    central = len(samples) // 2
    active = pads(h)[-1]
    candidates = sorted(
        product([0, 0.12, -0.12, 0.24, -0.24, 0.4, -0.4], repeat=3),
        key=lambda v: sum(t * t for t in v),
    )
    costs = []
    for start in range(0, len(candidates), 64):
        trial = pose[central].repeat(len(candidates[start : start + 64]), 1, 1)
        trial[:, h.start + 12] += torch.tensor(candidates[start : start + 64])
        meshes = h(trial)[0].numpy() * 1000
        for m, delta in zip(meshes, candidates[start : start + 64]):
            hit = count(m)
            if hit and len(costs) > 12:
                continue
            dist = igl.signed_distance(
                m[active],
                surfaces[samples[central], target.ids].astype(float),
                faces,
                igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL,
            )[0]
            costs.append(
                (
                    hit * 40
                    + 2 * mag(np.array(delta))
                    + max(0, -dist.min() - 1) * 5
                    + abs(dist).min(),
                    delta,
                )
            )
    best = None
    for _, delta in sorted(costs)[:22]:
        z = pose.clone()
        z[:, h.start + 12] += torch.tensor(delta)
        meshes = h(z)[0].numpy() * 1000
        value = sum(count(m) for m in meshes) * 40 + mag(np.array(delta)) * 4
        for t, m in zip(samples, meshes):
            gap = igl.signed_distance(
                m[active],
                surfaces[t, target.ids].astype(float),
                faces,
                igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL,
            )[0]
            value += max(0, -gap.min() - 1.5) * 3 + np.partition(abs(gap), 1)[1] * 0.25
        if best is None or value < best[0]:
            best = value, delta
    y[lo:hi, h.start + 12, sl] += best[1]


def uncurl_edges(x, y, actor, h, lo, hi):
    """Open before release instead of extrapolating a curled hand through its partner."""
    from optimization.palm_grip import smooth

    sl = slice(3 * actor, 3 * actor + 3)
    fingers = slice(h.start, h.start + 15)
    for t0, direction in [(lo, -1), (hi - 1, 1)]:
        for step in range(1, 16):
            t = t0 + direction * step
            if t < 0 or t >= len(y):
                break
            y[t, fingers, sl] = y[t0, fingers, sl] * smooth(1 - step / 5.0) + x[
                t, fingers, sl
            ] * smooth((step - 4) / 11.0)


def clear_edges(y, b, g, h, actor, lo, hi, geometry):
    """Move only free wrist targets outside opposing skin. Preserve every locked frame."""
    from scipy.spatial import cKDTree

    from optimization.mesh_contact import model
    from optimization.strike_intent import fk

    ids = np.r_[max(0, lo - 14) : lo, hi : min(len(y), hi + 14)]
    j, a = fk(y, b, g)
    verts = geometry(y[None, ids], b, g)[0].reshape(len(ids), 2, -1, 3).astype(float)
    faces = model(str(g[0])).faces.astype("i")
    sl = slice(actor * 3, actor * 3 + 3)
    grid = np.arange(156)
    elev = 2 * (grid + 0.5) / len(grid) - 1
    lat = np.sqrt(1 - elev**2)
    axes = np.stack([lat * np.cos(grid * 2.4), elev, lat * np.sin(grid * 2.4)], axis=1)
    adjust = np.zeros((len(y), 3))
    for t, v in zip(ids, verts):
        hand = v[actor, h.ids[h.active]]
        other = v[1 - actor]
        depth, _idx, _pt, n = igl.signed_distance(
            hand, other, faces, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
        )
        if depth.min() > -1.2:
            continue
        s, e, w = j[actor, t, [h.wrist - 4, h.wrist - 2, h.wrist]]
        radius = mag(e - s) + mag(w - e) - 0.25
        # Find nearby material even when the finger already passed through the skin.
        near = cKDTree(hand).query(other, distance_upper_bound=68)[0] < 68
        normals = np.vstack([axes, n[np.argsort(depth)[:10]]])
        sep = 2 + (other[near] @ normals.T).max(0) - (hand @ normals.T).min(0)
        moves = normals * np.maximum(0, sep)[:, None]
        outside = np.maximum(0, mag(w + moves - s) - radius)
        score = mag(moves) + 4 * outside
        adjust[t] = moves[np.argmin(score)]
    z = y.copy()
    # Spread corrections along the free wings without smoothing through the grip.
    # Smooth under separating half-space constraints. The locked samples
    # and frames beyond the transition have exactly zero displacement.
    eye = np.eye(len(y))
    d1 = np.diff(eye, axis=0)
    d2 = np.diff(eye, axis=0, n=2)
    q = eye + 3 * d1.T @ d1 + 24 * d2.T @ d2
    cov = np.linalg.inv(q[np.ix_(ids, ids)])
    free = np.flatnonzero(mag(adjust[ids]) > 1.0e-5)
    multipliers = np.zeros(len(ids))
    blurred = np.zeros_like(adjust)
    for _ in range(24):
        for k in free:
            t = ids[k]
            n = unit(adjust[t])
            step = max(-multipliers[k], (mag(adjust[t]) - blurred[t] @ n) / cov[k, k])
            multipliers[k] += step
            blurred[ids] += step * cov[:, k, None] * n
    for t in ids:
        move = blurred[t]
        if mag(adjust[t]) > 1:
            n = unit(adjust[t])
            move = move + n * max(0, mag(adjust[t]) - move @ n)
        if mag(move) < 0.1:
            continue
        s, e, w = j[actor, t, [h.wrist - 4, h.wrist - 2, h.wrist]]
        goal = w + move * min(1, 100.0 / mag(move))
        goal = s + (goal - s) * min(1, (mag(e - s) + mag(w - e) - 0.25) / mag(goal - s))
        rot = ik(
            j[actor, t],
            a[actor, t],
            goal,
            a[actor, t, h.wrist],
            h.side,
            twist_share=0.0,
        )
        z[t, [h.wrist - 4, h.wrist - 2, h.wrist], sl] = R.from_matrix(rot).as_rotvec()
    return z


def unhook(y, h, actor, lo, hi):
    """Remove finger crossings in the unlocked wings with the least local relaxation."""
    import torch
    from igl.copyleft import cgal
    from scipy.ndimage import maximum_filter1d

    sl = slice(3 * actor, 3 * actor + 3)
    ids = np.r_[max(0, lo - 14) : lo, hi : min(len(y), hi + 14)]
    raw = torch.tensor(y[ids, :, sl]).double()
    fingers = slice(h.start, h.start + 15)
    weight = np.zeros(len(y))

    def has_hits(v):
        hit = cgal.remesh_self_intersections(v, h.faces, detect_only=True)[2]
        return (h.part[h.faces[hit]] >= 0).any()

    pending = np.arange(len(ids))
    for w in np.arange(0.0, 1.01, 0.125):
        samples = raw[pending].clone()
        samples[:, fingers] *= 1 - w
        verts = h(samples)[0].numpy().astype(float) * 1000
        collisions = np.array([has_hits(v) for v in verts])
        weight[ids[pending]] = w
        pending = pending[collisions]
        if not len(pending):
            break
    for _ in range(2):
        weight = np.maximum(weight, maximum_filter1d(weight, 3) * 0.65)
    y[ids, fingers, sl] *= 1 - weight[ids, None, None]


def release_conflicts(y, b, g, h, actor, lo, hi, geometry):
    """Search small wrist and finger variations only at self-crossing free samples."""
    from itertools import product

    import torch
    from igl.copyleft import cgal

    from optimization.mesh_contact import model

    ids = np.r_[max(0, lo - 14) : lo, hi : min(len(y), hi + 14)]
    sl = slice(3 * actor, 3 * actor + 3)
    raw = torch.tensor(y[ids, :, sl]).double()
    fingers = slice(h.start, h.start + 15)

    def hits(v):
        hit = cgal.remesh_self_intersections(v, h.faces, detect_only=True)[2]
        return (h.part[h.faces[hit]] >= 0).any()

    for idx, v in enumerate(h(raw)[0].numpy() * 1000):
        if not hits(v):
            continue
        t = ids[idx]
        other = (
            geometry(y[None, t : t + 1], b, g)[0]
            .reshape(2, -1, 3)[1 - actor]
            .astype(float)
        )
        full = model(str(g[0])).faces.astype("i")
        mask = mag(other - v[h.active].mean(0)) < 300
        fs = full[mask[full].any(1)]
        if not len(fs):
            continue
        candidates = list(
            product(
                [1.0, 0.85, 0.6, 0.35, 0.1],
                [-0.24, -0.12, 0.0, 0.12, 0.24],
                [-0.24, -0.12, 0.0, 0.12, 0.24],
                [0.0, 0.12, -0.12],
            )
        )
        trials = raw[idx].repeat(len(candidates), 1, 1)
        values = np.array(candidates)
        trials[:, fingers] *= torch.tensor(values[:, 0, None, None])
        trials[:, h.start + 12, 1] += torch.tensor(values[:, 3])
        trials[:, h.wrist] = torch.tensor(
            (
                R.from_rotvec(trials[:, h.wrist].numpy())
                * R.from_rotvec(np.c_[values[:, 1:3], np.zeros(len(values))])
            ).as_rotvec()
        )
        score = np.square(values - [1, 0, 0, 0]).sum(1)
        for k in np.argsort(score)[:160]:
            cloud = h(trials[k : k + 1])[0].numpy()[0] * 1000
            if hits(cloud):
                continue
            dist = igl.signed_distance(
                cloud[h.active], other, fs, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
            )[0]
            if dist.min() >= -2.5:
                y[t, :, sl] = trials[k].numpy()
                break
