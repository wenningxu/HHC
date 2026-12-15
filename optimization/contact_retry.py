"""Trajectory-aware second pass on Inter-X hand events. Distances are in mm."""

import igl
import numpy as np
import torch
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

from optimization.mesh_contact import Hand
from optimization.palm_events import InPose, orientation, reachable_center
from optimization.palm_grip import (
    fit,
    ik,
    mag,
    prep,
    ry,
    seed,
    skeleton,
    smooth,
    unit,
)


def get_hands(b, g, sides):
    hs = [Hand(g[i], b[i], s) for i, s in enumerate(sides)]
    for h in hs:
        prep(h)
    return hs


def mirrored_seed(hs, grip):
    pos, mats, f = seed(grip)
    for i, h in enumerate(hs):
        if not h.side:
            pos[i, 2] *= -1
            mats[i] = np.diag([1, 1, -1]) @ mats[i] @ np.diag([-1, 1, 1])
            f[i, :, 1:] *= -1
    return pos, mats, f


def frames(j, a, hs, center, grip, mode):
    w, e, s = [
        np.stack([j[i, :, k + h.side] for i, h in enumerate(hs)]) for k in (20, 18, 16)
    ]
    normals = np.stack([-a[i, :, h.wrist, :, 1] for i, h in enumerate(hs)])
    axis = gaussian_filter1d(normals[0] - normals[1], 2.8, axis=0)
    mid = gaussian_filter1d(w.mean(0), 1.1, axis=0)
    v = np.array([0.0, 1.0, 0.0])
    if grip:
        sign = 2 * hs[0].side - 1
        fore = unit(w - e)
        direction = unit(gaussian_filter1d(s[1] - s[0], 3, axis=0))
        opposed = unit(gaussian_filter1d(fore[0] - fore[1], 3, axis=0))
        common = gaussian_filter1d(fore.mean(0), 3, axis=0)
        up = unit(common + 0.55 * v)
        forward = unit(0.6 * direction + 0.4 * opposed)
        lateral = unit(np.cross(up, forward)) * sign
        n = unit(0.12 * axis + 0.88 * lateral)
        # Lift the joined wrists a little where both forearms are nearly horizontal.
        mid += np.clip(120 - ((w - e).mean(0)[:, 1]), 0, 100)[:, None] * v * 0.48
        bases = np.stack([orientation(x, y) for x, y in zip(n, up)])
        bases = bases @ ry([0, 15, -17, 30, -30, 0, 20, -20, 8, -8][mode] * sign)
        if mode in (2, 4):
            # Move within the common reach volume towards the shoulders.
            mid += np.clip((s.mean(0) - mid) * 0.22, -50, 50)
    else:
        k = center
        fingers = np.stack(
            [a[i, k, h.wrist, :, 0] * (1 - 2 * h.side) for i, h in enumerate(hs)]
        )
        u = unit(
            v * 0.58 + 0.22 * fingers.mean(0) + 0.2 * unit(w[:, k] - e[:, k]).mean(0)
        )
        approach = unit(e[1, k] - e[0, k])
        normal = unit(
            0.40 * approach
            + 0.35 * axis[k] / max(0.5, mag(axis[k]))
            + 0.25 * unit(s[1, k] - s[0, k])
        )
        if mode in (1, 3):
            normal = unit(s[1, k] - s[0, k] + e[1, k] - e[0, k])
        if mode in (2, 3, 4):
            u = unit(0.25 * v + unit(w[:, k] - e[:, k]).mean(0))
        if mode >= 5:
            approach = unit(s[1, k] - s[0, k])
            normal = unit(0.47 * approach + 0.53 * normal)
            avg = unit(w[:, k] - e[:, k]).mean(0)
            u = unit(avg + (0.23 if mode in (5, 6, 9) else 0.60) * v)
            mid += u * [26, 70, -25, 0, 90][mode - 5]
        base = orientation(normal, u) @ ry([0, 0, 12, -12, 20, 0, -12, 14, -6, 8][mode])
        bases = np.broadcast_to(base, (len(mid), 3, 3))
    pole = gaussian_filter1d(e - s, 4, axis=1)
    if grip:
        # Bias the elbow pole downward when the tracked elbow is near
        # collinear with shoulder and target. This prevents axial flips.
        pole = pole + np.array([0.0, -130.0, 0.0])
    return w, e, s, mid, pole, center if grip else None, bases


def pose_at(x, t, hs, j, a, geometry, params, spread=0.0, twist_share=0.85):
    w, e, s, mid, pole, reference, bases = geometry
    pos, mats, f = params
    base = bases[t]
    targets = mid[t] + (pos + np.array([[-spread, 0, 0], [spread, 0, 0]])) @ base.T
    radius = mag(e[:, t] - s[:, t]) + mag(w[:, t] - e[:, t]) - 2
    try:
        common = reachable_center(np.zeros(3), s[:, t], targets, radius)
    except ValueError:
        # Nearly tangent spheres converge slowly under alternating projections.
        c = s[:, t] - targets
        if mag(c[0] - c[1]) >= radius.sum():
            raise
        common = np.average(c, axis=0, weights=radius[::-1])
    posed = x[t].copy()
    for i, h in enumerate(hs):
        p = posed[:, 3 * i : 3 * i + 3]
        arm = j[i, t].copy()
        angles = a[i, t].copy()
        if reference is not None:
            # Use a stable reference for axial twist. The source occasionally
            # flips shoulder and elbow rotations together, leaving FK unchanged.
            ids = [16 + h.side, 18 + h.side, h.wrist]
            arm[ids] = j[i, reference, ids] - j[i, reference, ids[0]] + j[i, t, ids[0]]
            angles[ids] = a[i, reference, ids]
        rot = ik(
            arm,
            angles,
            targets[i] + common,
            base @ mats[i],
            h.side,
            pole[i, t],
            twist_share,
        )
        p[[16 + h.side, 18 + h.side, h.wrist]] = R.from_matrix(rot).as_rotvec()
        p[h.start : h.start + 15] = f[i]
    return posed


def join(x, out, hs, lo, hi, grip):
    # Interpolate in rotation space so near-straight source elbows cannot cause
    # the wrist to spin around an unstable pole on entry or exit.
    for boundary, sign in [(lo, -1), (hi - 1, 1)]:
        span = 11 if grip else 8
        for d in range(1, span):
            t = boundary + d * sign
            if not 0 <= t < len(x):
                break
            for i, h in enumerate(hs):
                sl = slice(3 * i, 3 * i + 3)
                ids = [16 + h.side, 18 + h.side, h.wrist, *range(h.start, h.start + 15)]
                source = R.from_rotvec(x[t, ids, sl])
                goal = R.from_rotvec(out[boundary, ids, sl])
                weight = smooth(1 - d / span)
                delta = (source.inv() * goal).as_rotvec()
                out[t, ids, sl] = (source * R.from_rotvec(delta * weight)).as_rotvec()


def retry(x, b, g, j, a, event, grip, mode=0, start=None):
    sides, lo, hi = event
    center = (lo + hi) // 2
    hs = get_hands(b, g, sides)
    geo = frames(j, a, hs, center, grip, mode)
    pos, mats, f = mirrored_seed(hs, grip)
    ref = pose_at(x, center, hs, j, a, geo, (pos, mats, f))
    corrected = [
        InPose(h, ref[:, 3 * i : 3 * i + 3], geo[-1][center] @ mats[i])
        for i, h in enumerate(hs)
    ]
    params = fit(corrected, grip, context=True, retry=mode, start=start)
    if not grip and mode >= 5:
        params = polish(params, x, center, hs, j, a, geo)
    out = x.copy()
    # Keep the clasp across the boundary, then uncurl before pulling apart.
    left, right = max(0, lo - 3), min(len(x), hi + 3)
    for t in range(left, right):
        dt = max(0, lo - t, t - hi + 1)
        if grip and dt:
            # Keep the wrist pair together for the first phase of release.
            # Reduce flexion at the knuckles first, then release the wrists.
            fingers = params[2].copy()
            for i, h in enumerate(hs):
                fingers[i, :12:3, 2] -= (2 * h.side - 1) * dt * 0.065
            out[t] = pose_at(x, t, hs, j, a, geo, (params[0], params[1], fingers))
        else:
            out[t] = pose_at(x, t, hs, j, a, geo, params, dt * 18)
    if grip:
        knots = np.unique(np.linspace(lo, hi - 1, 6, dtype=int))
        adjust = np.stack(
            [fit(hs, True, out[t], context=True, retry=mode) for t in knots]
        )
        correction = PchipInterpolator(knots, adjust)(
            np.clip(np.arange(left, right), lo, hi - 1)
        )
    else:
        correction = fit(hs, False, out[center], context=True, retry=mode)[None]
    for i, h in enumerate(hs):
        out[left:right, h.start : h.start + 15, 3 * i : 3 * i + 3] += correction[:, i]
    if not grip and mode:
        # Correct residual compression by separating along the fitted normal.
        # Use identical IK and the same translation on all three strike frames.
        vv = [
            h(torch.tensor(out[lo:hi, :, 3 * i : 3 * i + 3]).double())[0].numpy() * 1000
            for i, h in enumerate(hs)
        ]
        depth = max(
            -igl.signed_distance(
                v[h.active], q, hs[1 - i].faces, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
            )[0].min()
            for i, h in enumerate(hs)
            for v, q in zip(vv[i], vv[1 - i])
        )
        shift = min(2.2, max(0.0, (depth - 2.72) * 0.57))
        if shift > 0:
            for t in range(lo, hi):
                moved = pose_at(x, t, hs, j, a, geo, params, shift)
                for i, h in enumerate(hs):
                    ids = [16 + h.side, 18 + h.side, h.wrist]
                    sl = slice(3 * i, 3 * i + 3)
                    out[t, ids, sl] = moved[ids, sl]
    join(x, out, hs, left, right, grip)
    return out, hs


def stabilize(x, b, g, event, mode):
    sides, lo, hi = event
    y = x.copy()
    region = np.arange(len(x))
    falloff = smooth(1 - np.maximum(0, np.maximum(lo - region, region - hi + 1)) / 10)
    for i, side in enumerate(sides):
        collar = 13 + int(side == "R")
        sl = slice(i * 3, i * 3 + 3)
        orig = R.from_rotvec(x[:, collar, sl])
        mat = orig.as_matrix()
        jump = np.r_[0, (orig[1:] * orig[:-1].inv()).magnitude()]
        weight = gaussian_filter1d((jump > 0.33).astype(float), 3)
        if not weight.any():
            continue
        avg = gaussian_filter1d(mat, 2.5, axis=0)
        u, _, vt = np.linalg.svd(avg)
        target = R.from_matrix(u @ vt)
        error = (target * orig.inv()).as_rotvec()
        alpha = (np.minimum(weight * 13, 1) * falloff)[:, None]
        y[:, collar, sl] = (R.from_rotvec(error * alpha) * orig).as_rotvec()
        y[alpha[:, 0] == 0, collar, sl] = x[alpha[:, 0] == 0, collar, sl]
    if mode >= 5:
        j, a = map(
            np.array,
            zip(*(skeleton(y[:, :, i * 3 : i * 3 + 3], b[i], g[i]) for i in range(2))),
        )
        mid = (
            j[0, :, 20 + int(sides[0] == "R")] + j[1, :, 20 + int(sides[1] == "R")]
        ) / 2
        for i, side in enumerate(sides):
            k = 13 + int(side == "R")
            axis = unit(j[i, :, k + 3] - j[i, :, k])
            aim = unit(mid - j[i, :, k + 3])
            turn = np.cross(axis, aim)
            need = mag(mid - j[i, :, k + 3]) - 0.78 * (
                mag(j[i, :, k + 5] - j[i, :, k + 3])
                + mag(j[i, :, k + 7] - j[i, :, k + 5])
            )
            amount = (
                gaussian_filter1d(np.clip((need + 35) / 160, 0, 1), 3)
                * [0.38, 0.55, 0.34, 0.52, 0.65][mode - 5]
            )
            delta = R.from_rotvec(turn * (falloff * amount)[:, None]).as_matrix()
            rot = a[i, :, 9].transpose(0, 2, 1) @ delta @ a[i, :, k]
            ids = np.where(amount * falloff > 0)[0]
            if len(ids):
                y[ids, k, 3 * i : 3 * i + 3] = R.from_matrix(rot[ids]).as_rotvec()
    j, a = map(
        np.array,
        zip(*(skeleton(y[:, :, i * 3 : i * 3 + 3], b[i], g[i]) for i in range(2))),
    )
    return y, j, a


def polish(params, x, center, hs, j, a, geo, twist_share=0.85):
    """Close real inner-palm gaps with a small shared rigid correction.

    Differentiate against the actual two posed surfaces. The six variables
    per hand move the wrist in contact coordinates, keeping the arms reachable.
    """
    pos, mats, f = params
    basis = geo[-1][center]
    pos = pos.copy()
    mats = mats.copy()
    for _ in range(12):
        pose = pose_at(
            x, center, hs, j, a, geo, (pos, mats, f), twist_share=twist_share
        )
        points = []
        derivatives = []
        for i, h in enumerate(hs):
            v, sk = h(torch.tensor(pose[None, :, 3 * i : 3 * i + 3]).double())
            rel = ((v[0] - sk[0, h.wrist]).numpy() * 1000) @ basis
            points.append(rel + pos[i])
            jac = np.empty((len(rel), 3, 6))
            jac[:, :, :3] = np.eye(3)
            jac[:, :, 3:] = (
                np.cross(np.eye(3)[None], rel[:, None]).transpose(0, 2, 1) * 0.023
            )
            derivatives.append(jac)
        terms = []
        for i, h in enumerate(hs):
            other = hs[1 - i]
            p, q = points[i], points[1 - i]
            dist, face, c, _n = igl.signed_distance(
                p, q, other.faces, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
            )
            active = h.palm[(other.part[other.faces[face[h.palm]]] == 0).all(1)]
            near = active[np.argsort(dist[active])[:19]]
            near = near[dist[near] > 2.25]
            inside = h.active[dist[h.active] < -2.20]
            if not len(near) and not len(inside):
                continue
            idx = np.r_[inside, near]
            weight = np.r_[np.full(len(inside), 2.1), np.ones(len(near))]
            goal = np.r_[np.full(len(inside), -1.85), np.full(len(near), 1.65)]
            tris = other.faces[face[idx]]
            w = igl.barycentric_coordinates(c[idx], *[q[k] for k in tris.T])
            normal = (p[idx] - c[idx]) / dist[idx, None]
            jp = np.einsum("ni,nij->nj", normal, derivatives[i][idx])
            jq = -np.einsum("ni,nk,nkij->nj", normal, w, derivatives[1 - i][tris])
            terms.append(
                (
                    np.hstack((jp, jq) if i == 0 else (jq, jp)) * weight[:, None],
                    (goal - dist[idx]) * weight,
                )
            )
        if not terms:
            break
        jac, rhs = [np.concatenate(t) for t in zip(*terms)]
        dx = np.linalg.solve(jac.T @ jac + 0.35 * np.eye(12), jac.T @ rhs).reshape(2, 6)
        dx *= min(0.65, 1 / max(1e-9, abs(dx).max()))
        pos += dx[:, :3]
        mats = R.from_rotvec(dx[:, 3:] * 0.023).as_matrix() @ mats
    return pos, mats, f


def clear(y, b, g, event, gap):
    s, lo, hi = event
    hs = get_hands(b, g, s)
    knots = np.unique(np.r_[np.arange(lo, hi, 10), hi - 1])
    adjust = np.stack([fit(hs, True, y[t], context=True, arm_gap=gap) for t in knots])
    left, right = max(0, lo - 6), min(len(y), hi + 6)
    ts = np.arange(left, right)
    weight = smooth(1 - np.maximum(0, np.maximum(lo - ts, ts - hi + 1)) / 7)
    correction = PchipInterpolator(knots, adjust)(np.clip(ts, lo, hi - 1))
    out = y.copy()
    for i, h in enumerate(hs):
        out[left:right, h.start : h.start + 15, 3 * i : 3 * i + 3] += (
            correction[:, i] * weight[:, None, None]
        )
    return out
