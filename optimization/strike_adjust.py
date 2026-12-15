"""Final arm-preserving contact projection on the three frames around each strike."""

import igl
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from optimization.contact_retry import get_hands
from optimization.palm_grip import ik, mag, skeleton, smooth


def geometry(raw, b, g):
    return tuple(
        map(
            np.array,
            zip(
                *(skeleton(raw[:, :, 3 * i : 3 * i + 3], b[i], g[i]) for i in range(2))
            ),
        )
    )


def step(vertices, hs, wrists):
    blocks = []
    derivatives = []
    for p, w in zip(vertices, wrists):
        jac = np.zeros((len(p), 3, 6))
        jac[:, :, :3] = np.eye(3)
        jac[:, :, 3:] = 0.021 * np.cross(np.eye(3)[None], (p - w)[:, None]).transpose(
            0, 2, 1
        )
        derivatives.append(jac)
    for i, h in enumerate(hs):
        p, q = vertices[i], vertices[1 - i]
        o = hs[1 - i]
        d, face, c, _ = igl.signed_distance(
            p, q, o.faces, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
        )
        active = h.palm[(o.part[o.faces[face[h.palm]]] == 0).all(1)]
        nearest = active[np.argsort(d[active])[:15]]
        covered = (abs(d[active]) < 2.98).sum()
        near = nearest[d[nearest] > 2.57] if covered < 15 else nearest[:0]
        bad = h.active[d[h.active] < -2.9]
        idx = np.r_[bad, near]
        if not len(idx):
            continue
        tris = o.faces[face[idx]]
        w = igl.barycentric_coordinates(c[idx], *[q[k] for k in tris.T])
        normals = (p[idx] - c[idx]) / d[idx, None]
        lhs = np.einsum("ni,nij->nj", normals, derivatives[i][idx])
        rhs = -np.einsum("ni,nk,nkij->nj", normals, w, derivatives[1 - i][tris])
        J = np.hstack((lhs, rhs) if i == 0 else (rhs, lhs))
        target = np.r_[np.full(len(bad), -2.41), np.full(len(near), 2.18)]
        blocks.append((J, target - d[idx]))
    if not blocks:
        return None
    J, res = [np.concatenate(t) for t in zip(*blocks)]
    result = np.linalg.solve(J.T @ J + 0.09 * np.eye(12), J.T @ res).reshape(2, 6)
    return result * min(0.68, 1 / max(1.0e-7, abs(result).max()))


def constrain(j, a, src, hs):
    """Move the clasp rigidly. Solve the two elbow swivel angles independently."""
    from scipy.optimize import least_squares

    w = np.stack([j[i, h.wrist] for i, h in enumerate(hs)])
    mid = w.mean(0)

    def residual(v, poses=False):
        rot = R.from_rotvec(v[3:6] * 0.009).as_matrix()
        targets = mid + v[:3] + (w - mid) @ rot.T
        errors = [v * 0.03]
        result = []
        for i, h in enumerate(hs):
            k = h.wrist
            s, e, r = j[i, [k - 4, k - 2, k]]
            u = targets[i] - s
            axis = u / mag(u)
            guide = R.from_rotvec(axis * v[i + 6] * 0.01).as_matrix() @ (e - s)
            reach = mag(e - s) + mag(r - e) - 0.8
            goal = s + axis * min(mag(u), reach)
            mats = ik(j[i], a[i], goal, rot @ a[i, k], h.side, guide)
            elbow = s + (a[i, k - 7] @ mats[0] @ a[i, k - 4].T) @ (e - s)
            errors.append(
                np.maximum(
                    0.0,
                    [
                        mag(u) - reach,
                        mag(targets[i] - src[i, k]) - 173,
                        mag(elbow - src[i, k - 2]) - 173,
                        np.degrees(R.from_matrix(mats[2]).magnitude()) - 76,
                    ],
                )
            )
            result.append(R.from_matrix(mats).as_rotvec())
        return result if poses else np.concatenate(errors)

    if max(residual(np.zeros(8))) < 0.1:
        return
    v = least_squares(residual, np.zeros(8), max_nfev=28).x
    return residual(v, True)


def project(x, y, b, g, events):
    y = y.copy()
    source, _ = geometry(x, b, g)
    keys = {}
    for sides, lo, hi in events:
        hs = get_hands(b, g, sides)
        for i, h in enumerate(hs):
            keys.setdefault((i, h.side), []).append((lo, hi))
        for t in range(lo, hi):
            j, a = geometry(y[t : t + 1], b, g)
            arm = constrain(j[:, 0], a[:, 0], source[:, t], hs)
            if arm is not None:
                for i, h in enumerate(hs):
                    y[t, [h.wrist - 4, h.wrist - 2, h.wrist], i * 3 : i * 3 + 3] = arm[
                        i
                    ]
            for iteration in range(18):
                j, a = geometry(y[t : t + 1], b, g)
                j = j[:, 0]
                a = a[:, 0]
                vertices = [
                    h(torch.tensor(y[t : t + 1, :, 3 * i : 3 * i + 3]).double())[0][
                        0
                    ].numpy()
                    * 1000
                    for i, h in enumerate(hs)
                ]
                w = np.stack([j[i, h.wrist] for i, h in enumerate(hs)])
                adjust = step(vertices, hs, w)
                if adjust is None:
                    break
                for i, h in enumerate(hs):
                    arm = j[i, h.wrist] - j[i, h.wrist - 4]
                    r = (
                        mag(j[i, h.wrist - 2] - j[i, h.wrist - 4])
                        + mag(j[i, h.wrist] - j[i, h.wrist - 2])
                        - 0.4
                    )
                    d = arm + adjust[i, :3]
                    if mag(d) > r:
                        adjust[i, :3] -= d * (1 - r / mag(d))
                for i, h in enumerate(hs):
                    rot = (
                        R.from_rotvec(adjust[i, 3:] * 0.021).as_matrix() @ a[i, h.wrist]
                    )
                    joint = ik(j[i], a[i], w[i] + adjust[i, :3], rot, h.side)
                    y[t, [h.wrist - 4, h.wrist - 2, h.wrist], i * 3 : i * 3 + 3] = (
                        R.from_matrix(joint).as_rotvec()
                    )
    # Dampen sharp jumps only in the transition, never interpolate the impact frames.
    for (i, side), segments in keys.items():
        sl = slice(3 * i, 3 * i + 3)
        locked = np.zeros(len(x), bool)
        for lo, hi in segments:
            locked[lo:hi] = True
        for joint in [16 + side, 18 + side, 20 + side]:
            for _ in range(9):
                q = R.from_rotvec(y[:, joint, sl])
                d = (q[:-1].inv() * q[1:]).as_rotvec()
                ids = np.flatnonzero(mag(d) > 0.63)
                if len(ids) == 0:
                    break
                corr = np.zeros((len(x), 3))
                for t in ids:
                    if not any(l - 8 <= t < u + 7 for l, u in segments):
                        continue
                    f = d[t] * (1 - 0.58 / mag(d[t]))
                    n = max(1, int(not locked[t]) + int(not locked[t + 1]))
                    corr[t] += f / n
                    corr[t + 1] -= f / n
                changed = np.flatnonzero(~locked & (mag(corr) > 1e-6))
                if not len(changed):
                    break
                y[changed, joint, sl] = (
                    q[changed] * R.from_rotvec(corr[changed])
                ).as_rotvec()
    return y


def unfold(x, y, b, g, event):
    """Redistribute twist about the humerus without moving elbow or wrist."""
    from tools.trial_interx_palm import inspect

    sides, lo, hi = event
    hs = get_hands(b, g, sides)
    j, a = geometry(y, b, g)
    src, _ = geometry(x, b, g)
    t = np.arange(max(lo - 5, 0), min(len(y), hi + 5))
    weight = smooth(1 - np.maximum(0, np.maximum(lo - t, t - hi + 1)) / 6)
    z = y.copy()
    for i, h in enumerate(hs):
        u = h.wrist - 4
        sl = slice(3 * i, 3 * i + 3)
        axis = j[i, t, u + 2] - j[i, t, u]
        axis /= mag(axis)[:, None]
        for angle in (0, -0.14, 0.14, -0.27, 0.27, -0.43, 0.43, -0.56, 0.56):
            rot = R.from_rotvec(axis * (weight * angle)[:, None]).as_matrix()
            shoulder = rot @ a[i, t, u]
            z[t, u, sl] = R.from_matrix(
                a[i, t, u - 3].transpose(0, 2, 1) @ shoulder
            ).as_rotvec()
            z[t, u + 2, sl] = R.from_matrix(
                shoulder.transpose(0, 2, 1) @ a[i, t, u + 2]
            ).as_rotvec()
            e = inspect(x, z, b, g, src, hs, event, False)
            if not e["issues"] and all(
                not r["actors"][i]["total_self"]
                for r in e["after"]
                if lo <= r["t"] < hi
            ):
                break
        else:
            return y
    return z
