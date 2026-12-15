"""Right-palm strikes and closed grips for reviewed Inter-X sequences.

Coordinates are in mm after FK. Fit a pair in a shared contact frame, drive
both arms with analytic IK and refit grip fingers with pose correctives on.
"""

import igl
import numpy as np
import scipy.linalg
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R
from smplx.lbs import batch_rigid_transform, batch_rodrigues, blend_shapes

from optimization.mesh_contact import PARTS, Hand, model


def mag(v):
    return np.linalg.norm(v, axis=-1)


def skeleton(p, b, g):
    m = model(str(g))
    rest = m.J_regressor @ (
        m.v_template + blend_shapes(torch.tensor(b).float()[None], m.shapedirs)[0]
    )
    rot = batch_rodrigues(torch.tensor(p[:, :55]).reshape(-1, 3)).view(len(p), 55, 3, 3)
    j, a = batch_rigid_transform(rot, rest.expand(len(p), -1, -1), m.parents)
    return ((j.numpy() + p[:, 55:]) * 1000).astype(float), a.numpy()[
        :, :, :3, :3
    ].astype(float)


def unit(d):
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def rx(t):
    return R.from_euler("x", t, degrees=True).as_matrix()


def ry(t):
    return R.from_euler("y", t, degrees=True).as_matrix()


def rz(t):
    return R.from_euler("z", t, degrees=True).as_matrix()


def basis(tilt, pitch=0):
    return rx(tilt) @ rz(-pitch) @ rz(-90) @ rx(180)


def fingers(grip):
    # hand axes -X forward, -Y palmar, +Z radial
    if grip:
        curls = [[42, 57, 38], [39, 56, 35], [31, 49, 35], [33, 55, 38]]
        spread = [-5, 6, 30, 12]
        thumb = [
            [22.348579624667764, -25.386089339852333, -7.015948388725519],
            [10, 4.663786091841757, 12.775107100605965],
            [9, -12, 19],
        ]
    else:
        curls = [[0, 2, 2], [-1, 2, 2], [0, 3, 2], [0, 3, 2]]
        spread = [4, 2, 10, 2]
        thumb = [[0, 0, 0], [0, -10, 0], [0, -3, 0]]
    angles = []
    for s, (a, b, c) in zip(spread, curls):
        angles += [rz(a) @ ry(s), rz(b), rz(c)]
    angles += list(R.from_rotvec(np.deg2rad(thumb)).as_matrix())
    return R.from_matrix(np.array(angles)).as_rotvec()


def prep(h):
    for k in ["weights", "dirs", "rest", "template"]:
        setattr(h, k, getattr(h, k).double())
    h.lab = h.weights.argmax(1).numpy()
    h.coord = (h.template - h.rest[h.wrist]).numpy() * 1000
    if h.side == 0:
        h.coord[:, 0] *= -1
    v = h.coord
    h.palm = np.where(
        (h.part == 0)
        & (v[:, 0] < -26)
        & (v[:, 0] > -96)
        & (abs(v[:, 2]) < 35)
        & (v[:, 1] < -14)
    )[0]
    h.fingers = []
    for k in range(5):
        src = np.where(h.lab == h.start + 2 + k * 3)[0]
        h.fingers.append(src)
    h.pen = np.where((h.part >= 0) & (v[:, 0] < -4))[0]


def seed(grip):
    # Reviewed initial grasp from a Sobol sweep of hand separation, relative
    # orientation, thumb opposition and flexion. All angles below are degrees.
    f = fingers(grip)
    if grip:
        t, w, d, p, bank = (
            45.22639954742044,
            72.69077059626579,
            84.37682311609387,
            -0.39780337549746037,
            -0.25862365774810314,
        )
        f[:12:3, 2] += np.deg2rad(-8.542273584753275)
        f[1:12:3, 2] += np.deg2rad(7.492086603306234)
    else:
        t, w, d, p, bank = 0, 62, 0, 3.5, 0
    pos = np.array([[-w / 2, 0, -d / 2], [w / 2, 0, d / 2]])
    mats = np.stack([ry(180 * i) @ basis(t, p) @ rx(bank) for i in range(2)])
    return pos, mats, np.tile(f, (2, 1, 1))


def block(h, co, mat, base, param, sc):
    # linearize wrist and individual joint corrections in double precision
    params = np.vstack([param, param + np.eye(51) * 1e-4])
    params = params * sc[None]
    rot = R.from_rotvec(params[:, 3:6]).as_matrix() @ mat
    p = torch.zeros(len(params), 56, 3, dtype=torch.float64)
    p[:, h.start : h.start + 15] = torch.tensor(base + params[:, 6:].reshape(-1, 15, 3))
    v, j = h(p)
    v = (
        ((v - j[:, h.wrist : h.wrist + 1]).numpy() * 1000) @ rot.transpose(0, 2, 1)
        + co
        + params[:, None, :3]
    )
    return v[0], ((v[1:] - v[0]) * 1e4).transpose(1, 2, 0)


def linear(hs, meshes, grip, clearance=0.2, context=False, support=False, arm_gap=0.0):
    """Point-to-plane rows differentiate both sides of each closest triangle."""
    rows = []

    def direction(i, h):
        p, dp = meshes[i]
        q, dq = meshes[1 - i]
        o = hs[1 - i]
        dist, face, closest, _ = igl.signed_distance(
            p, q, o.faces, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
        )

        def add(ids, ref, wt):
            if not len(ids):
                return
            tris = o.faces[face[ids]]
            c = closest[ids]
            w = igl.barycentric_coordinates(c, *[q[k] for k in tris.T])
            n = (p[ids] - c) / np.where(abs(dist[ids]) < 1e-8, 1, dist[ids])[:, None]
            jp = np.einsum("ni,nij->nj", n, dp[ids])
            jq = -np.einsum("ni,nk,nkij->nj", n, w, dq[tris])
            rows.append(
                (
                    np.hstack((jp, jq) if i == 0 else (jq, jp)) * wt,
                    (ref - dist[ids]) * wt,
                )
            )

        bad = h.pen[dist[h.pen] < -1.0]
        add(bad, -0.65, 4)
        if arm_gap:
            # Keep fingertips on the hand, away from the forearm seam.
            avoid = h.active[(o.part[o.faces[face[h.active]]] < 0).any(1)]
            add(avoid[dist[avoid] < arm_gap], arm_gap, 7.0)
        if grip:
            for src in h.fingers:
                near = src[np.argsort(abs(dist[src]))[:8]]
                add(near, 0.25, 1.15)
            near = h.palm[np.argsort(abs(dist[h.palm]))[:8]]
            add(near, 0.2, 0.72)
        else:
            if support:
                # Apply normal forces to true palm-on-palm correspondences.
                active = h.palm[(o.part[o.faces[face[h.palm]]] == 0).all(1)]
                target = active[np.argsort(dist[active])[:22]]
                add(target[dist[target] > 1.35], 0.75, 2.3)
            for side in [-1, 1]:
                idx = h.palm[(h.coord[h.palm, 2] + 4) * side > 0]
                add(
                    idx[np.argsort(abs(dist[idx]))[: 14 if context else 10]],
                    -0.45 if context else -0.25,
                    1.3,
                )
            for k in [0, 1, 2, 3]:
                ids = h.indices(PARTS[k + 1])
                add(ids[np.argsort(abs(dist[ids]))[:8]], 0.65, 0.6)
        # inner clearance, avoiding the open digit root
        if grip or context:
            for k in range(1, 6):
                faces = h.faces[(h.part[h.faces] == k).all(1)]
                src = np.where(
                    (h.part > 0) & (h.part != k) & ((h.lab - h.start) % 3 != 0)
                )[0]
                d, idx, c, n = igl.signed_distance(
                    p[src], p, faces, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
                )
                keep = np.where(
                    (d > -7)
                    & (d < clearance)
                    & (np.abs(((p[src] - c) * n).sum(1)) >= 0.95 * abs(d))
                )[0]
                if len(keep):
                    tri = faces[idx[keep]]
                    w = igl.barycentric_coordinates(c[keep], *[p[z] for z in tri.T])
                    u = np.einsum(
                        "ni,nij->nj",
                        n[keep],
                        dp[src[keep]] - np.einsum("nk,nkij->nij", w, dp[tri]),
                    )
                    rows.append(
                        (
                            np.pad(u, ((0, 0), (i * 51, (1 - i) * 51))) * 2,
                            (clearance + (0.2 if clearance > 1 else 0.1) - d[keep]) * 2,
                        )
                    )

    for i, h in enumerate(hs):
        direction(i, h)
    return [np.concatenate(z) for z in zip(*rows)]


def fit(
    hs,
    grip,
    posed=None,
    context=False,
    retry=None,
    start=None,
    arm_gap=0.0,
    strike_frame=None,
):
    # Six wrist variables plus fifteen axis-angle corrections per hand.
    pos, mats, f = seed(grip)
    if start is not None:
        spread, offset, tilt, thumb = start
        pos[:, 0] *= spread
        pos[:, 2] *= offset
        mats = mats @ rx(tilt)
        f[:, 12, 1] += thumb
    if context and not grip:
        # Extend thumbs away from the facing plane before resolving contact.
        f[:, 12, 2] -= 0.34
        f[:, 13, 2] -= 0.10
        # Start outside the other hand to prevent finger crossings at initialization.
        pos[:, 0] *= 1.32
        f[:, :12:3, 2] -= 0.18
    if retry is not None and not grip:
        f[:, 12] = [-0.23, -0.05, -0.18] if retry == 0 else [-0.36, 0.10, -0.23]
        f[:, 13] = [0, -0.10, -0.08]
        pos[:, 2] = (
            np.array([-1.0, 1.0])
            * [0.0, 4.0, -4.0, 7.0, -7.0, 2.0, -3.0, 0.0, 5.0, -4.0][retry]
        )
        if retry >= 5:
            # Stagger mirrored thumbs instead of forcing a tip-to-tip collision.
            pos[:, 1] = np.array([-1.0, 1.0]) * [9.0, -9.0, 16.0, -14.0, 4.0][retry - 5]
    for i, h in enumerate(hs):
        if not h.side:
            # Reflect both the world contact frame and local rest axes.
            pos[i, 2] *= -1
            mats[i] = np.diag([1, 1, -1]) @ mats[i] @ np.diag([-1, 1, 1])
            f[i, :, 1:] *= -1
    if strike_frame is not None:
        if grip or posed is not None:
            raise ValueError("strike initial pose only")
        pos, mats = strike_frame
    sc = np.r_[
        [5, 4, 6],
        [0.06, 0.06, 0.06],
        np.tile([0.035, 0.045, 0.135, 0.025, 0.035, 0.15, 0.025, 0.025, 0.10], 4),
        [0.20, 0.16, 0.18, 0.075, 0.12, 0.13, 0.05, 0.13, 0.13],
    ]
    if not grip:
        sc[6:42] *= 0.6 if context else 0.38
    if retry is not None and not grip:
        sc[42:] *= (0.28 if retry == 0 else 0.52) if posed is None else 0.18
        sc[:3] *= 1.25
    x = np.zeros((2, 51))

    steps = 22 if grip else 35
    if posed is not None:
        steps = 19 if grip else 12
        sc[:6] = 0
    for _ in range(steps):
        if posed is None:
            meshes = [
                block(h, pos[i], mats[i], f[i], x[i], sc) for i, h in enumerate(hs)
            ]
        else:
            meshes = []
            for i, h in enumerate(hs):
                params = np.vstack([x[i], x[i] + np.eye(51) * 1e-4]) * sc[None]
                pose = (
                    torch.tensor(posed[:, 3 * i : 3 * i + 3])
                    .double()
                    .repeat(len(params), 1, 1)
                )
                pose[:, h.start : h.start + 15] += torch.tensor(
                    params[:, 6:].reshape(-1, 15, 3)
                )
                vertices = h(pose)[0].numpy() * 1000
                meshes.append(
                    (
                        vertices[0],
                        ((vertices[1:] - vertices[0]) * 1e4).transpose(1, 2, 0),
                    )
                )
        jac, rhs = linear(
            hs,
            meshes,
            grip,
            1.65 if posed is not None else (1.1 if context else 0.2),
            context,
            retry is not None and retry != 0,
            arm_gap,
        )
        dx = scipy.linalg.solve(
            jac.T @ jac + np.eye(102) * 4,
            jac.T @ rhs - 1.4 * x.flatten(),
            assume_a="pos",
        )
        x += dx.reshape(2, 51) * min(0.58, 0.42 / max(abs(dx)))
        x = np.clip(x, -2.3, 2.3)
    q = x * sc
    delta = q[:, 6:].reshape(2, 15, 3)
    if posed is not None:
        return delta
    return pos + q[:, :3], R.from_rotvec(q[:, 3:6]).as_matrix() @ mats, f + delta


def between(u, v):
    u = unit(u)
    v = unit(v)
    cross = np.cross(u, v)
    return R.from_quat(np.r_[cross, 1 + u @ v]).as_matrix()


def interp(a, b, t):
    return R.from_rotvec(R.from_matrix(b @ a.T).as_rotvec() * t).as_matrix() @ a


def ik(j, a, goal, rot, side=1, guide=None, twist_share=0.85):
    s, e, w = j[[16 + side, 18 + side, 20 + side]]
    shoulder, elbow_id, collar = 16 + side, 18 + side, 13 + side
    upper = e - s
    length1 = mag(e - s)
    length2 = mag(w - e)
    dist = mag(goal - s)
    if not abs(length2 - length1) < dist < length1 + length2:
        raise ValueError("unreachable wrist")
    line = unit(goal - s)
    if guide is not None:
        upper = guide
    pole = unit(upper - (upper @ line) * line)
    proj = (length1**2 - length2**2 + dist**2) / (2 * dist)
    elbow = s + proj * line + np.sqrt(length1**2 - proj**2) * pole
    shoulder_rot = between(e - s, elbow - s) @ a[shoulder]
    fore = between(w - e, goal - elbow) @ a[elbow_id]
    # Share pronation with forearm; leave wrist flexion at the wrist.
    axis = unit(goal - elbow)
    q = R.from_matrix(rot @ fore.T).as_quat()
    twist = 2 * np.arctan2(q[:3] @ axis, q[3])
    if abs(twist) > np.pi:
        twist -= np.copysign(2 * np.pi, twist)
    fore = R.from_rotvec(axis * twist * twist_share).as_matrix() @ fore
    return np.stack([a[collar].T @ shoulder_rot, shoulder_rot.T @ fore, fore.T @ rot])


def smooth(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def refine(x, b, g, grip):
    # Contact frames, hand side and approach orientation are specific to the
    # two reviewed train clips. Do not reuse the timing on unreviewed clips.
    hs = [Hand(g[i], b[i], "R") for i in range(2)]
    for h in hs:
        prep(h)
    j, a = map(
        np.array,
        zip(*(skeleton(x[:, :, 3 * i : 3 * i + 3], b[i], g[i]) for i in range(2))),
    )
    pos, mats, f = fit(hs, grip)
    w = j[:, :, 21]
    e = j[:, :, 19]
    midpoint = gaussian_filter1d(w.mean(0), 1.2, axis=0)
    axes = gaussian_filter1d(-a[0, :, 21, :, 1] + a[1, :, 21, :, 1], 2.8, axis=0)
    along = gaussian_filter1d((w - e).mean(0), 2, axis=0)
    out = x.copy()
    for t in range(len(x)):
        if grip:
            # Slightly damp hand rotation without freezing the side-to-side effort.
            up = unit(unit(along[t]) * 0.55 + np.array([0, 0.45, 0]))
            norm = unit(unit(axes[t]) * 0.62 + unit(np.array([0.70, 0, 0.71])) * 0.38)
            forward = unit(np.cross(norm, up))
            base = np.stack([np.cross(up, forward), up, forward], axis=1)
            reach = 1.0
            spread = 0
            straight = 1.0
        else:
            if t < 10 or t > 36:
                continue
            reach = smooth((t - 10) / 8) * smooth((36 - t) / 11)
            straight = smooth((t - 10) / 7) * smooth((36 - t) / 7)
            base = ry(10) @ rx(12) @ rz(-5)
            spread = np.interp(
                t,
                [10, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 28, 30, 36],
                [450, 254, 163, 104, 64, 24, 5, 0, 0, 0, 4, 13, 23, 36, 55, 90],
            )
        for i in range(2):
            if reach == 0:
                continue
            p = out[t, :, 3 * i : 3 * i + 3]
            wrist = midpoint[t] + base @ (pos[i] + [spread * (2 * i - 1), 0, 0])
            target = wrist * reach + w[i, t] * (1 - reach)
            orientation = interp(a[i, t, 21], base @ mats[i], reach)
            goal = ik(j[i, t], a[i, t], target, orientation)
            p[[17, 19, 21]] = R.from_matrix(goal).as_rotvec()
            p[40:55] = np.stack(
                [
                    R.from_matrix(interp(aa, bb, straight)).as_rotvec()
                    for aa, bb in zip(
                        R.from_rotvec(p[40:55]).as_matrix(),
                        R.from_rotvec(f[i]).as_matrix(),
                    )
                ]
            )

    if grip:
        corrections = fit(hs, True, out[110])
        for i in range(2):
            out[:, 40:55, 3 * i : 3 * i + 3] += corrections[i]
    return out, hs
