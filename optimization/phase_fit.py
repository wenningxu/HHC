"""Move two palms together in the measured trajectory while smoothing each arm."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

from optimization.native_strike import blend, mesh, separate
from optimization.palm_events import reachable_center
from optimization.palm_grip import ik, mag
from optimization.strike_adjust import step
from optimization.strike_intent import fk


def soften_rotations(x, hs, l, h, width):
    """Smooth existing capture jitter as well as corrections. Fade out at both ends."""
    z = x.copy()
    t = np.arange(len(x))
    dist = np.maximum(l - t, t - h + 1)
    mask = np.clip((20 - dist) / 9, 0, 1)
    mask = mask**2 * (3 - 2 * mask)
    for i, hand in enumerate(hs):
        ids = [
            hand.wrist - 4,
            hand.wrist - 2,
            hand.wrist,
            *range(hand.start, hand.start + 15),
        ]
        sl = slice(i * 3, i * 3 + 3)
        raw = R.from_rotvec(x[:, ids, sl].reshape(-1, 3))
        rotations = raw.as_matrix().reshape(len(x), -1, 3, 3)
        # Chordal mean on SO(3), independent of axis-angle branch cuts.
        avg = gaussian_filter1d(rotations, width, axis=0, mode="nearest")
        mats = rotations + mask[:, None, None, None] * (avg - rotations)
        u, _, vt = np.linalg.svd(mats)
        u[:, :, :, -1] *= np.linalg.det(u @ vt)[:, :, None]
        ts = np.flatnonzero(mask)
        z[ts[:, None], ids, sl] = (
            R.from_matrix((u @ vt)[ts].reshape(-1, 3, 3))
            .as_rotvec()
            .reshape(len(ts), -1, 3)
        )
    return z


def carry(base, b, g, hs, event, key, alpha, share):
    """Transport a fitted pair in the smoothed common frame, not the old timing."""
    s, l, h = event
    k, pose = key
    j, a = fk(base, b, g)
    pj, pa = fk(pose[None], b, g)
    w, e, shoulder = [
        np.stack([j[i, :, hand.wrist - o] for i, hand in enumerate(hs)])
        for o in [0, 2, 4]
    ]
    old = np.stack([pj[i, 0, hand.wrist] for i, hand in enumerate(hs)])
    axes = np.stack([pa[i, 0, hand.wrist] for i, hand in enumerate(hs)])
    source = np.stack([a[i, :, hand.wrist] for i, hand in enumerate(hs)])
    # Use only the common rotation. A flip in one tracked wrist cannot open the pair.
    diff = source @ axes[:, None].transpose(0, 1, 3, 2)
    common = (
        R.from_matrix(diff.reshape(-1, 3, 3))
        .as_rotvec()
        .reshape(2, len(base), 3)
        .mean(0)
    )
    tilt = gaussian_filter1d(common, 1.4, axis=0)
    turn = R.from_rotvec(tilt[l:h] * alpha).as_matrix()
    offset = (old - old.mean(0)) @ turn.transpose(0, 2, 1)
    mid = gaussian_filter1d(w.mean(0), 1.15, axis=0)
    radius = mag(e - shoulder) + mag(w - e) - 2.0
    centers = mid.copy()
    for _ in range(3):
        for t in range(l, h):
            centers[t] = reachable_center(
                centers[t], shoulder[:, t], offset[t - l], radius[:, t]
            )
        if _ < 2:
            centers[l:h] = gaussian_filter1d(centers[l:h], 0.85, axis=0, mode="nearest")
    targets = []
    for t in range(l, h):
        p = base[t].copy()
        for i, hand in enumerate(hs):
            sl = slice(3 * i, 3 * i + 3)
            ids = [hand.wrist - 4, hand.wrist - 2, hand.wrist]
            q = ik(
                j[i, t],
                a[i, t],
                centers[t] + offset[t - l, i],
                turn[t - l] @ axes[i],
                hand.side,
                twist_share=share,
            )
            p[ids, sl] = R.from_matrix(q).as_rotvec()
            p[hand.start : hand.start + 15, sl] = pose[hand.start : hand.start + 15, sl]
        targets.append((s, t, p))
    return targets


def correct_contacts(z, b, g, hs, l, h):
    # Pose blend shapes and skinning change the palm curvature during a hold.
    # Correct sub-millimetre residuals on actual triangles before solving entry/exit.
    pending = np.arange(l, h)
    for _ in range(7):
        if not len(pending):
            break
        j, a = fk(z[pending], b, g)
        vertices = mesh(z[pending], hs)
        active = []
        for q, t in enumerate(pending):
            wrist = np.stack([j[i, q, hand.wrist] for i, hand in enumerate(hs)])
            correction = step([v[q] for v in vertices], hs, wrist)
            if correction is None:
                continue
            active.append(t)
            for i, hand in enumerate(hs):
                w = hand.wrist
                shift = correction[i, :3]
                rot = R.from_rotvec(0.021 * correction[i, 3:]).as_matrix() @ a[i, q, w]
                adj = ik(
                    j[i, q], a[i, q], wrist[i] + shift, rot, hand.side, twist_share=0.0
                )
                z[t, [w - 4, w - 2, w], i * 3 : i * 3 + 3] = R.from_matrix(
                    adj
                ).as_rotvec()
        pending = np.array(active, dtype=int)
    return z


def solve(x, b, g, hs, event, key, params):
    width, rotation, share, weight, margin, forearm = params
    s, l, h = event
    base = soften_rotations(x, hs, l, h, width)
    poses = carry(base, b, g, hs, event, key, rotation, share)
    z = base.copy()
    for _, t, p in poses:
        z[t] = p
    correct_contacts(z, b, g, hs, l, h)
    y = blend(base, [(s, t, z[t]) for t in range(l, h)], 12)
    locked = {(i, s[i], t) for t in range(l, h) for i in range(2)}
    y = separate(
        y,
        b,
        g,
        hs,
        event,
        locked,
        18,
        fk(base, b, g)[0],
        weight,
        forearm,
        margin,
        0,
        125.0,
    )
    return y


def bridge(y, hs, event, width):
    """Cut spurious turns after IK without losing any locked contact sample."""
    _, l, h = event
    out = y.copy()
    ts = np.arange(len(y))
    dist = np.maximum(l - ts, ts - h + 1)
    # Smooth the release as well as the edited-to-original seam. Inclusive
    # weighted local means avoid the rotation-vector wraparound.
    ramp = np.clip((22 - dist) / 6, 0, 1) * np.clip(dist / 3, 0, 1)
    for i, hand in enumerate(hs):
        sl = slice(i * 3, i * 3 + 3)
        ids = [
            hand.wrist - 4,
            hand.wrist - 2,
            hand.wrist,
            *range(hand.start, hand.start + 15),
        ]
        mats = (
            R.from_rotvec(y[:, ids, sl].reshape(-1, 3))
            .as_matrix()
            .reshape(len(y), -1, 3, 3)
        )
        avg = gaussian_filter1d(mats, width, axis=0, mode="nearest")
        u, _, vt = np.linalg.svd(mats + ramp[:, None, None, None] * (avg - mats))
        u[:, :, :, -1] *= np.linalg.det(u @ vt)[:, :, None]
        use = np.flatnonzero(ramp)
        out[use[:, None], ids, sl] = (
            R.from_matrix((u @ vt)[use].reshape(-1, 3, 3))
            .as_rotvec()
            .reshape(len(use), -1, 3)
        )
    return out


def smooth_wings(y, hs, event, b, g, width, amount):
    """Correct discontinuities beyond the impact without re-opening the palms."""
    s, l, h = event
    z = bridge(y, hs, event, width)
    j, a = fk(z, b, g)
    p = fk(y, b, g)[0]
    z = y.copy()
    for i, hand in enumerate(hs):
        w = hand.wrist
        sl = slice(3 * i, 3 * i + 3)
        window = np.arange(max(0, l - 20), min(len(y), h + 20))
        dist = np.maximum(l - window, window - h + 1)
        free = np.flatnonzero((dist >= 1) & (dist < 17))
        d2 = np.diff(np.eye(len(window)), n=2, axis=0)
        q = d2.T @ d2
        pos = p[i, window, w]
        delta = np.linalg.solve(
            np.eye(len(free)) + amount * q[np.ix_(free, free)],
            -amount * (q @ pos)[free],
        )
        for idx, dp in zip(free, delta):
            t = window[idx]
            if dist[idx] <= 3:
                continue
            goal = pos[idx] + dp * min(1.0, (dist[idx] - 3) / 3)
            shoulder, elbow, wrist = j[i, t, [w - 4, w - 2, w]]
            limit = mag(elbow - shoulder) + mag(wrist - elbow) - 0.2
            goal = shoulder + (goal - shoulder) * min(1.0, limit / mag(goal - shoulder))
            inner = ik(j[i, t], a[i, t], goal, a[i, t, w], hand.side, twist_share=0.0)
            z[t, [w - 4, w - 2, w], sl] = R.from_matrix(inner).as_rotvec()
    return z
