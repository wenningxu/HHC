"""Shape-aware support on one Y=0 plane, with airborne intervals in native 30 Hz data."""

import numpy as np
from scipy.signal import find_peaks

from optimization.mesh_contact import model
from utils.interx_physical_ground import place_pair_on_mesh_ground


def foot_ids(gender):
    weights = model(str(gender)).lbs_weights
    labels = weights.argmax(1).numpy()
    return tuple(np.flatnonzero(np.isin(labels, [7 + k, 10 + k])) for k in range(2))


def foot_traces(vertices, genders):
    """Full SMPL-X pair in mm [time, 2 * V, 3]. Keep left and right separate."""
    v = vertices.reshape(len(vertices), 2, -1, 3)
    soles = []
    centers = []
    for i, gender in enumerate(genders):
        feet = [v[:, i][:, ids] for ids in foot_ids(gender)]
        soles.append([f[:, :, 1].min(1) for f in feet])
        centers.append([f.mean(1) for f in feet])
    return np.array(soles), np.array(centers)


def airborne(sole, feet, root_y, running):
    """A rise of both feet with pelvis lift, or a brief unsupported running stride."""
    low = sole.min(0)
    air = np.zeros(len(low), bool)
    peaks, _ = find_peaks(low, prominence=78, distance=12)
    for p in peaks:
        l = max(0, p - 15)
        h = min(len(low), p + 16)
        if root_y[p] - max(root_y[l:p].min(), root_y[p + 1 : h].min()) < 100:
            continue
        # Interpolate the correction across flight from the two support phases.
        l = max(l, p - 12)
        h = min(h, p + 13)
        start = p
        end = p
        while start > l and low[start] - low[l:p].min() > 14:
            start -= 1
        while end < h - 1 and low[end] - low[p + 1 : h].min() > 14:
            end += 1
        air[start + 1 : end] = True
    if running:
        speed = np.linalg.norm(np.gradient(feet[:, :, [0, 2]], axis=1), axis=2).min(0)
        for p in np.flatnonzero(speed > 13):
            l = max(0, p - 6)
            h = min(len(low), p + 7)
            if low[p] - low[l:h].min() > 14 and root_y[p] - root_y[l:h].min() > 16:
                air[max(0, p - 1) : min(len(low), p + 2)] = True
    return air


def support_curve(low, air):
    """Smooth residual root drift in mm, penalizing ground penetration.

    Only the support envelope enters the solve. No ankle rotations or horizontal
    positions change. Both feet can leave the plane together during flight.
    """
    if not np.isfinite(low).all() or np.all(air):
        raise ValueError("no valid support")
    n = len(low)
    eye = np.eye(n)
    d1 = np.diff(eye, axis=0)
    d2 = np.diff(eye, n=2, axis=0)
    q = 0.38 * d1.T @ d1 + 2.2 * d2.T @ d2
    support = (~air).astype(float)
    lift = np.linalg.solve(q + np.diag(support), support * (1.0 - low))
    # An asymmetric squared hinge protects the soles from sinking while
    # tolerating small clearance at heel/toe switches.
    for _ in range(8):
        gap = low + lift
        below = 24.0 * (gap < 0.0)
        above = 6.0 * ((gap > 4.0) & ~air)
        weights = support + below + above
        lift = np.linalg.solve(
            q + np.diag(weights), support + 4 * above - weights * low
        )
    return lift


def ground(raw, genders, vertices, captions):
    """Preserve the raw pair. Return a separate, physically grounded native motion."""
    sole, centers = foot_traces(vertices, genders)
    floor = sole.min((1, 2))
    bodies = place_pair_on_mesh_ground(
        [dict(trans=raw[:, 55, 3 * i : 3 * i + 3]) for i in range(2)], floor / 1000.0
    )
    y = raw.copy()
    masks = []
    running = any(t in " ".join(captions).lower() for t in ("run", "jog"))
    for i, person in enumerate(bodies):
        col = i * 3 + 1
        flight = airborne(sole[i], centers[i], raw[:, 55, col] * 1000, running)
        adjust = support_curve(sole[i].min(0) - floor[i], flight)
        y[:, 55, col] = person["trans"][:, 1] + adjust / 1000.0
        masks.append(flight)
    return y, np.array(masks), sole


def refit_arms(seed, grounded, b, g, events, weight=0.5, twist=0.15, balance=0.0):
    """Re-solve world wrist targets from the grounded shoulders on the same timeline."""
    from scipy.spatial.transform import Rotation as R

    from optimization.palm_events import reachable_center
    from optimization.palm_grip import ik, mag
    from optimization.strike_intent import fk

    z = seed.copy()
    z[:, 55] = grounded[:, 55]
    j, a = fk(z, b, g)
    original = fk(grounded, b, g)[0] if balance else None
    dy = (z[:, 55, [1, 4]].astype(float) - seed[:, 55, [1, 4]]) * 1000
    # Apply one shared displacement to the fitted pair in contact. Ease out
    # on each limb separately. A subsequent strike takes priority over a fade.
    correction = np.zeros((2, len(z), 2, 3))
    priority = np.zeros((2, len(z), 2))
    for pair, l, h in events:
        sides = [int(c == "R") for c in pair]
        if balance:
            from scipy.ndimage import gaussian_filter1d

            # Minimize both wrist excursions together by translating the pair.
            # Filter this shared correction, preserving relative hand velocity.
            mids = np.mean(
                [original[i, :, 20 + c] - j[i, :, 20 + c] for i, c in enumerate(sides)],
                axis=0,
            )
            mids[:, 1] += (0.5 - weight) * (dy[:, 0] - dy[:, 1])
            mids = gaussian_filter1d(mids, 2, axis=0)
        for t in range(max(0, l - 14), min(len(z), h + 14)):
            distance = max(0, l - t, t - h + 1)
            blend = 0.5 + 0.5 * np.cos(np.pi * np.clip((distance - 2) / 12, 0, 1))
            w, e, s = [
                np.stack([j[i, t, 20 + c - d] for i, c in enumerate(sides)])
                for d in (0, 2, 4)
            ]
            shared = dy[t, 0] * weight + dy[t, 1] * (1 - weight)
            target = w.copy()
            target[:, 1] += blend * (shared - dy[t])
            if balance:
                target += blend * balance * mids[t]
            reach = mag(s - e) + mag(e - w) - 0.55
            try:
                target += reachable_center(np.zeros(3), s, target, reach)
            except ValueError:
                # Nearly tangent reach spheres. A convex combination weighted
                # by their radii lies in the lens when there is an intersection.
                centers = s - target
                if mag(centers[1] - centers[0]) < reach.sum():
                    target += np.average(centers, axis=0, weights=reach[::-1])
                elif distance == 0:
                    raise
                else:
                    d = target - s
                    target = s + d * np.minimum(1.0, reach / mag(d))[:, None]
            for i, c in enumerate(sides):
                if 15 - distance > priority[i, t, c]:
                    correction[i, t, c] = target[i] - w[i]
                    priority[i, t, c] = 15 - distance
    for i, t, c in zip(*np.nonzero(priority)):
        w = 20 + c
        goal = j[i, t, w] + correction[i, t, c]
        rot = ik(j[i, t], a[i, t], goal, a[i, t, w], c, twist_share=twist)
        z[t, [w - 4, w - 2, w], 3 * i : 3 * i + 3] = R.from_matrix(rot).as_rotvec()
    return z
