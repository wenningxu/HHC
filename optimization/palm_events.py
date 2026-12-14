"""Fit the main contact event using the existing Inter-X contact timing mask."""

from itertools import product

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

from optimization.mesh_contact import Hand
from optimization.palm_grip import fit, ik, interp, mag, prep, skeleton, smooth, unit


def detect(x, b, g, mask, grip):
    j, a = map(
        np.array,
        zip(*(skeleton(x[:, :, i * 3 : i * 3 + 3], b[i], g[i]) for i in range(2))),
    )
    options = []
    for s in product((0, 1), repeat=2):
        if grip and s[0] != s[1]:
            continue
        w, e, _h = [
            np.stack([j[i, :, k + s[i]] for i in range(2)]) for k in (20, 18, 16)
        ]
        n = np.stack([-a[i, :, 20 + s[i], :, 1] for i in range(2)])
        finger = np.stack([a[i, :, 20 + s[i], :, 0] * (1 - 2 * s[i]) for i in range(2)])
        palm = w + 60 * finger + 24 * n
        d = mag(w[1] - w[0])
        pd = mag(palm[1] - palm[0])
        if grip:
            err = (
                abs(d - 120)
                + 0.55 * np.maximum(150 - (w - e)[:, :, 1], 0).sum(0)
                + 0.25 * abs(e[0, :, 1] - e[1, :, 1])
                + 0.24 * pd
            )
            err = gaussian_filter1d(err, 3)
            t = np.flatnonzero(mask)
            if not len(t):
                continue
            k = t[np.argmin(err[t])]
            score = np.median(err[t]) * 0.6 + 0.4 * err[k]
        else:
            err = (
                pd
                + 0.26 * abs(d - 76)
                + 18 * mag(n[0] + n[1])
                + 15 * mag(finger[0] - finger[1])
                + np.maximum(0.28 - finger[:, :, 1], 0).sum(0) * 30
            )
            t = np.flatnonzero(
                mask & (np.arange(len(x)) >= 4) & (np.arange(len(x)) < len(x) - 4)
            )
            if not len(t):
                continue
            k = t[np.argmin(err[t])]
            score = err[k]
        options.append(
            (
                round(float(score), 1),
                "".join("LR"[i] for i in s),
                int(k),
                round(float(d[k])),
                round(float(pd[k])),
                int(np.median(d[t])),
            )
        )
    return sorted(options), j, a


def select_events(options, mask, grip):
    if not options:
        return []
    score, hands, k, dist, pd, _ = options[0]
    if dist > 310 or pd > 245:
        return []
    if grip:
        runs = np.split(
            np.flatnonzero(mask), np.flatnonzero(np.diff(np.flatnonzero(mask)) > 1) + 1
        )
        run = max(runs, key=len)
        if len(run) < 12:
            return []
        return [(hands, int(run[0]), int(run[-1]) + 1)]
    events = [(hands, k - 1, k + 2)]
    for score2, other, l, d2, p2, _ in options[1:]:
        if (
            all(a != b for a, b in zip(hands, other))
            and abs(k - l) <= 5
            and d2 < 240
            and p2 < 170
            and score2 < score + 95
        ):
            events.append((other, l - 1, l + 2))
    return events


def reachable_center(center, shoulders, offsets, radius):
    # Project onto the intersection of the two reach balls, preserving relative pose.
    for _ in range(24):
        for i in range(2):
            d = center + offsets[i] - shoulders[i]
            if mag(d) > radius[i]:
                center = center - d * (1 - radius[i] / mag(d))
        if (mag(center + offsets - shoulders) <= radius + 0.01).all():
            return center
    raise ValueError("unreachable pair")


def orientation(n, up):
    forward = unit(np.cross(n, up))
    return np.stack([np.cross(up, forward), up, forward], axis=1)


def drive(x, b, g, j, a, event, grip, prior=None):
    hands, lo, hi = event
    hs = [Hand(g[i], b[i], s) for i, s in enumerate(hands)]
    for h in hs:
        prep(h)
    if prior is None:
        pos, mats, f = fit(hs, grip)
    else:
        corrected = []
        for i, h in enumerate(hs):
            pose = prior[i][0]
            rot = prior[i][1]
            corrected.append(InPose(h, pose, rot))
        pos, mats, f = fit(corrected, grip, context=True)
    w, e, shoulder = [
        np.stack([j[i, :, k + h.side] for i, h in enumerate(hs)]) for k in (20, 18, 16)
    ]
    normals = np.stack([-a[i, :, h.wrist, :, 1] for i, h in enumerate(hs)])
    axes = gaussian_filter1d(normals[0] - normals[1], 2.8, axis=0)
    mid = gaussian_filter1d(w.mean(0), 1.1, axis=0)
    center = (lo + hi) // 2
    vertical = np.array([0.0, 1.0, 0.0])
    if grip:
        sign = 2 * hs[0].side - 1
        fore = gaussian_filter1d((w - e).mean(0), 2, axis=0)
        direction = gaussian_filter1d(shoulder[1] - shoulder[0], 3, axis=0)
        up = unit(unit(fore) * 0.55 + vertical * 0.45)
        lateral = unit(np.cross(up, direction)) * sign
        n = unit(axes / np.maximum(0.5, mag(axes)[:, None]) * 0.37 + lateral * 0.63)
    else:
        k = center
        fingers = np.stack(
            [a[i, k, h.wrist, :, 0] * (1 - 2 * h.side) for i, h in enumerate(hs)]
        )
        u = unit(vertical * 0.7 + 0.3 * fingers.mean(0))
        # Forearm approach and palm opposition inform the strike plane.
        approach = unit(e[1, k] - e[0, k])
        axis = unit(
            0.48 * approach
            + 0.37 * axes[k] / max(0.5, mag(axes[k]))
            + 0.15 * unit(shoulder[1, k] - shoulder[0, k])
        )
        base = orientation(axis, u)
    out = x.copy()
    start, stop = max(0, lo - 7), min(len(x), hi + 7)
    if prior is None:
        start, stop = center, center + 1
    rotations = []
    for t in range(start, stop):
        dt = max(lo - t, t - hi + 1, 0)
        blend = float(smooth(1 - dt / 8))
        straight = float(smooth((8 - dt) / 6))
        orient = float(smooth((8 - dt) / 6))
        spread = 0.0
        if grip:
            base = orientation(n[t], up[t])
            spread = 0.0
        else:
            spread = (
                min(max(0.0, (mag(w[0, t] - w[1, t]) - 64) * 0.5), dt * 36)
                + min(43, dt * 12)
                if dt
                else 0.0
            )
        offsets = (pos + np.array([[-spread, 0, 0], [spread, 0, 0]])) @ base.T
        radius = mag(e[:, t] - shoulder[:, t]) + mag(w[:, t] - e[:, t]) - 0.7
        if grip:
            # Slide along the separation vector before returning to source.
            offsets *= 1 + 0.14 * min(dt, 3)
        targets = blend * (mid[t] + offsets) + (1 - blend) * w[:, t]
        common = reachable_center(np.zeros(3), shoulder[:, t], targets, radius)
        for i, h in enumerate(hs):
            p = out[t, :, 3 * i : 3 * i + 3]
            wrist = targets[i] + common
            goal = interp(a[i, t, h.wrist], base @ mats[i], orient)
            if t == center:
                rotations.append(goal)
            p[[16 + h.side, 18 + h.side, h.wrist]] = R.from_matrix(
                ik(j[i, t], a[i, t], wrist, goal, h.side)
            ).as_rotvec()
            ids = slice(h.start, h.start + 15)
            rot = R.from_rotvec(p[ids])
            delta = (R.from_rotvec(f[i]) * rot.inv()).as_rotvec()
            p[ids] = (R.from_rotvec(delta * straight) * rot).as_rotvec()
    if prior is None:
        return drive(
            x,
            b,
            g,
            j,
            a,
            event,
            grip,
            [(out[center, :, 3 * i : 3 * i + 3], rotations[i]) for i in range(2)],
        )
    times = np.arange(len(x))
    if grip:
        knots = np.unique([lo, (lo + center) // 2, center, (center + hi) // 2, hi - 1])
        adjustments = np.stack([fit(hs, True, out[t], context=True) for t in knots])
        correction = PchipInterpolator(knots, adjustments)(np.clip(times, lo, hi - 1))
    else:
        correction = fit(hs, False, out[center], context=True)[None]
    weight = smooth(1 - np.maximum(0, np.maximum(lo - times, times - hi + 1)) / 7)
    for i, h in enumerate(hs):
        out[:, h.start : h.start + 15, 3 * i : 3 * i + 3] += (
            weight[:, None, None] * correction[:, i]
        )
    if not np.isfinite(out).all():
        raise ValueError("nonfinite pose")
    return out, hs


class InPose:
    """Keep body pose correctives while linearizing finger shape in the wrist frame."""

    def __init__(self, h, pose, rotation):
        self.hand = h
        self.pose = torch.tensor(pose, dtype=torch.double)
        self.rotation = torch.tensor(rotation, dtype=torch.double)

    def __getattr__(self, key):
        return getattr(self.hand, key)

    def __call__(self, p):
        posed = self.pose.repeat(len(p), 1, 1)
        ids = slice(self.start, self.start + 15)
        posed[:, ids] = p[:, ids]
        v, j = self.hand(posed)
        origin = j[:, self.wrist : self.wrist + 1]
        return (v - origin) @ self.rotation + origin, j
