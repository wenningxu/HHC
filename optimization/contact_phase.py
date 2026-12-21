"""Caption-first contact selection and native-motion phase inference at 30 Hz."""

import re

import numpy as np
from scipy.ndimage import gaussian_filter1d

from optimization.palm_grip import mag


def meaning(captions):
    """One vote per description. Mixed actions are ordered, not mutually exclusive."""
    palm = r"\b(?:high[ -]?fiv\w*|clap\w*|palm slaps?)\b"
    grip = r"\b(?:handshakes?|shak\w* (?:each other.s )?hands?|grabs?)\b"

    def votes(pattern):
        return sum(bool(re.search(pattern, t, re.I)) for t in captions)

    p, g = votes(palm), votes(grip)
    mixed = sum(bool(re.search(palm + ".*" + grip, t, re.I)) for t in captions)
    mode = "highfive"
    reason = "击掌"
    if mixed >= 2:
        mode, reason = "sequence", "击掌后握手转身"
    elif g >= 2:
        mode, reason = "grip", "握手" if not p else "握手与击掌描述冲突"
    elif votes("fist bump|clenches"):
        mode, reason = "uncertain", "击掌与碰拳描述冲突"
    elif p < 2 and votes("block|pressur|pushes with"):
        mode, reason = "uncertain", "阻挡、推手与击掌的顺序待核"
    elif p < 2:
        mode, reason = "uncertain", "击掌证据不足"
    elif votes("hug|embrace"):
        mode, reason = "sequence", "击掌后拥抱"
    elif votes("three high"):
        reason = "连续三次击掌"
    elif votes("in turn|continuously high"):
        reason = "左右交替击掌"
    elif votes("above and the other|elevated position"):
        reason = "上下相向击掌"
    elif votes("side high|from the right side"):
        reason = "侧向击掌"

    return dict(kind=mode, label=reason, palm=p, grip=g)


def features(palms, normals, wrists):
    delta = palms[1] - palms[0]
    speed = mag(np.gradient(gaussian_filter1d(delta, 1, axis=0), axis=0))
    angle = np.degrees(np.arccos((-normals[0] * normals[1]).sum(1).clip(-1, 1)))
    return np.column_stack(
        [
            mag(delta),
            speed,
            angle,
            mag(wrists[1] - wrists[0]),
            mag(np.gradient(palms.mean(0), axis=0)),
        ]
    )


def runs(mask):
    ids = np.flatnonzero(mask)
    return [t for t in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1) if len(t)]


def phase(trace, hint, lower, upper):
    """The reviewed point selects an encounter, never its duration.
    Bridge short tracking dropouts only while the hands remain close.
    """
    gap, speed, angle, wrist, common = trace.T
    t = np.arange(len(gap))
    zone = (t >= lower) & (t < upper)
    near = zone & (gap < 210) & (wrist < 265)

    # Require a real approach, not a pause at the start with both hands idle.
    def approach(k):
        left = gap[max(0, k - 22) : k + 1]
        return left.max() - gap[k] > 85 and np.max(speed[max(0, k - 16) : k + 1]) > 26

    score = gap + angle * 0.92 + np.abs(t - hint) * 6.0
    score = np.where((gap > 200) | (angle > 90), score + 90, score)
    candidates = np.flatnonzero(zone & (abs(t - hint) <= 9))
    if not len(candidates):
        return None
    k = int(candidates[np.argmin(score[candidates])])
    stable = near & (speed <= 23) & ((angle < 87) | ((wrist < 153) & (angle < 120)))
    for g in runs(~stable):
        if (
            len(g) <= 2
            and g[0] > 0
            and g[-1] < len(t) - 1
            and near[g].all()
            and max(speed[g]) < 35
        ):
            stable[g] = True
    choices = []
    for g in runs(stable):
        if len(g) < 5 or min(abs(g - hint)) > 7:
            continue
        l, h = int(g[0]), int(g[-1] + 1)
        if not approach(l) or min(angle[max(0, l - 4) : h]) > 83:
            continue
        if np.median(speed[g]) > 21 or np.median(gap[g]) > 190:
            continue
        # Locate the incoming strike immediately before hands start moving together.
        start = l
        while (
            start > max(lower, l - 4)
            and near[start - 1]
            and angle[start - 1] < 88
            and gap[start - 1] < max(130, gap[l] + 20)
        ):
            start -= 1
        entry = np.arange(max(lower, l - 4), l + 1)
        fit = int(entry[np.argmin(score[entry])])
        if (
            near[fit]
            and gap[fit] <= gap[l] + 12
            and angle[fit] < 70
            and np.max(gap[fit : l + 1]) < 190
        ):
            start = min(start, fit)
        # In a ballistic crossing only the last incoming frame is an impact.
        if speed[start] > 170 and start + 1 < l and gap[start + 1] < gap[start]:
            start += 1
        choices.append((min(abs(g - hint)), start, h, l))
    if choices:
        _, l, h, lock = min(choices)
        return l, h, lock
    if (
        gap[k] > 235
        or angle[k] > 100
        or max(speed[max(lower, k - 8) : min(upper, k + 9)]) < 26
    ):
        return None
    # A fast crossing can spend just one sample near the impact.
    bound = min(195, max(95, gap[k] + 36))
    ok = near & (gap <= bound) & (angle < 94) & (abs(t - k) <= 5)
    ok[k] = True
    ids = next(g for g in runs(ok) if k in g)
    return int(ids[0]), int(ids[-1] + 1), None
