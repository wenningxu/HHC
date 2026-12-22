"""Estimate sustained grasp intervals on the native, grounded motion."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from optimization.contact_phase import runs
from optimization.palm_grip import mag


def support_interval(dist, speed):
    sm = gaussian_filter1d(dist.astype(float), 1.2)
    bound = np.clip(np.percentile(sm, 10) + 57, 68, 105)
    stable = (sm <= bound) & (speed < 24.0)
    for ids in runs(~stable):
        if (
            ids[0] > 0
            and ids[-1] < len(dist) - 1
            and len(ids) <= 7
            and max(sm[ids]) < bound + 24
        ):
            stable[ids] = True
    return [[int(i[0]), int(i[-1] + 1)] for i in runs(stable) if len(i) >= 6]


def traces(v, j, source, hand, arm, actor, side):
    p = v[:, actor, source.ids[source.core]].mean(1)
    wrist = j[1 - actor, :, 20 + side]
    elbow = j[1 - actor, :, 18 + side]
    axis = wrist - elbow
    ratio = ((p - elbow) * axis).sum(1) / mag(axis) ** 2
    speed = mag(np.gradient(gaussian_filter1d(p - wrist, 1.2, axis=0), axis=0))

    def nearest(s):
        return np.array(
            [cKDTree(q).query(a)[0] for a, q in zip(p, v[:, 1 - actor, s.ids])]
        )

    dh, da = nearest(hand), nearest(arm)
    return {
        "hand": dh.round(2).tolist(),
        "arm": da.round(2).tolist(),
        "ratio": ratio.round(3).tolist(),
        "speed": speed.round(2).tolist(),
        "hand_runs": support_interval(dh, speed),
        "arm_runs": support_interval(da, speed),
    }
