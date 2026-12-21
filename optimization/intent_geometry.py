"""Resolve the two semantic regions against existing R75 mesh labels on an unedited clip."""

import pickle
from functools import lru_cache
from pathlib import Path

import igl
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from utils.paramUtil import CANDIDATES

BILATERAL = {"hand": 20, "arm": 18, "leg": 4, "foot": 7, "shoulder": 16}
CENTRAL = {
    "neck": 12,
    "head": 15,
    "chest": 9,
    "back": 9,
    "butt": 0,
    "waist": 3,
    "stomach": 3,
}


@lru_cache(None)
def region_map():
    with Path("body_models/flickrci3ds_r75_rid_to_smplx_vid.pkl").open("rb") as f:
        return pickle.load(f)


def options(part):
    if part in CENTRAL:
        return [(part, CENTRAL[part])]
    return [
        (side + " " + ("hand (palm)" if part == "hand" else part), BILATERAL[part] + i)
        for i, side in enumerate(("left", "right"))
    ]


@lru_cache(None)
def region(label):
    return np.unique(np.concatenate([region_map()[r] for r in CANDIDATES[label]]))


def distances(v, labels):
    # Downsample only the coarse search. Keep the full sequence to retain brief strikes.
    ids = [region(k) for k in labels]
    u, w = [v[:, i, a[:: max(1, len(a) // 160)]] for i, a in enumerate(ids)]
    if u.shape[1] > w.shape[1]:
        u, w = w, u
    out = []
    for a, b in zip(u, w):
        if len(a) > 600 or len(b) > 600:
            raise ValueError("unexpected region sampling")
        d = cKDTree(b).query(a)[0]
        out.append(np.partition(d, 4)[:5].mean())
    return np.array(out)


def interval(trace):
    sm = gaussian_filter1d(trace, 0.85)
    k = int(np.argmin(sm))
    near = sm <= sm[k] + max(12, min(35, 0.25 * sm[k] + 12))
    l = k
    h = k + 1
    while l > 0 and near[l - 1]:
        l -= 1
    while h < len(near) and near[h]:
        h += 1
    return l, h, k


def local_patch(v, faces, labels):
    """Project onto real triangles. Return a material point on each mesh via global indices."""
    ids = [region(k) for k in labels]
    hits = []
    for i in (0, 1):
        tri_mask = np.isin(faces, ids[1 - i]).all(1)
        candidate = np.flatnonzero(tri_mask)
        if not len(candidate):
            continue
        d2, f, p = igl.point_mesh_squared_distance(
            v[i, ids[i]].astype(float),
            v[1 - i].astype(float),
            faces[candidate].astype("i"),
        )
        d = np.sqrt(np.maximum(0, d2))
        # Require a local neighbourhood so that one intersecting tip does not dominate.
        pick = np.argmin(d)
        src = v[i, ids[i]]
        nearby = np.flatnonzero(np.linalg.norm(src - src[pick], axis=1) < 35)
        local = nearby[np.argsort(d[nearby])[:8]]
        q = local[len(local) // 2]
        fi = int(candidate[f[q]])
        tri = faces[fi]
        a, b, c = v[1 - i, tri].astype(float)
        uv = np.linalg.lstsq(np.stack([b - a, c - a], axis=1), p[q] - a, rcond=None)[0]
        weights = np.r_[1 - uv.sum(), uv]
        if (
            np.min(weights) < -1e-4
            or np.linalg.norm(weights @ v[1 - i, tri] - p[q]) > 0.01
        ):
            raise ValueError("bad projection")
        hits.append(
            dict(
                source=i,
                vertex=int(ids[i][q]),
                patch=ids[i][local].tolist(),
                face=fi,
                triangle=tri.tolist(),
                barycentric=weights.tolist(),
                gap_mm=float(d[q]),
                min_mm=float(d.min()),
                support=len(local),
                median_mm=float(np.median(d[local])),
            )
        )
    return min(hits, key=lambda h: h["median_mm"])


def locate(vertices, faces, parts, tags):
    """No timing mask, event hand, or class identifier is used to select the result."""
    candidates = {}
    for a in options(parts[0]):
        for b in options(parts[1]):
            for swap in [False, True]:
                order = [b, a] if swap else [a, b]
                labels = tuple(o[0] for o in order)
                if labels in candidates:
                    continue
                trace = distances(vertices, labels)
                l, h, k = interval(trace)
                cost = float(np.mean(np.sort(trace[l:h])[:4]))
                candidates[labels] = dict(
                    regions=labels,
                    keys=[o[1] for o in order],
                    swapped=swap,
                    score=cost,
                    trace=trace,
                    span=[l, h],
                    frame=k,
                )
    ranked = sorted(candidates.values(), key=lambda x: x["score"])
    best = ranked[0]
    best["role_ambiguous"] = parts[0] == parts[1] and tags[0] != tags[1]
    best["runner_up"] = (
        {k: ranked[1][k] for k in ("regions", "score", "frame")}
        if len(ranked) > 1
        else None
    )
    best["trace"] = best["trace"].round(2).tolist()
    best["patch"] = local_patch(vertices[best["frame"]], faces, best["regions"])
    return best
