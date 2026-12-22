"""Audit contact footprints separately from the scalar used by the pair solver."""

from dataclasses import dataclass

import igl
import numpy as np

from optimization.intent_geometry import region
from optimization.mesh_contact import model
from optimization.palm_grip import mag, unit
from tools.trace_interx_regions import LABELS


@dataclass
class Surface:
    ids: np.ndarray
    faces: np.ndarray
    core: np.ndarray
    back: np.ndarray
    digit: np.ndarray
    target: np.ndarray


def anatomy(gender, code, hand=None):
    """Use R75 for body regions, separating the hand and arm at the wrist."""
    body = model(str(gender))
    weights = body.lbs_weights.numpy().argmax(1)
    digit = np.full(len(weights), -1)
    back = core = np.array([], dtype=int)
    if code in "LR":
        h = hand
        ids = h.ids[h.active]
        palm = region(LABELS[code])
        dorsal = region(LABELS[code].replace("(palm)", "(back)"))
        core = h.ids[h.palm]
        back = np.setdiff1d(np.intersect1d(h.ids[h.part == 0], dorsal), palm)
        inner = np.setdiff1d(palm, dorsal)
        volar = np.isin(h.ids, inner) & (h.part > 0)
        digit[h.ids[volar]] = h.part[volar]
    elif code in "ab":
        side = int(code == "b")
        ids = np.where(np.isin(weights, [16 + side, 18 + side]))[0]
    else:
        ids = region(LABELS[code])
    mask = np.zeros(len(weights), bool)
    mask[ids] = True
    faces = body.faces[mask[body.faces].all(1)].astype("i")
    if code not in "LR":
        core = ids
    return Surface(ids, faces, np.isin(ids, core), np.isin(ids, back), digit[ids], mask)


def attributes(v, faces):
    tri = v[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    a = mag(n) / 6.0
    normal = np.stack(
        [np.bincount(faces.ravel(), np.repeat(w, 3), len(v)) for w in n.T], axis=1
    )
    area = np.bincount(faces.ravel(), np.repeat(a, 3), len(v))
    return normal / np.maximum(1e-10, mag(normal))[:, None], area


def opposition(normals, groups):
    if len(np.unique(groups)) < 2:
        return 0.0
    vec = []
    for group in np.unique(groups):
        n = normals[groups == group].mean(0)
        if mag(n) > 0.2:
            vec.append(unit(n))
    if len(vec) < 2:
        return 0.0
    mat = np.stack(vec)
    return float(np.degrees(np.arccos((mat @ mat.T).min().clip(-1, 1))))


def evidence(p, q, source, target, attrs, allfaces, tol=5.0):
    """Measure the nearest actual skin. Reject a nearby target obscured by other anatomy."""
    ids = source.ids
    points = p[ids]
    low, high = points.min(0) - 120, points.max(0) + 120
    inside = np.ones(len(q), bool)
    for ax in range(3):
        inside &= (q[:, ax] >= low[ax]) & (q[:, ax] <= high[ax])
    nearfaces = allfaces[inside[allfaces].any(1)]
    # Include the complete intended patch even for large gaps.
    faces = np.concatenate(
        [nearfaces[~target.target[nearfaces].all(1)], target.faces]
    ).astype("i")
    dist2, idx, proj = igl.point_mesh_squared_distance(points, q, faces)
    tri = faces[idx]
    u, v, w = q[tri].transpose(1, 0, 2)
    n = unit(np.cross(v - u, w - u))
    normal, area = attrs
    area = area[ids]
    gap = np.sqrt(dist2)
    signed = np.where(((points - proj) * n).sum(1) < 0, -gap, gap)
    aim = target.target[tri].sum(1) >= 2
    facing = (normal[ids] * n).sum(1) < -0.25
    touch = (gap <= tol) & aim & facing
    palm = source.core
    digit = source.digit
    pads = [(digit == k) & touch for k in range(1, 6)]
    supported = [m.sum() >= 2 for m in pads]
    use = touch & ((digit > 0) | palm)
    span = opposition(n[use], np.where(palm, 0, digit)[use])
    if not aim[palm].any() or gap[palm & aim].min() > tol:
        closest = np.sqrt(
            igl.point_mesh_squared_distance(points[palm], q, target.faces)[0].min()
        )
    else:
        closest = gap[palm & aim].min()
    return {
        "palm_mm": round(float(closest), 2),
        "palm_n": int((touch & palm).sum()),
        "coverage": round(float(area[touch & palm].sum() / area[palm].sum() * 100), 2),
        "back_n": int((touch & source.back).sum()),
        "fingers": int(sum(supported)),
        "thumb": bool(supported[-1]),
        "arc": round(span, 1),
        "depth": round(float(-min(0, signed[aim].min(initial=0))), 2),
        "area": round(float(area[touch].sum()), 1),
        "inner_mm2": round(float(area[use].sum()), 1),
    }
