"""Infer intervals and fit simultaneous surface contacts on native SMPL-X sequences."""

from functools import lru_cache

import igl
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

from optimization.contact_phase import features, phase, runs
from optimization.contact_retry import get_hands
from optimization.intent_geometry import distances, region
from optimization.mesh_contact import model
from optimization.native_strike import mesh
from optimization.strike_intent import fk


def spans(d, taps):
    """Half-open runs. Require a return towards the partner for a second tap."""
    sm = gaussian_filter1d(d, 0.7)
    k = int(sm.argmin())
    if sm[k] > (245 if taps else 155):
        return []
    if taps:
        peaks = find_peaks(-sm, prominence=13, distance=5)[0]
        ids = sorted({k, *[int(i) for i in peaks if sm[i] < max(65, sm[k] + 47)]})
        intervals = []
        for n, t in enumerate(ids):
            lo = (ids[n - 1] + t) // 2 + 1 if n else 0
            hi = (ids[n + 1] + t) // 2 + 1 if n + 1 < len(ids) else len(sm)
            a = t
            b = t + 1
            while a > lo and sm[a - 1] < sm[t] + 15:
                a -= 1
            while b < hi and sm[b] < sm[t] + 15:
                b += 1
            intervals.append([a, b])
        return intervals
    bound = max(44, sm[k] + 27)
    near = sm < bound
    for r in runs(~near):
        if len(r) <= 4 and r[0] and r[-1] < len(sm) - 1 and max(sm[r]) < bound + 24:
            near[r] = True
    return [[int(r[0]), int(r[-1]) + 1] for r in runs(near) if len(r) >= 4 or k in r]


def infer(x, b, g, v, pair, labels):
    d = distances(v, labels)
    if pair.endswith("!"):
        hs = get_hands(b, g, pair[:2])
        j, a = fk(x, b, g)
        palms = np.stack([u[:, h.palm].mean(1) for u, h in zip(mesh(x, hs), hs)])
        normals = np.stack([-a[i, :, h.wrist, :, 1] for i, h in enumerate(hs)])
        wrists = np.stack([j[i, :, h.wrist] for i, h in enumerate(hs)])
        tr = features(palms, normals, wrists)
        k = int(np.argmin(tr[:, 0] + 0.92 * tr[:, 2]))
        p = phase(tr, k, 0, len(x))
        if p:
            lo, hi, hold = p
            if hold is None:
                # At high relative speed a center-distance threshold can
                # include a frame whose actual hand surfaces are still far apart.
                core = lo + int(d[lo:hi].argmin())
                while lo < core and d[lo] > d[core] + 65 and d[lo] - d[lo + 1] > 75:
                    lo += 1
                while (
                    hi > core + 1
                    and d[hi - 1] > d[core] + 65
                    and d[hi - 1] - d[hi - 2] > 75
                ):
                    hi -= 1
            return [[int(lo), int(hi)]], k, d
    return spans(d, pair.endswith("*")), int(np.argmin(d)), d


@lru_cache(None)
def patch(label):
    ids = region(label)
    faces = model("male").faces
    valid = faces[np.isin(faces, ids).all(1)]
    return ids, np.searchsorted(ids, valid).astype("i")


@lru_cache(None)
def influences(gender):
    m = model(gender)
    weights = m.lbs_weights.numpy().copy()
    for i in range(54, 0, -1):
        weights[:, int(m.parents[i])] += weights[:, i]
    return weights


def closest(v, labels):
    """Closest patch or deepest supported intersection, in both directions."""
    (ia, fa), (ib, fb) = map(patch, labels)
    a, b = v[0, ia].astype(float), v[1, ib].astype(float)

    def direction(p, q, faces, ids, other, body):
        d2, tid, pt = igl.point_mesh_squared_distance(p, q, faces)
        tri = faces[tid]
        o, x, y = q[tri].transpose(1, 0, 2)
        normal = np.cross(x - o, y - o)
        signed = np.sqrt(d2)
        test = np.flatnonzero((((p - pt) * normal).sum(1) < 0) & (signed < 95))
        if len(test):
            # A point behind an open patch can be OUTSIDE the other side of a
            # finger. Check the closest triangle on the rest of the body too.
            probes = p[test]
            lo, hi = probes.min(0) - 100, probes.max(0) + 100
            inside = np.ones(len(body), bool)
            for axis in range(3):
                inside &= (body[:, axis] >= lo[axis]) & (body[:, axis] <= hi[axis])
            full = model("male").faces
            local = full[inside[full[:, 0]] | inside[full[:, 1]] | inside[full[:, 2]]]
            if len(local):
                dist, idx, proj = igl.point_mesh_squared_distance(
                    probes, body.astype(float), local.astype("i")
                )
                t0, t1, t2 = body[local[idx]].transpose(1, 0, 2)
                inward = ((probes - proj) * np.cross(t1 - t0, t2 - t0)).sum(1) < 0
                hit = test[inward & (np.sqrt(dist) + 0.2 >= signed[test])]
                signed[hit] *= -1
        k = int(np.argmin(signed))
        n = (
            (p[k] - pt[k]) / signed[k]
            if abs(signed[k]) > 1e-6
            else normal[k] / max(np.linalg.norm(normal[k]), 1e-8)
        )
        return signed[k], n, p[k], pt[k], ids[k], other[tri[k, 0]]

    u = direction(a, b, fb, ia, ib, v[1])
    d, n, p, q, i, j = direction(b, a, fa, ib, ia, v[0])
    return u if u[0] <= d else (d, -n, q, p, j, i)


def chains(r, lead):
    """Joint mobilities. Preserve passive targets, seated supports and planted legs."""
    pair = r["pair"][:2]
    for i, c in enumerate(pair):
        passive = lead not in ("=", str(i + 1))
        other = pair[1 - i]
        scale = 0.42 if passive else 1.0
        if c in "LRab":
            side = int(c in "Rb")
            if c in "ab" and other in "LR":
                scale *= 0.28
            if not passive and min(r["d"]) > 90:
                for j in (3, 6, 9):
                    yield (i, j), 0.24
            for j, w in [(13, 0.32), (16, 0.85), (18, 1.0), (20, 0.8)]:
                if j < 20 or c in "LR":
                    yield (i, j + side), scale * w
        elif c in "fg" or (
            c in "uv" and not passive and r["pair"].endswith("*") and other == "D"
        ):
            if passive:
                continue
            side = int(c in "gv")
            for j in (1, 4, 7):
                yield (i, j + side), 0.65
        elif other not in "LRabuvfgD" and c not in "Duv":
            for j in (3, 6, 9, 12, 15):
                if j < 12 or c == "H":
                    yield (i, j), scale * (0.35 if j < 12 else 0.56)
            if c in "st":
                yield (i, 13 + int(c == "t")), scale * 0.65


def contacts(report):
    for r in report["tracks"]:
        for lo, hi in r["spans"]:
            for t in range(lo, hi):
                yield t, r


def filter_delta(target, weight):
    """Smooth joint corrections through approach, contact and release in local coordinates."""
    eye = np.eye(len(target))
    d1 = np.diff(eye, axis=0)
    d2 = np.diff(eye, n=2, axis=0)
    q = 0.012 * eye + 1.8 * d1.T @ d1 + 9 * d2.T @ d2
    return np.stack(
        [
            np.linalg.solve(q + np.diag(w), v * w[:, None])
            for v, w in zip(target.transpose(1, 0, 2), weight.T)
        ],
        axis=1,
    )


def optimize(x, b, g, report, geometry, steps=10, escape=False):
    from optimization.native_floor import foot_ids

    entries = list(contacts(report))
    mobility = {}
    for _, r in entries:
        for key, w in chains(r, report["lead"]):
            mobility[key] = max(mobility.get(key, 0), w)
    if not mobility:
        return x.copy()
    if escape:
        for key in mobility:
            if key[1] in (3, 6, 9) and any(min(r["d"]) > 90 for r in report["tracks"]):
                mobility[key] = 0.51
    keys = list(mobility)
    actors, joints = np.array(keys).T
    strength = np.array(list(mobility.values()))
    parents = model(str(g[0])).parents.numpy()[joints]
    ts = np.unique([t for t, _ in entries])
    per_frame = [[] for _ in ts]
    weight = np.zeros((len(x), len(keys)))
    for t, r in entries:
        per_frame[np.searchsorted(ts, t)].append(r)
        for key, w in chains(r, report["lead"]):
            weight[t, keys.index(key)] = 30.0
    base = np.stack([x[:, j, i * 3 : i * 3 + 3] for i, j in keys], axis=1)
    raw = (
        Rotation.from_rotvec(base.reshape(-1, 3)).as_matrix().reshape(len(x), -1, 3, 3)
    )
    # Remove capture jitter only around supported edits, in SO(3).
    mask = gaussian_filter1d((weight > 0).astype(float), 4, axis=0)
    smoothed = gaussian_filter1d(raw, 1.0, axis=0)
    u, _, vt = np.linalg.svd(
        raw + (smoothed - raw) * np.minimum(1, 4 * mask)[:, :, None, None]
    )
    u[:, :, :, -1] *= np.linalg.det(u @ vt)[:, :, None]
    baseline = u @ vt
    delta = np.zeros_like(base, dtype=float)
    y = x.copy()
    best = (np.inf, x)
    leg_mask = np.ones_like(weight)
    original_sole = {}
    for col, (i, jid) in enumerate(keys):
        if jid in (1, 2, 4, 5, 7, 8):
            ids = foot_ids(g[i])[int(jid in (2, 5, 8))]
            sole = (
                geometry(x[None], b, g)[0]
                .reshape(len(x), 2, -1, 3)[:, i, ids, 1]
                .min(1)
            )
            original_sole[i, jid] = sole
            leg_mask[:, col] = gaussian_filter1d(
                np.clip((sole - 12) / 70, 0, 1) ** 2, 1.3
            ) * np.clip((sole - 6) / 22, 0, 1)
    for col, (i, jid) in enumerate(keys):
        if (i, jid) in original_sole:
            baseline[:, col] = raw[:, col]
    for it in range(steps + 1):
        v = geometry(y[None, ts], b, g)[0].reshape(len(ts), 2, -1, 3)
        j, a = fk(y[ts], b, g)
        target = delta.copy()
        errs = []
        for k, t in enumerate(ts):
            rows = []
            rhs = []
            for r in per_frame[k]:
                d, n, p, q, id0, id1 = closest(v[k], r["labels"])
                errs.append(abs(d))
                if (
                    escape
                    and it < 4
                    and d < -4
                    and any(c in "LR" for c in r["pair"][:2])
                ):
                    # Leave an interlocked finger configuration along a coherent
                    # regional direction before returning to triangle normals.
                    center = []
                    for actor, point in enumerate((p, q)):
                        cloud = v[k, actor, region(r["labels"][actor])]
                        local = cloud[np.linalg.norm(cloud - point, axis=1) < 90]
                        center.append((local if len(local) else cloud).mean(0))
                    vec = center[0] - center[1]
                    if np.linalg.norm(vec) > 2:
                        n = vec / np.linalg.norm(vec)
                        d = min(-18, d * 1.45)
                roots = j[actors, k, joints]
                axes = a[actors, k, parents]
                lever = np.where(actors[:, None] == 0, p, q) - roots
                influence = np.where(
                    actors == 0,
                    influences(g[0])[id0, joints],
                    -influences(g[1])[id1, joints],
                )
                jac = np.einsum("ij,ijk->ik", np.cross(lever, n), axes)
                rows.append(
                    (jac * (strength * influence * leg_mask[t])[:, None]).ravel()
                )
                rhs.append(0.25 - d)
            # Protect the sole and the original support, including the free foot on landing.
            for (i, jid), sole in original_sole.items():
                if jid not in (1, 2):
                    continue
                foot = foot_ids(g[i])[jid - 1]
                point = v[k, i, foot[np.argmin(v[k, i, foot, 1])]]
                low = min(sole[t], 6.0)
                if point[1] > low + 18:
                    continue
                jac = np.einsum(
                    "ij,ijk->ik",
                    np.cross(point - j[actors, k, joints], [0.0, 1.0, 0.0]),
                    a[actors, k, parents],
                )
                rows.append(
                    (
                        jac
                        * (
                            strength
                            * leg_mask[t]
                            * (actors == i)
                            * np.isin(joints, [jid, jid + 3, jid + 6])
                        )[:, None]
                        * 2
                    ).ravel()
                )
                rhs.append(2 * (max(point[1], low) - point[1]))
            mat = np.array(rows)
            step = mat.T @ np.linalg.solve(mat @ mat.T + 32**2 * np.eye(len(rows)), rhs)
            dp = step.reshape(-1, 3) * strength[:, None]
            target[t] += dp * min(
                0.88, 0.105 / max(1.0e-8, np.linalg.norm(dp, axis=1).max())
            )
        cost = np.mean(errs) + 0.10 * np.percentile(errs, 95)
        if escape:
            cost += np.mean(np.abs(np.diff(delta, n=2, axis=0))) * 120
        if cost < best[0]:
            best = cost, y.copy()
        if it == steps or cost < 0.65:
            break
        smoothing = (0.30 if it < 9 else 0.85) if escape else (1 if it < 6 else 2.5)
        delta = filter_delta(target, weight * smoothing)
        delta *= np.minimum(
            1,
            (0.5 * strength + 0.025) / np.maximum(1e-9, np.linalg.norm(delta, axis=2)),
        )[:, :, None]
        if escape:
            for col, (i, jid) in enumerate(keys):
                if jid in (16, 17) and not any(
                    min(r["d"]) > 90 for r in report["tracks"]
                ):
                    delta[:, col] *= np.minimum(
                        1,
                        0.23 / np.maximum(1e-9, np.linalg.norm(delta[:, col], axis=1)),
                    )[:, None]
        correction = (
            Rotation.from_rotvec((delta * leg_mask[:, :, None]).reshape(-1, 3))
            .as_matrix()
            .reshape(raw.shape)
        )
        mats = correction @ baseline
        vec = (
            Rotation.from_matrix(mats.reshape(-1, 3, 3)).as_rotvec().reshape(base.shape)
        )
        for col, (i, jid) in enumerate(keys):
            used = (mask[:, col] > 0) | (np.linalg.norm(delta[:, col], axis=1) > 1.0e-6)
            y[used, jid, i * 3 : i * 3 + 3] = vec[used, col]
    return best[1]


def seat_lift(x, b, g, actor, lift):
    """Move the seated pelvis vertically, retaining native ankle positions and rotations."""
    from optimization.palm_grip import between, mag, unit

    y = x.copy()
    j, a = [q[actor] for q in fk(x, b, g)]
    sl = slice(3 * actor, 3 * actor + 3)
    for t in np.flatnonzero(abs(lift) > 0.05):
        allowed = lift[t]
        for side in range(2):
            p, k, w = j[t, [1 + side, 4 + side, 7 + side]]
            length = mag(k - p) + mag(w - k)
            ceiling = (
                np.sqrt(max(0, (length - 0.5) ** 2 - mag((p - w)[[0, 2]]) ** 2))
                - (p - w)[1]
            )
            allowed = min(allowed, max(0, ceiling))
        if abs(allowed) < 0.05:
            continue
        y[t, 55, 3 * actor + 1] += allowed / 1000
        for side in range(2):
            ids = [1 + side, 4 + side, 7 + side]
            p, k, w = j[t, ids]
            hip = p + [0, allowed, 0]
            axis = unit(w - hip)
            d = mag(w - hip)
            pole = unit((k - p) - axis * ((k - p) @ axis))
            proj = (mag(k - p) ** 2 - mag(w - k) ** 2 + d**2) / (2 * d)
            knee = hip + proj * axis + np.sqrt(max(0, mag(k - p) ** 2 - proj**2)) * pole
            upper = between(k - p, knee - hip) @ a[t, ids[0]]
            lower = between(w - k, w - knee) @ a[t, ids[1]]
            y[t, ids, sl] = Rotation.from_matrix(
                np.stack([a[t, 0].T @ upper, upper.T @ lower, lower.T @ a[t, ids[2]]])
            ).as_rotvec()
    return y


def support(x, b, g, report, geometry):
    """Estimate support offsets from the current meshes, before upper-body IK."""
    seat = [
        (t, r) for t, r in contacts(report) if r["pair"] in ("uD", "vD", "Du", "Dv")
    ]
    if seat:
        actor = seat[0][1]["pair"].index("D")
        delta = np.zeros(len(x))
        y = x
        for _ in range(4):
            v = geometry(y[None], b, g)[0].reshape(len(x), 2, -1, 3)
            force = np.zeros(len(x))
            count = np.zeros(len(x))
            for t, r in seat:
                gap = closest(v[t], r["labels"])[0]
                force[t] += 0.3 - gap
                count[t] += 1
            active = count > 0
            target = delta + np.clip(force / np.maximum(count, 1), -28, 32)
            delta = filter_delta(target[:, None, None], active[:, None] * 3.0)[
                :, 0, 0
            ].clip(-25, 90)
            y = seat_lift(x, b, g, actor, delta)
        return y
    spine = [(t, r) for t, r in contacts(report) if r["pair"] in ("BB", "WW")]
    if not spine:
        return x
    # Constant horizontal translation preserves both trajectories and support heights.
    v = geometry(x[None], b, g)[0].reshape(len(x), 2, -1, 3)
    axis = np.mean([x[t, 55, :3] - x[t, 55, 3:] for t, r in spine], axis=0)
    axis[1] = 0
    axis /= max(np.linalg.norm(axis), 1.0e-7)

    def score(offset):
        diffs = [
            closest(v[t] + np.array([axis, -axis])[:, None] * offset, r["labels"])[0]
            for t, r in spine[::4]
        ]
        return np.mean(np.abs(diffs)) + 0.06 * abs(offset)

    step = min(range(-15, 61, 5), key=score)
    y = x.copy()
    y[:, 55, :3] += step * axis / 1000
    y[:, 55, 3:] -= step * axis / 1000
    return y


def limit_acceleration(x, y, b, g):
    """Damp isolated spikes in the correction, localized to upper-body joints."""

    def acceleration(z):
        j = fk(z, b, g)[0][:, :, :22]
        return np.linalg.norm(np.diff(j, n=2, axis=1), axis=-1).max((0, 2))

    ref = acceleration(x)
    ceiling = max(36.0, ref.max() * 1.08)
    for _ in range(10):
        bad = np.flatnonzero(acceleration(y) > ceiling) + 1
        if not len(bad):
            break
        w = np.zeros(len(x))
        for t in bad:
            w = np.maximum(w, np.maximum(0, 1 - abs(np.arange(len(x)) - t) / 3))
        for actor in range(2):
            sl = slice(3 * actor, 3 * actor + 3)
            for joint in (3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21):
                orig = x[:, joint, sl]
                cur = y[:, joint, sl]
                if np.array_equal(orig, cur):
                    continue
                r = Rotation.from_rotvec(orig)
                delta = (Rotation.from_rotvec(cur) * r.inv()).as_rotvec()
                delta += w[:, None] * (gaussian_filter1d(delta, 1, axis=0) - delta)
                cur[w > 0] = (Rotation.from_rotvec(delta[w > 0]) * r[w > 0]).as_rotvec()
    return y


def taper(x, y, report):
    """Keep short transitions and return exactly to capture far from interaction."""
    from scipy.ndimage import distance_transform_edt

    # Support corrections couple pelvis and ankle IK. Never scale one in isolation.
    if (
        not report["tracks"]
        or "!" in report["contacts"]
        or not np.array_equal(x[:, 55], y[:, 55])
    ):
        return y
    outside = np.ones(len(x), bool)
    for t, _ in contacts(report):
        outside[t] = False
    if outside.all():
        return x.copy()
    ramp = np.clip((24 - distance_transform_edt(outside)) / 16, 0, 1)
    blend = ramp**2 * (3 - 2 * ramp)
    z = y.copy()
    z[blend == 0] = x[blend == 0]
    for i in range(2):
        for j in range(1, 22):
            sl = slice(3 * i, 3 * i + 3)
            at = (blend > 0) & (blend < 1) & (y[:, j, sl] != x[:, j, sl]).any(1)
            if not at.any():
                continue
            orig = Rotation.from_rotvec(x[at, j, sl])
            delta = (Rotation.from_rotvec(y[at, j, sl]) * orig.inv()).as_rotvec()
            z[at, j, sl] = (
                Rotation.from_rotvec(delta * blend[at, None]) * orig
            ).as_rotvec()
    return z
