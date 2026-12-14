"""Bilateral SMPL-X point-to-triangle inverse kinematics in millimetres."""

import igl
import numpy as np
import torch
from igl.copyleft import cgal
from scipy.linalg import solve
from smplx.lbs import lbs

from optimization.mesh_contact import PARTS, Hand, model, validate


def surface(hand, pose, derivatives):
    ids = [hand.wrist - 2, *hand.joints]
    x = torch.as_tensor(pose, dtype=torch.float64).reshape(1, 56, 3)
    if derivatives:
        x = x.repeat(52, 1, 1)
        x[1:, ids] += torch.eye(51, dtype=x.dtype).reshape(51, 17, 3) * 1e-5
    v = hand(x)[0].numpy() * 1000
    return v[0], ((v[1:] - v[0]) / 1e-5).transpose(1, 2, 0)


def equations(x, y, faces, source, target, signed, reverse, own=False):
    """Linearize closest points on both moving surfaces using barycentric coordinates."""
    p, dp = x
    q, dq = y
    if signed:
        d, fid, c, n = igl.signed_distance(
            p[source], q, faces, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
        )
        if own:
            # Ignore the open base of the digit and far points on its negative side.
            interior = (p[source] - c) * n
            keep = np.flatnonzero(
                (d < 0.6) & (d > -9) & (np.abs(interior.sum(1)) >= 0.85 * np.abs(d))
            )
        else:
            keep = np.flatnonzero(d < 1.35)
    else:
        d2, fid, c = igl.point_mesh_squared_distance(p[source], q, faces)
        d = np.sqrt(d2)
        keep = np.argsort(d)[:4]
    dist = d[keep]
    if not len(dist) or not dp.shape[-1]:
        return dist, None
    ids = source[keep]
    tri = faces[fid[keep]]
    bary = igl.barycentric_coordinates(c[keep], *(q[k] for k in tri.T))
    direction = (p[ids] - c[keep]) / np.where(abs(dist) > 1e-9, dist, 1)[:, None]
    if signed:
        direction[abs(dist) <= 1e-9] = n[keep][abs(dist) <= 1e-9]
    jp = np.einsum("ni,nij->nj", direction, dp[ids])
    jq = -np.einsum("ni,nk,nkij->nj", direction, bary, dq[tri])
    jac = np.concatenate((jq, jp) if reverse else (jp, jq), axis=1)
    if own:
        jac = np.zeros_like(jac)
        jac[:, 51 * reverse : 51 * (reverse + 1)] = jp + jq
    return dist, (jac, target - dist)


def constraints(hands, surfaces, targets, weight):
    linear, depths, gaps = [], [], []
    for i, hand in enumerate(hands):
        other = hands[1 - i]
        p, dp = surfaces[i]
        if dp.shape[-1]:
            for finger in range(1, 6):
                tri = hand.faces[(hand.part[hand.faces] == finger).all(1)]
                src = np.flatnonzero((hand.part > 0) & (hand.part != finger))
                _, eq = equations(
                    surfaces[i], surfaces[i], tri, src, 0.45, True, i, own=True
                )
                if eq is not None:
                    linear.append((5 * eq[0], 5 * eq[1]))
            # Sampling edge midpoints also catches narrow edge-through-face collisions.
            edges = hand.edges
            mid = p[edges].mean(1)
            d, _, _ = igl.point_mesh_squared_distance(
                mid, surfaces[1 - i][0], other.faces
            )
            close = np.flatnonzero(d < 3**2)
            if len(close):
                src_mesh = (mid[close], dp[edges[close]].mean(1))
                _, eq = equations(
                    src_mesh,
                    surfaces[1 - i],
                    other.faces,
                    np.arange(len(close)),
                    1.0,
                    True,
                    i,
                )
                if eq is not None:
                    linear.append((weight * eq[0], weight * eq[1]))
        d, eq = equations(
            surfaces[i], surfaces[1 - i], other.faces, hand.active, 0.8, True, i
        )
        depths.extend(np.maximum(-d, 0))
        if eq is not None:
            linear.append((weight * eq[0], weight * eq[1]))
        for pair in targets:
            label = PARTS.index(pair[1 - i])
            faces = other.faces[(other.part[other.faces] == label).sum(1) >= 2]
            d, eq = equations(
                surfaces[i],
                surfaces[1 - i],
                faces,
                hand.indices(pair[i]),
                0.65,
                False,
                i,
            )
            gaps.append(d.mean())
            if eq is not None:
                linear.append(eq)
    return linear, depths, gaps


def audit(hands, x, targets, interval):
    rows = []
    for t, pose in enumerate(x):
        meshes = [surface(h, p, False) for h, p in zip(hands, pose)]
        active = interval[0] <= t < interval[1]
        _, depths, gaps = constraints(hands, meshes, targets if active else [], 1)
        vertices = [m[0] for m in meshes]
        hits = cgal.intersect_other(
            vertices[0], hands[0].faces, vertices[1], hands[1].faces, detect_only=True
        )[0]
        own = [
            len(cgal.remesh_self_intersections(v, h.faces, detect_only=True)[2])
            for v, h in zip(vertices, hands)
        ]
        rows.append(
            {
                "peak_mm": float(max(depths, default=0)),
                "crossings": len(hits),
                "self_pairs": own,
                "gap_mm": np.mean(np.reshape(gaps, (2, -1)), 0).tolist()
                if active
                else [],
            }
        )
    return {
        "peak_mm": max(r["peak_mm"] for r in rows),
        "crossings": sum(r["crossings"] for r in rows),
        "self_pairs": sum(sum(r["self_pairs"]) for r in rows),
        "gap_mm": float(np.mean([g for r in rows for g in r["gap_mm"]])),
        "frames": rows,
    }


def project(raw, betas, genders, event, iterations, warm):
    a, b = event["start"], event["stop"]
    lo, hi = max(0, a - 4), min(len(raw), b + 4)
    interval = (a - lo, b - lo)
    hands = [Hand(genders[i], betas[i], s) for i, s in enumerate(event["hands"])]
    for h in hands:
        h.edges = igl.edges(h.faces)
        h.edges = h.edges[(h.part[h.edges] >= 0).all(1)]
        for k in ("rest", "template", "weights", "dirs"):
            setattr(h, k, getattr(h, k).double())
    columns = [[h.wrist - 2, *h.joints] for h in hands]
    x = np.stack(np.split(raw[lo:hi].astype(float), 2, axis=-1), axis=1)
    before = audit(hands, x, event["targets"], interval)
    delta = np.zeros((len(x), 2, 17, 3))
    limits = np.array([0.13, 0.25] + [0.32] * 15)[:, None]
    start = np.stack(np.split(warm[lo:hi].astype(float), 2, axis=-1), axis=1)
    for i, ids in enumerate(columns):
        delta[:, i] = start[:, i, ids] - x[:, i, ids]
        x[:, i, ids] = start[:, i, ids]
    center = delta.copy()
    for step in range(iterations):
        # Block Jacobi temporal coupling. Recompute closest faces on every iteration.
        previous = np.pad(delta, ((1, 1), (0, 0), (0, 0), (0, 0)))
        for t, poses in enumerate(x):
            active = a <= t + lo < b
            meshes = [surface(h, p, True) for h, p in zip(hands, poses)]
            linear, _, _ = constraints(
                hands,
                meshes,
                event["targets"] if active else [],
                min(30.0, 4.0 + step * 3),
            )
            current = delta[t].ravel()
            if not linear and not current.any():
                continue
            jac, residual = (
                [np.concatenate(z) for z in zip(*linear)]
                if linear
                else (np.empty((0, 102)), np.empty(0))
            )
            adj = (previous[t] + previous[t + 2]).ravel() / 2
            prior = np.tile(np.repeat(1 / limits.ravel(), 3), 2) ** 2
            mat = jac.T @ jac + np.diag(prior + 450 + 900)
            rhs = (
                jac.T @ residual
                - prior * current
                + 450 * (adj - current)
                + 180 * (center[t].ravel() - current)
            )
            dx = solve(mat, rhs, assume_a="pos").reshape(2, 17, 3)
            update = dx / max(1, np.linalg.norm(dx, axis=2).max() / 0.055)
            proposed = delta[t] + 0.65 * update
            taper = 1 - max(0, a - t - lo, t + lo - b + 1) / 5
            proposed /= np.maximum(
                1, np.linalg.norm(proposed, axis=-1, keepdims=True) / (limits * taper)
            )
            for i, ids in enumerate(columns):
                poses[i, ids] += proposed[i] - delta[t, i]
            delta[t] = proposed
    candidate = raw.copy()
    candidate[lo:hi] = np.concatenate(tuple(x.transpose(1, 0, 2, 3)), axis=-1)
    stored = np.stack(np.split(candidate[lo:hi].astype(float), 2, axis=-1), axis=1)
    reference = np.stack(np.split(raw[lo:hi].astype(float), 2, axis=-1), axis=1)
    for t, pose in enumerate(stored):
        stored[t] = polish(hands, pose, reference[t])
    candidate[lo:hi] = np.concatenate(tuple(stored.transpose(1, 0, 2, 3)), axis=-1)
    stored = np.stack(np.split(candidate[lo:hi].astype(float), 2, axis=-1), axis=1)
    for i, ids in enumerate(columns):
        delta[:, i] = stored[:, i, ids] - reference[:, i, ids]
    after = audit(hands, stored, event["targets"], interval)
    extra = None
    if all(map(clean, after["frames"])):
        extra = int(full_check(candidate[lo:hi], betas, genders, hands).sum())
    return candidate, {
        "event": event,
        "window": [lo, hi],
        "before": before,
        "after": after,
        "full_hand_body_hits": extra,
        "max_rad": np.linalg.norm(delta, axis=-1).max((0, 1)).tolist(),
    }


def refine(raw, betas, genders, events, steps=12):
    if raw.shape[1:] != (56, 6) or not np.isfinite(raw).all() or steps < 1:
        raise ValueError("invalid input")
    validate(events, len(raw))
    from optimization.mesh_contact import initialize

    warm = initialize(raw, betas, genders, events)
    result, reports = raw.copy(), []
    for event in events:
        result, row = project(result, betas, genders, event, steps, warm)
        reports.append(row)
    return result, reports


def separation_rows(a, b, fa, fb, same):
    """Separate intersecting triangles along outward normals, including edge crossings."""
    p, dp = a
    q, dq = b
    tri = q[fb]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(min=1e-10)
    depth = ((tri[:, 0, None] - p[fa]) * normal[:, None]).sum(2)
    # Use the vertex behind the plane; the surface Jacobian is local to this face.
    idx = depth.argmax(1)
    ids = fa[np.arange(len(fa)), idx]
    u = np.einsum("ni,nij->nj", normal, dp[ids])
    v = -np.einsum("ni,nij->nj", normal, dq[fb].mean(1))
    return (u + v if same else np.hstack((u, v))), np.clip(
        depth.max(1) + 0.25, 0.1, 2.0
    )


def polish(hands, poses, reference):
    """Small trust-region correction driven by actual CGAL face intersections."""
    indices = [[h.wrist - 2, *h.joints] for h in hands]
    best, cost = poses.copy(), np.inf
    for iteration in range(9):
        mesh = [surface(h, p, True) for h, p in zip(hands, poses)]
        v = [m[0] for m in mesh]
        cross = cgal.intersect_other(
            v[0], hands[0].faces, v[1], hands[1].faces, detect_only=True
        )[0]
        own = [
            cgal.remesh_self_intersections(p, h.faces, detect_only=True)[2]
            for p, h in zip(v, hands)
        ]
        score = len(cross) + sum(map(len, own))
        if score < cost:
            best, cost = poses.copy(), score
        if not score or score > 120 or iteration == 8:
            break
        rows = []
        for i in range(2):
            j = 1 - i
            if len(cross):
                u, w = separation_rows(
                    mesh[i],
                    mesh[j],
                    hands[i].faces[cross[:, i]],
                    hands[j].faces[cross[:, j]],
                    False,
                )
                rows.append((np.roll(u, i * 51, axis=1), w))
            if len(own[i]):
                for left, right in (own[i].T, own[i].T[::-1]):
                    u, w = separation_rows(
                        mesh[i],
                        mesh[i],
                        hands[i].faces[left],
                        hands[i].faces[right],
                        True,
                    )
                    rows.append((np.pad(u, ((0, 0), (i * 51, j * 51))), w))
        jac, rhs = (np.concatenate(r) for r in zip(*rows))
        dx = solve(
            jac.T @ jac + np.eye(102) * 400, jac.T @ rhs, assume_a="pos"
        ).reshape(2, 17, 3)
        dx *= min(0.65, 0.035 / max(1e-8, np.linalg.norm(dx, axis=-1).max()))
        for i, ids in enumerate(indices):
            delta = poses[i, ids] + dx[i] - reference[i, ids]
            bound = np.array([0.13, 0.25] + [0.32] * 15)[:, None]
            poses[i, ids] = reference[i, ids] + delta / np.maximum(
                1, np.linalg.norm(delta, axis=1, keepdims=True) / bound
            )
    return best


def clean(frame):
    return (
        not frame["crossings"]
        and not any(frame["self_pairs"])
        and frame["peak_mm"] == 0
        and (not frame["gap_mm"] or max(frame["gap_mm"]) <= 5)
    )


def approved(rows):
    """A whole postprocessed clip is released only if all edited windows pass."""
    return (
        bool(rows)
        and all(r["full_hand_body_hits"] == 0 for r in rows)
        and all(clean(frame) for row in rows for frame in row["after"]["frames"])
    )


def full_check(raw, betas, genders, hands):
    # Independent stock SMPL-X LBS. Compare treated hand vertices and intersect
    # their triangles against the other person's entire body, including the other arm.
    meshes = []
    for i, h in enumerate(hands):
        m = model(str(genders[i]))
        p = torch.tensor(raw[:, :, i * 3 : i * 3 + 3]).contiguous().float()
        v, _ = lbs(
            torch.tensor(betas[i]).float().expand(len(p), -1),
            p[:, :55].contiguous().flatten(1),
            m.v_template,
            m.shapedirs,
            m.posedirs,
            m.J_regressor,
            m.parents,
            m.lbs_weights,
        )
        v += p[:, 55:]
        error = (h(p.double())[0] - v[:, h.ids]).abs().max().item()
        if error > 5e-6:
            raise ValueError(f"cropped mesh mismatch {error}")
        mask = np.zeros(v.shape[1], dtype=bool)
        mask[h.ids[h.active]] = True
        faces = m.faces.astype(np.int64)
        meshes.append((v.numpy().astype(float), faces, faces[mask[faces].any(1)]))
    hits = np.zeros(len(raw), dtype=int)
    for i, (v, _, hand_faces) in enumerate(meshes):
        other, faces, _ = meshes[1 - i]
        for t, (a, b) in enumerate(zip(v, other)):
            hits[t] += len(
                cgal.intersect_other(a, hand_faces, b, faces, detect_only=True)[0]
            )
    return hits
