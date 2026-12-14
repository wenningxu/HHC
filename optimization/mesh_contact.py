"""Inter-X flat-hand SMPL-X contact editing. Distances and coordinates in metres."""

from functools import lru_cache

import igl
import numpy as np
import smplx
import torch
from scipy.spatial import cKDTree
from smplx.lbs import batch_rigid_transform, batch_rodrigues, blend_shapes

PARTS = ("palm", "index", "middle", "pinky", "ring", "thumb")


@lru_cache(maxsize=3)
def model(gender):
    if gender not in ("male", "female", "neutral"):
        raise ValueError(gender)
    return (
        smplx.create(
            "body_models",
            model_type="smplx",
            gender=gender,
            use_pca=False,
            flat_hand_mean=True,
            ext="npz",
        )
        .eval()
        .requires_grad_(False)
    )


class Hand:
    """Restrict skinning to one hand and a forearm collar, retaining full FK and pose correctives."""

    def __init__(self, gender, beta, side):
        body = model(str(gender))
        self.side = ("L", "R").index(side)
        self.wrist = 20 + self.side
        self.start = 25 + 15 * self.side
        self.joints = [self.wrist, *range(self.start, self.start + 15)]
        labels = body.lbs_weights.argmax(1).numpy()
        part = np.full(len(labels), -1)
        part[labels == self.wrist] = 0
        finger = (labels >= self.start) & (labels < self.start + 15)
        part[finger] = 1 + (labels[finger] - self.start) // 3
        # Exclude the artificial cut from contact targets and extend past the wrist.
        self.ids = np.flatnonzero((part >= 0) | (labels == self.wrist - 2))
        self.part = part[self.ids]
        self.active = np.flatnonzero(self.part >= 0)
        remap = np.full(len(labels), -1)
        remap[self.ids] = np.arange(len(self.ids))
        faces = remap[body.faces]
        self.faces = faces[(faces >= 0).all(1)]
        shape = (
            body.v_template
            + blend_shapes(torch.as_tensor(beta).float().view(1, 10), body.shapedirs)[0]
        )
        self.rest = body.J_regressor @ shape
        self.parents = body.parents
        self.template = shape[self.ids]
        self.weights = body.lbs_weights[self.ids]
        self.dirs = body.posedirs.view(486, -1, 3)[:, self.ids].reshape(486, -1)

    def __call__(self, raw):
        frames = len(raw)
        rotation = batch_rodrigues(raw[:, :55].reshape(-1, 3)).view(frames, 55, 3, 3)
        joints, a = batch_rigid_transform(
            rotation, self.rest.expand(frames, -1, -1), self.parents
        )
        feature = (rotation[:, 1:] - torch.eye(3)).flatten(1)
        posed = self.template + (feature @ self.dirs).view(frames, -1, 3)
        matrix = (self.weights @ a.reshape(frames, 55, 16)).view(frames, -1, 4, 4)
        verts = (matrix[:, :, :3, :3] @ posed.unsqueeze(-1)).squeeze(-1) + matrix[
            :, :, :3, 3
        ]
        return verts + raw[:, 55:], joints + raw[:, 55:]

    def indices(self, name):
        return np.flatnonzero(self.part == PARTS.index(name))


def evidence(raw, betas, genders):
    """Geometry-only review packet. LL, LR etc always mean actor 1 then actor 2."""
    packets = {}
    for actor in range(2):
        for side in "LR":
            h = Hand(genders[actor], betas[actor], side)
            v, j = h(torch.tensor(raw[:, :, actor * 3 : actor * 3 + 3]).float())
            packets[actor, side] = (h, v.numpy(), j.numpy())
    result = {}
    for a in "LR":
        for b in "LR":
            x, vx, jx = packets[0, a]
            y, vy, jy = packets[1, b]
            wrists = np.linalg.norm(jx[:, x.wrist] - jy[:, y.wrist], axis=-1)
            gaps = [
                cKDTree(q[y.active]).query(p[x.active])[0].min() for p, q in zip(vx, vy)
            ]
            detail = {}
            for t in np.flatnonzero(np.array(gaps) < 0.09):
                p, q = vx[t], vy[t]
                distances = np.array(
                    [
                        [
                            cKDTree(q[y.indices(r)]).query(p[x.indices(l)])[0].min()
                            for r in PARTS
                        ]
                        for l in PARTS
                    ]
                )
                origin = jx[t, x.wrist]
                detail[int(t)] = {
                    "joint_mm": np.rint(
                        1000 * (np.stack([jx[t, x.joints], jy[t, y.joints]]) - origin)
                    )
                    .astype(int)
                    .tolist(),
                    "part_min_mm": np.rint(1000 * distances).astype(int).tolist(),
                }
            result[a + b] = {
                "wrist_mm": np.rint(1000 * wrists).astype(int).tolist(),
                "min_mm": np.rint(1000 * np.array(gaps)).astype(int).tolist(),
                "frames": detail,
            }
    return result


def validate(events, length):
    used = set()
    for e in events:
        a, b, sides = e["start"], e["stop"], e["hands"]
        if not (
            isinstance(a, int)
            and isinstance(b, int)
            and 0 <= a < b <= length
            and sides in ("LL", "LR", "RL", "RR")
            and e["targets"]
            and e["reason"].strip()
        ):
            raise ValueError("invalid contact event")
        for left, right in e["targets"]:
            if left not in PARTS or right not in PARTS:
                raise ValueError("unknown hand part")
        for i, s in enumerate(sides):
            if (i, s) in used:
                raise ValueError("overlapping degrees of freedom")
            used.add((i, s))


def signed_mm(points, vertices, faces):
    # Oriented triangle pseudonormals. The local hand surface is open at the elbow.
    d, _, closest, normals = igl.signed_distance(
        points, vertices, faces, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
    )
    if not np.isfinite(d).all():
        raise ValueError("invalid signed distance")
    # Gradients of signed Euclidean distance with the closest point held fixed.
    direction = (points - closest) / np.where(abs(d) > 1e-10, d, 1.0)[:, None]
    direction[abs(d) <= 1e-10] = normals[abs(d) <= 1e-10]
    return d * 1000, direction


def penetration(hands, vertices):
    fields = []
    for i, h in enumerate(hands):
        p = vertices[i][:, h.active]
        other = vertices[1 - i].detach().numpy()
        field = [
            signed_mm(x, y, hands[1 - i].faces)
            for x, y in zip(p.detach().numpy(), other)
        ]
        d, normal = [torch.tensor(np.stack(z), dtype=p.dtype) for z in zip(*field)]
        fields.append(d + ((p - p.detach()) * normal).sum(-1) * 1000)
    return torch.cat(fields, dim=1)


def patches(hands, vertices, targets):
    """Five distinct closest source vertices per direction, in mm, per named pair."""
    pairs = []
    for left, right in targets:
        x, y = [v[:, h.indices(k)] for h, v, k in zip(hands, vertices, (left, right))]
        # Direct distances avoid cancellation for millimetre offsets in world space.
        d = torch.cdist(x * 1000, y * 1000, compute_mode="donot_use_mm_for_euclid_dist")
        pairs.append(
            torch.cat(
                [d.amin(axis).topk(5, largest=False).values for axis in (1, 2)], 1
            )
        )
    return torch.stack(pairs, 1)


def solve_event(raw, betas, genders, event, steps):
    a, b = event["start"], event["stop"]
    lo, hi = max(0, a - 4), min(len(raw), b + 4)
    core = slice(a - lo, b - lo)
    hands = [Hand(genders[i], betas[i], s) for i, s in enumerate(event["hands"])]
    original = torch.tensor(
        np.stack(np.split(raw[lo:hi], 2, axis=2)), dtype=torch.float32
    )
    # Bounded local edits to elbow, wrist and all fifteen articulated finger joints.
    limit = torch.tensor([0.115, 0.23] + [0.32] * 15).view(1, 1, -1, 1)
    t = torch.arange(lo, hi)
    envelope = (1 - torch.maximum(a - t, t - b + 1).clamp(min=0) / 5).view(1, -1, 1, 1)
    z = torch.zeros(2, len(t), 17, 3, requires_grad=True)
    optimizer = torch.optim.Adam([z], lr=0.105)
    for step in range(steps + 1):
        delta = z / (1 + z.square().sum(-1, keepdim=True)).sqrt() * envelope * limit
        edited = original.clone()
        for i, h in enumerate(hands):
            edited[i, :, [h.wrist - 2, *h.joints]] += delta[i]
        if step == steps:
            break
        v = [h(edited[i])[0] for i, h in enumerate(hands)]
        field = penetration(hands, v)
        patch = patches(hands, v, event["targets"])
        # Bidirectional collision fields on the whole window, attraction only in the event.
        collision = torch.relu(0.7 - field).square().sum(1).mean()
        attraction = torch.relu(patch[core] - 3).square().mean()
        shift = torch.cat(
            [torch.zeros_like(delta[:, :1]), delta, torch.zeros_like(delta[:, :1])], 1
        )
        prior = (delta / limit).square().sum((2, 3)).mean()
        smooth = shift.diff(dim=1).square().sum((2, 3)).mean()
        loss = 1.8 * collision + attraction + 3 * prior + 450 * smooth
        optimizer.param_groups[0]["lr"] = 0.105 * (1 - step / steps) ** 1.3 + 0.002
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    result = raw.copy()
    result[lo:hi] = torch.cat(tuple(edited.detach()), dim=-1).numpy()
    return result


def initialize(raw, betas, genders, events):
    """Coarse warm start only. Never used as the training label."""
    result = raw.copy()
    for event in events:
        result = solve_event(result, betas, genders, event, 45)
    return result
