"""Paired CPU pilot for the released Inter-X HHC VQ decoder. No codebook updates."""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import h5py
import torch

from models.vqvae_sep3_shape import VQVAE_SEP3_shape
from utils.motion_process import MotionNormalizerTorchInterX
from utils.rotation_conversions import (
    axis_angle_to_matrix,
    matrix_to_rotation_6d,
    rotation_6d_to_matrix,
)

BASE = Path("checkpoints/vq_precleanup_raw12288/net_175000.pth")


def load_model():
    args = SimpleNamespace(dataname="hhi", motion_rep="raw", device="cpu", mu=0.99)
    net = VQVAE_SEP3_shape(args, 12288, 256, 512, 2, 2)
    net.load_state_dict(
        torch.load(BASE, map_location="cpu", weights_only=True)["net"], strict=True
    )
    return net.eval().requires_grad_(False)


def features(raw, normalizer):
    x = torch.from_numpy(raw).float().reshape(-1, 56, 2, 3)
    out = torch.zeros(len(x), 56, 2, 6)
    out[:, :55] = matrix_to_rotation_6d(axis_angle_to_matrix(x[:, :55]))
    out[:, 55, :, :3] = x[:, 55]
    return normalizer.forward(out.flatten(1))[None]


@torch.no_grad()
def cache(net, normalizer, group):
    src = features(group["input"][:], normalizer)
    target = features(group["target"][:], normalizer)
    mask = torch.from_numpy(group["mask"][:])
    unchanged = (src == target).view(-1, 56, 2, 6).all(-1)
    if (
        not mask.any()
        or not unchanged[:, :55][~mask].all()
        or not unchanged[:, 55].all()
    ):
        raise ValueError("invalid supervision")
    beta = torch.tensor(group["betas"][:], dtype=torch.float32).reshape(1, 20)
    gender = torch.tensor(
        [[["male", "female"].index(g.decode()) for g in group["gender"][:]]]
    )
    pad = (-src.size(1)) % 4

    def encode(x):
        padded = torch.cat((x, x[:, -1:].expand(-1, pad, -1)), 1)
        return net(padded, beta, gender, type="encode")

    tokens = encode(src)
    changed = (tokens != encode(target)).sum((0, 1))
    hidden = []
    hook = net.decoder.model[-1].register_forward_pre_hook(
        lambda layer, inputs: hidden.append(inputs[0])
    )
    try:
        decoded = net(tokens, beta, gender, type="decode")
    finally:
        hook.remove()
    # Decoder channels follow body, fingers, then root. The three face joints are absent.
    index = torch.cat((torch.arange(22), torch.arange(25, 55)))
    labels = [x.view(-1, 56, 2, 6)[:, index] for x in (src, target)]
    from smplx.lbs import blend_shapes

    from optimization.mesh_contact import model

    skeletons = []
    for i, g in enumerate(group["gender"][:]):
        body = model(g.decode())
        rest = (
            body.v_template
            + blend_shapes(beta.view(2, 10)[i : i + 1], body.shapedirs)[0]
        )
        skeletons.append((body.J_regressor @ rest, body.parents.tolist()))
    trans = [
        normalizer.backward(x).view(-1, 56, 2, 6)[: len(mask), 55, :, :3]
        for x in (decoded, target)
    ]
    stats = [
        v.view(56, 2, 6)[index] for v in (normalizer.motion_mean, normalizer.motion_std)
    ]
    return {
        "contacts": torch.from_numpy(group["contacts"][:]),
        "trans": trans,
        "stats": stats,
        "skeletons": skeletons,
        "x": hidden[0],
        "labels": labels,
        "mask": mask[:, index],
        "changed": changed,
        "total": tokens.size(1),
        "index": index,
    }


def predict(layer, item):
    return layer(item["x"])[0, :624, : len(item["mask"])].T.reshape(-1, 52, 2, 6)


@torch.no_grad()
def score(layer, items, normalizer):
    errors = []
    for item in items:
        idx = item["index"]
        mu, std = [
            v.view(56, 2, 6)[idx]
            for v in (normalizer.motion_mean, normalizer.motion_std)
        ]
        pred = predict(layer, item)
        a, b = [
            rotation_6d_to_matrix((x * std + mu)[item["mask"]])
            for x in (pred, item["labels"][1])
        ]
        errors.append(
            torch.rad2deg(torch.acos(((a * b).sum((1, 2)) * 0.5 - 0.5).clamp(-1, 1)))
        )
    return torch.cat(errors).mean().item()


def hand_positions(rot, trans, rest, parents, side):
    # Relative wrist and articulated finger positions in world space.
    # Only traverse ancestors on this arm. Shape-dependent rest joints are fixed.
    wrist = 20 + side
    start = 25 + 15 * side
    chain = [
        0,
        3,
        6,
        9,
        13 + side,
        16 + side,
        wrist - 2,
        wrist,
        *range(start, start + 15),
    ]
    positions = {0: rest[0] + trans}
    rotation = {0: rot[:, 0]}
    for j in chain[1:]:
        parent = parents[j]
        positions[j] = positions[parent] + rotation[parent] @ (rest[j] - rest[parent])
        rotation[j] = rotation[parent] @ rot[:, j if j < 22 else j - 3]
    return torch.stack([positions[j] for j in chain[-16:]], 1)


def geometry_loss(pred, item, label):
    mu, std = item["stats"]
    pred_rot = rotation_6d_to_matrix(pred * std + mu)
    goal_rot = rotation_6d_to_matrix(item["labels"][label] * std + mu)
    points = []
    for i, (rest, parents) in enumerate(item["skeletons"]):
        observed = []
        for side in (0, 1):
            ids = torch.where(item["contacts"][:, i + 1] == side)[0]
            if len(ids):
                select = item["contacts"][ids, 0]
                goal = hand_positions(
                    goal_rot[select, :, i],
                    item["trans"][1][select, i],
                    rest,
                    parents,
                    side,
                )
                decoded = hand_positions(
                    pred_rot[select, :, i],
                    item["trans"][0][select, i],
                    rest,
                    parents,
                    side,
                )
                observed.append((ids, decoded - goal))
        order = torch.cat([k for k, v in observed]).argsort()
        points.append(torch.cat([v for k, v in observed])[order])
    return ((points[0] - points[1]) / 0.1).square().mean() + 0.25 * sum(
        (x / 0.1).square().mean() for x in points
    )


def fit(base, items, label, steps, geometry):
    layer = deepcopy(base).requires_grad_(True)
    optimizer = torch.optim.Adam(layer.parameters(), lr=1e-5)
    for _ in range(steps):
        optimizer.zero_grad()
        losses = []
        for d in items:
            pred = predict(layer, d)
            term = (pred - d["labels"][label])[d["mask"]].square().mean()
            if geometry:
                term = term + geometry_loss(pred, d, label)
            losses.append(term)
        loss = torch.stack(losses).mean()
        if not torch.isfinite(loss):
            raise ValueError("non-finite loss")
        loss.backward()
        optimizer.step()
    return layer.eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pairs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--holdout", nargs="+", default=["G031", "G059"])
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--geometry", action="store_true")
    args = p.parse_args()
    if args.steps < 1:
        p.error("positive steps required")
    torch.manual_seed(123)
    net = load_model()
    normalizer = MotionNormalizerTorchInterX(
        motion_rep="raw", stats_dir="dataset/interx", stats_prefix="Interx"
    )
    with h5py.File(args.pairs, "r") as f:
        if not f.attrs["complete"]:
            raise ValueError("unfinished pairs")
        records = {n: cache(net, normalizer, f[n]) for n in f}
    train = [v for n, v in records.items() if n[:4] not in args.holdout]
    held = [v for n, v in records.items() if n[:4] in args.holdout]
    if not train or not held:
        p.error("need both training and held-out groups")
    args.out.mkdir(parents=True, exist_ok=False)
    report = {
        "geometry": args.geometry,
        "steps": args.steps,
        "holdout": args.holdout,
        "source": str(BASE),
        "pairs": str(args.pairs),
        "data": {
            n: {
                "frames": int(v["mask"].any((1, 2)).sum()),
                "tokens": v["total"],
                "changed_body_hand_root": v["changed"].tolist(),
            }
            for n, v in records.items()
        },
    }
    base = net.decoder.model[-1]
    for name, label in [("frozen", None), ("original", 0), ("refined", 1)]:
        head = (
            base
            if label is None
            else fit(base, train, label, args.steps, args.geometry)
        )
        report[name] = {
            "train_deg": score(head, train, normalizer),
            "held_deg": score(head, held, normalizer),
            "by_name_deg": {
                n: score(head, [v], normalizer) for n, v in records.items()
            },
        }
        if label is not None:
            path = args.out / f"{name}.pt"
            torch.save(head.state_dict(), path)
            check = deepcopy(base)
            check.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)
            )
            if not all(
                torch.equal(a, b) for a, b in zip(check.parameters(), head.parameters())
            ):
                raise ValueError("head readback failed")
    (args.out / "scores.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
