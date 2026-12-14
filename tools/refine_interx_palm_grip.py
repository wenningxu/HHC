"""Rebuild and audit two reviewed Inter-X contact motions on CPU."""

import argparse
import json
from pathlib import Path

import h5py
import igl
import numpy as np
import torch
from igl.copyleft import cgal

from optimization.palm_grip import refine
from tools.interx_mesh_contact import DONOR, read_train

CLIPS = {"G039T004A016R010": False, "G039T007A028R018": True}
JOINTS = [17, 19, 21, *range(40, 55)]


def measure(hands, vertices):
    row = []
    for i, h in enumerate(hands):
        v, q = vertices[i], vertices[1 - i]
        other = hands[1 - i]
        d, fi, _, _ = igl.signed_distance(
            v, q, other.faces, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
        )
        hit = cgal.remesh_self_intersections(v, h.faces, detect_only=True)[2]
        face_is_hand = (h.part[h.faces] >= 0).any(axis=1)
        near = other.faces[fi[h.palm]]
        palm = (np.abs(d[h.palm]) <= 3) & (other.part[near] == 0).all(axis=1)
        row.append(
            {
                "peak_mm": max(0.0, float(-d[h.active].min())),
                "palm_points": int(palm.sum()),
                "distal_min_mm": [float(d[t].min()) for t in h.fingers],
                "hand_self": int(face_is_hand[hit].any(axis=1).sum()),
                "total_self": len(hit),
            }
        )
    return row


def audit(raw, edited, hands, grip):
    if not np.isfinite(edited).all() or raw.shape != edited.shape:
        raise ValueError("invalid candidate")
    allowed = np.zeros(raw.shape, bool)
    allowed[slice(None) if grip else slice(11, 36), JOINTS] = True
    if not np.array_equal(edited[~allowed], raw[~allowed]):
        raise ValueError("unreviewed edit")
    frames = np.arange(len(raw)) if grip else np.arange(21, 24)
    results = []
    for motion in (raw, edited):
        vertices = [
            h(torch.tensor(motion[frames, :, 3 * i : 3 * i + 3]).double())[0].numpy()
            * 1000
            for i, h in enumerate(hands)
        ]
        results.append([measure(hands, pair) for pair in zip(*vertices)])
    mask = np.zeros((len(raw), 55, 2), bool)
    for t, actors in zip(frames, results[1]):
        # Small compressions are expected. Exclude elbow folds from the labels
        # as well, even when all contact fingers pass the surface checks.
        if all(
            not a["total_self"]
            and a["peak_mm"] < 3
            and (max(a["distal_min_mm"]) <= 3 if grip else a["palm_points"] >= 15)
            for a in actors
        ):
            mask[t, JOINTS] = True
    if not mask.any():
        raise ValueError("no usable contact frames")
    return mask, {
        "frames": frames.tolist(),
        "before": results[0],
        "after": results[1],
        "kept": np.flatnonzero(mask.any((1, 2))).tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = {}
    with h5py.File(args.out / "pairs.h5", "x") as f:
        for clip, grip in CLIPS.items():
            name = clip + "__shapeaug_s00000123"
            x, b, g = read_train(name, DONOR)
            edited, hs = refine(x, b, g, grip)
            mask, report[name] = audit(x, edited, hs, grip)
            np.savez_compressed(
                args.out / f"{name}.npz", raw=edited, original=x, betas=b, gender=g
            )
            group = f.create_group(name)
            target = x.copy()
            np.copyto(
                target[:, :55].reshape(len(x), 55, 2, 3),
                edited[:, :55].reshape(len(x), 55, 2, 3),
                where=mask[..., None],
            )
            group["contacts"] = np.array(
                [[t, 1, 1] for t in report[name]["kept"]], dtype=np.int64
            )
            group["input"] = x
            group["target"] = target
            group["mask"] = mask
            group["betas"] = b
            group["gender"] = np.array(g, dtype="S6")
            print(name, len(group["contacts"]), flush=True)
        (args.out / "audit.json").write_text(json.dumps(report, indent=2))
        f.attrs["complete"] = True


if __name__ == "__main__":
    main()
