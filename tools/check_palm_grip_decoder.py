"""In-sample decoder fitting diagnostic. Both clips are from the same group."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from optimization.mesh_contact import Hand
from optimization.palm_grip import prep
from tools.eval_interx_contact_decoder import reconstruct
from tools.refine_interx_palm_grip import measure
from tools.train_interx_contact_decoder import cache, fit, load_model, score
from utils.motion_process import MotionNormalizerTorchInterX


@torch.no_grad()
def geometry(net, normalizer, group):
    b = group["betas"][:]
    g = group["gender"][:].astype(str)
    frames = group["contacts"][:, 0]
    raw = reconstruct(net, normalizer, group["input"][:], b, g)[frames]
    hands = [Hand(g[i], b[i], "R") for i in range(2)]
    for h in hands:
        prep(h)
    vs = [
        h(torch.tensor(raw[:, :, 3 * i : 3 * i + 3]).double())[0].numpy() * 1000
        for i, h in enumerate(hands)
    ]
    rows = [measure(hands, pair) for pair in zip(*vs)]
    return {
        "frames": len(frames),
        "both_palms_15_points": sum(
            all(a["palm_points"] >= 15 for a in row) for row in rows
        ),
        "both_ring_within_3mm": sum(
            all(abs(a["distal_min_mm"][3]) <= 3 for a in row) for row in rows
        ),
        "max_depth_mm": max(a["peak_mm"] for row in rows for a in row),
        "mean_abs_ring_mm": float(
            np.mean([abs(a["distal_min_mm"][3]) for row in rows for a in row])
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(123)
    net = load_model()
    norm = MotionNormalizerTorchInterX(
        motion_rep="raw", stats_dir="dataset/interx", stats_prefix="Interx"
    )
    base = net.decoder.model[-1]
    report = {"split": "in-sample only", "steps": 50}
    with h5py.File(args.pairs) as f:
        if not f.attrs["complete"]:
            raise ValueError("unfinished dataset")
        items = [cache(net, norm, group) for group in f.values()]
        for key, label in (("frozen", None), ("original", 0), ("refined", 1)):
            head = base if label is None else fit(base, items, label, 50, True)
            net.decoder.model[-1] = head
            report[key] = {
                "edited_joint_error_deg": score(head, items, norm),
                "mesh": {k: geometry(net, norm, f[k]) for k in f},
            }
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
