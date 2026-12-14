"""Evaluate decoded meshes on sparse held-out contact frames; no official val/test assets."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from optimization.contact_projection import audit, clean
from optimization.mesh_contact import Hand
from tools.train_interx_contact_decoder import features, load_model
from utils.motion_process import MotionNormalizerTorchInterX
from utils.rotation_conversions import matrix_to_axis_angle, rotation_6d_to_matrix


@torch.no_grad()
def reconstruct(net, norm, source, beta, genders):
    src = features(source, norm)
    pad = (-len(source)) % 4
    x = torch.cat((src, src[:, -1:].expand(-1, pad, -1)), 1)
    b = torch.tensor(beta, dtype=torch.float32).view(1, 20)
    g = torch.tensor([[["male", "female"].index(s) for s in genders]])
    tokens = net(x, b, g, type="encode")
    rot = norm.backward(net(tokens, b, g, type="decode"))[0, : len(source)].reshape(
        -1, 56, 2, 6
    )
    raw = torch.zeros(len(source), 56, 2, 3)
    joints = list(range(22)) + list(range(25, 55))
    raw[:, joints] = matrix_to_axis_angle(rotation_6d_to_matrix(rot[:, joints]))
    raw[:, 55] = rot[:, 55, :, :3]
    return raw.reshape(-1, 56, 6).numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pairs", type=Path)
    p.add_argument("decoder", type=Path)
    args = p.parse_args()
    report = json.loads((args.decoder / "scores.json").read_text())
    audit_data = json.loads((args.pairs / "audit.json").read_text())
    net = load_model()
    norm = MotionNormalizerTorchInterX(
        motion_rep="raw", stats_dir="dataset/interx", stats_prefix="Interx"
    )
    results = {}
    for arm in ["frozen", "original", "refined"]:
        if arm != "frozen":
            net.decoder.model[-1].load_state_dict(
                torch.load(
                    args.decoder / f"{arm}.pt", map_location="cpu", weights_only=True
                )
            )
        entries = []
        with h5py.File(args.pairs / "pairs.h5", "r") as f:
            for name, group in f.items():
                if name[:4] not in report["holdout"]:
                    continue
                b = group["betas"][:]
                g = group["gender"][:].astype(str)
                decoded = reconstruct(net, norm, group["input"][:], b, g)
                for row in audit_data[name]:
                    if not row["kept"]:
                        continue
                    e = row["event"]
                    hands = [Hand(g[i], b[i], s) for i, s in enumerate(e["hands"])]
                    for h in hands:
                        for k in ("rest", "template", "weights", "dirs"):
                            setattr(h, k, getattr(h, k).double())
                    x = np.stack(
                        np.split(decoded[row["kept"]].astype(float), 2, axis=-1), axis=1
                    )
                    r = audit(hands, x, e["targets"], (0, len(x)))
                    entries.append(
                        {
                            "name": name,
                            "frames": len(x),
                            "gap_mm": r["gap_mm"],
                            "peak_mm": r["peak_mm"],
                            "intersecting": sum(
                                int(z["crossings"] > 0) for z in r["frames"]
                            ),
                            "clean": sum(map(clean, r["frames"])),
                        }
                    )
        results[arm] = entries
    (args.decoder / "geometry.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
