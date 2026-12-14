import argparse
import json
from pathlib import Path

import h5py
import torch

from optimization.palm_grip import Hand, prep
from tools.eval_interx_contact_decoder import (
    MotionNormalizerTorchInterX,
    load_model,
    reconstruct,
)
from tools.trial_interx_palm import evaluate


def main():
    parser = argparse.ArgumentParser(
        description="Recheck stored pilot heads against the same local geometry criteria."
    )
    parser.add_argument("directory", type=Path)
    p = parser.parse_args().directory
    report = json.loads((p / "pilot/scores.json").read_text())
    net = load_model()
    norm = MotionNormalizerTorchInterX(
        motion_rep="raw", stats_dir="dataset/interx", stats_prefix="Interx"
    )
    out = {}
    for arm in ["frozen", "original", "refined"]:
        if arm != "frozen":
            net.decoder.model[-1].load_state_dict(
                torch.load(p / f"pilot/{arm}.pt", map_location="cpu", weights_only=True)
            )
        entries = []
        with h5py.File(p / "verified/pairs.h5") as f:
            for name, group in f.items():
                if name[:4] not in report["holdout"]:
                    continue
                b = group["betas"][:]
                g = group["gender"][:].astype(str)
                y = reconstruct(net, norm, group["input"][:], b, g)
                for t, l, r in group["contacts"][:]:
                    hs = [Hand(g[i], b[i], "LR"[s]) for i, s in enumerate((l, r))]
                    for h in hs:
                        prep(h)
                    z = evaluate(y, hs, int(t), int(t) + 1, "A028" in name)[0]
                    entries.append(dict(name=name, **z))
        out[arm] = entries
        print(
            arm,
            len(entries),
            sum(m["ok"] for m in entries),
            report[arm]["train_deg"],
            report[arm]["held_deg"],
        )
    (p / "pilot/geometry.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
