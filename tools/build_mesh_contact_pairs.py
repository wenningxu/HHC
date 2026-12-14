"""Re-audit stored candidates. Write sparse paired supervision on the Inter-X train split only."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from optimization.contact_projection import audit, clean, full_check
from optimization.mesh_contact import Hand, validate
from tools.interx_mesh_contact import DONOR, load_plans, read_train


def check(raw, candidate, betas, genders, events):
    validate(events, len(raw))
    if raw.shape != candidate.shape or not np.isfinite(candidate).all():
        raise ValueError("invalid mesh candidate")
    allowed = np.zeros(raw.shape, bool)
    label = np.zeros((len(raw), 55, 2), bool)
    reports = []
    for e in events:
        lo, hi = max(0, e["start"] - 4), min(len(raw), e["stop"] + 4)
        hands = [Hand(genders[i], betas[i], s) for i, s in enumerate(e["hands"])]
        for i, h in enumerate(hands):
            for k in ("rest", "template", "weights", "dirs"):
                setattr(h, k, getattr(h, k).double())
            ids = [h.wrist - 2, *h.joints]
            allowed[lo:hi, ids, 3 * i : 3 * i + 3] = True
            displacement = np.linalg.norm(
                (raw - candidate)[lo:hi, ids, 3 * i : 3 * i + 3], axis=-1
            )
            if np.any(displacement > np.array([0.13, 0.25] + [0.32] * 15) + 1e-5):
                raise ValueError("oversized joint change")

        def measure(array, lo=lo, hi=hi, hands=hands, e=e):
            poses = np.stack(np.split(array[lo:hi].astype(float), 2, axis=-1), axis=1)
            return audit(hands, poses, e["targets"], (e["start"] - lo, e["stop"] - lo))

        baseline, result = measure(raw), measure(candidate)
        keep = [
            lo + t for t, r in enumerate(result["frames"]) if r["gap_mm"] and clean(r)
        ]
        if keep:
            extra = full_check(candidate[keep], betas, genders, hands)
            keep = [t for t, n in zip(keep, extra) if n == 0]
        for t in keep:
            for i, h in enumerate(hands):
                label[t, [h.wrist - 2, *h.joints], i] = True
        reports.append(
            {
                "event": e,
                "window": [lo, hi],
                "before": baseline,
                "after": result,
                "kept": keep,
            }
        )
    if not np.array_equal(raw[~allowed], candidate[~allowed]):
        raise ValueError("changes outside reviewed joints or time")
    return label, reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidates", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("plans", type=Path, nargs="+")
    args = p.parse_args()
    plans = load_plans(args.plans)
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {}
    with h5py.File(args.output / "pairs.h5", "x") as h:
        for name, events in plans.items():
            if not events:
                summary[name] = []
                continue
            raw, b, g = read_train(name, DONOR)
            candidate = np.load(args.candidates / f"{name}.candidate.npy")
            mask, rows = check(raw, candidate, b, g, events)
            summary[name] = rows
            print(name, int(mask.any((1, 2)).sum()), flush=True)
            if not mask.any():
                continue
            group = h.create_group(name)
            target = raw.copy()
            np.copyto(
                target[:, :55].reshape(len(raw), 55, 2, 3),
                candidate[:, :55].reshape(len(raw), 55, 2, 3),
                where=mask[..., None],
            )
            # Keep the actor pairing explicit even if both hands touch at once.
            links = [
                (t, *["LR".index(s) for s in r["event"]["hands"]])
                for r in rows
                for t in r["kept"]
            ]
            group.create_dataset("contacts", data=np.asarray(links, dtype=np.int64))
            group.create_dataset("input", data=raw)
            group.create_dataset("target", data=target)
            group.create_dataset("mask", data=mask)
            group.create_dataset("betas", data=b)
            group.create_dataset("gender", data=np.asarray(g, dtype="S6"))
        h.attrs["complete"] = True
    (args.output / "audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
