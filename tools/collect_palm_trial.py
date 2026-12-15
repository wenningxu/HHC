"""Collect sparse supervision for unambiguous, audited contact events only."""

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from igl.copyleft import cgal
from smplx.lbs import lbs

from optimization.mesh_contact import Hand, model
from optimization.palm_grip import prep
from tools.interx_mesh_contact import DONOR, read_train
from tools.trial_interx_palm import evaluate


def outside_hits(raw, b, g, hands):
    meshes = []
    for i, h in enumerate(hands):
        body = model(str(g[i]))
        p = torch.tensor(raw[:, :, i * 3 : i * 3 + 3]).contiguous().float()
        v, _ = lbs(
            torch.tensor(b[i]).float().expand(len(p), -1),
            p[:, :55].contiguous().flatten(1),
            body.v_template,
            body.shapedirs,
            body.posedirs,
            body.J_regressor,
            body.parents,
            body.lbs_weights,
        )
        v += p[:, 55:]
        mask = np.zeros(v.shape[1], bool)
        mask[h.ids[h.active]] = True
        faces = body.faces.astype(np.int64)
        target = mask[faces].any(1)
        meshes.append((v.numpy().astype(float), faces[target], faces[~target]))
    for i, (v, f, _) in enumerate(meshes):
        q, _, outside = meshes[1 - i]
        for a, c in zip(v, q):
            if len(cgal.intersect_other(a, f, c, outside, detect_only=True)[0]):
                return True
    return False


def collect(row, src, dst):
    x, b, g = read_train(row["name"], DONOR)
    with np.load(src / (row["name"] + ".npz")) as f:
        y = f["raw"]
        assert (
            np.array_equal(f["original"], x)
            and np.array_equal(f["betas"], b)
            and np.array_equal(f["gender"], g)
        )
    assert np.array_equal(x[:, 55], y[:, 55]) and np.isfinite(y).all()
    mask = np.zeros((len(x), 55, 2), bool)
    links = []
    checks = []
    for event in row["events"]:
        sides, lo, hi = event["event"]
        hs = [Hand(g[i], b[i], s) for i, s in enumerate(sides)]
        kept = [
            r["t"]
            for r in event["after"]
            if lo <= r["t"] < hi
            and r["ok"]
            and not any(m["total_self"] for m in r["actors"])
        ]
        if not kept:
            return "no labels"
        if outside_hits(y[kept], b, g, hs):
            return "outside contact"
        checks.append((kept, hs))
        for t in kept:
            for i, h in enumerate(hs):
                collar = 13 + h.side
                sl = slice(3 * i, 3 * i + 3)
                if not np.array_equal(x[t, collar, sl], y[t, collar, sl]):
                    mask[t, collar, i] = True
                mask[t, [16 + h.side, 18 + h.side, *h.joints], i] = True
            links.append([t, hs[0].side, hs[1].side])
    target = x.copy()
    np.copyto(
        target[:, :55].reshape(len(x), 55, 2, 3),
        y[:, :55].reshape(len(x), 55, 2, 3),
        where=mask[..., None],
    )
    # Transition frames on the opposite arm can disappear in the sparse
    # target. Check the exact pose that the training loader will receive.
    rejected = set()
    for kept, hs in checks:
        if np.array_equal(target[kept], y[kept]):
            continue
        if outside_hits(target[kept], b, g, hs):
            return "outside contact"
        # SMPL-X pose blend shapes can change the other hand by fractions
        # of a millimetre. Recheck both hands after sparsification.
        for h in hs:
            prep(h)
        audit = evaluate(target[kept], hs, 0, len(kept), "A028" in row["name"])
        for t, report in zip(kept, audit):
            if not report["ok"] or any(m["total_self"] for m in report["actors"]):
                rejected.add(t)
    if rejected:
        if any(not set(kept) - rejected for kept, _ in checks):
            return "no labels"
        # Drop the entire time instant so simultaneous hands stay consistent.
        target[list(rejected)] = x[list(rejected)]
        mask[list(rejected)] = False
        links = [link for link in links if link[0] not in rejected]
    group = dst.create_group(row["name"])
    group["input"] = x
    group["target"] = target
    group["contacts"] = np.array(links, dtype=np.int64)
    group["mask"] = mask
    group["betas"] = b
    group["gender"] = np.asarray(g, dtype="S6")
    return int(mask.any((1, 2)).sum())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("review", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    start = time.perf_counter()
    review = json.loads(args.review.read_text())
    records = json.loads((args.source / "summary.json").read_text())["results"]
    reasons = {}
    args.out.mkdir(parents=True, exist_ok=False)
    with h5py.File(args.out / "pairs.h5", "x") as dst:
        for r in records:
            n = r["name"]
            if r["status"] != "pass":
                reasons[n] = r["status"]
            elif n in review:
                reasons[n] = "semantic review"
            else:
                row = json.loads((args.source / f"{n}.json").read_text())
                assert row["status"] == "pass" and row["name"] == n
                reasons[n] = collect(row, args.source, dst)
        dst.attrs["complete"] = True
    summary = {
        "seconds": time.perf_counter() - start,
        "kept": sum(isinstance(v, int) for v in reasons.values()),
        "frames": sum(v for v in reasons.values() if isinstance(v, int)),
        "results": reasons,
    }
    (args.out / "selection.json").write_text(json.dumps(summary, indent=2))
    print(summary["kept"], summary["frames"], summary["seconds"])


if __name__ == "__main__":
    main()
