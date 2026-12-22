"""Reconstruct the saved comparison, audit both sides of every non-strike target."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from optimization.contact_footprint import anatomy, attributes, evidence
from optimization.mesh_contact import Hand, model
from optimization.palm_grip import prep
from tools.render_palm_sequences import geometry


def surface(g, b, i, c):
    h = None
    if c in "LR":
        h = Hand(g[i], b[i], c)
        prep(h)
    return anatomy(g[i], c, h)


def audit(job):
    folder, dst, row = job
    name = row["name"]
    z = np.load(folder / "fits" / f"{name}.npz")
    b, g = z["b"], z["g"]
    f = model(str(g[0])).faces.astype("i")
    report = {
        "name": name,
        "index": row["index"],
        "reading": row["reading"],
        "tracks": [],
    }
    if row["tracks"]:
        v = geometry(np.stack([z["x"], z["y"]]), b, g)[0].reshape(2, -1, 2, 10475, 3)
        cache = {}
        for tr in row["tracks"]:
            pair = tr["pair"][:2]
            surfaces = [surface(g, b, i, c) for i, c in enumerate(pair)]
            records = []
            for t, d0, d1, _ in tr["samples"]:
                rec = {"t": t, "scalar": [d0, d1]}
                for k, key in enumerate(["original", "fit"]):
                    verts = v[k, t].astype(float)
                    if (k, t) not in cache:
                        cache[k, t] = [attributes(a, f) for a in verts]
                    rec[key] = [
                        evidence(
                            verts[i],
                            verts[1 - i],
                            surfaces[i],
                            surfaces[1 - i],
                            cache[k, t][i],
                            f,
                        )
                        for i in (0, 1)
                    ]
                records.append(rec)
            report["tracks"].append(
                {"pair": pair, "spans": tr["spans"], "records": records}
            )
    (dst / f"{name}.json").write_text(
        json.dumps(report, allow_nan=False, ensure_ascii=False)
    )
    return row["index"], name


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()
    rows = json.loads((args.src / "review.json").read_text())
    args.dst.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [
            pool.submit(audit, (args.src, args.dst, r))
            for r in rows
            if "!" not in r["contacts"]
        ]
        for job in as_completed(futures):
            print(*job.result(), flush=True)
