"""Measure every native frame. Independent of contact labels and other fitted motions."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from optimization.intent_geometry import options, region
from optimization.strike_intent import fk
from tools.run_intent_examples import load

LABELS = {}
for part, codes in zip(
    [
        "hand",
        "arm",
        "shoulder",
        "leg",
        "foot",
        "head",
        "chest",
        "back",
        "waist",
        "butt",
        "stomach",
        "neck",
    ],
    ["LR", "ab", "st", "uv", "fg", "H", "C", "B", "W", "D", "S", "N"],
):
    for (label, _), code in zip(options(part), codes):
        LABELS[code] = label


def scan(task):
    folder, row = task
    x, b, g, v, _, caps, flight = load(row)
    j, _ = fk(x, b, g)
    name = row["name"]
    ids = {k: region(label) for k, label in LABELS.items()}
    groups = [indices[:: max(1, len(indices) // 100)] for indices in ids.values()]
    which = np.repeat(np.arange(len(groups)), list(map(len, groups)))
    pts = v[:, :, np.concatenate(groups)]
    n = len(groups)
    gap = np.full((len(v), n, n), 500.0, dtype="f")
    for t, (p, q) in enumerate(pts):
        for a, b0, flip in ((p, q, False), (q, p, True)):
            d, i = cKDTree(b0).query(a, k=3, distance_upper_bound=350)
            mask = d < 350
            rr = np.broadcast_to(which[:, None], d.shape)[mask]
            cc = which[i[mask]]
            np.minimum.at(gap[t].T if flip else gap[t], (rr, cc), d[mask])
    np.savez(
        folder / "tracks" / f"{name}.npz",
        x=x,
        b=b,
        g=g,
        j=j,
        flight=flight,
        caps=caps,
        dist=gap,
        codes="".join(ids),
    )
    return name


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--examples", type=Path, default=Path("configs/interx_intent_examples.tsv")
    )
    args = p.parse_args()
    rows = list(csv.DictReader(args.examples.read_text().splitlines(), delimiter="\t"))
    (args.folder / "tracks").mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    with ProcessPoolExecutor(10) as pool:
        for n in pool.map(scan, [(args.folder, r) for r in rows]):
            print(n, flush=True)
