"""Compare hand vs arm evidence throughout the original clip, without loading any timing report."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from optimization.grasp_support import traces
from tools.audit_contact_footprints import surface
from tools.render_palm_sequences import geometry


def run(task):
    src, dst, row = task
    name = row["name"]
    z = np.load(src / "tracks" / f"{name}.npz")
    b, g, x, j = [z[k] for k in ("b", "g", "x", "j")]
    v = geometry(x[None], b, g)[0].reshape(len(x), 2, -1, 3)
    result = []
    for pair in row["contacts"].split():
        if len(pair) != 2 or set(pair) - set("LRab"):
            continue
        for actor, c in enumerate(pair):
            if c not in "LR":
                continue
            side = int(pair[1 - actor] in "Rb")
            obj = [surface(g, b, 1 - actor, s[side]) for s in ["LR", "ab"]]
            result.append(
                dict(
                    pair=pair,
                    actor=actor,
                    **traces(v, j, surface(g, b, actor, c), *obj, actor, side),
                )
            )
    (dst / f"{name}.json").write_text(json.dumps(result))
    return name, [
        (r["pair"], r["actor"], r["hand_runs"], r["arm_runs"]) for r in result
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    args = p.parse_args()
    args.dst.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    rows = list(
        csv.DictReader(
            Path("configs/interx_interaction_roles.tsv").read_text().splitlines(),
            delimiter="\t",
        )
    )
    with ProcessPoolExecutor(9) as pool:
        for name, detail in pool.map(
            run,
            [
                (args.src, args.dst, row)
                for row in rows
                if any(
                    len(pair) == 2
                    and not set(pair) - set("LRab")
                    and set(pair) & set("LR")
                    for pair in row["contacts"].split()
                )
            ],
        ):
            print(name, detail, flush=True)
