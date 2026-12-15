"""Flag possible penetration for planned hand pairs over each entire retained clip."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import igl
import numpy as np
import torch
from igl.copyleft import cgal

from optimization.contact_retry import get_hands


def run(task):
    p, k, n = task
    info = json.loads((p / "full" / f"{k:02}.json").read_text())
    if not info["kept"]:
        return
    with np.load(p / "release" / f"{n}.npz") as v:
        y, b, g = [v[a] for a in ("raw", "betas", "gender")]
    touched = np.zeros(len(y), bool)
    for l, r in info["edits"]:
        touched[l:r] = True
    out = []
    for pair in sorted({s for s, _, _ in info["plan"]}):
        hs = get_hands(b, g, pair)
        vv = [
            h(torch.tensor(y[:, :, 3 * i : 3 * i + 3]).double())[0].numpy() * 1000
            for i, h in enumerate(hs)
        ]
        for t, vertices in enumerate(zip(*vv)):
            peak = 0
            for i, h in enumerate(hs):
                o = hs[1 - i]
                a, q = vertices[i], vertices[1 - i]
                if (
                    (a[h.active].min(0) > q.max(0)) | (a[h.active].max(0) < q.min(0))
                ).any():
                    continue
                f = h.faces[(h.part[h.faces] >= 0).any(axis=1)]
                hit = cgal.intersect_other(a, f, q, o.faces, detect_only=True)[0]
                if not len(hit):
                    continue
                d, face, _, _ = igl.signed_distance(
                    a[h.active], q, o.faces, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
                )
                # Do not treat signed distances to the open cut through the elbow as penetrations.
                inside = (o.part[o.faces[face]] >= 0).any(1)
                peak = max(peak, float(-d[inside].min(initial=0)))
            if peak > 5:
                out.append(
                    {
                        "pair": pair,
                        "frame": t,
                        "edited": bool(touched[t]),
                        "peak": round(peak, 2),
                        "core": any(
                            s == pair and lo <= t < hi for s, lo, hi in info["plan"]
                        ),
                    }
                )
    print(k, len(out), max((z["peak"] for z in out), default=0), flush=True)
    return k, out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("output/palm15"))
    parser.add_argument("--workers", type=int, default=13)
    args = parser.parse_args()
    torch.set_num_threads(1)
    names = Path("configs/interx_palm100.txt").read_text().splitlines()
    tasks = [(args.folder, i, n) for i, n in enumerate(names)]
    with mp.get_context("fork").Pool(args.workers) as pool:
        rows = dict(a for a in pool.imap_unordered(run, tasks) if a)
    (args.folder / "transitions.json").write_text(
        json.dumps(rows, indent=2, sort_keys=True)
    )


if __name__ == "__main__":
    main()
