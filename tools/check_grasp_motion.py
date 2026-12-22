"""Check the full grip and its transitions against the entire opposing body and both hands."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import igl
import numpy as np
import torch
from igl.copyleft import cgal

from optimization.mesh_contact import Hand, model
from optimization.palm_grip import mag
from optimization.strike_intent import fk
from tools.render_palm_sequences import geometry


def run(path):
    r = json.loads(path.read_text())
    z = np.load(path.with_suffix(".npz"))
    b, g = z["b"], z["g"]
    y = z["candidate"]
    vs = geometry(y[None], b, g)[0].reshape(len(y), 2, -1, 3).astype(float)
    faces = model(str(g[0])).faces.astype("i")
    j = fk(y, b, g)[0]
    results = []
    for q in r["events"]:
        i = q["actor"]
        h = Hand(g[i], b[i], q["pair"][i])
        lo, hi = q["start"], q["end"]
        samples = []
        for t in range(max(0, lo - 14), min(len(y), hi + 14)):
            a, u = vs[t, i], vs[t, 1 - i]
            d = igl.signed_distance(
                a[h.ids[h.active]], u, faces, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
            )[0]
            hit = cgal.remesh_self_intersections(a[h.ids], h.faces, detect_only=True)[2]
            active = (h.part[h.faces] >= 0).any(1)
            own = int(active[hit].any(axis=1).sum())
            samples.append([t, round(float(max(0, -d.min())), 2), own])
        held = [q for q in samples if lo <= q[0] < hi]
        free = [q for q in samples if not lo <= q[0] < hi]
        results.append(
            {
                "samples": samples,
                "peak_hold": max(held, key=lambda s: s[1]),
                "peak_edge": max(free, key=lambda s: s[1]),
                "self_frames": sum(q[2] > 0 for q in samples),
                "wrist_max": round(
                    float(np.degrees(mag(y[lo:hi, h.wrist, i * 3 : i * 3 + 3])).max()),
                    2,
                ),
                "elbow_travel": round(
                    float(mag(j[i, lo:hi, h.wrist - 2] - j[i, lo, h.wrist - 2]).max()),
                    2,
                ),
            }
        )
    path.with_suffix(".check.json").write_text(json.dumps(results))
    return r["name"], [
        (
            q["peak_hold"],
            q["peak_edge"],
            q["self_frames"],
            q["wrist_max"],
            q["elbow_travel"],
        )
        for q in results
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dst", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    with ProcessPoolExecutor(6) as pool:
        for result in pool.map(run, sorted(args.dst.glob("G*R???.json"))):
            print(*result, flush=True)
