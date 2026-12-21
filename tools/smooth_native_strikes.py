"""Reduce residual wrist acceleration around locked strikes, keeping the original timing."""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from optimization.contact_retry import get_hands
from optimization.native_strike import depth_trace
from optimization.palm_grip import ik, mag
from optimization.strike_intent import fk
from tools.repair_native_strikes import PLAN, audit


def relax(y, sol, hs, event, locked, strength, turn):
    pair, l, h = event
    j, a = sol
    z = y.copy()
    ts = np.arange(max(0, l - 8), min(len(y), h + 8))
    dist = np.maximum(l - ts, ts - h + 1)
    d2 = np.diff(np.eye(len(ts)), 2, axis=0)
    penalty = d2.T @ d2
    for i, hand in enumerate(hs):
        w = hand.wrist
        ids = [w - 4, w - 2, w]
        sl = slice(3 * i, 3 * i + 3)
        free = np.flatnonzero(
            (dist >= 1) & (dist <= 6) & [t not in locked[i, pair[i]] for t in ts]
        )
        pos = j[i, ts, w]
        # Minimum change in position subject to the fixed impact and boundary poses.
        q = np.eye(len(ts)) + strength * penalty
        disp = np.linalg.solve(q[np.ix_(free, free)], -strength * (penalty @ pos)[free])
        for u, d in zip(free, disp):
            t = ts[u]
            orientation = a[i, t, w]
            if dist[u] < 4 and turn:
                key = np.clip(t, l, h - 1)
                fraction = turn * ((4 - dist[u]) / 3) ** 2
                rot = R.from_matrix(a[i, key, w] @ orientation.T)
                orientation = (
                    R.from_rotvec(fraction * rot.as_rotvec()).as_matrix() @ orientation
                )
                fingers = slice(hand.start, hand.start + 15)
                base = R.from_rotvec(y[t, fingers, sl])
                delta = R.from_rotvec(y[key, fingers, sl]) * base.inv()
                z[t, fingers, sl] = (
                    R.from_rotvec(fraction * delta.as_rotvec()) * base
                ).as_rotvec()
            goal = pos[u] + d
            shoulder, elbow, wrist = j[i, t, ids]
            radius = mag(shoulder - elbow) + mag(elbow - wrist) - 0.1
            goal = shoulder + (goal - shoulder) * min(
                1.0, radius / max(mag(goal - shoulder), 1.0e-8)
            )
            z[t, ids, sl] = R.from_matrix(
                ik(j[i, t], a[i, t], goal, orientation, hand.side, twist_share=0.0)
            ).as_rotvec()
    return z


def run(task):
    name, src, out = task
    row = json.loads((src / f"{name}.json").read_text())
    with np.load(src / f"{name}.npz") as f:
        x, y, b, g = [f[k] for k in ("original", "raw", "betas", "gender")]
    fixed = {(i, c): set() for i in range(2) for c in "LR"}
    for rec in row["events"]:
        pair, l, h = rec["event"]
        for i, c in enumerate(pair):
            fixed[i, c].update(range(l, h))
    initial = fk(x, b, g)
    for rec in row["events"]:
        if "acceleration" not in rec["issues"]:
            continue
        event = rec["event"]
        hs = get_hands(b, g, event[0])
        solved = fk(y, b, g)
        for turn in [0.0, 0.25, 0.5, 0.75]:
            for amount in [0.25, 0.8, 2.0, 5.0, 15.0, 50.0]:
                try:
                    z = relax(y, solved, hs, event, fixed, amount, turn)
                except ValueError:
                    continue
                q = fk(z, b, g)
                report = audit(x, z, b, g, initial, q, hs, event, 10, False)
                if report["issues"]:
                    continue
                if not audit(x, z, b, g, initial, q, hs, event, 10, True)["issues"]:
                    y = z
                    break
            else:
                continue
            break
    final = fk(y, b, g)
    reports = []
    for rec in row["events"]:
        event = rec["event"]
        hs = get_hands(b, g, event[0])
        report = audit(x, y, b, g, initial, final, hs, event, 10, True)
        if not set(report["issues"]).issubset(rec["issues"]):
            return name, False
        if (depth_trace(y, hs) > 5).sum() > row["track"][event[0]]["over5"]:
            return name, False
        reports.append(report)
    if sum(len(r["issues"]) for r in reports) >= sum(
        len(r["issues"]) for r in row["events"]
    ):
        return name, False
    row["events"] = reports
    row["issues"] = sorted({s for r in reports for s in r["issues"]})
    np.savez_compressed(out / f"{name}.npz", original=x, raw=y, betas=b, gender=g)
    (out / f"{name}.json").write_text(json.dumps(row, indent=2, allow_nan=False))
    return name, True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    src = args.folder / "release"
    out = args.folder / "r4"
    shutil.copytree(src, out)
    jobs = []
    for n in json.loads(PLAN.read_text()):
        row = json.loads((src / f"{n}.json").read_text())
        if (
            "acceleration" in row["issues"]
            and row["review"]["certain"]
            and not row["missed"]
        ):
            jobs.append((n, src, out))
    torch.set_num_threads(1)
    with ProcessPoolExecutor(12) as pool:
        for result in pool.map(run, jobs):
            print(*result, flush=True)


if __name__ == "__main__":
    main()
