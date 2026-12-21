"""Reduce jerk across both contact boundaries subject to every strike of the limb."""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from optimization.contact_retry import get_hands
from optimization.native_strike import depth_trace
from optimization.palm_grip import ik, mag
from optimization.strike_intent import fk
from tools.fit_contact_phases import metrics, score


def connect(y, sol, hs, event, spans, amount, rotation):
    s, l, h = event
    j, a = sol
    z = y.copy()
    for i, hand in enumerate(hs):
        sl = slice(3 * i, 3 * i + 3)
        w = hand.wrist
        ts = np.arange(max(0, l - 12), min(len(y), h + 12))
        d = np.maximum(l - ts, ts - h + 1)
        free = (d > 0) & (d <= 9)
        for pair, lo, hi in spans:
            if pair[i] == s[i]:
                free &= (ts < lo) | (ts >= hi)
        ids = np.flatnonzero(free)
        if not len(ids):
            continue
        d2 = np.diff(np.eye(len(ts)), n=2, axis=0)
        d3 = np.diff(d2, axis=0)
        penalty = amount * (d3.T @ d3 + 0.35 * d2.T @ d2)
        q = np.eye(len(ids)) + penalty[np.ix_(ids, ids)]
        pos = j[i, ts, w]
        change = np.linalg.solve(q, -penalty[ids] @ pos)
        for u, delta in zip(ids, change):
            t = ts[u]
            wrist = a[i, t, w]
            key = np.clip(t, l, h - 1)
            if rotation and d[u] <= 4:
                v = rotation * ((5 - d[u]) / 4) ** 2
                wrist = (
                    R.from_rotvec(
                        v * R.from_matrix(a[i, key, w] @ wrist.T).as_rotvec()
                    ).as_matrix()
                    @ wrist
                )
                fingers = slice(hand.start, hand.start + 15)
                old = R.from_rotvec(y[t, fingers, sl])
                z[t, fingers, sl] = (
                    R.from_rotvec(
                        v * (R.from_rotvec(y[key, fingers, sl]) * old.inv()).as_rotvec()
                    )
                    * old
                ).as_rotvec()
            shoulder, elbow, current = j[i, t, [w - 4, w - 2, w]]
            limit = mag(shoulder - elbow) + mag(elbow - current) - 0.25
            direction = pos[u] + delta - shoulder
            goal = shoulder + direction * min(1.0, limit / mag(direction))
            arm = ik(j[i, t], a[i, t], goal, wrist, hand.side, twist_share=0.0)
            z[t, [w - 4, w - 2, w], sl] = R.from_matrix(arm).as_rotvec()
    return z


def worker(task):
    spec, src, dest = task
    n = spec["name"]
    row = json.loads((src / f"{n}.json").read_text())
    with np.load(src / f"{n}.npz") as d:
        x, y, b, g = [d[k] for k in ("original", "raw", "betas", "gender")]
    initial = fk(x, b, g)
    spans = [q["event"] for q in spec["events"]]
    pairs = {s: get_hands(b, g, s) for s, l, h in spans}
    affected = {"acceleration", "jerk", "penetration"}
    changed = False
    for idx, (s, l, h) in enumerate(spans):
        if not affected.intersection(row["events"][idx]["issues"]):
            continue
        base = y
        sol = fk(base, b, g)
        for amount, rot in [
            (0.3, 0.0),
            (2.0, 0.0),
            (9.0, 0.3),
            (0.4, 0.45),
            (0.1, 0.7),
            (0.015, 0.9),
            (15.0, 0.05),
            (1.0, 0.8),
        ]:
            try:
                z = connect(base, sol, pairs[s], spans[idx], spans, amount, rot)
            except ValueError:
                continue
            new = fk(z, b, g)

            def report(k, full):
                return metrics(
                    x,
                    z,
                    b,
                    g,
                    initial,
                    new,
                    pairs[spans[k][0]],
                    spec["events"][k],
                    full,
                )

            old = row["events"][idx]
            quick = report(idx, False)
            if score(quick) >= score(old):
                continue
            candidate = report(idx, True)
            if score(candidate) >= score(old) or not set(candidate["issues"]).issubset(
                old["issues"]
            ):
                continue
            if candidate["peak_mm"] > max(5, old["peak_mm"]):
                continue
            others = [
                k
                for k, (pair, left, right) in enumerate(spans)
                if k != idx and left < h + 28 and right > l - 28
            ]
            out = list(row["events"])
            out[idx] = candidate
            for k in others:
                out[k] = report(k, True)
                if set(out[k]["issues"]) - set(row["events"][k]["issues"]):
                    break
            else:
                if sum(map(score, out)) >= sum(map(score, row["events"])):
                    continue
                trace = depth_trace(z, pairs[s])
                if (trace > 5).sum() > row["track"][s]["over5"]:
                    continue
                for q, previous in zip(out, row["events"]):
                    q["trial"] = previous["trial"]
                row["events"] = out
                row["track"][s] = dict(
                    peak_mm=float(trace.max()),
                    peak_frame=int(trace.argmax()),
                    over5=int((trace > 5).sum()),
                )
                y = z
                changed = True
                if not affected.intersection(candidate["issues"]):
                    break
    if changed:
        row["issues"] = sorted(
            set(
                [v for v in row["issues"] if v in ("semantics", "unreachable")]
                + sum([r["issues"] for r in row["events"]], [])
            )
        )
        if any(v["over5"] for v in row["track"].values()):
            row["issues"].append("track")
        np.savez_compressed(dest / f"{n}.npz", original=x, raw=y, betas=b, gender=g)
        (dest / f"{n}.json").write_text(
            json.dumps(row, indent=2, allow_nan=False, ensure_ascii=False)
        )
    return row["index"], changed, row["issues"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    src = args.folder / "polished"
    dest = args.folder / "release"
    if not src.exists():
        shutil.copytree(dest, src)
    jobs = []
    for r in json.loads((args.folder / "intervals.json").read_text()):
        row = json.loads((src / (r["name"] + ".json")).read_text())
        if set(row["issues"]).intersection(("acceleration", "jerk", "penetration")):
            jobs.append((r, src, dest))
    torch.set_num_threads(1)
    with ProcessPoolExecutor(12) as pool:
        for result in as_completed([pool.submit(worker, j) for j in jobs]):
            print(*result.result(), flush=True)


if __name__ == "__main__":
    main()
