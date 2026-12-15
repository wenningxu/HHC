"""Retry reviewed Inter-X events on the original train split; verify the composed motion."""

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from optimization.contact_retry import get_hands, retry, stabilize
from optimization.palm_events import drive
from optimization.palm_grip import skeleton
from tools.interx_mesh_contact import DONOR, read_train
from tools.trial_interx_palm import inspect


def patch(x, y, events):
    # Construct a single joint track. All contact cores remain exact. Adjacent
    # strokes blend between their approach and separation anchors in SO(3).
    for i in (0, 1):
        for side in (0, 1):
            intervals = sorted(
                [(l, h, v) for (s, l, h), v in events if s[i] == "LR"[side]],
                key=lambda r: r[0],
            )
            ids = [
                16 + side,
                18 + side,
                20 + side,
                *range(25 + 15 * side, 40 + 15 * side),
            ]
            sl = slice(3 * i, 3 * i + 3)
            for k, (lo, hi, v) in enumerate(intervals):
                start = max(0, lo - 10)
                stop = min(len(x), hi + 10)
                if k:
                    _, last, prev = intervals[k - 1]
                    if last > lo:
                        raise ValueError("overlapping contacts")
                    if lo - last < 20:
                        left = min(last + 2, (lo + last - 1) // 2)
                        start = max(lo - 3, left + 1)
                        a = R.from_rotvec(prev[left, ids, sl])
                        b = R.from_rotvec(v[start, ids, sl])
                        delta = (a.inv() * b).as_rotvec()
                        for t in range(left + 1, start):
                            y[t, ids, sl] = (
                                a * R.from_rotvec(delta * ((t - left) / (start - left)))
                            ).as_rotvec()
                y[start:stop, ids, sl] = v[start:stop, ids, sl]
    return y


def quality(e):
    return (len(e["issues"]), -len(e["good"]), sum(m["step_deg"] for m in e["body"]))


def plans(row, rec, grip):
    if not grip:
        return [[s, t - 1, t + 2] for s, t in rec["events"]]
    if rec["pair"] is None:
        return row["plan"]
    if "window" in rec:
        return [[rec["pair"], *rec["window"]]]
    return [[rec["pair"], l, u] for _, l, u in row["plan"]]


def job(task):
    name, rec, base, dest, second = task
    started = time.perf_counter()
    grip = "A028" in name
    original = json.loads((base / (name + ".json")).read_text())
    events = plans(original, rec, grip)
    x, b, g = read_train(name, DONOR)
    j, a = map(
        np.array,
        zip(*(skeleton(x[:, :, i * 3 : i * 3 + 3], b[i], g[i]) for i in range(2))),
    )
    row = {
        "name": name,
        "status": "skip",
        "plan": events,
        "events": [],
        "attempts": [],
        "selected": [],
        "previous": original["status"],
        "review": rec,
        "pid": os.getpid(),
    }
    segments = []
    try:
        if not events:
            raise ValueError("no supported hand pair")
        for event in events:
            hs = get_hands(b, g, event[0])
            if not 0 <= event[1] < event[2] <= len(x):
                raise ValueError("out of bounds")
            best = None
            attempts = []
            row["attempts"].append(attempts)
            methods = [1, 0, 2, 3, 4, "legacy"] if not grip else [0, 1, 2, 3, 4]
            if second:
                methods = [5, 6, 7, 8, 9]
            if event in original["plan"] and original["events"]:
                methods.insert(0, "previous")
            for method in methods:
                try:
                    if method == "previous":
                        v = np.load(base / (name + ".npz"))["raw"]
                    elif method == "legacy":
                        v, _ = drive(x, b, g, j, a, event, grip)
                    else:
                        z, jj, aa = (
                            stabilize(x, b, g, event, method) if grip else (x, j, a)
                        )
                        v, _ = retry(z, b, g, jj, aa, event, grip, method)
                    if not np.isfinite(v).all():
                        raise ValueError("invalid candidate")
                    outcome = inspect(x, v, b, g, j, hs, event, grip)
                    attempts.append([method, outcome["issues"]])
                    usable = any(
                        r["ok"]
                        and event[1] <= r["t"] < event[2]
                        and not any(m["total_self"] for m in r["actors"])
                        for r in outcome["after"]
                    )
                    rank = (quality(outcome)[0], not usable, *quality(outcome)[1:])
                    if best is None or rank < best[0]:
                        best = rank, v, method
                    if not outcome["issues"] and usable:
                        break
                except ValueError as exc:
                    attempts.append([method, str(exc)])
            if best is None:
                raise ValueError("unreachable")
            segments.append((event, best[1]))
            row["selected"].append(best[2])
        y = segments[0][1] if grip else patch(x, x.copy(), segments)
        row["events"] = [
            inspect(x, y, b, g, j, get_hands(b, g, e[0]), e, grip) for e in events
        ]
        row["status"] = "review" if any(e["issues"] for e in row["events"]) else "pass"
        np.savez_compressed(
            dest / (name + ".npz"), original=x, raw=y, betas=b, gender=g
        )
    except ValueError as exc:
        row["reason"] = str(exc)
        if events:
            row["status"] = "error"
    row["seconds"] = time.perf_counter() - started
    (dest / (name + ".json")).write_text(json.dumps(row, allow_nan=False))
    return {k: v for k, v in row.items() if k not in ("events", "review", "attempts")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--second", action="store_true")
    p.add_argument("--base", type=Path, default=Path("output/palm100/run4"))
    p.add_argument("--names", type=Path, default=Path("configs/interx_palm100.txt"))
    p.add_argument("--workers", type=int, default=20)
    args = p.parse_args()
    names = args.names.read_text().splitlines()
    plans = {}
    for kind in ["grip", "strike"]:
        plans.update(
            json.loads(Path(f"configs/interx_{kind}_review15.json").read_text())
        )
    if not set(names) <= plans.keys() or len(set(names)) != len(names):
        raise ValueError("invalid selection")
    args.out.mkdir(parents=True, exist_ok=False)
    holds = {
        n: plans[n]["reason"]
        for n in names
        if not plans[n]["certain"] or plans[n].get("extra")
    }
    (args.out / "excluded.json").write_text(
        json.dumps(holds, ensure_ascii=False, indent=2)
    )
    torch.set_num_threads(1)
    start = time.perf_counter()
    with mp.get_context("fork").Pool(args.workers) as pool:
        rows = []
        for r in pool.imap_unordered(
            job,
            [(n, plans[n], args.base, args.out, args.second) for n in names],
            chunksize=1,
        ):
            rows.append(r)
            print(
                len(rows),
                names.index(r["name"]),
                r["status"],
                r["selected"],
                round(r["seconds"], 2),
                flush=True,
            )
    doc = {
        "wall_s": time.perf_counter() - start,
        "workers": args.workers,
        "results": sorted(rows, key=lambda r: names.index(r["name"])),
    }
    (args.out / "summary.json").write_text(json.dumps(doc, indent=2))
    print(doc["wall_s"])


if __name__ == "__main__":
    main()
