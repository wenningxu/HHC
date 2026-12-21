"""Fit the original approach, full contact interval and release on native Inter-X."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from optimization.contact_retry import get_hands
from optimization.native_strike import depth_trace, mesh
from optimization.palm_grip import mag
from optimization.phase_fit import bridge, solve
from optimization.strike_intent import fk
from tools.interx_mesh_contact import BASE, read_train
from tools.repair_native_strikes import audit, palm_patch
from tools.smooth_native_strikes import relax

TRIALS = [
    (1.5, 0.95, 0.25, 40, 2.0, True),
    (1.9, 0.70, 0.5, 55, 1.0, False),
    (1.2, 0.95, 0.7, 75, 1.0, False),
    (2.1, 1.0, 0.15, 90, 4.0, True),
    (1.25, 0.30, 0.25, 18, 4.0, False),
]


def metrics(x, y, b, g, orig, sol, hs, spec, full):
    event = spec["event"]
    pair, l, h = event
    rep = audit(x, y, b, g, orig, sol, hs, event, 12, full)
    rep.update(spec)
    rep["incoming_deg"] = []
    rep["release_deg"] = []
    lo = max(0, l - 18)
    hi = min(len(x), h + 18)
    for i, hand in enumerate(hs):
        w = hand.wrist
        for key, k, t in [
            ("incoming_deg", l, max(0, l - 6)),
            ("release_deg", h - 1, min(len(x) - 1, h + 5)),
        ]:
            d, v = [a[0][i, k, w] - a[0][i, t, w] for a in (orig, sol)]
            angle = (
                float(
                    np.degrees(
                        np.arccos(
                            np.clip((d @ v) / max(mag(v) * mag(d), 1.0e-6), -1, 1)
                        )
                    )
                )
                if mag(d) > 75
                else None
            )
            rep[key].append(angle)
            if angle is not None and angle > 40:
                rep["issues"].append("swing")
        kin = rep["kinematics"][i]
        kin["jerk"] = [
            float(mag(np.diff(q[0][i, lo:hi, w], n=3, axis=0)).max())
            for q in (orig, sol)
        ]
        kin["join_acc"] = [
            float(
                max(
                    mag(np.diff(q[0][i, max(0, t - 2) : t + 3, w], n=2, axis=0)).max()
                    for t in [l, h - 1]
                )
            )
            for q in (orig, sol)
        ]
        if kin["jerk"][1] > max(48.0, 1.25 * kin["jerk"][0]) or kin["jerk"][1] > 145:
            rep["issues"].append("jerk")
        if kin["acc_mm_frame2"][1] > 100:
            rep["issues"].append("acceleration")
    rep["issues"] = sorted(set(rep["issues"]))
    if full:
        rep["before"] = [palm_patch(v, hs) for v in zip(*mesh(x[l:h], hs))]
    return rep


def score(rep):
    cost = sum(
        {
            "contact": 10000,
            "lost_contact": 10000,
            "self": 2000,
            "other_body": 2000,
            "penetration": 800,
            "swing": 300,
            "intent": 150,
            "arm": 120,
            "acceleration": 110,
            "jerk": 100,
        }[s]
        for s in rep["issues"]
    )
    cost += max(0, rep["peak_mm"] - 5) * 30 + max(rep["impact_mm"]) * 3
    cost += sum(
        a["jerk"][1] * 0.25 + a["join_acc"][1] * 0.35 + a["step_deg"] * 0.7
        for a in rep["kinematics"]
    )
    cost += sum(z["center_deg"] * 0.45 + z["shift_mm"] * 0.06 for z in rep["intent"])
    return cost


def fit(x, b, g, orig, prior, old, rec):
    event = rec["event"]
    s, l, h = event
    hs = get_hands(b, g, s)
    seed = min(
        (e for e in old["events"] if e["event"][0] == s),
        key=lambda e: abs(e["target"] - rec["hint"]),
    )
    # The old fit supplies just a pair-specific relative contact pose. No
    # durations, wrist positions or transition samples are copied from it.
    k = sum(seed["event"][1:]) // 2
    fixed = {(i, c): set(range(l, h)) for i, c in enumerate(s)}
    best = None
    for num, params in enumerate(TRIALS):
        try:
            base = solve(x, b, g, hs, event, (k, prior[k]), params)
        except ValueError:
            continue
        variants = [base]
        for width, strength, turn in [
            (1.45, 2, 0.32),
            (1.1, 0.45, 0.5),
            (2.1, 4, 0.55),
        ]:
            u = bridge(base, hs, event, width)
            try:
                variants.append(relax(u, fk(u, b, g), hs, event, fixed, strength, turn))
            except ValueError:
                continue
        for step, z in enumerate(variants):
            sol = fk(z, b, g)
            r = metrics(x, z, b, g, orig, sol, hs, rec, False)
            if best and score(r) >= best[0]:
                continue
            r = metrics(x, z, b, g, orig, sol, hs, rec, True)
            if best is None or score(r) < best[0]:
                best = score(r), z, r, [num, step]
            if "self" in r["issues"] or "contact" in r["issues"]:
                break
        if best and not best[2]["issues"] and num >= 1:
            break
    return best


def run(job):
    row, folder, source = job
    n = row["name"]
    x, b, g = read_train(n, BASE)
    y = x.copy()
    orig = fk(x, b, g)
    events = row["events"]
    row.update(frames=len(x), events=[], issues=[], track={}, missed=row["deferred"])
    if row["notes"]:
        row["issues"].append("semantics")
    if events:
        old = json.loads((source / f"{n}.json").read_text())
        with np.load(source / f"{n}.npz") as d:
            assert all(
                np.array_equal(d[k], v)
                for k, v in zip(("original", "betas", "gender"), (x, b, g))
            )
            prior = d["raw"]
    for rec in events:
        s, l, h = rec["event"]
        result = fit(x, b, g, orig, prior, old, rec)
        if result is None:
            row["missed"].append([s, rec["hint"]])
            row["issues"].append("unreachable")
            continue
        _, z, _, rec["trial"] = result
        for i, ch in enumerate(s):
            side = int(ch == "R")
            ids = [
                16 + side,
                18 + side,
                20 + side,
                *range(25 + 15 * side, 40 + 15 * side),
            ]
            sl = slice(i * 3, i * 3 + 3)
            left = max(
                [
                    other["event"][2]
                    for other in events
                    if other["event"][0][i] == ch and other["event"][2] <= l
                ]
                + [-100]
            )
            right = min(
                [
                    other["event"][1]
                    for other in events
                    if other["event"][0][i] == ch and other["event"][1] >= h
                ]
                + [len(x) + 100]
            )
            lo = max(0, (left + l) // 2)
            hi = min(len(x), (right + h) // 2)
            y[lo:hi, ids, sl] = z[lo:hi, ids, sl]
        row["events"].append(rec)
    final = fk(y, b, g)
    for q, rec in enumerate(row["events"]):
        s, l, h = rec["event"]
        hs = get_hands(b, g, s)
        report = metrics(x, y, b, g, orig, final, hs, rec, True)
        row["events"][q] = report
        row["issues"] += report["issues"]
        if s not in row["track"]:
            trace = depth_trace(y, hs)
            row["track"][s] = dict(
                peak_mm=float(trace.max()),
                peak_frame=int(trace.argmax()),
                over5=int((trace > 5).sum()),
            )
            if trace.max() > 5:
                row["issues"].append("track")
    row["issues"] = sorted(set(row["issues"]))
    assert np.isfinite(y).all() and np.array_equal(y[:, 55], x[:, 55])
    np.savez_compressed(folder / f"{n}.npz", raw=y, original=x, betas=b, gender=g)
    (folder / f"{n}.json").write_text(
        json.dumps(row, ensure_ascii=False, indent=2, allow_nan=False)
    )
    return row["index"], n, row["issues"], [r["trial"] for r in row["events"]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--source", type=Path, default=Path("output/native21/release"))
    p.add_argument("--dest", default="release")
    p.add_argument("--ids", type=int, nargs="+")
    p.add_argument("--workers", type=int, default=14)
    args = p.parse_args()
    rows = json.loads((args.folder / "intervals.json").read_text())
    out = args.folder / args.dest
    out.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    with ProcessPoolExecutor(args.workers) as pool:
        for result in as_completed(
            [
                pool.submit(run, (rows[i], out, args.source))
                for i in (args.ids or range(len(rows)))
            ]
        ):
            print(*result.result(), flush=True)


if __name__ == "__main__":
    main()
