"""Build floor-aligned originals first, then fit the hand pairs at those heights."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from optimization.contact_retry import get_hands
from optimization.native_floor import ground, refit_arms
from optimization.native_strike import depth_trace
from optimization.phase_fit import correct_contacts
from optimization.strike_intent import fk
from tools.fit_contact_phases import metrics, score
from tools.interx_mesh_contact import BASE, read_train
from tools.render_palm_sequences import geometry, intervals
from tools.repair_native_strikes import PLAN


def run(job):
    plan, src, out, rebalance = job
    n = plan["name"]
    idx = plan["index"]
    unaligned, b, g = read_train(n, BASE)
    vertices, _ = geometry(unaligned[None], b, g)
    x, flight, sole = ground(unaligned, g, vertices[0], plan["captions"])
    oldfloor = float(np.percentile(vertices[0, :, :, 1].min(1), 8))
    del vertices
    delta = (x[:, 55, [1, 4]].astype(float) - unaligned[:, 55, [1, 4]]) * 1000
    low = sole.min(1)
    info = dict(
        plane_y_m=0,
        previous_floor_mm=oldfloor,
        airborne=[intervals(mask) for mask in flight],
        old_gap_mm=np.median(low - oldfloor, axis=1).tolist(),
        root_shift_mm=np.median(delta, axis=0).tolist(),
        support_mm=[
            np.percentile((low[i] + delta[:, i])[~flight[i]], [0, 50, 95, 100]).tolist()
            for i in range(2)
        ],
    )
    with np.load(src / f"{n}.npz") as d:
        assert all(
            np.array_equal(a, d[k])
            for a, k in zip((unaligned, b, g), ("original", "betas", "gender"))
        )
        seed = d["raw"]
    initial = fk(x, b, g)
    spans = [q["event"] for q in plan["events"]]
    pairs = {s: get_hands(b, g, s) for s in set(e[0] for e in spans)}
    best = None
    previous = json.loads((src / f"{n}.json").read_text()) if rebalance else None
    trials = [(0.5, 0.1, 0.0), (0.35, 0.55, 0.0), (0.65, 0.35, 0.0), (0.5, 0.85, 0.0)]
    if rebalance:
        trials.extend(
            (w, 0.1, a) for a in (1.0, 0.65) for w in (0.5, 0.25, 0.75, 0.1, 0.9)
        )
    for weight, twist, balance in trials:
        if (
            best is not None
            and balance
            and not set(v for r in best[2] for v in r["issues"]).difference(
                previous["issues"]
            )
        ):
            break
        try:
            z = (
                refit_arms(seed, x, b, g, spans, weight, twist, balance)
                if spans
                else x.copy()
            )
            for s, l, h in spans:
                correct_contacts(z, b, g, pairs[s], l, h)
        except ValueError:
            continue
        final = fk(z, b, g)
        reports = []
        for spec in plan["events"]:
            s = spec["event"][0]
            report = metrics(x, z, b, g, initial, final, pairs[s], spec, True)
            report["trial"] = [weight, twist, balance]
            reports.append(report)
        total = sum(score(r) for r in reports)
        if not best or total < best[0]:
            best = (total, z, reports)
        if not any(
            set(r["issues"]).intersection(
                ("contact", "self", "lost_contact", "other_body", "arm", "penetration")
            )
            or (rebalance and set(r["issues"]).difference(previous["issues"]))
            for r in reports
        ):
            break
    if best is None:
        raise ValueError(n)
    _, y, reports = best
    issues = [v for r in reports for v in r["issues"]]
    if plan["notes"]:
        issues.append("semantics")
    track = {}
    for s, hs in pairs.items():
        depth = depth_trace(y, hs)
        track[s] = dict(
            peak_mm=float(depth.max()),
            peak_frame=int(depth.argmax()),
            over5=int((depth > 5).sum()),
        )
        if depth.max() > 5:
            issues.append("track")
    row = dict(
        plan,
        rebalance=rebalance,
        events=reports,
        frames=len(x),
        missed=plan["deferred"],
        track=track,
        issues=sorted(set(issues)),
        ground=info,
    )
    assert np.isfinite(y).all() and np.array_equal(x[:, 55], y[:, 55])
    np.savez_compressed(
        out / f"{n}.npz",
        unaligned=unaligned,
        original=x,
        raw=y,
        betas=b,
        gender=g,
        airborne=flight,
    )
    (out / f"{n}.json").write_text(
        json.dumps(row, indent=2, ensure_ascii=False, allow_nan=False)
    )
    return idx, n, row["issues"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--rebalance", action="store_true")
    parser.add_argument("--source", type=Path, default=Path("output/phase21"))
    parser.add_argument("--ids", type=int, nargs="+")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    plans = json.loads((args.source / "intervals.json").read_text())
    assert [p["name"] for p in plans] == list(json.loads(PLAN.read_text()))
    dest = args.folder / "first"
    dest.mkdir(parents=True, exist_ok=True)
    (args.folder / "intervals.json").write_text(
        json.dumps(plans, indent=2, ensure_ascii=False)
    )
    torch.set_num_threads(1)
    with ProcessPoolExecutor(args.workers) as pool:
        for res in as_completed(
            [
                pool.submit(
                    run, (plans[i], args.source / "release", dest, args.rebalance)
                )
                for i in (args.ids or range(len(plans)))
            ]
        ):
            print(*res.result(), flush=True)


if __name__ == "__main__":
    main()
