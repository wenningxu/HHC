"""Read back final native motions, re-run contact checks and isolate passing clips."""

import argparse
import json
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from optimization.contact_retry import get_hands
from optimization.native_strike import depth_trace, mesh
from optimization.strike_intent import fk
from tools.interx_mesh_contact import BASE, read_train
from tools.repair_native_strikes import PLAN, audit, palm_patch
from tools.trial_interx_palm import evaluate


def check(task):
    i, name, plan, source, dest = task
    row = json.loads((source / f"{name}.json").read_text())

    # Re-evaluate assembled motions. Fitting the other arm can affect pose
    # blend shapes even when a particular wrist target was locked.
    def misses(r):
        return len(r["missed"]) + sum(
            bool({"contact", "lost_contact", "self"}.intersection(e["issues"]))
            for e in r["events"]
        )

    if source.name == "r3" and misses(row):
        previous = source.parent / "r2"
        old = json.loads((previous / f"{name}.json").read_text())
        if misses(old) < misses(row):
            row, source = old, previous
    row["stage"] = source.name
    assert row["name"] == name and row["index"] == i and row["review"] == plan
    with np.load(source / f"{name}.npz") as f:
        x, y, b, g = [f[k] for k in ("original", "raw", "betas", "gender")]
    assert all(np.array_equal(a, c) for a, c in zip((x, b, g), read_train(name, BASE)))
    assert x.shape == y.shape == (row["frames"], 56, 6) and np.isfinite(y).all()
    allow = np.zeros_like(x, bool)
    todo = list(plan["events"])
    before, after = fk(x, b, g), fk(y, b, g)
    traces = {}
    for rec in row["events"]:
        pair, l, h = rec["event"]
        assert 0 <= l < h <= len(x) and h - l >= 2
        k = (l + h) // 2
        key = min((q for q in todo if q[0] == pair), key=lambda q: abs(q[1] - k))
        assert abs(k - key[1]) <= 3
        todo.remove(key)
        for actor, ch in enumerate(pair):
            side = int(ch == "R")
            ids = [
                16 + side,
                18 + side,
                20 + side,
                *range(25 + side * 15, 40 + side * 15),
            ]
            allow[max(0, key[1] - 44) : key[1] + 45, ids, 3 * actor : 3 * actor + 3] = (
                True
            )
        hands = get_hands(b, g, pair)
        report = audit(x, y, b, g, before, after, hands, rec["event"], 10, True)
        assert report["issues"] == rec["issues"] and report["contact"] == rec["contact"]
        rec["before"] = [palm_patch(v, hands) for v in zip(*mesh(x[l:h], hands))]
        rec["before_ok"] = all(
            t["ok"] and all(d["inside"] and d["points"] >= 15 for d in patch)
            for t, patch in zip(evaluate(x, hands, l, h, False), rec["before"])
        )
        rec["target"] = key[1]
        # Compare the incoming trajectory to the same original frame. Do not
        # report a direction for a hand that was essentially held in place.
        angles = []
        for actor, hand in enumerate(hands):
            u, v = [
                p[0][actor, k, hand.wrist] - p[0][actor, max(0, k - 5), hand.wrist]
                for p in (before, after)
            ]
            length = np.linalg.norm(u)
            angle = np.degrees(
                np.arccos(
                    np.clip(
                        (u @ v) / max(length * np.linalg.norm(v), 1.0e-8), -1.0, 1.0
                    )
                )
            )
            angles.append(float(angle) if length > 75 else None)
        rec["incoming_deg"] = angles
        if pair not in traces:
            d = depth_trace(y, hands)
            traces[pair] = dict(
                peak_mm=float(d.max()),
                peak_frame=int(d.argmax()),
                over5=int((d > 5).sum()),
            )
    assert todo == row["missed"] and np.array_equal(x[~allow], y[~allow])
    row["track"] = traces
    row["issues"] = [v for v in row["issues"] if v != "track"]
    if any(t["over5"] for t in traces.values()) and "penetration" not in row["issues"]:
        row["issues"].append("track")
    (dest / f"{name}.json").write_text(json.dumps(row, indent=2, allow_nan=False))
    shutil.copyfile(source / f"{name}.npz", dest / f"{name}.npz")
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--source", default="r3")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    plan = json.loads(PLAN.read_text())
    out = args.folder / "release"
    out.mkdir(exist_ok=True)
    jobs = [
        (i, n, v, args.folder / args.source, out)
        for i, (n, v) in enumerate(plan.items())
    ]
    torch.set_num_threads(1)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(check, jobs))
    passed = [r["name"] for r in rows if not r["issues"]]
    events = [v for r in rows for v in r["events"]]
    summary = dict(
        clips=len(rows),
        frames=sum(r["frames"] for r in rows),
        requested=sum(len(r["review"]["events"]) for r in rows),
        attempted=len(events),
        before=sum(e["before_ok"] for e in events),
        contact=sum(
            not {"contact", "lost_contact", "self"}.intersection(e["issues"])
            for e in events
        ),
        clean_events=sum(not e["issues"] for e in events),
        accepted=len(passed),
        names=passed,
        review={r["name"]: r["issues"] for r in rows if r["issues"]},
    )
    (args.folder / "summary.json").write_text(json.dumps(summary, indent=2))
    with zipfile.ZipFile(args.folder / "checked-native.zip", "w") as archive:
        for name in passed:
            for ext in ["npz", "json"]:
                path = out / f"{name}.{ext}"
                archive.write(path, path.name)
    print(summary)


if __name__ == "__main__":
    main()
