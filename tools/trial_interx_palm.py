"""CPU throughput and geometry trial on a frozen list of augmented Inter-X clips."""

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from optimization.palm_events import detect, drive, select_events
from optimization.palm_grip import mag, skeleton
from tools.interx_mesh_contact import DONOR, read_train
from tools.refine_interx_palm_grip import measure


def evaluate(poses, hs, t0, t1, grip):
    frames = poses[t0:t1]
    vs = [
        h(torch.tensor(frames[:, :, i * 3 : i * 3 + 3]).double())[0].numpy() * 1000
        for i, h in enumerate(hs)
    ]
    result = []
    for k, verts in enumerate(zip(*vs)):
        actors = measure(hs, verts)
        good = all(
            m["peak_mm"] <= 3
            and not m["hand_self"]
            and (
                max(map(abs, m["distal_min_mm"])) <= 3
                if grip
                else m["palm_points"] >= 15
            )
            for m in actors
        )
        result.append({"t": t0 + k, "actors": actors, "ok": good})
    return result


def inspect(x, y, b, g, j, hs, event, grip):
    _hands, lo, hi = event
    begin = max(0, lo - 3)
    end = min(len(y), hi + 3)
    before = evaluate(x, hs, begin, end, grip)
    after = evaluate(y, hs, begin, end, grip)
    body = []
    for i, h in enumerate(hs):
        raw = y[:, :, 3 * i : 3 * i + 3]
        arm = skeleton(raw, b[i], g[i])[0]
        delta = mag(arm[lo:hi, h.wrist] - j[i, lo:hi, h.wrist])
        angular = []
        for joint in [h.wrist - 4, h.wrist - 2, h.wrist]:
            r = R.from_rotvec(raw[max(0, lo - 8) : hi + 8, joint])
            angular.append(float(np.degrees((r[1:] * r[:-1].inv()).magnitude()).max()))
        body.append(
            {
                "wrist_mm": float(delta.max()),
                "elbow_mm": float(
                    mag(arm[lo:hi, h.wrist - 2] - j[i, lo:hi, h.wrist - 2]).max()
                ),
                "wrist_deg": float(np.degrees(mag(raw[lo:hi, h.wrist])).max()),
                "step_deg": max(angular),
            }
        )

    def good(rows):
        return [r["t"] for r in rows if lo <= r["t"] < hi and r["ok"]]

    frames = good(after)
    issues = []
    if len(frames) < (0.9 if grip else 1) * (hi - lo):
        issues.append("contact")
    if max(a["peak_mm"] for r in after for a in r["actors"]) > 5:
        issues.append("depth")
    if any(a["hand_self"] for r in after if lo <= r["t"] < hi for a in r["actors"]):
        issues.append("self")
    if any(
        m["wrist_mm"] > 180
        or m["elbow_mm"] > 180
        or m["wrist_deg"] > 80
        or m["step_deg"] > 40
        for m in body
    ):
        issues.append("arm")
    return {
        "event": event,
        "body": body,
        "before": before,
        "after": after,
        "old_good": good(before),
        "good": frames,
        "issues": issues,
    }


def job(task):
    name, out = task
    start = time.perf_counter()
    row = {"name": name, "pid": os.getpid(), "status": "skip", "events": []}
    try:
        grip = "A028" in name
        x, b, g = read_train(name, DONOR)
        mask = np.load(DONOR / "contact" / f"{name}.npy").astype(bool)
        if len(mask) != len(x):
            raise ValueError("mask length")
        options, j, a = detect(x, b, g, mask, grip)
        events = select_events(options, mask, grip)
        row.update(
            options=options, plan=events, frames=len(x), contact_frames=int(mask.sum())
        )
        if not events:
            row["reason"] = "no timing" if not options else "ambiguous or distant"
        else:
            y = x.copy()
            sets = []
            pre = time.perf_counter()
            for event in events:
                y, hs = drive(y, b, g, j, a, event, grip)
                sets.append(hs)
            solved = time.perf_counter()
            row["events"] = [
                inspect(x, y, b, g, j, h, e, grip) for h, e in zip(sets, events)
            ]
            row["solve_s"] = solved - pre
            row["audit_s"] = time.perf_counter() - solved
            row["status"] = (
                "review" if any(e["issues"] for e in row["events"]) else "pass"
            )
            np.savez_compressed(
                out / f"{name}.npz", raw=y, original=x, betas=b, gender=g
            )
    except ValueError as exc:
        row.update(status="error", reason=str(exc))
    row["seconds"] = time.perf_counter() - start
    (out / f"{name}.json").write_text(json.dumps(row, allow_nan=False))
    return {k: v for k, v in row.items() if k not in ("events", "options")} | {
        "flags": [e["issues"] for e in row["events"]]
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--names", type=Path, default=Path("configs/interx_palm100.txt"))
    args = p.parse_args()
    names = args.names.read_text().splitlines()
    if len(names) != len(set(names)) or any(
        n != Path(n).name or not ("A016" in n or "A028" in n) for n in names
    ):
        p.error("invalid list")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    start = time.perf_counter()
    with mp.get_context("fork").Pool(args.workers) as pool:
        rows = []
        for r in pool.imap_unordered(job, [(n, args.out) for n in names], chunksize=1):
            rows.append(r)
            print(
                len(rows),
                r["name"][:16],
                r["status"],
                r.get("reason", r["flags"]),
                flush=True,
            )
    elapsed = time.perf_counter() - start
    doc = {
        "wall_s": elapsed,
        "workers": args.workers,
        "results": sorted(rows, key=lambda r: names.index(r["name"])),
    }
    (args.out / "summary.json").write_text(json.dumps(doc, indent=2))
    print(elapsed)


if __name__ == "__main__":
    main()
