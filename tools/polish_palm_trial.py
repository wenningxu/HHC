"""Reinspect the complete clip after projecting difficult strike frames."""

import argparse
import json
import multiprocessing as mp
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from optimization.contact_retry import clear, get_hands
from optimization.strike_adjust import geometry, project, unfold
from tools.collect_palm_trial import outside_hits
from tools.retry_palm_trial import patch, retry
from tools.trial_interx_palm import inspect


def has_labels(e):
    return any(
        r["t"] in e["good"] and not any(a["total_self"] for a in r["actors"])
        for r in e["after"]
    )


def rescue(x, y, b, g, row):
    plan = [e.copy() for e in row["plan"]]
    j, a = geometry(x, b, g)
    segments = []
    for event, e in zip(plan, row["events"]):
        if any(m["wrist_mm"] > 180 or m["elbow_mm"] > 180 for m in e["body"]):
            # Search only within three frames of a reviewed strike. Keep the
            # full 3-frame interval and the original hand assignment.
            s, lo, hi = event
            t = np.arange(max(1, lo - 2), min(len(x) - 1, hi + 2))
            diff = j[0, t, 20 + int(s[0] == "R")] - j[1, t, 20 + int(s[1] == "R")]
            center = int(t[np.linalg.norm(diff, axis=1).argmin()])
            event[1:] = [center - 1, center + 2]
            v, _ = retry(x, b, g, j, a, event, False, 0)
        else:
            v = y
        segments.append((event, v))
    if plan != row["plan"]:
        z = project(x, patch(x, x.copy(), segments), b, g, plan)
    else:
        z = y.copy()
    for ev in plan:
        z = unfold(x, z, b, g, ev)
    return z, plan


def job(task):
    src, dst, info, final = task
    n = info["name"]
    before = src / (n + ".npz")
    path = src / (n + ".json")
    row = json.loads(path.read_text())
    if (
        final
        and "A028" in n
        and row["status"] == "pass"
        and row["review"]["certain"]
        and not row["review"]["extra"]
    ):
        with np.load(before) as data:
            x, y, b, g = [data[k] for k in ("original", "raw", "betas", "gender")]
        (event,) = row["plan"]
        hs = get_hands(b, g, event[0])

        def clean(z, e):
            kept = [
                r["t"]
                for r in e["after"]
                if r["t"] in e["good"] and not any(a["total_self"] for a in r["actors"])
            ]
            return kept and not outside_hits(z[kept], b, g, hs)

        if not clean(y, row["events"][0]):
            j, _ = geometry(x, b, g)
            for gap in (2.0, 1.3):
                z = clear(y, b, g, event, gap)
                e = inspect(x, z, b, g, j, hs, event, True)
                if not e["issues"] and clean(z, e):
                    row.update(events=[e], arm_gap=gap)
                    info.update(arm_gap=gap)
                    (dst / path.name).write_text(json.dumps(row, allow_nan=False))
                    np.savez_compressed(
                        dst / before.name, raw=z, original=x, betas=b, gender=g
                    )
                    print(n, "cleared", gap, flush=True)
                    return info
    missing = any(not has_labels(e) for e in row["events"])
    if (
        "A016" in n
        and (info["status"] == "review" or final and missing)
        and (not final or row["review"]["certain"])
    ):
        with np.load(before) as data:
            x, y, b, g = [data[k] for k in ("original", "raw", "betas", "gender")]
        if final:
            z, plan = rescue(x, y, b, g, row)
        else:
            plan = row["plan"]
            z = project(x, y, b, g, plan)
        j, _ = geometry(x, b, g)
        after = [inspect(x, z, b, g, j, get_hands(b, g, e[0]), e, False) for e in plan]
        print(n, [e["issues"] for e in after], flush=True)
        if not any(e["issues"] for e in after) and (
            not final or all(map(has_labels, after))
        ):
            row.update(plan=plan)
            info.update(plan=plan)
            row.update(events=after, status="pass", projected=True)
            info.update(status="pass", projected=True)
            (dst / path.name).write_text(json.dumps(row, allow_nan=False))
            np.savez_compressed(dst / before.name, raw=z, original=x, betas=b, gender=g)
            return info
    shutil.copyfile(path, dst / path.name)
    if before.exists():
        shutil.copyfile(before, dst / before.name)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--final", action="store_true")
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    torch.set_num_threads(1)
    records = json.loads((args.source / "summary.json").read_text())["results"]
    with mp.get_context("fork").Pool(args.workers) as pool:
        rows = pool.map(
            job, [(args.source, args.out, r, args.final) for r in records], chunksize=1
        )
    doc = {
        "wall_s": time.perf_counter() - start,
        "workers": args.workers,
        "results": rows,
    }
    (args.out / "summary.json").write_text(json.dumps(doc, indent=2))
    print(doc["wall_s"])


if __name__ == "__main__":
    main()
