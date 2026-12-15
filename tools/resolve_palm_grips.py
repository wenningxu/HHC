"""Search alternate clasp initializations for rejected, confirmed two-hand grips."""

import argparse
import json
import multiprocessing as mp
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from optimization.contact_retry import retry, stabilize
from optimization.strike_adjust import geometry
from tools.collect_palm_trial import outside_hits
from tools.interx_mesh_contact import DONOR, read_train
from tools.trial_interx_palm import inspect

# Hand frame, width, depth, roll, thumb angle.
OPTIONS = [
    (5, 1.08, 1, 0, 0),
    (7, 1.08, 1, 0, 0),
    (9, 1, 1, 0, -0.25),
    (5, 1, 1, 0, -0.25),
    (7, 1, 1, 0, -0.25),
    (2, 1.08, 1, 0, 0),
    (1, 0.94, 0.94, 0, 0),
    (8, 1.12, 0.91, -4, -0.10),
]


def job(task):
    src, cache, name, k = task
    row = json.loads((src / (name + ".json")).read_text())
    (event,) = row["plan"]
    x, b, g = read_train(name, DONOR)
    mode, *start = OPTIONS[k]
    res = {"name": name, "k": k}
    try:
        j, _ = geometry(x, b, g)
        z, jj, aa = stabilize(x, b, g, event, mode)
        y, hs = retry(z, b, g, jj, aa, event, True, mode, start)
        if not np.isfinite(y).all():
            raise ValueError("not finite")
        result = inspect(x, y, b, g, j, hs, event, True)
        res.update(issues=result["issues"], good=len(result["good"]))
        if not res["issues"]:
            kept = [
                r["t"]
                for r in result["after"]
                if r["t"] in result["good"]
                and not any(a["total_self"] for a in r["actors"])
            ]
            res.update(
                labels=len(kept), outside=bool(kept and outside_hits(y[kept], b, g, hs))
            )
            row.update(status="pass", events=[result], selected=[OPTIONS[k]])
            row.pop("reason", None)
            (cache / f"{name}_{k}.json").write_text(json.dumps(row, allow_nan=False))
            np.savez_compressed(
                cache / f"{name}_{k}.npz", original=x, raw=y, betas=b, gender=g
            )
    except ValueError as exc:
        res["issues"] = [str(exc)]
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for s in ["source", "selection", "review", "out"]:
        p.add_argument(s, type=Path)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    torch.set_num_threads(1)
    start = time.perf_counter()
    src, dst = args.source, args.out
    selection = json.loads(args.selection.read_text())["results"]
    holds = json.loads(args.review.read_text())
    rows = json.loads((src / "summary.json").read_text())["results"]
    dst.mkdir(parents=True, exist_ok=False)
    cache = dst / "candidates"
    cache.mkdir()
    pending = {
        r["name"]: []
        for r in rows
        if "A028" in r["name"]
        and r["name"] not in holds
        and not isinstance(selection[r["name"]], int)
    }

    def ready(r):
        return not r["issues"] and r["labels"] and not r["outside"]

    with mp.get_context("fork").Pool(args.workers) as pool:
        for first in range(0, len(OPTIONS), 2):
            tasks = [
                (src, cache, n, k)
                for n, tries in pending.items()
                if not any(map(ready, tries))
                for k in (first, first + 1)
            ]
            for r in pool.imap_unordered(job, tasks):
                pending[r["name"]].append(r)
                print(r, flush=True)
    for row in rows:
        n = row["name"]
        before = src / n
        passed = [r for r in pending.get(n, []) if not r["issues"]]
        if passed:
            best = max(
                passed, key=lambda r: (bool(ready(r)), r["labels"], r["good"], -r["k"])
            )
            if ready(best) or row["status"] != "pass":
                before = cache / f"{n}_{best['k']}"
                row.update(status="pass", selected=[OPTIONS[best["k"]]])
                row.pop("reason", None)
        for ext in [".json", ".npz"]:
            if before.with_suffix(ext).exists():
                shutil.copyfile(before.with_suffix(ext), dst / (n + ext))
    doc = {
        "wall_s": time.perf_counter() - start,
        "workers": args.workers,
        "results": rows,
        "search": pending,
    }
    (dst / "summary.json").write_text(json.dumps(doc, indent=2))
    print(doc["wall_s"])


if __name__ == "__main__":
    main()
