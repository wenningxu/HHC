"""Re-fit the reviewed strikes, keeping the original Inter-X performance as reference."""

import argparse
import json
import multiprocessing as mp
import shutil
from pathlib import Path

import numpy as np
import torch

from optimization.contact_retry import get_hands
from optimization.strike_intent import (
    anchors,
    clear_transition,
    compose,
    errors,
    faithful,
    fk,
    strike_window,
)
from tools.interx_mesh_contact import DONOR, read_train
from tools.strike_source import crops, source_clip
from tools.trial_interx_palm import inspect


def solve(x, b, g, initial, source, event):
    s, l, h = event
    hs = get_hands(b, g, s)
    for reach in (61.0, 76.0, 48.0):
        try:
            poses = anchors(x, *initial, source[1], hs, event, reach)
        except ValueError:
            continue
        for left, right in [(6, 6), (6, 1.5), (1.5, 6), (1.5, 1.5), (3, 3)]:
            spans = {(s, t): (left, right) for _, t, _ in poses}
            y = compose(x, poses, spans)
            err = errors(source, initial, fk(y, b, g), event)
            if any(v["center_deg"] > 30 for v in err):
                break
            if not faithful(err):
                continue
            audit = inspect(x, y, b, g, initial[0], hs, event, False)
            if "contact" in audit["issues"] or "self" in audit["issues"]:
                break
            if audit["issues"] == ["depth"] and left == right == 6:
                y = clear_transition(y, b, g, hs, event)
                audit = inspect(x, y, b, g, initial[0], hs, event, False)
                if not audit["issues"] and faithful(
                    errors(source, initial, fk(y, b, g), event)
                ):
                    return poses, spans, True
                continue
            if not audit["issues"]:
                return poses, spans, False
    return [], {}, False


def run(task):
    name, base, dest = task
    prior = json.loads((base / f"{name}.json").read_text())
    if "A028" in name:
        for ext in ["json", "npz"]:
            path = base / f"{name}.{ext}"
            if path.exists():
                shutil.copyfile(path, dest / path.name)
        return {"name": name, "status": prior["status"]}
    x, b, g = read_train(name, DONOR)
    data, start = source_clip(name, len(x))
    source = fk(*data)
    initial = fk(x, b, g)
    old = base / f"{name}.npz"
    previous = fk(np.load(old)["raw"], b, g) if old.exists() else None
    plan = [strike_window(source[0], e) for e in prior["plan"]]
    row = dict(
        name=name,
        plan=plan,
        review=prior["review"],
        review_window=prior["plan"],
        source_start=start,
        events=[],
        intent=[],
        status="skip",
    )
    poses = []
    spans = {}
    clear = []
    for event in plan:
        if prior["review"]["certain"] and not prior["review"].get("extra"):
            keys, weights, adjust = solve(x, b, g, initial, source, event)
            if adjust:
                clear.append(event)
            poses.extend(keys)
            spans.update(weights)
    # Withhold a clip if any planned strike was lost, or if simultaneous
    # corrections invalidate contact or motion constraints when composed.
    y = compose(x, poses, spans)
    for e in clear:
        y = clear_transition(y, b, g, get_hands(b, g, e[0]), e)
    row["clear"] = clear
    result = fk(y, b, g)
    for e in plan:
        s, l, h = e
        err = errors(source, initial, result, e)
        audit = inspect(x, y, b, g, initial[0], get_hands(b, g, s), e, False)
        if (s, l) not in spans or not faithful(err):
            audit["issues"].append("intent")
        row["events"].append(audit)
        row["intent"].append(
            dict(
                old=errors(source, initial, previous, e) if previous else None,
                new=err,
                span=spans.get((s, l)),
            )
        )
    if plan and all(not a["issues"] for a in row["events"]):
        row["status"] = "pass"
        np.savez_compressed(dest / f"{name}.npz", raw=y, original=x, betas=b, gender=g)
    elif plan:
        row["status"] = "review"
    (dest / f"{name}.json").write_text(
        json.dumps(row, ensure_ascii=False, allow_nan=False)
    )
    return dict(
        name=name, status=row["status"], issues=[a["issues"] for a in row["events"]]
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, default=Path("output/palm15/release"))
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--ids", type=int, nargs="+")
    args = p.parse_args()
    names = Path("configs/interx_palm100.txt").read_text().splitlines()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    crops()
    tasks = [(names[i], args.base, args.out) for i in args.ids or range(len(names))]
    with mp.get_context("fork").Pool(args.workers) as pool:
        rows = []
        for r in pool.imap_unordered(run, tasks):
            rows.append(r)
            print(names.index(r["name"]), r["status"], r.get("issues"), flush=True)
    (args.out / "summary.json").write_text(
        json.dumps(
            dict(results=sorted(rows, key=lambda r: names.index(r["name"]))), indent=2
        )
    )


if __name__ == "__main__":
    main()
