"""Replay intent measurements on already saved native strike pairs without editing poses."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from optimization.intent_analysis import analyze
from optimization.mesh_contact import model
from optimization.strike_intent import fk


def replay(folder, output):
    torch.set_num_threads(1)
    records = []
    for plan in json.loads((folder / "intervals.json").read_text()):
        if not plan["events"]:
            continue
        n = plan["name"]
        path = folder / "release" / n
        reports = json.loads(path.with_suffix(".json").read_text())["events"]
        with np.load(path.with_suffix(".npz")) as d:
            b, g = d["betas"], d["gender"]
            source = fk(d["original"], b, g)
            candidate = fk(d["raw"], b, g)
        for rec, report in zip(plan["events"], reports, strict=True):
            pair, l, h = rec["event"]
            tags = ["swing", "pose"] + (["hold"] if rec["steady"] is not None else [])
            rows = analyze(
                source,
                model(str(g[0])).parents.numpy(),
                [20 + int(c == "R") for c in pair],
                [tags, tags],
                (l, h),
                candidate,
            )
            for item in rows:
                if item["joint"] < 20:
                    continue
                i = item["actor"] - 1
                for key, target in [
                    ("in_deg", report["incoming_deg"][i]),
                    ("out_deg", report["release_deg"][i]),
                    ("center_rotation_deg", report["intent"][i]["center_deg"]),
                ]:
                    if not (
                        target is None
                        and item[key] is None
                        or target is not None
                        and np.isclose(target, item[key], atol=1e-4)
                    ):
                        raise ValueError((n, key, item[key], target))
            records.append(dict(name=n, event=rec["event"], joints=rows))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, ensure_ascii=False, allow_nan=False))
    print(
        len(records),
        sum(x["event"][2] - x["event"][1] for x in records),
        len(set(x["name"] for x in records)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    replay(args.folder, args.output)
