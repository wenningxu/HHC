"""Measure agent-authored intent priorities and local mesh evidence on Inter-X train clips."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from optimization.intent_analysis import analyze
from optimization.intent_geometry import locate
from optimization.mesh_contact import model
from optimization.native_floor import ground
from optimization.strike_intent import fk
from tools.interx_mesh_contact import BASE, read_train
from tools.render_palm_sequences import geometry, intervals


def load(row):
    name = row["name"]
    x, b, g = read_train(name, BASE)
    captions = [
        s.split("#")[0].strip()
        for s in (BASE / "texts_processed" / f"{name}.txt").read_text().splitlines()
        if s.strip()
    ]
    verts, faces = geometry(x[None], b, g)
    x0, flight, _ = ground(x, g, verts[0], captions)
    v = verts[0].reshape(len(x), 2, -1, 3)
    v[:, :, :, 1] += (x0[:, 55, [1, 4]] - x[:, 55, [1, 4]])[:, :, None] * 1000
    return x0, b, g, v, faces, captions, flight


def inspect(row):
    name = row["name"]
    x, b, g, v, faces, captions, flight = load(row)
    tags = [row["priorities_" + s].split(",") for s in "ab"]
    parts = [row["region_" + s] for s in "ab"]
    selection = locate(v, faces[: len(faces) // 2], parts, tags)
    if selection["swapped"]:
        tags = tags[::-1]
    if selection["role_ambiguous"]:
        # Without evidence for who leads, measure both possible roles on each actor.
        tags = [sorted(set(tags[0] + tags[1]))] * 2
    source = fk(x, b, g)
    l, h = selection["span"]
    joints = analyze(
        source, model(str(g[0])).parents.numpy(), selection["keys"], tags, (l, h)
    )
    timing = BASE / "contact" / f"{name}.npy"
    known = np.load(timing).reshape(-1) > 0 if timing.exists() else None
    if known is not None and len(known) != len(x):
        raise ValueError(name)
    runs = intervals(known) if known is not None else None
    flags = []
    if runs is None:
        flags.append("无时序标注")
    elif not runs:
        flags.append("标注无接触")
    elif not known[l:h].any():
        flags.append("区间未重叠")
    patch = selection["patch"]
    if patch["median_mm"] > 35:
        flags.append("局部间隙较大")
    if patch["support"] < 4:
        flags.append("局部采样稀少")
    if (
        selection["runner_up"]
        and selection["runner_up"]["score"] - selection["score"] < 10
    ):
        flags.append("多组候选接近")
    if selection["role_ambiguous"]:
        flags.append("角色顺序不明")
    return dict(
        name=name,
        category=name[8:12],
        intent=row["intent"],
        captions=captions,
        frames=len(x),
        priorities=tags,
        selection=selection,
        joints=joints,
        annotations=runs,
        flags=flags,
        flight=[intervals(m) for m in flight],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--examples", type=Path, default=Path("configs/interx_intent_examples.tsv")
    )
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    rows = list(csv.DictReader(args.examples.read_text().splitlines(), delimiter="\t"))
    assert len(set(r["name"] for r in rows)) == len(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    out = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for job in as_completed([pool.submit(inspect, r) for r in rows]):
            r = job.result()
            out[r["name"]] = r
            s = r["selection"]
            print(
                r["name"],
                s["regions"],
                s["span"],
                round(s["patch"]["median_mm"], 1),
                r["flags"],
                flush=True,
            )
    (args.output / "examples.json").write_text(
        json.dumps([out[r["name"]] for r in rows], ensure_ascii=False, allow_nan=False)
    )


if __name__ == "__main__":
    main()
