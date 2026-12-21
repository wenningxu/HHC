"""Resolve the caption semantics before estimating timing from unmodified Inter-X tracks."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from optimization.contact_phase import features, meaning, phase
from optimization.contact_retry import get_hands
from optimization.native_strike import mesh
from optimization.strike_intent import fk
from tools.interx_mesh_contact import BASE, read_train
from tools.repair_native_strikes import PLAN


def plan(job):
    index, n, review = job
    captions = [
        s.split("#")[0].strip()
        for s in (BASE / "texts_processed" / f"{n}.txt").read_text().splitlines()
        if s.strip()
    ]
    if not captions:
        raise ValueError(n)
    info = meaning(captions)
    row = dict(
        index=index,
        name=n,
        captions=captions,
        meaning=info,
        events=[],
        deferred=[],
        notes=[],
    )
    if info["kind"] in ("grip", "uncertain"):
        row["notes"].append("文字指向其他接触或互相冲突，保留原片。")
        return row
    x, b, g = read_train(n, BASE)
    j, a = fk(x, b, g)
    for pair, k in review["events"]:
        if not review["certain"] and pair != "RR":
            row["deferred"].append([pair, k])
            continue
        hs = get_hands(b, g, pair)
        palms = np.stack([v[:, h.palm].mean(1) for v, h in zip(mesh(x, hs), hs)])
        normals = np.stack([-a[i, :, h.wrist, :, 1] for i, h in enumerate(hs)])
        wrists = np.stack([j[i, :, h.wrist] for i, h in enumerate(hs)])
        tr = features(palms, normals, wrists)
        others = [t for s, t in review["events"] if s == pair]
        lo = max([(t + k) // 2 + 1 for t in others if t < k] + [0])
        hi = min([(t + k) // 2 + 1 for t in others if t > k] + [len(x)])
        interval = phase(tr, k, lo, hi)
        if not interval:
            row["deferred"].append([pair, k])
            continue
        l, h, steady = interval
        if info["kind"] == "sequence":
            row["notes"] = ["只处理击掌阶段，后续抓握、转身或拥抱另行复核。"]
            if "握手" in info["label"]:
                # Separate the first palm impact from a later turning grasp.
                yaw = np.unwrap(
                    np.arctan2(x[:, 55, 5] - x[:, 55, 2], x[:, 55, 3] - x[:, 55, 0])
                )
                turn = np.flatnonzero(abs(yaw[l:h] - yaw[l]) > np.deg2rad(13))
                if len(turn):
                    h = l + max(2, int(turn[0]))
                else:
                    departure = np.flatnonzero(tr[l:h, 0] > tr[l, 0] + 50)
                    if len(departure):
                        h = l + max(2, int(departure[0]))
        if steady is not None and steady >= h:
            steady = None
        track = tr[l:h]
        row["events"].append(
            dict(
                event=[pair, l, h],
                hint=k,
                steady=steady,
                median_mm=float(np.median(track[:, 0])),
                median_relative=float(np.median(track[:, 1])),
                center_motion=float(np.sum(track[:, 4])),
                palm_turn=float(track[:, 2].max()),
                pre_speed=float(tr[max(0, l - 12) : l + 1, 1].max()),
                post_speed=float(tr[h - 1 : h + 12, 1].max()),
            )
        )
    if row["deferred"]:
        row["notes"].append("另有手对或时段证据不足，未强配。")
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    with ProcessPoolExecutor(8) as pool:
        rows = list(
            pool.map(
                plan,
                [
                    (i, n, v)
                    for i, (n, v) in enumerate(json.loads(PLAN.read_text()).items())
                ],
            )
        )
    (args.folder / "intervals.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2)
    )
    for row in rows:
        print(
            row["index"],
            row["meaning"]["label"],
            [e["event"] for e in row["events"]],
            row["deferred"],
        )


if __name__ == "__main__":
    main()
