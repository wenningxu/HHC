"""Diagnostic grasp pilots. Keep all prior outputs intact and measure the same interval in each version."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from optimization.contact_footprint import attributes, evidence
from optimization.contact_retry import retry
from optimization.forearm_grip import (
    forearm,
    reach_together,
    soften_edges,
    thumb_clearance,
    uncurl_edges,
)
from optimization.mesh_contact import Hand, model
from optimization.palm_grip import mag, prep
from optimization.strike_intent import fk
from tools.audit_contact_footprints import surface
from tools.render_palm_sequences import geometry


def run(job):
    src, dst, name, config = job
    native = np.load(src / "tracks" / f"{name}.npz")
    x, b, g = [native[k] for k in ("x", "b", "g")]
    tracks = json.loads((dst / "native" / f"{name}.json").read_text())
    j, a = fk(x, b, g)
    events = []
    if "arm" in config:
        v = geometry(x[None], b, g)[0].reshape(len(x), 2, -1, 3)
        targets = []
        actor = tracks[0]["actor"]
        for tr, (roll, along) in zip(tracks, config["arm"], strict=True):
            pair = tr["pair"]
            assert actor == tr["actor"]
            h = Hand(g[actor], b[actor], pair[actor])
            prep(h)
            side = int(pair[1 - actor] == "b")
            iv = max(tr["arm_runs"], key=lambda t: t[1] - t[0])
            arm = surface(g, b, 1 - actor, pair[1 - actor])
            pose = forearm(x, h, actor, side, j, a, v, iv, roll, along, arm)
            targets.append((h, iv, *pose))
            events.append((pair, actor, *iv))
        y = reach_together(x, b, g, actor, targets)
        for (h, iv, *_), tr in zip(targets, tracks):
            arm = surface(g, b, 1 - actor, tr["pair"][1 - actor])
            thumb_clearance(y, h, actor, *iv, (arm, v[:, 1 - actor]))
            soften_edges(x, y, actor, h, *iv)
            uncurl_edges(x, y, actor, h, *iv)
    else:
        pair = tracks[0]["pair"]
        assert pair in ("RR", "LL") and len(tracks) == 2
        l, h = max(tracks[0]["hand_runs"], key=lambda iv: iv[1] - iv[0])
        y, hands = retry(x, b, g, j, a, [pair, l, h], True, config["clasp"])
        for actor, hand in enumerate(hands):
            soften_edges(x, y, actor, hand, l, h)
            uncurl_edges(x, y, actor, hand, l, h)
            events.append((pair, actor, l, h))
        from optimization.native_strike import separate

        lock = {(i, c, t) for i, c in enumerate(pair) for t in range(l, h)}
        try:
            y = separate(
                y, b, g, hands, [pair, l, h], lock, 14, j, 12, False, 1.5, 0.0, 145.0
            )
        except ValueError:
            pass
    from optimization.forearm_grip import clear_edges, release_conflicts, unhook

    for pair, actor, l, h in events:
        hand = Hand(g[actor], b[actor], pair[actor])
        prep(hand)
        unhook(y, hand, actor, l, h)
        y = clear_edges(y, b, g, hand, actor, l, h, geometry)
        release_conflicts(y, b, g, hand, actor, l, h, geometry)
    assert np.isfinite(y).all() and np.array_equal(x[:, 55], y[:, 55])
    old = np.load(src / "fits" / f"{name}.npz")
    assert np.array_equal(old["x"], x)
    allposes = np.stack([x, old["y"], y])
    v = geometry(allposes, b, g)[0].reshape(3, len(x), 2, -1, 3)
    f = model(str(g[0])).faces.astype("i")
    report = {"name": name, "events": []}
    for pair, i, l, h in events:
        s, d = [surface(g, b, k, pair[k]) for k in (i, 1 - i)]
        samples = []
        for t in range(l, h):
            samples.append(
                [
                    evidence(q[i], q[1 - i], s, d, attributes(q[i], f), f)
                    for q in v[:, t].astype(float)
                ]
            )
        report["events"].append(
            {"pair": pair, "actor": i, "start": l, "end": h, "samples": samples}
        )
    report["acc"] = []
    for pose in allposes:
        joint = fk(pose, b, g)[0][:, :, 16:22]
        report["acc"].append(round(float(mag(np.diff(joint, n=2, axis=1)).max()), 2))
    np.savez_compressed(
        dst / "pilot" / f"{name}.npz",
        original=x,
        previous=old["y"],
        candidate=y,
        b=b,
        g=g,
    )
    (dst / "pilot" / f"{name}.json").write_text(json.dumps(report, allow_nan=False))
    return name, report["acc"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    args = p.parse_args()
    (args.dst / "pilot").mkdir(exist_ok=True)
    config = json.loads(Path("configs/interx_grasp_pilot.json").read_text())
    torch.set_num_threads(1)
    with ProcessPoolExecutor(6) as pool:
        for r in pool.map(run, [(args.src, args.dst, k, v) for k, v in config.items()]):
            print(*r, flush=True)
