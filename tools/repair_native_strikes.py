"""Repair original, full-length Inter-X strikes. No donor motions or shapes."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import igl
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from optimization.contact_retry import get_hands
from optimization.native_strike import blend, depth_trace, interpolate, mesh, separate
from optimization.palm_grip import mag
from optimization.strike_intent import anchors, errors, faithful, fk, strike_window
from tools.collect_palm_trial import outside_hits
from tools.interx_mesh_contact import BASE, read_train
from tools.trial_interx_palm import evaluate

PLAN = Path("configs/interx_native_strikes.json")


def palm_patch(vs, hs):
    # Verify true inner-palm to palm triangles, excluding digits and wrist.
    out = []
    for i, h in enumerate(hs):
        o = hs[1 - i]
        d, f, *_ = igl.signed_distance(
            vs[i][h.palm], vs[1 - i], o.faces, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
        )
        ds = d[(o.part[o.faces[f]] == 0).all(1)]
        out.append(
            dict(
                points=int((abs(ds) <= 3.0).sum()),
                closest_mm=float(abs(ds).min()) if len(ds) else None,
                inside=int((ds <= 0).sum()),
            )
        )
    return out


def audit(x, y, b, g, initial, sol, hs, event, radius, full=True):
    s, l, h = event
    lo = max(0, l - radius)
    hi = min(len(y), h + radius)
    issues = []
    # Exact saved frames and intermediate contact poses must agree.
    core = evaluate(y, hs, l, h, False)
    patch = [palm_patch(vv, hs) for vv in zip(*mesh(y[l:h], hs))]
    if not all(r["ok"] and all(q["inside"] for q in p) for r, p in zip(core, patch)):
        issues.append("contact")
    if any(m["total_self"] for r in core for m in r["actors"]):
        issues.append("self")
    intent = errors(initial, initial, sol, event)
    if not faithful(intent):
        issues.append("intent")
    speed = []
    for i, hand in enumerate(hs):
        w = hand.wrist
        acc = [
            float(mag(np.diff(v[0][i, lo:hi, w], n=2, axis=0)).max())
            for v in (initial, sol)
        ]
        if acc[1] > max(35.0, 1.45 * acc[0]):
            issues.append("acceleration")
        steps = []
        for k in [w - 4, w - 2, w]:
            r = R.from_rotvec(y[lo:hi, k, 3 * i : 3 * i + 3])
            steps.append(float(np.degrees((r[1:] * r[:-1].inv()).magnitude()).max()))
        if max(steps) > 40 or np.rad2deg(mag(y[l:h, w, 3 * i : 3 * i + 3])).max() > 80:
            issues.append("arm")
        speed.append(dict(acc_mm_frame2=acc, step_deg=max(steps)))
    parts = 4 if full else 1
    track = interpolate(y[lo:hi], parts)
    depths = depth_trace(track, hs)
    if depths.max() > 5.0:
        issues.append("penetration")
    if full:
        if outside_hits(y[l:h], b, g, hs):
            issues.append("other_body")
        mid = track[(l - lo) * parts : (h - 1 - lo) * parts + 1]
        samples = [palm_patch(vv, hs) for vv in zip(*mesh(mid, hs))]
        if any(any(z["points"] < 15 for z in pair) for pair in samples):
            issues.append("lost_contact")
    return dict(
        event=event,
        issues=sorted(set(issues)),
        intent=intent,
        kinematics=speed,
        peak_mm=float(depths.max()),
        peak_frame=lo + int(depths.argmax()) / parts,
        contact=patch,
        impact_mm=[max(m["peak_mm"] for m in r["actors"]) for r in core],
    )


def rank(report):
    issues = report["issues"]
    penalty = sum(
        {
            "contact": 1000,
            "lost_contact": 300,
            "self": 80,
            "other_body": 80,
            "arm": 40,
            "intent": 20,
            "acceleration": 10,
            "penetration": 30,
        }[s]
        for s in issues
    )
    score = sum(
        max(0, d["center_deg"] - 30)
        + max(0, d["swing_deg"] - 40)
        + d["shift_mm"] * 0.02
        + d["center_deg"] * 0.1
        for d in report["intent"]
    )
    return penalty + score + max(report["peak_mm"] - 5, 0) * 2


def combine(x, b, g, source, items):
    keys = [p for e, poses, settings in items for p in poses]
    locked = {(i, s[i], t) for s, t, _ in keys for i in range(2)}
    y = blend(x, keys, 10)
    for e, poses, settings in items:
        weight, forearm = settings
        y = separate(
            y, b, g, get_hands(b, g, e[0]), e, locked, 10, source[0], weight, forearm
        )
    return y


def repair(x, b, g, source, s, k):
    hs = get_hands(b, g, s)
    fast = strike_window(source[0], [s, k - 1, k + 2])[1] == k
    best = None
    options = (
        [(82.0, 1), (61.0, 1), (48.0, 0)] if fast else [(61.0, 1), (76.0, 1), (48.0, 0)]
    )
    for reach, mode in options:
        try:
            ps = anchors(x, *source, source[1], hs, [s, k - 1, k + 2], reach, mode)
        except ValueError:
            continue
        windows = [ps[:2], ps[1:]] if fast else [ps, ps[:2], ps[1:]]
        for poses in windows:
            event = [s, poses[0][1], poses[-1][1] + 1]
            for setting in [(24, True), (10, True), (18, False)]:
                item = event, poses, setting
                try:
                    y = combine(x, b, g, source, [item])
                except ValueError:
                    continue
                rep = audit(x, y, b, g, source, fk(y, b, g), hs, event, 10, False)
                score = rank(rep)
                if best is None or score < best[0]:
                    best = (score, item, dict(reach=reach, mode=mode, setting=setting))
                if not rep["issues"]:
                    return best[1:]
                if "contact" in rep["issues"] or "self" in rep["issues"]:
                    break
            if best is not None and best[0] < 35:
                break
        if best is not None and best[0] < 35:
            break
    return (None, None) if best is None else best[1:]


def run(task):
    index, name, rec, dest = task
    x, b, g = read_train(name, BASE)
    initial = fk(x, b, g)
    row = dict(
        index=index,
        name=name,
        frames=len(x),
        review=rec,
        events=[],
        settings=[],
        missed=[],
        source="dataset/interx",
    )
    items = []
    for s, k in rec["events"]:
        item, setting = repair(x, b, g, initial, s, k)
        if item is None:
            row["missed"].append([s, k])
        else:
            items.append(item)
            row["settings"].append(setting)
    y = combine(x, b, g, initial, items)
    final = fk(y, b, g)
    for event, poses, settings in items:
        hs = get_hands(b, g, event[0])
        report = audit(x, y, b, g, initial, final, hs, event, 10)
        _, l, h = event
        report["before"] = [palm_patch(vv, hs) for vv in zip(*mesh(x[l:h], hs))]
        row["events"].append(report)
    assert np.isfinite(y).all() and np.array_equal(x[:, 55], y[:, 55])
    row["issues"] = sorted({s for r in row["events"] for s in r["issues"]})
    if not rec["certain"]:
        row["issues"].append("uncertain")
    if row["missed"]:
        row["issues"].append("missing")
    np.savez_compressed(dest / f"{name}.npz", original=x, raw=y, betas=b, gender=g)
    (dest / f"{name}.json").write_text(json.dumps(row, indent=2, allow_nan=False))
    return index, name, row["issues"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--ids", type=int, nargs="+")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    data = list(json.loads(PLAN.read_text()).items())
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    tasks = [(i, *data[i], args.out) for i in (args.ids or range(len(data)))]
    from concurrent.futures import ProcessPoolExecutor, as_completed

    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        for f in as_completed([pool.submit(run, t) for t in tasks]):
            print(*f.result(), flush=True)


if __name__ == "__main__":
    main()
