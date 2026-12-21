"""Revisit transition and timing failures on the original full-length motion."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from optimization.contact_retry import get_hands
from optimization.native_strike import blend, depth_trace, separate
from optimization.palm_grip import ik, mag
from optimization.strike_intent import anchors, fk
from tools.interx_mesh_contact import BASE, read_train
from tools.repair_native_strikes import PLAN, audit, rank


def centers(initial, hs, k):
    """Rank nearby frames by native palm separation and opposition."""
    j, a = initial
    ts = np.arange(max(1, k - 2), min(j.shape[1] - 1, k + 3))
    tips = []
    normals = []
    for i, hand in enumerate(hs):
        w = hand.wrist
        n = -a[i, ts, w, :, 1]
        f = a[i, ts, w, :, 0] * (1 - 2 * hand.side)
        normals.append(n)
        tips.append(j[i, ts, w] + n * 24 + f * 60)
    score = (
        mag(tips[0] - tips[1]) * 0.4
        + mag(normals[0] + normals[1]) * 90
        + abs(ts - k) * 5
    )
    return ts[np.argsort(score)].tolist()


def bounds(x, hs, k):
    a, b = max(0, k - 38), min(k + 39, len(x))
    ids = np.flatnonzero(depth_trace(x[a:b], hs) > 3) + a
    return min(42, max(14, int(np.max(abs(ids - k), initial=0)) + 5))


def balance(prior, b, g, source, hs, keys):
    # A shared rigid rotation of the fitted hands reduces the larger wrist error
    # without reducing their contact area. Keep their midpoint in world space.
    j, a = fk(prior, b, g)
    result = []
    for pair, t, p in keys:
        v = p.copy()
        wrists = np.stack([j[i, t, h.wrist] for i, h in enumerate(hs)])
        center = wrists.mean(0)
        residual = R.from_matrix(
            np.stack(
                [
                    source[1][i, t, h.wrist] @ a[i, t, h.wrist].T
                    for i, h in enumerate(hs)
                ]
            )
        )
        turn = residual.mean().as_matrix()
        for i, h in enumerate(hs):
            goal = center + turn @ (wrists[i] - center)
            arm = ik(
                j[i, t],
                a[i, t],
                goal,
                turn @ a[i, t, h.wrist],
                h.side,
                twist_share=0.25,
            )
            v[[h.wrist - 4, h.wrist - 2, h.wrist], 3 * i : 3 * i + 3] = R.from_matrix(
                arm
            ).as_rotvec()
        result.append((pair, t, v))
    return result


def solve_event(x, b, g, source, prior, s, k, old, polish):
    hs = get_hands(b, g, s)
    radius = bounds(x, hs, k)
    best = None

    def test(poses, trials):
        nonlocal best
        l, h = poses[0][1], poses[-1][1] + 1
        event = [s, l, h]
        locked = {(i, s[i], t) for i in range(2) for t in range(l, h)}
        u = blend(x, poses, 10)
        for weight, margin, forearm, guide, *limit in trials:
            try:
                z = separate(
                    u,
                    b,
                    g,
                    hs,
                    event,
                    locked,
                    radius,
                    source[0],
                    weight,
                    forearm,
                    margin,
                    guide,
                    *limit,
                )
            except ValueError:
                continue
            sol = fk(z, b, g)
            rep = audit(x, z, b, g, source, sol, hs, event, 10, False)
            if "contact" in rep["issues"] or "self" in rep["issues"]:
                break
            if best is not None and rank(rep) > best[0] + 5:
                continue
            rep = audit(x, z, b, g, source, sol, hs, event, 10, True)
            score = rank(rep)
            if best is None or score < best[0]:
                best = score, z, event, rep
            if not rep["issues"]:
                return True

    if old:
        _, l, h = old["event"]
        best = rank(old), prior, old["event"], old
        if not old["issues"]:
            return best
        keys = [(s, t, prior[t]) for t in range(l, h)]
        if polish:
            # Leave room for an early release if the third frame starts to clip.
            sets = [keys]
            try:
                sets.insert(0, balance(prior, b, g, source, hs, keys))
            except ValueError:
                pass
            for poses in sets:
                for block in (
                    [poses[:2], poses[1:], poses] if len(poses) > 2 else [poses]
                ):
                    if test(
                        block,
                        [
                            (260, 0, False, 0),
                            (60, 1, False, 1),
                            (45, 6, True, 0),
                            (200, 1, True, 3),
                            (20, 0, False, 0),
                        ],
                    ):
                        return best
            # Very fast crossing hands can need more space for the approach.
            # Keep the same displacement check even for those candidates.
            if "penetration" in old["issues"] or "acceleration" in old["issues"]:
                test(keys, [(55, 6, True, 1, 180), (100, 2, False, 0, 155)])
            if not any(
                v in old["issues"] for v in ("arm", "intent", "penetration", "contact")
            ):
                return best
        if not polish and test(
            keys,
            [
                (60, 4, True, 5),
                (95, 5, True, 2),
                (65, 4, False, 8),
                (100, 2, False, 2),
                (40, 6, True, 0),
                (110, 2, True, 12),
                (180, 1, False, 1),
            ],
        ):
            return best
    order = centers(source, hs, k)
    alternatives = [(order[0], 72.0), (order[1], 52.0), (k, 84.0)]
    if polish:
        alternatives = [(order[2], 60.0), (order[0], 40.0), (order[1], 88.0)]
    for center, reach in alternatives:
        try:
            keys = anchors(
                x, *source, source[1], hs, [s, center - 1, center + 2], reach
            )
        except ValueError:
            continue
        for poses in (keys[:2], keys[1:], keys):
            trials = [(85, 3, True, 5), (140, 2, False, 1), (48, 7, True, 0)]
            if polish:
                trials = [(140, 0, False, 0), (50, 4, True, 2), (80, 6, True, 0, 155)]
            if test(poses, trials):
                return best
    return best


def run(task):
    i, n, rec, base, out, polish = task
    x, b, g = read_train(n, BASE)
    with np.load(base / f"{n}.npz") as d:
        assert (
            np.array_equal(d["original"], x)
            and np.array_equal(d["betas"], b)
            and np.array_equal(d["gender"], g)
        )
        prior = d["raw"]
    row = json.loads((base / f"{n}.json").read_text())
    source = fk(x, b, g)
    y = x.copy()
    row.pop("settings", None)
    reports = []
    skipped = []
    allowed = np.zeros_like(x, dtype=bool)
    for s, k in rec["events"]:
        # Ambiguous multi-hit descriptions only establish the first right-hand strike.
        if not rec["certain"] and s != "RR":
            skipped.append([s, k])
            continue
        old = min(
            (
                v
                for v in row["events"]
                if v["event"][0] == s and abs(sum(v["event"][1:]) // 2 - k) <= 3
            ),
            key=lambda v: abs(sum(v["event"][1:]) // 2 - k),
            default=None,
        )
        result = solve_event(x, b, g, source, prior, s, k, old, polish)
        if result is None:
            skipped.append([s, k])
            continue
        _, z, event, report = result
        reports.append(event)
        for actor, ch in enumerate(s):
            side = int(ch == "R")
            ids = [
                16 + side,
                18 + side,
                20 + side,
                *range(25 + 15 * side, 40 + 15 * side),
            ]
            sl = slice(actor * 3, actor * 3 + 3)
            # A limb can participate in several strikes. Never overwrite another impact.
            others = [t for pair, t in rec["events"] if pair[actor] == ch and t != k]
            ts = np.arange(len(x))
            valid = abs(ts - k) <= 44
            for t in others:
                valid &= (
                    abs(ts - k) < abs(ts - t) if t < k else abs(ts - k) <= abs(ts - t)
                )
            idx = np.flatnonzero(valid)
            y[idx[:, None], ids, sl] = z[idx[:, None], ids, sl]
            allowed[idx[:, None], ids, sl] = True
    assert np.isfinite(y).all() and np.array_equal(y[~allowed], x[~allowed])
    row.update(events=[], missed=skipped)
    final = fk(y, b, g)
    for s, l, h in reports:
        hs = get_hands(b, g, s)
        report = audit(x, y, b, g, source, final, hs, [s, l, h], 10, True)
        row["events"].append(report)
    row["issues"] = sorted({s for r in row["events"] for s in r["issues"]})
    if not rec["certain"]:
        row["issues"].append("uncertain")
    if skipped:
        row["issues"].append("missing")
    np.savez_compressed(out / f"{n}.npz", original=x, raw=y, betas=b, gender=g)
    (out / f"{n}.json").write_text(json.dumps(row, indent=2, allow_nan=False))
    return i, n, row["issues"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--polish", action="store_true")
    p.add_argument("--ids", type=int, nargs="+")
    args = p.parse_args()
    data = list(json.loads(PLAN.read_text()).items())
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    tasks = [
        (i, *data[i], args.base, args.out, args.polish)
        for i in (args.ids or range(len(data)))
    ]
    from concurrent.futures import ProcessPoolExecutor, as_completed

    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        for f in as_completed([pool.submit(run, t) for t in tasks]):
            print(*f.result(), flush=True)


if __name__ == "__main__":
    main()
