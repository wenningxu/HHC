"""Reconcile neighboring strikes and verify the whole motion after assembling both arms."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

from optimization.contact_retry import get_hands
from optimization.native_strike import depth_trace, unit
from optimization.palm_grip import ik
from optimization.phase_fit import correct_contacts, smooth_wings
from optimization.strike_intent import fk
from tools.fit_contact_phases import metrics, score
from tools.interx_mesh_contact import BASE, read_train
from tools.trial_interx_palm import evaluate


def feather(y, b, g, hs, event, twists, spread):
    # Resolve skin folds by sharing axial rotation along the forearm. The
    # hand's world orientation and fingertips stay in the fitted frame.
    _, l, h = event
    lo = max(0, l - 6)
    hi = min(len(y), h + 6)
    j, a = fk(y[lo:hi], b, g)
    z = y.copy()
    for t in range(lo, hi):
        q = t - lo
        dt = max(0, l - t, t - h + 1)
        weight = (1 + np.cos(np.pi * dt / 6)) / 2
        for i, hand in enumerate(hs):
            w = hand.wrist
            arm = j[i, q]
            sl = slice(3 * i, 3 * i + 3)
            if spread:
                axis = unit(a[1, q, hs[1].wrist, :, 1] - a[0, q, hs[0].wrist, :, 1])
                goal = arm[w] + (i - 0.5) * axis * spread * weight
                rot = ik(arm, a[i, q], goal, a[i, q, w], hand.side, twist_share=0.0)
                z[t, [w - 4, w - 2, w], sl] = R.from_matrix(rot).as_rotvec()
            if twists[i]:
                # Rotate the forearm around the elbow-wrist axis, then counterrotate wrist.
                axis = unit(arm[w] - arm[w - 2])
                local = a[i, q, w - 2].T @ axis
                roll = R.from_rotvec(local * np.deg2rad(twists[i]) * weight)
                e, r = R.from_rotvec(z[t, [w - 2, w], sl])
                z[t, w - 2, sl] = (e * roll).as_rotvec()
                z[t, w, sl] = (roll.inv() * r).as_rotvec()
    return z


def swivel(y, b, g, hs, event, actor, angle):
    # Move the elbow on its reach circle while preserving the strike.
    _, l, h = event
    lo = max(0, l - 7)
    hi = min(len(y), h + 7)
    j, a = fk(y[lo:hi], b, g)
    z = y.copy()
    hand = hs[actor]
    w = hand.wrist
    for t in range(lo, hi):
        q = t - lo
        weight = (1 + np.cos(np.pi * max(0, l - t, t - h + 1) / 7)) / 2
        joint = j[actor, q]
        axis = unit(joint[w] - joint[w - 4])
        rot = R.from_rotvec(axis * np.deg2rad(angle) * weight)
        guide = rot.apply(joint[w - 2] - joint[w - 4])
        arm = ik(
            joint,
            a[actor, q],
            joint[w],
            a[actor, q, w],
            hand.side,
            guide,
            twist_share=0.5,
        )
        z[t, [w - 4, w - 2, w], actor * 3 : actor * 3 + 3] = R.from_matrix(
            arm
        ).as_rotvec()
    return z


def join(z, events, width):
    # Smooth any splice between two strikes involving the same limb.
    out = z.copy()
    for i in range(2):
        for side, ch in enumerate("LR"):
            spans = sorted((l, h) for s, l, h in events if s[i] == ch)
            if len(spans) < 2:
                continue
            ids = [
                16 + side,
                18 + side,
                20 + side,
                *range(25 + 15 * side, 40 + 15 * side),
            ]
            sl = slice(i * 3, i * 3 + 3)
            mats = (
                R.from_rotvec(z[:, ids, sl].reshape(-1, 3))
                .as_matrix()
                .reshape(len(z), -1, 3, 3)
            )
            avg = gaussian_filter1d(mats, width, axis=0)
            for (_, left), (right, _) in zip(spans, spans[1:]):
                assert left <= right
                times = np.arange(left, right)
                if not len(times):
                    continue
                weight = np.clip(
                    np.minimum(times - left + 1, right - times) / 3, 0, 1
                ) * np.clip((10 - abs(times - (left + right - 1) / 2)) / 5, 0, 1)
                u, _, vt = np.linalg.svd(
                    mats[times]
                    + weight[:, None, None, None] * (avg[times] - mats[times])
                )
                u[:, :, :, -1] *= np.linalg.det(u @ vt)[:, :, None]
                out[times[:, None], ids, sl] = (
                    R.from_matrix((u @ vt).reshape(-1, 3, 3))
                    .as_rotvec()
                    .reshape(len(times), -1, 3)
                )
    return out


def soften_excursions(y, orig, b, g, specs, limit):
    """Bring overshooting wrists back toward the captured swing outside contact."""
    z = y.copy()
    j, a = fk(y, b, g)
    for i in (0, 1):
        for side in ("L", "R"):
            active = np.zeros(len(y), bool)
            locked = np.zeros(len(y), bool)
            for spec in specs:
                pair, l, h = spec["event"]
                if pair[i] == side:
                    active[max(0, l - 10) : h + 10] = True
                    locked[l:h] = True
            if not active.any():
                continue
            w = 20 + int(side == "R")
            delta = orig[0][i, :, w] - j[i, :, w]
            size = np.linalg.norm(delta, axis=1)
            if not (size[active & ~locked] > 110).any():
                continue
            factor = np.maximum(0.0, 1.0 - limit / np.maximum(size, 1.0))
            factor[locked | ~active] = 0
            adjustment = gaussian_filter1d(factor[:, None] * delta, 1.1, axis=0)
            for t in np.flatnonzero(
                active & ~locked & (np.linalg.norm(adjustment, axis=1) > 0.01)
            ):
                goal = j[i, t, w] + adjustment[t]
                rot = ik(j[i, t], a[i, t], goal, a[i, t, w], w - 20, twist_share=0.0)
                z[t, [w - 4, w - 2, w], 3 * i : 3 * i + 3] = R.from_matrix(
                    rot
                ).as_rotvec()
    return z


def polish(item):
    n, src, dest = item
    row = json.loads((src / f"{n}.json").read_text())
    source, b, g = read_train(n, BASE)
    extras = {}
    with np.load(src / f"{n}.npz") as data:
        x, y = data["original"], data["raw"]
        if "ground" in row:
            extras = {k: data[k] for k in ("unaligned", "airborne")}
    assert np.array_equal(extras.get("unaligned", x), source)
    assert np.array_equal(x[:, 55], y[:, 55])
    orig = fk(x, b, g)
    specs = [
        {
            k: e[k]
            for k in (
                "event",
                "hint",
                "steady",
                "median_mm",
                "median_relative",
                "center_motion",
                "palm_turn",
                "pre_speed",
                "post_speed",
                "trial",
            )
        }
        for e in row["events"]
    ]
    pairs = {s: get_hands(b, g, s) for s in set(q["event"][0] for q in specs)}

    def report(z, rec, full=True):
        return metrics(x, z, b, g, orig, fk(z, b, g), pairs[rec["event"][0]], rec, full)

    def all_reports(z):
        return [report(z, rec) for rec in specs]

    def rank(reps):
        return sum(score(r) for r in reps)

    best = row["events"]
    if len(specs) > 1 and any(
        t in row["issues"] for t in ("acceleration", "jerk", "penetration", "arm")
    ):
        for width in [1.3, 2.3]:
            z = join(y, [q["event"] for q in specs], width)
            reps = all_reports(z)
            if rank(reps) < rank(best):
                best, y = reps, z
    for idx, rec in enumerate(specs):
        s, l, h = rec["event"]
        hs = pairs[s]
        if not set(best[idx]["issues"]).intersection(
            ("contact", "self", "lost_contact")
        ):
            continue
        check = evaluate(y, hs, l, h, False)
        affected = [any(p["actors"][i]["total_self"] for p in check) for i in range(2)]
        options = [((0.0, 0.0), sp) for sp in [0.0, 0.32, -0.28, 0.66]]
        if any(affected):
            options = [
                (tuple(deg if a else 0 for a in affected), 0.0)
                for deg in [6, -6, 12, -12, 22, -22, 32, -32, 45, -45]
            ]
            if all(affected):
                options += [((a, -a), 0.0) for a in (10, -10, 22, -22)]
        base = y
        for twist, spread in options:
            try:
                z = feather(base, b, g, hs, rec["event"], twist, spread)
                if not spread:
                    z = correct_contacts(z, b, g, hs, l, h)
            except ValueError:
                continue
            local = report(z, rec, False)
            if score(local) >= score(best[idx]):
                continue
            reps = all_reports(z)
            if rank(reps) < rank(best):
                best, y = reps, z
            if not set(best[idx]["issues"]).intersection(
                ("contact", "self", "lost_contact")
            ):
                break
    for idx, rec in enumerate(specs):
        s, l, h = rec["event"]
        hs = pairs[s]
        if "self" in best[idx]["issues"]:
            for actor in [0, 1]:
                if not any(
                    p["actors"][actor]["total_self"]
                    for p in evaluate(y, hs, l, h, False)
                ):
                    continue
                base = y
                for angle in [-5, 5, -12, 12, -20, 20, -32, 32]:
                    try:
                        z = swivel(base, b, g, hs, rec["event"], actor, angle)
                        if any(
                            p["actors"][actor]["total_self"]
                            for p in evaluate(z, hs, l, h, False)
                        ):
                            continue
                        z = correct_contacts(z, b, g, hs, l, h)
                    except ValueError:
                        continue
                    reps = all_reports(z)
                    if rank(reps) < rank(best):
                        best, y = reps, z
                    if "self" not in best[idx]["issues"]:
                        break
        if not set(best[idx]["issues"]).intersection(("arm", "jerk", "acceleration")):
            continue
        if any(
            other is not rec and any(c == other["event"][0][i] for i, c in enumerate(s))
            for other in specs
        ):
            continue
        base = y
        for width, amount in [(2.3, 3), (1.3, 0.5), (1.5, 16)]:
            try:
                z = smooth_wings(base, hs, rec["event"], b, g, width, amount)
            except ValueError:
                continue
            local = report(z, rec, False)
            if (
                score(local) > score(best[idx])
                and max(a["jerk"][1] for a in best[idx]["kinematics"]) < 150
            ):
                continue
            reps = all_reports(z)
            if rank(reps) < rank(best):
                best, y = reps, z
    if row.get("rebalance") and any("intent" in e["issues"] for e in best):
        for limit in (99.0, 93.0, 85.0):
            try:
                z = soften_excursions(y, orig, b, g, specs, limit)
            except ValueError:
                continue
            if np.array_equal(y, z):
                break
            reps = all_reports(z)
            if rank(reps) < rank(best) and not any(
                set(r["issues"]) - set(old["issues"]) for r, old in zip(reps, best)
            ):
                best, y = reps, z
                if not any("intent" in e["issues"] for e in best):
                    break
    row["events"] = best
    row["issues"] = [s for s in row["issues"] if s in ("unreachable", "semantics")]
    row["issues"] += sum([e["issues"] for e in best], [])
    for s, hs in pairs.items():
        trace = depth_trace(y, hs)
        row["track"][s] = dict(
            peak_mm=float(trace.max()),
            peak_frame=int(trace.argmax()),
            over5=int((trace > 5).sum()),
        )
        if trace.max() > 5:
            row["issues"].append("track")
    row["issues"] = sorted(set(row["issues"]))
    np.savez_compressed(
        dest / f"{n}.npz", raw=y, original=x, betas=b, gender=g, **extras
    )
    (dest / f"{n}.json").write_text(
        json.dumps(row, ensure_ascii=False, indent=2, allow_nan=False)
    )
    return row["index"], n, row["issues"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--ids", type=int, nargs="+")
    args = p.parse_args()
    rows = json.loads((args.folder / "intervals.json").read_text())
    dest = args.folder / "release"
    dest.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    with ProcessPoolExecutor(10) as pool:
        for result in as_completed(
            [
                pool.submit(polish, (rows[i]["name"], args.folder / "first", dest))
                for i in (args.ids or range(len(rows)))
            ]
        ):
            print(*result.result(), flush=True)


if __name__ == "__main__":
    main()
