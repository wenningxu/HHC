"""Reconstruct and review native interaction trajectories with no contact mask."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from optimization import multicontact as mc
from tools.render_palm_sequences import geometry
from tools.trace_interx_regions import LABELS


def work(task):
    mode, folder, i, row = task
    name = row["name"]
    data = np.load(folder / "tracks" / f"{name}.npz")
    x, b, g = [data[k] for k in ("x", "b", "g")]
    report = folder / "timing" / f"{name}.json"
    if mode == "infer":
        v = geometry(x[None], b, g)[0].reshape(len(x), 2, -1, 3)
        tracks = []
        for pair in row["contacts"].split():
            labels = [LABELS[k] for k in pair[:2]]
            spans, k, d = mc.infer(x, b, g, v, pair, labels)
            tracks.append(
                {
                    "pair": pair,
                    "labels": labels,
                    "spans": spans,
                    "key": k,
                    "d": d.round(1).tolist(),
                }
            )
        report.write_text(
            json.dumps(
                dict(
                    row,
                    index=i,
                    frames=len(x),
                    captions=data["caps"].tolist(),
                    tracks=tracks,
                ),
                ensure_ascii=False,
            )
        )
        return i, " ".join(
            f"{r['pair']} {min(r['d']):.0f} {r['spans']}" for r in tracks
        )
    if mode == "taper":
        path = folder / "fits" / name
        old = json.loads(path.with_suffix(".json").read_text())
        stored = np.load(path.with_suffix(".npz"))
        assert np.array_equal(stored["x"], x)
        y = mc.taper(x, stored["y"], old)
        if np.array_equal(stored["y"], y):
            return i, "unchanged"
        assert all(np.array_equal(stored["y"][t], y[t]) for t, _ in mc.contacts(old))
        return save(folder, x, y, b, g, old)
    if mode == "smooth":
        return fit(folder, x, b, g, json.loads(report.read_text()), False, True)
    if mode == "strike":
        return strikes(folder, x, b, g, json.loads(report.read_text()))
    return fit(folder, x, b, g, json.loads(report.read_text()), mode == "refine")


def strikes(folder, x, b, g, report):
    from optimization.native_strike import mesh
    from optimization.phase_fit import bridge, solve
    from tools.fit_contact_phases import TRIALS, metrics, score
    from tools.repair_native_strikes import palm_patch, repair

    orig = mc.fk(x, b, g)
    y = x.copy()
    for r in report["tracks"]:
        pair = r["pair"][:2]
        hs = mc.get_hands(b, g, pair)
        best = None
        l, h = r["spans"][0]
        event = [pair, l, h]
        k = min(h - 1, max(l, r["key"]))
        item, _ = repair(x, b, g, orig, pair, k)
        if item:
            pose = min(item[1], key=lambda z: abs(z[1] - k))
            for params in TRIALS:
                try:
                    base = solve(x, b, g, hs, event, pose[1:], params)
                except ValueError:
                    continue
                for trial in (bridge(base, hs, event, 1.45), base):
                    rep = metrics(
                        x,
                        trial,
                        b,
                        g,
                        orig,
                        mc.fk(trial, b, g),
                        hs,
                        {"event": event},
                        False,
                    )
                    if best is None or score(rep) < best[0]:
                        best = (score(rep), trial, rep["issues"])
                if not best[2]:
                    break
        if best:
            from tools.refine_phase_edges import connect

            seed = best[1]
            sol = mc.fk(seed, b, g)
            for amount, turn in [(1.0, 0.32), (4.0, 0.55), (15.0, 0.15), (40.0, 0.0)]:
                try:
                    trial = connect(seed, sol, hs, event, [event], amount, turn)
                except ValueError:
                    continue
                rep = metrics(
                    x,
                    trial,
                    b,
                    g,
                    orig,
                    mc.fk(trial, b, g),
                    hs,
                    {"event": event},
                    False,
                )
                if score(rep) < best[0]:
                    best = (score(rep), trial, rep["issues"])
            for i, hand in enumerate(hs):
                ids = [
                    hand.wrist - 4,
                    hand.wrist - 2,
                    hand.wrist,
                    *range(hand.start, hand.start + 15),
                ]
                sl = slice(3 * i, 3 * i + 3)
                y[:, ids, sl] = best[1][:, ids, sl]
            r["issues"] = best[2]
        else:
            r["issues"] = ["unresolved"]

        def measure(z, hs=hs, l=l, h=h):
            return [
                all(p["points"] > 0 for p in palm_patch(u, hs))
                for u in zip(*mesh(z[l:h], hs))
            ]

        r["inner"] = [sum(measure(z)) for z in (x, y)]
    for r in report["tracks"]:
        pair = r["pair"][:2]
        hs = mc.get_hands(b, g, pair)
        rep = metrics(
            x,
            y,
            b,
            g,
            orig,
            mc.fk(y, b, g),
            hs,
            {"event": [pair, *r["spans"][0]]},
            False,
        )
        for field in ("issues", "incoming_deg", "release_deg", "intent", "kinematics"):
            r[field] = rep[field]
    path = folder / "fits" / report["name"]
    np.savez(path.with_suffix(".strike.npz"), y=y)
    path.with_suffix(".strike.json").write_text(json.dumps(report, ensure_ascii=False))
    return report["index"], [(r["inner"], r["issues"]) for r in report["tracks"]]


def refine(x, y, b, g, report, base):
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation

    from optimization.phase_fit import bridge
    from tools.fit_contact_phases import metrics

    if "!" in report["contacts"]:
        r = report["tracks"][0]
        hs = mc.get_hands(b, g, r["pair"][:2])
        event = [r["pair"][:2], *r["spans"][0]]
        for width in (1.65, 2.1):
            z = bridge(y, hs, event, width)
            rep = metrics(
                x, z, b, g, mc.fk(x, b, g), mc.fk(z, b, g), hs, {"event": event}, False
            )
            if set(rep["issues"]) - set(r["issues"]) - {"jerk", "acceleration"}:
                continue

            def acc(v):
                return np.linalg.norm(
                    np.diff(mc.fk(v, b, g)[0][:, :, :22], n=2, axis=1), axis=-1
                ).max()

            if acc(z) < acc(y):
                y = z
                for field in (
                    "issues",
                    "incoming_deg",
                    "release_deg",
                    "intent",
                    "kinematics",
                ):
                    r[field] = rep[field]
        return y
    # Consider a second initialization for deep overlaps and a smoother
    # candidate. Rank complete motions, never splice the best individual frames.
    candidates = [y]
    if any(c in "LR" for c in report["contacts"]) and "D" not in report["contacts"]:
        candidates.append(
            mc.optimize(base, b, g, report, geometry, steps=15, escape=True)
        )
    for candidate in list(candidates):
        sm = candidate.copy()
        for i in range(2):
            sl = slice(3 * i, 3 * i + 3)
            for j in (3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21):
                active = (candidate[:, j, sl] != x[:, j, sl]).any(1)
                if not active.any():
                    continue
                a = Rotation.from_rotvec(candidate[:, j, sl]).as_matrix()
                u, _, vt = np.linalg.svd(gaussian_filter1d(a, 1.15, axis=0))
                u[:, :, -1] *= np.linalg.det(u @ vt)[:, None]
                sm[active, j, sl] = Rotation.from_matrix((u @ vt)[active]).as_rotvec()
        candidates.append(sm)
    orig = mc.fk(x, b, g)[0][:, :, :22]

    def acc(j):
        return np.linalg.norm(np.diff(j, n=2, axis=1), axis=-1).max()

    entries = list(mc.contacts(report))
    ts = np.unique([t for t, r in entries])

    def rank(z):
        j = mc.fk(z, b, g)[0][:, :, :22]
        shift = np.linalg.norm(j - orig, axis=-1).max()
        v = geometry(z[None, ts], b, g)[0].reshape(len(ts), 2, -1, 3)
        gaps = np.abs(
            [mc.closest(v[np.searchsorted(ts, t)], r["labels"])[0] for t, r in entries]
        )
        return (
            np.mean(gaps)
            + 0.1 * np.percentile(gaps, 95)
            + 0.12 * max(0, acc(j) - acc(orig) - 4)
            + 0.025 * max(0, shift - 140)
        )

    return min(candidates, key=rank)


def fit(folder, x, b, g, report, improve, smooth=False):

    path = folder / "fits" / report["name"]
    base = mc.support(x, b, g, report, geometry)
    if smooth:
        assert "!" not in report["contacts"]
        improve = json.loads(path.with_suffix(".json").read_text()).get(
            "refined", False
        )
        y = mc.limit_acceleration(x, np.load(path.with_suffix(".npz"))["y"], b, g)
        report["smoothed"] = True
    elif "!" in report["contacts"]:
        report = json.loads(path.with_suffix(".strike.json").read_text())
        y = np.load(path.with_suffix(".strike.npz"))["y"]
    else:
        y = mc.optimize(base, b, g, report, geometry)
    if improve and not smooth:
        y = refine(x, y, b, g, report, base)
    report["refined"] = improve
    assert np.isfinite(y).all() and np.array_equal(base[:, 55], y[:, 55])
    return save(folder, x, y, b, g, report)


def save(folder, x, y, b, g, report):
    from optimization.native_floor import foot_traces

    path = folder / "fits" / report["name"]
    for r in report["tracks"]:
        r.pop("samples", None)
    vertices = geometry(np.stack([x, y]), b, g)[0].reshape(2, len(x), 2, -1, 3)
    soles = np.stack([foot_traces(v, g)[0] for v in vertices])
    report["root_change"] = round(
        float(
            np.linalg.norm((x[:, 55] - y[:, 55]).reshape(-1, 3), axis=-1).max() * 1000
        ),
        2,
    )
    report["floor_change"] = round(float(np.abs(soles[1] - soles[0]).max()), 2)
    joints = np.stack([mc.fk(z, b, g)[0][:, :, :22] for z in (x, y)])
    report["shift"] = round(
        float(np.linalg.norm(joints[1] - joints[0], axis=-1).max()), 2
    )
    report["acc"] = (
        np.linalg.norm(np.diff(joints, n=2, axis=2), axis=-1)
        .max(axis=(1, 2, 3))
        .round(2)
        .tolist()
    )
    measured = []
    for t, r in mc.contacts(report):
        pts = [mc.closest(v[t], r["labels"]) for v in vertices]
        record = [
            int(t),
            *[round(float(p[0]), 2) for p in pts],
            ((pts[1][2] + pts[1][3]) / 2).round(1).tolist(),
        ]
        r.setdefault("samples", []).append(record)
        measured.append(record[1:3])
    gaps = np.array(measured).reshape(-1, 2)
    report["near"] = (np.abs(gaps) <= 5).sum(0).tolist()
    report["count"] = len(gaps)
    report["peak"] = np.abs(gaps).max(0, initial=0).tolist()
    np.savez_compressed(path.with_suffix(".npz"), x=x, y=y, b=b, g=g)
    path.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False)
    )
    return (
        report["index"],
        len(gaps),
        report["near"],
        report["peak"],
        report["shift"],
        report["acc"],
        report["floor_change"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode", choices=["infer", "fit", "strike", "refine", "smooth", "taper"]
    )
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--roles", type=Path, default=Path("configs/interx_interaction_roles.tsv")
    )
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--ids", type=int, nargs="+")
    args = p.parse_args()
    for k in ("timing", "fits"):
        (args.folder / k).mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    rows = list(csv.DictReader(args.roles.read_text().splitlines(), delimiter="\t"))
    with ProcessPoolExecutor(args.workers) as pool:
        tasks = [
            pool.submit(work, (args.mode, args.folder, i, r))
            for i, r in enumerate(rows)
            if (not args.ids or i in args.ids)
            and (args.mode != "strike" or "!" in r["contacts"])
        ]
        for f in as_completed(tasks):
            print(*f.result(), flush=True)


if __name__ == "__main__":
    main()
