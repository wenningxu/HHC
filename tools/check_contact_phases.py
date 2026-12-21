"""Validate saved Inter-X phase repairs on full-body SMPL-X vertices."""

import argparse
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from optimization.contact_retry import get_hands
from optimization.native_strike import depth_trace
from optimization.strike_intent import fk
from tools.fit_contact_phases import metrics
from tools.interx_mesh_contact import BASE, read_train
from tools.refine_interx_palm_grip import measure
from tools.render_palm_sequences import geometry
from tools.repair_native_strikes import palm_patch


def check_ground(x, y, b, g, source, air, info):
    from optimization.native_floor import foot_traces
    from tools.render_palm_sequences import intervals

    assert info["plane_y_m"] == 0 and [intervals(m) for m in air] == info["airborne"]
    assert np.array_equal(x[:, :55], source[:, :55])
    assert np.array_equal(x[:, 55, [0, 2, 3, 5]], source[:, 55, [0, 2, 3, 5]])
    assert np.array_equal(x[:, 55], y[:, 55])
    views, _ = geometry(np.stack([x, y]), b, g)
    traces = []
    for view in views:
        sole, _ = foot_traces(view, g)
        low = view.reshape(len(x), 2, -1, 3)[:, :, :, 1].min(2).T
        assert np.array_equal(low, sole.min(1))
        traces.append(low)
    for trace in traces:
        assert trace.min() > -5 and trace[~air].max() < 12
    low = traces[-1]
    before = (
        traces[0]
        - (x[:, 55, [1, 4]] - source[:, 55, [1, 4]]).T * 1000
        - info["previous_floor_mm"]
    )
    return dict(
        before=before[~air].tolist(),
        original=traces[0][~air].tolist(),
        after=low[~air].tolist(),
        air_frames=int(air.sum()),
        air_peak_mm=float(low[air].max()) if air.any() else None,
        support_mm=[
            np.percentile(d[~mask], [0, 50, 95, 100]).tolist()
            for d, mask in zip(low, air)
        ],
    )


def verify(job):
    plan, source = job
    name = plan["name"]
    r = json.loads((source / f"{name}.json").read_text())
    with np.load(source / f"{name}.npz") as f:
        x, y, b, g = [f[k] for k in ["original", "raw", "betas", "gender"]]
        capture = f["unaligned"] if "ground" in r else x
        floor = (
            check_ground(x, y, b, g, capture, f["airborne"], r["ground"])
            if "ground" in r
            else None
        )
    assert all(
        np.array_equal(a, c) for a, c in zip((capture, b, g), read_train(name, BASE))
    )
    assert y.shape == x.shape and np.isfinite(y).all()
    assert r["captions"] == plan["captions"] and r["meaning"] == plan["meaning"]
    assert [e["event"] for e in r["events"]] == [e["event"] for e in plan["events"]]
    allow = np.zeros_like(x, dtype=bool)
    events = []
    orig = fk(x, b, g)
    final = fk(y, b, g)
    for spec, e in zip(plan["events"], r["events"]):
        s, l, h = spec["event"]
        hs = get_hands(b, g, s)
        for i, hand in enumerate(hs):
            w = hand.wrist
            ids = [w - 4, w - 2, w, *range(hand.start, hand.start + 15)]
            allow[max(0, l - 23) : h + 23, ids, i * 3 : i * 3 + 3] = True
        q = metrics(x, y, b, g, orig, final, hs, spec, True)
        assert q["issues"] == e["issues"] and q["contact"] == e["contact"]
        assert set(q["issues"]).issubset(r["issues"])
        assert r["track"][s]["over5"] == int((depth_trace(y, hs) > 5.0).sum())
        vs, _ = geometry(y[None, l:h], b, g)
        peak = []
        support = []
        hits = []
        for v in vs[0]:
            hands = [
                v[hand.ids + i * (len(v) // 2)].astype(float)
                for i, hand in enumerate(hs)
            ]
            patch = palm_patch(hands, hs)
            m = measure(hs, hands)
            support.append(min(z["points"] for z in patch))
            peak.append(max(t["peak_mm"] for t in m))
            hits.append(
                bool(
                    support[-1] >= 15
                    and peak[-1] <= 3
                    and all(t["inside"] for t in patch)
                    and not any(t["total_self"] for t in m)
                )
            )
        events.append(
            dict(
                pair=s,
                start=l,
                end=h - 1,
                frames=h - l,
                steady=e["steady"],
                peak_mm=max(peak),
                min_points=min(support),
                good=sum(hits),
                passed=all(hits) and "lost_contact" not in q["issues"],
                issues=q["issues"],
            )
        )
    assert np.array_equal(x[~allow], y[~allow])
    assert events or (r["issues"] and np.array_equal(x, y))
    if not r["issues"]:
        assert all(v["passed"] for v in events) and not r["missed"] and not r["notes"]
    return dict(
        **({"ground": floor} if floor else {}),
        name=name,
        index=r["index"],
        frames=len(x),
        events=events,
        issues=r["issues"],
        deferred=r["missed"],
        kind=r["meaning"]["kind"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    src = args.folder / "release"
    jobs = [(r, src) for r in json.loads((args.folder / "intervals.json").read_text())]
    torch.set_num_threads(1)
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(verify, jobs))
    events = [e for row in rows for e in row["events"]]
    names = [r["name"] for r in rows if not r["issues"]]
    summary = dict(
        clips=len(rows),
        frames=sum(r["frames"] for r in rows),
        attempted=sum(bool(r["events"]) for r in rows),
        deferred=sum(len(r["deferred"]) for r in rows),
        events=len(events),
        holds=sum(e["steady"] is not None for e in events),
        geometric=sum(e["passed"] for e in events),
        planned_frames=sum(e["frames"] for e in events),
        contact_frames=sum(e["good"] for e in events),
        accepted=len(names),
        names=names,
        rows=rows,
    )
    if "ground" in rows[0]:
        floors = [r["ground"] for r in rows]
        before, original, after = [
            np.concatenate([f.pop(k) for f in floors])
            for k in ("before", "original", "after")
        ]
        summary["ground"] = dict(
            support_frames=len(after),
            air_frames=sum(f["air_frames"] for f in floors),
            original_abs_p95_mm=float(np.percentile(abs(original), 95)),
            original_min_mm=float(original.min()),
            original_max_mm=float(original.max()),
            before_abs_p95_mm=float(np.percentile(abs(before), 95)),
            after_abs_p95_mm=float(np.percentile(abs(after), 95)),
            support_min_mm=float(after.min()),
            support_max_mm=float(after.max()),
        )
    (args.folder / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    with zipfile.ZipFile(
        args.folder / "checked-phases.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as out:
        for n in names:
            for suffix in ("npz", "json"):
                out.write(src / f"{n}.{suffix}", f"{n}.{suffix}")
    print({k: v for k, v in summary.items() if k not in ("rows", "names")})


if __name__ == "__main__":
    main()
