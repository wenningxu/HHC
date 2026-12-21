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


def verify(job):
    plan, source = job
    name = plan["name"]
    r = json.loads((source / f"{name}.json").read_text())
    with np.load(source / f"{name}.npz") as f:
        x, y, b, g = [f[k] for k in ["original", "raw", "betas", "gender"]]
    assert all(np.array_equal(a, c) for a, c in zip((x, b, g), read_train(name, BASE)))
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
