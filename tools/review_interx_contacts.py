"""Audit each fitted clip from saved poses and build the offline comparison."""

import argparse
import csv
import json
import subprocess
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from optimization.intent_analysis import analyze
from optimization.intent_geometry import options
from optimization.mesh_contact import model
from optimization.native_floor import foot_traces
from optimization.strike_intent import fk
from tools.render_palm_sequences import geometry
from tools.trace_interx_regions import LABELS

JOINTS = {
    label: k
    for part in [
        "hand",
        "arm",
        "shoulder",
        "leg",
        "foot",
        "head",
        "chest",
        "back",
        "waist",
        "butt",
        "stomach",
        "neck",
    ]
    for label, k in options(part)
}


def review(task):
    folder, role = task
    name = role["name"]
    path = folder / "fits" / name
    row = json.loads(path.with_suffix(".json").read_text())
    assert all(row[k] == v for k, v in role.items())
    raw = np.load(folder / "tracks" / f"{name}.npz")
    z = np.load(path.with_suffix(".npz"))
    assert all(np.array_equal(z[k], raw[k]) for k in ("x", "b", "g"))
    x, y, b, g = [z[k] for k in ("x", "y", "b", "g")]
    assert len(x) == len(y) == row["frames"] and np.isfinite(y).all()
    row["changed"] = not np.array_equal(x, y)
    assert bool(row["tracks"]) == row["changed"]
    row["root_change"] = round(
        float(
            np.linalg.norm((x[:, 55] - y[:, 55]).reshape(-1, 3), axis=-1).max() * 1000
        ),
        2,
    )
    soles = np.stack(
        [foot_traces(v, g)[0] for v in geometry(np.stack([x, y]), b, g)[0]]
    )
    row["support"] = round(
        float(np.abs(soles[1] - soles[0])[soles[0] < 12].max(initial=0)), 2
    )
    row["sole_min"] = soles.min(axis=(1, 2, 3)).round(2).tolist()
    orig, sol = [fk(q, b, g) for q in (x, y)]
    parents = model(str(g[0])).parents.numpy()
    warn = []
    if row["count"] > row["near"][1]:
        warn.append("区间内有残差")
    if row["shift"] > 150:
        warn.append("关节位移大")
    if row["acc"][1] > max(45, row["acc"][0] * 1.15):
        warn.append("峰值加速度上升")
    if row["support"] > 8 or row["sole_min"][1] < -10:
        warn.append("复核支撑")
    for i, r in enumerate(row["tracks"]):
        r["detail"] = []
        pair = r["pair"]
        assert r["labels"] == [LABELS[c] for c in pair[:2]]
        assert [s[0] for s in r["samples"]] == [
            t for l, h in r["spans"] for t in range(l, h)
        ]
        if r.get("issues"):
            warn.extend(
                {
                    "arm": "手臂姿态",
                    "intent": "意图偏移",
                    "contact": "掌心严格检查未通过",
                }.get(s, s)
                for s in r["issues"]
            )
        for l, h in r["spans"]:
            joints = [JOINTS[k] for k in r["labels"]]
            tags = []
            for actor, c in enumerate(pair[:2]):
                lead = row["lead"] in ("=", str(actor + 1))
                f = ["pose", "swing" if lead or c in "LR" else "respond"]
                if h - l >= 5:
                    f.append("hold")
                if c in "uvfgD":
                    f.append("balance")
                if pair.endswith("*") and lead:
                    f.append("pulse")
                tags.append(f)
            result = analyze(orig, parents, joints, tags, (l, h), sol)
            records = [q for q in result if q["joint"] == joints[q["actor"] - 1]]
            records.sort(key=lambda q: q["actor"])
            item = []
            for q in records:

                def number(key, q=q):
                    v = q.get(key)
                    return None if v is None else round(float(v), 1)

                item.append(
                    [
                        q["label"],
                        number("in_deg"),
                        number("out_deg"),
                        number("center_rotation_deg"),
                        number("max_shift_mm"),
                    ]
                )
            if any((d or 0) > 40 for q in item for d in q[1:3]):
                warn.append("挥向偏差大")
            r["detail"].append(item)
        r.pop("d")
    row["warn"] = list(dict.fromkeys(warn))
    return row


def build(folder, rows):
    data = json.dumps(rows, ensure_ascii=False, allow_nan=False)
    (folder / "review.json").write_text(data)
    page = Path(__file__).with_name("interx_contacts.html").read_text()
    (folder / "results.html").write_text(
        page.replace("/*REPORT*/", data.replace("</", "<\\/"))
    )
    counts = [r for r in rows if r["count"]]
    gaps = np.array([s[1:3] for r in counts for q in r["tracks"] for s in q["samples"]])
    print(
        {
            "clips": len(rows),
            "frames": sum(r["frames"] for r in rows),
            "changed": len(counts),
            "tracks": sum(len(r["tracks"]) for r in rows),
            "multi": sum(len(r["tracks"]) > 1 for r in rows),
            "spans": sum(len(q["spans"]) for r in rows for q in r["tracks"]),
            "samples": len(gaps),
            "near": (abs(gaps) <= 5).sum(0).tolist(),
            "split": (gaps > 5).sum(0).tolist(),
            "inside": (gaps < -5).sum(0).tolist(),
            "mae": abs(gaps).mean(0).tolist(),
            "all_near": sum(r["near"][1] == r["count"] for r in counts),
            "no_flags": sum(not r["warn"] for r in counts),
            "support": max(r["support"] for r in rows),
            "min_floor": min(r["sole_min"][1] for r in rows),
        }
    )
    files = [folder / "results.html", folder / "review.json"]
    for r in rows:
        stem = r["name"]
        video = folder / "media" / f"{stem}.mp4"
        probe = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_frames,width,height,r_frame_rate",
                "-of",
                "json",
                str(video),
            ]
        )
        info = json.loads(probe)["streams"][0]
        assert (
            info["width"],
            info["height"],
            info["r_frame_rate"],
            int(info["nb_frames"]),
        ) == (1280, 608, "30/1", r["frames"])
        files.append(video)
        for i, q in enumerate(r["tracks"]):
            for l, h in q["spans"]:
                files.append(folder / "media" / f"{stem}_{i}_{(l + h - 1) // 2}.jpg")
    with zipfile.ZipFile(folder / "InterX-review.zip", "w") as archive:
        for p in files:
            archive.write(p, p.relative_to(folder))
    with zipfile.ZipFile(folder / "InterX-poses.zip", "w") as archive:
        for r in rows:
            p = folder / "fits" / (r["name"] + ".npz")
            archive.write(p, p.name)
        archive.write(folder / "review.json", "review.json")
    print(len(files), "review files")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--roles", type=Path, default=Path("configs/interx_interaction_roles.tsv")
    )
    args = p.parse_args()
    rows = list(csv.DictReader(args.roles.read_text().splitlines(), delimiter="\t"))
    torch.set_num_threads(1)
    with ProcessPoolExecutor(10) as pool:
        reports = list(pool.map(review, [(args.folder, r) for r in rows]))
    build(args.folder, reports)
