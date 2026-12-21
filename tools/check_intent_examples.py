"""Verify projection, metric selection and media against native data; build offline review."""

import argparse
import json
import pickle
import subprocess
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from optimization.intent_analysis import FACETS, JOINTS
from optimization.intent_geometry import region, region_map
from optimization.strike_intent import fk
from tools.interx_mesh_contact import BASE
from tools.run_intent_examples import load
from utils.paramUtil import CANDIDATES


def compare_regions(name, regions):
    # Previously cached LLM output from the first caption, not hand-labeled truth.
    path = BASE / "contact_pairs_codex_luna_strict_v3_train" / f"{name}.pkl"
    if not path.is_file():
        return "empty"
    pairs = pickle.loads(path.read_bytes())
    if not pairs:
        return "empty"
    areas = [set(CANDIDATES[label]) for label in regions]
    for order, label in [((1, 2), "same"), ((2, 1), "reversed")]:
        if any(
            all(area.intersection(pair[f"p{i}_ids"]) for area, i in zip(areas, order))
            for pair in pairs
        ):
            return label
    return "different"


def verify(job):
    folder, row = job
    name = row["name"]
    q = row["selection"]
    l, h = q["span"]
    k = q["frame"]
    assert 0 <= l <= k < h <= row["frames"]
    data, b, g, v, faces, captions, _ = load(row)
    assert len(data) == row["frames"] and row["captions"] == captions
    j, _ = fk(data, b, g)
    p = q["patch"]
    assert abs(sum(p["barycentric"]) - 1) < 1e-6 and min(p["barycentric"]) >= -1e-4
    src = p["source"]
    a, c = [None] * 2, [None] * 2
    c[src] = [p["vertex"]]
    c[1 - src] = p["triangle"]
    assert np.array_equal(faces[p["face"]], p["triangle"])
    a[src] = v[k, src, p["vertex"]]
    a[1 - src] = np.array(p["barycentric"]) @ v[k, 1 - src, p["triangle"]]
    assert abs(np.linalg.norm(a[0] - a[1]) - p["gap_mm"]) < 0.002
    ids = []
    for i, part in enumerate(q["regions"]):
        assert np.isin(c[i], region(part)).all()
        ids.append(
            [int(key) for key, vs in region_map().items() if np.isin(c[i], vs).any()]
        )
    row["region_ids"] = ids
    row["caption_match"] = compare_regions(name, q["regions"])
    row["points_mm"] = np.array(a).round(3).tolist()
    row["leg_axis"] = []
    for i, key in enumerate(q["keys"]):
        if key in (4, 5):
            hip = j[i, k, key - 3]
            d = j[i, k, key] - hip
            row["leg_axis"].append([i + 1, float((a[i] - hip) @ d / (d @ d))])
    assert abs(sum(r["weight"] for r in row["joints"]) - 1) < 1e-7
    for r in row["joints"]:
        i = r["actor"] - 1
        u = r["joint"]
        assert r["weight"] > 0 and JOINTS[u] == r["label"]
        if "path_mm" in r["original"]:
            p = j[i, max(0, l - 12) : h + 12, u]
            assert np.isclose(
                sum(np.linalg.norm(y - x) for x, y in zip(p, p[1:])),
                r["original"]["path_mm"],
            )
        if "in_mm" in r["original"]:
            assert np.allclose(
                j[i, l, u] - j[i, max(0, l - 6), u], r["original"]["in_mm"]
            )
    movie = folder / "media" / f"{name}.mp4"
    details = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-threads",
                "1",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames,r_frame_rate,width,height",
                "-of",
                "json",
                str(movie),
            ]
        )
    )["streams"][0]
    assert (
        int(details["nb_read_frames"]) == len(data)
        and details["r_frame_rate"] == "30/1"
        and (details["width"], details["height"]) == (1280, 608)
    )
    assert movie.with_suffix(".jpg").is_file()
    return row


def summary(rows):
    known = [r for r in rows if r["annotations"]]

    def evidence(r):
        l, h = r["selection"]["span"]
        k = r["selection"]["frame"]
        covered = np.array(
            [any(a <= t < b for a, b in r["annotations"]) for t in range(r["frames"])]
        )
        mask = (np.arange(len(covered)) >= l) & (np.arange(len(covered)) < h)
        return (
            int(covered[k]),
            int(covered[mask].any()),
            float((covered & mask).sum() / (covered | mask).sum()),
            float(covered.mean()),
        )

    stats = np.array([evidence(r) for r in known]).reshape(-1, 4)
    return dict(
        region_comparison=Counter(r["caption_match"] for r in rows),
        clips=len(rows),
        categories=len(set(r["category"] for r in rows)),
        frames=sum(r["frames"] for r in rows),
        annotated=len(known),
        zero=sum(r["annotations"] == [] for r in rows),
        missing=sum(r["annotations"] is None for r in rows),
        peak_hit=int(stats[:, 0].sum()),
        overlap=int(stats[:, 1].sum()),
        median_IoU=float(np.median(stats[:, 2])) if known else None,
        mean_contact_fraction=float(stats[:, 3].mean()) if known else None,
        near=sum(r["selection"]["patch"]["median_mm"] <= 35 for r in rows),
        clear=sum(not r["flags"] for r in rows),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--page-only", action="store_true")
    args = p.parse_args()
    folder = args.folder
    result = folder / "review.json"
    if not args.page_only:
        torch.set_num_threads(1)
        examples = json.loads((folder / "examples.json").read_text())
        with ProcessPoolExecutor(8) as pool:
            rows = list(pool.map(verify, [(folder, r) for r in examples]))
        report = dict(summary=summary(rows), facets=FACETS, rows=rows)
        result.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False))
    report = json.loads(result.read_text())
    print(report["summary"], flush=True)
    page = folder / "results.html"
    page.write_text(
        Path(__file__)
        .with_name("intent_examples.html")
        .read_text()
        .replace("INSERT_DATA", result.read_text().replace("</", r"<\/"))
    )
    archive = folder / "InterX-intent-review.zip"
    with zipfile.ZipFile(archive, "w") as out:
        for f in (page, result):
            out.write(f, f.name)
        for r in report["rows"]:
            for ext in (".mp4", ".jpg"):
                f = folder / "media" / (r["name"] + ext)
                out.write(f, f.relative_to(folder))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    print(archive, archive.stat().st_size)


if __name__ == "__main__":
    main()
