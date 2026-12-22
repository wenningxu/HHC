"""Bundle three-way grip comparisons and the complete independent contact audit."""

import argparse
import csv
import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np

GRIPS = {2, 3, 6, 7, 8, 18, 19, 45, 46, 49, 50, 65, 66, 68, 72, 80, 81}


def audit_rows(folder):
    for p in sorted((folder / "audit").glob("G*.json")):
        row = json.loads(p.read_text())
        for t in row["tracks"]:
            for i, c in enumerate(t["pair"]):
                valid = [s for s in t["records"] if abs(s["scalar"][1]) <= 5]
                near = [s["fit"][i] for s in valid]
                hand = c in "LR"

                def med(key, which="fit", t=t, i=i):
                    return round(
                        float(np.median([s[which][i][key] for s in t["records"]])), 2
                    )

                yield {
                    "name": row["name"],
                    "index": row["index"],
                    "reading": row["reading"],
                    "pair": t["pair"],
                    "actor": i + 1,
                    "hand": hand,
                    "grip": hand
                    and row["index"] in GRIPS
                    and t["pair"][1 - i] in "LRab",
                    "frames": len(t["records"]),
                    "scalar_near": len(valid),
                    "gap_over5": sum(a["palm_mm"] > 5 for a in near),
                    "no_support": sum(a["palm_n"] == 0 for a in near),
                    "dorsal_without_support": sum(
                        a["back_n"] > 0 and not a["palm_n"] and not a["fingers"]
                        for a in near
                    ),
                    "gap_before": med("palm_mm", "original"),
                    "gap_after": med("palm_mm"),
                    "coverage_before": med("coverage", "original"),
                    "coverage_after": med("coverage"),
                    "fingers": med("fingers"),
                    "peak_depth": max(s["fit"][i]["depth"] for s in t["records"]),
                }


def build(folder):
    data = sorted(audit_rows(folder), key=lambda r: r["index"])
    with (folder / "audit.csv").open("w", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, list(data[0].keys()))
        writer.writeheader()
        writer.writerows(data)
    for key in ["hand", "grip"]:
        selected = [r for r in data if r[key]]
        print(
            key,
            len({r["name"] for r in selected}),
            {
                k: sum(r[k] for r in selected)
                for k in [
                    "frames",
                    "scalar_near",
                    "gap_over5",
                    "no_support",
                    "dorsal_without_support",
                ]
            },
        )
    samples = []
    files = []
    for path in sorted((folder / "pilot").glob("G*R???.json")):
        r = json.loads(path.read_text())
        r["check"] = json.loads(path.with_suffix(".check.json").read_text())
        for e, c in zip(r["events"], r["check"], strict=True):
            assert len(e["samples"]) == e["end"] - e["start"]
            e["median"] = {
                k: np.median([[v[k] for v in f] for f in e["samples"]], axis=0)
                .round(2)
                .tolist()
                for k in ["coverage", "fingers", "palm_mm", "depth", "arc"]
            }
        z = np.load(path.with_suffix(".npz"))
        r["frames"] = len(z["original"])
        assert z["candidate"].shape == z["original"].shape == z["previous"].shape
        assert np.array_equal(z["candidate"][:, 55], z["original"][:, 55])
        assert np.isfinite(z["candidate"]).all()
        video = folder / "media" / f"{path.stem}.mp4"
        meta = json.loads(
            subprocess.check_output(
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
        )["streams"][0]
        assert (
            int(meta["nb_frames"]),
            meta["width"],
            meta["height"],
            meta["r_frame_rate"],
        ) == (r["frames"], 1920, 1216, "30/1")
        files.extend([video, video.with_suffix(".jpg")])
        samples.append(r)
    text = json.dumps(
        {"pilots": samples, "audit": data}, ensure_ascii=False, allow_nan=False
    )
    (folder / "summary.json").write_text(text)
    template = Path(__file__).with_name("grasp_review.html").read_text()
    (folder / "results.html").write_text(
        template.replace("/*DATA*/", text.replace("</", "<\\/"))
    )
    files.extend(folder / p for p in ["results.html", "audit.csv", "summary.json"])
    with zipfile.ZipFile(
        folder / "InterX-grasp-review.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as z:
        for p in files:
            z.write(p, p.relative_to(folder))
    with zipfile.ZipFile(
        folder / "InterX-grasp-data.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as z:
        for d in ["pilot", "native", "audit"]:
            for p in (folder / d).glob("G*"):
                z.write(p, p.relative_to(folder))
        z.write(folder / "audit.csv", "audit.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    build(p.parse_args().folder)
