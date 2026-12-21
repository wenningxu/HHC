"""Compare captured and grounded soles in four level views with one metric scale."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from optimization.native_floor import foot_ids
from tools.render_native_strikes import encode
from tools.render_palm_sequences import (
    INK,
    MUTED,
    TEAL,
    camera,
    geometry,
    renderer,
    text,
)


@torch.inference_mode()
def diagnostic(job):
    folder, plan = job
    name = plan["name"]
    idx = plan["index"]
    out = folder / "media"
    shade = renderer(out / "shading.so")
    src = folder / "release" / name
    info = json.loads(src.with_suffix(".json").read_text())["ground"]
    with np.load(src.with_suffix(".npz")) as d:
        before = d["unaligned"]
        before[:, 55, [1, 4]] -= info["previous_floor_mm"] / 1000
        raw = np.stack([before, d["raw"]])
        vs, faces = geometry(raw, d["betas"], d["gender"])
        feet = [np.concatenate(foot_ids(g)) for g in d["gender"]]
    # Only pan horizontally, identically in both views. Do not follow foot height.
    _, _, basis, _ = camera(vs[:, :1], raw, False)
    right = basis[:, 0]
    basis = np.stack(
        [right, [0, -1, 0], np.cross([0, 1, 0], right) * -1], axis=1
    ).astype("f")
    v = (vs @ basis).reshape(2, len(before), 2, -1, 3)
    faces = faces[: len(faces) // 2].copy()
    spans = []
    for i, ids in enumerate(feet):
        foot = v[0, :, i][:, ids, 0]
        spans.append(np.ptp(foot, axis=1).max())
        v[:, :, i, :, 0] -= (foot.min(1) + foot.max(1))[None, :, None] / 2
    scale = min(0.67, 590 / max(spans), 188 / max(1, -v[:, :, :, :, 1].max(3).min()))
    canvas = Image.new("RGB", (1280, 608), "white")
    draw = ImageDraw.Draw(canvas)
    for j, label in enumerate(
        ["旧版原动作", "落地后 · 修复结果" if plan["events"] else "原动作 · 仅落地"]
    ):
        color = [INK, TEAL][j]
        text(draw, j * 640 + 20, 31, label, 25, color)
        draw.rectangle((j * 640, 60, j * 640 + 639, 63), fill=color)
    text(draw, 618, 31, name, 19, MUTED, "rm")
    text(draw, 1260, 31, "平视脚底　/　地面 Y = 0", 18, MUTED, "rm")
    pixels = np.asarray(canvas)
    ground = 228
    with encode(out / f"{idx:02}-floor.mp4", 608) as pipe:
        for t in range(len(before)):
            frame = pixels.copy()
            for i in range(2):
                for j in range(2):
                    part = np.full((272, 640, 3), [239, 244, 248], dtype="uint8")
                    part[ground:] = [217, 228, 233]
                    cv2.line(part, (0, ground), (639, ground), (79, 121, 130), 2)
                    pts = v[j, t, i]
                    proj = np.ascontiguousarray(
                        pts * scale + [320, ground, 0], dtype="f"
                    )
                    shade(
                        640,
                        272,
                        len(faces),
                        0 if i else len(faces),
                        proj.ctypes.data,
                        len(proj),
                        faces.ctypes.data,
                        part.ctypes.data,
                        6,
                        scale,
                    )
                    cv2.putText(
                        part,
                        f"P{i + 1}   {-pts[:, 1].max():+.1f} mm",
                        (18, 257),
                        cv2.FONT_HERSHEY_DUPLEX,
                        0.63,
                        [(19, 81, 138), (140, 66, 12)][i],
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        part,
                        f"{t:03d}",
                        (568, 257),
                        cv2.FONT_HERSHEY_DUPLEX,
                        0.61,
                        (50, 76, 97),
                        1,
                        cv2.LINE_AA,
                    )
                    frame[64 + i * 272 : 336 + i * 272, j * 640 : (j + 1) * 640] = part
            frame[:, 639:641] = 255
            pipe.write(frame)
            if t == len(before) // 2:
                Image.fromarray(frame).save(out / f"{idx:02}-floor.jpg", quality=94)
    return idx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--ids", type=int, nargs="+")
    args = parser.parse_args()
    plans = json.loads((args.folder / "intervals.json").read_text())
    torch.set_num_threads(1)
    with ProcessPoolExecutor(args.workers) as pool:
        for idx in pool.map(
            diagnostic, [(args.folder, plans[i]) for i in args.ids or range(len(plans))]
        ):
            print(idx, flush=True)


if __name__ == "__main__":
    main()
