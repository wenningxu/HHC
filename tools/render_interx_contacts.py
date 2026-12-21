"""Synchronous video and a paired mesh close-up for each inferred interval."""

import argparse
import csv
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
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
    frame_panel,
    geometry,
    renderer,
    studio,
    text,
)


def closeup(shade, vertices, faces, mid):
    # Search for a low-occlusion view once, then keep the same projection on both sides.
    samples = vertices[:, ::6] - mid
    best = None
    for phi in (0.25, 0.87, -0.24):
        for theta in np.arange(12) * np.pi / 6:
            right = np.array([np.cos(theta), 0, -np.sin(theta)])
            front = np.array(
                [np.sin(theta) * np.cos(phi), np.sin(phi), np.cos(theta) * np.cos(phi)]
            )
            basis = np.stack([right, np.cross(right, front), front], axis=1)
            proj = samples @ basis
            occluded = (
                (proj[:, :, 0] ** 2 + proj[:, :, 1] ** 2 < 85**2) & (proj[:, :, 2] > 38)
            ).sum()
            score = occluded + abs(phi - 0.25) * 2
            if best is None or score < best[0]:
                best = score, basis
    panels = []
    for v in vertices:
        scale = 1.35
        view = np.full((550, 960, 3), [231, 238, 244], dtype="uint8")
        points = np.ascontiguousarray(
            (v - mid) @ best[1] * scale + [480, 275, 0], dtype="f"
        )
        shade(
            960,
            550,
            len(faces),
            len(faces) // 2,
            points.ctypes.data,
            len(points),
            faces.ctypes.data,
            view.ctypes.data,
            10,
            scale,
        )
        panels.append(cv2.resize(view, (640, 366), interpolation=cv2.INTER_AREA))
    return np.hstack(panels)


@torch.inference_mode()
def render(job):
    folder, row = job
    name = row["name"]
    file = folder / "fits" / name
    report = json.loads(file.with_suffix(".json").read_text())
    z = np.load(file.with_suffix(".npz"))
    raw = np.stack([z["x"], z["y"]])
    g = z["g"]
    vs, faces = geometry(raw, z["b"], g)
    points, scale, basis, offset = camera(vs, raw, False)
    bg, floor = studio(vs, basis, offset, scale, 0.0)
    dst = folder / "media"
    shade = renderer(dst / "shading.so")
    feet = [
        ids + i * vs.shape[2] // 2
        for i, gender in enumerate(g)
        for ids in foot_ids(gender)
    ]
    layout = Image.new("RGB", (1280, 608), "white")
    draw = ImageDraw.Draw(layout)
    tracks = report["tracks"]
    for q, (label, color) in enumerate(
        [
            ("原动作 · 原体型落地", INK),
            ("修复候选" if tracks else "无接触 · 保留原动作", TEAL),
        ]
    ):
        text(draw, 20 + 640 * q, 30, label, 24, color)
        draw.rectangle((640 * q, 60, 640 * q + 639, 63), fill=color)
    text(draw, 615, 30, name, 19, MUTED, "rm")
    canvas = np.asarray(layout)
    active = np.zeros(raw.shape[1], dtype=int)
    for i, r in enumerate(tracks):
        for l, h in r["spans"]:
            active[l:h] += 1
            t = (l + h - 1) // 2
            mid = next(q[-1] for q in r["samples"] if q[0] == t)
            img = closeup(shade, vs[:, t], faces, mid)
            Image.fromarray(img).save(dst / f"{name}_{i}_{t}.jpg", quality=92)
    with encode(dst / f"{name}.mp4", 608) as pipe:
        for t in range(raw.shape[1]):
            frame = canvas.copy()
            for j in range(2):
                frame[64:, 640 * j : 640 * j + 640] = frame_panel(
                    shade, points[j, t], vs[j, t], faces, bg, floor, basis, scale, feet
                )
            frame[64:, 639:641] = 255
            cv2.putText(
                frame,
                f"{t:03d} / {len(active) - 1:03d}",
                (1102, 38),
                cv2.FONT_HERSHEY_DUPLEX,
                0.76,
                (26, 64, 82),
                1,
                cv2.LINE_AA,
            )
            if active[t]:
                frame[60:64, 640:] = [239, 156, 42]
                for k in range(active[t]):
                    cv2.circle(
                        frame, (848 + k * 26, 31), 7, (231, 139, 22), -1, cv2.LINE_AA
                    )
            pipe.write(frame)
    return report["index"], name


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--ids", nargs="+", type=int)
    p.add_argument(
        "--roles", type=Path, default=Path("configs/interx_interaction_roles.tsv")
    )
    args = p.parse_args()
    dst = args.folder / "media"
    dst.mkdir(exist_ok=True)
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-fPIC",
            "-shared",
            str(Path(__file__).with_name("palm_shading.cpp")),
            "-o",
            str(dst / "shading.so"),
        ],
        check=True,
    )
    rows = list(csv.DictReader(args.roles.read_text().splitlines(), delimiter="\t"))
    torch.set_num_threads(1)
    with ProcessPoolExecutor(args.workers) as pool:
        tasks = [
            pool.submit(render, (args.folder, r))
            for i, r in enumerate(rows)
            if not args.ids or i in args.ids
        ]
        for job in as_completed(tasks):
            print(*job.result(), flush=True)


if __name__ == "__main__":
    main()
