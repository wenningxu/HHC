"""Render native motion and its projected intent measurements in the same camera."""

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from optimization.native_floor import foot_ids
from optimization.strike_intent import fk
from tools.render_native_strikes import encode
from tools.render_palm_sequences import (
    FACTOR,
    INK,
    MUTED,
    TEAL,
    camera,
    frame_panel,
    renderer,
    studio,
    text,
)
from tools.run_intent_examples import load


@torch.inference_mode()
def render(job):
    folder, row = job
    name = row["name"]
    x, b, g, v, faces, *_ = load(row)
    T, N = len(x), v.shape[2]
    vs = v.reshape(1, T, 2 * N, 3)
    points, scale, basis, offset = camera(vs, x[None], False)
    bg, floor = studio(vs, basis, offset, scale, 0.0)
    shade = renderer(folder / "shading.so")
    feet = [ids + i * N for i, gender in enumerate(g) for ids in foot_ids(gender)]
    layout = Image.new("RGB", (1280, 608), "white")
    draw = ImageDraw.Draw(layout)
    for q, (label, color) in enumerate(
        [("原动作 · 共同地面", INK), ("意图分析 · 重点关节与轨迹", TEAL)]
    ):
        text(draw, 20 + 640 * q, 30, label, 24, color)
        draw.rectangle((640 * q, 60, 640 * q + 639, 63), fill=color)
    text(draw, 615, 30, name, 19, MUTED, "rm")
    pos = fk(x, b, g)[0]
    coords = np.rint((pos @ basis * scale + offset)[:, :, :, :2] / FACTOR).astype("i")
    s = row["selection"]
    k = s["frame"]
    l, h = s["span"]
    patch = s["patch"]
    markers = [
        points[0, k, patch["source"] * N + patch["vertex"], :2],
        np.array(patch["barycentric"])
        @ points[0, k, (1 - patch["source"]) * N + np.array(patch["triangle"]), :2],
    ]
    colors = [(0, 86, 164), (180, 65, 7)]
    canvas = np.asarray(layout)
    with encode(folder / (name + ".mp4"), 608) as pipe:
        for t in range(T):
            frame = canvas.copy()
            plain = frame_panel(
                shade, points[0, t], vs[0, t], faces, bg, floor, basis, scale, feet
            )
            frame[64:, :640] = plain
            for j in reversed(row["joints"]):
                i = j["actor"] - 1
                track = np.ascontiguousarray(coords[i, :, j["joint"]])
                r = round(3 + 13 * j["weight"])
                if j["joint"] == s["keys"][i]:
                    cv2.polylines(
                        plain,
                        [track[max(0, t - 10) : t + 1]],
                        False,
                        colors[i],
                        2,
                        cv2.LINE_AA,
                    )
                cv2.circle(
                    plain, tuple(track[t]), r + 2, (255, 255, 255), -1, cv2.LINE_AA
                )
                cv2.circle(plain, tuple(track[t]), r, colors[i], -1, cv2.LINE_AA)
            if t == k:
                for p in markers:
                    at = tuple(np.rint(p / FACTOR).astype(int))
                    cv2.drawMarker(
                        plain, at, (26, 35, 47), cv2.MARKER_DIAMOND, 25, 5, cv2.LINE_AA
                    )
                    cv2.drawMarker(
                        plain,
                        at,
                        (255, 235, 60),
                        cv2.MARKER_DIAMOND,
                        25,
                        2,
                        cv2.LINE_AA,
                    )
            frame[64:, 640:] = plain
            frame[64:, 639:641] = 255
            cv2.putText(
                frame,
                f"{t:03d} / {T - 1:03d}",
                (1102, 38),
                cv2.FONT_HERSHEY_DUPLEX,
                0.76,
                (26, 64, 82),
                1,
                cv2.LINE_AA,
            )
            if l <= t < h:
                frame[60:64, 640:] = [239, 156, 42]
            pipe.write(frame)
            if t == k:
                Image.fromarray(frame).save(folder / (name + ".jpg"), quality=94)
    return name


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()
    rows = json.loads((args.folder / "examples.json").read_text())
    folder = args.folder / "media"
    folder.mkdir(exist_ok=True)
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-fPIC",
            "-shared",
            str(Path(__file__).with_name("palm_shading.cpp")),
            "-o",
            str(folder / "shading.so"),
        ],
        check=True,
    )
    torch.set_num_threads(1)
    with ProcessPoolExecutor(args.workers) as pool:
        for name in pool.map(render, [(folder, r) for r in rows]):
            print(name, flush=True)


if __name__ == "__main__":
    main()
