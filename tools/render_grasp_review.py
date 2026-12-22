"""Show grounded original, the failed point-fit and experimental grip side by side."""

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

from optimization.native_floor import foot_ids
from tools.audit_contact_footprints import surface
from tools.render_palm_sequences import (
    camera,
    frame_panel,
    geometry,
    renderer,
    studio,
    text,
)


def view(verts, center, ts, avoid):
    best = None
    for angle in np.arange(16) * np.pi / 8:
        for el in [0.28, 0.75, -0.34]:
            right = np.array([np.cos(angle), 0, -np.sin(angle)])
            front = np.array(
                [np.sin(angle) * np.cos(el), np.sin(el), np.cos(angle) * np.cos(el)]
            )
            if avoid is not None and front @ avoid > 0.25:
                continue
            basis = np.stack([right, np.cross(right, front), front], axis=1)
            xyz = (verts[:, ts, ::8] - center[None, ts, None, :]) @ basis
            score = (
                (np.square(xyz[..., :2]).sum(-1) < 68**2) & (xyz[..., 2] > 35)
            ).sum() + abs(el - 0.28) * 9
            if best is None or score < best[0]:
                best = score, basis
    return best[1]


def zoom(shade, v, faces, center, basis):
    scale = 1.55
    out = np.full((456, 960, 3), [230, 238, 245], dtype="uint8")
    points = np.ascontiguousarray(
        (v - center) @ basis * scale + [480, 228, 0], dtype="f"
    )
    shade(
        960,
        456,
        len(faces),
        len(faces) // 2,
        points.ctypes.data,
        len(points),
        faces.ctypes.data,
        out.ctypes.data,
        8,
        scale,
    )
    return cv2.resize(out, (640, 304), interpolation=cv2.INTER_AREA)


@torch.inference_mode()
def render(p):
    dst = p.parent.parent / "media"
    row = json.loads(p.read_text())
    z = np.load(p.with_suffix(".npz"))
    raw = np.stack([z[key] for key in ("original", "previous", "candidate")])
    b, g = z["b"], z["g"]
    vs, faces = geometry(raw, b, g)
    pts, scale, basis, offset = camera(vs, raw, False)
    bg, floor = studio(vs, basis, offset, scale, 0.0)
    shade = renderer(dst / "shading.so")
    feet = [ids + i * 10475 for i, gender in enumerate(g) for ids in foot_ids(gender)]
    views = []
    for i, e in enumerate(row["events"]):
        actor = e["actor"]
        patch = surface(g, b, actor, e["pair"][actor])
        ids = patch.ids[patch.core] + actor * 10475
        center = gaussian_filter1d(vs[-1][:, ids].mean(1), 1.5, axis=0)
        ts = np.linspace(e["start"], e["end"] - 1, 5, dtype=int)
        other = (
            views[0][1][:, 2] if i and e["pair"] == row["events"][0]["pair"] else None
        )
        views.append((center, view(vs, center, ts, other)))
    canvas = Image.new("RGB", (1920, 1216), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (label, color) in enumerate(
        [
            ("原动作 · 共同地面", "#18374c"),
            ("上版 · 单点约束", "#a24e21"),
            ("本次试修 · 掌面与五指", "#067867"),
        ]
    ):
        text(draw, 640 * i + 18, 30, label, 24, color)
        draw.rectangle((i * 640, 59, i * 640 + 639, 63), fill=color)
    text(draw, 615, 30, p.stem, 19, "#536b80", "rm")
    frame = np.asarray(canvas).copy()
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1216",
        "-r",
        "30",
        "-i",
        "pipe:0",
        "-an",
        "-vcodec",
        "libx264",
        "-crf",
        "16",
        "-preset",
        "veryfast",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-g",
        "12",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dst / (p.stem + ".mp4")),
    ]
    key = sum(row["events"][0][k] for k in ["start", "end"]) // 2
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for t in range(len(raw[0])):
            frame[:64] = np.asarray(canvas)[:64]
            for i in range(3):
                sl = slice(i * 640, (i + 1) * 640)
                frame[64:608, sl] = frame_panel(
                    shade, pts[i, t], vs[i, t], faces, bg, floor, basis, scale, feet
                )
                for k, (center, axes) in enumerate(views):
                    top = 608 + 304 * k
                    frame[top : top + 304, sl] = zoom(
                        shade, vs[i, t], faces, center[t], axes
                    )
                    frame[top : top + 3, sl] = 255
            frame[:, 639:641] = 255
            frame[:, 1279:1281] = 255
            cv2.putText(
                frame,
                f"{t:03d} / {len(raw[0]) - 1:03d}",
                (1755, 38),
                cv2.FONT_HERSHEY_DUPLEX,
                0.75,
                (26, 64, 82),
                1,
                cv2.LINE_AA,
            )
            proc.stdin.write(frame)
            if t == key:
                Image.fromarray(frame).save(dst / (p.stem + ".jpg"), quality=94)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(p.stem)
    return p.stem


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dst", type=Path)
    args = p.parse_args()
    dst = args.dst / "media"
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
    torch.set_num_threads(1)
    with ProcessPoolExecutor(6) as pool:
        for name in pool.map(render, sorted((args.dst / "pilot").glob("G*R???.json"))):
            print(name, flush=True)
