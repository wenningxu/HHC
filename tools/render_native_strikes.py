"""Two aligned native SMPL-X bodies and a synchronized close-up for each strike."""

import argparse
import json
import multiprocessing as mp
import subprocess
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from optimization.contact_retry import get_hands
from optimization.palm_grip import unit
from optimization.strike_intent import fk
from tools.interx_mesh_contact import BASE, read_train
from tools.render_palm_sequences import (
    FPS,
    INK,
    MUTED,
    TEAL,
    W,
    camera,
    changes,
    frame_panel,
    geometry,
    intervals,
    renderer,
    studio,
    text,
)
from tools.repair_native_strikes import PLAN


@contextmanager
def encode(path, height):
    tmp = path.with_suffix(".partial.mp4")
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
        f"{W * 2}x{height}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-vcodec",
        "libx264",
        "-crf",
        "16",
        "-preset",
        "veryfast",
        "-g",
        "15",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        yield enc.stdin
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError(path)
    tmp.replace(path)


def hand_camera(vs, hs, event, angle):
    _, l, h = event
    k = (l + h) // 2
    normal = unit(angle[1, k, hs[1].wrist, :, 1] - angle[0, k, hs[0].wrist, :, 1])
    eye = np.array([0.0, 1.0, 0.0])
    if abs(normal @ eye) > 0.90:
        eye = np.array([0.0, 0.0, 1.0])
    front = unit(np.cross(normal, eye) + 0.27 * eye + 0.12 * normal)
    right = unit(np.cross(eye, front))
    basis = np.stack((right, np.cross(right, front), front), axis=1)
    count = vs.shape[2] // 2
    vertices = np.concatenate(
        [vs[:, :, hand.ids + i * count] for i, hand in enumerate(hs)], axis=2
    )
    active = np.r_[hs[0].active, hs[1].active + len(hs[0].ids)]
    faces = np.ascontiguousarray(
        np.vstack([hs[0].faces, hs[1].faces + len(hs[0].ids)]), dtype="i"
    )
    points = vertices @ basis
    targets = points[:, :, active]
    low, high = targets.min((0, 2)), targets.max((0, 2))
    centers = (low + high) / 2
    width = np.maximum.reduce(
        [
            high[:, 0] - low[:, 0],
            (high[:, 1] - low[:, 1]) * 640 / 326,
            np.full(len(low), 385),
        ]
    )
    # Frame the same physical region in both versions. Stabilize scale near impact.
    scale = 1160 / np.maximum(width, width[k] * 0.98)
    projected = (points - centers[None, :, None, :]) * scale[None, :, None, None] + [
        640,
        326,
        0,
    ]
    return np.ascontiguousarray(projected, dtype="f"), faces, scale


def closeup(shade, view, t, split):
    points, faces, scales = view
    parts = []
    for j in range(2):
        v = points[j, t]
        img = np.full((652, 1280, 3), [237, 242, 247], dtype="uint8")
        shade(
            1280,
            652,
            len(faces),
            split,
            v.ctypes.data,
            len(v),
            faces.ctypes.data,
            img.ctypes.data,
            10,
            scales[t],
        )
        parts.append(cv2.resize(img, (640, 326), interpolation=cv2.INTER_AREA))
    zoom = np.hstack(parts)
    zoom[:, 639:641] = 255
    return zoom


@torch.inference_mode()
def render(task):
    idx, n, folder = task
    out = folder / "media"
    r = json.loads((folder / "release" / f"{n}.json").read_text())
    with np.load(folder / "release" / f"{n}.npz") as f:
        x, y, b, g = [f[k] for k in ["original", "raw", "betas", "gender"]]
        aligned = "ground" in r
        source = f["unaligned"] if aligned else x
    assert np.array_equal(x[:, :55], source[:, :55])
    assert np.array_equal(x[:, 55, [0, 2, 3, 5]], source[:, 55, [0, 2, 3, 5]])
    assert all(
        np.array_equal(a0, b0) for a0, b0 in zip((source, b, g), read_train(n, BASE))
    )
    assert np.array_equal(x[:, 55], y[:, 55])
    raw = np.stack((x, y))
    vs, faces = geometry(raw, b, g)
    points, scale, basis, offset = camera(vs, raw, False)
    feet = None
    if aligned:
        from optimization.native_floor import foot_ids

        feet = [
            ids + i * (vs.shape[2] // 2)
            for i, gender in enumerate(g)
            for ids in foot_ids(gender)
        ]
        low = vs.reshape(2, len(x), 2, -1, 3)[:, :, :, :, 1].min(3)
        r["ground"]["sole_mm"] = low.astype(float).round(1).tolist()
    bg, floor = studio(vs, basis, offset, scale, 0.0 if aligned else None)
    shade = renderer(out / "shading.so")
    layout = Image.new("RGB", (1280, 608), "white")
    draw = ImageDraw.Draw(layout)
    text(draw, 22, 29, "原动作 · 已落地" if aligned else "Inter-X 原动作", 26, INK)
    text(draw, 615, 29, n, 20, MUTED, "rm")
    text(
        draw,
        662,
        29,
        ("落地后 · 击掌修复" if aligned else "同体型修复")
        if not r["issues"]
        else (
            ("落地后 · 击掌待复核" if r["events"] else "仅落地 · 未套用击掌")
            if aligned
            else ("同体型候选 · 待复核" if r["events"] else "保留原片 · 未套用击掌")
        ),
        26,
        TEAL,
    )
    for j, color in enumerate([INK, TEAL]):
        draw.rectangle((640 * j, 60, 640 * j + 639, 63), fill=color)
    canvas = np.asarray(layout)
    name = f"{idx:02}"
    r["edits"] = intervals(changes(x, y))
    r["id"] = idx
    _, angles = fk(y, b, g)
    cache = {}
    for rec in r["events"]:
        s, l, h = rec["event"]
        rec["start"] = max(0, l - (17 if "meaning" in r else 13))
        rec["stop"] = min(len(x), h + (19 if "meaning" in r else 14))
        for t in range(rec["start"], rec["stop"]):
            cache[t] = None
    with encode(out / f"{name}.mp4", 608) as file:
        for t in range(len(x)):
            frame = canvas.copy()
            for j in range(2):
                frame[64:, j * W : (j + 1) * W] = (
                    frame[64:, :W].copy()
                    if j and np.array_equal(x[t], y[t])
                    else frame_panel(
                        shade,
                        points[j, t],
                        vs[j, t],
                        faces,
                        bg,
                        floor,
                        basis,
                        scale,
                        feet,
                    )
                )
            frame[64:, 639:641] = 255
            cv2.putText(
                frame,
                f"{t:03d} / {len(x) - 1:03d}",
                (1108, 38),
                cv2.FONT_HERSHEY_DUPLEX,
                0.78,
                (32, 60, 78),
                1,
                cv2.LINE_AA,
            )
            file.write(frame)
            if t in cache:
                cache[t] = frame
    for e, rec in enumerate(r["events"]):
        s, l, h = rec["event"]
        hs = get_hands(b, g, s)
        view = hand_camera(vs, hs, rec["event"], angles)
        with encode(out / f"{name}-{e}.mp4", 942) as file:
            for t in range(rec["start"], rec["stop"]):
                frame = np.empty((942, 1280, 3), dtype="uint8")
                frame[:608] = cache[t]
                frame[608:616] = 255
                frame[616:] = closeup(shade, view, t, len(hs[0].faces))
                if l <= t < h:
                    frame[608:614, 641:] = (
                        [16, 132, 118] if not rec["issues"] else [186, 110, 49]
                    )
                file.write(frame)
                if t == (l + h) // 2:
                    Image.fromarray(frame).save(out / f"{name}-{e}.jpg", quality=94)
    (out / f"{name}.json").write_text(
        json.dumps(r, ensure_ascii=False, allow_nan=False)
    )
    return idx, len(x), len(r["events"])


def build(folder):
    names = list(json.loads(PLAN.read_text()))
    out = folder / "media"
    rows = []
    for i, n in enumerate(names):
        r = json.loads((out / f"{i:02}.json").read_text())
        assert r["name"] == n and (out / f"{i:02}.mp4").is_file()
        rows.append(r)
    filename = "contact_phases.html" if "meaning" in rows[0] else "native_strikes.html"
    template = Path(__file__).with_name(filename).read_text()
    page = template.replace(
        "INSERT_ROWS", json.dumps(rows, ensure_ascii=False).replace("</", r"<\/")
    )
    (folder / "results.html").write_text(page)
    entries = {
        "native21": ["palm15"],
        "phase21": ["palm15"],
        "floor21": ["phase21", "palm15"],
    }
    for target in entries.get(folder.name, []):
        index = folder.parent / target / "results.html"
        index.parent.mkdir(exist_ok=True)
        backup = index.with_name(
            {
                "native21": "before-native.html",
                "phase21": "before-phases.html",
                "floor21": "before-floor.html",
            }[folder.name]
        )
        if index.exists() and not backup.exists():
            backup.write_bytes(index.read_bytes())
        temp = index.with_suffix(".partial.html")
        temp.write_text(
            page.replace(
                '<meta charset="utf-8">',
                f'<meta charset="utf-8"><base href="../{folder.name}/">',
                1,
            )
        )
        temp.replace(index)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--ids", type=int, nargs="+")
    p.add_argument("--page", action="store_true")
    args = p.parse_args()
    if args.page:
        build(args.folder)
        return
    out = args.folder / "media"
    out.mkdir(exist_ok=True)
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-fPIC",
            "-shared",
            str(Path(__file__).with_name("palm_shading.cpp")),
            "-o",
            str(out / "shading.so"),
        ],
        check=True,
    )
    names = list(json.loads(PLAN.read_text()))
    torch.set_num_threads(1)
    with mp.get_context("fork").Pool(args.workers) as pool:
        for r in pool.imap_unordered(
            render, [(i, names[i], args.folder) for i in args.ids or range(len(names))]
        ):
            print(*r, flush=True)


if __name__ == "__main__":
    main()
