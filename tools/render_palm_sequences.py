"""Render full-length, frame-aligned Inter-X motion comparisons on CPU."""

import argparse
import ctypes as C
import json
import multiprocessing as mp
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from smplx.lbs import lbs

from optimization.mesh_contact import model
from tools.interx_mesh_contact import DONOR, read_train

FPS = 30
W, H = 640, 544
FACTOR = 1.5
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
INK = "#172f46"
TEAL = "#047e73"
MUTED = "#546c80"
cv2.setNumThreads(1)


@lru_cache(None)
def font(size):
    return ImageFont.truetype(FONT, size, index=2)


def text(draw, x, y, value, size, color=INK, anchor="lm"):
    draw.text((x, y), value, fill=color, font=font(size), anchor=anchor)


@lru_cache(None)
def renderer(path):
    shade = C.CDLL(str(path.resolve())).shade
    shade.argtypes = [C.c_int] * 4 + [
        C.c_void_p,
        C.c_int,
        C.c_void_p,
        C.c_void_p,
        C.c_int,
        C.c_float,
    ]
    shade.restype = None
    return shade


def intervals(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2).tolist()


def changes(x, y):
    return np.any(np.abs(x - y) > 1e-6, axis=(1, 2))


def geometry(raw, b, g):
    actors = []
    for i in range(2):
        m = model(str(g[i]))
        p = torch.tensor(raw[:, :, :, i * 3 : i * 3 + 3].reshape(-1, 56, 3)).float()
        verts, _ = lbs(
            torch.tensor(b[i]).float().expand(len(p), -1),
            p[:, :55].contiguous().flatten(1),
            m.v_template,
            m.shapedirs,
            m.posedirs,
            m.J_regressor,
            m.parents,
            m.lbs_weights,
        )
        actors.append((verts + p[:, 55:]).numpy().reshape(*raw.shape[:2], -1, 3))
    vs = np.concatenate(actors, axis=2) * 1000.0
    faces = np.vstack([m.faces, m.faces + actors[0].shape[2]]).astype(np.int32)
    return vs, faces


def camera(vs, raw, grip):
    # Use one fixed orthographic camera for both versions and every frame.
    d = np.median(raw[-1, :, 55, 3:] - raw[-1, :, 55, :3], axis=0)
    az = -np.arctan2(d[2], d[0]) + np.deg2rad(12 if grip else -9)
    el = np.deg2rad(15 if grip else 7)
    right = [np.cos(az), 0, -np.sin(az)]
    front = [np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)]
    basis = np.stack([right, np.cross(right, front), front], axis=1).astype("f")
    rotated = vs @ basis
    lo = rotated.min(axis=(0, 1, 2))
    hi = rotated.max(axis=(0, 1, 2))
    scale = min((W - 52) / (hi[0] - lo[0]), (H - 42) / (hi[1] - lo[1])) * FACTOR
    offset = (
        np.array([W * FACTOR / 2, H * FACTOR / 2, 0], dtype="f") - scale * (lo + hi) / 2
    )
    points = np.ascontiguousarray(rotated * scale + offset, dtype="f")
    assert (
        np.isfinite(points).all()
        and points[:, :, :, 0].min() > 0
        and points[:, :, :, 1].min() > 0
    )
    assert (
        points[:, :, :, 0].max() < W * FACTOR and points[:, :, :, 1].max() < H * FACTOR
    )
    return points, scale, basis, offset


def studio(vs, basis, offset, scale):
    w, h = int(W * FACTOR), int(H * FACTOR)
    bg = np.empty((h, w, 3), dtype=np.uint8)
    bg[:] = np.linspace([241, 245, 249], [225, 233, 239], h)[:, None, :]
    floor = float(np.percentile(vs[-1, :, :, 1].min(-1), 8))
    # This is a visual reference plane, never a per-frame foot correction.
    origin = (np.array([0.0, floor, 0.0]) @ basis) * scale + offset
    step = 500 * scale
    for k in range(-14, 15):
        x = round(origin[0] + step * k)
        y = round(origin[1] + step * k * basis[1, 2])
        if origin[1] - 3 * step * basis[1, 2] < y < h:
            cv2.line(bg, (0, y), (w, y), (213, 223, 232), 1, cv2.LINE_AA)
        if 0 <= x < w:
            cv2.line(
                bg,
                (x, int(origin[1] - 3 * step * basis[1, 2])),
                (x, h),
                (213, 223, 232),
                1,
                cv2.LINE_AA,
            )
    return bg, floor


def frame_panel(shade, points, verts, faces, bg, floor, basis, scale):
    h, w = bg.shape[:2]
    view = bg.copy()
    for ids in np.array_split(np.arange(len(points)), 2):
        # Shadow under each actor's lowest vertices, projected to one common plane.
        low = ids[verts[ids, 1] < verts[ids, 1].min() + 70]
        center = (
            points[low, :2].mean(0)
            + basis[1, :2] * (floor - verts[low, 1].mean()) * scale
        )
        x, y = np.rint(center).astype(int)
        a, b = max(1, round(410 * scale)), max(1, round(63 * scale))
        l, r = max(0, x - a), min(w, x + a)
        t, u = max(0, y - b), min(h, y + b)
        if l < r and t < u:
            yy, xx = np.ogrid[t:u, l:r]
            fade = 1 - 0.22 * np.exp(-3 * (((xx - x) / a) ** 2 + ((yy - y) / b) ** 2))
            view[t:u, l:r] = (view[t:u, l:r] * fade[:, :, None]).astype("uint8")
    shade(
        w,
        h,
        len(faces),
        len(faces) // 2,
        points.ctypes.data,
        len(points),
        faces.ctypes.data,
        view.ctypes.data,
        10,
        scale,
    )
    return cv2.resize(view, (W, H), interpolation=cv2.INTER_AREA)


def layout(info):
    canvas = Image.new("RGB", (1280, 720), "white")
    d = ImageDraw.Draw(canvas)
    for j, label in enumerate([info["before"], info["after"]]):
        x = W * j
        color = INK if not j else TEAL
        text(d, x + 24, 32, label, 26, color)
        d.rectangle((x, 62, x + 639, 65), fill=color)
    text(d, 616, 33, info["name"][:16], 20, MUTED, "rm")
    text(d, 1255, 33, info["action"] + "   /   " + info["status"], 20, MUTED, "rm")
    for j, (label, ranges, color) in enumerate(
        [
            ("本轮改动", info["edits"], "#19877b"),
            ("计划接触", info["contact"], "#d17a27"),
        ]
    ):
        y = 643 + 39 * j
        text(d, 24, y, label, 18, MUTED)
        d.rounded_rectangle((122, y - 5, 1052, y + 5), radius=4, fill="#e5ecf1")
        for start, end in ranges:
            d.rectangle(
                (
                    122 + round(930 * start / info["frames"]),
                    y - 5,
                    121 + round(930 * end / info["frames"]),
                    y + 5,
                ),
                fill=color,
            )
    text(d, 1257, 681, f"{info['frames']} 帧   ·   {FPS} fps", 18, MUTED, "rm")
    return np.asarray(canvas)


@torch.inference_mode()
def render(task):
    index, name, folder, previous, out = task
    started = time.perf_counter()
    row = json.loads((folder / "release" / f"{name}.json").read_text())
    src = folder / "release" / f"{name}.npz"
    old = previous / f"{name}.npz"
    if src.exists():
        with np.load(src) as data:
            x, y, b, g = [data[k] for k in ["original", "raw", "betas", "gender"]]
    else:
        x, b, g = read_train(name, DONOR)
        y = x
    if old.exists():
        with np.load(old) as data:
            assert (
                np.array_equal(data["original"], x)
                and np.array_equal(data["betas"], b)
                and np.array_equal(data["gender"], g)
            )
            prior = data["raw"]
    else:
        prior = x
    raw = np.stack((prior, y))
    assert np.isfinite(raw).all() and np.all(raw[:, :, 55] == x[None, :, 55])
    length = len(x)
    grip = "A028" in name
    contact = np.zeros(length, bool)
    for _, lo, hi in row["plan"]:
        contact[lo:hi] = True
    with h5py.File(folder / "checked/verified/pairs.h5", "r") as pairs:
        kept = (
            intervals(pairs[name]["mask"][:].any(axis=(1, 2))) if name in pairs else []
        )
    info = {
        "id": index,
        "name": name,
        "frames": length,
        "fps": FPS,
        "before": "上一轮精修" if old.exists() else "SSP62 输入",
        "after": "本轮精修" if src.exists() else "未求解 · 仅显示输入",
        "status": "训练入选" if kept else "未入选",
        "action": "掰手腕" if grip else "击掌",
        "contact": intervals(contact),
        "edits": intervals(changes(x, y)),
        "differences": intervals(changes(prior, y)),
        "kept": kept,
        "plan": row["plan"],
        "candidate": src.exists(),
    }
    vs, faces = geometry(raw, b, g)
    points, scale, basis, offset = camera(vs, raw, grip)
    background, floor = studio(vs, basis, offset, scale)
    canvas = layout(info)
    shade = renderer(out / "shading.so")
    path = out / f"{index:02}.mp4"
    temp = path.with_suffix(".partial.mp4")
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x720",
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
        "30",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for t in range(length):
            frame = canvas.copy()
            for j in range(2):
                if j and np.array_equal(raw[0, t], raw[1, t]):
                    panel = frame[66 : 66 + H, :W].copy()
                else:
                    panel = frame_panel(
                        shade,
                        points[j, t],
                        vs[j, t],
                        faces,
                        background,
                        floor,
                        basis,
                        scale,
                    )
                frame[66 : 66 + H, j * W : (j + 1) * W] = panel
            frame[66 : 66 + H, 639:641] = 255
            px = 122 + round(930 * (t + 0.5) / length)
            cv2.line(frame, (px, 628), (px, 696), (22, 47, 69), 3, cv2.LINE_AA)
            cv2.putText(
                frame,
                f"{t:03} / {length - 1:03}",
                (1103, 651),
                cv2.FONT_HERSHEY_DUPLEX,
                0.83,
                (23, 47, 70),
                1,
                cv2.LINE_AA,
            )
            enc.stdin.write(frame)
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError(temp)
    temp.replace(path)
    info["seconds"] = time.perf_counter() - started
    path.with_suffix(".json").write_text(json.dumps(info, ensure_ascii=False, indent=2))
    return info


def make_page(folder):
    """Upgrade the still comparison page, retaining its embedded hand views."""
    out = folder / "full"
    path = folder / "results.html"
    source = folder / "stills-original.html"
    if not source.exists():
        source.write_bytes(path.read_bytes())
    rows, _ = json.JSONDecoder().raw_decode(
        source.read_text().split("const rows=", 1)[1]
    )
    alerts = json.loads((folder / "transitions.json").read_text())
    for entry in rows:
        k = entry["id"]
        movie = json.loads((out / f"{k:02}.json").read_text())
        assert entry["name"] == movie["name"][:16]
        assert entry["kept"] == sum(h - l for l, h in movie["kept"])
        assert (out / f"{k:02}.mp4").is_file()
        entry.update(
            {
                a: movie[a]
                for a in [
                    "after",
                    "before",
                    "contact",
                    "differences",
                    "edits",
                    "plan",
                    "candidate",
                    "frames",
                    "fps",
                ]
            }
        )
        entry["warnings"] = alerts.get(str(k), [])
    template = Path(__file__).with_name("palm_playback.html").read_text()
    preview = out / "preview.txt"
    preview.write_text("".join(f"file '{i:02}.mp4'\n" for i in (2, 37, 80, 98)))
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(preview),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(folder / "sequence-comparison.mp4"),
        ],
        check=True,
    )
    temp = path.with_suffix(".partial.html")
    temp.write_text(
        template.replace(
            "INSERT_ROWS", json.dumps(rows, ensure_ascii=False).replace("</", r"<\/")
        )
    )
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("output/palm15"))
    parser.add_argument("--previous", type=Path, default=Path("output/palm100/run4"))
    parser.add_argument("--ids", type=int, nargs="+")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument(
        "--page",
        action="store_true",
        help="Attach existing clips to the hand review page",
    )
    args = parser.parse_args()
    if args.page:
        make_page(args.folder)
        return
    names = Path("configs/interx_palm100.txt").read_text().splitlines()
    out = args.folder / "full"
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
    torch.set_num_threads(1)
    tasks = [
        (i, names[i], args.folder, args.previous, out)
        for i in (args.ids or range(len(names)))
    ]
    with mp.get_context("fork").Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(render, tasks), 1):
            print(i, row["id"], row["frames"], round(row["seconds"], 2), flush=True)


if __name__ == "__main__":
    main()
