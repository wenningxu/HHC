"""Produce joint/mesh evidence and apply a reviewed plan to an Inter-X train motion."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from optimization.mesh_contact import PARTS, evidence

DONOR = Path("dataset/interx_shape_ssp62_physical_full6238_reviewfiltered_20260930")
BASE = Path("dataset/interx")


def read_train(name, root):
    source = name.split("__")[0]
    if source not in (BASE / "splits/train.txt").read_text().splitlines():
        raise ValueError("not in train")
    if name not in (root / "splits/train.txt").read_text().splitlines():
        raise ValueError("missing from source split")
    with (
        h5py.File(root / "motions/train.h5") as h,
        np.load(root / "betas" / f"{name}.npz") as f,
    ):
        return h[name][:].astype("f"), f["betas"].reshape(2, 10), f["gender"].reshape(2)


def load_plans(paths):
    result = {}
    for path in paths:
        records = json.loads(path.read_text())
        if result.keys() & records.keys():
            raise ValueError("duplicate review")
        result.update(records)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inspect", "solve"])
    parser.add_argument("out", type=Path)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--plan", type=Path, action="append", default=[])
    parser.add_argument("--root", type=Path, default=DONOR)
    parser.add_argument(
        "--input", type=Path, help="Single raw,betas,gender NPZ, keyed by file stem"
    )
    args = parser.parse_args()
    plans = load_plans(args.plan)
    names = [args.input.stem] if args.input else (args.names or list(plans))
    if not names:
        parser.error("give sample names, a plan or an input NPZ")
    args.out.mkdir(exist_ok=True, parents=True)
    for name in names:
        if Path(name).name != name:
            raise ValueError(name)
        if args.input and (args.out / f"{name}.npz").resolve() == args.input.resolve():
            parser.error("output would overwrite input")
        if args.input:
            with np.load(args.input) as src:
                data = (
                    src["raw"].astype("f"),
                    src["betas"].reshape(2, 10),
                    src["gender"].reshape(2).astype(str),
                )
        else:
            data = read_train(name, args.root)
        raw, betas, genders = data
        if args.action == "inspect":
            packet = {"name": name, "parts": PARTS, "pairs": evidence(*data)}
        else:
            from optimization.contact_projection import approved, refine

            candidate, rows = refine(*data, plans[name])
            ok = approved(rows)
            packet = {"name": name, "events": rows, "release": ok}
            if rows:
                np.save(args.out / f"{name}.candidate.npy", candidate)
            np.savez_compressed(
                args.out / f"{name}.npz",
                raw=candidate if ok else raw,
                betas=betas,
                gender=genders,
            )
        (args.out / f"{name}.json").write_text(json.dumps(packet, ensure_ascii=False))
        print(name, len(raw), packet.get("release", "inspected"), flush=True)


if __name__ == "__main__":
    main()
