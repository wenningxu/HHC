"""Frame-exact source clips for the reviewed SSP62 training set."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from tools.interx_mesh_contact import BASE, DONOR, read_train


@lru_cache(None)
def crops():
    manifest = json.loads((DONOR / "materialization_manifest.json").read_text())
    plan = (
        Path("configs/interx_shape_augmentation") / Path(manifest["plan"]).parent.name
    )
    with (plan / "augmentation_records.jsonl").open() as lines:
        return {r["augmented_name"]: r for r in map(json.loads, lines)}


def source_clip(name, length):
    rec = crops()[name]
    source = name.split("__")[0]
    x, b, g = read_train(source, BASE)
    lo, hi = rec["crop_start"], rec["crop_stop"]
    if (
        rec["source_name"] != source
        or len(x) != rec["source_frames"]
        or not 0 <= lo < hi <= len(x)
        or hi - lo != length
        or not np.allclose(b, rec["source_betas"])
        or list(g) != rec["source_genders"]
    ):
        raise ValueError(f"source mismatch for {name}")
    return (x[lo:hi], b, g), lo
