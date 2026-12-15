"""Tests for repeated Inter-X contacts and the actual sparse training poses."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch as mock

import h5py
import numpy as np

from tools.collect_palm_trial import collect
from tools.retry_palm_trial import patch, plans


class RetryTests(unittest.TestCase):
    def test_all_reviews_present(self):
        names = Path("configs/interx_palm100.txt").read_text().splitlines()
        reviewed = {}
        for kind in ["strike", "grip"]:
            reviewed.update(
                json.loads(Path(f"configs/interx_{kind}_review15.json").read_text())
            )
        self.assertEqual(set(names), set(reviewed))
        self.assertEqual(
            sum(not r["certain"] or bool(r.get("extra")) for r in reviewed.values()), 17
        )
        self.assertEqual(sum(len(r.get("events", [])) for r in reviewed.values()), 118)

    def test_repeated(self):
        x = np.zeros((30, 56, 6))
        a = x.copy()
        b = x.copy()
        a[:, 20, 0] = 0.4
        b[:, 20, 0] = -0.3
        intervals = plans({}, {"events": [("LR", 6), ("LR", 13)]}, False)
        y = patch(x, x.copy(), list(zip(intervals, [a, b])))
        np.testing.assert_array_equal(y[5:8], a[5:8])
        np.testing.assert_array_equal(y[12:15], b[12:15])
        np.testing.assert_array_equal(y[:, 55], x[:, 55])
        with self.assertRaises(ValueError):
            patch(x, x.copy(), [(["LR", 5, 8], a), (["LL", 7, 10], b)])

    def test_sparse_target_recheck(self):
        # The second actor's non-contact arm is not supervised. Dropping its
        # transition changes the mesh, so only frame 1 still qualifies.
        from tempfile import TemporaryDirectory

        x = np.zeros((2, 56, 6), dtype=np.float32)
        y = x.copy()
        y[:, 14, 0] = 0.05
        y[:, 21, 0] = 0.25
        y[:, 20, 3] = 0.13
        b = np.zeros((2, 10), dtype=np.float32)
        g = np.array(["male", "female"])
        after = [
            {"ok": True, "t": t, "actors": [{"total_self": 0}] * 2} for t in (0, 1)
        ]
        row = {"name": "test", "events": [{"event": ["RR", 0, 2], "after": after}]}
        with TemporaryDirectory() as tmp, h5py.File(Path(tmp) / "out.h5", "x") as f:
            np.savez(Path(tmp) / "test.npz", original=x, raw=y, betas=b, gender=g)
            with (
                mock("tools.collect_palm_trial.read_train", return_value=(x, b, g)),
                mock("tools.collect_palm_trial.outside_hits", return_value=False),
                mock(
                    "tools.collect_palm_trial.evaluate",
                    return_value=[{"ok": False}, after[1]],
                ),
            ):
                self.assertEqual(collect(row, Path(tmp), f), 1)
            out = f["test"]
            np.testing.assert_array_equal(out["contacts"][:], [[1, 1, 1]])
            np.testing.assert_array_equal(out["target"][0], x[0])
            self.assertTrue(out["mask"][1, 14, 0])
            self.assertEqual(out["target"][1, 14, 0], y[1, 14, 0])
            np.testing.assert_array_equal(out["target"][1, 20, 3:], x[1, 20, 3:])


if __name__ == "__main__":
    unittest.main()
