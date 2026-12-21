"""Invariants for repairing a full-length native motion."""

import json
import unittest

import numpy as np

from optimization.native_strike import blend, interpolate, smooth_track
from tools.repair_native_strikes import PLAN


class NativeStrikeTests(unittest.TestCase):
    def test_native_timeline(self):
        data = json.loads(PLAN.read_text())
        self.assertEqual(len(data), 70)
        self.assertEqual(sum(len(v["events"]) for v in data.values()), 118)
        for name, v in data.items():
            self.assertRegex(name, r"^G\d{3}T\d{3}A016R\d{3}$")
            self.assertTrue(
                all(
                    pair in ("LR", "RL", "LL", "RR") and k > 0
                    for pair, k in v["events"]
                )
            )
        self.assertEqual(data["G053T003A016R007"]["events"], [["RR", 85]])

    def test_contact_lock_and_motion_outside(self):
        x = np.arange(21)[:, None] * np.array([[2.0, -1.0, 0.0]])
        fixed = np.arange(21) == 10
        movable = abs(np.arange(21) - 10) < 8
        y = x.copy()
        y[fixed] += 10
        z = smooth_track(x, y, fixed, movable)
        np.testing.assert_array_equal(z[fixed | ~movable], y[fixed | ~movable])
        self.assertLess(
            np.linalg.norm(np.diff(z, n=2, axis=0)),
            np.linalg.norm(np.diff(y, n=2, axis=0)),
        )

    def test_keep_opposite_arm_root_and_non_target_fingers(self):
        x = np.random.default_rng(2).normal(0, 0.1, (25, 56, 6))
        p = x[12] + 0.08
        y = blend(x, [("LR", 12, p)], 5)
        mask = np.zeros_like(x, dtype=bool)
        mask[8:17, [16, 18, 20, *range(25, 40)], :3] = True
        mask[8:17, [17, 19, 21, *range(40, 55)], 3:] = True
        np.testing.assert_array_equal(y[~mask], x[~mask])
        np.testing.assert_array_equal(y[12][mask[12]], p[mask[12]])
        with self.assertRaises(ValueError):
            blend(x, [("LR", 12, p), ("LL", 12, p)])

    def test_interpolation_uses_short_arc_and_linear_translation(self):
        x = np.zeros((2, 56, 6))
        x[:, 21, 1] = np.deg2rad([179, -179])
        x[1, 55] = 2.0
        y = interpolate(x)
        self.assertEqual(len(y), 5)
        np.testing.assert_array_equal(y[::4], x)
        np.testing.assert_allclose(y[2, 55], 1.0)
        self.assertAlmostEqual(abs(y[2, 21, 1]), np.pi)
