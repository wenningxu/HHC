import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from optimization.intent_analysis import analyze, assignments
from optimization.intent_geometry import interval, local_patch, locate


class IntentTest(unittest.TestCase):
    def setUp(self):
        self.positions = np.zeros((2, 42, 55, 3))
        self.rotations = np.tile(np.eye(3), (2, 42, 55, 1, 1))
        self.parents = np.arange(55) - 1
        self.parents[[20, 21, 7, 8]] = [18, 19, 4, 5]
        self.parents[0] = -1
        self.positions[0, :, 21, 0] = np.arange(42) * 22
        self.positions[1, :, 21, 0] = np.arange(42) * 22 + 53

    def analyze(self, tags, candidate=None):
        return analyze(
            (self.positions, self.rotations),
            self.parents,
            [21, 21],
            tags,
            (14, 23),
            candidate,
        )

    def test_priorities_shift_between_different_intents_on_identical_motion(self):
        wrist = self.analyze([["pose", "swing"], ["pose"]])
        jump = self.analyze([["height", "balance"], ["turn"]])
        self.assertEqual(wrist[0]["joint"], 21)
        self.assertNotIn(7, [x["joint"] for x in wrist])
        self.assertTrue({0, 7, 8, 9, 15}.issubset({x["joint"] for x in jump}))
        self.assertAlmostEqual(sum(x["weight"] for x in jump), 1)
        self.assertTrue(all(x["weight"] > 0 for x in jump))

    def test_hold_uses_relative_motion(self):
        row = self.analyze([["hold"], ["hold"]])[0]["original"]
        self.assertAlmostEqual(row["relative_rms_mm"], 0)
        self.assertEqual(row["shared_travel_mm"], 176)

    def test_deviation_and_weights_independent_of_candidate(self):
        p = self.positions.copy()
        p[0, :, 21] = np.column_stack((np.zeros(42), np.arange(42) * 22, np.zeros(42)))
        a = self.rotations.copy()
        a[0, :, 21] = Rotation.from_euler("x", 35, degrees=True).as_matrix()
        tags = [["swing", "pose"], ["hold"]]
        base = self.analyze(tags)
        changed = self.analyze(tags, (p, a))
        self.assertEqual([x["weight"] for x in base], [x["weight"] for x in changed])
        self.assertAlmostEqual(changed[0]["center_rotation_deg"], 35)
        self.assertAlmostEqual(changed[0]["in_deg"], 90)
        self.assertAlmostEqual(changed[0]["out_deg"], 90)

    def test_knee_and_invalid_prior(self):
        self.assertIn(4, assignments(7, ["swing", "bend"], self.parents))
        with self.assertRaises(ValueError):
            assignments(7, ["grip"], self.parents)
        with self.assertRaises(ValueError):
            assignments(7, ["made-up"], self.parents)

    def test_middle_of_plateau(self):
        l, h, k = interval(np.r_[np.ones(20) * 240, np.ones(15) * 5, np.ones(20) * 240])
        self.assertTrue(20 <= l <= k < h <= 35)
        self.assertGreaterEqual(h - l, 10)

    @patch("optimization.intent_geometry.region", return_value=np.arange(6))
    def test_project_to_surface(self, region):
        pts = np.array(
            [[0, 0, 0], [10, 0, 0], [0, 10, 0], [1, 1, 0], [2, 1, 0], [1, 2, 0]], float
        )
        v = np.stack([pts, pts + [0, 0, 4]])
        patch_info = local_patch(v, np.array([[0, 1, 2]]), ["a", "b"])
        self.assertAlmostEqual(patch_info["gap_mm"], 4)
        self.assertAlmostEqual(sum(patch_info["barycentric"]), 1)

    def test_role_reversal_without_timing_or_side_labels(self):
        xyz = np.zeros((14, 2, 18, 3))
        for actor in (0, 1):
            xyz[:, actor, :, 0] = np.tile([0, 10, 0, 1, 2, 1], 3)
            xyz[:, actor, :, 1] = np.tile([0, 0, 10, 1, 1, 2], 3)
        xyz[:, 0, :, 2] = np.repeat([0, 200, 400], 6)
        xyz[:, 1, :, 2] = np.repeat([405, 600, 800], 6)
        idx = {
            "left hand (palm)": np.arange(6),
            "right hand (palm)": np.arange(6, 12),
            "head": np.arange(12, 18),
        }
        with patch("optimization.intent_geometry.region", side_effect=idx.get):
            result = locate(
                xyz,
                np.array([[0, 1, 2], [6, 7, 8], [12, 13, 14]]),
                ["hand", "head"],
                [["swing"], ["respond"]],
            )
        self.assertTrue(result["swapped"])
        self.assertEqual(result["keys"], [15, 20])


if __name__ == "__main__":
    unittest.main()
