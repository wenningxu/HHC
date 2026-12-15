"""Original performance must constrain the strike, including off-contact motion."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation as R

from optimization.strike_intent import (
    compose,
    contact_frame,
    errors,
    faithful,
    strike_window,
)
from tools.strike_source import source_clip


class StrikeIntentTest(unittest.TestCase):
    def test_two_distinct_finger_directions_rotate_with_scene(self):
        # Right hand extending sideways and a left hand pointing up.
        wrists = np.array(
            [
                np.eye(3),
                R.from_euler("x", 180, degrees=True).as_matrix()
                @ R.from_euler("y", 90, degrees=True).as_matrix(),
            ]
        )
        base, pos, turns = contact_frame(wrists, [1, 0])
        fingers = wrists[:, :, 0] * np.array([[-1], [1]])
        np.testing.assert_allclose((base @ turns)[:, :, 1], fingers, atol=1e-7)
        np.testing.assert_allclose(
            pos[:, 1:] + 61 * (fingers @ base)[:, 1:],
            np.tile((61 * (fingers @ base)[:, 1:]).mean(0), (2, 1)),
            atol=1e-7,
        )
        spin = R.from_rotvec([0.6, 0.3, -0.8]).as_matrix()
        b, p, t = contact_frame(spin @ wrists, [1, 0])
        np.testing.assert_allclose(b, spin @ base, atol=1e-7)
        np.testing.assert_allclose(p, pos, atol=1e-7)
        np.testing.assert_allclose(t, turns, atol=1e-7)
        with self.assertRaises(ValueError):
            contact_frame(np.stack([np.eye(3)] * 2), [1, 1])

    def test_timing_uses_original_wrist_and_correct_hand(self):
        j = np.zeros((2, 12, 22, 3))
        plan = ["LR", 4, 7]
        j[0, 4, 21, 0] = 150
        self.assertEqual(strike_window(j, plan), plan)
        j[1, 6, 21, 0] = 132
        self.assertEqual(strike_window(j, plan), ["LR", 5, 6])
        with self.assertRaises(ValueError):
            strike_window(j, ["LR", -1, 2])

    def test_local_delta_keeps_underlying_swing_and_release(self):
        x = np.zeros((18, 56, 6))
        x[:, 21, 2] = np.arange(len(x)) * 0.1
        p = x[8].copy()
        p[21, 2] += 0.12
        out = compose(x, [("RR", 8, p)], {("RR", 8): (6, 1.5)})
        np.testing.assert_array_equal(out[8], p)
        self.assertAlmostEqual(out[5, 21, 2], 0.5 + 0.06)
        np.testing.assert_array_equal(out[:3], x[:3])
        np.testing.assert_array_equal(out[10:], x[10:])
        np.testing.assert_array_equal(out[:, :, 3:], x[:, :, 3:])
        np.testing.assert_array_equal(out[:, 55], x[:, 55])
        with self.assertRaises(ValueError):
            compose(
                x, [("RR", 8, p), ("RL", 8, p)], {("RR", 8): (6, 6), ("RL", 8): (6, 6)}
            )

    def test_rejects_frontal_substitution_and_early_pull(self):
        j = np.zeros((2, 15, 22, 3))
        j[0, :, 21, 0] = np.arange(15) * 20
        a = np.tile(np.eye(3), (2, 15, 22, 1, 1))
        src = (j, a)

        def ok(y, b):
            return faithful(errors(src, src, (y, b), ["RR", 7, 8]))

        self.assertTrue(ok(*src))
        b = a.copy()
        b[0, 7, 21] = R.from_euler("z", 85, degrees=True).as_matrix()
        self.assertFalse(ok(j, b))
        y = j.copy()
        y[0, 2, 21, 2] += 100
        self.assertFalse(ok(y, a))
        y = j.copy()
        y[1, 1, 21, 0] += 320
        self.assertFalse(ok(y, a))

    def test_original_uses_recorded_crop_and_betas(self):
        name = "A__shapeaug"
        x = np.arange(30)
        b = np.zeros((2, 10))
        g = np.array(["female", "male"])
        rec = dict(
            source_name="A",
            source_frames=30,
            source_betas=b.tolist(),
            source_genders=g.tolist(),
            crop_start=6,
            crop_stop=10,
        )
        with (
            patch("tools.strike_source.crops", return_value={name: rec}),
            patch("tools.strike_source.read_train", return_value=(x, b, g)),
        ):
            data, start = source_clip(name, 4)
            self.assertEqual(start, 6)
            np.testing.assert_array_equal(data[0], x[6:10])
            with self.assertRaises(ValueError):
                source_clip(name, 5)
