"""Ground native bodies independently without erasing the source gait."""

import unittest
from unittest.mock import patch

import numpy as np

from optimization.native_floor import airborne, ground, support_curve


class NativeFloorTest(unittest.TestCase):
    @patch("optimization.native_floor.foot_ids", return_value=([0], [1]))
    def test_native_pair(self, _ids):
        raw = np.random.default_rng(2).normal(size=(40, 56, 6)).astype("f")
        source = raw.copy()
        vertices = np.zeros((40, 4, 3))
        vertices[:, :, 1] = [-920, -881, -1063, -1095]
        x, flight, sole = ground(raw, ["male", "female"], vertices, ["They high-five."])
        np.testing.assert_array_equal(raw, source)
        np.testing.assert_array_equal(x[:, :55], raw[:, :55])
        np.testing.assert_array_equal(x[:, 55, [0, 2, 3, 5]], raw[:, 55, [0, 2, 3, 5]])
        shifts = 1000 * (x[:, 55, [1, 4]] - raw[:, 55, [1, 4]]).T
        self.assertFalse(flight.any())
        result = sole + shifts[:, None]
        np.testing.assert_allclose(result.min(1), 1, atol=0.001)
        np.testing.assert_allclose(result.max(1)[:, 0], [40, 33], atol=0.001)

    def test_jump_preserves_height(self):
        height = np.maximum(0.0, 180 - 4 * (np.arange(50) - 25) ** 2)
        feet = np.zeros((2, 50, 3))
        air = airborne(np.array([height, height + 40]), feet, height, False)
        self.assertTrue(air[25])
        self.assertFalse(air[0] or air[-1])
        np.testing.assert_allclose(support_curve(height, air), 1, atol=0.001)
        self.assertFalse(
            airborne(np.array([height, height + 40]), feet, height * 0, False).any()
        )

    def test_support_switch(self):
        t = np.arange(60)
        low = 6 * np.sin(t / 9) + np.where(t % 2, 1, -1)
        delta = support_curve(low, np.zeros_like(t, dtype=bool))
        self.assertLess(np.abs(np.diff(delta, 2)).max(), np.abs(np.diff(low, 2)).max())
        self.assertLess(abs(low + delta).max(), 4)
        with self.assertRaises(ValueError):
            support_curve(low, np.ones_like(t, dtype=bool))
