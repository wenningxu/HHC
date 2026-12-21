import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from optimization import multicontact as mc


class NativeContactTests(unittest.TestCase):
    def test_hold_and_short_dropout(self):
        gap = np.r_[np.full(9, 160.0), np.full(32, 16.0), np.full(10, 150.0)]
        gap[24:26] = 53
        # Allow one sample of edge contraction from the Gaussian prefilter.
        ((lo, hi),) = mc.spans(gap, False)
        self.assertIn(lo, (9, 10))
        self.assertIn(hi, (40, 41))

    def test_repeated_impact_and_release(self):
        gap = 115 - 103 * np.exp(
            -(((np.arange(80)[:, None] - [12, 32, 52]) / 2.0) ** 2)
        ).sum(1)
        groups = mc.spans(gap, True)
        self.assertEqual(len(groups), 3)
        for (lo, hi), k in zip(groups, [12, 32, 52]):
            self.assertTrue(lo <= k < hi and hi - lo < 8)
        self.assertFalse(mc.spans(np.full(100, 296.0), True))

    def test_concurrent_and_sequential_events(self):
        r = {"tracks": [{"spans": [[1, 4], [8, 9]]}, {"spans": [[2, 5]]}]}
        self.assertEqual([t for t, _ in mc.contacts(r)], [1, 2, 3, 8, 2, 3, 4])

    def test_same_anatomy_different_roles(self):
        r = {"pair": "RR", "d": [30.0]}
        a = dict(mc.chains(r, "1"))
        b = dict(mc.chains(r, "2"))
        self.assertGreater(a[0, 21], a[1, 21])
        self.assertEqual(a[1, 21], b[0, 21])
        self.assertEqual(dict(mc.chains({"pair": "Du"}, "1")), {})

    def test_open_patch_does_not_invert_gap(self):
        # The back of a thin slab is outside the front patch, even though
        # the probe is on the negative side of its oriented plane.
        face = np.array([[0, 1, 2]], dtype="i")
        slab = np.array(
            [[0, 0, 0], [20, 0, 0], [0, 20, 0], [0, 0, -5], [0, 20, -5], [20, 0, -5]],
            float,
        )
        probe = slab.copy()
        probe[:3] = [[2, 2, -35], [3, 2, -35], [2, 3, -35]]
        probe[3:] = probe[:3]
        full = SimpleNamespace(faces=np.array([[0, 1, 2], [3, 4, 5]], dtype="i"))
        with (
            patch.object(mc, "patch", return_value=(np.arange(3), face)),
            patch.object(mc, "model", return_value=full),
        ):
            gap = mc.closest(np.array([probe, slab]), ("probe", "front"))[0]
            self.assertAlmostEqual(gap, 35.0)
            probe[:3, 2] = -1
            self.assertAlmostEqual(
                mc.closest(np.array([probe, slab]), ("probe", "front"))[0], -1.0
            )

    def test_smooth_transition(self):
        goal = np.zeros((64, 1, 3))
        goal[28:37] = 1.0
        out = mc.filter_delta(goal, goal[:, :, 0] * 30)
        self.assertGreater(out[27, 0, 0], 0.4)
        x = np.zeros((len(out), 56, 6))
        y = x.copy()
        y[:, 20, :3] = out[:, 0]
        z = mc.taper(x, y, {"contacts": "LR", "tracks": [{"spans": [[28, 37]]}]})
        np.testing.assert_array_equal(z[[0, -1]], x[[0, -1]])
        np.testing.assert_array_equal(z[28:37], y[28:37])
        self.assertLess(np.abs(np.diff(z[:, 20, 0], n=2)).max(), 0.2)
        self.assertLess(np.max(abs(np.diff(out, n=2, axis=0))), 0.2)


if __name__ == "__main__":
    unittest.main()
