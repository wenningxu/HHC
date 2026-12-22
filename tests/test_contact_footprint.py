import unittest

import numpy as np

from optimization.contact_footprint import Surface, evidence, opposition
from optimization.grasp_support import support_interval


class FootprintTests(unittest.TestCase):
    def setUp(self):
        self.faces = np.array([[0, 1, 2]], dtype="i")
        self.src = Surface(
            np.arange(5),
            self.faces,
            np.array([True, True, True, False, False]),
            np.array([False, False, False, True, False]),
            np.array([-1, -1, -1, -1, 1]),
            np.ones(5, bool),
        )
        self.tar = Surface(np.arange(3), self.faces, None, None, None, np.ones(3, bool))
        self.q = np.array([[0.0, 0, 0], [40, 0, 0], [0, 40, 0]])
        self.p = np.array(
            [[4.0, 4, 15], [6, 5, 14], [7, 2, 20], [5, 5, 0.5], [6, 4, 1.0]]
        )
        self.n = np.tile([0.0, 0, -1], (5, 1))
        self.area = np.array([2.0, 3.0, 5.0, 1.0, 1.0])

    def measure(self):
        return evidence(
            self.p, self.q, self.src, self.tar, (self.n, self.area), self.faces
        )

    def test_back_and_single_finger_point_do_not_count_as_grip(self):
        r = self.measure()
        self.assertEqual((r["palm_n"], r["fingers"], r["back_n"]), (0, 0, 1))
        self.assertEqual(r["coverage"], 0)
        self.assertEqual(r["palm_mm"], 14)

    def test_opposing_normals_and_weighted_area(self):
        self.p[:3, 2] = 1
        self.n[0] *= -1
        self.assertEqual(self.measure()["coverage"], 80)

    def test_normal_span_needs_more_than_one_region(self):
        n = np.array([[1.0, 0, 0], [-1.0, 0, 0]])
        self.assertEqual(opposition(n, np.array([1, 1])), 0.0)
        self.assertAlmostEqual(opposition(n, np.array([1, 2])), 180.0)

    def test_releasing_then_holding_again(self):
        d = np.r_[np.full(12, 18.0), np.full(17, 180.0), np.full(22, 13.0)]
        windows = support_interval(d, np.zeros(len(d)))
        self.assertEqual(len(windows), 2)
        self.assertLess(windows[0][1], windows[1][0])
        self.assertEqual(support_interval(d, np.full(len(d), 45.0)), [])


if __name__ == "__main__":
    unittest.main()
