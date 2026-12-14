"""Regression checks for selection, mask edges and real cross-hand IK."""

import unittest

import numpy as np

from optimization.palm_events import detect, drive, select_events
from tools.interx_mesh_contact import DONOR, read_train
from tools.trial_interx_palm import evaluate


class TrialTests(unittest.TestCase):
    def test_no_event(self):
        self.assertEqual(select_events([], np.zeros(8, dtype=bool), False), [])
        self.assertEqual(
            select_events([(0, "RR", 4, 400, 300, 100)], np.ones(8, dtype=bool), False),
            [],
        )

    def test_disjoint(self):
        options = [
            (2, "LR", 5, 92, 42, 130),
            (5, "RR", 5, 121, 43, 120),
            (10, "RL", 6, 105, 51, 140),
        ]
        self.assertEqual(
            select_events(options, np.ones(18, dtype=bool), False),
            [("LR", 4, 7), ("RL", 5, 8)],
        )

    def test_longest_run(self):
        mask = np.r_[np.ones(5), np.zeros(3), np.ones(19)].astype(bool)
        self.assertEqual(
            select_events([(2, "LL", 3, 90, 40, 115)], mask, True), [("LL", 8, 27)]
        )

    def test_cross_hand(self):
        name = "G018T003A016R009__shapeaug_s00000123"
        x, b, g = read_train(name, DONOR)
        mask = np.load(DONOR / "contact" / f"{name}.npy").astype(bool)
        options, j, a = detect(x, b, g, mask, False)
        event = select_events(options, mask, False)[0]
        self.assertEqual(event[0], "LR")
        y, hands = drive(x, b, g, j, a, event, False)
        keep = np.ones(x.shape, bool)
        for i, h in enumerate(hands):
            keep[
                event[1] - 7 : event[2] + 7,
                [16 + h.side, 18 + h.side, *h.joints],
                i * 3 : i * 3 + 3,
            ] = False
        np.testing.assert_array_equal(x[keep], y[keep])
        self.assertTrue(all(r["ok"] for r in evaluate(y, hands, *event[1:], False)))


if __name__ == "__main__":
    unittest.main()
