"""Contact timing comes from both captions and the original trajectories."""

import unittest

import numpy as np

from optimization.contact_phase import features, meaning, phase


class PhaseTest(unittest.TestCase):
    def test_handshake_and_followup(self):
        self.assertEqual(
            meaning(["They shake hands.", "A handshake.", "They high-five."])["kind"],
            "grip",
        )
        self.assertEqual(
            meaning(["They high-five and shake hands."] * 3)["kind"], "sequence"
        )
        self.assertEqual(
            meaning(["A fist bump", "A high five", "Both clap"])["kind"], "uncertain"
        )
        self.assertEqual(meaning(["People stand still."] * 3)["kind"], "uncertain")
        self.assertEqual(
            meaning(["Both high-five three times.", "They clap.", "Three high fives."])[
                "kind"
            ],
            "highfive",
        )

    @staticmethod
    def trace(n):
        t = np.arange(n + 24)
        offset = np.clip(np.maximum(12 - t, t - (11 + n)), 0, None) * 68 + 65
        p = np.zeros((2, len(t), 3))
        p[1, :, 0] = offset
        p[:, :, 1] = t[None] * 32
        normals = np.zeros_like(p)
        normals[0, :, 0] = 1
        normals[1, :, 0] = -1
        return features(p, normals, p)

    def test_moving_hold_can_be_much_longer_than_impact(self):
        for n in (11, 19, 42):
            trace = self.trace(n)
            a, b, stop = phase(trace, 13, 0, len(trace))
            self.assertLessEqual(abs(a - 12), 1)
            self.assertLessEqual(abs(b - (12 + n)), 1)
            self.assertIsNotNone(stop)
            self.assertGreater(trace[stop, 4], 25)
            self.assertLess(trace[stop, 1], 23)

    def test_simple_hit_and_idle_are_different(self):
        trace = self.trace(1)
        l, h, stop = phase(trace, 12, 0, len(trace))
        self.assertIsNone(stop)
        self.assertEqual((l, h), (12, 13))
        idle = np.tile([50.0, 0.0, 20.0, 60.0, 0.0], (24, 1))
        self.assertIsNone(phase(idle, 12, 0, 24))
        self.assertIsNone(phase(self.trace(18) + [450, 0, 0, 0, 0], 12, 0, 42))

    def test_two_encounters_not_merged(self):
        trace = np.vstack([self.trace(13), self.trace(17)])
        first = phase(trace, 13, 0, 37)
        second = phase(trace, 50, 37, len(trace))
        self.assertLess(first[1], second[0])
        self.assertGreater(second[1] - second[0], first[1] - first[0])

    def test_late_bad_wrist_does_not_cut_off_stable_pair(self):
        trace = self.trace(17)
        trace[14:28, 2] = 107
        trace[14:28, 3] = 117
        result = phase(trace, 12, 0, len(trace))
        self.assertGreaterEqual(result[1], 28)


if __name__ == "__main__":
    unittest.main()
