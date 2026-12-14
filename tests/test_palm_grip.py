"""Integration tests for the reviewed SSP62 clips. Run in the Inter-X workspace."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from optimization.palm_grip import refine, skeleton
from tools.interx_mesh_contact import DONOR, read_train
from tools.refine_interx_palm_grip import CLIPS, audit


class PalmGripTests(unittest.TestCase):
    def test_reviewed_clips(self):
        for clip, grip in CLIPS.items():
            with self.subTest(clip=clip):
                raw, betas, genders = read_train(clip + "__shapeaug_s00000123", DONOR)
                edited, hands = refine(raw, betas, genders, grip)
                mask, stats = audit(raw, edited, hands, grip)
                for actor in range(2):
                    sl = slice(actor * 3, actor * 3 + 3)
                    old = skeleton(raw[:, :, sl], betas[actor], genders[actor])[0]
                    new = skeleton(edited[:, :, sl], betas[actor], genders[actor])[0]
                    np.testing.assert_allclose(old[:, 17], new[:, 17], atol=0.001)
                    for a, b in ((17, 19), (19, 21)):
                        np.testing.assert_allclose(
                            np.linalg.norm(old[:, a] - old[:, b], axis=-1),
                            np.linalg.norm(new[:, a] - new[:, b], axis=-1),
                            atol=0.002,
                        )
                self.assertFalse(mask[:, [0, 16, 18, 20, 25, 39]].any())
                for row in stats["after"]:
                    for a in row:
                        self.assertEqual(a["hand_self"], 0)
                        self.assertLess(a["peak_mm"], 2.2)
                        if grip:
                            self.assertLess(max(map(abs, a["distal_min_mm"])), 3)
                            self.assertLess(abs(a["distal_min_mm"][3]), 1.8)
                        else:
                            self.assertGreaterEqual(a["palm_points"], 24)
                if grip:
                    self.assertGreaterEqual(len(stats["kept"]), 140)
                    # Both ring fingers flex around the clasp, in the same
                    # direction as the adjacent middle and little fingers.
                    for actor in range(2):
                        angles = edited[110, [44, 47, 50], actor * 3 : actor * 3 + 3]
                        self.assertTrue(
                            (
                                Rotation.from_rotvec(angles).as_rotvec()[:, 2] > 0.65
                            ).all()
                        )
                else:
                    self.assertEqual(stats["kept"], [21, 22, 23])
                    np.testing.assert_array_equal(raw[36:], edited[36:])
                    np.testing.assert_array_equal(raw[:11], edited[:11])


if __name__ == "__main__":
    unittest.main()
