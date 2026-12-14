import unittest

import numpy as np
import torch
from igl.copyleft import cgal

from optimization.contact_projection import approved, clean, equations
from optimization.mesh_contact import signed_mm, validate
from tools.train_interx_contact_decoder import hand_positions


class TestContact(unittest.TestCase):
    def test_bad_plan(self):
        event = {
            "hands": "LR",
            "start": 0,
            "stop": 2,
            "targets": [["index", "palm"]],
            "reason": "geometry",
        }
        validate([event, dict(event, hands="RL")], 2)
        for bad in (
            dict(event, start=-1),
            dict(event, stop=3),
            dict(event, hands="XX"),
            dict(event, targets=[["index", "elbow"]]),
        ):
            with self.assertRaises(ValueError):
                validate([bad], 2)
        with self.assertRaises(ValueError):
            validate([event, dict(event, hands="LL")], 2)

    def test_contact_clearance(self):
        p = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
        tri = np.array([[0, 1, 2]])
        d, _ = signed_mm(np.array([[1.0, 1.0, 0.002], [1.0, 1.0, -0.003]]), p, tri)
        np.testing.assert_allclose(d, [2.0, -3.0])
        # A crossing triangle whose three vertices are all off the other surface.
        q = np.array([[1.0, 1.0, -1.0], [1.0, 1.0, 1.0], [2.0, 1.0, 1.0]])
        self.assertEqual(
            len(cgal.intersect_other(p, tri, q, tri, detect_only=True)[0]), 1
        )

    def test_relative_jacobian(self):
        p = np.array([[1.0, 1.0, 0.1]])
        q = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
        jp, jq = np.zeros((1, 3, 51)), np.zeros((3, 3, 51))
        jp[:, 2, 0] = jq[:, 2, 0] = 1
        d, (jac, rhs) = equations(
            (p, jp), (q, jq), np.array([[0, 1, 2]]), np.array([0]), 0.8, True, False
        )
        np.testing.assert_allclose(d, [0.1])
        np.testing.assert_allclose(jac[:, [0, 51]], [[1, -1]])
        np.testing.assert_allclose(rhs, [0.7])

    def test_gate(self):
        f = {"peak_mm": 0.0, "self_pairs": [0, 0], "crossings": 0, "gap_mm": [1.0, 2.0]}
        self.assertTrue(clean(f))
        self.assertFalse(approved([]))
        for k, v in [
            ("peak_mm", 0.1),
            ("self_pairs", [0, 1]),
            ("crossings", 1),
            ("gap_mm", [1.0, 6.0]),
        ]:
            self.assertFalse(clean({**f, k: v}))
        row = {"after": {"frames": [f]}, "full_hand_body_hits": 1}
        self.assertFalse(approved([row]))
        self.assertTrue(approved([dict(row, full_hand_body_hits=0)]))

    def test_decoder_fk(self):
        from pathlib import Path

        from smplx.lbs import batch_rigid_transform, batch_rodrigues

        if not Path("body_models/smplx/SMPLX_MALE.npz").is_file():
            self.skipTest("SMPL-X assets unavailable")
        from optimization.mesh_contact import Hand

        torch.manual_seed(10)
        rot = batch_rodrigues(torch.randn(110, 3) * 0.3).reshape(2, 55, 3, 3)
        for s, side in enumerate("LR"):
            hand = Hand("male", np.zeros(10), side)
            truth, _ = batch_rigid_transform(
                rot, hand.rest.expand(2, -1, -1), hand.parents
            )
            compact = torch.cat([rot[:, :22], rot[:, 25:]], 1)
            pred = hand_positions(
                compact, torch.zeros(2, 3), hand.rest, hand.parents.tolist(), s
            )
            torch.testing.assert_close(pred, truth[:, hand.joints])


if __name__ == "__main__":
    unittest.main()
