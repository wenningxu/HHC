import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from tools.chi3d_contact_reconstruction import (
    compare, project_low_variance, region_minima, summarize, to_features,
)
from tools.prepare_ssp62_paired_control import paired_counts, pre_fit
from tools.score_chi3d_action_probe import compare_action, select_pairs, unordered_pairs
from tools.chi3d_action_frequency import most_frequent, split_groups
from tools.chi3d_shape_sensitivity import summarize_changes
from tools.audit_interx_shape_overlap import describe


class ContactTests(unittest.TestCase):
    def test_direction_boundary_and_multiple_memberships(self):
        vertices = [np.array([[0., 0, 0], [1., 1, 1]]), np.array([[1., 2, 1], [.02, 0, 0]])]
        regions = np.array([[1, 2], [3, -1]])
        d = region_minima(vertices, regions, .05)
        self.assertEqual(np.argwhere(d <= .02).tolist(), [[1, 2], [3, 2]])
        gt = np.zeros((75, 75), bool)
        gt[1, 2] = gt[2, 1] = True
        self.assertEqual(compare(d, gt, 20), [1, 2, 2])
        self.assertEqual(compare(d, gt, 10), [0, 0, 2])

    def test_pooled_counts_differ_from_macro(self):
        rows = [{'m': {'20': x}} for x in ([0, 0, 1], [3, 3, 3])]
        metrics = summarize(rows, 'm', 20)
        self.assertEqual(metrics['mean_sequence_f1'], .5)
        self.assertAlmostEqual(metrics['f1'], 6/7)
        self.assertEqual(metrics['recall'], .75)

    def test_normalization_keeps_both_root_trajectories(self):
        raw = np.zeros((2, 56, 6), np.float32)
        raw[:, 55] = [[1, 2, 3, 4, 5, 6], [1, 3, 2, 6, 7, 8]]
        x = to_features(raw).view(2, 56, 12)
        self.assertEqual(x[0, 55, 6:9].tolist(), [3, 3, 3])
        self.assertEqual(x[1, 55, :3].tolist(), [0, 1, -1])
        self.assertEqual(x[1, 55, 6:9].tolist(), [5, 5, 5])

    def test_joint_projection_preserves_other_channels(self):
        x = torch.ones(2, 10, 672)
        std = torch.ones(672)
        std[120] = 1e-5
        result = project_low_variance(x, std)
        self.assertEqual(int((result == 0).sum()), 2*10*12)
        self.assertTrue((result[..., 120:132] == 0).all())
        self.assertTrue((x == 1).all())
        std[-1] = 1e-6
        with self.assertRaises(ValueError):
            project_low_variance(x, std)


class ActionTests(unittest.TestCase):
    def test_label_counts_are_per_sequence_with_deterministic_ties(self):
        a, b, c = (1, 2), (3, 4), (5, 6)
        self.assertEqual(most_frequent([[c, c, c], [a, b], [b]], 2), {a, b})

    def test_group_holdout_rejects_leakage(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'heldout_g2'
            directory.mkdir()
            ids = ['G2_A', 'G3_A', 'G4_A']
            for split, key in zip(('test', 'train', 'validation'), ids):
                (directory / f'{split}.txt').write_text(key)
            self.assertEqual(split_groups(Path(tmp), 'G2', ids), ({'G3_A'}, {'G2_A'}))
            (directory / 'train.txt').write_text('G3_A G2_A')
            with self.assertRaises(ValueError):
                split_groups(Path(tmp), 'G2', ids)

    def test_empty_contacts_do_not_inflate_retention(self):
        empty = dict(neutral=0, retained=0, reshaped=0)
        self.assertIsNone(summarize_changes([empty])['jaccard'])
        result = summarize_changes([empty, dict(neutral=3, retained=2, reshaped=4)])
        self.assertAlmostEqual(result['retention'], 2/3)
        self.assertAlmostEqual(result['jaccard'], 2/5)
        self.assertEqual(result['empty_both'], 1)

    def test_unordered_counts_and_temporal_ranking(self):
        d = np.full((3, 75, 75), np.inf)
        d[0, 2, 1] = d[1, 1, 2] = .02
        d[0, 3, 4] = d[0, 4, 3] = .001
        d[0, 7, 7] = .0201
        self.assertEqual(select_pairs(d), [(1, 2), (3, 4)])
        self.assertEqual(select_pairs(d, k=1), [(1, 2)])
        self.assertEqual(unordered_pairs([(2, 1), (1, 2)]), {(1, 2)})

    def test_every_same_class_example_is_included(self):
        refs = [{(1, 2)}, {(3, 4), (5, 6)}]
        row = compare_action({(1, 2)}, refs)
        self.assertEqual((row['mean_recall'], row['mean_f1'], row['any_hit']), (.5, .5, .5))
        self.assertEqual(compare_action(set(), refs)['mean_f1'], 0)


class PairTests(unittest.TestCase):
    def test_shapes_and_ordered_pairs_are_distinct(self):
        result = describe([('b', 'a'), ('a', 'c'), ('c', 'd')], [('a', 'b')])
        self.assertEqual(result['ordered_pairs_seen'], 0)
        self.assertEqual([result[k] for k in ('both_seen', 'one_seen', 'neither_seen')], [1, 1, 1])

    def test_ground_reference(self):
        raw = np.random.default_rng(7).standard_normal((6, 56, 6)).astype(np.float32)
        backup = raw.copy()
        people, origin = pre_fit(raw, [-.9, -.7])
        for i, person in enumerate(people):
            np.testing.assert_array_equal(person['poses'], raw[:, :55, i*3:i*3+3])
            expected = raw[:, 55, i*3:i*3+3] + [0, [.9, .7][i], 0]
            np.testing.assert_allclose(person['trans'] + origin, expected, atol=3e-7)
        np.testing.assert_array_equal(people[0]['trans'][0], 0)
        np.testing.assert_array_equal(raw, backup)

    def test_mismatch_rejected(self):
        record = dict(source_name='a', augmented_name='b', motion_frames=100, betas=[1],
                      genders=[0], contact_file_sha256='a', text_file_sha256='t', motion_sha256='v')
        a = dict(counts={}, original={}, splits={k: dict(sha256='s') for k in ['train', 'val', 'all']},
                 asset_records=[record])
        b = dict(a, asset_records=[dict(record, motion_sha256='w')])
        self.assertEqual(paired_counts(a, b)['identical_augmented_motions'], 0)
        b['asset_records'][0]['betas'] = [2]
        with self.assertRaises(ValueError):
            paired_counts(a, b)


if __name__ == '__main__':
    unittest.main()
