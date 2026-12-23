import unittest

import numpy as np

from tools.audit_interx_revision_contacts import matching_category, simultaneous
from tools.audit_interx_root_noise_pairs import measure, compare


class ParserTests(unittest.TestCase):
    def test_distinguish_global_and_inconsistent_role_exchange(self):
        ref = {('a','b'),('c','d')}
        self.assertEqual(matching_category(ref, ref), 'ordered')
        self.assertEqual(matching_category(ref, {('b','a'),('d','c')}), 'global_swap')
        self.assertEqual(matching_category(ref, {('b','a'),('c','d')}), 'only_unordered')
        self.assertEqual(matching_category(ref, {('a','e'),('c','d')}), 'other_part_difference')
        self.assertEqual(matching_category(set(),set()), 'both_empty')
        self.assertEqual(matching_category(set(),ref), 'one_empty')


class ContactTests(unittest.TestCase):
    @staticmethod
    def clip():
        return dict(name='x', frames=4, count=7, near=[5,5], tracks=[
            dict(pair='a', samples=[[0,0,0], [1,5,-5], [2,1,0], [3,-8,3]]),
            dict(pair='b', samples=[[1,-5,6], [2,7,7], [3,3,3]])])

    def test_count_frames_once_and_include_signed_boundary(self):
        result = simultaneous([self.clip()])
        self.assertEqual(result['concurrent_frames'],3)
        self.assertEqual(result['hits'],[1,1])
        self.assertEqual(result['transitions'],dict(lost=1, neither=1, gained=1))
        self.assertEqual(result['by_active_tracks']['2']['within_mm']['10'],[3,3])

    def test_duplicate_or_invalid_data_rejected(self):
        for key, value in [('pair','a'), ('samples',[[1,1,1],[1,0,0]]),
                           ('samples',[[4,1,1]]), ('samples',[[1,np.nan,1]])]:
            sample = self.clip()
            sample['tracks'][1][key] = value
            with self.assertRaises(ValueError):
                simultaneous([sample])
        with self.assertRaises(ValueError):
            simultaneous([self.clip(), self.clip()])


class RepeatTests(unittest.TestCase):
    def test_two_equal_sized_groups_and_common_translation(self):
        data = np.zeros((30, 4, 672), np.float32)
        base = measure(data)
        data[15:, :, -12] = .125
        data[15:, :, -6] = .125
        same = measure(data)
        self.assertEqual(same[:2], (2,210))
        np.testing.assert_array_equal(same[2], 0)
        data[15:, 0, -6] = .375
        split = measure(data)
        self.assertEqual((split[2] == 125).sum(), 225)
        self.assertEqual(compare([base],[split])['unique_change']['up'], 1)

    def test_invalid_repeat_and_nonfinite(self):
        data = np.zeros((30, 4, 672), np.float32)
        with self.assertRaises(ValueError):
            measure(data[:-1])
        data[-1,0,0] = np.nan
        with self.assertRaises(ValueError):
            measure(data)
