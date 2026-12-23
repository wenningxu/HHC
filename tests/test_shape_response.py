import unittest

import numpy as np

from tools.check_interhuman_paired_fid import fid
from tools.queue_interhuman_zero_validation import check_complete
from tools.interx_shape_response import assign, summarize_trace
from tools.prepare_interx_external_shapes import choose_pairs
from tools.score_ssp62_shape_arms import compare, completed, paired_difference


class PanelTests(unittest.TestCase):
    def test_select_distinct_nonzero_pairs(self):
        def pair(a, b):
            return np.array([[a] * 10, [b] * 10], dtype=np.float32)
        source = {'a': pair(0, 1), 'b': pair(2, 2), 'c': pair(3, 4),
                  'd': pair(3, 4), 'e': pair(5, 6)}
        rows = choose_pairs(list(source), source.get, 2, 9)
        self.assertIn('e', [row[0] for row in rows])
        self.assertEqual(len(set(k for _, ids, _ in rows for k in ids)), 4)
        self.assertEqual([row[0] for row in rows],
                         [row[0] for row in choose_pairs(list(source)[::-1], source.get, 2, 9)])
        with self.assertRaises(ValueError):
            choose_pairs(list(source), source.get, 3, 9)

    def test_all_conditions_get_the_same_balanced_assignments(self):
        groups = assign(128, 16, 20261223)
        np.testing.assert_array_equal(np.bincount(groups), np.full(16, 8))
        with self.assertRaises(ValueError):
            assign(129, 16, 20261223)

    def test_minimax_requires_consecutive_frames(self):
        spike = summarize_trace([.1, .01, .1, .01, .1])
        self.assertEqual(spike['min_mm'], 10.)
        self.assertEqual(spike['held_mm'], 100.)
        self.assertEqual(spike['held_20mm'], 0.)
        held = summarize_trace([.08, .02, .01, .02, .1])
        self.assertEqual(held['held_20mm'], 1.)
        self.assertEqual(held['held_10mm'], 0.)
        self.assertEqual(held['near_frame_rate'], .6)
        for bad in ([0., 0.], [0., np.nan, 0.], [0., -1., 0.]):
            with self.assertRaises(ValueError):
                summarize_trace(bad)


class ReceiptTests(unittest.TestCase):
    def test_matched_validation_requires_correct_finish(self):
        record = dict(status='pilot_complete_validation_only', pid=190, step=50000,
                      contract=dict(conditioning_arm='matched', steps=50000), formal_test_requested=False)
        check_complete(record, 190)
        for update in [dict(status='running'), dict(pid=191), dict(step=49000),
                       dict(contract=dict(conditioning_arm='historical', steps=50000)),
                       dict(formal_test_requested=True)]:
            with self.assertRaises(ValueError):
                check_complete({**record, **update}, 190)

    def test_fid_scaling_and_rank_deficient_covariance(self):
        x = np.array([[-1., 0], [0., 0], [1., 0]])
        self.assertAlmostEqual(fid(x, x[::-1]), 0.)
        self.assertAlmostEqual(fid(x, x+[1., 1.]), 72.)
        self.assertAlmostEqual(fid(x, x*2), 36.)
        self.assertAlmostEqual(fid(x, x[:, ::-1]), 72.)
        with self.assertRaises(ValueError):
            fid(x, x[:2])

    def test_requires_exact_exit_for_this_queue(self):
        events = [dict(status=state, pid=123, arm='original')
                  for state in ['waiting_for_gpu', 'training', 'exited']]
        events[-1]['exit_code'] = 0
        self.assertFalse(completed(events[:-1], 123, 'original'))
        self.assertFalse(completed(events, 123, 'random'))
        self.assertTrue(completed(events, 123, 'original'))
        with self.assertRaises(ValueError):
            completed(events, 124, 'original')
        with self.assertRaises(ValueError):
            completed(events + events, 123, 'original')
        events[-1]['exit_code'] = 1
        with self.assertRaises(RuntimeError):
            completed(events, 123, 'original')

    def test_preserve_assignment_and_checkpoint_identity(self):
        groups = np.arange(128) % 16
        diff = paired_difference(groups == 1, np.zeros(128), groups)
        self.assertEqual((diff['positive_pairs'], diff['tied_pairs']), (1, 15))
        self.assertEqual(diff['delta'], 1/16)
        with self.assertRaises(ValueError):
            paired_difference(np.zeros(127), np.zeros(127), groups[:127])

        def report(k, v):
            stats = {name: dict(held_20mm=v, held_mm=20, near_frame_rate=.03)
                     for name in ('native', 'mesh_only', 'redecoded')}
            return dict(mode='generated', clips=128, meta=dict(model_sha256=k, prompts_sha256='same'),
                        summary=stats, rows=[dict(name=str(i), shape_pair=g, scores=stats)
                                             for i, g in enumerate(groups)])

        results = dict(original=report('a', .25), random=report('b', .5), repaired=report('c', .625))
        compared = compare(results)['comparisons']['repaired_minus_random']['redecoded/held_20mm']
        self.assertEqual(compared['delta'], .125)
        results['random']['rows'].reverse()
        with self.assertRaises(ValueError):
            compare(results)
        results['random']['rows'].reverse()
        results['repaired']['meta']['model_sha256'] = 'a'
        with self.assertRaises(ValueError):
            compare(results)


if __name__ == '__main__':
    unittest.main()
