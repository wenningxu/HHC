import unittest
from pathlib import Path

import numpy as np

from tools.audit_interhuman_50k_requests import check_shared
from tools.export_interhuman_50k_comparison import METHODS, public_identity
from tools.select_interhuman_50k import PINS, VAL_REQUEST_SHA, check_metadata, verify_scores, winner
from tools.summarize_interhuman_50k import aggregate, summarize


class TestSelection(unittest.TestCase):
    def test_only_common_fid_selects_and_historical_wins_exact_tie(self):
        scores = dict(matched=dict(common_fid=9, native_fid=12),
                      historical=dict(common_fid=10, native_fid=1))
        self.assertEqual(winner(scores), 'matched')
        scores['matched']['common_fid'] = 10
        self.assertEqual(winner(scores), 'historical')
        scores['matched']['common_fid'] = float('nan')
        for bad in (scores, dict(matched=scores['matched']), dict(**scores, third=scores['historical'])):
            with self.assertRaises(ValueError):
                winner(bad)

    def test_metadata_rejects_reference_shape_and_checkpoint_substitution(self):
        meta = dict(method='hhc_native_smpl_mgt', is_formal_test=False, shape_policy='zero',
                    gt_shape_used=False, conditioning_arm='matched', selection='fixed_50000',
                    contract_sha256='training', mgt_step=50000, vq_step=235000,
                    mgt_checkpoint_sha256='mgt', vq_checkpoint_sha256='vq',
                    exporter_sha256=PINS[Path('tools/interhuman_text_only_val_20261223.py')],
                    sampling_steps=50, cfg=3.5, temperature=.5, device='cpu', precision='float32',
                    sampling_seed='mm_repeat_seed(request.sample_seed,0)', batch_size=8)
        args = ('matched', 'training', 'mgt', 'vq')
        check_metadata(meta, *args)
        for update in [dict(gt_shape_used=True), dict(shape_policy='reference'),
                       dict(mgt_step=40000), dict(vq_step=170000), dict(is_formal_test=True),
                       dict(conditioning_arm='historical'), dict(mgt_checkpoint_sha256='different'),
                       dict(sampling_steps=25), dict(selection='val_best')]:
            with self.assertRaises(ValueError):
                check_metadata({**meta, **update}, *args)

    def test_independent_fid_and_reference_identity(self):
        z = np.zeros((480, 512), dtype=np.float32)
        shifted = z.copy()
        shifted[:, 1] = 1
        reference = dict(GT=z, native_GT=z, text=z)
        arrays = dict(**reference, hhc_matched=shifted, native_hhc_matched=z)
        base = dict(scorer_sha256='scorer', request_sha256=VAL_REQUEST_SHA, cache_sha256={},
                    removed_frames_histogram={}, protocol='same')
        report = dict(**base, split='val', is_formal_test=False, samples=480,
                      common_metrics={'hhc_matched': dict(samples=480, fid=36.)},
                      native_metrics={'hhc_matched': dict(samples=480, fid=0.)})
        result = verify_scores('matched', report, arrays, base, reference)
        self.assertEqual(result, dict(common_fid=36., native_fid=0.))
        for changes in [dict(split='test'), dict(scorer_sha256='wrong'),
                        dict(native_metrics=report['common_metrics'])]:
            with self.assertRaises(ValueError):
                verify_scores('matched', {**report, **changes}, arrays, base, reference)
        with self.assertRaises(ValueError):
            verify_scores('matched', report, dict(arrays, text=shifted), base, reference)

    def test_shared_prompts_and_dropped_main_tail(self):
        main = [dict(position=0, caption='greeting', sample_seed=123)]
        mm = [dict(prompt_index=0, source_position_in_full_1098_order=0,
                   caption='greeting', sample_seed=123),
              dict(prompt_index=1, source_position_in_full_1098_order=1057)]
        self.assertEqual(check_shared(main, mm), 1)
        mm[0]['sample_seed'] += 1
        with self.assertRaises(ValueError):
            check_shared(main, mm)

    def test_public_model_identity_includes_vq_and_sampler(self):
        expected = dict(method='intermask', model='InterMask', checkpoint_sha256='mgt',
                        source_files_sha256={}, sampler=dict(steps=20), source_commit=None,
                        exporter_sha256='code', dataset_sha256='reader', official_VQ_bridge_sha256='bridge',
                        gt_motion_or_shape_used=False, native_length_policy='floor(L/4)*4',
                        parameters=100, input='text and length', vq_checkpoint_sha256='vq')
        public_identity(expected, expected)
        for changes in [dict(vq_checkpoint_sha256='old'), dict(sampler=dict(steps=50)),
                        dict(gt_motion_or_shape_used=True), dict(source_files_sha256={'extra':'file'})]:
            with self.assertRaises(ValueError):
                public_identity({**expected, **changes}, expected)

    def test_effects_are_paired_within_replication_and_length_policy(self):
        reports = {}
        for i in range(20):
            for mode in ('main', 'mm'):
                reports[mode, i] = {}
                for policy in ('common', 'native'):
                    scores = {}
                    for method in METHODS:
                        bonus = 0 if method == 'hhc' else (1 if policy == 'common' else 2)
                        scores[method] = (dict(samples=1056, fid=i+bonus, top1=.1, top2=.2, top3=.3,
                                               matching=3., diversity=8., diversity_gt=7.)
                                          if mode == 'main' else dict(multimodality=i+bonus))
                    reports[mode, i][policy] = scores
        out = aggregate(reports)
        self.assertEqual(out['common']['metrics']['hhc']['fid']['mean'], 9.5)
        self.assertEqual(out['common']['hhc_minus_public']['intergen']['fid']['bootstrap95'], [-1., -1.])
        self.assertEqual(out['native']['hhc_minus_public']['timotion']['multimodality']['mean'], -2.)
        reports['main', 2]['common']['intergen']['diversity_gt'] = 6.
        with self.assertRaises(ValueError):
            aggregate(reports)
        del reports['main', 2]
        with self.assertRaises(ValueError):
            aggregate(reports)
        with self.assertRaises(ValueError):
            summarize([1.]*19)


if __name__ == '__main__':
    unittest.main()
