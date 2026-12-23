from pathlib import Path
import unittest

from tools.queue_ssp62_joint_validation import ARMS, PARTS, SEED, compare, export_command, training_finished


class JointValidation(unittest.TestCase):
    def test_same_sampler_for_main_and_mm(self):
        def arguments(mm):
            args = export_command(Path('checkpoint'), Path('output'), mm=mm)
            self.assertIn('--no-mgt-shape', args)
            self.assertIn('--no-contact-guidance', args)
            self.assertNotIn('--resume', args)
            return {arg: args[i+1] for i, arg in enumerate(args) if arg.startswith('--')
                    and not arg.startswith('--no-')}
        main, mm = arguments(False), arguments(True)
        self.assertEqual(main.pop('--seed'), str(SEED))
        self.assertEqual(mm.pop('--seed'), str(SEED+100000))
        self.assertEqual(main.pop('--repeats'), '1')
        self.assertEqual(mm.pop('--repeats'), '30')
        self.assertEqual(mm.pop('--indices-key'), 'mm_indices')
        self.assertEqual(main, mm)
        self.assertEqual(main['--batch-size'], '32')
        self.assertEqual(main['--sampling-steps'], '50')
        self.assertEqual(main['--confidence-noise-scale'], '0.25')
        self.assertEqual(main['--confidence-noise-scope'], 'root')
        self.assertEqual(main['--contact-timing-source'], 'none')
        self.assertEqual(main['--device'], 'cpu')

    def test_no_generation_on_intermediate_exit(self):
        receipt = dict(pid=42, arms=list(ARMS), status='finished')
        training_finished(receipt, 42)
        for change in [dict(pid=43), dict(arms=['original']), dict(status='exited'), dict(status='training')]:
            with self.assertRaises(ValueError):
                training_finished({**receipt, **change}, 42)

    def test_heldout_deltas_and_reference_identity(self):
        def report(arm, fid):
            return dict(checkpoint_sha256=arm, metrics={name: dict(
                fid=fid, matching=3, top1=.3, top2=.5, top3=.7, diversity=8, diversity_gt=9, multimodality=.5)
                for name in PARTS})
        data = {k: report(k, f) for k, f in zip(ARMS, [1., 1.25, .75])}
        result = compare(data)
        diff = result['differences']
        self.assertEqual(diff['repaired_minus_random']['JointsHands']['fid'], -.5)
        self.assertEqual(diff['repaired_minus_original']['JointsFull']['fid'], -.25)
        self.assertEqual(diff['random_minus_original']['JointsBody']['fid'], .25)
        with self.assertRaises(ValueError):
            compare(dict(data, repaired=data['random']))
        data['random']['metrics']['JointsBody']['diversity_gt'] += .1
        with self.assertRaises(ValueError):
            compare(data)


if __name__ == '__main__':
    unittest.main()
