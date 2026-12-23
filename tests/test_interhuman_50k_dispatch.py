import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import run_interhuman_50k_comparison as run


class DispatchTests(unittest.TestCase):
    def test_order_and_isolation(self):
        steps = list(run.tasks())
        self.assertEqual(len(steps), 201)
        paths = [p for _, outputs in steps for p in outputs]
        self.assertEqual(len(set(paths)), 241)
        for i in range(40):
            block = steps[i*5:i*5+5]
            suffix = ['mm' if i%2 else 'main', str(i//2)]
            for (args, _), method in zip(block, run.METHODS):
                self.assertEqual(args, [run.EXPORT, method, *suffix])
                env = run.environment(args)
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'], run.GPU)
                self.assertEqual(env['PYTHONPATH'], run.VQ_PATH if method=='hhc' else run.PUBLIC_PATH)
            self.assertEqual(block[-1][0], [run.SCORE, *suffix])
            self.assertEqual(run.environment(block[-1][0])['CUDA_VISIBLE_DEVICES'], '')
        self.assertEqual(steps[-1][0], [run.SUMMARY])
        self.assertEqual(run.environment([run.SUMMARY])['CUDA_VISIBLE_DEVICES'], '')

    def test_failed_or_interrupted_child_cannot_replay(self):
        with TemporaryDirectory() as folder, patch.object(run, 'signatures', return_value={}), \
                patch.object(run.subprocess, 'run', return_value=subprocess.CompletedProcess([], 1)) as start:
            output = Path(folder)/'scores.json'
            with self.assertRaises(subprocess.CalledProcessError):
                run.execute([run.SCORE], [output], {})
            with self.assertRaises(ValueError):
                run.execute([run.SCORE], [output], {})
            self.assertEqual(start.call_count, 1)

    def test_receipt_requires_complete_unchanged_outputs(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)/'test.h5'
            partial = p.with_suffix('.partial.h5')
            partial.touch()
            with self.assertRaises(ValueError):
                run.completed([], [p], {})
            partial.unlink()
            self.assertFalse(run.completed([], [p], {}))
            p.write_bytes(b'ok')
            with self.assertRaises(ValueError):
                run.completed([], [p], {})
            p.with_suffix('.done.json').write_text(json.dumps(dict(
                args=[], inputs={}, outputs={str(p):run.file_sha(p)})))
            self.assertTrue(run.completed([], [p], {}))
            for args,pins in [(['other'], {}), ([], {'selector':'changed'})]:
                with self.assertRaises(ValueError):
                    run.completed(args, [p], pins)
            p.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                run.completed([], [p], {})

    @patch('tools.export_interhuman_50k_comparison.socket.gethostname', return_value='edmond-Z790-Taichi')
    @patch('tools.export_interhuman_50k_comparison.subprocess.check_output')
    def test_device_query_bypasses_legacy_gpu1_wrapper(self, query, hostname):
        query.side_effect = [run.GPU, '123', run.GPU, '', '13000', run.GPU, '', '18000', 'different']
        self.assertFalse(run.gpu_available())
        self.assertFalse(run.gpu_available())
        self.assertTrue(run.gpu_available())
        with self.assertRaises(ValueError):
            run.gpu_available()
        for call in query.call_args_list:
            self.assertEqual(call.args[0][:3], ['/usr/bin/nvidia-smi', '-i', run.GPU])
