from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from tools import queue_interhuman_50k_test as gate
from tools import run_interhuman_50k_comparison as run


class GateTests(unittest.TestCase):
    def test_incomplete_or_mixed_log_refused(self):
        gate.check_log([gate.BOUND], False)
        gate.check_log([gate.BOUND,'score','Finished matched'], True)
        for log in ([], [gate.BOUND], [gate.BOUND,'Finished historical'],
                    [gate.BOUND,'Finished matched', 'Traceback'], ['other','Finished matched'],
                    [gate.BOUND,gate.BOUND,'Finished matched']):
            with self.assertRaises(RuntimeError):
                gate.check_log(log, True)

    def test_freeze_and_verify_required_before_dispatch(self):
        with TemporaryDirectory() as tmp, patch.object(gate, 'LOG', Path(tmp)/'log'), \
                patch.object(gate, 'preflight', return_value={'sources':{}}), \
                patch.object(gate.subprocess, 'run') as child, patch.object(gate.os, 'execv') as launch:
            gate.LOG.write_text(gate.BOUND+'\nFinished matched\n')
            with self.assertRaises(RuntimeError):
                gate.start({'sources':{'different':1}})
            child.assert_not_called()
            for attempt in ([ValueError('no validated pair')],[None,ValueError('changed')]):
                child.side_effect = attempt
                with self.assertRaises(ValueError):
                    gate.start({'sources':{}})
                launch.assert_not_called()
            child.reset_mock(side_effect=True)
            gate.start({'sources':{}})
            self.assertEqual([c.args[0][-1] for c in child.call_args_list], ['freeze','verify'])
            self.assertTrue(all(c.kwargs['check'] for c in child.call_args_list))
            launch.assert_called_once_with(gate.PYTHON[0], [*gate.PYTHON,gate.RUN,'run'])


class SchedulingTests(unittest.TestCase):
    def test_replay_order_and_single_scorer(self):
        ready, next_export = Event(), Event()
        done = set()
        def child(args, outputs, pins):
            if args[0] == run.SCORE:
                self.assertTrue(all((run.EXPORT, m, *args[1:]) in done for m in run.METHODS))
                if args[1:] == ['main','1']:
                    ready.set()
                    self.assertTrue(next_export.wait(5))
                if args[1:] == ['mm','1']:
                    self.assertIn((run.SCORE, 'main','1'), done)
            elif args[0] == run.EXPORT:
                if args[-1]=='1':
                    self.assertIn((run.SCORE,'mm','0'), done)
                if args[1:] == ['hhc','mm','1']:
                    self.assertTrue(ready.wait(5))
                    next_export.set()
            else:
                self.assertEqual(len(done),200)
            done.add(tuple(args))
        with patch.object(run,'execute',side_effect=child):
            run.dispatch({})
        self.assertEqual(len(done),201)

    def test_score_failure_blocks_later_scores_and_summary(self):
        calls = []
        def child(args, outputs, pins):
            calls.append(args)
            if args==[run.SCORE,'main','1']:
                raise ValueError('broken')
        with patch.object(run,'execute',side_effect=child), self.assertRaises(ValueError):
            run.dispatch({})
        self.assertNotIn([run.SCORE,'mm','1'],calls)
        self.assertNotIn([run.SUMMARY],calls)
