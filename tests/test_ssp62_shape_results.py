import unittest
from fractions import Fraction

from tools.check_ssp62_shape_results import checked_rates, check_rows, CONDITIONS


def metrics(rate):
    return dict(min_mm=1., held_mm=15., held_10mm=0., held_20mm=rate, held_50mm=1., near_frame_rate=.1)


class ResultsTests(unittest.TestCase):
    def test_counts_and_monotonicity(self):
        self.assertEqual(checked_rates(metrics(1/3), 3), Fraction(1, 3))
        for row in [metrics(.5), dict(metrics(1), held_50mm=0), dict(metrics(1), min_mm=16.),
                    dict(metrics(1), near_frame_rate=float('nan'))]:
            with self.assertRaises(ValueError):
                checked_rates(row, 3)

    def test_balanced_ties_and_changed_summary(self):
        panel, rows = [], []
        for i in range(128):
            name = str(i)
            pair = i // 8
            panel.append(dict(name=name, shape_pair=pair, relations=[1, 2, 3]))
            a, b = [(0, 1), (1, 0), (2, 1), (0, 1)][i % 4]
            scores = dict(native=metrics(0), mesh_only=metrics(a/3), redecoded=metrics(b/3))
            rows.append(dict(name=name, shape_pair=pair, scores=scores))
        report = dict(rows=rows, summary={k: metrics(0 if k == 'native' else .25) for k in CONDITIONS})
        result = check_rows(panel, report)
        self.assertEqual(result['external_pairs']['unchanged'], 16)
        self.assertEqual(result['clips']['increased'], 64)
        report['summary']['native']['held_mm'] = 12.
        with self.assertRaises(ValueError):
            check_rows(panel, report)
        rows[0]['shape_pair'] = 5
        report['summary']['native']['held_mm'] = 15.
        with self.assertRaises(ValueError):
            check_rows(panel, report)


if __name__ == '__main__':
    unittest.main()
