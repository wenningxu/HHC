"""Read back one complete Inter-X shape panel and report within-clip changes."""
import argparse
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import sys

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.interx_shape_response import (
    N, PAIRS, SOURCE, VQ, canonical_sha256, sha256_file, validate_export,
)
from tools.score_ssp62_shape_arms import ARMS, OUT, PANEL, completed, find_checkpoint

CONDITIONS = ('native', 'mesh_only', 'redecoded')
METRICS = ('min_mm', 'held_mm', 'held_10mm', 'held_20mm', 'held_50mm', 'near_frame_rate')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked_rates(scores, count):
    require(count in (1, 2, 3) and set(scores) == set(METRICS)
            and all(math.isfinite(v) for v in scores.values()), 'Incorrect clip or metrics')
    require(0 <= scores['min_mm'] <= scores['held_mm'] and 0 <= scores['near_frame_rate'] <= 1,
            'Invalid distance or frame rate')
    rates = [scores[f'held_{mm}mm'] for mm in (10, 20, 50)]
    require(0 <= rates[0] <= rates[1] <= rates[2] <= 1, 'Inconsistent thresholds')
    # Each row reports a mean over one, two or three relations. Recover the
    # integer counts before computing signs, including ties across prompts.
    exact = [Fraction(round(v * count), count) for v in rates]
    require(all(abs(float(f)-v) < 1e-12 for f, v in zip(exact, rates)), 'Fractional hit count')
    return exact[1]


def signs(values):
    return dict(increased=sum(x > 0 for x in values), decreased=sum(x < 0 for x in values),
                unchanged=sum(x == 0 for x in values))


def check_rows(panel, report):
    rows = report['rows']
    require(len(panel) == len(rows) == N and len({r['name'] for r in panel}) == N, 'Invalid panel')
    require(set(report['summary']) == set(CONDITIONS), 'Incomplete summary')
    changes = []
    groups = [[] for _ in range(PAIRS)]
    for ref, row in zip(panel, rows):
        pair = ref['shape_pair']
        require(0 <= pair < PAIRS and row['name'] == ref['name'] and row['shape_pair'] == pair
                and set(row['scores']) == set(CONDITIONS), 'Changed assignment')
        values = [checked_rates(row['scores'][k], len(ref['relations'])) for k in CONDITIONS]
        changes.append(values[2] - values[1])
        groups[pair].append(changes[-1])
    require(all(len(g) == N//PAIRS for g in groups), 'Unbalanced pairs')
    for k in CONDITIONS:
        for metric in METRICS:
            avg = math.fsum(r['scores'][k][metric] for r in rows) / N
            require(abs(avg - report['summary'][k][metric]) < 1e-10, 'Incorrect summary')
    return dict(held_20mm_change=float(sum(changes)/N), clips=signs(changes),
                external_pairs=signs([sum(g) for g in groups]))


def verify(arm):
    events = [json.loads(line) for line in (OUT/'queue.log').read_text().splitlines(keepends=True)
              if line.startswith('{') and line.endswith('\n')]
    require(completed(events, 3614351, arm), 'No successful training exit')
    checkpoint = find_checkpoint(arm)
    path = PANEL/arm
    scores = path/'scores.json'
    archive = path/'generations.h5'
    panel = json.loads((PANEL/'panel.json').read_text())
    report = json.loads(scores.read_text())
    expected = dict(panel['summary'], external_sha256=sha256_file(OUT/'external/external.npz'),
                    model_sha256=sha256_file(checkpoint))
    require(report['mode'] == 'generated' and report['clips'] == N and report['meta'] == expected
            and expected['source_sha256'] == sha256_file(SOURCE)
            and expected['selection_sha256'] == sha256_file(OUT/'external/selection.json')
            and expected['prompts_sha256'] == sha256_file(PANEL/'requests.npz')
            and expected['vq_sha256'] == sha256_file(VQ)
            and expected['relation_sha256'] == canonical_sha256(panel['rows']), 'Changed inputs')
    with h5py.File(archive) as h, np.load(PANEL/'requests.npz', allow_pickle=False) as f:
        validate_export(h, f, expected, checkpoint)
        for i, row in enumerate(panel['rows']):
            n = int(f['lengths'][i])
            ids = h['token_ids'][i, 0, :(n+3)//4]
            require(row['name'] == f['names'][i] and 3 <= n <= 150 and np.isfinite(h['motions'][i, 0, :n]).all()
                    and np.all((ids >= 0) & (ids < 12288)), 'Wrong motion or tokens')
    return dict(arm=arm, step=50000, scores_sha256=sha256_file(scores), generation_sha256=sha256_file(archive),
                meta=expected, summary=report['summary'], redecoded_minus_mesh_only=check_rows(panel['rows'], report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=ARMS)
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    print(json.dumps(verify(args.arm), indent=2, allow_nan=False))
