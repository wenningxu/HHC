"""Summarize the 20 paired replications of the December InterHuman comparison."""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.export_interhuman_50k_comparison import FORMAL, METHODS, MANIFESTS, inputs, output_path
from tools.hhc_text_only_formal_contract import file_sha, require, read_json
from tools.select_interhuman_50k import SELECTION, validate_selection

METRICS = dict(main=('fid', 'matching', 'top1', 'top2', 'top3', 'diversity', 'diversity_gt'),
               mm=('multimodality',))


def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    require(values.shape == (20,) and np.isfinite(values).all(), 'Need 20 finite values')
    return dict(mean=float(values.mean()), ci95=float(1.96*values.std(ddof=0)/np.sqrt(20)),
                replications=values.tolist())


def aggregate(reports):
    require(set(reports) == {(mode, i) for mode in METRICS for i in range(20)}, 'Incomplete score set')
    rng = np.random.default_rng(20261016)
    indices = rng.integers(0, 20, size=(10000, 20))
    summary = {}
    for policy in ('common', 'native'):
        table = {m: {} for m in METHODS}
        paired = {m: {} for m in METHODS[1:]}
        for mode, names in METRICS.items():
            rows = [reports[mode, i][policy] for i in range(20)]
            for row in rows:
                require(set(row) == set(METHODS), 'Expected the same four methods')
                if mode == 'main':
                    require(len({v['diversity_gt'] for v in row.values()}) == 1, 'Reference changed')
                    require(all(v['samples'] == 1056 and 0 <= v['top1'] <= v['top2'] <= v['top3'] <= 1
                                for v in row.values()), 'Invalid main score')
            for key in names:
                for method in METHODS:
                    values = np.array([r[method][key] for r in rows], dtype=np.float64)
                    table[method][key] = summarize(values)
                    if method != 'hhc' and key != 'diversity_gt':
                        diff = np.asarray(table['hhc'][key]['replications'])-values
                        interval = np.quantile(diff[indices].mean(axis=1), [.025, .975])
                        paired[method][key] = dict(mean=float(diff.mean()), bootstrap95=interval.tolist())
        summary[policy] = dict(metrics=table, hhc_minus_public=paired)
    return summary


def run():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    inputs()
    selected = validate_selection()
    sha = file_sha(SELECTION)
    reports, files = {}, {}
    evaluator = None
    for mode in METRICS:
        entries = read_json(MANIFESTS[mode+'_manifest']['path'])['replications']
        for entry in entries:
            rep = entry['replication']
            folder = output_path(rep, mode, 'hhc').parent
            path = folder/'scores.json'
            result = read_json(path)
            expected = dict(status='complete', split='test', mode=mode, replication=rep,
                            request_sha256=entry['request_sha256'], winner=selected['winner'],
                            selection_sha256=sha, scorer_sha256=file_sha('tools/score_interhuman_50k_comparison.py'),
                            exporter_sha256=file_sha('tools/export_interhuman_50k_comparison.py'))
            require(all(result[k] == v for k, v in expected.items()), 'Wrong score identity')
            if evaluator is None:
                evaluator = result['evaluator']
            require(evaluator == result['evaluator'], 'Evaluator differs between replications')
            require(file_sha(folder/'embeddings.npz') == result['embeddings_sha256'], 'Changed embeddings')
            for method in METHODS:
                require(file_sha(output_path(rep, mode, method)) == result['generation_sha256'][method],
                        'Changed generation')
            files[str(path)] = file_sha(path)
            reports[mode, rep] = result['scores']
    return dict(study='InterHuman 235k VQ, zero-shape 50k MGT, formal test', winner=selected['winner'],
                selection_sha256=sha, primary='common', secondary='native', results=aggregate(reports),
                evaluator=evaluator, scores_sha256=files, replications=20, main_count=1056,
                mm_prompts=100, mm_repeats=30, mm_pairs=10, ci95='1.96 * population SD / sqrt(20)',
                bootstrap='10000 paired resamples of replication means, seed 20261016; no training seed uncertainty')


if __name__ == '__main__':
    summary = run()
    with (FORMAL/'summary.json').open('x') as f:
        f.write(json.dumps(summary, indent=2, allow_nan=False)+'\n')
