"""Audit five existing 300k Inter-X paired test runs, without generating motions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.spatial.distance import pdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.diagnose_mm_repeat_collapse import sha256_file

LABEL = 'hhc_no_mgt_shape_v4_full300k_besttest3_common50'
BASE = Path('output/interact2ar_joint_evaluator_candidates')/LABEL/'scores'/LABEL
NOISE = Path('output/hhc_confidence_noise_quicktest_20261210/root_noise0p25')
PARTS = ('JointsFull', 'JointsBody', 'JointsHands')
KEYS = ('fid', 'matching', 'top1', 'top2', 'top3', 'diversity', 'diversity_gt', 'multimodality')
PAIRS = 30*29//2


def require(ok, label):
    if not ok:
        raise ValueError(label)


def measure(motion):
    """Count exact repeats and measure pairwise relative-root displacement over valid frames."""
    require(motion.dtype == np.float32 and motion.ndim == 3 and motion.shape[0] == 30
            and motion.shape[2] == 672 and 0 < motion.shape[1] <= 150 and np.isfinite(motion).all(),
            'Invalid valid motion')
    groups = Counter(hashlib.sha256(row.tobytes()).digest() for row in motion)
    equal = sum(n*(n-1)//2 for n in groups.values())
    # See utils/fk.py FK_Pair_Layer_Batch. Last 12 entries contain two translations.
    root = motion[:, :, -12:].astype(np.float64)
    relative = root[:, :, 6:9] - root[:, :, :3]
    distances = pdist(relative.reshape(30, -1))*1000/np.sqrt(motion.shape[1])
    return len(groups), equal, distances


def summary(rows):
    distinct, exact, dist = zip(*rows)
    d = np.asarray(dist)
    return dict(prompts=len(rows), all_identical=distinct.count(1), all_distinct=distinct.count(30),
                mean_unique=float(np.mean(distinct)), median_unique=float(np.median(distinct)),
                exact_pairs=sum(exact), pairs=len(rows)*PAIRS, exact_pair_rate=sum(exact)/(len(rows)*PAIRS),
                relative_root_rms_mm_quantiles_25_50_75=np.quantile(d, [.25, .5, .75]).tolist(),
                relative_root_at_most_10mm=float(np.mean(d <= 10)))


def compare(a, b):
    require(len(a) == len(b) and len(a) > 0, 'Unpaired rows')
    def counts(index):
        changes = np.array([y[index]-x[index] for x, y in zip(a, b)])
        return dict(up=int(sum(changes > 0)), same=int(sum(changes == 0)), down=int(sum(changes < 0)))
    return dict(original=summary(a), noisy=summary(b),
                unique_change=counts(0), equal_pair_change=counts(1))


def checked_file(record):
    path = Path(record['path'])
    require(path.stat().st_size == record['bytes'] and sha256_file(path) == record['sha256'], str(path))
    return path


def paired_data(reports, rep, mode, request, raw, rows):
    mm = mode == 'mm'
    idx = raw['mm_indices'] if mm else np.arange(1696)
    n = 100 if mm else 1696
    repeats = 30 if mm else 1
    require(len(set(idx)) == len(idx) == n and min(idx) >= 0 and max(idx) < 1696, 'Bad request indices')
    attr = []
    for j, report in enumerate(reports):
        path = checked_file(report[mode+'_generations'])
        require(report['replication'] == rep and path.name == f'replication_{rep:02d}_{mode}.h5',
                'Replication mismatch')
        with h5py.File(path) as f:
            a = dict(f.attrs)
            attr.append(a)
            require(f['motions'].shape == (n, repeats, 150, 672) and f['motions'].dtype == np.float32
                    and np.array_equal(f['completed_repeats'][:], np.ones(repeats))
                    and np.array_equal(f['names'].asstr()[:], raw['names'][idx].astype(str))
                    and np.array_equal(f['lengths'][:], raw['lengths'][idx]), 'Invalid paired archive')
            expected = dict(checkpoint_sha256='889e16a31bb2c476de454d5dfa6b73654469f61d44745d403a0dd8d579e0fb68',
                            vq_checkpoint_sha256='fdf5afaa5d3513f933254fafc831f6046f7c38b5e649db08fb6be7e0ce1006bb',
                            seed=int(raw['seed'])+100000*int(mm), requests_sha256=sha256_file(request),
                            seed_strategy='base_seed + repeat_index', sampling_steps=50, cfg_scale=3.5,
                            temperature=.5, mgt_shape_conditioning=False, contact_guidance=False,
                            contact_timing_source='none', generation_length_policy='exact_request_length')
            require(all(a[k] == v for k, v in expected.items()), 'Unexpected generation settings')
            if mm:
                for i, length in enumerate(f['lengths'][:]):
                    rows[j].append(measure(f['motions'][i, :, :length]))
    changes = {k for k in set(attr[0]) | set(attr[1]) if attr[0].get(k) != attr[1].get(k)}
    require(changes == {'confidence_noise_scale', 'confidence_noise_scope', 'confidence_noise_schedule',
                        'diagnostic_not_formal_result', 'sampler_semantics', 'sampling_implementation_sha256'},
            f'Unexpected metadata difference: {changes}')
    require(attr[0]['sampler_semantics'] == 'paper_high_confidence_tokens_fixed'
            and attr[1]['confidence_noise_scope'] == 'root' and attr[1]['confidence_noise_scale'] == .25
            and attr[1]['confidence_noise_schedule'] == 'linear_to_zero'
            and attr[1]['sampling_implementation_sha256'] == sha256_file(Path('models/two_person_transformer.py')),
            'Unexpected sampling implementation')


def run():
    old = json.loads((NOISE/'quicktest_summary.json').read_text())
    results, metrics, seen = [], [], set()
    pool = [[], []]
    for rep in range(5):
        key = f'replication_{rep:02d}'
        paths = [BASE/f'{key}.json', NOISE/f'{key}_joint.json']
        reports = [json.loads(p.read_text()) for p in paths]
        request = Path(f'output/fair_interx_requests/{key}.npz')
        rows = [[], []]
        with np.load(request, allow_pickle=False) as raw:
            for mode in ('main', 'mm'):
                paired_data(reports, rep, mode, request, raw, rows)
            seen.update(raw['names'][raw['mm_indices']].astype(str))
            item = dict(replication=rep, seed=int(raw['seed']), request_sha256=sha256_file(request),
                        report_sha256=[sha256_file(p) for p in paths], **compare(*rows))
        results.append(item)
        for target, values in zip(pool, rows):
            target.extend(values)
        metrics.append([r['metrics'] for r in reports])
        print(rep, item['original']['mean_unique'], item['noisy']['mean_unique'], flush=True)
    table = {}
    for part in PARTS:
        table[part] = {}
        for key in KEYS:
            a, b = np.array([[r[part][key] for r in pair] for pair in metrics]).T
            require(np.isfinite([a,b]).all(), 'Non-finite archived metric')
            if key in old['parts'][part]:
                ref = old['parts'][part][key]
                np.testing.assert_allclose([a.mean(), b.mean()], [ref['baseline_mean'], ref['noise_mean']],
                                           rtol=0, atol=1e-12)
                np.testing.assert_allclose(b-a, ref['paired_delta'], rtol=0, atol=1e-12)
            if key == 'diversity_gt':
                np.testing.assert_allclose(a, b, atol=1e-5, rtol=0)
            table[part][key] = dict(original=float(a.mean()), noisy=float(b.mean()),
                                    mean_change=float((b-a).mean()), changes=(b-a).tolist())
    return dict(split='test', exploratory=True, checkpoint_step=300000,
                distinct_motion_ids=len(seen), implementation_sha256=sha256_file(Path(__file__)),
                summary=compare(*pool), replications=results, archived_joint_metrics=table)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = run()
    print(result['summary'])
    with args.output.open('x') as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False)+'\n')
