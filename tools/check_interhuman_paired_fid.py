"""Cross-check cached validation FIDs and measure sensitivity to the five retrieval batches."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def fid(x, y):
    """Evaluate the covariance cross term via the sample-space nuclear norm."""
    # InterMask scales motion embeddings by six for FID only in this check.
    x = np.asarray(x, dtype=np.float64) * 6
    y = np.asarray(y, dtype=np.float64) * 6
    if (x.ndim != 2 or x.shape != y.shape or len(x) < 2
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError('Need paired finite embedding matrices')
    mx, my = x.mean(axis=0), y.mean(axis=0)
    x, y = x-mx, y-my
    overlap = np.linalg.svd(x @ y.T, compute_uv=False).sum()
    return float(np.sum((mx-my)**2) + (np.sum(x*x)+np.sum(y*y)-2*overlap)/(len(x)-1))


def verify(folder, methods):
    reference = {}
    predictions = {}
    hashes = {}
    errors = []
    for name in ['baselines', *methods]:
        report = json.loads((folder/f'{name}.json').read_text())
        path = folder/f'{name}.npz'
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if (report['split'] != 'val' or report['is_formal_test'] or report['samples'] != 480
                or hashes[name] != report['embeddings_sha256']):
            raise ValueError('Expected complete, bound validation embeddings')
        shared = {k: report[k] for k in ('request_sha256', 'scorer_sha256', 'cache_sha256')}
        with np.load(path, allow_pickle=False) as data:
            if not reference:
                contract = shared
                reference = {key: data[key] for key in ('GT', 'native_GT', 'text')}
            if shared != contract or any(not np.array_equal(data[k], v) for k, v in reference.items()):
                raise ValueError('Mismatched references')
            keys = {'intergen', 'intermask', 'timotion'} if name == 'baselines' else {name}
            for protocol, prefix in [('native', 'native_'), ('common', '')]:
                metrics = report[protocol+'_metrics']
                if set(metrics) != keys:
                    raise ValueError('Unexpected method')
                gt = reference[prefix+'GT']
                for key in sorted(keys):
                    pred = data[prefix+key]
                    if pred.shape != (480, 512):
                        raise ValueError('Invalid motion embeddings')
                    errors.append(abs(fid(pred, gt)-metrics[key]['fid']))
                    predictions.setdefault(key, {})[protocol] = pred
    if max(errors) > 1e-4:
        raise ValueError(f'Check FID implementation or array identity: {max(errors)}')
    results = {}
    for protocol, truth in [('native', 'native_GT'), ('common', 'GT')]:
        by_batch = []
        for omit in range(5):
            keep = np.arange(480)//96 != omit
            by_batch.append({k: fid(v[protocol][keep], reference[truth][keep]) for k, v in predictions.items()})
        results[protocol] = by_batch
    return dict(embeddings_sha256=hashes, max_abs_difference=max(errors),
                samples_per_subset=384, omitted_batch_size=96, leave_one_batch_out=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--hhc', nargs='+', choices=['hhc_historical', 'hhc_matched'], default=[])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    summary = verify(args.folder, args.hhc)
    with args.out.open('x') as stream:
        stream.write(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(summary)
