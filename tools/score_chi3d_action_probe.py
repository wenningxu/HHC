"""Unpaired comparison to CHI3D action signatures. Never search for a matching GT clip."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.chi3d_contact_reconstruction import BodyModel, load_labels, meshes, region_membership, region_minima
from tools.generate_chi3d_action_probe import FRAMES, PROMPTS


def unordered_pairs(pairs):
    return {tuple(sorted(pair)) for pair in pairs}


def compare_action(predicted, signatures):
    # Every output is compared with every annotated example of its class, uniformly.
    overlap = [len(predicted & s) for s in signatures]
    return dict(reference_sequences=len(signatures), predicted=len(predicted),
                mean_recall=float(np.mean([n/len(s) for n, s in zip(overlap, signatures)])),
                mean_f1=float(np.mean([2*n/(len(s)+len(predicted)) for n, s in zip(overlap, signatures)])),
                any_hit=float(np.mean(np.array(overlap) > 0)))


def select_pairs(distance, threshold=.02, k=5):
    # No actor order is specified by the action category. Count each pair at most once/frame.
    d = np.minimum(distance, distance.transpose(0, 2, 1))
    durations = (d <= threshold).sum(0)
    closest = d.min(0)
    candidates = [tuple(map(int, pair)) for pair in np.argwhere(np.triu(durations) > 0)]
    return sorted(candidates, key=lambda pair: (-durations[pair], closest[pair], pair))[:k]


def summarize(rows):
    counts = Counter(r['action'] for r in rows)
    if set(counts) != set(PROMPTS) or len(set(counts.values())) != 1:
        raise ValueError('Expected equal numbers per action')
    return {k: float(np.mean([r[k] for r in rows])) for k in ('mean_recall', 'mean_f1', 'other_action_f1', 'any_hit', 'predicted')}


@torch.inference_mode()
def evaluate(directory, method, seeds, root):
    reference = defaultdict(list)
    for name, label in load_labels(root).items():
        reference[name.split('_')[1]].append(unordered_pairs(label['smplx_signature']['region_id']))
    if set(reference) != set(PROMPTS):
        raise ValueError('Action vocabulary mismatch')
    _, regions = region_membership()
    body = BodyModel(bm_fname='body_models/smplx/SMPLX_NEUTRAL.npz', num_betas=10).eval()
    rows = []
    for seed in seeds:
        with np.load(directory / f'{method}_{seed}.npz', allow_pickle=False) as f:
            if (str(f['method']) != method or int(f['seed']) != seed
                    or str(f['prompts']) != json.dumps(PROMPTS)):
                raise ValueError('Different prompt, seed or generator')
            motion = torch.from_numpy(f['motion'])
        if motion.shape != (len(PROMPTS), FRAMES, 672) or not torch.isfinite(motion).all():
            raise ValueError('Wrong motion format')
        for action, x in zip(PROMPTS, motion):
            distances = []
            for chunk in x.split(10):
                for pair in meshes(body, chunk, torch.zeros(2, 10)):
                    distances.append(region_minima(pair, regions, .02))
            pairs = select_pairs(np.stack(distances))
            row = compare_action(set(pairs), reference[action])
            row['other_action_f1'] = float(np.mean([compare_action(set(pairs), signatures)['mean_f1']
                                                    for other, signatures in reference.items() if other != action]))
            rows.append(dict(action=action, seed=seed, pairs=pairs, **row))
        print(method, seed, summarize(rows[-len(PROMPTS):]), flush=True)
    return dict(method=method, frames=FRAMES, seeds=seeds, macro=summarize(rows), rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=['hhc', 'intermask'])
    parser.add_argument('--root', type=Path, default=Path('/home/wenning/projects/MMM/dataset/chi3d'))
    parser.add_argument('--directory', type=Path, default=Path('output/revision_20261223/actions'))
    parser.add_argument('--seeds', type=int, nargs='+', default=[1234, 1235, 1236])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('Seeds must be distinct')
    result = evaluate(args.directory, args.method, args.seeds, args.root)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(result['macro'])
