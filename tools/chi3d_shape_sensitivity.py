"""Measure contact-set changes after swapping only the body model's shape parameters."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.score_chi3d_action_probe import (BodyModel, FRAMES, PROMPTS, meshes, region_membership,
                                              region_minima, select_pairs)


def summarize_changes(rows):
    old = sum(r['neutral'] for r in rows)
    kept = sum(r['retained'] for r in rows)
    new = sum(r['reshaped'] for r in rows)
    return dict(comparisons=len(rows), neutral_pairs=old, reshaped_pairs=new, retained_pairs=kept,
                retention=kept / old if old else None,
                jaccard=kept / (old + new - kept) if old + new > kept else None,
                empty_both=sum(r['neutral'] == r['reshaped'] == 0 for r in rows))


@torch.inference_mode()
def evaluate(directory, method, reference, root):
    base = json.loads(reference.read_text())
    if base['method'] != method or base['frames'] != FRAMES:
        raise ValueError('Reference disagrees with request')
    neutral = {(r['seed'], r['action']): {tuple(pair) for pair in r['pairs']} for r in base['rows']}
    if len(neutral) != len(base['rows']) or len(neutral) != len(base['seeds']) * len(PROMPTS):
        raise ValueError('Incomplete reference')
    _, regions = region_membership()
    body = BodyModel(bm_fname='body_models/smplx/SMPLX_NEUTRAL.npz', num_betas=10).eval()
    groups = {i: torch.from_numpy(np.load(root / 'betas' / f'{i}.npy')).float() for i in (2, 3, 4)}
    if any(x.shape != (2, 10) or not torch.isfinite(x).all() for x in groups.values()):
        raise ValueError('Invalid external shapes')
    rows = []
    for seed in base['seeds']:
        with np.load(directory / f'{method}_{seed}.npz', allow_pickle=False) as f:
            if str(f['method']) != method or int(f['seed']) != seed or str(f['prompts']) != json.dumps(PROMPTS):
                raise ValueError('Incompatible motion file')
            motion = torch.from_numpy(f['motion'])
        if motion.shape != (len(PROMPTS), FRAMES, 672) or not torch.isfinite(motion).all():
            raise ValueError('Invalid output')
        for action, x in zip(PROMPTS, motion):
            old = neutral[seed, action]
            for group, beta in groups.items():
                distances = [region_minima(pair, regions, .02)
                             for batch in x.split(10) for pair in meshes(body, batch, beta)]
                new = set(select_pairs(np.stack(distances)))
                rows.append(dict(group=group, seed=seed, action=action, neutral=len(old),
                                 reshaped=len(new), retained=len(old & new)))
        print(seed, summarize_changes(rows), flush=True)
    return dict(method=method, pooled=summarize_changes(rows),
                by_group={i: summarize_changes([r for r in rows if r['group'] == i]) for i in groups},
                rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=['hhc', 'intermask'])
    parser.add_argument('--root', type=Path, default=Path('/home/wenning/projects/MMM/dataset/chi3d'))
    parser.add_argument('--directory', type=Path, default=Path('output/revision_20261223/actions'))
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.directory, args.method, args.reference, args.root)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
