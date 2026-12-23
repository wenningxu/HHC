"""Score 100 x 30 repeated generations with the released Interact2AR joint encoders."""
import argparse
import json
import os
from pathlib import Path
import sys

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import score_interact2ar_joint_evaluators as joint


def multimodality(embeddings, seed):
    if embeddings.shape[:2] != (100, 30) or embeddings.ndim != 3 or not np.isfinite(embeddings).all():
        raise ValueError('Expected 100 prompts with 30 finite embeddings each')
    # joint.score_embeddings draws 2 x 300 pairs for reference and generated
    # diversity first. Reproduce the four index draws before sampling MM pairs.
    np.random.seed(seed)
    for _ in range(4):
        np.random.choice(544, 300, replace=False)
    return float(joint.calculate_multimodality(embeddings, 10))


def score(requests, generations, output):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or output.exists():
        raise RuntimeError('CPU-only validation requires a fresh output')
    requests, generations, output = [p.resolve() for p in (requests, generations, output)]
    with np.load(requests, allow_pickle=False) as req:
        seed = int(req['seed'])
        idx = req['mm_indices']
        if len(req['names']) != 544 or not np.array_equal(idx, np.arange(100)) or seed != 500123:
            raise ValueError('Expected the fixed Inter-X validation panel')
        names, lengths = req['names'][idx].astype(str), req['lengths'][idx].astype(np.int64)
    os.chdir(joint.INTERACT2AR_ROOT)
    wrappers = {k: joint.EvaluatorModelWrapper(joint.SimpleNamespace(), 'cpu', path,
                representation='joints', part=part, normalized=False)
                for k, (part, path) in joint.WRAPPERS.items()}
    with h5py.File(generations) as h:
        joint.validate_h5(h, names, lengths, 30, 'validation MM')
        if h.attrs['requests_sha256'] != joint.sha256_file(requests) or h.attrs['seed'] != seed+100000:
            raise ValueError('Wrong source or sampling seed')
        arrays = joint.embed_motion_all_wrappers(wrappers, h['motions'], lengths, 32, repeats=30)
        checkpoint_sha = str(h.attrs['checkpoint_sha256'])
    values = {part: multimodality(arrays[part], seed+1000*i) for i, part in enumerate(wrappers)}
    archive = output.with_suffix('.npz')
    with archive.open('xb') as f:
        np.savez_compressed(f, **arrays)
    details = dict(split='val', prompts=100, repeats=30, pairs=10, seed=seed+100000,
                   requests_sha256=joint.sha256_file(requests), generations_sha256=joint.sha256_file(generations),
                   checkpoint_sha256=checkpoint_sha, embeddings_sha256=joint.sha256_file(archive),
                   scorer_sha256=joint.sha256_file(__file__), multimodality=values)
    with output.open('x') as f:
        f.write(json.dumps(details, indent=2, allow_nan=False)+'\n')
    print(values)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('requests', type=Path)
    parser.add_argument('generations', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    score(args.requests, args.generations, args.output)
