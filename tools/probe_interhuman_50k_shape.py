"""Historical 50k validation-only shape controls, excluded from December selection."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
from tools.check_interhuman_paired_fid import fid
from tools.hhc_text_only_formal_contract import file_sha, read_json, require, VAL_REQUEST_SHA
from tools.interhuman_common_length_val import (
    append_both, load_official_interclip, load_official_metrics_module, main_metrics_from_embeddings,
)
from tools.interhuman_text_only_val_20261223 import (
    BATCH, MANIFEST, InterHumanValidationRequestDataset, build_scorer, mm_repeat_seed,
)
from tools.select_interhuman_50k import COMMON, MODELS, ROOT, candidate, preflight
from utils.hhc_train_shape_prior import TrainShapePrior
from utils.interhuman_smpl_mgt import DATA

PRIOR = Path('output/hhc_train_shape_prior_20261016/prior_spec.json')
POLICIES = ('reference', 'empirical_train_pair')
ZERO = ROOT/'zero_historical_50k/generations.h5'


def assignments(rows, policy):
    names = [r['identifier'] for r in rows]
    require(len(set(names)) == len(names) == 480, 'Expected 480 distinct validation IDs')
    if policy == 'reference':
        with h5py.File(DATA/'motions.h5') as archive:
            betas = np.stack([archive[name]['betas'][:] for name in names])
    elif policy == 'empirical_train_pair':
        require(file_sha(PRIOR) == 'aa2a9d7678216b345295629c36cbd8e06cf438f33b2569de764b683eb4c73a98',
                'Changed training prior')
        prior = TrainShapePrior(PRIOR, file_sha(DATA/'manifest.json'), file_sha('utils/interhuman_smpl_mgt.py'))
        train = DATA/'split/train.txt'
        require(file_sha(train) == prior.spec['split_sha256']['train']
                and set(prior.identifiers) <= set(train.read_text().splitlines())
                and not set(prior.identifiers).intersection(names), 'Invalid training membership')
        draws, _ = prior.request_betas(rows, policy, replication=0)
        betas = np.stack([draws[name] for name in names])
    else:
        raise ValueError(policy)
    require(betas.shape == (480, 2, 10) and betas.dtype == np.float32 and np.isfinite(betas).all(),
            'Invalid paired shape array')
    return betas


def inputs(policy):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_available(), 'CPU only')
    entry, baseline, contracts = preflight()
    with np.load(COMMON/'baselines.npz', allow_pickle=False) as ref:
        zero = candidate('historical', entry, baseline, contracts['historical'], ref)
    contract = read_json(MODELS['historical'].parent/'training_manifest.json')['contract']
    require(file_sha(DATA/'manifest.json') == contract['data_sha256']
            and DATA.parent.parent == Path.cwd(), 'Use the training runtime data')
    data = InterHumanValidationRequestDataset(MANIFEST)
    require(data.payload['request_sha256'] == VAL_REQUEST_SHA, 'Wrong validation requests')
    betas = assignments(data.requests, policy)
    meta = dict(split='val', samples=480, arm='historical', step=50000, selection_eligible=False,
                shape_policy=policy, reference_shape_used=policy == 'reference', batch=BATCH,
                sampling_steps=50, device='cpu', precision='float32', request_sha256=VAL_REQUEST_SHA,
                assignment_sha256=hashlib.sha256(betas.tobytes()).hexdigest(),
                distinct_pairs=len(np.unique(betas.reshape(480, -1), axis=0)),
                prior_sha256=file_sha(PRIOR) if policy != 'reference' else None,
                probe_sha256=file_sha(__file__), zero_generation_sha256=zero['generation_sha256'],
                checkpoint_sha256=zero['checkpoint']['sha256'], reference_sha256=baseline['embeddings_sha256'])
    return data, betas, meta


def batch(scorer, rows):
    pred = scorer.generate(rows, [mm_repeat_seed(r['sample_seed'], 0) for r in rows], steps=50)
    require(pred.shape == (BATCH, 300, 524) and pred.dtype == torch.float32
            and torch.isfinite(pred).all().item(), 'Invalid generation')
    for r, x in zip(rows, pred):
        n = r['processed_length']
        require(x[n-1].any().item() and not x[n:].any().item(), 'Invalid valid tail or padding')
    return pred.numpy()


@torch.inference_mode()
def generate(data, betas, meta, path):
    require(torch.get_num_threads() == 6 and BATCH == 8, 'Match original CPU export')
    scorer = build_scorer(MODELS['historical'], data, 'historical')
    if meta['shape_policy'] == 'reference':
        # A same-environment control before changing any conditioning input.
        control = batch(scorer, data.requests[:BATCH])
        with h5py.File(ZERO) as original:
            for i, key in enumerate(('motion1', 'motion2')):
                np.testing.assert_array_equal(control[..., 262*i:262*(i+1)], original[key][:BATCH])
        print('First zero-shape batch reproduced exactly', flush=True)
    scorer.betas = {r['identifier']: torch.from_numpy(b) for r, b in zip(data.requests, betas)}
    tmp = path.with_suffix('.partial.h5')
    require(not path.exists(), 'Already generated')
    start = time.monotonic()
    with h5py.File(tmp, 'x') as archive:
        archive.attrs['probe'] = json.dumps(meta, sort_keys=True)
        out = archive.create_dataset('normalized', (480, 300, 524), dtype='f4',
                                     chunks=(1, 300, 524), compression='lzf')
        for i in range(0, 480, BATCH):
            out[i:i+BATCH] = batch(scorer, data.requests[i:i+BATCH])
            archive.attrs['generated'] = i+BATCH
            archive.flush()
            print(i+BATCH, time.monotonic()-start, flush=True)
        require(file_sha(MODELS['historical']) == meta['checkpoint_sha256']
                and not torch.cuda.is_initialized(), 'Changed model or initialized CUDA')
    tmp.rename(path)


@torch.inference_mode()
def score(data, meta, path):
    torch.set_num_threads(2)
    with np.load(COMMON/'baselines.npz', allow_pickle=False) as ref:
        refs = {k: ref[k] for k in ('GT', 'native_GT', 'text')}
    model, _ = load_official_interclip('cpu')
    model.requires_grad_(False).eval()
    arrays = dict(probe=[], native_probe=[])
    digest = file_sha(path)
    with h5py.File(path) as archive:
        require(json.loads(archive.attrs['probe']) == meta and archive.attrs['generated'] == 480,
                'Changed or incomplete diagnostic')
        for i, row in enumerate(data.requests):
            n = row['processed_length']
            x = archive['normalized'][i, :n].reshape(n, 2, 262)
            append_both(arrays, 'probe', model, x*data.adapter.std + data.adapter.mean, n//4*4)
    metrics = load_official_metrics_module()
    results = {}
    zero = read_json(COMMON/'hhc_historical.json')
    for prefix, name in [('', 'common'), ('native_', 'native')]:
        pred = np.stack(arrays[prefix+'probe'])
        gt = refs[prefix+'GT']
        scores = main_metrics_from_embeddings(refs['text'], pred, gt, metrics, batch_size=96,
                                              random_seed=20261006)
        require(abs(fid(pred, gt)-scores['fid']) < 1e-4, 'Independent FID mismatch')
        results[name] = dict(scores=scores, fid_minus_zero=scores['fid'] -
                             zero[name+'_metrics']['hhc_historical']['fid'])
    require(file_sha(path) == digest and not torch.cuda.is_initialized(), 'Changed data or CUDA active')
    with path.with_suffix('.npz').open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    report = dict(**meta, generation_sha256=digest, embedding_sha256=file_sha(path.with_suffix('.npz')),
                  results=results)
    with path.with_suffix('.json').open('x') as out:
        out.write(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('policy', choices=POLICIES)
    parser.add_argument('--mode', choices=['check', 'run', 'score'], default='check')
    args = parser.parse_args()
    data, betas, meta = inputs(args.policy)
    print(meta, flush=True)
    path = ROOT/f"shape_probe_{args.policy}.h5"
    if args.mode == 'run':
        generate(data, betas, meta, path)
    if args.mode != 'check':
        score(data, meta, path)
