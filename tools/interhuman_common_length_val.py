"""Score aligned prefixes of all 480 validation clips. Never reads the test split."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
from dataset.interhuman_fair_requests import InterHumanValidationRequestDataset
from dataset.interhuman_generated_h5 import InterHumanGeneratedH5Dataset, sha256_file
from models.interhuman_evaluator_wrapper import load_official_interclip, load_official_metrics_module
from tools.hhc_text_only_formal_contract import VAL_REQUEST_SHA
from tools.score_fair_interhuman_main import main_metrics_from_embeddings

CACHE = Path('output/interhuman_baseline_restore_20261016')
SOURCES = {
    'intermask': 'c692cb96df2798710d696f0c95dfd34772633cca347bfc229806030645ba6290',
    'intergen': '83d1b58d36241a3be5022d901f590134134c3ce80c14975e8a99ec4b0b1e6ff1',
    'timotion': '3b64e923ea6b73f2d31495bf7c0eae732733b280ccfd261c693961c549c6436b',
}


def encode(model, motion, n):
    x = motion[:n].astype(np.float32, copy=False)
    if x.shape != (n, 2, 262) or not np.isfinite(x).all():
        raise ValueError('Bad raw motion')
    value = torch.from_numpy(x).flatten(1)[None]
    embedding = model.encode_motion({'motions': value, 'motion_lens': torch.tensor([n])})['motion_emb']
    if embedding.shape != (1, 512) or not torch.isfinite(embedding).all():
        raise ValueError('Bad InterCLIP embedding')
    return embedding.numpy()[0]


def read_baselines(stack, data, model):
    caches = {}
    for method, expected in SOURCES.items():
        path = CACHE/method/'validation480.h5'
        if sha256_file(path) != expected:
            raise ValueError(f'Changed {method} cache')
        h = stack.enter_context(h5py.File(path))
        if h.attrs['status'] != 'complete' or len(h) != len(data):
            raise ValueError('Incomplete baseline')
        caches[method] = h
    result = {key: [] for key in ['text', 'GT', *SOURCES, 'native_GT', *('native_'+k for k in SOURCES)]}
    differences = []
    for i, request in enumerate(data.requests):
        n = request['processed_length']
        common = n//4*4
        _, caption, a, b, length = data[i]
        if n != length or request['caption'] != caption:
            raise ValueError('Reference request mismatch')
        live = np.stack([a[:n].numpy(), b[:n].numpy()], axis=1)*data.adapter.std + data.adapter.mean
        gt = caches['intermask'][str(i)]['gt'][:]
        if gt.shape != live.shape or not np.isfinite(live).all():
            raise ValueError('Invalid reference')
        differences.append(float(np.abs(gt-live).max()))
        for method, h in caches.items():
            item = h[str(i)]
            if (json.loads(item.attrs['request']) != request or item.attrs['caption'] != caption
                    or len(item['gen']) != (common if method == 'intermask' else n)):
                raise ValueError('Generation/request mismatch')
            # Use exactly the same archived raw references for every method.
            # The live adapter is checked separately and never substituted.
            np.testing.assert_array_equal(item['gt'][:], gt)
            append_both(result, method, model, item['gen'][:], common)
        append_both(result, 'GT', model, gt, common)
        result['text'].append(model.encode_text({'text': [caption]})['text_emb'].numpy()[0])
        if (i+1) % 96 == 0:
            print('baselines', i+1, flush=True)
    arrays = {k: np.stack(v) for k, v in result.items()}
    np.testing.assert_array_equal(arrays['intermask'], arrays['native_intermask'])
    drift = dict(live_gt_max_abs=max(differences), live_gt_different=sum(x > 0 for x in differences),
                 live_gt_above_2e_minus_6=sum(x > 2e-6 for x in differences))
    with np.load(CACHE/'intermask/validation480_metrics_v2.embeddings.npz') as ref:
        for key, ref_key in (('intermask', 'raw'), ('text', 'text'), ('native_GT', 'GT')):
            drift[key+'_embedding_max_abs'] = float(np.abs(arrays[key]-ref[ref_key]).max())
    return arrays, drift


def append_both(result, method, model, x, common):
    shortened = encode(model, x, common)
    result[method].append(shortened)
    result['native_'+method].append(shortened if common == len(x) else encode(model, x, len(x)))


def add_hhc(stack, data, model, directory):
    path = directory/'generations.h5'
    if path.with_name('generations.partial.h5').exists():
        raise ValueError('Unfinished generation')
    with h5py.File(path) as h:
        meta = json.loads(h.attrs['metadata'])
        if (meta['gt_shape_used'] or meta['shape_policy'] != 'zero' or meta['mgt_step'] != 50000 or
                meta['is_formal_test'] or h.attrs['status'] != 'complete' or h.attrs['split'] != 'val'
                or h.attrs['generated'] != 480 or meta['conditioning_arm'] not in ('historical', 'matched')
                or meta['cfg'] != 3.5 or meta['temperature'] != .5 or meta['sampling_steps'] != 50):
            raise ValueError('Expected validation-only 50k zero-shape HHC')
    meta['generation_sha256'] = sha256_file(path)
    generated = InterHumanGeneratedH5Dataset(path, data.request_path, request_entry=data.manifest['request'], formal=False)
    stack.callback(generated.close)
    values = dict(hhc=[], native_hhc=[])
    for i, r in enumerate(data.requests):
        name, text, a, b, n = generated[i]
        if (name, text, n) != (r['identifier'], r['caption'], r['processed_length']):
            raise ValueError('HHC request mismatch')
        raw = np.stack([a[:n].numpy(), b[:n].numpy()], axis=1)*data.adapter.std + data.adapter.mean
        append_both(values, 'hhc', model, raw, n//4*4)
    return meta, np.stack(values['hhc']), np.stack(values['native_hhc'])


@torch.inference_mode()
def run(dest, hhc):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    data = InterHumanValidationRequestDataset()
    if data.payload['request_sha256'] != VAL_REQUEST_SHA or len(data) != 480:
        raise ValueError('Expected 480 validation prompts')
    model, _ = load_official_interclip('cpu')
    model.requires_grad_(False).eval()
    dest.mkdir(parents=True, exist_ok=True)
    name = 'baselines'
    report = dict(request_sha256=VAL_REQUEST_SHA, samples=480, split='val', is_formal_test=False,
                  protocol='native and common floor(L/4)*4 prefixes, archived GT, raw 262D, CPU per example, batches of 96',
                  removed_frames_histogram=dict(Counter(r['processed_length'] % 4 for r in data.requests)),
                  cache_sha256=SOURCES, scorer_sha256=sha256_file(Path(__file__)))
    with ExitStack() as stack:
        if hhc:
            baseline = json.loads((dest/'baselines.json').read_text())
            if (baseline['embeddings_sha256'] != sha256_file(dest/'baselines.npz') or
                    any(baseline[k] != report[k] for k in ('cache_sha256', 'request_sha256', 'scorer_sha256'))):
                raise ValueError('Baseline binding changed')
            metadata, predicted, native = add_hhc(stack, data, model, hhc)
            name = 'hhc_' + metadata['conditioning_arm']
            report['generation'] = metadata
            with np.load(dest/'baselines.npz') as prior:
                arrays = {k: prior[k] for k in ('text', 'GT', 'native_GT')}
            arrays[name] = predicted
            arrays['native_'+name] = native
        else:
            arrays, report['reference_drift'] = read_baselines(stack, data, model)
    metrics = load_official_metrics_module()
    for prefix, field in [('', 'common_metrics'), ('native_', 'native_metrics')]:
        report[field] = {
            key: main_metrics_from_embeddings(arrays['text'], arrays[prefix+key], arrays[prefix+'GT'],
                                              metrics, batch_size=96, random_seed=20261006)
            for key in arrays if key not in ('text', 'GT') and not key.startswith('native_')}
    with (dest/f'{name}.npz').open('xb') as f:
        np.savez_compressed(f, **arrays)
    report['embeddings_sha256'] = sha256_file(dest/f'{name}.npz')
    with (dest/f'{name}.json').open('x') as f:
        f.write(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(report['common_metrics'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('output/revision_20261223/common_val'))
    parser.add_argument('--hhc', type=Path, help='Completed zero-shape validation export')
    args = parser.parse_args()
    run(args.out, args.hhc)
