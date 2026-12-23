"""Paired contact diagnostic for fixed Inter-X validation prompts and new SMPL-X shapes."""
import argparse
import json
from pathlib import Path
import pickle
import sys

import h5py
import numpy as np
from scipy.spatial import cKDTree
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.extract_val_contacts import canonical_sha256, load_caption_requests
from tools.chi3d_contact_reconstruction import BodyModel, meshes, region_membership, to_features
from tools.collect_humanml3d_amass_smplx_donors import atomic_npz, atomic_json, sha256_file
from tools.eval_vq_interx_reconstruction import model_from_checkpoint
from tools.prepare_interx_external_shapes import PAIRS, SEED
from utils.motion_process import MotionNormalizerTorchInterX

OUT = Path('output/revision_20261223')
BASE = Path('dataset/interx')
SOURCE = Path('output/hhc_mgt_validation_bridge_requests/validation.npz')
LABELS = BASE / 'contact_pairs_codex_luna_strict_v3_val_full'
VQ = Path('checkpoints/vq_precleanup_raw12288/net_175000.pth')
N = 128


def assign(count, pairs, seed):
    if count % pairs:
        raise ValueError('Unbalanced number of requests')
    return np.random.default_rng(seed).permutation(np.arange(count) % pairs).tolist()


def freeze(dest):
    records, _ = load_caption_requests(BASE/'splits/val.txt', BASE/'texts_processed')
    manifest = json.loads((LABELS / '_extraction_manifest.json').read_text())
    if (manifest['status'] != 'complete' or manifest['completed_count'] != len(records) or
            manifest['selected_names_sha256'] != canonical_sha256([r['sample_name'] for r in records]) or
            manifest['selected_captions_sha256'] != canonical_sha256([r['caption'] for r in records])):
        raise ValueError('Label source and prompt set disagree')
    captions = {r['sample_name']: r['caption'] for r in records}
    rows = []
    with np.load(SOURCE, allow_pickle=False) as f, h5py.File(BASE/'motions/val.h5') as h:
        names, betas, genders, lengths = (f[k] for k in ('names', 'betas', 'gender', 'lengths'))
        for i, name in enumerate(names):
            if not np.all(genders[i] == 1):
                continue
            with np.load(BASE / 'betas' / f'{name}.npz', allow_pickle=False) as native:
                if (not np.array_equal(native['betas'].reshape(-1), betas[i])
                        or set(native['gender']) != {'female'}):
                    raise ValueError(f'{name}: inconsistent native parameters')
            with (LABELS / f'{name}.pkl').open('rb') as stream:
                rel = pickle.load(stream)
            if not rel:
                continue
            if not 0 < lengths[i] <= min(150, len(h[name])):
                raise ValueError(f'{name}: invalid length')
            pairs = [[sorted(set(map(int, item[k]))) for k in ('p1_ids', 'p2_ids')] for item in rel]
            if not all(ids and min(ids) >= 0 and max(ids) < 75 for pair in pairs for ids in pair):
                raise ValueError(f'{name}: invalid contact regions')
            rows.append(dict(index=i, name=str(name), relations=pairs))
        if len(rows) != N or len({r['name'] for r in rows}) != N:
            raise ValueError('Unexpected panel membership')
        ix = [r['index'] for r in rows]
        dest.mkdir(parents=True, exist_ok=False)
        atomic_npz(dest/'requests.npz', names=names[ix], lengths=lengths[ix], gender=genders[ix],
                   captions=np.asarray([captions[name] for name in names[ix]]), betas=betas[ix])
    for r, block in zip(rows, assign(N, PAIRS, SEED), strict=True):
        r['shape_pair'] = block
    summary = dict(clips=N, relations=sum(len(r['relations']) for r in rows), external_pairs=PAIRS,
                   source_sha256=sha256_file(SOURCE), prompts_sha256=sha256_file(dest/'requests.npz'),
                   vq_sha256=sha256_file(VQ), seed=SEED, selection_sha256=sha256_file(OUT/'external/selection.json'),
                   relation_sha256=canonical_sha256(rows))
    atomic_json(dest/'panel.json', dict(summary=summary, rows=rows))
    print(summary)


def summarize_trace(distance):
    d = np.asarray(distance)
    if d.ndim != 1 or d.size < 3 or not np.isfinite(d).all() or d.min() < 0:
        raise ValueError('Invalid contact distances')
    # Minimum over three-frame windows of the worst distance inside each window.
    # This is insensitive to a single near frame but still allows brief contact.
    held = float(np.lib.stride_tricks.sliding_window_view(d, 3).max(axis=1).min())
    return dict(min_mm=float(d.min() * 1000), held_mm=held * 1000,
                near_frame_rate=float(np.mean(d <= .02)),
                **{f'held_{mm}mm': float(held <= mm / 1000) for mm in (10, 20, 50)})


def per_clip(relations):
    return {k: float(np.mean([r[k] for r in relations])) for k in relations[0]}


def measure(body, motion, beta, relations, regions):
    ids = [[np.unique(np.concatenate([regions[r] for r in part])) for part in pair] for pair in relations]
    traces = [[] for _ in ids]
    for chunk in motion.split(10):
        for vertices in meshes(body, chunk, beta):
            for trace, (left, right) in zip(traces, ids):
                a, b = vertices[0, left], vertices[1, right]
                if len(a) > len(b):
                    a, b = b, a
                trace.append(cKDTree(b).query(a)[0].min())
    return per_clip([summarize_trace(d) for d in traces])


def validate_export(h, request, meta, checkpoint, count=N):
    expected = dict(requests_sha256=meta['prompts_sha256'], vq_checkpoint_sha256=meta['vq_sha256'],
                    checkpoint_sha256=sha256_file(checkpoint), mgt_shape_conditioning=False,
                    inference_conditioning_contract='paper_text_cfg', contact_guidance=False,
                    sampling_steps=50, temperature=.5, cfg_scale=3.5, seed=1234,
                    confidence_noise_scale=.25, confidence_noise_scope='root', save_token_ids=True,
                    confidence_noise_schedule='linear_to_zero', batch_size=8, contact_timing_source='none',
                    mgt_contract='historical_mmm', vq_contract='precleanup_raw12288', temperature_schedule='constant')
    for key, value in expected.items():
        if h.attrs.get(key) != value:
            raise ValueError(f'Incompatible export: {key}')
    if any(h.attrs.get(k, 'requested') != 'requested' for k in ('beta_policy', 'mgt_beta_policy', 'vq_beta_policy')):
        raise ValueError('Expected native shape parameters')
    if (not np.array_equal(h['names'].asstr()[:], request['names'][:count]) or
            not np.array_equal(h['lengths'][:], request['lengths'][:count]) or
            not np.array_equal(h['completed_repeats'][:], [1]) or h['token_ids'].shape != (count, 1, 50, 3)
            or h['motions'].shape != (count, 1, 150, 672)):
        raise ValueError('Incomplete or reordered generation')


@torch.inference_mode()
def score(args):
    directory = args.directory
    panel = json.loads((directory/'panel.json').read_text())
    meta = panel['summary']
    if (meta['relation_sha256'] != canonical_sha256(panel['rows']) or
            meta['selection_sha256'] != sha256_file(OUT/'external/selection.json') or
            meta['prompts_sha256'] != sha256_file(directory/'requests.npz') or
            meta['vq_sha256'] != sha256_file(VQ)):
        raise ValueError('Changed panel')
    swaps = None
    if args.mode != 'reference':
        path = OUT/'external/external.npz'
        audit = json.loads((OUT/'external/audit.json').read_text())
        if (audit['archive_sha256'] != sha256_file(path) or audit['overlapping_shapes'] != 0
                or audit['selection_sha256'] != meta['selection_sha256']):
            raise ValueError('Unverified external shapes')
        with np.load(path, allow_pickle=False) as f:
            if f['betas'].shape != (PAIRS, 2, 10) or not np.all(f['gender'] == 1):
                raise ValueError('Unexpected external templates')
            swaps = torch.from_numpy(f['betas'])
        meta['external_sha256'] = audit['archive_sha256']
    if args.mode == 'generated':
        if not args.checkpoint or not args.generated:
            raise ValueError('Expected checkpoint and token archive')
        meta['model_sha256'] = sha256_file(args.checkpoint)
    net = model_from_checkpoint(torch.load(VQ, map_location='cpu', weights_only=False), torch.device('cpu'))[0]
    normalizer = MotionNormalizerTorchInterX('raw')
    body = BodyModel(bm_fname='body_models/smplx/SMPLX_FEMALE.npz', num_betas=10).eval()
    regions, _ = region_membership()
    gender = torch.ones(1, 2, dtype=torch.long)
    result = []
    archive = args.generated if args.mode == 'generated' else BASE/'motions/val.h5'
    with np.load(directory/'requests.npz', allow_pickle=False) as f, h5py.File(archive) as h:
        if args.mode == 'generated':
            validate_export(h, f, meta, args.checkpoint, args.limit)
        for i, row in enumerate(panel['rows'][:args.limit]):
            name = row['name']
            if f['names'][i] != name:
                raise ValueError('Changed request order')
            beta = torch.from_numpy(f['betas'][i]).view(2, 10)
            length = int(f['lengths'][i])
            stats = {}
            if args.mode == 'generated':
                ids = torch.from_numpy(h['token_ids'][i, 0, :(length+3)//4]).long().unsqueeze(0)
                if not torch.all((ids >= 0) & (ids < 12288)):
                    raise ValueError('Non-motion token')
            else:
                start = (len(h[name]) - length)//2
                raw = to_features(h[name][start:start+length])
                x = torch.nn.functional.pad(normalizer.forward(raw), (0, 0, 0, -length % 4))
                ids = net(x, beta.reshape(1, 20), gender, type='encode')
                if args.mode == 'reference':
                    stats['raw'] = measure(body, raw[0], beta, row['relations'], regions)
            def decode(b):
                return normalizer.backward(net(ids, b.reshape(1, 20), gender, type='decode'))[0, :length]
            native = decode(beta)
            if args.mode == 'generated':
                np.testing.assert_allclose(native.numpy(), h['motions'][i, 0, :length], atol=1e-4, rtol=1e-4)
            stats['native'] = measure(body, native, beta, row['relations'], regions)
            if swaps is not None:
                external = swaps[row['shape_pair']]
                stats['mesh_only'] = measure(body, native, external, row['relations'], regions)
                stats['redecoded'] = measure(body, decode(external), external, row['relations'], regions)
            result.append(dict(name=name, shape_pair=row['shape_pair'], scores=stats))
            if (i+1) % 16 == 0:
                print(args.mode, i+1, flush=True)
    summary = {method: per_clip([item['scores'][method] for item in result]) for method in result[0]['scores']}
    atomic_json(args.out, dict(mode=args.mode, meta=meta, clips=len(result), summary=summary, rows=result))
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'reference', 'reconstruction', 'generated'))
    parser.add_argument('--directory', type=Path, default=OUT/'shape_panel')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--limit', type=int, default=N)
    parser.add_argument('--generated', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze(args.directory)
    elif not args.out or not 0 < args.limit <= N:
        parser.error('Provide a valid --out and --limit')
    else:
        score(args)
