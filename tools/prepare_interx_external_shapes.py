"""Prepare evaluation-only SMPL-X fits for Inter-X, from InterHuman train SMPL parameters."""
import argparse
import json
from pathlib import Path
import pickle
import sys

import h5py
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist, pdist
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset.interhuman_smpl_pair import body192_from_motion
from tools.audit_interx_shape_overlap import shapes
from tools.collect_humanml3d_amass_smplx_donors import (
    atomic_json, atomic_npz, canonical_shape_id, numpy_value, obj_vertices, sha256_file,
)
from tools.prepare_humanml3d_amass_shape_transfer import transfer_config, write_obj
from tools.reconstruct_interhuman_raw_body import load_model

DATA = ROOT / 'dataset/interhuman_smpl_interx_layout_v1_20261004'
MAPPING = Path('/home/wenning/projects/prosepose/essentials/body_model_utils/smpl_to_smplx.pkl')
MODEL = ROOT / 'body_models'
SEED = 20261223
PAIRS = 16


def choose_pairs(ids, fetch, count, seed):
    if len(set(ids)) != len(ids):
        raise ValueError('Repeated source clip')
    seen, records = set(), []
    for name in np.random.default_rng(seed).permutation(sorted(ids)):
        beta = fetch(str(name))
        if beta is None:
            continue
        if beta.shape != (2, 10) or not np.isfinite(beta).all():
            raise ValueError('Invalid source coefficients')
        keys = [canonical_shape_id('female', b) for b in beta]
        if (np.any(np.linalg.norm(beta, axis=1) == 0) or len(set(keys)) < 2 or seen.intersection(keys)):
            continue
        seen.update(keys)
        records.append((str(name), keys, beta.copy()))
        if len(records) == count:
            return records
    raise ValueError('Not enough distinct nonzero coefficients')


@torch.inference_mode()
def prepare(out):
    # The archive's neutral metadata differs from its actual FK convention. Verify the
    # template by reconstructing all stored joints in the original world coordinates.
    smpl = load_model()
    train = DATA / 'split/train.txt'
    records = []
    with h5py.File(DATA / 'motions.h5') as h:
        selected = choose_pairs(train.read_text().split(),
                                lambda key: h[key]['betas'][:] if key in h else None, PAIRS, SEED)
        for key, keys, beta in selected:
            row = h[key]
            f = body192_from_motion(torch.from_numpy(row['motion30'][:]), torch.from_numpy(beta), smpl)
            joints = f[..., :66].reshape(2, -1, 22, 3).permute(1, 2, 0, 3).reshape(-1, 22, 6)
            delta = (joints - torch.from_numpy(row['joints30'][:])).reshape(-1, 3)
            error_mm = float(delta.norm(dim=-1).max() * 1000)
            if not np.isfinite(error_mm) or error_mm > .01:
                raise ValueError(f'Incompatible SMPL source {key}: {error_mm} mm')
            meshes = smpl.v_template + torch.einsum('vci,bi->bvc', smpl.shapedirs[..., :10], torch.from_numpy(beta))
            for name, vertices in zip(keys, meshes):
                write_obj(out / 'meshes' / (name + '.obj'), vertices.numpy(), smpl.faces)
            records.append(dict(clip=key, ids=keys, max_fk_error_mm=error_mm,
                                source_gender_metadata=json.loads(row.attrs['source_gender'])))
    config = transfer_config(out / 'meshes', out / 'fitted', MAPPING, MODEL, 'female', 1)
    config['use_cuda'] = False
    atomic_json(out / 'fit.yaml', config)
    files = [MAPPING, MODEL/'smpl/SMPL_FEMALE.pkl', MODEL/'smplx/SMPLX_FEMALE.npz', train, out/'fit.yaml']
    info = dict(seed=SEED, pairs=records, template='female', hashes={str(p): sha256_file(p) for p in files})
    atomic_json(out / 'selection.json', info)
    print('Prepared', len(records), 'pairs. Maximum FK error (mm)', max(r['max_fk_error_mm'] for r in records))


def seen_panel():
    main = ROOT / 'dataset/interx'
    extra = ROOT / 'dataset/interx_shape_ssp62_physical_full6238_reviewfiltered_20260930'
    train = set((main/'splits/train.txt').read_text().split())
    added = set((extra/'splits/train.txt').read_text().split()) - train
    people = {b for pair in shapes(main, train) + shapes(extra, added) for b in pair}
    if len(people) != 180:
        raise ValueError('Training shape inventory changed')
    return np.array([b[1:] for b in sorted(people) if b[0] == 'female'], dtype=np.float32)


def verify_released_positions(records, out):
    maximum = 0.
    model = load_model()
    with h5py.File(DATA/'motions.h5') as h:
        for row in records:
            clip = row['clip']
            beta = h[clip]['betas'][:]
            xyz = h[clip]['joints30'][:].reshape(-1, 22, 2, 3)
            for i, key in enumerate(row['ids']):
                if key != canonical_shape_id('female', beta[i]):
                    raise ValueError('Source identity changed')
                vertices = model.v_template + torch.einsum('vci,i->vc', model.shapedirs[..., :10],
                                                            torch.from_numpy(beta[i]))
                np.testing.assert_allclose(obj_vertices(out/'meshes'/f'{key}.obj'), vertices.numpy(), atol=1e-7)
                path = ROOT/'dataset/interhuman_official/motions_processed'/f'person{i+1}'/f'{clip}.npy'
                released = np.load(path, allow_pickle=False)[:, :66].reshape(-1, 22, 3)
                if released.shape != xyz[:, :, i].shape or not np.isfinite(released).all():
                    raise ValueError('Unexpected released joint arrays')
                maximum = max(maximum, float(np.linalg.norm(released - xyz[:, :, i], axis=-1).max() * 1000))
    if maximum > .01:
        raise ValueError('Native coordinates disagree with released joint positions')
    return maximum


def audit(out):
    info = json.loads((out / 'selection.json').read_text())
    if any(sha256_file(Path(p)) != sha for p, sha in info['hashes'].items()):
        raise ValueError('Transfer inputs changed')
    keys = [k for pair in info['pairs'] for k in pair['ids']]
    if len(set(keys)) != PAIRS * 2 or set(keys) != {p.stem for p in (out/'fitted').glob('*.pkl')}:
        raise ValueError('Incomplete transfer')
    max_error = verify_released_positions(info['pairs'], out)
    with MAPPING.open('rb') as stream:
        mapping = csr_matrix(pickle.load(stream, encoding='latin1')['matrix'])
    if mapping.shape != (10475, 6890) or not np.allclose(mapping.sum(axis=1), 1, atol=1e-6):
        raise ValueError('Invalid correspondence')
    betas, rmse = [], []
    for k in keys:
        with (out / 'fitted' / (k + '.pkl')).open('rb') as stream:
            fitted = pickle.load(stream)
        beta = numpy_value(fitted['betas'])
        target = numpy_value(fitted['vertices'])
        source = obj_vertices(out / 'meshes' / (k + '.obj'))
        if beta.shape != (1, 10) or target.shape != (1, 10475, 3) or source.shape != (6890, 3):
            raise ValueError('Unexpected fit layout')
        rmse.append(float(np.sqrt(np.mean(np.sum((mapping @ source - target[0]) ** 2, axis=-1)))))
        betas.append(beta[0])
    beta = np.array(betas, dtype=np.float32)
    if not np.isfinite(beta).all() or not np.isfinite(rmse).all() or max(rmse) > .01:
        raise ValueError(f'Failed SSP-style 10 mm fit check: {rmse}')
    train = seen_panel()
    nearest = cdist(beta, train).min(axis=1)
    if min(pdist(beta)) == 0 or min(nearest) == 0:
        raise ValueError('Repeated fitted or training shape')
    target = out / 'external.npz'
    atomic_npz(target, betas=beta.reshape(PAIRS, 2, 10), gender=np.ones((PAIRS, 2), dtype=np.int64))
    summary = dict(seed=SEED, source='InterHuman train', pairs=PAIRS, template='female',
                   max_fk_error_mm=max(r['max_fk_error_mm'] for r in info['pairs']),
                   max_released_joint_error_mm=max_error, selection_sha256=sha256_file(out/'selection.json'),
                   fit_rmse_mm_min_median_max=np.percentile(np.array(rmse) * 1000, [0, 50, 100]).tolist(),
                   within_panel_min_l2=float(min(pdist(beta))), same_template_training_shapes=len(train),
                   nearest_train_l2_min_median_max=np.percentile(nearest, [0, 50, 100]).tolist(),
                   overlapping_shapes=int((nearest == 0).sum()), archive_sha256=sha256_file(target))
    atomic_json(out/'audit.json', summary)
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'audit'))
    parser.add_argument('--out', type=Path, default=ROOT / 'output/revision_20261223/external')
    args = parser.parse_args()
    if args.mode == 'prepare':
        args.out.mkdir(parents=True, exist_ok=False)
        prepare(args.out)
    else:
        audit(args.out)
