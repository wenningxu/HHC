"""Paired external CHI3D contact diagnostics with frozen Inter-X codecs, CPU only."""
import argparse
import json
import pickle
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from optimization.human_body_prior.body_model.body_model import BodyModel
from tools.eval_vq_interx_reconstruction import model_from_checkpoint, sha256_file
from utils.motion_process import MotionNormalizerTorchInterX
from utils.rotation_conversions import (axis_angle_to_matrix, matrix_to_axis_angle,
                                        matrix_to_rotation_6d, rotation_6d_to_matrix)

CHECKPOINTS = {'MMM8096': 'checkpoints/vq_original_8192/net_best_fid.pth',
               'HHC12288': 'checkpoints/vq_precleanup_raw12288/net_175000.pth'}
THRESHOLDS = (10, 20, 50)


def load_labels(root):
    labels = {}
    for i in (2, 3, 4):
        path = root / 'interaction_labels' / f's0{i}_interaction_contact_signature.json'
        for key, row in json.loads(path.read_text()).items():
            name = f'G{i}_' + key.replace(' ', '_')
            if name in labels:
                raise ValueError(name)
            labels[name] = row
    ids = (root / 'splits/train.txt').read_text().split()
    if len(ids) != len(labels) or set(ids) != set(labels):
        raise ValueError('Label and split identities disagree')
    return labels


def to_features(raw):
    # One common translation for both actors, matching Inter-X first-root coordinates.
    x = torch.from_numpy(raw).float().reshape(len(raw), 56, 2, 3)
    features = torch.zeros(len(raw), 56, 2, 6)
    features[:, :55] = matrix_to_rotation_6d(axis_angle_to_matrix(x[:, :55]))
    features[:, 55, :, :3] = x[:, 55] - x[0, 55, 0]
    return features.reshape(1, len(raw), 672)


def project_low_variance(x, std):
    """Neutralize entire joint rotations with near-constant Inter-X channels."""
    mask = std.reshape(56, 12).amin(1) < 1e-4
    if mask[55]:
        raise ValueError('Translation cannot be projected as a rotation')
    return x.masked_fill(mask.repeat_interleave(12), 0)


def meshes(body, features, betas):
    x = features.reshape(-1, 56, 2, 6).transpose(1, 2).reshape(-1, 56, 6)
    pose = matrix_to_axis_angle(rotation_6d_to_matrix(x[:, :55])).flatten(1)
    mesh = body(root_orient=pose[:, :3], pose_body=pose[:, 3:66], pose_hand=pose[:, 75:],
                pose_jaw=pose[:, 66:69], pose_eye=pose[:, 69:75],
                trans=x[:, 55, :3], betas=betas.repeat(len(x)//2, 1)).v
    if not torch.isfinite(mesh).all():
        raise ValueError('Non-finite geometry')
    return mesh.reshape(-1, 2, 10475, 3).numpy()


def region_minima(vertices, regions, radius):
    # Region boundaries can share vertices. All memberships count.
    trees = [cKDTree(v) for v in vertices]
    pairs = trees[0].sparse_distance_matrix(trees[1], radius, output_type='coo_matrix')
    closest = np.full((75, 75), np.inf)
    for i in regions[:, pairs.row]:
        for j in regions[:, pairs.col]:
            keep = (i >= 0) & (j >= 0)
            np.minimum.at(closest, (i[keep], j[keep]), pairs.data[keep])
    return closest


def compare(closest, target, threshold_mm):
    predicted = closest <= threshold_mm / 1000
    hits = int(np.count_nonzero(predicted & target))
    return [hits, int(predicted.sum()), int(target.sum())]


def summarize(rows, method, threshold):
    counts = np.array([r[method][str(threshold)] for r in rows])
    tp, pred, gt = map(int, counts.sum(0))
    return dict(samples=len(rows), hits=tp, predicted=pred, annotated=gt,
                precision=tp/pred if pred else None, recall=tp/gt, f1=2*tp/(pred+gt),
                mean_sequence_f1=float(np.mean(2*counts[:, 0]/(counts[:, 1]+counts[:, 2]))))


def region_membership():
    with open('body_models/flickrci3ds_r75_rid_to_smplx_vid.pkl', 'rb') as f:
        parts = pickle.load(f)
    membership = [[] for _ in range(10475)]
    for region, vids in parts.items():
        for vid in vids:
            membership[vid].append(region)
    if set(parts) != set(range(75)) or not all(membership):
        raise ValueError('Unexpected R75 topology')
    regions = np.full((max(map(len, membership)), len(membership)), -1, dtype=int)
    for vid, ids in enumerate(membership):
        regions[:len(ids), vid] = ids
    return parts, regions


@torch.inference_mode()
def run(root, limit=None, isolate=False):
    labels = load_labels(root)
    parts, regions = region_membership()
    body = BodyModel(bm_fname='body_models/smplx/SMPLX_NEUTRAL.npz', num_betas=10).eval()
    models = {k: model_from_checkpoint(torch.load(p, map_location='cpu', weights_only=False),
                                      torch.device('cpu'))[0] for k, p in CHECKPOINTS.items()}
    norm = MotionNormalizerTorchInterX('raw')
    methods = ['reference', *models, *(k + '_projected' for k in models)]
    if isolate:
        methods = ['reference', 'HHC12288_projected', 'pred_translation_only',
                   'pred_rotation_only', 'pred_local_only']
    results = []
    with h5py.File(root / 'motions/chi3d-shape.h5') as h:
        if set(h) != set(labels):
            raise ValueError('Motion IDs differ from labels')
        for name in sorted(labels)[:limit]:
            label = labels[name]
            frame = label['fr_id']
            raw = h[name][:]
            if not 0 <= frame < len(raw):
                raise ValueError(f'{name}: invalid key frame')
            signature = label['smplx_signature']
            target = np.zeros((75, 75), dtype=bool)
            for (a, b), (u, v) in zip(signature['region_id'], signature['vertex_id'], strict=True):
                if u not in parts[a] or v not in parts[b]:
                    raise ValueError(f'{name}: region mismatch')
                target[a, b] = True
            if not target.any():
                raise ValueError(f'{name}: empty annotation')
            betas = torch.from_numpy(np.load(root / 'betas' / f'{name[1]}.npy')).float()
            x = to_features(raw)
            padded = torch.nn.functional.pad(norm.forward(x), (0, 0, 0, (-len(raw)) % 4))
            frames = [x[0, frame]]
            # CHI3D provides neutral geometry. Average over both binary decoder codes per actor.
            gender = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
            shape = betas.reshape(1, 20)
            projected = project_low_variance(padded, norm.motion_std)
            for inputs in ([projected] if isolate else [padded, projected]):
                for model in ([models['HHC12288']] if isolate else models.values()):
                    codes = model(inputs, shape, gender[:1], type='encode')
                    decoded = model(codes.expand(4, -1, -1).contiguous(), shape.expand(4, -1),
                                    gender, type='decode')
                    frames.append(norm.backward(decoded[:, frame]).mean(0))
            row = dict(name=name, fr_id=frame, annotations=len(signature['region_id']))
            if isolate:
                # These oracle substitutions attribute failure. They are not codec outputs.
                gt, pred = [f.reshape(56, 12) for f in (frames[0], frames[-1])]
                frames = [gt, pred, torch.cat([gt[:55], pred[55:]]),
                          torch.cat([pred[:55], gt[55:]]),
                          torch.cat([gt[:1], pred[1:55], gt[55:]])]
                row['translation_error_mm'] = (pred[-1]-gt[-1]).view(2, 6)[:, :3].norm(dim=1).mul(1000).tolist()
                rot = rotation_6d_to_matrix(torch.stack([pred, gt])[:, :55].reshape(2, 55, 2, 6))
                angle = torch.acos((((rot[0] * rot[1]).sum((-2,-1))-1)/2).clamp(-1, 1)).rad2deg()
                row['root_deg'] = float(angle[0].mean())
                row['local_body_deg'] = float(angle[1:22].mean())
            z = padded[0, :len(raw)].view(-1, 56, 12).abs()
            row['frames'] = len(raw)
            row['max_abs_z'] = float(z.max())
            row['above_10_by_joint'] = (z > 10).sum((0, 2)).tolist()
            for method, pair in zip(methods, meshes(body, torch.stack(frames), betas), strict=True):
                d = region_minima(pair, regions, max(THRESHOLDS)/1000)
                row[method] = {str(t): compare(d, target, t) for t in THRESHOLDS}
            results.append(row)
            if len(results) % 50 == 0:
                print(len(results), flush=True)
    summary = {}
    for group in ['all', 'G2', 'G3', 'G4']:
        rows = [r for r in results if group == 'all' or r['name'].startswith(group + '_')]
        if rows:
            summary[group] = {m: {str(t): summarize(rows, m, t) for t in THRESHOLDS} for m in methods}
    return dict(protocol='CHI3D official train, full-motion reconstruction, annotated fr_id, directed R75',
                projected_joints=torch.where(norm.motion_std.view(56, 12).amin(1)<1e-4)[0].tolist(),
                decoder='mean of four binary gender combinations in 6D feature space, then neutral SMPL-X',
                checkpoints={k: sha256_file(p) for k, p in CHECKPOINTS.items()},
                counts_order=['hits', 'predicted', 'annotated'], summary=summary, rows=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/home/wenning/projects/MMM/dataset/chi3d'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--isolate', action='store_true', help='Oracle channel replacements, HHC projected only')
    args = parser.parse_args()
    report = run(args.root, args.limit, args.isolate)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(report['summary']['all'])
