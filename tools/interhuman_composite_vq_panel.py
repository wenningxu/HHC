"""Recompute unaligned FK reconstruction metrics on the fixed composite VQ validation panel."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.interhuman_composite import CompositeVQ128, CompositeWindows
from models.vqvae_interhuman_single import fk_layout
from models.vqvae_interhuman_smpl_raw import NativeSMPLFK
from utils.rotation_conversions import rotation_6d_to_matrix


def rotations(x):
    return rotation_6d_to_matrix(x[:, :, 1:20].double().reshape(-1, 6))


def contact(joints):
    return torch.cdist(joints[0, 0], joints[0, 1]).amin((-1, -2)) <= .1


@torch.inference_mode()
def measure(run, data_root, step):
    state = torch.load(run / f'step{step}.pth', map_location='cpu', weights_only=False)
    chosen = torch.load(run / ('best_fid.pth' if step == 170000 else 'latest.pth'),
                        map_location='cpu', weights_only=False)
    if (chosen['step'] != step or state['step'] != step or
            not all(torch.equal(v, chosen['net'][k]) for k, v in state['net'].items())):
        raise ValueError('Selection and saved model disagree')
    del chosen
    model = CompositeVQ128(SimpleNamespace(nb_code=12288, mu=.99)).eval()
    model.load_state_dict(state['net'], strict=True)
    fk = NativeSMPLFK()
    mean, std = state['mean'], state['std']
    data = CompositeWindows(data_root, 'val', fk, window=None, stats=(mean, std), augment=False, floor=True)
    if data.ids[:480] != json.loads((run / 'validation_panel.json').read_text())['ids'] or len(data.ids) < 480:
        raise ValueError('Invalid validation panel')
    codes, angles, distances = [], [], []
    sse = frames = slip = feet = tp = fp = fn = 0
    for x, beta in zip(data.motions[:480], data.betas[:480], strict=True):
        beta = beta[None]
        ids = model.encode(data.normalize(x)[None])
        codes.append(ids.flatten())
        pred = fk_layout((model.decode(ids, beta) * std + mean)[..., :270]).reshape(1, -1, 23, 12)
        gt = fk_layout(x[..., :270]).reshape(1, -1, 23, 12)
        cosine = ((rotations(pred) * rotations(gt)).sum((-1, -2)) - 1) / 2
        angles.append(torch.acos(cosine.clamp(-1, 1)))
        g, h = torch.stack(fk(gt, beta), 1), torch.stack(fk(pred, beta), 1)
        error = (h - g).double()
        distances.append(error.norm(dim=-1).reshape(-1, 22))
        sse += float(error.square().sum())
        frames += error.numel() // 66
        a, c = contact(g), contact(h)
        tp += int((a & c).sum())
        fp += int((~a & c).sum())
        fn += int((a & ~c).sum())
        a, c = g[:, :, :, [7, 10, 8, 11]], h[:, :, :, [7, 10, 8, 11]]
        mask = ((a.diff(dim=2).square().sum(-1) < .001) &
                (a[:, :, :-1, :, 1] < torch.tensor([.12, .05, .12, .05])))
        slip += float(c.diff(dim=2)[..., [0, 2]].norm(dim=-1)[mask].sum())
        feet += int(mask.sum())
    d = torch.cat(distances) * 1000
    tokens = torch.cat(codes)
    counts = torch.bincount(tokens, minlength=12288).double()
    prob = counts[counts > 0] / len(tokens)
    return dict(step=step, device='cpu', protocol='training panel 480, native FK Y-up including last frame, unaligned',
                person_frames=frames, tokens=len(tokens), distinct_codes=len(prob),
                pooled_perplexity=float(torch.exp(-(prob * prob.log()).sum())),
                local19_deg=float(torch.cat(angles).mean().rad2deg()), full_mpjpe_mm=float(d.mean()),
                body_nonroot_mm=float(d[:, 1:].mean()), root_mm=float(d[:, 0].mean()),
                coord_rmse_mm=1000 * (sse / (frames * 66)) ** .5, slip_mm_frame=1000 * slip / feet,
                contact_proxy_f1=2 * tp / (2 * tp + fp + fn))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('output/vq_hhc_composite128_floor16_seed123_20261221'))
    parser.add_argument('--data', type=Path, default=Path('dataset/interhuman_smpl_interx_layout_v1_20261004'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads((args.run / 'latest.receipt.json').read_text())
    if receipt['step'] != 300000 or receipt['sha256'] != hashlib.sha256((args.run / 'latest.pth').read_bytes()).hexdigest():
        raise ValueError('Final checkpoint failed verification')
    args.out.mkdir(parents=True, exist_ok=True)
    for step in (170000, 300000):
        result = measure(args.run, args.data, step)
        (args.out / f'usage{step}.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(step, result['person_frames'], result['full_mpjpe_mm'])
