"""Paired CPU probe of InterHuman train and validation masked-token prediction."""
import argparse
import json
import sys
from types import SimpleNamespace
from pathlib import Path

import clip
import numpy as np
import torch
from torch.utils.data import default_collate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset.interhuman_smpl_canonical import CanonicalMGTData, tokenize_batch
from models.mgt_interhuman_smpl import SMPLMGT
from models.mgt_interhuman_smpl_cfg import configure_conditioning
from models.vqvae_interhuman_smpl_raw import NativeSMPLFK, VQSMPLRaw
from utils.hhc_cpu_text_cache import encode_text_cpu_float32
from utils.motion_masks import sample_historical_mmm_corruption_with_kinematic_ratios
from utils.runtime import generate_src_mask

ROOT = Path('output')
DATA = Path('dataset/interhuman_smpl_interx_layout_v1_20261004')
SPEC = ROOT / 'vq_hhc_canonical_floor16_seed123_20261211/mgt_vq_spec_best235k.json'
SEED = 20261223


def panel(split, size, clip_model, vq, mean, std):
    data = CanonicalMGTData(DATA, split)
    indices = np.random.default_rng(SEED).choice(len(data), size, replace=False)
    samples = default_collate([data[int(i), SEED + j] for j, i in enumerate(indices)])
    y, lengths, texts, beta = tokenize_batch(samples, vq, NativeSMPLFK(), mean, std, 'cpu', floor=True)
    g, w = encode_text_cpu_float32(clip_model, texts)
    valid = generate_src_mask(76, lengths)[:, :, None].expand_as(y)
    corrupted, mask, _, _ = sample_historical_mmm_corruption_with_kinematic_ratios(
        y, valid, 12288, pkeep=.5, generator=torch.Generator().manual_seed(SEED))
    if (mask & ~valid).any() or not torch.equal(corrupted == 12290, mask):
        raise ValueError('Mask leaked into padding or END')
    return [data.ids[i] for i in indices], (corrupted, y, mask, lengths, beta, g, w)


def evaluate(model, inputs, shift):
    x, y, mask, lengths, beta, g, w = inputs
    g, w = g.roll(shift, 0), w.roll(shift, 0)
    counts = torch.zeros(2, 3, dtype=torch.float64)
    for start in range(0, len(x), 8):
        b = slice(start, start+8)
        attention = generate_src_mask(76, lengths[b]+1)
        logits = model.forward_function(x[b], g[b], attention, word_emb=w[b], betas=beta[b],
                                        gender=torch.ones(len(g[b]), 2, dtype=torch.long))
        for part in range(2):
            support = mask[b, :, part]
            z, t = logits[:, :, part][support], y[b, :, part][support]
            loss = torch.nn.functional.cross_entropy(z, t, reduction='sum')
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite masked NLL')
            counts[part] += torch.tensor([len(t), (z.argmax(-1) == t).sum(), loss], dtype=torch.float64)
    return {k: dict(tokens=int(n), correct=int(c), accuracy=c/n, nll=loss/n)
            for k, (n, c, loss) in zip(['body', 'root', 'pooled'], [*counts.tolist(), counts.sum(0).tolist()])}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    parser.add_argument('--size', type=int, default=64)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.size < 2:
        parser.error('Need at least two captions')
    spec = json.loads(SPEC.read_text())
    frozen = torch.load(spec['checkpoint'], map_location='cpu', weights_only=False)
    if frozen['step'] != 235000 or frozen['manifest']['contract']['data_policy'] != 'canonical_floor16':
        raise ValueError('Expected the floor16 step 235000 checkpoint')
    vq = VQSMPLRaw(SimpleNamespace(nb_code=12288, mu=.99)).requires_grad_(False).eval()
    vq.load_state_dict(frozen['net'], strict=True)
    mean, std = frozen['mean'].float(), frozen['std'].float()
    del frozen
    text_model, _ = clip.load('ViT-B/32', device='cpu', jit=False)
    panels = {s: panel(s, args.size, text_model.eval(), vq, mean, std) for s in ('train', 'val')}
    del text_model
    if set(panels['train'][0]) & set(panels['val'][0]):
        raise ValueError('Overlapping panel IDs')
    net = configure_conditioning(SMPLMGT(vq), 'matched', sampling=True).eval()
    report = dict(seed=SEED, protocol='CPU fp32, online floor16 crop, historical corruption, masked only',
                  vq=spec, ids={s: v[0] for s, v in panels.items()}, results={})
    for path in args.checkpoints:
        state = torch.load(path, map_location='cpu', weights_only=False)
        missing, extra = net.load_state_dict(state['model'], strict=False)
        if extra or set(missing) != {f'trans_base.vqvae.{k}' for k in vq.state_dict()}:
            raise ValueError(f'Not an exact MGT checkpoint: {path}')
        row = dict(step=state['step'])
        del state
        for split, (_, inputs) in panels.items():
            row[split] = {name: evaluate(net, inputs, shift) for name, shift in [('paired', 0), ('rolled', 1)]}
            print(str(path), split, row[split]['paired']['pooled'], flush=True)
        report['results'][str(path)] = row
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
