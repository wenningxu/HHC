"""CPU action-to-text pilot. No access to CHI3D motions, betas, timing or signatures."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = {
    'Grab': 'One person grabs the other person.',
    'Handshake': 'Two people shake hands with each other.',
    'Hit': 'One person hits the other person.',
    'HoldingHands': 'Two people hold hands.',
    'Hug': 'Two people hug each other.',
    'Kick': 'One person kicks the other person.',
    'Posing': 'Two people pose together for a photo.',
    'Push': 'One person pushes the other person.',
}
FRAMES = 100


def hhc():
    sys.path.insert(0, str(ROOT))
    import clip
    from tools.export_hhc_official_interx import load_models
    from utils.motion_process import MotionNormalizerTorchInterX
    args = SimpleNamespace(vq_checkpoint='checkpoints/vq_precleanup_raw12288/net_175000.pth',
        checkpoint='output/t2i_trans/2026-09-07-11-49-54_hhc_historical_paper_mask_no_mgt_shape_pilot50k_seed114514_v4/model-000300000-0.3973.ckpt',
        vq_contract='precleanup_raw12288', mgt_contract='historical_mmm', mgt_shape=False,
        inference_conditioning_contract='paper_text_cfg')
    vq, model, text = load_models(args, torch.device('cpu'))
    features = text(clip.tokenize(list(PROMPTS.values()), truncate=True))
    length = torch.full((len(PROMPTS),), FRAMES)
    beta = torch.zeros(len(PROMPTS), 20)
    gender = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    normalize = MotionNormalizerTorchInterX('raw')

    def sample():
        codes = model(*features, type='sample_intra_cas', betas=beta, gender=gender[:1].expand(len(beta), -1),
                      m_length=length, rand_pos=True, CFG=3.5, max_steps=50, temperature=.5,
                      confidence_noise_scale=.25, confidence_noise_scope='root')
        outputs = []
        for row in codes:
            tokens = row[:FRAMES//4].expand(4, -1, -1).contiguous()
            decoded = vq(tokens, beta[:4], gender, type='decode')
            outputs.append(normalize.backward(decoded).mean(0))
        return torch.stack(outputs)
    return sample


def intermask():
    repo = ROOT.parent / 'InterMask'
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    from tools_export_official_interx import load_models
    from models.vq.quantizer import QuantizeEMAReset
    from unittest.mock import patch

    def cpu_reset(layer):
        # The released initializer forces the temporary zero buffer onto CUDA.
        layer.init = False
        layer.code_sum = layer.code_count = None
        layer.register_buffer('codebook', torch.zeros(layer.nb_code, layer.code_dim))

    with patch.object(QuantizeEMAReset, 'reset_codebook', cpu_reset):
        vq, model, _ = load_models(torch.device('cpu'), 'checkpoints', 'trans_default', 'vq_default')
    lengths = torch.full((len(PROMPTS),), FRAMES//4)

    def sample():
        codes = model.generate(list(PROMPTS.values()), lengths, 20, 2., temperature=1., topk_filter_thres=.9)
        people = [vq.forward_decoder(x.unsqueeze(-1)) for x in codes.chunk(2, dim=1)]
        return torch.cat(people, dim=-1).reshape(len(PROMPTS), FRAMES, 672)
    return sample


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=('hhc', 'intermask'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1234, 1235, 1236])
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    torch.manual_seed(1234)
    generate = hhc() if args.method == 'hhc' else intermask()
    for seed in args.seeds:
        path = out / f'{args.method}_{seed}.npz'
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        motion = generate().cpu().numpy()
        if motion.shape != (len(PROMPTS), FRAMES, 672) or not np.isfinite(motion).all():
            raise ValueError('Invalid generated motion')
        with path.open('xb') as f:
            np.savez_compressed(f, motion=motion, prompts=json.dumps(PROMPTS), seed=seed, method=args.method)
        print(path, flush=True)


if __name__ == '__main__':
    main()
