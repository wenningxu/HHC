"""Fixed 50k December ablation. CPU-only zero-shape validation, never opens test requests."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import clip
import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset.interhuman_fair_requests import InterHumanValidationRequestDataset, canonical_sha256
from dataset.interhuman_generated_h5 import (
    MEAN_SHA256, STD_SHA256, InterHumanGeneratedH5Dataset, mm_repeat_seed, sha256_file,
)
from models.mgt_interhuman_smpl import SMPLMGT
from models.mgt_interhuman_smpl_cfg import configure_conditioning
from models.vqvae_interhuman_smpl_raw import VQSMPLRaw
from tools.export_hhc_mgt_train_prior_validation_cloud import TrainPriorScorer
from tools.hhc_text_only_formal_contract import VAL_REQUEST_SHA
from tools.reconstruct_interhuman_raw_body import load_model

MANIFEST = Path('output/interhuman_validation_requests/manifest.json')
VQ = Path('output/vq_hhc_canonical_floor16_seed123_20261211/best_fid.pth')
BATCH = 8
VAL_MANIFEST_SHA = '126ba660e93fdc8def48cdfbedd1fe98f8880169755986dc413fcb351aaf39d2'
EXPECTED = {
    'historical': '4b017750af001573a8d8a503f37469705eb52bb697c27a0382fecba1e72345ba',
    'matched': '2780cd8032b468aa96be97a24aabd18ac78bf40ab9a964eece3239672107dd87',
}


def training_hash(record, arm):
    contract = record['contract']
    if canonical_sha256(contract) != record['contract_sha256']:
        raise ValueError('Training manifest integrity error')
    if arm == 'historical':
        # Resumed runs retain their initial manifest. The Dec 12 run extended
        # 40k to 300k and omitted four legacy provenance fields when resuming.
        if (contract['steps'] != 40000 or contract['requests'][str(MANIFEST)] != VAL_MANIFEST_SHA):
            raise ValueError('Not the original 40k manifest')
        old = {'sources', 'data_policy_sources', 'data_sha256', 'requests'}
        contract = dict({k: v for k, v in contract.items() if k not in old}, steps=300000)
    digest = canonical_sha256(contract)
    if digest != EXPECTED[arm]:
        raise ValueError('Unexpected training parameters')
    return digest


def build_scorer(checkpoint, data, arm):
    record = json.loads((checkpoint.parent / 'training_manifest.json').read_text())
    contract = record['contract']
    if (contract['conditioning_arm'] != arm or contract['seed'] != 114514 or
            contract['data_policy'] != 'canonical_aug' or not contract['tokenize_floor'] or
            contract['vq_step'] != 235000 or Path(contract['vq_checkpoint']).resolve() != VQ.resolve() or
            sha256_file(MANIFEST) != VAL_MANIFEST_SHA):
        raise ValueError('Incompatible training run')
    frozen = torch.load(VQ, map_location='cpu', weights_only=False)
    if frozen['step'] != 235000 or frozen['manifest']['contract']['data_policy'] != 'canonical_floor16':
        raise ValueError('Unexpected VQ')
    vq = VQSMPLRaw(SimpleNamespace(nb_code=12288, mu=.99)).eval().requires_grad_(False)
    vq.load_state_dict(frozen['net'], strict=True)
    mean, std = frozen['mean'].float(), frozen['std'].float()
    del frozen
    net = SMPLMGT(vq)
    weights = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if weights['step'] != 50000 or weights['contract_sha256'] != training_hash(record, arm):
        raise ValueError('Expected the 50k checkpoint from this run')
    missing, extra = net.load_state_dict(weights['model'], strict=False)
    if extra or set(missing) != {f'trans_base.vqvae.{k}' for k in vq.state_dict()}:
        raise ValueError('MGT architecture mismatch')
    del weights
    configure_conditioning(net, arm, sampling=True).eval().requires_grad_(False)
    text_model, _ = clip.load('ViT-B/32', device='cpu', jit=False)
    zeros = {r['identifier']: np.zeros((2, 10), dtype=np.float32) for r in data.requests}
    # This initializer accepts explicit betas. It never loads the native shape archive.
    return TrainPriorScorer(net, vq, mean, std, text_model.eval(), None, None,
                            data.adapter, load_model(), 'cpu', 'cpu', zeros)


@torch.inference_mode()
def generate(arm, checkpoint, out):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_available():
        raise RuntimeError('Set CUDA_VISIBLE_DEVICES to an empty string for this CPU export')
    data = InterHumanValidationRequestDataset(MANIFEST)
    if len(data) != 480 or data.payload['request_sha256'] != VAL_REQUEST_SHA:
        raise ValueError('Expected the original validation panel')
    metadata = dict(method='hhc_native_smpl_mgt', is_formal_test=False, shape_policy='zero',
                    gt_shape_used=False, conditioning_arm=arm, selection='fixed_50000', contract_sha256=EXPECTED[arm],
                    mgt_step=50000, vq_step=235000, mgt_checkpoint_sha256=sha256_file(checkpoint),
                    vq_checkpoint_sha256=sha256_file(VQ), exporter_sha256=sha256_file(Path(__file__)),
                    sampling_steps=50, cfg=3.5, temperature=.5, device='cpu', precision='float32',
                    sampling_seed='mm_repeat_seed(request.sample_seed,0)', batch_size=BATCH)
    model = build_scorer(checkpoint, data, arm)
    out.mkdir(parents=True, exist_ok=False)
    tmp = out/'generations.partial.h5'
    path = out/'generations.h5'
    start = time.monotonic()
    with h5py.File(tmp, 'x') as h:
        h.attrs.update(schema='interhuman_fair_generation_v1', status='running', split='val',
                       request_file_sha256=data.manifest['request']['sha256'],
                       request_content_sha256=VAL_REQUEST_SHA, normalization_mean_sha256=MEAN_SHA256,
                       normalization_std_sha256=STD_SHA256, metadata=json.dumps(metadata, sort_keys=True))
        for key, field in [('names', 'identifier'), ('texts', 'caption')]:
            h.create_dataset(key, data=[r[field] for r in data.requests], dtype=h5py.string_dtype('utf-8'))
        h.create_dataset('lengths', data=[r['processed_length'] for r in data.requests], dtype=np.int64)
        for key in ('motion1', 'motion2'):
            h.create_dataset(key, (480, 300, 262), dtype=np.float32, chunks=(1, 300, 262), compression='lzf')
        print('Initialized CPU zero-shape export', arm, flush=True)
        for begin in range(0, len(data), BATCH):
            requests = data.requests[begin:begin+BATCH]
            predicted = model.generate(requests, [mm_repeat_seed(r['sample_seed'], 0) for r in requests], steps=50)
            if predicted.shape != (BATCH, 300, 524) or not torch.isfinite(predicted).all():
                raise ValueError('Invalid generated batch')
            h['motion1'][begin:begin+BATCH] = predicted[..., :262].numpy()
            h['motion2'][begin:begin+BATCH] = predicted[..., 262:].numpy()
            h.attrs['generated'] = begin+BATCH
            h.flush()
            print(json.dumps(dict(generated=begin+BATCH, elapsed_s=time.monotonic()-start)), flush=True)
        if (sha256_file(checkpoint) != metadata['mgt_checkpoint_sha256'] or
                sha256_file(VQ) != metadata['vq_checkpoint_sha256'] or torch.cuda.is_initialized()):
            raise RuntimeError('Model changed or unexpected CUDA initialization')
        h.attrs['status'] = 'complete'
    verified = InterHumanGeneratedH5Dataset(tmp, data.request_path, request_entry=data.manifest['request'], formal=False)
    verified.close()
    tmp.rename(path)
    print(path, sha256_file(path), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=('historical', 'matched'))
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    generate(args.arm, args.checkpoint, args.out)
