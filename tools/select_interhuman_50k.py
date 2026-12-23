"""Select only between the December zero-shape 50k validation runs.

Run on Edmond with GPUs hidden. The two candidates must have complete exports.
Neither the historical five-candidate study nor its receipts are used here.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.check_interhuman_paired_fid import fid
from tools.hhc_text_only_formal_contract import VAL_REQUEST_SHA, file_sha, read_json, record, require

ROOT = Path('output/revision_20261223')
COMMON = ROOT / 'common_val'
SELECTION = ROOT / 'zero_50k_selection.json'
MODELS = {
    'historical': Path('output/hhc_mgt_floor16_vq235k_historical_40k_20261212/best_fid.pth'),
    'matched': Path('output/hhc_mgt_floor16_vq235k_matched_50k_gpu0_20261223/latest.pth'),
}
PINS = {
    COMMON/'baselines.json': '2f33368311b917658e78e63b9319420eed394bb911b72ba9bbfb1167ef183dc2',
    Path('tools/interhuman_common_length_val.py'): 'ac0ba2d38d9d64ac5b68c489f99af04d843eea13035a58013a8692b9dedf269b',
    Path('tools/interhuman_text_only_val_20261223.py'): 'a1c05790cb0b476b193d99df971dbcff2261790e56f684ce83360bddf22811cf',
    Path('tools/check_interhuman_paired_fid.py'): '45f2f9a9b7f9566e0c9e43fc89c4297c619fbefd5c16ca8f308e7277e90754e9',
    MODELS['historical']: '806935515dba5fcb4c0fbc1ccfa96189481b9d273591a27a1062542268b2a19b',
    Path('output/vq_hhc_canonical_floor16_seed123_20261211/best_fid.pth'):
        'ab19821c24305d5a48ba774b52eb95ad486ffb3e720352aa77169baa1c000b8e',
}
RULE = 'min_common_prefix_val480_fid_at_fixed_50000; exact tie retains historical'


def winner(candidates):
    require(set(candidates) == set(MODELS), 'Both and only the two 50k arms are required')
    scores = {arm: row['common_fid'] for arm, row in candidates.items()}
    require(all(math.isfinite(v) and v >= 0 for v in scores.values()), 'Invalid selection FID')
    return min(scores, key=lambda arm: (scores[arm], arm))


def verify_scores(arm, report, arrays, baseline, reference):
    key = 'hhc_' + arm
    for name in ('scorer_sha256', 'request_sha256', 'cache_sha256', 'removed_frames_histogram', 'protocol'):
        require(report[name] == baseline[name], 'Inconsistent validation: ' + name)
    require(report['split'] == 'val' and report['is_formal_test'] is False
            and report['samples'] == 480 and report['request_sha256'] == VAL_REQUEST_SHA,
            'Expected frozen 480-row validation')
    for k in ('GT', 'native_GT', 'text'):
        require(np.array_equal(arrays[k], reference[k]), 'Different reference embeddings: ' + k)
    result = {}
    for method, prefix in [('common', ''), ('native', 'native_')]:
        rows = report[method+'_metrics']
        require(set(rows) == {key} and rows[key]['samples'] == 480, 'Wrong candidate or size')
        pred = arrays[prefix+key]
        require(pred.shape == (480, 512), 'Missing embeddings')
        value = rows[key]['fid']
        require(abs(fid(pred, arrays[prefix+'GT'])-value) < 1e-4, 'Recomputed FID differs')
        result[method+'_fid'] = value
    return result


def check_metadata(meta, arm, contract, checkpoint_sha, vq_sha):
    expected = dict(method='hhc_native_smpl_mgt', is_formal_test=False, shape_policy='zero',
                    gt_shape_used=False, conditioning_arm=arm, selection='fixed_50000',
                    contract_sha256=contract, mgt_step=50000, vq_step=235000,
                    mgt_checkpoint_sha256=checkpoint_sha, vq_checkpoint_sha256=vq_sha,
                    exporter_sha256=PINS[Path('tools/interhuman_text_only_val_20261223.py')],
                    sampling_steps=50, cfg=3.5, temperature=.5, device='cpu', precision='float32',
                    sampling_seed='mm_repeat_seed(request.sample_seed,0)', batch_size=8)
    require(meta == expected, 'Wrong validation model, shape or sampling configuration')


def preflight():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU validation only')
    for path, digest in PINS.items():
        require(file_sha(path) == digest, 'Changed input: ' + str(path))
    from tools.interhuman_text_only_val_20261223 import MANIFEST, VAL_MANIFEST_SHA, training_hash
    from dataset.interhuman_fair_requests import canonical_sha256
    require(file_sha(MANIFEST) == VAL_MANIFEST_SHA, 'Validation manifest changed')
    entry = read_json(MANIFEST)['request']
    requests = read_json(entry['path'])['requests']
    require(file_sha(entry['path']) == entry['sha256'] and len(requests) == 480
            and canonical_sha256(requests) == entry['request_sha256'] == VAL_REQUEST_SHA,
            'Different validation requests')
    baseline = read_json(COMMON/'baselines.json')
    require(file_sha(COMMON/'baselines.npz') == baseline['embeddings_sha256'], 'Changed reference')
    contracts = {arm: training_hash(read_json(path.parent/'training_manifest.json'), arm)
                 for arm, path in MODELS.items()}
    return entry, baseline, contracts


def candidate(arm, entry, baseline, contract, reference):
    from dataset.interhuman_generated_h5 import InterHumanGeneratedH5Dataset
    from tools.interhuman_text_only_val_20261223 import VQ
    from tools.queue_interhuman_zero_validation import check_complete
    import torch
    model = MODELS[arm]
    if arm == 'matched':
        check_complete(read_json(model.parent/'training_manifest.json'), 3613532)
    checkpoint = record(model)
    saved = torch.load(model, map_location='cpu', mmap=True, weights_only=False)
    require(saved['step'] == 50000 and saved['contract_sha256'] == contract, 'Wrong checkpoint')
    archive = ROOT / f'zero_{arm}_50k/generations.h5'
    require(not archive.with_name('generations.partial.h5').exists(), 'Unfinished export')
    generated = InterHumanGeneratedH5Dataset(archive, entry['path'], request_entry=entry, formal=False)
    outer = generated.metadata
    generated.close()
    require(outer['status'] == 'complete' and outer['split'] == 'val' and outer['generated'] == 480,
            'Not a complete validation H5')
    metadata = json.loads(outer['metadata'])
    check_metadata(metadata, arm, contract, checkpoint['sha256'], PINS[VQ])
    report_path = COMMON / f'hhc_{arm}.json'
    report = read_json(report_path)
    archive_sha = file_sha(archive)
    require(report['generation'] == dict(metadata, generation_sha256=archive_sha), 'Wrong scored H5')
    path = report_path.with_suffix('.npz')
    require(file_sha(path) == report['embeddings_sha256'], 'Embedding archive changed')
    with np.load(path, allow_pickle=False) as arrays:
        scores = verify_scores(arm, report, arrays, baseline, reference)
    return dict(**scores, checkpoint=checkpoint, contract_sha256=contract, generation_sha256=archive_sha,
                report=record(report_path), embeddings_sha256=report['embeddings_sha256'])


def selection():
    entry, baseline, contracts = preflight()
    from tools.interhuman_text_only_val_20261223 import VQ
    with np.load(COMMON/'baselines.npz', allow_pickle=False) as reference:
        candidates = {arm: candidate(arm, entry, baseline, contracts[arm], reference) for arm in MODELS}
    chosen = winner(candidates)
    return dict(schema='interhuman_december_235k_zero_50k_selection_v1', rule=RULE,
                winner=chosen, shape_policy='zero', mgt_checkpoint=candidates[chosen]['checkpoint'],
                vq_checkpoint=record(VQ), candidates=candidates, validation_sha256=VAL_REQUEST_SHA,
                reference_sha256=baseline['embeddings_sha256'], selector_sha256=file_sha(__file__),
                formal_results_used_for_selection=False)


def validate_selection():
    saved = read_json(SELECTION)
    require(saved == selection(), 'Selection or inputs changed')
    return saved


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('preflight', 'freeze', 'verify'))
    mode = parser.parse_args().mode
    if mode == 'preflight':
        print('Verified validation inputs only', preflight()[2])
    else:
        if mode == 'freeze':
            data = selection()
            encoded = json.dumps(data, indent=2, allow_nan=False)+'\n'
            with SELECTION.open('x') as stream:
                stream.write(encoded)
        print(validate_selection()['winner'])
