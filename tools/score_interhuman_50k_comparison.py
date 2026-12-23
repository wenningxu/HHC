"""Score one complete four-method December replication using common and native lengths."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset.interhuman_fair_requests import InterHumanFrozenRequestDataset
from dataset.interhuman_generated_h5 import InterHumanGeneratedH5Dataset, InterHumanMMGeneratedH5Dataset
from dataset.interhuman_native_baseline_h5 import NativeBaselineH5
from models.interhuman_evaluator_wrapper import (
    InterHumanEvaluatorWrapper, evaluator_provenance, load_official_metrics_module,
)
from tools.export_interhuman_50k_comparison import (
    FORMAL, MANIFESTS, METHODS, PUBLIC, inputs, output_path, public_identity,
)
from tools.export_hhc_text_only_formal_cloud import load_requests
from tools.hhc_text_only_formal_contract import SAMPLING, file_sha, read_json, require
from tools.interhuman_common_length_val import append_both
from tools.score_fair_interhuman_main import main_metrics_from_embeddings
from tools.score_fair_interhuman_mm import multimodality_from_embeddings
from tools.select_interhuman_50k import SELECTION, validate_selection


def open_inputs(stack, selected, rep, mode):
    rows, request_path, entry = load_requests(MANIFESTS, mode, rep)
    datasets, hashes = {}, {}
    for method in METHODS:
        path = output_path(rep, mode, method)
        require(not path.with_suffix('.partial.h5').exists(), 'Unfinished generation')
        hashes[method] = file_sha(path)
        if method == 'hhc':
            cls = InterHumanGeneratedH5Dataset if mode == 'main' else InterHumanMMGeneratedH5Dataset
            data = cls(path, request_path, request_entry=entry, formal=True)
            stack.callback(data.close)
            outer = data.metadata
            meta = json.loads(outer['metadata'])
            expected = dict(method='hhc_native_smpl_mgt', winner=selected['winner'], shape_policy='zero',
                            gt_shape_used=False, mgt_step=50000, vq_step=235000, sampling=SAMPLING,
                            batch_size=4, sampler_precision='bf16',
                            mgt_checkpoint_sha256=selected['mgt_checkpoint']['sha256'],
                            vq_checkpoint_sha256=selected['vq_checkpoint']['sha256'])
            require(all(meta[k] == v for k, v in expected.items()), 'Changed HHC export')
            require(outer['status'] == 'complete' and outer['split'] == 'test'
                    and not outer['gt_shape_used'] and outer['shape_policy'] == 'zero', 'Invalid HHC input')
            with h5py.File(path) as archive:
                beta = archive['shape_betas'][:]
                require(beta.shape == (len(rows), 2, 10) and not np.any(beta), 'Nonzero HHC shape')
        else:
            data = NativeBaselineH5(path, request_path, entry, method, mode)
            stack.callback(data.close)
            meta = data.metadata
            receipt = PUBLIC/f'{method}.json'
            require(meta['baseline_cpu_receipt_sha256'] == file_sha(receipt), 'Wrong CPU receipt')
            public_identity(meta, read_json(receipt)['metadata'])
        require(meta['replication'] == rep and meta['mode'] == mode and meta['is_formal_test'] is True
                and meta['selection_receipt_sha256'] == file_sha(SELECTION)
                and meta['comparison_exporter_sha256'] == file_sha('tools/export_interhuman_50k_comparison.py'),
                'Inconsistent formal generation identity')
        datasets[method] = data
    return datasets, hashes, entry['request_sha256']


def raw_pair(item, row, adapter, n):
    name, text, first, second, length = item
    require((name, text, length) == (row['identifier'], row['caption'], n), 'Mismatched request')
    normalized = torch.stack((first[:n], second[:n]), dim=1).numpy()
    return normalized * adapter.std + adapter.mean


def main_arrays(ground_truth, datasets, model):
    methods = ['GT', *datasets]
    arrays = {key: [] for key in ['text', *methods, *('native_'+k for k in methods)]}
    for i, row in enumerate(ground_truth.requests):
        n = row['processed_length']
        common = n//4*4
        for method, source in [('GT', ground_truth), *datasets.items()]:
            value = raw_pair(source[i], row, ground_truth.adapter, common if method == 'intermask' else n)
            append_both(arrays, method, model, value, common)
        arrays['text'].append(model.encode_text({'text': [row['caption']]})['text_emb'].numpy()[0])
    return {k: np.stack(v) for k, v in arrays.items()}


def repeat_embeddings(batch, wrapper):
    lengths = batch[-1]
    require(lengths.shape == (30,) and torch.all(lengths == lengths[0]).item(), 'Inconsistent MM repeats')
    n = int(lengths[0])
    common = n//4*4
    native = wrapper.get_motion_embeddings(batch).cpu().numpy()
    short = native if n == common else wrapper.get_motion_embeddings(
        (*batch[:-1], torch.full_like(lengths, common))).cpu().numpy()
    return native, short


def mm_arrays(datasets, wrapper):
    arrays = {}
    for method, source in datasets.items():
        values = [repeat_embeddings(source[i], wrapper) for i in range(len(source))]
        arrays['native_'+method], arrays[method] = map(np.stack, zip(*values))
    return arrays


def metrics_from(arrays, mode, rep):
    metrics = load_official_metrics_module()
    results = {}
    for length, prefix in [('common', ''), ('native', 'native_')]:
        results[length] = {}
        for method in METHODS:
            value = arrays[prefix+method]
            if mode == 'main':
                result = main_metrics_from_embeddings(arrays['text'], value, arrays[prefix+'GT'],
                                                      metrics, batch_size=96, random_seed=1234)
            else:
                result = dict(multimodality=multimodality_from_embeddings(value, metrics, pairs=10,
                                                                        random_seed=1234+rep))
            require(all(np.isfinite(v) for v in result.values()), 'Invalid score')
            results[length][method] = result
    return results


@torch.inference_mode()
def score(rep, mode):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Use CPU evaluation')
    inputs()
    selected = validate_selection()
    output = FORMAL/f'rep_{rep:02d}'/mode
    result, archive = output/'scores.json', output/'embeddings.npz'
    require(not result.exists() and not archive.exists(), 'Existing score')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    with ExitStack() as stack:
        datasets, hashes, request_sha = open_inputs(stack, selected, rep, mode)
        wrapper = InterHumanEvaluatorWrapper.from_official_checkpoint('cpu')
        if mode == 'main':
            gt = InterHumanFrozenRequestDataset(rep, MANIFESTS['main_manifest']['path'])
            arrays = main_arrays(gt, datasets, wrapper.model)
        else:
            arrays = mm_arrays(datasets, wrapper)
    require(all(np.isfinite(v).all() for v in arrays.values()), 'Nonfinite embeddings')
    require(np.array_equal(arrays['native_intermask'], arrays['intermask']), 'InterMask length changed')
    scores = metrics_from(arrays, mode, rep)
    for method, sha in hashes.items():
        require(file_sha(output_path(rep, mode, method)) == sha, 'Changed generation')
    with archive.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    report = dict(status='complete', split='test', mode=mode, replication=rep, winner=selected['winner'],
                  selection_sha256=file_sha(SELECTION), request_sha256=request_sha, generation_sha256=hashes,
                  scorer_sha256=file_sha(__file__), exporter_sha256=file_sha('tools/export_interhuman_50k_comparison.py'),
                  embeddings_sha256=file_sha(archive), evaluator=evaluator_provenance(include_checkpoint_sha256=True),
                  scores=scores)
    with result.open('x') as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['main', 'mm'])
    parser.add_argument('replication', type=int, choices=range(20))
    args = parser.parse_args()
    score(args.replication, args.mode)
