"""December paired comparison. One method, mode and replication per invocation."""
import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.export_hhc_text_only_formal_cloud import assign_shapes, load_requests, write_generations
from tools.hhc_text_only_formal_contract import SAMPLING, file_sha, read_json, require, validate_manifests
from tools.select_interhuman_50k import ROOT, SELECTION

FORMAL = ROOT / 'formal_235k_50k'
METHODS = ('hhc', 'intergen', 'intermask', 'timotion')
MANIFESTS = dict(main_manifest=dict(path=Path('output/interhuman_fair_requests_v3/manifest.json')),
                 mm_manifest=dict(path=Path('output/interhuman_fair_mm_requests/manifest.json')))
PUBLIC = ROOT / 'public_cpu'
GPU = 'GPU-b731d30f-ff72-d466-9d60-121f6ff878f1'


def inputs():
    summary = PUBLIC/'summary.json'
    require(file_sha(summary) == '19d88d621183e6478c42d84852704518ec025c04a044e89c2d992687e2100609',
            'Changed CPU acceptance summary')
    info = read_json(summary)
    for mode in ('main', 'mm'):
        path = MANIFESTS[mode+'_manifest']['path']
        require(file_sha(path) == info['requests'][mode]['manifest_sha256'], 'Changed test manifest')
    validate_manifests(MANIFESTS['main_manifest']['path'], MANIFESTS['mm_manifest']['path'])
    for method in METHODS[1:]:
        path = PUBLIC/f'{method}.json'
        require(file_sha(path) == info['cpu_load_only'][method]['receipt_sha256'], 'Changed CPU receipt')
        data = read_json(path)
        require(data['real_generation'] is False and data['status'] == 'public_baseline_strict_CPU_load_passed'
                and data['metadata']['exporter_sha256'] == file_sha('tools/export_interhuman_native_baselines_formal_cloud.py')
                and data['metadata']['dataset_sha256'] == file_sha('dataset/interhuman_native_baseline_h5.py'),
                'Invalid public model inspection or changed source')
    return info


def selection_for_generation():
    # CPU verification in another process keeps the local models package out
    # of the three public model namespaces.
    digest = file_sha(SELECTION)
    subprocess.run([sys.executable, 'tools/select_interhuman_50k.py', 'verify'],
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH='/opt/hhc-vq-deps:.'), check=True)
    selected = read_json(SELECTION)
    require(file_sha(SELECTION) == digest, 'Selection changed during verification')
    return selected, digest


def public_identity(metadata, inspected):
    for key in ('method', 'model', 'checkpoint_sha256', 'source_files_sha256', 'sampler',
                'source_commit', 'exporter_sha256', 'dataset_sha256', 'official_VQ_bridge_sha256',
                'gt_motion_or_shape_used', 'native_length_policy', 'parameters', 'input'):
        require(metadata[key] == inspected[key], 'Changed public model: ' + key)
    if inspected['method'] == 'intermask':
        require(metadata['vq_checkpoint_sha256'] == inspected['vq_checkpoint_sha256'], 'Changed InterMask VQ')


def hhc_model(rows, selected, device):
    from dataset.interhuman_hhc_adapter import OfficialInterHumanAdapter
    from tools.interhuman_text_only_val_20261223 import build_scorer
    data = SimpleNamespace(requests=rows, adapter=OfficialInterHumanAdapter())
    scorer = build_scorer(Path(selected['mgt_checkpoint']['path']), data, selected['winner'])
    # Keep CLIP and final SMPL conversion on CPU, as in the training monitor.
    scorer.net.to(device)
    scorer.vq.to(device)
    scorer.fk.to(device)
    scorer.mean, scorer.std = scorer.mean.to(device), scorer.std.to(device)
    scorer.device = device
    require(all(beta.count_nonzero().item() == 0 for beta in scorer.betas.values()), 'Expected zero shape')
    return scorer


def output_path(rep, mode, method):
    return FORMAL/f'rep_{rep:02d}'/mode/f'{method}.h5'


def gpu_available():
    # Edmond's legacy PATH wrapper forces GPU 1, even with an explicit UUID.
    require(socket.gethostname() == 'edmond-Z790-Taichi', 'Edmond only')
    def query(field):
        return subprocess.check_output(['/usr/bin/nvidia-smi', '-i', GPU, field,
                                        '--format=csv,noheader,nounits'], text=True).strip()
    require(query('--query-gpu=uuid') == GPU, 'Assigned GPU changed')
    return not query('--query-compute-apps=pid') and int(query('--query-gpu=memory.free')) >= 13*1024


def generate(method, mode, rep):
    require(Path.cwd() == Path('/workspace/HHC') and socket.gethostname() == 'edmond-Z790-Taichi',
            'Edmond runtime only')
    info = inputs()
    selected, digest = selection_for_generation()
    rows, path, entry = load_requests(MANIFESTS, mode, rep)
    dest = output_path(rep, mode, method).resolve()
    require(not dest.exists() and not dest.with_suffix('.partial.h5').exists(), 'Existing generation')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == GPU, 'Expected assigned InterHuman GPU')
    require(gpu_available(), 'Assigned GPU occupied')
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    torch.cuda.set_per_process_memory_fraction(.5, 0)
    dest.parent.mkdir(parents=True, exist_ok=True)
    common = dict(replication=rep, mode=mode, selection_receipt_sha256=digest,
                  comparison_exporter_sha256=file_sha(__file__), is_formal_test=True)
    if method == 'hhc':
        scorer = hhc_model(rows, selected, 'cuda:0')
        betas, _ = assign_shapes(rows, 'zero')
        meta = dict(**common, method='hhc_native_smpl_mgt', winner=selected['winner'], mgt_step=50000,
                    mgt_checkpoint_sha256=selected['mgt_checkpoint']['sha256'], vq_step=235000,
                    vq_checkpoint_sha256=selected['vq_checkpoint']['sha256'], sampling=SAMPLING,
                    shape_policy='zero', gt_shape_used=False, batch_size=4, sampler_precision='bf16')
        write_generations(dest, rows, path, entry, scorer, betas, meta, mode)
    else:
        from tools.export_interhuman_native_baselines_formal_cloud import load_public_model, write_native_h5
        inspected = read_json(PUBLIC/f'{method}.json')['metadata']
        # The public loader changes directory to its own source tree.
        callback, meta, _ = load_public_model(method, 'cuda:0')
        public_identity(meta, inspected)
        meta.update(**common, baseline_cpu_receipt_sha256=info['cpu_load_only'][method]['receipt_sha256'])
        write_native_h5(dest, rows, path, entry, method, mode, callback, meta)
    print('Published', dest, file_sha(dest), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=METHODS)
    parser.add_argument('mode', choices=['main', 'mm'])
    parser.add_argument('replication', type=int, choices=range(20))
    args = parser.parse_args()
    generate(args.method, args.mode, args.replication)
