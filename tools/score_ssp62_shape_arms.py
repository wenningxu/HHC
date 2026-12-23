"""Run paired CPU diagnostics for each completed 50k Inter-X ablation arm."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.collect_humanml3d_amass_smplx_donors import atomic_json, sha256_file
from tools.interx_shape_response import N, PAIRS, VQ, OUT
from tools.queue_interx_ssp62_ablation import ARMS

PANEL = OUT/'shape_panel'
CHECKPOINT = 50000


def completed(events, pid, arm):
    history = [r for r in events if r.get('arm') == arm]
    if any(row['pid'] != pid for row in events):
        raise ValueError('Queue identity changed')
    states = [row['status'] for row in history]
    if states != ['waiting_for_gpu', 'training', 'exited'][:len(states)]:
        raise ValueError(f'Unexpected {arm} history: {states}')
    if 'exited' not in states:
        return False
    if history[-1]['exit_code'] != 0:
        raise RuntimeError(f'Failed training: {arm}')
    return True


def await_exit(pid, birth, arm):
    while True:
        events = [json.loads(line) for line in (OUT/'queue.log').read_text().splitlines(keepends=True)
                  if line.startswith('{') and line.endswith('\n')]
        if completed(events, pid, arm):
            return
        proc = Path('/proc')/str(pid)
        if not proc.exists() or int((proc/'stat').read_text().split()[21]) != birth:
            raise RuntimeError('No exit receipt and training queue terminated')
        time.sleep(600)


def find_checkpoint(arm):
    experiment = f'ssp62_{arm}_train_seed114514_20261223'
    run, = Path('output/t2i_trans').glob(f'*_{experiment}')
    manifest = json.loads((run/'training_manifest.json').read_text())
    expected = dict(exp_name=experiment, cache_root=str((OUT/f'cache_{arm}').resolve()),
                    seed=114514, nb_code=12288, diagnostic_stop_iter=CHECKPOINT, total_iter=300000,
                    save_all_validation_checkpoints=True, shape=False, contact=False, contact_conditioning=False,
                    batch_size=64, lr=.0002, training_loss_contract='historical_all_valid',
                    training_mask_contract='historical_pipeline_paper_kinematic_ratio',
                    conditioning_contract='historical_mmm_shape_dropout', training_token_length_contract='historical_38')
    if any(manifest['resolved_arguments'][k] != v for k, v in expected.items()):
        raise ValueError('Unexpected training configuration')
    if manifest['sha256']['vq_checkpoint'] != sha256_file(VQ):
        raise ValueError('VQ changed since training')
    checkpoint, = run.glob(f'model-{CHECKPOINT:09d}-*.ckpt')
    payload = torch.load(checkpoint, weights_only=False, map_location='cpu', mmap=True)
    if payload['global_step'] != CHECKPOINT:
        raise ValueError('Wrong training step')
    return checkpoint


def paired_difference(values, controls, groups):
    diff = np.asarray(values) - np.asarray(controls)
    groups = np.asarray(groups)
    if (diff.shape != groups.shape or not np.isfinite(diff).all() or
            not np.array_equal(np.bincount(groups, minlength=PAIRS), np.full(PAIRS, N//PAIRS))):
        raise ValueError('Incomplete paired panel')
    by_pair = [float(diff[groups == i].mean()) for i in range(PAIRS)]
    return dict(delta=float(diff.mean()), by_pair=by_pair, positive_pairs=sum(x > 0 for x in by_pair),
                negative_pairs=sum(x < 0 for x in by_pair), tied_pairs=sum(x == 0 for x in by_pair))


def compare(reports):
    base = reports['original']
    order = [(r['name'], r['shape_pair']) for r in base['rows']]
    if len(order) != N or len({n for n, _ in order}) != N:
        raise ValueError('Expected 128 distinct prompts')
    groups = [g for _, g in order]
    fixed = {k: v for k, v in base['meta'].items() if k != 'model_sha256'}
    for report in reports.values():
        if (report['mode'] != 'generated' or report['clips'] != N or
                {k: v for k, v in report['meta'].items() if k != 'model_sha256'} != fixed or
                [(r['name'], r['shape_pair']) for r in report['rows']] != order):
            raise ValueError('Incompatible shape results')
    if len({r['meta']['model_sha256'] for r in reports.values()}) != len(ARMS):
        raise ValueError('Repeated checkpoint')
    result = dict(panel=fixed, arms={k: r['summary'] for k, r in reports.items()}, comparisons={})
    for a, b in (('random', 'original'), ('repaired', 'original'), ('repaired', 'random')):
        differences = {}
        for condition in ('native', 'mesh_only', 'redecoded'):
            for metric in ('held_20mm', 'held_mm', 'near_frame_rate'):
                values = [[r['scores'][condition][metric] for r in reports[arm]['rows']] for arm in (a, b)]
                differences[f'{condition}/{metric}'] = paired_difference(*values, groups)
        result['comparisons'][a + '_minus_' + b] = differences
    return result


def run(pid, birth):
    if socket.gethostname() != 'edmond-Z790-Taichi' or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Use the Edmond CPU environment')
    audit = json.loads((OUT/'external/audit.json').read_text())
    if audit['overlapping_shapes'] or sha256_file(OUT/'external/external.npz') != audit['archive_sha256']:
        raise ValueError('Missing external fits')
    (PANEL/'started').touch(exist_ok=False)
    reports = {}
    for arm in ARMS:
        print('Waiting for completed training', arm, flush=True)
        await_exit(pid, birth, arm)
        checkpoint = find_checkpoint(arm)
        output = PANEL/arm
        output.mkdir(exist_ok=False)
        h5 = output/'generations.h5'
        with (output/'cpu.log').open('x') as stream:
            subprocess.run([sys.executable, '-u', 'tools/export_hhc_official_interx.py',
                            '--checkpoint', str(checkpoint), '--requests', str(PANEL/'requests.npz'),
                            '--output', str(h5), '--mgt-contract', 'historical_mmm', '--no-mgt-shape',
                            '--inference-conditioning-contract', 'paper_text_cfg', '--no-contact-guidance',
                            '--contact-timing-source', 'none', '--sampling-steps', '50', '--temperature', '0.5',
                            '--cfg-scale', '3.5', '--confidence-noise-scale', '0.25', '--confidence-noise-scope', 'root',
                            '--save-token-ids', '--device', 'cpu', '--batch-size', '8', '--seed', '1234', '--repeats', '1'],
                           check=True, stdout=stream, stderr=subprocess.STDOUT)
            subprocess.run([sys.executable, '-u', 'tools/interx_shape_response.py', 'generated',
                            '--generated', str(h5), '--checkpoint', str(checkpoint), '--out', str(output/'scores.json')],
                           check=True, stdout=stream, stderr=subprocess.STDOUT)
        reports[arm] = json.loads((output/'scores.json').read_text())
        print(arm, reports[arm]['summary'], flush=True)
    atomic_json(PANEL/'comparison.json', compare(reports))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue-pid', type=int, required=True)
    parser.add_argument('--queue-birth', type=int, required=True)
    args = parser.parse_args()
    run(args.queue_pid, args.queue_birth)
