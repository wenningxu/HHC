"""Compare the fixed 50k Inter-X arms on the same 544 held-out joint requests."""
import argparse
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.score_ssp62_shape_arms import CHECKPOINT, OUT, VQ, ARMS, await_exit, find_checkpoint
from tools.queue_interx_ssp62_ablation import GPU, wait_for_gpu
from tools.collect_humanml3d_amass_smplx_donors import atomic_json, sha256_file

DEST = OUT/'joint_val'
REQUEST = Path('output/interx_official_val_requests/validation.npz')
GT = Path('output/interx_validation_raw_ground_truth.h5')
REFERENCE = Path('output/hhc_no_shape_v4_pilot50k_official_val/step_000050000.json')
EXPORTER = Path('tools/export_hhc_official_interx.py')
SCORER = Path('tools/score_interact2ar_joint_validation.py')
MM_SCORER = Path('tools/score_ssp62_joint_mm.py')
PARTS = ('JointsFull', 'JointsBody', 'JointsHands')
METRICS = ('fid', 'matching', 'top1', 'top2', 'top3', 'diversity', 'diversity_gt')
SEED = 500123
PINS = {
    MM_SCORER: 'e14f4c0113edf3c3d51a5779e1f524e6f6bd19156f50ef56d2c3a6db9cf48697',
    REQUEST: 'ade004f1e586a6c94afa41c1dd15defc90d1493c09ae5b9b968f2fecb1e99175',
    GT: 'ea8ed90af73293f6487bda51fb96b1ca41ad307a93d45ae47aa36a02b82e9804',
    REFERENCE: '90821451a885952543386bcb61d316ba5756c4cce48955a6927f45bcfae556ab',
    VQ: 'fdf5afaa5d3513f933254fafc831f6046f7c38b5e649db08fb6be7e0ce1006bb',
    EXPORTER: 'c83127d9bb1d1cdfad4f451ea13d2f649ed87f2b0916631c3818f2bda001f2eb',
    SCORER: '170fd14e116d61d914ba615a2b909c412914666384455a9f6d9f6cdba35d4d76',
    Path('tools/score_interact2ar_joint_evaluators.py'): '83b46a2d2d2ec42da3b8825dbda7e92b989751e8c29aff16aefe3c4de0eea0f7',
    Path('models/two_person_transformer.py'): 'f3f64746d9c1b64d60e37f4f7bcc2babdf8e61dd80eecfbc917149e966927660',
    Path('dataset/interx/Interx_Mean.npy'): 'a54dcfd012e07742077050e3a7ee1b4a2918ba2825466ab698d0cf6f9e438446',
    Path('dataset/interx/Interx_Std.npy'): '23a2cf52a19cbaab16334821f2a3183e915c671f59fac702b68a1256742bc376',
}


def preflight():
    for path, sha in PINS.items():
        if sha256_file(path) != sha:
            raise ValueError(f'Changed input: {path}')
    with np.load(REQUEST, allow_pickle=False) as f:
        names = set(f['names'].astype(str))
        if (len(names) != len(f['names']) or len(names) != 544 or int(f['seed']) != SEED
                or not np.array_equal(f['mm_indices'], np.arange(100))):
            raise ValueError('Invalid validation subset')
        for split in ['train', 'val', 'test']:
            overlap = names.intersection(Path(f'dataset/interx/splits/{split}.txt').read_text().split())
            if len(overlap) != (544 if split == 'val' else 0):
                raise ValueError('Unexpected validation split')
    evaluator = json.loads(REFERENCE.read_text())['evaluator_provenance']
    for item in [evaluator[k] for k in ('body_model', 'wrapper_source', 'metrics_source',
                                        'prerequisite_author_release_calibration_audit',
                                        'prerequisite_paper_repository_data_audit')] + list(evaluator['checkpoints'].values()):
        if sha256_file(Path(item['path'])) != item['sha256']:
            raise ValueError('Changed evaluator: '+item['path'])


def export_command(checkpoint, path, *, mm=False, device='cpu'):
    command = [sys.executable, '-u', str(EXPORTER), '--checkpoint', str(checkpoint),
               '--requests', str(REQUEST), '--output', str(path), '--vq-checkpoint', str(VQ),
               '--mgt-contract', 'historical_mmm', '--vq-contract', 'precleanup_raw12288',
               '--no-mgt-shape', '--inference-conditioning-contract', 'paper_text_cfg',
               '--no-contact-guidance', '--contact-timing-source', 'none', '--sampling-steps', '50',
               '--temperature', '0.5', '--cfg-scale', '3.5', '--confidence-noise-scale', '0.25',
               '--confidence-noise-scope', 'root', '--device', device, '--batch-size', '32',
               '--seed', str(SEED+100000 if mm else SEED), '--repeats', '30' if mm else '1']
    if mm:
        command += ['--indices-key', 'mm_indices']
    return command


def verify_export(path, checkpoint_sha, *, mm=False, pilot=False):
    if pilot and mm:
        raise ValueError('Pilot is a single retrieval batch')
    contract = dict(requests_sha256=PINS[REQUEST], checkpoint_sha256=checkpoint_sha,
                    vq_checkpoint_sha256=PINS[VQ], vq_contract='precleanup_raw12288',
                    mgt_contract='historical_mmm', mgt_shape_conditioning=False, contact_guidance=False,
                    inference_conditioning_contract='paper_text_cfg', contact_timing_source='none',
                    sampling_steps=50, batch_size=32, sampling_implementation_sha256=PINS[Path('models/two_person_transformer.py')],
                    confidence_noise_schedule='linear_to_zero', confidence_noise_scale=.25, confidence_noise_scope='root',
                    temperature=.5, temperature_schedule='constant', cfg_scale=3.5, seed=SEED+100000 if mm else SEED,
                    normalization_mean_sha256=PINS[Path('dataset/interx/Interx_Mean.npy')],
                    normalization_std_sha256=PINS[Path('dataset/interx/Interx_Std.npy')],
                    generation_length_policy='exact_request_length', sampler='sample_intra_cas')
    with np.load(REQUEST, allow_pickle=False) as req, h5py.File(path) as h:
        for k, value in contract.items():
            if h.attrs.get(k) != value:
                raise ValueError('Wrong sampling setting: '+k)
        for key in ('beta_policy', 'vq_beta_policy', 'mgt_beta_policy'):
            if h.attrs.get(key, 'requested') != 'requested':
                raise ValueError('Shape policy changed')
        indices = req['mm_indices'] if mm else np.arange(32 if pilot else 544)
        repeats = 30 if mm else 1
        if (h['motions'].shape != (len(indices), repeats, 150, 672)
                or not np.array_equal(h['completed_repeats'][:], np.ones(repeats))
                or not np.array_equal(h['names'].asstr()[:], req['names'][indices].astype(str))
                or not np.array_equal(h['lengths'][:], req['lengths'][indices])):
            raise ValueError('Incomplete or unpaired export')


def verify_score(report, path):
    if (report['status'] != 'complete' or report['samples'] != 544
            or report['evaluation_role'] != 'heldout_validation' or report['seed'] != SEED
            or report['requests']['sha256'] != PINS[REQUEST] or report['raw_ground_truth']['sha256'] != PINS[GT]
            or report['generations']['sha256'] != sha256_file(path)
            or report['effective_length_policy'] != 'requested_lengths'):
        raise ValueError('Unexpected validation score identity')
    reference = json.loads(REFERENCE.read_text())['evaluator_provenance']
    prov = report['evaluator_provenance']
    for key in ('body_model', 'checkpoints', 'metrics_source', 'wrapper_source', 'parts',
                'batch_size', 'diversity_pairs', 'metric_rng', 'representation', 'normalized'):
        if prov[key] != reference[key]:
            raise ValueError('Changed joint evaluator: '+key)
    if prov['scorer_source']['sha256'] != PINS[SCORER]:
        raise ValueError('Changed scoring script')
    for part in PARTS:
        row = report['metrics'][part]
        if (not all(math.isfinite(row[k]) for k in METRICS) or row['fid'] < 0
                or not 0 <= row['top1'] <= row['top2'] <= row['top3'] <= 1):
            raise ValueError('Invalid joint metric')


def compare(reports):
    if set(reports) != set(ARMS) or len({v['checkpoint_sha256'] for v in reports.values()}) != 3:
        raise ValueError('Expected three distinct fixed checkpoints')
    diffs = {}
    for arm, control in [('random', 'original'), ('repaired', 'original'), ('repaired', 'random')]:
        pairs = {}
        for part in PARTS:
            a, b = [reports[k]['metrics'][part] for k in (arm, control)]
            if a['diversity_gt'] != b['diversity_gt']:
                raise ValueError('Different reference diversity')
            pairs[part] = {k: a[k]-b[k] for k in (*METRICS, 'multimodality') if k != 'diversity_gt'}
        diffs[arm+'_minus_'+control] = pairs
    return dict(split='val', samples=544, step=CHECKPOINT, seed=SEED, requests_sha256=PINS[REQUEST],
                mm_prompts=100, mm_repeats=30, gpu=GPU,
                arms=reports, differences=diffs)


def training_finished(status, pid):
    if (status.get('pid') != pid or status.get('status') != 'finished'
            or status.get('arms') != list(ARMS)):
        raise ValueError('All three arms must finish before GPU validation')


def wait_for_training(pid, birth):
    for arm in ARMS:
        await_exit(pid, birth, arm)
    stat = Path('/proc')/str(pid)/'stat'
    while stat.exists():
        try:
            fields = stat.read_text().split()
        except FileNotFoundError:
            break
        if fields[2] == 'Z' or int(fields[21]) != birth:
            break
        time.sleep(600)
    training_finished(json.loads((OUT/'queue.json').read_text()), pid)


def evaluate(arm, checkpoint):
    digest = sha256_file(checkpoint)
    preflight()
    directory = DEST/arm
    directory.mkdir(exist_ok=False)
    motions, score = directory/'generations.h5', directory/'score.json'
    repeated, mm_score = directory/'mm.h5', directory/'mm.json'
    cpu_env = dict(os.environ, OMP_NUM_THREADS='3', OPENBLAS_NUM_THREADS='1')
    gpu_env = dict(cpu_env, CUDA_VISIBLE_DEVICES=GPU)
    with (directory/'validation.log').open('x') as log:
        for mm, path in [(False, motions), (True, repeated)]:
            print('Waiting for idle GPU 1', arm, path.name, flush=True)
            wait_for_gpu()
            command = export_command(checkpoint, path, mm=mm, device='cuda:0')
            print('Generating', arm, path.name, flush=True)
            subprocess.run(command, env=gpu_env, check=True, stdout=log, stderr=subprocess.STDOUT)
            verify_export(path, digest, mm=mm)
        print('CPU scoring', arm, flush=True)
        subprocess.run([sys.executable, '-u', str(SCORER), '--requests', str(REQUEST),
                        '--generations', str(motions), '--raw-ground-truth', str(GT),
                        '--device', 'cpu', '--batch-size', '32', '--output', str(score)],
                       env=cpu_env, check=True, stdout=log, stderr=subprocess.STDOUT)
        subprocess.run([sys.executable, '-u', str(MM_SCORER), str(REQUEST), str(repeated), str(mm_score)],
                       env=cpu_env, check=True, stdout=log, stderr=subprocess.STDOUT)
    report = json.loads(score.read_text())
    verify_score(report, motions)
    mm = json.loads(mm_score.read_text())
    if (mm['checkpoint_sha256'] != digest or mm['requests_sha256'] != PINS[REQUEST]
            or mm['generations_sha256'] != sha256_file(repeated)
            or mm['embeddings_sha256'] != sha256_file(mm_score.with_suffix('.npz'))):
        raise ValueError('Different MM checkpoint, requests, motions or embeddings')
    for part in PARTS:
        report['metrics'][part]['multimodality'] = mm['multimodality'][part]
    return dict(checkpoint_sha256=digest, score_sha256=sha256_file(score),
                mm_score_sha256=sha256_file(mm_score), metrics=report['metrics'])


def run(pid, birth):
    if socket.gethostname() != 'edmond-Z790-Taichi' or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Run this single-use queue on Edmond with GPUs hidden from the parent')
    preflight()
    (DEST/'started').touch(exist_ok=False)
    print('Waiting for all three 50k training runs', pid, birth, flush=True)
    wait_for_training(pid, birth)
    checkpoints = {arm: find_checkpoint(arm) for arm in ARMS}
    reports = {}
    for arm in ARMS:
        reports[arm] = evaluate(arm, checkpoints[arm])
        print(arm, reports[arm]['metrics'], flush=True)
    atomic_json(DEST/'comparison.json', compare(reports))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('queue_pid', type=int)
    parser.add_argument('queue_birth', type=int)
    args = parser.parse_args()
    run(args.queue_pid, args.queue_birth)
