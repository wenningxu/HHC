"""Dispatch the frozen December test with one GPU exporter and one CPU scorer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.export_interhuman_50k_comparison import FORMAL, GPU, METHODS, gpu_available, inputs, output_path
from tools.hhc_text_only_formal_contract import file_sha, read_json, require
from tools.select_interhuman_50k import SELECTION, validate_selection

EXPORT = 'tools/export_interhuman_50k_comparison.py'
SCORE = 'tools/score_interhuman_50k_comparison.py'
SUMMARY = 'tools/summarize_interhuman_50k.py'
VQ_PATH = '/opt/hhc-vq-deps:.'
PUBLIC_PATH = '/opt/hhc-baseline-deps:/workspace/HHC/output/revision_20261223/public_cpu/python:.'
SOURCES = (
    EXPORT, SCORE, SUMMARY, 'tools/run_interhuman_50k_comparison.py', 'tools/select_interhuman_50k.py',
    'tools/interhuman_text_only_val_20261223.py', 'tools/interhuman_common_length_val.py',
    'tools/export_hhc_text_only_formal_cloud.py', 'tools/export_interhuman_native_baselines_formal_cloud.py',
    'tools/hhc_text_only_formal_contract.py', 'tools/export_hhc_mgt_train_prior_validation_cloud.py',
    'tools/score_fair_interhuman_main.py', 'tools/score_fair_interhuman_mm.py',
    'utils/interhuman_smpl_mgt.py', 'models/interhuman_evaluator_wrapper.py',
    'models/mgt_interhuman_smpl.py', 'models/mgt_interhuman_smpl_cfg.py', 'models/vqvae_interhuman_smpl_raw.py',
    'dataset/interhuman_fair_requests.py', 'dataset/interhuman_generated_h5.py',
    'dataset/interhuman_native_baseline_h5.py', 'dataset/interhuman_hhc_adapter.py',
    'tools/check_interhuman_paired_fid.py', 'tools/queue_interhuman_zero_validation.py',
    'tools/reconstruct_interhuman_raw_body.py', 'tools/export_official_intermask_interhuman_vq_reconstruction.py',
)


def tasks():
    for rep in range(20):
        for mode in ('main', 'mm'):
            folder = output_path(rep, mode, 'hhc').parent
            for method in METHODS:
                yield [EXPORT, method, mode, str(rep)], [output_path(rep, mode, method)]
            yield [SCORE, mode, str(rep)], [folder/'scores.json', folder/'embeddings.npz']
    yield [SUMMARY], [FORMAL/'summary.json']


def environment(args):
    generate = args[0] == EXPORT
    public = generate and args[1] in METHODS[1:]
    return dict(os.environ, CUDA_VISIBLE_DEVICES=GPU if generate else '',
                PYTHONPATH=PUBLIC_PATH if public else VQ_PATH,
                OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')


def signatures():
    return {p: file_sha(p) for p in (*SOURCES, str(SELECTION))}


def completed(args, outputs, pins):
    first = outputs[0]
    receipt = first.with_suffix('.done.json')
    partial = first.with_suffix('.partial.h5')
    require(not partial.exists(), f'Incomplete export: {partial}')
    if not receipt.exists():
        require(not first.with_suffix('.log').exists() and not any(p.exists() for p in outputs),
                f'Inspect previous attempt before proceeding: {first}')
        return False
    require(read_json(receipt) == dict(args=args, inputs=pins, outputs={str(p): file_sha(p) for p in outputs}),
            f'Changed command, inputs or artifact: {first}')
    return True


def execute(args, outputs, pins):
    if completed(args, outputs, pins):
        return
    if args[0] == EXPORT:
        while not gpu_available():
            time.sleep(600)
    require(signatures() == pins, 'Run inputs changed')
    first = outputs[0]
    first.parent.mkdir(parents=True, exist_ok=True)
    print('Starting', args, flush=True)
    # Exclusive creation also prevents replay after an interrupted invocation.
    with first.with_suffix('.log').open('x') as log:
        proc = subprocess.run([sys.executable, '-u', *args], env=environment(args),
                              stdout=log, stderr=subprocess.STDOUT)
        print('exit_code', proc.returncode, file=log)
        proc.check_returncode()
    require(signatures() == pins, 'Run inputs changed during child')
    hashes = {str(p): file_sha(p) for p in outputs}
    with first.with_suffix('.done.json').open('x') as f:
        json.dump(dict(args=args, inputs=pins, outputs=hashes), f, indent=2)
    print('Verified', first, hashes, flush=True)


def dispatch(pins):
    # Prove both end-to-end paths in replication 0 before overlapping work.
    # Only score sealed four-method groups. Never queue a second CPU score.
    pending = None
    with ThreadPoolExecutor(max_workers=1) as cpu:
        for args, outputs in tasks():
            if pending is not None and (args[0] != EXPORT or pending.done()):
                pending.result()
                pending = None
            if args[0] == SCORE and args[-1] != '0':
                pending = cpu.submit(execute, args, outputs, pins)
            else:
                execute(args, outputs, pins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['preflight', 'run'])
    mode = parser.parse_args().mode
    require(Path.cwd() == Path('/workspace/HHC') and socket.gethostname() == 'edmond-Z790-Taichi'
            and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Use the Edmond CPU namespace')
    inputs()
    if mode == 'preflight':
        print(json.dumps(dict(commands=len(list(tasks())), selection_exists=SELECTION.is_file(),
                              sources={p: file_sha(p) for p in SOURCES}), indent=2))
        return
    pins = signatures()
    selection = validate_selection()
    print('Verified selection', selection['winner'], flush=True)
    dispatch(pins)


if __name__ == '__main__':
    main()
