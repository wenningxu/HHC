"""One-shot Edmond queue for the three paired 50k Inter-X training runs."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import time

CONTROL = Path('output/revision_20261223')
GPU = 'GPU-18c32806-9a72-2f47-9298-3487ed0102d5'
ARMS = ('original', 'random', 'repaired')


def record(status, **kwargs):
    payload = dict(status=status, time=time.time(), pid=os.getpid(), **kwargs)
    path = CONTROL / 'queue.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, indent=2) + '\n')
    tmp.replace(path)
    print(json.dumps(payload), flush=True)


def preflight():
    if socket.gethostname() != 'edmond-Z790-Taichi':
        raise RuntimeError('Expected Edmond')
    data = json.loads((CONTROL / 'training_pairs.json').read_text())
    if data['active_augmented'] <= 0 or data['random'] != data['repaired']:
        raise ValueError('Missing paired loader check')
    for arm in ARMS:
        manifest = CONTROL / f'cache_{arm}/codebook/_cache_manifest.json'
        meta = json.loads(manifest.read_text())
        if meta['status'] != 'complete' or meta['eligible_train_samples'] != data[arm]['cached']:
            raise ValueError(f'Invalid cache for {arm}')
        if arm != 'original' and meta['hybrid_subset_audit']['status'] != 'pass':
            raise ValueError(f'Invalid hybrid cache for {arm}')
        if list(Path('output/t2i_trans').glob(f'*_ssp62_{arm}_train_seed114514_20261223')):
            raise FileExistsError(f'Existing {arm} run, refusing replay')


def wait_for_gpu():
    while True:
        result = subprocess.run(['nvidia-smi', '-i', GPU, '--query-compute-apps=pid',
                                 '--format=csv,noheader,nounits'], capture_output=True, text=True)
        if result.returncode == 0 and not result.stdout.strip():
            free = subprocess.run(['nvidia-smi', '-i', GPU, '--query-gpu=memory.free',
                                   '--format=csv,noheader,nounits'], capture_output=True, text=True)
            if free.returncode == 0 and free.stdout.strip().isdigit() and int(free.stdout) >= 20000:
                return
        time.sleep(600)


def run(args):
    preflight()
    if args.check_only:
        return
    (CONTROL / 'queue_started').touch(exist_ok=False)
    for arm in ARMS:
        record('waiting_for_gpu', arm=arm)
        wait_for_gpu()
        log = CONTROL / f'train_{arm}.log'
        with log.open('x') as stream:
            child = subprocess.Popen(['bash', 'tools/run_interx_ssp62_ablation.sh', arm, 'train'],
                                     env=dict(os.environ, CUDA_VISIBLE_DEVICES=GPU), stdout=stream,
                                     stderr=subprocess.STDOUT)
            record('training', arm=arm, child=child.pid, log=str(log))
            rc = child.wait()
        record('exited', arm=arm, exit_code=rc)
        if rc:
            raise RuntimeError(f'{arm} exited with {rc}')
        runs = list(Path('output/t2i_trans').glob(f'*_ssp62_{arm}_train_seed114514_20261223'))
        if len(runs) != 1 or not list(runs[0].glob('model-000050000-*.ckpt')):
            record('missing_checkpoint', arm=arm)
            raise RuntimeError(f'{arm}: missing validation checkpoint')
    record('finished', arms=ARMS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--run', action='store_true')
    run(parser.parse_args())
