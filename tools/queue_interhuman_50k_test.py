"""Bind the December formal comparison to the live matched validation process."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import select
import socket
import subprocess

RUNTIME = Path('/mnt/8T-HDD/wenning/hhc_migration_20261020/workspace/HHC')
CONTROL = Path('output/revision_20261223')
LOG = CONTROL/'paired_matched.log'
START = CONTROL/'formal_wait_started.json'
SELECTION = CONTROL/'zero_50k_selection.json'
FORMAL = CONTROL/'formal_235k_50k'
QUEUE = Path('/mnt/8T-HDD/wenning/HHC/tools/queue_interhuman_zero_validation.py')
PYTHON = ['/usr/bin/python3', '../../edmond_runtime_namespace.py', '/opt/hhc-env/bin/python', '-u']
RUN = 'tools/run_interhuman_50k_comparison.py'
SELECT = 'tools/select_interhuman_50k.py'
TRAINER = ('3613532', '47632708')
BOUND = 'Bound to ' + ' '.join(TRAINER) + ' matched'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def check_log(lines, finished):
    require(lines and lines[0] == BOUND and lines.count(BOUND) == 1, 'Validation trainer changed')
    if finished:
        require(lines[-1] == 'Finished matched' and lines.count('Finished matched') == 1,
                'No successful paired validation')
    else:
        require(lines == [BOUND], 'Validation has already advanced')


def inspect_process(pid, birth):
    proc = Path('/proc')/str(pid)
    cmd = (proc/'cmdline').read_bytes().decode().rstrip('\0').split('\0')
    expected = ['/usr/bin/python3', '-u', str(QUEUE), 'matched', *TRAINER]
    require(cmd == expected and (proc/'stat').read_text().split()[21] == str(birth)
            and (proc/'cwd').samefile(RUNTIME) and (proc/'fd/1').samefile(LOG),
            'Wrong validation process or output')
    check_log(LOG.read_text().splitlines(), False)


def preflight():
    require(not SELECTION.exists() and not FORMAL.exists(), 'Selection or formal outputs already exist')
    info = json.loads(subprocess.check_output([*PYTHON, RUN, 'preflight'], text=True))
    require(info['commands'] == 201 and info['selection_exists'] is False, 'Unexpected comparison plan')
    for p in (Path(__file__), QUEUE, Path('tools/queue_interhuman_zero_validation.py'),
              Path('tools/check_interhuman_paired_fid.py'), CONTROL/'common_val/hhc_historical.json'):
        info['sources'][str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    require(info['sources'][str(QUEUE)] == info['sources']['tools/queue_interhuman_zero_validation.py'],
            'Validation source mismatch')
    return info


def start(snapshot):
    check_log(LOG.read_text().splitlines(), True)
    require(snapshot == preflight(), 'Dispatch inputs changed while waiting')
    # Freeze validates both complete H5s, their checkpoints, reference embeddings
    # and both FIDs. The dispatcher independently verifies the resulting receipt.
    subprocess.run([*PYTHON, SELECT, 'freeze'], check=True)
    subprocess.run([*PYTHON, SELECT, 'verify'], check=True)
    os.execv(PYTHON[0], [*PYTHON, RUN, 'run'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['check','wait'])
    parser.add_argument('pid', type=int)
    parser.add_argument('birth', type=int)
    args = parser.parse_args()
    require(Path.cwd() == RUNTIME and socket.gethostname() == 'edmond-Z790-Taichi'
            and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
            and os.environ.get('PYTHONPATH') == '/opt/hhc-vq-deps:.', 'Expected Edmond CPU environment')
    fd = os.pidfd_open(args.pid)
    try:
        inspect_process(args.pid, args.birth)
        snapshot = preflight()
        subprocess.run([*PYTHON, SELECT, 'preflight'], check=True)
        inspect_process(args.pid, args.birth)
        print('Verified predecessor and frozen inputs', args.pid, args.birth, flush=True)
        if args.mode == 'check':
            return
        with START.open('x') as stream:
            json.dump(dict(pid=os.getpid(), predecessor=args.pid, birth=args.birth,
                           preflight=snapshot), stream, indent=2)
        select.select([fd], [], [])
    finally:
        os.close(fd)
    start(snapshot)


if __name__ == '__main__':
    main()
