"""Edmond-only one-shot downstream CPU validation for the paired 50k comparison."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import select
import socket
import subprocess

CONTROL = Path('output/revision_20261223')
MATCHED = Path('output/hhc_mgt_floor16_vq235k_matched_50k_gpu0_20261223')
TOOLS = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_complete(status, pid):
    if (status['pid'] != pid or status['status'] != 'pilot_complete_validation_only'
            or status['step'] != 50000 or status['contract']['conditioning_arm'] != 'matched'
            or status['contract']['steps'] != 50000 or status['formal_test_requested']):
        raise ValueError('Matched training incomplete or not the intended pilot')


def run(arm, pid, birth):
    if socket.gethostname() != 'edmond-Z790-Taichi' or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Expected Edmond CPU service')
    scorer = TOOLS/'interhuman_common_length_val.py'
    exporter = TOOLS/'interhuman_text_only_val_20261223.py'
    references = CONTROL/'common_val'
    bindings = {p: digest(p) for p in [scorer, exporter, references/'baselines.json']}
    if json.loads((references/'baselines.json').read_text())['scorer_sha256'] != bindings[scorer]:
        raise ValueError('Scorer changed after baseline evaluation')
    output = CONTROL/f'zero_{arm}_50k'
    fd = os.pidfd_open(pid)
    proc = Path('/proc')/str(pid)
    expected = MATCHED if arm == 'matched' else output
    if (int((proc/'stat').read_text().split()[21]) != birth or
            str(expected).encode() not in (proc/'cmdline').read_bytes()):
        raise RuntimeError('Wrong predecessor')
    (CONTROL/f'paired_{arm}.started').touch(exist_ok=False)
    print('Bound to', pid, birth, arm, flush=True)
    select.select([fd], [], [])
    os.close(fd)
    if any(digest(p) != sha for p, sha in bindings.items()):
        raise ValueError('Source or reference changed during the wait')
    command = ['/usr/bin/python3', '../../edmond_runtime_namespace.py', '/opt/hhc-env/bin/python', '-u']
    if arm == 'matched':
        check_complete(json.loads((MATCHED/'training_manifest.json').read_text()), pid)
        if output.exists():
            raise FileExistsError(output)
        subprocess.run(command + [str(exporter), arm, str(MATCHED/'latest.pth'), str(output)], check=True)
    # Historical export has its own final H5 validation and atomic rename.
    # Do not depend on matching embeddings from a different CPU environment.
    if not (output/'generations.h5').is_file() or (output/'generations.partial.h5').exists():
        raise RuntimeError('No complete 480-row export')
    subprocess.run(command + [str(scorer), '--hhc', str(output)], check=True)
    print('Finished', arm, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=('historical', 'matched'))
    parser.add_argument('pid', type=int)
    parser.add_argument('birth', type=int)
    args = parser.parse_args()
    run(args.arm, args.pid, args.birth)
