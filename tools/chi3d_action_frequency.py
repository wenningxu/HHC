"""Label-only CHI3D calibration, with each subject group held out in turn."""
from collections import Counter
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.score_chi3d_action_probe import PROMPTS, compare_action, load_labels, unordered_pairs


def most_frequent(signatures, k=5):
    counts = Counter(pair for signature in signatures for pair in set(signature))
    if not counts:
        raise ValueError('Missing contact signatures')
    return set(sorted(counts, key=lambda pair: (-counts[pair], pair))[:k])


def split_groups(directory, group, labels):
    def read(name):
        ids = (directory / f'heldout_{group.lower()}' / f'{name}.txt').read_text().split()
        if len(ids) != len(set(ids)):
            raise ValueError(f'Duplicate clips in {name}')
        return set(ids)

    train, validation, test = map(read, ('train', 'validation', 'test'))
    if (train | validation | test != set(labels) or train & validation or
            test != {key for key in labels if key.startswith(group + '_')} or
            (train | validation) & test):
        raise ValueError('Invalid group split')
    return train, test


def evaluate(labels, directory):
    signatures = {key: unordered_pairs(row['smplx_signature']['region_id']) for key, row in labels.items()}
    if {key.split('_')[1] for key in signatures} != set(PROMPTS) or not all(signatures.values()):
        raise ValueError('Unexpected labels')
    rows = []
    for group in ('G2', 'G3', 'G4'):
        train, test = split_groups(directory, group, labels)
        pooled = most_frequent(signatures[key] for key in train)
        for action in PROMPTS:
            def matching(ids):
                return [signatures[key] for key in sorted(ids) if key.split('_')[1] == action]

            references = matching(test)
            if not references:
                raise ValueError(f'No held-out examples of {action}')
            conditional = most_frequent(matching(train))
            rows.append(dict(group=group, action=action, train=len(train), test=len(test),
                             unconditional=compare_action(pooled, references),
                             by_action=compare_action(conditional, references)))
    metrics = ('mean_recall', 'mean_f1', 'any_hit', 'predicted')
    summary = {}
    for group in ('G2', 'G3', 'G4', 'macro'):
        subset = [r for r in rows if group in ('macro', r['group'])]
        summary[group] = {m: {k: float(np.mean([r[m][k] for r in subset])) for k in metrics}
                          for m in ('unconditional', 'by_action')}
    return dict(summary=summary, rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/home/wenning/projects/MMM/dataset/chi3d'))
    parser.add_argument('--splits', type=Path, default=Path('configs/chi3d_cv'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(load_labels(args.root), args.splits)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(result['summary'])
