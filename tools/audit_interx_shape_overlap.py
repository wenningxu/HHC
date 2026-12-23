"""Check exact SMPL-X shape reuse across the unchanged Inter-X split lists."""
import json
from pathlib import Path

import numpy as np

ROOT = Path('dataset/interx')
AUGMENTED = Path('output/revision_20261223/ssp62_random')


def shapes(root, ids):
    pairs = []
    for name in sorted(ids):
        with np.load(root / 'betas' / f'{name}.npz', allow_pickle=False) as data:
            beta = data['betas'].astype(np.float32)
            genders = data['gender']
        if (beta.shape != (2, 10) or not np.isfinite(beta).all() or genders.shape != (2,)
                or not set(genders) <= {'male', 'female'}):
            raise ValueError(name)
        pairs.append(tuple((g, *b) for g, b in zip(genders, beta)))
    return pairs


def describe(pairs, train):
    people = {person for pair in pairs for person in pair}
    seen = {person for pair in train for person in pair}
    return dict(sequences=len(pairs), unique_shapes=len(people), unique_seen=len(people & seen),
                unique_pairs=len(set(pairs)), ordered_pairs_seen=len(set(pairs) & set(train)),
                both_seen=sum(a in seen and b in seen for a, b in pairs),
                one_seen=sum((a in seen) != (b in seen) for a, b in pairs),
                neither_seen=sum(a not in seen and b not in seen for a, b in pairs))


def main():
    splits = {name: (ROOT / 'splits' / f'{name}.txt').read_text().split() for name in ('train', 'val', 'test')}
    all_ids = sum(splits.values(), [])
    if len(all_ids) != len(set(all_ids)):
        raise ValueError('Duplicate motion ID')
    combined = (AUGMENTED / 'splits/train.txt').read_text().split()
    extra = set(combined) - set(splits['train'])
    if (extra & set(all_ids) or len(extra) + len(splits['train']) != len(combined)
            or not set(splits['train']) <= set(combined)):
        raise ValueError('Invalid augmented split')
    train = shapes(ROOT, splits['train'])
    donors = shapes(AUGMENTED, extra)
    result = dict(protocol='full split lists, gender and 10 float32 SMPL-X betas, exact equality',
                  train=describe(train, []), added=describe(donors, train))
    for split in ('val', 'test'):
        pairs = shapes(ROOT, splits[split])
        result[split] = dict(original=describe(pairs, train), augmented=describe(pairs, train + donors))
    (AUGMENTED.parent / 'shape_overlap.json').write_text(json.dumps(result, indent=2) + '\n')
    print(result)


if __name__ == '__main__':
    main()
