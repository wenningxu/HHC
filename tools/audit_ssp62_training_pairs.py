"""Read the actual Inter-X MGT loader and compare its three effective training sets."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset.dataset_interx_TM import DATALoader_Train

OUT = Path('output/revision_20261223')
ORIGINAL = Path('dataset/interx')


def load(arm, assets, cache):
    manifest = json.loads((cache / 'codebook/_cache_manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError(f'Incomplete cache: {arm}')
    loader = DATALoader_Train('hhi', 64, assets / 'splits/train.txt', 12288, cache / 'codebook',
                              num_workers=0, max_motion_length=38, contact_dir=cache / 'contact_token_label',
                              text_dir=assets / 'texts_processed', beta_dir=assets / 'betas',
                              fallback_text_dir=ORIGINAL / 'texts_processed', fallback_beta_dir=ORIGINAL / 'betas',
                              strict_assets=True)
    data = loader.dataset
    if len(data.data_dict) != manifest['eligible_train_samples']:
        raise ValueError(f'Cache and loader counts differ: {arm}')
    active = data.name_list[data.pointer:]
    print(arm, len(active), len(loader), flush=True)
    return data, active, dict(cached=len(data.data_dict), active=len(active), batches=len(loader))


def main():
    base, base_ids, original = load('original', ORIGINAL, OUT / 'cache_original')
    random, ids, rand_stats = load('random', OUT / 'ssp62_random', OUT / 'cache_random')
    repaired, rep_ids, rep_stats = load('repaired', Path('dataset/interx_shape_ssp62_physical_full6238_reviewfiltered_20260930'), OUT / 'cache_repaired')
    if ids != rep_ids or random.data_dict.keys() != repaired.data_dict.keys():
        raise ValueError('Mismatched cache identities or active sample order')
    if [i for i in ids if i in base.data_dict] != list(base_ids):
        raise ValueError('Different original training samples or order')
    changed = np.zeros(3, dtype=np.int64)
    total = identical = 0
    for name in ids:
        a, b = random.data_dict[name], repaired.data_dict[name]
        for key in ('contact', 'betas', 'gender', 'text', 'length'):
            if not np.array_equal(a[key], b[key]):
                raise ValueError(f'{name}: {key} mismatch')
        if name in base.data_dict:
            for entry in (a, b):
                if not np.array_equal(entry['m_token_list'], base.data_dict[name]['m_token_list']):
                    raise ValueError(f'{name}: original tokens changed')
            continue
        diff = a['m_token_list'][:37] != b['m_token_list'][:37]
        changed += diff.sum(0)
        total += len(diff)
        identical += int(not diff.any())
    report = dict(original=original, random=rand_stats, repaired=rep_stats,
                  active_augmented=len(ids)-len(base_ids), identical_prefixes=identical,
                  first_37_tokens_before_random_drop=total, changed_body_hand_root=changed.tolist())
    (OUT / 'training_pairs.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report)


if __name__ == '__main__':
    main()
