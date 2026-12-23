"""Expected exposure of each source action at fixed Inter-X update counts."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_ssp62_training_pairs import load, ORIGINAL, OUT
from tools.diagnose_mm_repeat_collapse import sha256_file

FIXED = Path('dataset/interx_shape_ssp62_physical_full6238_reviewfiltered_20260930')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def category(name):
    return re.fullmatch(r'G\d{3}T\d{3}(A\d{3})R\d{3}', name).group(1)


def alignment(data, ids, source):
    captions, augmented_captions = set(), set()
    n = changed = same_length = same_visible_length = same_prefix = copied = 0
    duplicated, thresholds = Counter(), Counter()
    active = set(ids)
    for name in ids:
        value = data.data_dict[name]
        if name not in source:
            captions.update(r['caption'] for r in value['text'])
            continue
        augmented_captions.update(r["caption"] for r in value["text"])
        n += 1
        original = source[name]
        duplicated[original] += 1
        if original not in active:
            old = data.data_dict[original]
            require(old['length'] < 20 <= value['length'] and old['text'] == value['text'],
                    'Unexpected unpaired clip')
            thresholds[f"{old['length']} to {value['length']}"] += 1
            continue
        counterpart = data.data_dict[original]
        if counterpart['text'] == value['text']:
            copied += 1
        changed += int(not np.array_equal(counterpart['betas'],value['betas']))
        a, b = [v['m_token_list'] for v in (counterpart, value)]
        same_length += int(len(a) == len(b))
        same_visible_length += int(len(a[:37]) == len(b[:37]))
        same_prefix += int(np.array_equal(a[:37], b[:37]))
    require(max(duplicated.values()) == 1, 'Multiple augmented copies of one source')
    return dict(augmented=n, active_counterpart=len(set(duplicated)&active), different_beta=changed,
                identical_caption_lists=copied, original_unique_caption_strings=len(captions),
                augmented_unique_caption_strings_added=len(augmented_captions - captions),
                threshold_crossing=dict(thresholds), same_raw_token_length=same_length,
                same_visible_length=same_visible_length,
                identical_first_37_token_triples=same_prefix)


def exposure(original, extra, steps):
    total = original+extra
    draws = steps*64
    return dict(steps=steps, draws=draws, expected_original_rows=draws*original/total,
                expected_augmented_rows=draws*extra/total, original_only_per_source=draws/original,
                mixed_per_unpaired_source=draws/total, mixed_per_paired_source=2*draws/total)


def run():
    paths = [OUT/'ssp62_random/materialization_manifest.json', FIXED/'materialization_manifest.json']
    bound = json.loads((OUT/'paired_control.json').read_text())
    mappings = []
    for p, ref in zip(paths, ['control_sha256','repaired_sha256']):
        require(sha256_file(p) == bound[ref], 'Dataset changed')
        rows = json.loads(p.read_text())['asset_records']
        mapping = {r['augmented_name']:r['source_name'] for r in rows}
        require(len(rows) == len(mapping) == len(set(mapping.values())) == 4148, 'Non-unique source')
        mappings.append(mapping)
    require(mappings[0]==mappings[1], 'Mismatched sources')
    source = mappings[0]
    paired = json.loads((OUT/'training_pairs.json').read_text())
    arms = {}
    for name, assets in [('random', OUT/'ssp62_random'), ('repaired', FIXED)]:
        data, ids, stats = load(name, assets, OUT/f'cache_{name}')
        require(stats == paired[name], 'Different active split')
        if arms:
            require(active == list(ids), 'Different active data order')
        active = list(ids)
        arms[name] = alignment(data, active, source)
        del data
    extra = [source[k] for k in active if k in source]
    original = [k for k in active if k not in source]
    _, original_ids, stats = load('original', ORIGINAL, OUT/'cache_original')
    require(stats==paired['original'] and list(original_ids)==original and
            len(set(original)) == len(original) == paired['original']['active'] and
            len(extra) == paired['active_augmented'], 'Counts changed')
    counts = Counter(map(category, original))
    addition = Counter(map(category, extra))
    require(set(addition) <= set(counts), 'Unknown category')
    by_class = {k:dict(original=v, extra=addition[k], relative_draws=(v+addition[k])/len(active)/(v/len(original)))
                for k, v in sorted(counts.items())}
    tv = .5*sum(abs(v/len(original)-(v+addition[k])/len(active)) for k,v in counts.items())
    return dict(split='train', implementation_sha256=sha256_file(Path(__file__)),
                loader_sha256=sha256_file(Path('dataset/dataset_interx_TM.py')),
                source_manifest_sha256=[sha256_file(p) for p in paths], active_original=len(original),
                active_augmented=len(extra), action_classes=len(counts), classes_augmented=len(addition),
                class_total_variation=tv, categories=by_class, alignment=arms,
                expected=[exposure(len(original), len(extra), n) for n in [10000,50000]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    result = run()
    print({k:v for k,v in result.items() if k!='categories'})
    with args.out.open('x') as f:
        f.write(json.dumps(result, indent=2, allow_nan=False)+'\n')
