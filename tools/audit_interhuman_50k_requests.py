"""Rebuild the frozen requests and cross-check the December training split on CPU."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset.interhuman_fair_requests import InterHumanValidationRequestDataset, canonical_sha256
from dataset.interhuman_smpl_canonical import CanonicalMGTData
from tools.build_interhuman_fair_requests import build_replication
from tools.build_interhuman_mm_requests import build_mm_replication
from tools.build_interhuman_validation_requests import build_validation_request
from tools.export_hhc_text_only_formal_cloud import load_requests
from tools.hhc_text_only_formal_contract import file_sha, read_json, require, validate_manifests, VAL_REQUEST_SHA

DATA = Path('dataset/interhuman_smpl_interx_layout_v1_20261004')
MAIN = Path('output/interhuman_fair_requests_v3/manifest.json')
MM = Path('output/interhuman_fair_mm_requests/manifest.json')


def check_shared(main, mm):
    shared = 0
    for row in mm:
        pos = row['source_position_in_full_1098_order']
        if pos < len(main):
            common = {k: v for k, v in row.items() if k not in ('prompt_index', 'source_position_in_full_1098_order')}
            require(pos >= 0 and dict(common, position=pos) == main[pos], 'Different main/MM shared request')
            shared += 1
    return shared


def audit():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Hide CUDA')
    splits = {k: (DATA/'split'/f'{k}.txt').read_text().splitlines() for k in ('train', 'val', 'test')}
    combined = sum(splits.values(), [])
    require(len(combined) == len(set(combined)), 'Duplicate IDs within/across raw splits')
    train = CanonicalMGTData(DATA).ids
    require(set(train) <= set(splits['train']) and len(train) == len(set(train)), 'Training ID mismatch')
    validation = InterHumanValidationRequestDataset()
    val = validation.requests
    val_ids = {r['identifier'] for r in val}
    require(len(val_ids) == 480 and val_ids <= set(splits['val'])
            and canonical_sha256(val) == VAL_REQUEST_SHA
            and val == build_validation_request(validation.adapter)['requests'], 'Different val panel')
    mmval = read_json('output/interhuman_validation_mm_requests/validation_mm.json')
    require(mmval['requests'] == [dict(r, prompt_index=i) for i, r in enumerate(val[:100])]
            and mmval['repeats'] == 11 and mmval['pairs'] == 10, 'Different training validation subset')
    validate_manifests(MAIN, MM)
    paths = dict(main_manifest=dict(path=MAIN), mm_manifest=dict(path=MM))
    eligible = validation.adapter.split_ids('test', require_text=True)
    require(len(set(eligible)) == 1098 and set(eligible) <= set(splits['test']), 'Ineligible test IDs')
    main_ids, mm_ids, counts, shared = Counter(), Counter(), Counter(), []
    for rep in range(20):
        main = load_requests(paths, 'main', rep)[0]
        mm = load_requests(paths, 'mm', rep)[0]
        require(main == build_replication(validation.adapter, eligible, rep, 1234, 96)['requests'],
                f'Changed main requests, replication {rep}')
        require(mm == build_mm_replication(validation.adapter, rep)['requests'],
                f'Changed MM requests, replication {rep}')
        shared.append(check_shared(main, mm))
        main_ids.update(row['identifier'] for row in main)
        mm_ids.update(row['identifier'] for row in mm)
        counts.update(row['processed_length'] % 4 for row in main)
    require(set(main_ids) == set(eligible) and set(mm_ids) <= set(eligible), 'Test coverage mismatch')
    return dict(protocol='clip IDs and request reconstruction only; no inference',
                raw_split_counts={k: len(v) for k, v in splits.items()}, raw_id_duplicates=0,
                train_ids=len(train), train_ids_sha256=canonical_sha256(train), val_ids=len(val_ids),
                train_val_test_id_overlap=0, main_count=sum(main_ids.values()), mm_count=sum(mm_ids.values()),
                main_ids=len(main_ids), mm_ids=len(mm_ids), common_main_mm_by_replication=shared,
                removed_frames_histogram=dict(counts), val_request_sha256=VAL_REQUEST_SHA,
                main_manifest_sha256=file_sha(MAIN), mm_manifest_sha256=file_sha(MM),
                script_sha256=file_sha(__file__))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    result = audit()
    with args.out.open('x') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    print(result)
