"""Rebuild the pre-optimization SSP-3D samples using the original mesh floors."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.materialize_interx_shape_augmentation import atomic_json, atomic_npz
from utils.interx_physical_ground import encode_physical_pair, place_pair_on_mesh_ground
from utils.interx_shape_augmentation import SAMPLE_SCHEMA, validate_materialized_interx_shape_augmentation
from utils.interx_shape_augmentation_plan import canonical_sha256, sha256_file, validate_interx_shape_augmentation_plan


def pre_fit(raw, floors):
    """Keep poses and all trajectories, changing only constant ground/origin offsets."""
    if raw.ndim != 3 or raw.shape[1:] != (56, 6) or not np.isfinite(raw).all():
        raise ValueError('Expected finite raw Inter-X poses and translations')
    people = [dict(trans=raw[:, 55, j:j+3], poses=raw[:, :55, j:j+3]) for j in (0, 3)]
    return encode_physical_pair(place_pair_on_mesh_ground(people, floors))


def paired_counts(original, control):
    if original['counts'] != control['counts'] or original['original'] != control['original']:
        raise ValueError('Original data differ')
    for split in ('train', 'val', 'all'):
        if original['splits'][split]['sha256'] != control['splits'][split]['sha256']:
            raise ValueError(f'{split} order differs')
    properties = ('augmented_name', 'source_name', 'motion_frames', 'betas', 'genders',
                  'contact_file_sha256', 'text_file_sha256')
    equal = 0
    for a, b in zip(original['asset_records'], control['asset_records'], strict=True):
        for key in properties:
            if a[key] != b[key]:
                raise ValueError(f"{a['augmented_name']}: {key} differs")
        equal += a['motion_sha256'] == b['motion_sha256']
    return dict(original['counts'], identical_augmented_motions=equal)


def build_inputs(manifest, src, dest):
    plan = Path(manifest['plan'])
    _, records_path, records, train_motion, train_split = validate_interx_shape_augmentation_plan(plan)
    train_ids = set(train_split.read_text().split())
    records = {r['augmented_name']: r for r in records}
    shards = {}
    for item in manifest['optimization_completions']:
        path = Path(item['path'])
        for name in json.loads(path.read_text())['completed_names']:
            shards[name] = path.parent
    contract = dict(plan=str(plan), plan_sha256=sha256_file(plan), plan_records=str(records_path),
                    plan_records_sha256=sha256_file(records_path), optimizer=dict(mode='random_shape_only',
                    iterations=0, ground='full_sequence_actual_mesh_floor', origin='common_p1'),
                    paired_manifest_sha256=sha256_file(src), implementation_sha256=sha256_file(Path(__file__)))
    digest = canonical_sha256(contract)
    names = []
    dest.mkdir(parents=True, exist_ok=False)
    with h5py.File(train_motion) as h5:
        for asset in manifest['asset_records']:
            name, source = asset['augmented_name'], asset['source_name']
            record = records[name]
            if source != record['source_name'] or source not in train_ids:
                raise ValueError(f'{name}: invalid training source')
            side = json.loads((shards[name] / f'{name}.json').read_text())
            ground = side['diagnostics']['ground_alignment']
            if (ground['policy'] != 'full_sequence_actual_mesh_floor' or
                    ground['output_coordinates'] != 'physical_pair_common_p1_origin'):
                raise ValueError(f'{name}: incompatible ground convention')
            raw = h5[source][record['crop_start']:record['crop_stop']]
            floors = ground['new_mesh_floors_m']
            people, origin = pre_fit(raw, floors)
            hashes = {}
            for i, person in enumerate(people):
                dst = dest / f'{name}_p{i+1}.npz'
                atomic_npz(dst, poses=person['poses'].reshape(len(raw), 165), trans=person['trans'],
                           betas=np.asarray(asset['betas'][i], np.float32), gender=asset['genders'][i])
                hashes[f'output_p{i+1}_sha256'] = sha256_file(dst)
            atomic_json(dest / f'{name}.json', dict(schema=SAMPLE_SCHEMA, source_name=source,
                        augmented_name=name, run_contract_sha256=digest, plan_record_sha256=canonical_sha256(record),
                        paired_sidecar_sha256=asset['optimization_sidecar_sha256'], new_mesh_floors_m=floors,
                        common_export_origin=origin.tolist(), **hashes))
            names.append(name)
    atomic_json(dest / '_completion_manifest.json', dict(**contract, contract_sha256=digest,
                completed_names=names, complete=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paired', type=Path, default=Path('dataset/interx_shape_ssp62_physical_full6238_reviewfiltered_20260930'))
    parser.add_argument('--out', type=Path, default=Path('output/revision_20261223'))
    args = parser.parse_args()
    src = args.paired / 'materialization_manifest.json'
    dest, overlay = args.out / 'prefit', args.out / 'ssp62_random'
    source = validate_materialized_interx_shape_augmentation(args.paired, src)
    if source['augmentation_mode'] != 'optimized':
        raise ValueError('Paired reference must contain optimized motions')
    if not (dest / '_completion_manifest.json').exists():
        build_inputs(source, src, dest)
    if json.loads((dest / '_completion_manifest.json').read_text())['paired_manifest_sha256'] != sha256_file(src):
        raise ValueError('Paired reference changed')
    target = overlay / 'materialization_manifest.json'
    if not target.exists():
        subprocess.run([sys.executable, 'tools/materialize_interx_shape_augmentation.py',
                        '--optimization-dir', dest, '--plan', source['plan'], '--output-root', overlay], check=True)
    control = validate_materialized_interx_shape_augmentation(overlay, target)
    result = paired_counts(source, control)
    result.update(repaired_sha256=sha256_file(src), control_sha256=sha256_file(target))
    atomic_json(args.out / 'paired_control.json', result)
    print(result)


if __name__ == '__main__':
    main()
