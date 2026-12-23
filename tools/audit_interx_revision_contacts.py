"""Recount cached text and contact diagnostics for the December paper, offline."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.evaluate_interx_llm_robustness import (
    agreement_metrics, canonical_pairs, load_source, presence_metrics, sha256_file,
)

ROOT = Path('output/interx_llm_robustness')
SOURCE = Path('dataset/interx')
POLICIES = {'rule': 'rule_robustness', 'luna': 'codex_luna_strict_v3',
            'terra_reference': 'codex_terra_robustness'}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def matching_category(left, right):
    if left == right:
        return 'ordered' if left else 'both_empty'
    if not left or not right:
        return 'one_empty'
    if {(b, a) for a, b in left} == right:
        return 'global_swap'
    if {tuple(sorted(pair)) for pair in left} == {tuple(sorted(pair)) for pair in right}:
        return 'only_unordered'
    return 'other_part_difference'


def parser_audit(replay):
    require(replay.read_bytes() == (ROOT/'evaluation.json').read_bytes(), 'Changed replay')
    report = json.loads(replay.read_text())['results']
    frozen = json.loads((ROOT/'requests.npz.manifest.json').read_text())
    require(sha256_file(ROOT/'requests.npz') == frozen['output_sha256'], 'Changed panel')
    by_name = {row['name']:row for row in frozen['selected_records']}
    with np.load(ROOT/'requests.npz', allow_pickle=False) as data:
        names = data['names'].astype(str).tolist()
        captions = data['captions'].astype(str).tolist()
        source_ids = data['source_request_indices'].astype(int).tolist()
    require(len(names) == len(set(names)) == len(by_name) == 128, 'Unexpected panel')
    y = []
    for name, text in zip(names, captions):
        item = by_name[name]
        path = SOURCE/'contact'/f'{name}.npy'
        require(item['caption'] == text and item['timing_sha256'] == sha256_file(path), 'Changed label')
        y.append(bool(np.any(np.load(path, allow_pickle=False))))
        require(y[-1] == item['timing_positive'], 'Different timing presence')
    contacts = {}
    result = {'always_contact':presence_metrics([True]*len(y), y)}
    for label, subdir in POLICIES.items():
        indices = {'rule':None, 'luna':source_ids, 'terra_reference':list(range(len(y)))}[label]
        items = load_source(label, SOURCE/f'contact_pairs_{subdir}_test', names, captions, indices)['contacts']
        contacts[label] = items
        binary = presence_metrics(list(map(bool, items)), y)
        require(binary == report[label]['contact_presence_vs_manual_timing'], 'Presence mismatch')
        result[label] = dict(binary=binary, contact_rows=sum(map(len, items)),
                             by_stratum=report[label]['by_stratum'])
    reference = contacts['terra_reference']
    for label in ['rule','luna']:
        pred = contacts[label]
        full = agreement_metrics(pred, reference, range(len(names)))
        require(full == report[label]['part_pair_agreement_vs_terra_reference'], 'Agreement mismatch')
        common = [i for i in range(len(names)) if pred[i] and reference[i]]
        categories = Counter(matching_category(canonical_pairs(a), canonical_pairs(b))
                             for a,b in zip(pred,reference))
        result[label].update(vs_terra=full, exact_set_categories=dict(categories),
                             vs_terra_both_nonempty=agreement_metrics(pred, reference, common))
    result['examples'] = {name:dict(timing_positive=y[names.index(name)],
                                  predictions={k:sorted(canonical_pairs(v[names.index(name)]))
                                               for k, v in contacts.items()})
                          for name in ['G057T002A010R004','G055T004A022R011','G036T003A015R002',
                                       'G013T003A010R003','G013T007A033R018']}
    return result


def simultaneous(clips):
    events, transitions = [], Counter()
    by_count = defaultdict(list)
    require(len({row['name'] for row in clips}) == len(clips), 'Duplicate clip')
    for row in clips:
        frames = defaultdict(list)
        labels = defaultdict(set)
        for track in row['tracks']:
            samples = track['samples']
            require(len(samples) == len(set(s[0] for s in samples)), 'Repeated track frame')
            for t, before, after, *_ in samples:
                require(0 <= t < row['frames'] and np.isfinite([before, after]).all(), 'Invalid frame')
                require(track['pair'] not in labels[t], 'Duplicate active target')
                labels[t].add(track['pair'])
                frames[t].append((abs(before), abs(after)))
        require(sum(map(len,frames.values())) == row['count']
                and [sum(p[i]<=5 for frame in frames.values() for p in frame) for i in (0,1)] == row['near'],
                'Rounded distances disagree with source')
        joint = [values for values in frames.values() if len(values) >= 2]
        if not joint:
            continue
        counts = [0,0]
        for values in joint:
            worst = [max(p[i] for p in values) for i in (0,1)]
            by_count[len(values)].append(worst)
            before, after = [v <= 5 for v in worst]
            transitions[['neither','gained','lost','both'][before*2+after]] += 1
            counts[0] += before
            counts[1] += after
        events.append([len(joint), *counts])
    columns = np.asarray(events)
    require(len(events)>0, 'No overlap')
    den, a, b = columns.T
    sensitivity = {str(n):dict(frames=len(worst), within_mm={
        str(t):(np.asarray(worst) <= t).sum(axis=0).tolist() for t in [3, 5, 10]})
        for n, worst in sorted(by_count.items())}
    return dict(clips=len(events), concurrent_frames=int(den.sum()), hits=[int(a.sum()),int(b.sum())],
                by_active_tracks=sensitivity,
                transitions=dict(transitions), mean_clip_rates=[float(np.mean(c/den)) for c in (a,b)],
                improved=int(sum(b>a)), tied=int(sum(b==a)), worsened=int(sum(b<a)),
                all_frames=[int(sum(c==den)) for c in (a,b)])


def geometry():
    phases = json.loads(Path('output/phase21/summary.json').read_text())
    accepted = [r for r in phases['rows'] if r['events'] and not r['issues']]
    require({r['name'] for r in accepted} == set(phases['names']), 'Phase acceptance mismatch')
    events = [e for row in accepted for e in row['events']]
    require(all(e['passed'] and e['good']==e['frames'] for e in events), 'Incomplete accepted phase')
    phase = {k:phases[k] for k in ['clips','attempted','events','planned_frames','accepted']}
    phase.update(accepted_events=len(events), accepted_hand_frames=sum(e['frames'] for e in events))
    clips = json.loads(Path('output/multi21/review.json').read_text())
    multi = dict(clips=len(clips), tracks=sum(len(r['tracks']) for r in clips),
                 tracked_clips=sum(r['count']>0 for r in clips), track_frames=sum(r['count'] for r in clips),
                 near=[sum(r['near'][i] for r in clips) for i in (0,1)],
                 simultaneous=simultaneous(clips))
    grip = json.loads(Path('output/grip22/summary.json').read_text())
    result = {}
    for field in ('hand','grip'):
        rows = [r for r in grip['audit'] if r[field]]
        result[field] = dict(clips=len(set(r['name'] for r in rows)),
                             **{key:sum(r[key] for r in rows)
                                for key in ('scalar_near','gap_over5','no_support','dorsal_without_support')})
    result['pilots'] = {r['name']:dict(acc=r['acc'], palm_mm=[e['median']['palm_mm'] for e in r['events']],
                                       peak_hold_mm=max(c['peak_hold'][1] for c in r['check']),
                                       peak_edge_mm=max(c['peak_edge'][1] for c in r['check']),
                                       max_elbow_travel_mm=max(c['elbow_travel'] for c in r['check']))
                        for r in grip['pilots']}
    return dict(phase=phase, multi=multi, support=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    sources = [Path(__file__), ROOT/'evaluation.json', ROOT/'requests.npz.manifest.json',
               Path('output/multi21/review.json'), Path('output/phase21/summary.json'),
               Path('output/grip22/summary.json')]
    report = dict(artifacts={p.name if p==Path(__file__) else str(p):sha256_file(p) for p in sources},
                  text=parser_audit(args.replay), geometry=geometry())
    print(report['geometry']['multi'])
    with args.output.open('x') as f:
        f.write(json.dumps(report, indent=2, allow_nan=False)+'\n')
