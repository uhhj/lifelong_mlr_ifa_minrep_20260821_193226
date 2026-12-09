"""Select an observed B1 dense-placement start from the 20 D25 training episodes."""
import ast
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def slider_bounds(path):
    tree = ast.parse(path.read_bytes())
    assignments = [a.value for a in ast.walk(tree) if isinstance(a, ast.Assign)
                   and any(isinstance(t, ast.Attribute) and t.attr == 'joint_ranges'
                           for t in a.targets)]
    definition, = assignments
    mrad = np.trunc(np.array(ast.literal_eval(definition)) * 1000)
    return np.rad2deg(mrad / 1000) * 1000


def joint_command(target):
    assert target['origin'] == 'direct_can_rx'
    frames = [bytes.fromhex(frame) for frame in target['frame_hex'][:3]]
    mdeg = np.array([joint for frame in frames for joint in struct.unpack('>ii', frame)])
    assert np.array_equal(mdeg, np.rint(np.rad2deg(target['joints_rad'])*1000))
    return mdeg


def calculate(project, recordings):
    project = Path(project)
    root = project / 'offline_diagnostics' / 'b1_d_train50_20261209'
    cache = root / 'cache'
    audit = project / 'diagnostics' / 'b1_train_audit_20261209' / 'results'
    recordings = Path(recordings)
    joint = project / 'official_ui_teleop_v1' / 'scripts' / 'joint_control_window.py'
    pre = read(cache / 'preflight.json')
    fixed = read(cache / 'selection.json')
    meta = read(cache / 'metadata.json')
    assert sha(cache / 'selection.json') == pre['dataset_manifest_sha256'] == meta['dataset_manifest_sha256']
    assert sha(cache / 'metadata.json') == pre['hashes']['metadata.json']
    assert sha(cache / 'state.npy') == pre['hashes']['state.npy']
    assert sha(audit / 'train_candidates.json') == fixed['candidate_index_sha256']
    assert read(root / 'evaluation/selection.json')['epoch'] == 25
    audit_by_id = {ep['episode']:ep for ep in read(audit / 'episode_audit.json')}
    selected = {ep['id'] for ep in fixed['splits']['train'] if ep['group'] == '密集摆位'}
    episodes = [ep for ep in meta['episodes'] if ep['episode_id'] in selected]
    assert len(episodes) == len(selected) == 20
    state = np.load(cache / 'state.npy', mmap_mode='r', allow_pickle=False)
    rows, commands = [], []
    for ep in episodes:
        assert ep['split'] == 'train' and ep['group'] == '密集摆位'
        rec = audit_by_id[ep['episode_id']]
        assert rec['decision'] == 'accepted'
        source = recordings / ep['episode_id'] / 'alignment.jsonl'
        assert sha(source) == rec['source_hashes']['alignment_sha256']
        assert rec['training_rows_inclusive'] == ep['source_rows_inclusive']
        first = ep['source_rows_inclusive'][0]
        item = json.loads(source.read_bytes().splitlines()[first])
        raw_joints = np.array(item['feedback']['joints_rad'], dtype=float)
        cached = state[ep['start'], :6]
        assert np.array_equal(raw_joints.astype(cached.dtype), cached)
        radians = np.array(cached, dtype=float)
        # PiPER SDK angles use 0.001 degree. The I1 preset rounds the six feedback axes.
        mdeg = np.rint(np.rad2deg(radians) * 1000).astype(int)
        assert np.array_equal(mdeg, np.rint(np.rad2deg(raw_joints) * 1000).astype(int))
        rows.append(mdeg)
        commands.append(joint_command(item['target']))
    rows = np.array(rows)
    commands = np.array(commands)
    distances = np.linalg.norm((rows[:, None] - rows[None, :]) / 1000, axis=2)
    np.fill_diagonal(distances, np.inf)
    ordered = np.sort(distances, axis=1)
    bounds = slider_bounds(joint)
    available = np.flatnonzero(np.all((rows >= bounds[:,0]) & (rows <= bounds[:,1]), axis=1))
    def pick(k, choices):
        return min(choices, key=lambda i: (ordered[i,k-1], ordered[i,:k].mean(), tuple(rows[i])))
    # Retain I1's approximately 1/4-sample local neighbourhood (15 of 61, 5 of 20).
    k = round(len(rows) / 4)
    result = pick(k, range(len(rows)))
    restricted = pick(k, available) if len(available) else None
    source = episodes[result]
    all_rows, all_commands = [], []
    all_ranks = []
    for entry in read(audit / 'train_candidates.json'):
        if entry['group'] != '密集摆位':
            continue
        episode_id = entry['id']
        path = recordings / episode_id / 'alignment.jsonl'
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == audit_by_id[episode_id]['source_hashes']['alignment_sha256']
        frames = raw.splitlines()
        first=entry['source_rows_inclusive'][0]
        item = json.loads(frames[first])
        all_rows.append(np.rint(np.rad2deg(item['feedback']['joints_rad']) * 1000).astype(int))
        all_commands.append(joint_command(item['target']))
        all_ranks.append(entry['reverse_rank'])
        if entry['reverse_rank']==source['reverse_rank']:
            initial=[json.loads(f) for f in frames[:first+2]]
            assert all(np.array_equal(np.rint(np.rad2deg(el['feedback']['joints_rad'])*1000),rows[result]) for el in initial)
            assert all(el['target'] is None for el in initial[:first])
            assert all(np.array_equal(joint_command(el['target']),commands[result]) for el in initial[first:first+2])
            source_frames_hex = item['target']['frame_hex'][:3]
    all_rows = np.array(all_rows)
    all_commands = np.array(all_commands)
    assert len(all_rows) == 52
    all_d = np.linalg.norm((all_rows[:,None] - all_rows[None,:])/1000, axis=2)
    np.fill_diagonal(all_d, np.inf)
    all_order = np.sort(all_d, axis=1)
    all_k = round(len(all_rows) / 4)
    all_choice = min(range(len(all_rows)), key=lambda i:(all_order[i,all_k-1],all_order[i,:all_k].mean(),tuple(all_rows[i])))
    aidx = all_ranks.index(source['reverse_rank'])
    assert np.array_equal(rows[result], all_rows[aidx])
    assert np.array_equal(commands[result], all_commands[aidx])
    def command_stats(r,c,ranks,k):
        legal=np.flatnonzero(abs(r[:,4])<=70000)
        pair=np.linalg.norm((r[:,None]-r[None,:])/1000,axis=2)
        np.fill_diagonal(pair,np.inf)
        radii=np.sort(pair,axis=1)
        best=min(legal,key=lambda i:(radii[i,k-1],radii[i,:k].mean(),tuple(r[i])))
        return dict(feedback_j5_at_or_under_70=len(legal),commands_j5_at_or_under_70=int(np.sum(abs(c[:,4])<=70000)),
                    commands_j5_exactly_70=int(np.sum(c[:,4]==70000)),j5_command_range_deg=(np.array([c[:,4].min(),c[:,4].max()])/1000).tolist(),
                    nearest_dense_legal_feedback_rank=ranks[best],k=k,legal_feedback_neighborhood_radius_deg=round(float(radii[best,k-1]),6),
                    legal_feedback_distance_to_training_medoid_deg=round(float(np.linalg.norm((r[best]-rows[result])/1000)),6))
    crosscheck = dict(records=len(all_rows),k=all_k,independent_medoid_reverse_rank=all_ranks[all_choice],
                      independent_medoid_deg=(all_rows[all_choice]/1000).tolist(),
                      euclidean_to_training_target_deg=round(float(np.linalg.norm((all_rows[all_choice]-rows[result])/1000)),6),
                      max_axis_difference_deg=round(float(np.max(abs(all_rows[all_choice]-rows[result]))/1000),6),
                      training_target_radius_in_all_deg=round(float(all_order[aidx,all_k-1]),6),
                      all_medoid_radius_deg=round(float(all_order[all_choice,all_k-1]),6))
    return dict(schema='b1-d25-dense-start-v1', population='D25 dense-placement training episodes',
                source_kind='select by first retained synchronized feedback; command from same recorded CAN frame', records=len(rows),
                nearest_other=k, observed_feedback_mdeg=rows[result].tolist(), observed_feedback_deg=(rows[result]/1000).tolist(),
                target_mdeg=commands[result].tolist(),target_deg=(commands[result]/1000).tolist(),
                command_origin='direct_can_rx',source_frame_hex=source_frames_hex,
                initial_can_cmd_equal_rows_zero_based=[source['trim_lo'],source['trim_lo']+1],
                j5_train=command_stats(rows,commands,[e['reverse_rank'] for e in episodes],k),
                j5_all_accepted_dense=command_stats(all_rows,all_commands,all_ranks,all_k),
                episode=source['episode_id'], reverse_rank=source['reverse_rank'],
                original_row_zero_based=source['source_rows_inclusive'][0], cache_row=source['start'],
                count_inside_existing_slider_bounds=len(available), existing_slider_bounds_deg=(bounds/1000).tolist(),
                slider_compatible_reverse_rank=(None if restricted is None else episodes[restricted]['reverse_rank']),
                selected_minus_slider_min_deg=((rows[result]-bounds[:,0])/1000).round(6).tolist(),
                selected_minus_slider_max_deg=((rows[result]-bounds[:,1])/1000).round(6).tolist(),
                neighbor_radius_deg=round(float(ordered[result,k-1]),6),
                neighbor_average_deg=round(float(ordered[result,:k].mean()),6),
                neighbors_within_1_degree=int((distances[result]<=1).sum()),
                neighbors_within_2_degrees=int((distances[result]<=2).sum()),
                min_deg=(rows.min(axis=0)/1000).tolist(), max_deg=(rows.max(axis=0)/1000).tolist(),
                sensitivity_reverse_rank={str(n):episodes[pick(n,range(len(rows)))]['reverse_rank'] for n in (3,4,5,6,8,10,15)},
                crosscheck_all_accepted_dense=crosscheck,
                metadata_sha256=sha(cache/'metadata.json'), fixed_split_sha256=sha(cache/'selection.json'),
                state_sha256=sha(cache/'state.npy'), source_alignment_sha256=audit_by_id[source['episode_id']]['source_hashes']['alignment_sha256'])


if __name__ == '__main__':
    print(json.dumps(calculate(*sys.argv[1:]), ensure_ascii=False, allow_nan=False))
