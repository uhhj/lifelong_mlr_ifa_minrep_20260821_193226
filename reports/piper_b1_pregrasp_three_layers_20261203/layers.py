"""Trace offline snapshots through their archived raw policy, CAN receipts and feedback."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
from scipy.spatial.transform import Rotation


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(s) for s in path.open('rb')]


def stats(values):
    if not len(values):
        return None
    keys = ['min', 'p10', 'median', 'p90', 'max']
    return dict(zip(keys, np.percentile(values, [0, 10, 50, 90, 100]).round(4).tolist()))


def actual_orientation(rot, reference):
    xyzw = Rotation.from_matrix(reference.T @ rot).as_quat()
    return (np.degrees(2 * np.arctan2(xyzw[2], xyzw[3])) + 180) % 360 - 180


def median(items, key):
    return float(np.median([r[key] for r in items]))


def unique(rows, key):
    result = {row[key]: row for row in rows}
    assert len(result) == len(rows)
    return result


def assemble_inputs(inputs, predictions, trace):
    by_input = unique(inputs, 'stamp')
    by_prediction = unique(predictions, 'stamp')
    groups = defaultdict(list)
    for receipt in trace:
        if receipt['event'] == 'arm_target_sent':
            groups[receipt['prediction_ns']].append(receipt)
    packets = []
    for stamp, group in groups.items():
        row = by_prediction[stamp]
        observation = by_input[stamp]
        assert observation['plan']['chunk_stamp'] <= stamp
        assert observation['predicted_ns'] <= group[0]['mono_ns']
        assert np.array_equal(observation['p'], row['ode_raw_target'])
        assert np.array_equal(row['p'], row['ode_raw_target'])
        assert [x['can_id'] for x in group] == [0x155, 0x156, 0x157] == row['sent_ids']
        assert all(row['send_started_ns'] <= x['mono_ns'] <= row['send_finished_ns'] for x in group)
        assert group[0]['mono_ns'] <= group[1]['mono_ns'] <= group[2]['mono_ns']
        raw = np.asarray(row['ode_raw_target'][:6])
        sent = np.asarray(row['sent'][:6])
        assert np.allclose(sent - raw, row['actuator_limit_delta'][:6], rtol=0, atol=1e-10)
        encoded = np.asarray(group[0]['joints_mdeg'])
        assert all(np.array_equal(x['joints_mdeg'], encoded) for x in group)
        assert np.allclose(np.degrees(sent) * 1000, encoded, rtol=0, atol=1.001)
        packets.append(dict(stamp=stamp, chunk=observation['plan']['chunk_stamp'],
                            offset=observation['plan']['offset'], issued=observation['predicted_ns'],
                            first=group[0]['mono_ns'], last=group[2]['mono_ns'], raw=raw,
                            wire=np.radians(encoded / 1000.), limit=sent - raw))
    packets.sort(key=lambda p: p['last'])
    assert {p['stamp'] for p in packets} == {p['stamp'] for p in predictions if p.get('sent_ids')}
    assert all(a['last'] < b['first'] for a,b in zip(packets,packets[1:]))
    return packets


def passive_wire_check(work, trace, packets):
    root = work.parent/'diagnostics/pika_usb_evidence'
    sessions = sorted(root.glob('pair_20261202_*'))
    if not sessions:
        return {'available':False}
    first, last = packets[0]['first'], packets[-1]['last']
    samples = []
    ids = Counter()
    for folder in sessions:
        log = folder/'can.log'
        wall, mono = map(int, (folder/'timeline.txt').read_text().split()[:2])
        if mono > last:
            continue
        local = []
        for line in log.open():
            time, _, frame = line.split()[:3]
            id_hex, _, payload = frame.partition('#')
            sec,frac = time.strip('()').split('.')
            t = int(sec)*10**9+int(frac.ljust(9,'0'))-wall+mono
            if first-5_000_000 <= t <= last+5_000_000:
                ids[id_hex]+=1
                if id_hex in ('155','156','157'):
                    local.append((t,int(id_hex,16),struct.unpack('>ii',bytes.fromhex(payload))))
        if local:
            samples.extend(local)
    if not samples:
        return {'joint_command_capture_available':False,'observed_can_ids':dict(ids)}
    receipts = [r for r in trace if r['event']=='arm_target_sent']
    offsets = []
    used = set()
    for r in receipts:
        i = r['can_id']-0x155
        expected = tuple(r['joints_mdeg'][2*i:2*i+2])
        choices = [(abs(t-r['mono_ns']),k,t) for k,(t,c,pair) in enumerate(samples)
                   if k not in used and c==r['can_id'] and pair==expected and abs(t-r['mono_ns'])<=5_000_000]
        if choices:
            _,k,t = min(choices)
            used.add(k)
            offsets.append((t-r['mono_ns'])/1e6)
    return dict(joint_command_capture_available=True,observed_can_ids=dict(ids),receipts=len(receipts),sampled_frames=len(samples),same_pair_unique_matches=len(used),
                capture_minus_arm_receipt_ms=stats(offsets),matching_window_ms=5)


def group_metrics(rows):
    keys = ['radial_mm', 'twist_deg', 'all23_medoid_twist_deg', 'j6_deg', 'tool_z_mm']
    return {label:{k:stats([r[label][k] for r in rows]) for k in keys}
            for label in ['raw', 'sent', 'feedback']}


def summarize(rows):
    output = dict(n=len(rows))
    if not rows:
        return output
    output['layers'] = group_metrics(rows)
    output['unique_sent_packets'] = len({r['packet_stamp'] for r in rows})
    output['feedback_minus_sent'] = {k:stats([r['feedback'][k] - r['sent'][k] for r in rows])
                                     for k in rows[0]['raw']}
    output['sent_minus_raw'] = {k:stats([r['sent'][k] - r['raw'][k] for r in rows])
                                for k in rows[0]['raw']}
    output['raw_inside_expert_radial_range'] = sum(r['raw_in_radial_range'] for r in rows)
    output['raw_below_expert_radial_range'] = sum(r['raw_below_radial_range'] for r in rows)
    output['actual_minus_image_ms'] = stats([r['actual_minus_image_ms'] for r in rows])
    output['joint_group_minus_actual_ms'] = stats([r['joint_group_minus_actual_ms'] for r in rows])
    output['raw_ready_minus_image_ms'] = stats([r['raw_ready_minus_image_ms'] for r in rows])
    output['packet_span_ms'] = stats([r['packet_span_ms'] for r in rows])
    output['per_axis_limit_max_abs_deg'] = np.max([r['limit_abs_deg'] for r in rows],axis=0).round(5).tolist()
    output['nonzero_limit_packets'] = len({r['packet_stamp'] for r in rows if max(r['limit_abs_deg']) > 1e-8})
    output['chunk_step_offset_occurrences'] = dict(sorted(Counter(r['offset'] for r in rows).items()))
    return output


def investigate(work, prior_rows, publications, private_path):
    old = read(prior_rows)
    old_stats = read(publications / 'piper_b1_pregrasp_pose_20261203/evidence.json')
    prior = read(publications / 'piper_b1_pregrasp_before_opening_20261203/evidence.json')
    profile = read(work / 'piper_test_console_pika_b1_full_v1/profiles.json')['B1-pure-ode74-20261202']
    geom = work/'offline_diagnostics/b1_spatial_ablation_20261121_2034/fit_gripper.py'
    assert hashlib.sha256(geom.read_bytes()).hexdigest() == old_stats['geometry_sha256']
    sys.path.insert(0,str(geom.parent))
    from fit_gripper import flange
    tip = np.array(old_stats['flange_tip_mm'])
    unit = np.array(old_stats['base_xy_radial_unit'])
    station = work/'piper_test_console_pika_b1_full_v1'
    projection = np.asarray(read(station/'b1_coupled_calibration.json')['overhead_matrix'])
    experts = old['expert']
    anchored = [r for r in experts if r['uv'] is not None]
    expert_median = median(anchored, 'radial_mm')
    expert_range = [min(r['radial_mm'] for r in anchored), max(r['radial_mm'] for r in anchored)]
    rotations = Rotation.from_matrix([r['R'] for r in experts])
    medoid_i = int(np.argmin([np.sum((rot.inv()*rotations).magnitude()) for rot in rotations]))
    medoid = np.asarray(experts[medoid_i]['R'])
    expert_by_id = unique(experts,'id')
    dataset = work / profile['dataset']
    metadata = read(dataset/'metadata.json')
    assert metadata['manifest_sha256'] == profile['manifest']
    state = np.load(dataset/'state.npy', mmap_mode='r')
    command = np.load(dataset/'command.npy', mmap_mode='r')
    q6start = {e['id']: float(np.degrees(state[e['start'],5])) for e in metadata['episodes']}
    close_all = []
    for e in metadata['episodes']:
        a,b=e['start'],e['stop']
        widths=command[a:b,6]
        crossing=np.flatnonzero((widths[:-1]>55)&(widths[1:]<=55))
        if len(crossing):
            j6=float(np.degrees(state[a+int(crossing[0])+1,5]))
            close_all.append([j6,j6-q6start[e['id']]])
    close_diff = [np.degrees(r['q'][5]) - q6start[r['id']] for r in experts]
    result = dict(expert_count=len(experts), anchored_expert_count=len(anchored),
                  expert_start_j6_all74_deg=stats(list(q6start.values())),
                  expert_start_j6_day23_deg=stats([q6start[r['id']] for r in experts]),
                  expert_close_j6_deg=stats([np.degrees(r['q'][5]) for r in experts]),
                  expert_close_minus_start_j6_deg=stats(close_diff),
                  expert_close_all_batches_n=len(close_all),
                  expert_close_all_batches_j6_deg=stats(np.asarray(close_all)[:,0]),
                  expert_close_minus_start_all_batches_j6_deg=stats(np.asarray(close_all)[:,1]),
                  expert_twist_from_global_medoid_deg=stats([actual_orientation(r,medoid) for r in rotations.as_matrix()]),
                  field={}, manifest_sha256=profile['manifest'])
    private = {}
    for run, records in old['field'].items():
        session = next(r for r in prior['field'] if r['run']==run)
        p = work/'policy_runs'/session['session']
        trace = lines(p/'pika.jsonl')
        all_log = lines(p.with_suffix('.jsonl'))
        current = [r for r in lines(p/'inputs.jsonl') if r['mode_at_query']=='execute']
        packets = assemble_inputs(current, [r for r in all_log if r.get('mode')=='execute'], trace)
        by_stamp = unique(packets, 'stamp')
        by_seq = unique([dict(r, sequence=r['cameras']['wrist']['sequence']) for r in current], 'sequence')
        ends = [r['last'] for r in packets]
        assert len(packets) == len(ends)
        start_q = next(r['initial'] for r in all_log if r['event']=='start')
        stable_q = next(r['initial'] for r in all_log if r['event']=='gripper_stable')
        block = np.r_[records[0]['uv'],1] @ projection
        radial_shift = block @ unit + expert_median

        def measure(q, fixed):
            transform = flange(np.degrees(np.asarray(q)[:6])[None, :])[0]
            rot = transform[:3,:3]
            tcp = transform[:3,3]+rot @ tip
            return dict(radial_mm=float(tcp[:2]@unit-radial_shift),twist_deg=actual_orientation(rot,fixed),
                        all23_medoid_twist_deg=actual_orientation(rot,medoid),
                        j6_deg=np.degrees(q[5]),tool_z_mm=tcp[2])

        matched = defaultdict(list)
        packet_ground_truth = []
        snapshot_sensitivity = []
        intervals = []
        for r in records:
            entry = by_seq[r['seq']]
            wrist = entry['cameras']['wrist']['host_monotonic_ns']
            assert wrist == r['w'] and np.array_equal(entry['q'][:6],r['q'])
            jfirst = entry['feedback_ns']['joint_first_ns']
            jlast = entry['feedback_ns']['joint_last_ns']
            assert max(jlast,wrist) < session['marker_ns']
            ref = expert_by_id[r['nearest_orientation_expert_id']]
            fixed = np.array(ref['R'])
            feedback = measure(r['q'],fixed)
            assert abs(feedback['radial_mm'] - (r['radial_mm'] - expert_median)) < 0.001
            assert abs(feedback['twist_deg'] - r['elapsed_rotation_components_deg'][2]) < 0.00001

            def make(packet):
                raw = measure(packet['raw'],fixed)
                sent = measure(packet['wire'],fixed)
                return dict(seq=r['seq'],wrist_ns=wrist,joint_first_ns=jfirst,joint_last_ns=jlast,
                            source_stamp=entry['stamp'],packet_stamp=packet['stamp'],chunk_stamp=packet['chunk'],
                            offset=packet['offset'],actual_ns=packet['last'],raw_ready_ns=packet['issued'],
                            raw=raw,sent=sent,feedback=feedback,
                            raw_in_radial_range=bool(expert_range[0]<=raw['radial_mm']+expert_median<=expert_range[1]),
                            raw_below_radial_range=bool(raw['radial_mm']+expert_median<expert_range[0]),
                            limit_abs_deg=np.abs(np.degrees(packet['limit'])).tolist(),
                            actual_minus_image_ms=(packet['last']-wrist)/1e6,
                            joint_group_minus_actual_ms=(jfirst-packet['last'])/1e6,
                            raw_ready_minus_image_ms=(packet['issued']-wrist)/1e6,
                            packet_span_ms=(packet['last']-packet['first'])/1e6,
                            fixed_orientation_expert=ref['id'])

            for label,cut in [('before_joint_and_image',min(jfirst,wrist)),
                              ('before_joint',jfirst),('before_image',wrist)]:
                idx = bisect_right(ends,cut)-1
                if idx>=0:
                    matched[label].append(make(packets[idx]))
            source = by_stamp.get(entry['stamp'])
            if source is not None and source['last'] < session['marker_ns']:
                matched['same_image_eventual_packet'].append(make(source))
            elif source is not None:
                matched['same_image_packet_after_marker'].append(make(source))
            # This raw is the actual candidate stored for this snapshot; even a cancelled send has an input log.
            raw_feedback = measure(entry['p'],fixed)
            snapshot_sensitivity.append(dict(seq=r['seq'],ready_ns=entry['predicted_ns'],raw=raw_feedback,
                                            ready_vs_wrist_ms=(entry['predicted_ns']-wrist)/1e6,
                                            chunk_stamp=entry['plan']['chunk_stamp'],offset=entry['plan']['offset'],
                                            before_marker=entry['predicted_ns']<session['marker_ns']))
            latest = bisect_right(ends,jfirst)-1
            in_flight = [x for x in packets if x['first']<=jlast and x['last']>jfirst]
            intervals.append((bool(in_flight),latest >= 0 and packets[latest]['last']>wrist))
            q6swap=np.array(r['q'])
            q6swap[5]=ref['q'][5]
            packet_ground_truth.append(dict(seq=r['seq'],feedback=feedback,
                    matched_expert_j6_deg=np.degrees(ref['q'][5]),swap_twist_deg=measure(q6swap,fixed)['twist_deg']))
        start6=float(np.degrees(start_q[5]))
        prior_packets=[packet for packet in packets if packet['last']<records[0]['w']]
        previous_clips=np.abs(np.degrees([packet['limit'] for packet in prior_packets]))
        if len(matched['same_image_eventual_packet']) + len(matched['same_image_packet_after_marker'])>len(records):
            raise ValueError('multiple assignments')
        result['field'][run]=dict(n=len(records),n_six_axis_packets_total=len(packets),j6_start_deg=start6,
                   archived_passive_can=passive_wire_check(work,trace,packets),
                   before_low_pose_packets=len(prior_packets),
                   before_low_limited_counts_per_axis=(previous_clips>1e-8).sum(axis=0).tolist(),
                   before_low_max_actuator_clipping_deg=previous_clips.max(axis=0).round(5).tolist(),
                   matched_packet_chunk_count=len({x['chunk_stamp'] for x in matched['before_joint_and_image']}),
                   same_image_new_chunk=sum(r['offset']==0 for r in snapshot_sensitivity),
                   j6_after_gripper_stable_deg=float(np.degrees(stable_q[5])),
                   j6_low_first_median_last_deg=[packet_ground_truth[0]['feedback']['j6_deg'],
                       np.median([r['feedback']['j6_deg'] for r in packet_ground_truth]),packet_ground_truth[-1]['feedback']['j6_deg']],
                   j6_low=stats([s['feedback']['j6_deg'] for s in packet_ground_truth]),
                   matching={key:summarize(rows) for key,rows in matched.items()},
                   frame_joint_feedback_straddles_packet=sum(i[0] for i in intervals),
                   latest_joint_packet_postdates_image=sum(i[1] for i in intervals),
                   same_image_raw_ready_before_marker=sum(r['before_marker'] for r in snapshot_sensitivity),
                   same_image_raw_ready_minus_wrist_ms=stats([r['ready_vs_wrist_ms'] for r in snapshot_sensitivity]),
                   same_image_all_raw={k:stats([r['raw'][k] for r in snapshot_sensitivity]) for k in snapshot_sensitivity[0]['raw']},
                   j6_difference_vs_fixed_expert_deg=stats([r['feedback']['j6_deg']-r['matched_expert_j6_deg'] for r in packet_ground_truth]),
                   predicted_residual_twist_if_only_j6_replaced_deg=stats([r['swap_twist_deg'] for r in packet_ground_truth]))
        private[run]=dict(matching=matched,current_image_raw=snapshot_sensitivity,j6_counterfactual=packet_ground_truth)
    if private_path:
        private_path.write_text(json.dumps(private,allow_nan=False,default=lambda x:x.item()))
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('work',type=Path)
    parser.add_argument('prior_private_rows',type=Path)
    parser.add_argument('--reports',type=Path,default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--private-rows',type=Path)
    args=parser.parse_args()
    print(json.dumps(investigate(args.work,args.prior_private_rows,args.reports,args.private_rows),
                     indent=2,sort_keys=True,allow_nan=False))
