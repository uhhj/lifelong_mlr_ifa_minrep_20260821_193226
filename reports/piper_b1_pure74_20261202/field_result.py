"""Summarize one local-only real run from its closed archives; no hardware access."""
from collections import Counter, defaultdict
from datetime import datetime,timedelta,timezone
import base64
import json
import math
import re
from pathlib import Path
import sys
import numpy as np


def load(path):
    return [json.loads(s) for s in path.open()]


def analyze(file):
    rows=load(file);info=rows[0]
    assert rows[-1]['event']=='end'
    active=[r for r in rows if r.get('mode')=='execute' and 'sent' in r]
    starts=[r for r in rows if r['event']=='start']
    if not starts:
        return dict(session=file.stem[:15],physically_started=False,detail=rows[-1]['detail'])
    origin=starts[0]['mono_ns']
    when=datetime.fromtimestamp((info['wall_ns']+origin-info['mono_ns'])/1e9,timezone(timedelta(hours=8)))
    trace=load(file.with_suffix('')/'pika.jsonl')
    stops=[r for r in trace if r['event']=='stop_requested']
    result=dict(session=file.stem[:15],physically_started=True,start=when.isoformat(timespec='milliseconds'),
                checkpoint=info['policy']['sha256'],result=rows[-1]['outcome'],detail=rows[-1]['detail'],
                complete_trace=trace[-1]['complete'],arm_ack=stops[-1]['arm_ack'] if stops else None,
                pika_disabled=stops[-1]['pika_disabled'] if stops else None,
                logged_predictions=len(active),external_cartesian_correction=info['external_cartesian_correction'])
    if not active:
        result['arm_position_can_writes']=sum(r['event']=='arm_target_sent' for r in trace)
        result['width_sdk_write_requests']=sum(r['event']=='pika_target_write_start' for r in trace)
        result['review_count']=sum(r['event']=='pika_review_start' for r in trace)
        stop_ns=stops[-1]['mono_ns'] if stops else None
        if stop_ns is not None:
            result['stop_requested_at']=(when+timedelta(microseconds=(stop_ns-origin)/1000)).isoformat(timespec='milliseconds')
            seen=[r for r in load(file.with_suffix('')/'inputs.jsonl') if r['mode_at_query']=='execute']
            result['archived_execution_inferences']=len(seen)
            if seen:
                result['first_ode_width_mm']=seen[0]['p'][6]
                result['first_inference_finished_after_stop_ms']=(seen[0]['predicted_ns']-stop_ns)/1e6
        if '开度反馈超限' in result['detail'] and stop_ns is not None:
            stop_log=next(r for r in rows if r['event']=='pika_stop_trace')
            low,high=stop_log['bounds_mm']
            reads=[r for r in trace if r['event']=='pika_usb_read']
            frames=[f for r in reads for f in r['frames']]
            outside=[(i,f) for i,f in enumerate(frames) if f['rx_ns']<=stop_ns and f['status']==64
                     and f['width_mm'] is not None and not low<=f['width_mm']<=high]
            result['pre_stop_excursions']=len(outside)
            if outside:
                i,f=outside[-1]
                if 0<i<len(frames)-1:
                    triplet=frames[i-1:i+2]
                    decoded=[json.loads(base64.b64decode(a['raw_b64'])) for a in triplet]
                    chunks=[base64.b64decode(r['raw_b64']) for r in reads]
                    serial=b''.join(chunks)
                    position=re.compile(rb'"Position"\s*:\s*(-?\d+\.(\d+))')
                    decoded_positions=[position.search(base64.b64decode(a['raw_b64'])) for a in frames]
                    token=decoded_positions[i]
                    result['position_decimal_places']=dict(Counter(len(m[2]) for m in decoded_positions if m))
                    result['total_feedback_frames']=len(frames)
                    result['position_field_in_one_usb_read']=any(token[0] in chunk for chunk in chunks) if token else None
                    result.update(holding_range_mm=[low,high],three_widths_mm=[a['width_mm'] for a in triplet],
                        three_raw_positions=[a['motor']['Position'] for a in decoded],
                        excursion_in_usb_bytes=base64.b64decode(f['raw_b64']) in serial,
                        three_speed_readings=[a['motor']['Speed'] for a in decoded],
                        three_current_ma=[a['current_ma'] for a in triplet],three_status=[a['status'] for a in triplet],
                        three_voltage_v=[a['voltage_v'] for a in triplet],
                        anomaly_to_stop_ms=(stop_ns-f['rx_ns'])/1e6,
                        anomaly_to_next_sample_ms=(triplet[2]['rx_ns']-f['rx_ns'])/1e6)
        return result
    tx=defaultdict(list);pika={}
    for r in trace:
        if r['event']=='arm_target_sent':tx[r['prediction_ns']].append(r)
        if r['event']=='pika_target_write_end' and r['outcome']=='sent':pika[r['prediction_ns']]=r['goal_mm']
    raw=np.array([r['ode_raw_target'] for r in active]);sent=np.array([r['sent'] for r in active])
    actual=np.array([r['measured_at_send'] for r in active])
    delta=sent-raw
    for r,d in zip(active,delta):
        assert r['p']==r['ode_raw_target'] and np.allclose(d,r['actuator_limit_delta'],rtol=0,atol=1e-9)
        group=tx[r['stamp']]
        assert sorted(x['can_id'] for x in group)==sorted(r['sent_ids'])==[341,342,343]
        encoded=[round(math.degrees(p)*1000) for p in r['sent'][:6]]
        assert all(x['joints_mdeg']==encoded for x in group)
        assert bool(r['pika_write_sent'])==(r['stamp'] in pika)
        if r['pika_write_sent']:assert pika[r['stamp']]==r['sent'][6]
    stable=next(r['mono_ns'] for r in rows if r['event']=='gripper_stable')
    result.update(stable_to_stop_s=(stops[-1]['mono_ns']-stable)/1e9,
                  limited_ticks=int((np.abs(delta)>1e-7).any(1).sum()),
                  limited_ticks_per_axis=(np.abs(delta)>1e-7).sum(0).tolist(),
                  max_limits_deg_mm=(np.abs(delta).max(0)*np.array([180/np.pi]*6+[1])).tolist(),
                  first_measured_width=float(actual[0,6]), min_measured_width=float(actual[:,6].min()),
                  last_measured_width=float(actual[-1,6]),minimum_model_width=float(raw[:,6].min()),
                  minimum_sent_width=float(sent[:,6].min()),width_sdk_sends=len(pika),
                  arm_can_sends=sum(map(len,tx.values())),
                  events=dict(Counter(r['event'] for r in trace if r['event']!='pika_usb_read')))
    return result


if __name__=='__main__':
    report=analyze(Path(sys.argv[1]))
    print(json.dumps(report,ensure_ascii=False))
    if len(sys.argv)>2:Path(sys.argv[2]).write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
