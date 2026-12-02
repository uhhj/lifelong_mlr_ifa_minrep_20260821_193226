"""Summarize one local-only real run from its closed archives; no hardware access."""
from collections import Counter, defaultdict
from datetime import datetime,timedelta,timezone
import json
import math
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
    if not active:return result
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
