"""Aggregate executed-motion timing from station logs. Run with station and logs Paths bound."""
from collections import Counter
import hashlib,json,math,statistics as st,sys
sys.path.insert(0,str(station))
from i1_eef_ik import fk
import numpy as np

def rd(p):
    return [json.loads(l) for l in p.read_bytes().splitlines() if l]

def num(v):
    return round(float(v),3)

def pct(values,probs=(0,50,95,100)):
    return [num(x) for x in np.percentile(values,probs)] if len(values) else []

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def run(p):
    row=rd(p)
    t0=next((r['mono_ns'] for r in row if r['event']=='start'),None)
    if t0 is None:return None
    secs=lambda stamp:num((stamp-t0)/1e9)
    end=row[-1]
    sent=[r for r in row if r.get('mode')=='execute' and r.get('sent_ids')]
    ip=p.with_suffix('')/'inputs.jsonl'
    inputs=[r for r in rd(ip) if r.get('mode_at_query')=='execute']
    q=np.array([r['measured_at_send'][:6] for r in sent])
    goal=np.array([r['sent'][:6] for r in sent])
    raw=np.array([r['p'][:6] for r in sent])
    actual=fk(q)[0];intent=fk(goal)[0]
    error=np.abs(np.rad2deg(goal-q))
    wid=np.array([r['measured_at_send'][6] for r in sent])
    feed=[]; seen=set()
    for r in sent:
        t=r['measured_at_send_ns']['gripper_ns']
        if t not in seen:
            feed.append((t,r['measured_at_send'][6]));seen.add(t)
        f=r.get('gripper_at_image')
        if f and f['stamp_ns'] not in seen:
            feed.append((f['stamp_ns'],f['width_mm']));seen.add(f['stamp_ns'])
    feed.sort()
    dispatch=[]
    for i,r in enumerate(sent):
        packet=r['pika_17_dispatch']
        assert packet['intent_mm']==(30 if r['p'][6]<50 else 70)
        if packet['usb_written_ns'] is None:continue
        ts=packet['usb_written_ns']
        target=packet['sent_mm']
        assert target==packet['intent_mm']
        after=next((s['pika_17_dispatch']['usb_written_ns'] for s in sent[i+1:] if s['pika_17_dispatch']['usb_written_ns'] is not None),end['mono_ns'])
        following=[[t,x] for t,x in feed if ts<=t<after]
        widths=[x for t,x in following]
        cross=next((t for t,x in following if (x<50)==(target==30)),None)
        arrival=next((t for t,x in following if abs(x-target)<=2),None)
        dispatch.append(dict(target=target,t=secs(ts),first_accepted_intent_at=secs(r['mono_ns']),latency_ms=num((ts-r['mono_ns'])/1e6),
                      feedback_cross_ms=None if cross is None else num((cross-ts)/1e6),near_target_ms=None if arrival is None else num((arrival-ts)/1e6),
                      input_width_mm=num(r['p'][6]),width_at_dispatch=num(r['measured_at_send'][6]),next_interval_ms=num((after-ts)/1e6),
                      interval_width_range=None if not widths else [num(min(widths)),num(max(widths))],
                      frame_index=i,xy_at_send_mm=list(map(num,actual[i,:2])),z_at_send_mm=num(actual[i,2])))
    # Distinguish a broken suffix from capture-to-prediction age or a stalled arm.
    outrows=[]
    for r in inputs[-3:]:
        w=r['window']
        outrows.append(dict(t=secs(r['stamp']),n=len(w),skew_ms=num(r['skew_ns']/1e6),
            last_sequences=[w[-1]['cameras'][role]['sequence'] for role in ('external','wrist')],
            pair_ns=w[-1]['stamp'],recomputed=r['plan'].get('recomputed'),
            reason=r['plan'].get('solve_reason')))
    latest_sent=sent[-1]['stamp']
    rejected=[r for r in inputs if r['stamp']>latest_sent]
    rejs=[]
    for r in rejected:
        w=r['window']
        stamp=r['stamp']
        prior=next((z for z in reversed(inputs) if z['stamp']<stamp),None)
        rejs.append(dict(t=secs(stamp),n=len(w),skew_ms=num(r['skew_ns']/1e6),delta_from_prior_ms=None if prior is None else num((stamp-prior['stamp'])/1e6),
            delta_first_pair_from_prior_ms=None if prior is None else num((w[0]['stamp']-prior['stamp'])/1e6),
            cam_start_delta_from_prior_ms=[num((w[0]['cameras'][role]['host_monotonic_ns']-prior['window'][-1]['cameras'][role]['host_monotonic_ns'])/1e6) for role in ('external','wrist')] if prior else [],
            cam_start_seq_delta_from_prior=[w[0]['cameras'][role]['sequence']-prior['window'][-1]['cameras'][role]['sequence'] for role in ('external','wrist')] if prior else [],
            stamp_follows_last_sent=stamp>latest_sent))
    return dict(time=p.stem.split('_')[1],profile=row[0]['task'],source_hash=sha(p),inputs_hash=sha(ip),wall_execution_s=secs(end['mono_ns']),sent_duration_s=secs(sent[-1]['mono_ns']),
            sent_count=len(sent),full_pred_count=sum(r['full'] for r in sent),recomputed=sum(bool(r['i1_plan']['recomputed']) for r in sent),
            complete_arm_dispatches=sum(r['sent_ids']==[341,342,343] for r in sent),gripper_goal_changes=dispatch,
            onset_stamps=[secs(sent[0]['stamp']),secs(sent[0]['mono_ns'])],observed_width_range=pct(wid,(0,100)),
            feedback_last_mm=num(wid[-1]),target_width_range=pct([r['p'][6] for r in sent],(0,100)),
            raw_vs_sent_max_deg=num(np.rad2deg(np.max(abs(raw-goal)))),
            p50_p95_max_joint_error_deg=pct(error.max(axis=1),(50,95,100)),cartesian_tracking_norm_mm=pct(np.linalg.norm(actual-intent,axis=1),(50,95,100)),
            tracking_axis_max_deg=list(map(num,error.max(axis=0))),
            image_to_sent_ms=pct([(r['send_finished_ns']-r['stamp'])/1e6 for r in sent],(50,95,100)),
            image_to_sent_joint_feedback_age_ms=pct([(r['mono_ns']-r['measured_at_send_ns']['joint_last_ns'])/1e6 for r in sent],(50,95,100)),
            send_intervals_ms=pct(np.diff([r['send_started_ns'] for r in sent])/1e6,(50,95,100)),
            peak_z_mm=num(actual[:,2].max()),min_z_mm=num(actual[:,2].min()),initial_z_mm=num(actual[0,2]),end_z_mm=num(actual[-1,2]),
            end_detail=end.get('detail'),outcome=end.get('outcome'),terminal_windows=outrows,
            inputs_not_dispatched_after_last=rejs)

if __name__=='__main__':
    loc=[p for pattern in ('20261209*B1-Train50-D25*.jsonl','20261208*I1-Train50-D35*.jsonl') for p in sorted(logs.glob(pattern))]
    print(json.dumps([v for p in loc if (v:=run(p)) is not None],ensure_ascii=False))
