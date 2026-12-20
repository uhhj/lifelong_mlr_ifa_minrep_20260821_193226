"""Recheck recorded read-only predictions, camera indices and passive CAN counters."""
from stage import *
from collections import Counter
import time,datetime,math
import numpy as np

def lines(path):
    return [json.loads(x)for x in path.read_bytes().splitlines() if x.endswith(b'}')]

def canstate():
    p=Path('/sys/class/net/can0')
    return [q.read_text().strip()for q in [p/'operstate',*(p/'statistics'/k for k in ('rx_packets','tx_packets','rx_errors','tx_errors'))]]

def live(s):
    swap=read(ROOT/'switch_private.json')
    states=lines(ROOT/'panel_private.jsonl')
    start=swap['can_before']
    end=canstate()
    stamp=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    cutoff=time.monotonic_ns()
    path=WORK/'policy_runs'/next(a['log']for a in states if a.get('log'))
    raw=lines(path.with_suffix('.jsonl'))
    data=lines(path/'inputs.jsonl')
    assert raw[0]['task']==ID and raw[0]['policy']==read(s/REG)[ID]
    assert raw[0]['event']=='preview'
    assert raw[0]['gripper_transport']['opcode']=='0x17'
    assert start[0]==end[0]=='up'
    rows=[x for x in raw if x['mono_ns']<=cutoff]
    assert not any(x.get('sent') or x.get('pika_write_sent') or x.get('pika_17_dispatch') or x.get('mode')=='execute' for x in rows)
    assert not any(x['event'] in ('start','start_clicked','start_confirmed') for x in rows)
    only=[r for r in rows if r.get('mode')=='preview' and r.get('full')]
    by={x['stamp']:x for x in data if x['mode_at_query']=='preview'}
    ready=[x for x in states if x['mode']=='preview' and x['ready'] and x['button']=='normal' and x['key']==ID]
    assert any(x['mode']=='preview'and x['key']==ID for x in states)
    selected=only[:3000]
    assert selected
    stats=Counter()
    zero_frames=[i for i,r in enumerate(selected)if r['q'][6]==0.]
    affected=[]
    width=[]
    latency=[]
    skew=[]
    for r in selected:
        a=by[r['stamp']]
        p=a['plan']
        assert p['policy_stage']=='MLR+IFA I2 A23-Retain15' and p['retain_epoch']==15 and p['jaw_parent_epoch']==13
        assert p['jaw_goal_mm']==r['pika_target_mm']==r['p'][-1] and r['pika_target_mm'] in (5,30,55)
        assert len(r['p'])==len(r['q'])==7 and all(map(math.isfinite,r['p']+r['q']))
        assert a['history'][-1]==r['stamp']==p['chunk_stamp'] and p['recomputed']
        if any(row[6]==0 for row in p['state_rows']):affected.append(r)
        w=a['window']
        seq=[[f['cameras'][c]['sequence']for c in ('external','wrist')]for f in w]
        stats['continuous']+=int(len(w)==8 and (np.diff(seq,axis=0)==1).all())
        stats['complete']+=int(p['ready'] and p['history']==len(p['state_rows'])==len(a['history'])==8 and not p['missing_state_indices'])
        stats['feedback']+=int(all(r['feedback_ns'].get(k)for k in ('joint_first_ns','joint_last_ns','gripper_ns')) and abs(r['q'][6]-r['gripper_at_image']['width_mm'])<.001)
        width.append(r['q'][6])
        latency.append((r['mono_ns']-r['stamp'])/1e6)
        skew.append(abs(a['skew_ns'])/1e6)
    return dict(profile=ID,at_utc=stamp,source=digest(Path(__file__)),transport='0x17',
        inference_ready=bool(selected),start_available=bool(ready),ready_samples=len(ready),panel_samples=len(states),status_zero=sum('0x0000000000000000' in x['status']for x in states),full_at_checkpoint=len(only),
        frames=len(selected),**stats,feedback_min_max_mm=np.round([min(width),max(width)],3).tolist(),
        latency_ms=np.percentile(latency,[50,95,100]).round(3).tolist(),
        steady_latency_ms=np.percentile(latency[10:],[50,95,100]).round(3).tolist(),
        anomalous_widths=dict(indices=zero_frames,impacted_windows=len(affected),recovered_in_one=sum(1 for i in zero_frames if 0<i<len(selected)-1 and selected[i-1]['q'][6]==selected[i+1]['q'][6]!=0),
            affected_close=sum(1 for r in affected if r['pika_target_mm']!=55),
            affected_handoff=sum(1 for r in affected if by[r['stamp']]['plan']['arm_model']!='steady')),
        skew_ms=np.percentile(skew,[50,95,100]).round(3).tolist(),
        read_only_events=dict(Counter(r['event']for r in rows)),
        arm_use=dict(Counter(by[r['stamp']]['plan']['arm_model']for r in selected)),
        goals=dict(Counter(str(r['pika_target_mm'])for r in selected)),
        can_rx_delta=int(end[1])-int(start[1]),can_tx_delta=int(end[2])-int(start[2]),
        can_error_delta=[int(a)-int(b)for a,b in zip(end[3:],start[3:])],
        hardware_commands=0,execution_started=False,pika_moves=0,
        preview_hash=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest())
if __name__=='__main__':
    p=live(Path(sys.argv[1]))
    print(json.dumps(p,ensure_ascii=False))
    if '--record'in sys.argv:record(ROOT/'live.json',p)
