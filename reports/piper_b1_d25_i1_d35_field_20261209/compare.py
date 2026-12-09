"""Audit field timing and compare start geometry and action timing with each task's demonstrations."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

PROFILES={'B1':'B1-Train50-D25-20261209','I1':'I1-Train50-D35-20261208'}
DATES={'B1':'20261209','I1':'20261208'}
CUTOFF='20261209_165427'

def read(p):
    return json.loads(p.read_bytes())

def lines(p):
    return [json.loads(s) for s in p.read_bytes().splitlines() if s]

def quantiles(x):
    return np.round(np.percentile(x,[10,50,90]),4).tolist() if len(x) else None

def phase_index(width,mask,gap,closed,start):
    valid=(width<50 if closed else width>=50)&mask.astype(bool)
    for i in range(start,len(valid)-2):
        if valid[i:i+3].all() and not gap[i:i+2].any():return i
    return None

def scale_ns(a,b):
    return round((int(a)-int(b))/1e6,3)

def trained(task,project,tools,fk):
    cache=project/'offline_diagnostics'/('b1_d_train50_20261209' if task=='B1' else 'i1_ode_v3_bc_20261207')/'cache'
    eps=read(cache/'metadata.json')['episodes']
    selected={e['episode_id'] for e in eps if e['split']=='train'} if task=='B1' else set((tools/'expert_sets/I1_20261206_v3_train50_20261208/train.txt').read_text().split())
    assert len(selected)==50
    st,act,mask,gap,ts=[np.load(cache/(name+'.npy'),mmap_mode='r') for name in ('state','command','gripper_valid','gap_after','stamps_ns')]
    close=[];release=[];span=[];joints=[];at_grasp=[]
    for e in eps:
        if e['episode_id'] not in selected:continue
        s,h=e['start'],e['stop'];w=act[s:h,6];m=mask[s:h];g=gap[s:h]
        joints.append(st[s,:6].astype(float))
        c=phase_index(w,m,g,True,0)
        if c is None:continue
        at_grasp.append(fk(st[s+c,:6].astype(float))[0])
        close.append(scale_ns(ts[s+c],ts[s])/1000)
        r=phase_index(w,m,g,False,c+3)
        if r is not None:
            release.append(scale_ns(ts[s+r],ts[s])/1000)
            span.append(scale_ns(ts[s+r],ts[s+c])/1000)
    summary=dict(training_episodes=len(joints),reference_close=len(close),reference_release=len(release),
                 seconds_to_close_p10_median_p90=quantiles(close),seconds_to_release_p10_median_p90=quantiles(release),
                 close_to_release_s_p10_median_p90=quantiles(span))
    return summary,np.array(joints),np.array(at_grasp)

def window_end(data,run_end):
    a,b=data[-2:]
    def camera(s):
        cur=b['cameras'][s];last=a['cameras'][s]
        return dict(sequence_delta=cur['sequence']-last['sequence'],
                    inter_observation_ms=scale_ns(cur['host_monotonic_ns'],last['host_monotonic_ns']),
                    last_read_ms=scale_ns(cur['host_monotonic_ns'],cur['read_started_monotonic_ns']))
    return dict(history_lengths=[len(t['window']) for t in (a,b)],window_end_gap_ms=scale_ns(b['stamp'],a['stamp']),
                camera=dict(overhead=camera('external'),wrist=camera('wrist')),
                final_skew_ms=round(b['skew_ns']/1e6,3),after_end_by_ms=scale_ns(b['stamp'],run_end),
                predicted_minus_image_ms=scale_ns(b['predicted_ns'],b['stamp']),plan_ready=b['plan'].get('ready'))

def main(project,station,out):
    sys.path.insert(0,str(station))
    from i1_eef_ik import fk
    tools=station.parent
    profiles=read(station/'profiles.json')
    report={}
    for task,key in PROFILES.items():
        demo,starts,closure=trained(task,project,tools,fk)
        points=fk(starts)[0]
        field=[];preview=[];start_list=[]
        for path in sorted((tools/'policy_runs').glob(DATES[task]+'*'+key+'.jsonl')):
            if path.name[:15]>CUTOFF:continue
            r=lines(path)
            s=next((a for a in r if a['event']=='start'),None)
            if s is None:
                preview.append(path.name.split('_')[1]);continue
            end=r[-1]
            assert end['event']=='end'
            rows=[v for v in r if v.get('sent_ids')]
            assert rows
            q=np.array(s['initial'][:6])
            tcp=fk(q)[0]
            start_list.append(q)
            info=dict(time=path.name.split('_')[1],trial=path.stem,
                      source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      start_event_ns=s['mono_ns'],log_end_s=scale_ns(end['mono_ns'],s['mono_ns'])/1000,
                      action_rows=len(rows),min_predicted_width_mm=min(v['p'][6] for v in rows),
                      max_predicted_width_mm=max(v['p'][6] for v in rows),
                      initial_tcp_nearest_training_start_mm=float(np.linalg.norm(points-tcp,axis=1).min()),
                      initial_joint_nearest_training_start_l2_deg=float(np.linalg.norm(np.rad2deg(starts-q),axis=1).min()))
            closing=next((v for v in rows if v.get('pika_17_dispatch',{}).get('sent_mm')==30.),None)
            if closing:
                close_tcp=fk(np.array(closing['measured_at_send'][:6]))[0]
                info['close_command_s']=scale_ns(closing['send_started_ns'],s['mono_ns'])/1000
                info['close_tcp_nearest_training_close_mm']=float(np.linalg.norm(closure-close_tcp,axis=1).min())
            if '八帧' in end.get('detail',''):
                inputs=lines(path.with_suffix('')/'inputs.jsonl')
                assert inputs[-1]['mode_at_query']=='execute' and inputs[-1]['stamp']>rows[-1]['stamp']
                info['interruption']=window_end(inputs,end['mono_ns'])
            field.append(info)
        start_xyz=fk(np.asarray(start_list))[0]
        demo['between_field_starts_max_tcp_mm']=float(np.linalg.norm(start_xyz[:,None]-start_xyz,axis=2).max())
        report[task]=dict(task_label=profiles[key]['label'],policy=key,duration=profiles[key]['duration'],
                          training=demo,field=field,preview_only_times=preview)
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:len(v['field']) for k,v in report.items()}))

if __name__=='__main__':main(*map(Path,sys.argv[1:4]))
