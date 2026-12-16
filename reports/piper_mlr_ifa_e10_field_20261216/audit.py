"""Read-only audit. Run from the corresponding policy console folder."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import numpy as np
from i1_eef_ik import fk
P=Path.cwd()
L=P.parent/'policy_runs'
V=P.parent/'offline_training/mlr_val24_first_20261216_0781phqq'
FILES=[
  "20261216_212913_2899734_B3-MLR-IFA-E10-20261216",
  "20261216_213046_2900207_B3-MLR-IFA-E10-20261216",
  "20261216_213153_2900533_B3-MLR-IFA-E10-20261216",
  "20261216_213317_2901048_B3-MLR-IFA-E10-20261216",
  "20261216_213451_2901690_B3-MLR-IFA-E10-20261216",
  "20261216_213614_2902058_B1-MLR-IFA-E10-20261216",
  "20261216_213716_2902422_B1-MLR-IFA-E10-20261216",
  "20261216_213815_2902711_B1-MLR-IFA-E10-20261216",
  "20261216_214022_2903366_B1-MLR-IFA-E10-20261216",
  "20261216_214142_2903862_B1-MLR-IFA-E10-20261216",
  "20261216_214324_2904322_I1-MLR-IFA-E10-20261216",
  "20261216_214540_2905021_I1-MLR-IFA-E10-20261216",
  "20261216_214656_2905442_I1-MLR-IFA-E10-20261216"
]
ref=np.load(V/'reference.npz')
pred=np.load(V/'val_010.npz')
eps=json.loads((V/'inventory.json').read_bytes())['episodes']
def read(p):
    return [json.loads(x) for x in p.read_bytes().splitlines()]
def trial(i):
    f=L/(FILES[i-1]+'.jsonl')
    r=read(f)
    x=[e for e in r if e['event']=='prediction' and e.get('mode')=='execute']
    q,p,s,m=[np.asarray([e[k] for e in x]) for k in ['q','p','sent','measured_at_send']]
    return r,x,q,p,s,m,f
def show(obj):
    print(json.dumps(obj,ensure_ascii=False,default=lambda x:x.tolist(),allow_nan=False))
def demo(ep):
    idx=ref['ep']==ep['id']
    q,a,mask,row,ns=[ref[k][idx] for k in ('q','a','mask','row','ns')]
    p=q+pred['point'][idx]*ref['units']
    good=mask[1:] & mask[:-1] & (np.diff(row)==1)
    close=np.where(good & (a[:-1,6]>=50) & (a[1:,6]<50))[0]+1
    opens=np.where(good & (a[:-1,6]<50) & (a[1:,6]>=50))[0]+1
    return q,a,p,mask,close,opens,fk(q[:,:6])[0],(ns-ns[0])/1e9
def rnd(x,d=1):
    return np.round(np.asarray(x,float),d).tolist()
def starts(r):
    return next(e['mono_ns'] for e in r if e['event']=='start')
def elapsed(x,r):
    return (np.asarray([e['send_started_ns'] for e in x])-starts(r))/1e9
def change(s):
    return np.where(np.diff(s[:,6])!=0)[0]+1
def inputs(f):
    return {e['stamp']:e for e in read(f.with_suffix('')/'inputs.jsonl') if e['mode_at_query']=='execute'}
def reference():
    out={}
    for task in ('B1','I1','B3'):
        items=[]
        for e in eps:
            if e['task']!=task:
                continue
            q,a,p,mask,c,o,z,t=demo(e)
            if not len(c):
                continue
            j=c[0]
            k=o[o>j][0]
            l=np.argmin(abs(t-t[j]-1.0))
            items.append([*z[j],*z[k],q[j,6],q[k,6],q[l,6],z[j,1]-z[k,1],t[k]-t[j],p[j,6]<50,p[k,6]>=50,
                          np.min(q[j:k,6]),np.min(z[j:k,2])])
        out[task]=np.array(items)
    return out
refset=reference()
centers={task:np.median(rows,axis=0) for task,rows in refset.items()}
def phase(task,z,s,t):
    if task=='B3':
        j=change(s)[0]
        return 'pull',np.where((t>=t[j]+0.6)&(t<=t[j]+1.6))[0],centers[task][8]
    if len(change(s)):
        j=np.argmin(np.linalg.norm(z[:,:2]-centers[task][3:5],axis=1))
        return 'release',np.where(abs(t-t[j])<=0.3)[0],centers[task][7]
    j=np.argmin(np.linalg.norm(z-centers[task][:3],axis=1))
    return 'reach',np.where(abs(t-t[j])<=0.3)[0],centers[task][6]
from datetime import datetime,timezone,timedelta
def audit():
    summary={}
    for task,items in refset.items():
        u=centers[task]
        summary[task]=dict(n=len(items),median_close_height=rnd(u[2]),median_close_width=rnd(u[6]),
                           median_open_width=rnd(u[7]),median_hold_s=rnd(u[10],2),
                           exact_frame_close=int(items[:,11].sum()),exact_frame_release=int(items[:,12].sum()))
        if task=='B3':
            summary[task].update(pull_mm=rnd(u[9]),pull_range=rnd([items[:,9].min(),items[:,9].max()]),
                                 close_height_range=rnd([items[:,2].min(),items[:,2].max()]))
        else:
            dist=np.linalg.norm(items[:,3:5]-u[3:5],axis=1)
            summary[task].update(release_height=rnd(u[5]),release_xy_dist_median_max=rnd([np.median(dist),dist.max()]))
    pulls=[]
    for e in eps:
        if e['task']!='B3':
            continue
        q,a,p,mask,c,o,z,t=demo(e)
        if not len(c):
            continue
        j=c[0]
        idx=np.where(mask & (t>=t[j]+0.6)&(t<=t[j]+1.6))[0]
        out=(z-fk(p[:,:6])[0])[idx,1]
        pulls.append([len(idx),int((out>1).sum())])
    summary['B3']['pull_sample_count'],summary['B3']['pull_pred_gt1']=np.sum(pulls,axis=0).tolist()
    trials=[]
    all_lag=[]
    for i in range(1,len(FILES)+1):
        r,x,q,p,s,m,f=trial(i)
        meta=r[0]['policy']
        task=meta['task']
        assert meta['epoch']==10 and meta['updates']==26960 and meta['task_index']==['B1','I1','B3'].index(task)
        assert meta['sha256']=='ea590e31fb1186788286cec6d23324e1945d946e99bfc5f6b6de0457a215e1d5'
        assert meta['gripper_transport']=='pika_usb17'
        closed,opened=(5,55) if task=='B3' else (30,70)
        assert np.array_equal(np.where(p[:,6]<50,closed,opened),s[:,6])
        assert np.array_equal(s[:,6],[v['pika_target_mm'] for v in x])
        for j in [0,*change(s)]:
            assert x[j]['pika_write_sent'] and x[j]['pika_17_dispatch']['sent_mm']==s[j,6]
        a=inputs(f)
        h=[a[v['stamp']] for v in x]
        assert all(e['plan']['task']==task and e['plan']['history']==8 and e['history'][-1]==e['stamp']
                   and not e['plan']['missing_state_indices'] for e in h)
        assert all(np.allclose(e['plan']['state_rows'][-1]+ref['units'].astype(float)*e['plan']['point'],v['p'],atol=1e-5,rtol=0)
                   for e,v in zip(h,x))
        gaps=[max(np.max(np.diff([u['cameras'][cam]['sequence'] for u in e['window']])) for cam in ('external','wrist'))>1 for e in h]
        lag=[(e['send_started_ns']-e['stamp'])/1e6 for e in x]
        all_lag.extend(lag)
        assert '已收到从臂 STOP 反馈' in r[-1]['detail'] and r[-1]['outcome']=='aborted'
        end='operator' if '现场结束' in r[-1]['detail'] else 'width'
        if end=='width':
            assert '实测开度超出绝对范围' in r[-1]['detail']
        t=elapsed(x,r)
        sec=(r[0]['wall_ns']+starts(r)-r[0]['mono_ns'])/1e9
        clock=datetime.fromtimestamp(sec,tz=timezone(timedelta(hours=8))).strftime('%H:%M:%S')
        z,zp,zs,zm=[fk(v[:,:6])[0] for v in (q,p,s,m)]
        phase_name,idx,_=phase(task,z,s,t)
        switches=change(s)
        rec=dict(id=i,task=task,time=clock,stop=end,seconds=rnd((r[-1]['mono_ns']-starts(r))/1e9,3),
                 n=len(x),extra_queries=len(a)-len(x),phase=phase_name,sample_n=len(idx),skip_windows=int(sum(gaps)),
                 gaps_over50=int(np.sum(np.diff(t)>.05)),lag_p95_ms=rnd(np.percentile(lag,95)),max_gap_ms=rnd(np.diff(t).max()*1e3),
                 switches_s=rnd(t[switches],3),phase_raw_range=rnd([min(p[idx,6]),max(p[idx,6])]),
                 arm_diff_frames=int((np.max(abs(p[:,:6]-s[:,:6]),axis=1)>1e-5).sum()))
        if len(switches):
            j=switches[0]
            rec.update(close_z=rnd(z[j,2]),end_width=rnd(q[-1,6]),first_raw=rnd(p[j,6],2))
        else:
            rec.update(min_raw=rnd(min(p[:,6])),min_z=rnd(min(z[:,2])))
        if task=='B3':
            out=z[j,1]-z[-1,1]
            dm=(z-zp)[idx,1]
            ds=(zm-zs)[idx,1]
            rec.update(pull_net=rnd(out),pull_model_mean=rnd(dm.mean(),2),pull_cmd_mean=rnd(ds.mean(),2),
                       pull_model_gt1=int((dm>1).sum()),pull_cmd_gt1=int((ds>1).sum()),
                       close_z_diff=rnd(z[j,2]-centers[task][2]),last_input_width=rnd(a[max(a)]['q'][6],3),
                       last_send_width=rnd(m[-1,6],3))
        if phase_name=='release':
            dist=np.linalg.norm(z[:,:2]-centers[task][3:5],axis=1)
            near=dist.argmin()
            held=np.where(q[:,6]<40)[0][0]
            later=slice(held,None)
            rec.update(near_time=rnd(t[near],3),near_width=rnd(q[near,6]),
                       near_xy=rnd(dist[near]),near_height_diff=rnd(z[near,2]-centers[task][5]),
                       end_xy=rnd(dist[-1]),peak_raw_held=rnd(p[later,6].max(),2),
                       near_raw=rnd(p[near,6],2),near_x_model_mm=rnd(np.mean((zp-z)[idx,0]),2),
                       near_x_cmd_mm=rnd(np.mean((zs-zm)[idx,0]),2),passed_x_mm=rnd(z[-1,0]-z[near,0]),
                       peak_raw_firsthalf=rnd(np.max(p[(t>=t[held])&(t<=t[near]) ,6])))
        trials.append(rec)
    return dict(reference=summary,n=sum(r['n'] for r in trials),lag_p50_p95_max_ms=rnd(np.percentile(all_lag,[50,95,100])),trials=trials)
if __name__=='__main__':
    show(audit())
