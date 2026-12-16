"""Read-only audit. Run from the corresponding policy console folder."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from i1_eef_ik import fk
P=Path.cwd()
L=P.parent/'policy_runs'
V=P.parent/'offline_training/mlr_val24_first_20261216_0781phqq'
FILES=[
  "20261216_223711_2920320_B1-MLR-IFA-E31-20261216",
  "20261216_223833_2920737_B1-MLR-IFA-E31-20261216",
  "20261216_224004_2921163_I1-MLR-IFA-E31-20261216",
  "20261216_224325_2922154_I1-MLR-IFA-E31-20261216",
  "20261216_224508_2922595_B3-MLR-IFA-E4-20261216",
  "20261216_224628_2922951_B3-MLR-IFA-E7-20261216",
  "20261216_225505_2925371_B3-MLR-IFA-E100-20261216",
  "20261216_225817_2926162_B3-MLR-IFA-E100-20261216",
  "20261216_225932_2926537_B3-MLR-IFA-E100-20261216",
  "20261216_230028_2926760_B3-MLR-IFA-E100-20261216",
  "20261216_230138_2927039_B3-MLR-IFA-E10-20261216",
  "20261216_230245_2927311_B3-MLR-IFA-E10-20261216",
  "20261216_230400_2927616_B3-MLR-IFA-E10-20261216"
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


def training_reference():
    run=P.parent/'offline_training/mlr_ifa_b1_i1_drawer_20261214'
    def sha(f):
        return sha256(f.read_bytes()).hexdigest()
    def meta(f):
        return json.loads(f.read_bytes())
    assert sha(run/'windows.npz')==meta(run/'index.json')['index_sha']
    windows=np.load(run/'windows.npz')
    data=meta(run/'inputs.json')['data']
    out={}
    for task,sub in zip(['B1','I1','B3'],['b1_d_train50_20261209','i1_ode_v3_bc_20261207','b3_drawer_state4_20261209']):
        cache=P.parents[1]/'offline_diagnostics'/sub/'cache'
        for f in ('state.npy','command.npy','gripper_valid.npy','metadata.json','stamps_ns.npy'):
            assert sha(cache/f)==data[task]['cache'][f]
        q,a,valid,t=[np.load(cache/(n+'.npy')) for n in ('state','command','gripper_valid','stamps_ns')]
        idx=windows[task+'_train'][:,-1]
        start=[]
        close=[]
        transitions=[]
        initial=[]
        for episode in meta(cache/'metadata.json')['episodes']:
            rows=np.sort(idx[(idx>=episode['start'])&(idx<episode['stop'])])
            if len(rows)==0:
                continue
            first=rows[0]
            if valid[first]:
                initial.append([q[first,6],a[first,6]])
            z0=fk(q[first:first+1,:6])[0][0]
            start.append([*z0,q[first,6]])
            good=valid[rows[:-1]] & valid[rows[1:]] & (np.diff(rows)==1)
            hit=rows[1:][good & (a[rows[:-1],6]>=50) & (a[rows[1:],6]<50)]
            if len(hit)==0:
                continue
            j=hit[0]
            zz=fk(q[j:j+1,:6])[0][0]
            after=rows[np.argmin(abs(t[rows]-t[j]-1e9))]
            transitions.append([q[j,6],a[j,6],a[j,6]-q[j,6]])
            close.append([*zz,*(zz-z0),q[j,6],q[after,6]])
        assert len(start)==50
        def stats(v):
            return dict(n=len(v),percentiles=rnd(np.percentile(v,[0,10,50,90,100],axis=0),2))
        cmd=np.array(transitions)
        init=np.array(initial)
        opening=55 if task=='B3' else 70
        out[task]=dict(start=stats(start),close=stats(close),first_valid_n=len(init),
                       start_low=int(sum(init[:,0]<50)),start_low_open_intent=int(sum((init[:,0]<50)&(init[:,1]>=50))),
                       closure_delta_median=rnd(np.median(cmd[:,2]),2),
                       crosses_at_open=int(sum(opening+cmd[:,2]<50)))
    return out

def shell_tracking(i, f, x, j):
    import cv2
    cv2.setNumThreads(1)
    # Overhead scene pixels. First two patches sit on the cabinet, third on the table scene.
    def gray(k):
        return cv2.imread(str(f.with_suffix('') / x[k]['images']['scene']),cv2.IMREAD_GRAYSCALE)[:,:640]
    patches=[(221,44,255,75),(340,14,386,49),(383,96,415,131)]
    ref_im=gray(j)
    samples=[]
    for k in range(j,len(x)):
        image=gray(k)
        result=[]
        for u,v,a,b in patches:
            test=cv2.matchTemplate(image[v-14:b+14,u-14:a+14],ref_im[v:b,u:a],cv2.TM_CCOEFF_NORMED)
            _,peak,_,(xx,yy)=cv2.minMaxLoc(test)
            result.append([xx-14,yy-14,peak])
        samples.append(result)
    arr=np.array(samples)
    return dict(n=len(x)-j,end=rnd(arr[-1],3),max_xy_px=rnd(abs(arr[:,:,:2]).max(0)),min_score=rnd(arr[:,:,2].min(0),3))

def starts_and_paths():
    out={}
    for task in ['I1','B3']:
        items=[]
        for ep in eps:
            if ep['task']!=task:
                continue
            q,a,p,mask,c,o,z,t=demo(ep)
            if not len(c):
                continue
            j=c[0]
            items.append([*z[0],*z[j]-z[0]])
        a=np.array(items)
        out[task]=[rnd(v,2) for v in (a.min(0),np.median(a,axis=0),a.max(0))]
    return out

from datetime import datetime,timezone,timedelta
from hashlib import sha256

def compute():
    out=[]
    for i in range(1,len(FILES)+1):
        r,x,q,p,s,m,f=trial(i)
        task=FILES[i-1].split('_')[-1].split('-')[0]
        t=elapsed(x,r)
        clk=(r[0]['wall_ns']+starts(r)-r[0]['mono_ns'])/1e9
        z=fk(q[:,:6])[0]
        lo,hi=(5,55) if task=='B3' else (30,70)
        assert (s[:,6]==np.where(p[:,6]<50,lo,hi)).all()
        writes=[j for j,a in enumerate(x) if a['pika_write_sent']]
        assert writes==[0]+change(s).tolist()
        assert all(x[j]['pika_17_dispatch']['sent_mm']==s[j,6] for j in writes)
        logged=inputs(f)
        assert all(a['stamp'] in logged for a in x)
        windows=[logged[a['stamp']] for a in x]
        assert all(len(w['window'])==8 for w in windows)
        max_gap=max(max(np.diff(w['history'])) for w in windows)/1e6
        def timestr(when):
            return datetime.fromtimestamp(when,timezone(timedelta(hours=8))).strftime('%H:%M:%S')
        d=dict(id=i,task=task,epoch=r[0]['policy']['epoch'],start=timestr(clk),
               sha256=sha256(f.read_bytes()).hexdigest(),frames=len(x),seconds=rnd(t[-1],3),
               ended_by_operator='现场结束执行' in r[-1]['detail'],
               stop_ack='已收到从臂 STOP 反馈' in r[-1]['detail'],
               first_mm=rnd([q[0,6],p[0,6],s[0,6]],3),
               write_s_mm=[[rnd((x[j]['pika_17_dispatch']['usb_written_ns']-starts(r))/1e9,4),int(s[j,6])] for j in writes],
               min_prediction=rnd(p[:,6].min(),2),min_width=rnd(q[:,6].min(),2),end_width=rnd(q[-1,6],2),
               end_current_ma=x[-1]['gripper_at_image']['current_ma'],
               min_z=rnd(z[:,2].min()),max_history_gap_ms=rnd(max_gap),max_send_gap_ms=rnd(np.max(np.diff(t))*1000),
               max_joint_target_edit_rad=rnd(abs(s[:,:6]-p[:,:6]).max(),7))
        jj=[j for j in writes if s[j,6]==lo]
        if jj:
            j=jj[-1]
            l=np.argmin(abs(t-t[j]-1))
            b=np.argmin(q[j:,6])+j
            d.update(first_close_xyz=rnd(z[jj[0]]),final_close_xyz=rnd(z[j]),final_close_t=rnd(t[j],3),
                     net_from_final_close_xyz=rnd(z[-1]-z[j]),min_after_close_s=rnd(t[b]-t[j],3),
                     one_second_width=rnd(q[l,6],2) if t[l]-t[j]>.97 else None)
            if task=='B3':
                k=np.where(q[:,6]<10)[0]
                d['below10_s']=rnd(t[k[0]],3) if len(k) else None
                ix=np.where((t>=t[j]+.5)&(t<=t[j]+1))[0]
                if len(ix):
                    delta=fk(p[ix,:6])[0]-z[ix]
                    effective=fk(s[ix,:6])[0]-fk(m[ix,:6])[0]
                    d.update(n=len(ix),mean_out_goal=rnd(-delta[:,1].mean(),2),
                             mean_out_send=rnd(-effective[:,1].mean(),2),
                             steps_inward=int(np.sum(delta[:,1]>0)))
        if i in (7,9):
            d['overhead']=shell_tracking(i,f,x,jj[-1])
        d['initial_xyz']=rnd(z[0])
        if task=='I1':
            d['to_close']=rnd(z[jj[0]]-z[0])
        if task=='B3':
            k=np.where(z[:,1]>=200)[0]
            d['z_at_first_y200']=rnd(z[k[0],2]) if len(k) else None
        out.append(d)
    refs={}
    for task,a in refset.items():
        cols=[0,1,2,8,9,14]
        refs[task]=dict(n=len(a),stats=[rnd(v,2) for v in (a[:,cols].min(0),np.median(a[:,cols],axis=0),a[:,cols].max(0))])
    return dict(trials=out,reference=refs,starts_and_displacement=starts_and_paths(),train=training_reference())
if __name__=='__main__':
    show(compute())
