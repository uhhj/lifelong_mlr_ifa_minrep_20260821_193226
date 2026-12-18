"""Frozen-head input interventions on archived windows only. No control I/O."""
from archived import *
import copy,cv2,torch
from functools import lru_cache
sys.path.insert(0,str(PREV))
station=Path(sys.argv[1])
sys.path.insert(0,str(station))
from replay import CacheCore,PROFILES,xyz
sys.path.insert(0,str(CHAIN))
from chain_utils import setup,audit,original,features,branches,selected,locked_head
from i2_m6_motion import split_goal
reference=read(CHAIN/'comparison.json')
field=np.load(CHAIN/'field_private.npz')
phase=np.load(COMBO/'phases_private.npz')

def check():
    validate()
    assert sha(PREV/'replay.py')==read(PREV.parent/'i2_width_delta_20261217/audit.json')['helper']
    assert all(sha(station/k)==h for k,h in read(PREV/'manifest.json')['station'].items())

def decode(probs,stage):
    result=[];prev=55
    for table,k in zip(probs.argmax(-1),stage):
        h=table[{55:2,30:1,5:0}[prev]]
        if h==0:prev=split_goal(5,prev,int(k),30)
        elif h==2:prev=55
        result.append(prev)
    return np.array(result)

def infer(net,head,x,q):
    # Same batching as previous field replay, even on modified sequences.
    vals=[]
    for n in range(0,len(q),128):
        vals.append(branches(head,features(net,x[n:n+128],q[n:n+128],False)))
    return np.concatenate(vals)
def approach(prob,i,c,t,position,delta):
    g=decode(prob,phase[str(i)][:c])
    close=np.flatnonzero(g!=55)
    start=np.flatnonzero((g!=55)&np.r_[True,g[:-1]==55])
    d=np.linalg.norm(position[:c]-position[c],axis=1)
    reach=delta[:c,1]
    onset=int(close[0]) if len(close)else None
    return dict(frames=int(len(close)),starts=int(len(start)),switches=int(np.count_nonzero(np.diff(g))),
        distance=rounded(d[onset])if onset!=None else None,
        early_ms=rounded((t[c]-t[onset])*1000)if onset!=None else None,
        not_near_20=int(np.sum(d[close]>20)),outward=int(np.sum(reach[close]<0)),
        early60=int(np.sum(close<c-60)),last30=int(np.sum(close>=c-30)))

def open_probe(net,head,x,q,i,prob,a,h,j,end,tag):
    # Reproduce the original release first. Intervene only AFTER it.
    g=goals(reference['chain'][i]);r=reference['chain'][i][tag]
    if not r['qualified']:return None
    end=min(j+45,end)
    l=int(np.flatnonzero(g[j:end]==55)[0])+j
    post=slice(l+1,end)
    original=prob[post,2,:]
    t=np.asarray([r['stamp']for r in a])
    # Timestamp of hypothetical output: observed arm send start in that window.
    start=a[l]['send_started_ns']
    sample_ns=np.array([[row['gripper_ns']for row in z['plan']['state_feedback_ns']]for z in h[post]])
    age_ms=(sample_ns-start)/1e6
    width=field[f'q{i}'];w0=float(width[l])
    fw=np.array([r['feedback_ns']['gripper_ns']for r in a])
    assert np.all(np.diff(fw[l:end])>=0)
    marks=np.flatnonzero(width[l:end]-w0>=1)
    if not len(marks):raise ValueError('no opening in window')
    rise=l+int(marks[0])
    assert rise>l
    hist=np.asarray([z['history']for z in h[post]])
    idx=np.flatnonzero(original.argmax(1)==0)
    ri=int(idx[0]) if len(idx) else None
    assert bool(ri!=None)==r['real']['reclose']
    probes={}
    def tally(name,p):
        z=np.flatnonzero(p.argmax(1)==0)
        probes[name]=dict(first_ms=rounded((t[l+1+z[0]]-t[l])/1e6)if len(z)else None,
            peaks=int(len(z)),max=rounded(p[:,0].max()),at_original=rounded(p[ri,0])if ri!=None else None)
    tally('as_recorded',original)
    tally('frozen_ref',field[f'chain_fixed{i}'][post,2,:])
    for name in ('fixed','step55','delay33','delay_demo','delay300','delay600',
                 'freeze_view1','freeze_view2','freeze_joints','freeze_both_views','freeze_all'):
        states=q.clone();vis=x
        if name in ('fixed','step55')or name.startswith('delay'):
            if name=='fixed':new=w0
            elif name=='step55':new=55.
            else:
                lag=(133 if tag=='handle' else 167)if name=='delay_demo'else int(name[5:])
                # Shift only archived jaw rise. Do not scale motion speed.
                # Suppress any initial flat segment until the imposed rise.
                new=np.interp(age_ms-lag,(fw[rise-1:end]-fw[rise])/1e6,width[rise-1:end],left=w0)
            states[post,:,6]=torch.as_tensor(np.where(age_ms>0,new,states[post,:,6].cpu().numpy()),device='cuda')
            assert torch.equal(states[:,:,:6],q[:,:,:6])
        else:
            # Local sensitivity only: hold post-event tokens fixed. No retraining.
            mask=torch.tensor(hist>t[l],device='cuda')
            if name in ('freeze_joints','freeze_all'):
                states[post,:,:6][mask]=q[l,-1,:6]
            if name=='freeze_all':states[post,:,6][mask]=q[l,-1,6]
            if name!='freeze_joints':
                vis=x.clone()
                for channel in ([1]if name=='freeze_view1'else [2]if name=='freeze_view2'else [1,2]):
                    vis[post,:,channel,:][mask]=x[l,-1,channel,:]
        left=l+1;obs=[]
        for n in range((left//128)*128,end,128):
            ps=infer(net,head,vis[n:n+128],states[n:n+128])
            obs.append(ps[max(0,left-n):min(len(ps),end-n),2,:])
        tally(name,np.concatenate(obs))
    return dict(first=l-j,n=end-l-1,ref_lag=rounded((fw[rise]-start)/1e6),probes=probes)
def motion(position,delta,cmd,goal):
    u,v,k,w,b=map(int,boundaries(cmd)[:5])
    def during(start,stop,direction):
        sel=np.arange(start,min(stop,len(delta)-6))
        if not len(sel):return None
        dx=delta[sel];ref=position[sel+6]-position[sel]
        axis=direction*dx[:,1]
        off=np.linalg.norm(dx[:,[0,2]],axis=1)
        return dict(n=len(sel),along=int((axis>0).sum()),dominant=int((axis>off).sum()),
            dot=int((np.sum(ref*dx,1)>0).sum()),closed=int((goal[sel]!=55).sum()),
            signed_median=rounded(np.median(axis)),lateral=rounded(np.median(off)))
    y=position[:,1]
    prior=np.minimum.accumulate(y[w:])
    peak=w+int(np.argmax(y[w:]-prior))
    bottom=w+int(np.argmin(y[w:peak+1]))
    return dict(pull=during(u+18,min(u+78,v),-1),carry=during(k+15,w,1),
            push=during(bottom,peak,1),push_start=bottom,push_end=peak,stroke=rounded(y[peak]-y[bottom]),
            next_close=b,late_close_ms=None)
@torch.inference_mode()
def main():
    setup();audit();check();cv2.setNumThreads(1)
    prof=copy.deepcopy(next(v for v in PROFILES.values()if v.get('incremental_i2') and v['epoch']==1))
    cp=INC/'epoch015.pt'
    prof.update(epoch=15,updates=6855,checkpoint=str(cp.relative_to(station.parent)),sha256=sha(cp))
    core=CacheCore(prof);net=original();head=selected()
    records=[]
    for i,a,h in get_logs(list(map(Path,sys.argv[2:]))):
        folder=Path(sys.argv[2+i]).with_suffix('')
        @lru_cache(maxsize=40)
        def rgb(name):
            im=cv2.imread(str(folder/name))
            return np.stack(np.hsplit(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),2))
        buf=[];out=[]
        for obs in h:
            pixels=np.stack([rgb(frame['images']['model'])for frame in obs['window']])
            query=dict(q=obs['q'],state_rows=obs['plan']['state_rows'])
            out.append(core.predict_window(pixels,query,obs['history'],list(range(8))))
            buf.append(core.frozen[0].view(8,4,512).clone())
        out=np.array(out)
        x=torch.stack(buf)
        q=torch.tensor(np.array([z['plan']['state_rows']for z in h]),device='cuda',dtype=torch.float32)
        position=xyz(np.array([r['q']for r in a]))
        delta=xyz(out)-position
        t=field[f't{i}'];cmd=field[f'g{i}']
        prob=infer(net,head,x,q)
        err=float(abs(prob-field[f'chain{i}']).max())
        errw=float(abs(out[:,6]-field[f'base{i}']).max())
        assert err<1e-5 and errw<1e-5
        goal=decode(prob,phase[str(i)])
        assert np.array_equal(goal,goals(reference['chain'][i]))
        c=int(boundaries(cmd)[0]);tally={}
        for w in ['natural',55,58,62,66]:
            if w=='natural':p=prob
            else:
                states=q.clone()
                states[:c,:,6]=float(w)
                p=infer(net,head,x[:256],states[:256])
            tally[str(w)]=approach(p[:c],i,c,t,position,delta)
        row=dict(i=i,n=len(t),prob_error=err,arm_head_width_error=errw,approach=tally)
        if i>=3:
            u,v,k,w,b=map(int,boundaries(cmd)[:5])
            for tag,j,end in [('handle',v,k),('cube',w,b)]:
                row[tag]=open_probe(net,head,x,q,i,prob,a,h,j,end,tag)
            row['motion']=motion(position,delta,cmd,goal)
            later=np.flatnonzero(goal[b:]!=55)
            if len(later):row['motion']['late_close_ms']=rounded((t[b+later[0]]-t[b])*1000)
        records.append(row);print(i,err,errw,flush=True)
    check();dump('interventions.json',records)
    print('done')
if __name__=='__main__':main()
