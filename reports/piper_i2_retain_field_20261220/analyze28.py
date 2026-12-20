"""Compute episode metadata and statistics from the local private exports. All distances use the installed nominal FK."""
from pathlib import Path
import numpy as np,json,sys,hashlib
from fk25 import fk

def load(p):return json.loads(Path(p).read_bytes())
def rnd(x,n=5):return np.round(x,n).tolist()

class T:
 def __init__(self,r):
  self.r=r; self.a=r["rows"]
  for k in self.a[0]:setattr(self,k,np.array([d[k] for d in self.a]))
  self.x,self.R=fk(self.q[:,:6]);self.y=fk(self.m[:,:6])[0];self.b=fk(self.p[:,:6])[0];self.c=fk(self.u[:,:6])[0]
  self.k=np.flatnonzero(self.u[:,6]<50);self.j=self.k[0]if len(self.k)else len(self.u)-1
  self.e=np.r_[0,1+np.flatnonzero(np.diff(self.u[:,6])!=0)]


def pct(a):return rnd(np.percentile(a,[0,10,25,50,75,90,100],axis=0),4)
def pointrow(t,n):
    return dict(frame=int(n),cam_s=rnd(t.cam[n]/1e3),predicted_s=rnd(t.ms[n]/1e3),width=rnd(t.q[n,6],3),
                xyz=rnd(t.x[n],3),current_ma=int(t.current[n]),target=int(t.u[n,6]))
def case(i,t,ref):
    n=len(t.a);j=int(t.j)
    width=t.q[:,6];times=t.cam/1000
    positive=bool(len(t.k))
    indices=np.arange(n)
    task=np.flatnonzero((indices>=j)&(indices<=(210 if i==11 else n-1)))
    ids=task[(width[task]<16)&(width[task]>7)&(t.u[task,6]==5)&(t.current[task]<-800)]
    runs=np.split(ids, np.where(np.diff(ids)!=1)[0]+1)
    best=max(runs,key=len)
    hold={}
    if len(best):
        u,v=int(best[0]),int(best[-1])
        hold=dict(a=pointrow(t,u),b=pointrow(t,v),span=rnd((t.qrel[v]-t.qrel[u])/1e3,5),
            delta=rnd(t.x[v]-t.x[u],3),count=len(best),median_current_ma=rnd(np.median(t.current[best]),1))
    early=task[(t.cam[task]-t.cam[j])<=300.]
    early_at_send=task[(t.ms[task]-t.ms[j])<=300.]
    small=task[width[task]<16]
    full=task[width[task]<6]
    match=np.argmin(abs(t.x[:j+1,1]-160))
    seg=np.flatnonzero((t.x[:j,1]>130)&(t.x[:j,1]<=170))
    k=np.argmin(abs(t.x[seg,None,1]-ref.x[None,:126,1]),1)
    gap=t.x[seg,0]-ref.x[k,0]
    nxt=t.b[seg,0]-ref.x[k,0]
    def correct(v):return [int(np.sum(abs(nxt[v])<abs(gap[v]))),int(sum(v))]
    out=dict(run=i+1,stamp=t.r['st'],source=t.r['log'],inputs=t.r['inputs'],start=t.r['wall'],
            n=n,duration_s=rnd(t.r['duration'],4),cam_160_xyz=rnd(t.x[match],2)if abs(t.x[match,1]-160)<3 else None,
            side_correction=dict(plus=correct(gap>5),minus=correct(gap<-5)),first_or_last=pointrow(t,j),
            closing=positive,hold=hold,lowest_grip=rnd(width[task].min(),4),abs_peak_ma=int(np.max(abs(t.current[task]))),
            early_300_peak=rnd(t.x[early,1].max(),4),early_300_advance=rnd(t.x[early,1].max()-t.x[j,1],4),
            early_300_advance_send=rnd(t.y[early_at_send,1].max()-t.y[j,1],4),
            changes=[[int(k),int(t.u[k,6]),rnd(t.usb_ms[k]/1.e3)]for k in t.e if k<=task[-1]],
            at16=pointrow(t,small[0])if len(small)else None,
            delta16=rnd(t.x[small[0]]-t.x[j],3)if len(small)else None,
            to16_ms=rnd(t.qrel[small[0]]-t.usb_ms[j],2)if len(small)else None,
            to6_ms=rnd(t.qrel[full[0]]-t.usb_ms[j],2)if len(full)else None)
    if i>=4:return out
    assert positive and len(full)>0
    assert all(t.control[t.e]) and all(t.usb_ms[t.e]>0)
    assert np.array_equal(t.control.nonzero()[0],t.e)
    assert 'STOP' in t.r['detail'] and '已收到从臂 STOP 反馈' in t.r['detail']
    f=int(full[0]);late=np.arange(f,n)
    mask=t.ms>t.ms[-1]-1500
    out.update(cameras=t.r['extra'],initial_vs_first_deg=0.,end=pointrow(t,n-1),stop_ack=True,
        earliest_under6=pointrow(t,f),after_under6_s=rnd(t.r['duration']-times[f],3),
        new_close_to_end_delta=rnd(t.x[-1]-t.x[j],3),terminal_range_xyz=rnd(np.ptp(t.x[mask],0),4),
        terminal_max_target_xyz=rnd(np.max(abs(t.b[mask]-t.x[mask]),0),4),
        after_under6_outward_over2=int(sum(t.b[late,1]-t.x[late,1]<-2)),samples_after_under6=len(late),
        switch_count=int(sum(np.diff(t.u[j:small[0]+1,6])!=0)),max_empty_s=rnd(times[-1]-times[f],3),
        camera_zero=int(np.sum(width==0)),at_send_zero=int(np.sum(t.m[:,6]==0)),reduce=int(t.reduce.sum()),
        latency_ms=rnd(np.percentile(t.ms-t.cam,[50,95,100]),2),rate_hz=rnd(n/t.r['duration'],2),
        usb_latency_ms=rnd(t.usb_ms[j]-t.ms[j],3),write_meas=rnd(t.y[j],3),skips=int(sum(np.diff(t.seq[:,0])>1)),
        observation_skew_ms=rnd(np.percentile(abs(t.skew),[50,95,100]),2))
    return out

def compare(i,t,r):
    assert len(t.q)==len(r)
    j=int(t.j)
    base=np.asarray([v['plain']for v in r])
    old=int(np.flatnonzero(base==5)[0])
    candidates={k:fk(np.array([v[k]for v in r]))[0]-(t.y if 'cmd'in k else t.x)for k in ('steady','sustain','stcmd','sucmd')}
    assert np.max(abs(np.where((np.arange(len(t.q))>=j)[:,None],candidates['sustain'],candidates['steady'])-(t.b-t.x)))<1.e-8
    def pair(a,b):
        return {k:rnd(v[a:b].mean(0),4) for k,v in candidates.items()}
    ids=np.asarray([k for k,v in enumerate(r) if k>=len(r)-45 and 'aperture'in v])
    small={}
    for w in ('5','9.5','11.75','14'):
        z=fk(np.array([r[k]['aperture'][w] for k in ids]))[0]-t.x[ids]
        small[w]=rnd(z.mean(0),4)
    return dict(previous=pointrow(t,old),new=pointrow(t,j),delay_ms=rnd(t.ms[j]-t.ms[old],3),windows=j-old,
       gain_y=rnd(t.x[j,1]-t.x[old,1],4),base_switches=[[int(k),int(base[k])]for k in np.r_[0,1+np.flatnonzero(np.diff(base))]],
       closing6=pair(j,j+6),closing12=pair(j,j+12),last35=pair(-35,None),
       near_load=pair(136,143)if i==2 else None,altered=small,n_altered=len(ids),
       factual=rnd((t.b[ids]-t.x[ids]).mean(0),4))

def reference(data):
    out=dict(hashes=data['hashes'])
    for sp,n in [('train',50),('val',8),('test',8)]:
        a=data[sp]
        assert len(a)==n
        x=[u['ms300']for u in a]
        out[sp]=dict(n=n,close_y=pct([e['close'][1]for e in a]),peak_y=pct([e['peak'][1]for e in x]),
          advance_y=pct([e['forward']for e in x]),min_width=pct([e['min_width']for e in a]),
          near=int(sum(e['peak'][1]<202 for e in x)),gaps=int(sum(e['gap']for e in x)))
    return out

def run(src,paired,ref,swaps,target):
    from vision28 import analyze
    H=[T(e) for e in load(src)]
    P=load(paired)
    assert len(H)==12 and P['verified']==sum(len(t.q) for t in H[:4])==1254
    runs=[case(i,t,H[-1]) for i,t in enumerate(H)]
    for i in range(4):
        runs[i]['initial_vs_first_deg']=round(float(np.max(abs(np.rad2deg(H[i].q[0,:6]-H[0].q[0,:6])))),4)
    t=H[2]
    third=[dict(**pointrow(t,k),measured_width=rnd(t.m[k,-1],3),
       raw_delta=rnd(t.b[k]-t.x[k],3),sent_delta=rnd(t.c[k]-t.y[k],3))for k in range(135,147)]
    geom=dict(runs=runs,third=third,reference=reference(load(ref)),verified=P['verified'],
              fk=hashlib.sha256(Path('fk25.py').read_bytes()).hexdigest())
    comparisons=dict(same_input=[compare(i,t,P['rows'][i])for i,t in enumerate(H[:4])],
                   swaps=load(swaps),max_reserved=P['memory_mib'],reproduced=P['verified'])
    sight=analyze(H)
    for k,v in [('geometry',geom),('paired',comparisons),('vision',sight)]:
        p=Path(target)/(k+'.json')
        body=json.dumps(v,allow_nan=False,ensure_ascii=False,indent=1)+'\n'
        if p.exists():assert json.loads(p.read_bytes())==v
        else:p.write_text(body,encoding='utf8')
    print('PASS',P['verified'], 'observations',len(H),'archives',sum(x['checked'] for x in sight['cases']),'frames')
if __name__=='__main__':run(*sys.argv[1:])
