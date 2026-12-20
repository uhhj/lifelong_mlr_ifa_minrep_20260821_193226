"""Compute episode metadata and statistics from the local private exports. All distances use the installed nominal FK."""
from pathlib import Path
import numpy as np,json,sys,hashlib
from fk25 import fk
from sight25 import analyze
def load(p):return json.loads(Path(p).read_bytes())
def rnd(x,n=5):return np.round(x,n).tolist()

class T:
 def __init__(self,r):
  self.r=r; self.a=r["rows"]
  for k in self.a[0]:setattr(self,k,np.array([d[k] for d in self.a]))
  self.x,self.R=fk(self.q[:,:6]);self.y=fk(self.m[:,:6])[0];self.b=fk(self.p[:,:6])[0];self.c=fk(self.u[:,:6])[0]
  self.k=np.flatnonzero(self.u[:,6]<50);self.j=self.k[0]if len(self.k)else len(self.u)-1
  self.e=np.r_[0,1+np.flatnonzero(np.diff(self.u[:,6])!=0)]

def summarize(raw,replay,local_dir):
    data=load(raw);cf=load(replay);H=[T(r)for r in data]
    def pred(i,model,proj=False):
        t=H[i];raw=cf['rows'][i]if i<2 else cf['older']
        by=np.array([(a['projected']if proj else a)[model][:6]for a in raw])
        return fk(by)[0]-(t.y if proj else t.x)[:len(raw)]
    out=[]
    for i,t in enumerate(H):
        j=int(t.j)
        open_until=j if len(t.k) else len(t.a)
        slot=slice(j,min(len(t.a),j+35))
        widths=t.q[:,6]
        edges=[dict(window=int(u),s=rnd(t.ms[u]/1000),goal=int(t.u[u,6]),feedback=rnd(widths[u],3))for u in t.e if u<=j+30]
        depths={}
        for d in [80,100,120,140,160]:
            k=int(np.argmin(abs(t.x[:j+1,1]-d)))
            if abs(t.x[k,1]-d)<=2.:
                depths[str(d)]=dict(index=k,xyz=rnd(t.x[k],2))
        radio=np.max(abs(t.u[:,:6]-t.p[:,:6]),axis=1)
        case=dict(rank=i,window=t.r['st'],wall=t.r['wall'],n=len(t.a),log=t.r['log'],inputs=t.r['inputs'],
            duration_s=rnd(t.r['duration']),start_xyz=rnd(t.x[0]),start_deg=rnd(np.rad2deg(t.q[0,:6])),
            nominal_intersections=depths,first_close=j if len(t.k)else None,events=edges,
            at_close_or_stop_xyz=rnd(t.x[j]),arm_at_close_deg=rnd(np.rad2deg(t.q[j,:6])),
            max_y_until_plus_35=rnd(t.x[:j+35,1].max()),peak_abs_ma=int(np.max(abs(t.current[slot])))if len(t.k)else None,
            last_open_mm=rnd(widths[j],3),opening_28_windows_later=rnd(widths[j+28],3)if j+28<len(widths)else None,
            age_ms=rnd(np.percentile(t.ms-t.cam,[50,95,100]),3))
        if i<2:
            assert np.all(np.diff(t.seq,axis=0)==1)and len(t.a)==len(cf['rows'][i])
            last=slice(max(0,len(t.a)-60),len(t.a))
            case.update(max_abs_tracking_deg=rnd(np.max(abs(np.rad2deg(t.m[1:,:6]-t.u[:-1,:6])))),
                track_reductions=int(t.reduce.sum()),constrained=np.flatnonzero(radio>1.e-6).tolist(),
                camera=t.r['extra'],max_gap_ms=rnd(np.max(np.diff(t.cam)),4),
                max_skew_ms=rnd(t.skew.max(),3),max_joint_age_ms=rnd(t.qage.max(),3),max_jaw_age_ms=rnd(t.age.max(),3),
                stop_feedback='STOP' in t.r['detail'],first_close_at_send_xyz=rnd(t.y[j])if len(t.k)else None,
                issued_mm=[int(v)for v in t.u[t.control.astype(bool),6]],grip_range=rnd([min(widths),max(widths)],4),
                terminal_x=rnd(t.x[-1]),last_60_xyz_span_mm=rnd(np.ptp(t.x[last],axis=0),4),
                last_60_median_current_ma=rnd(np.median(abs(t.current[last]))),terminal_mm=rnd(widths[-1],4),
                initial_stage=int(t.stage[0]),terminal_stage=int(t.stage[-1]))
            if i==0:
                case.update(quiet_tail_seconds=rnd((t.cam[-1]-t.cam[-60])/1.e3),
                    first_12=int(np.flatnonzero(widths<12)[0]),first_6=int(np.flatnonzero(widths<6)[0]),
                    highest_forward=rnd(t.x[:,1].max()),highest_request=rnd(t.b[:,1].max()),
                    last_60_openings=rnd([min(widths[last]),max(widths[last])],3))
        out.append(case)
    start=[]
    for r in cf['first']:
        i=0 if r['state']==data[0]['st']else 1
        start.append({k:r[k]for k in ['state','overhead','wrist']}|dict(request=rnd(fk(np.asarray(r['p']['sustain'][:6]))[0]-H[i].x[0])))
    pieces=[]
    for i,a,b in [(0,0,60),(0,60,90),(0,90,106),(0,106,128),(0,132,201),(1,0,60),(1,60,90),(1,106,128),(2,76,92),(2,104,120)]:
        t=H[i]
        z=dict(case=i,first=a,stop_exclusive=b,n=b-a,first_time=rnd(t.cam[a]/1000),last_time=rnd(t.cam[b-1]/1000),
            y_range=rnd([min(t.x[a:b,1]),max(t.x[a:b,1])]),actual_y_change=rnd(t.x[b-1,1]-t.x[a,1]))
        for tag in ('steady','rail','aligned','sustain'):
            rawstep=pred(i,tag)[a:b];z[tag]=dict(raw=rnd(rawstep.mean(0)),positive_y=int(sum(rawstep[:,1]>0)))
            if i<2:
                limited=pred(i,tag,True)[a:b]
                z[tag]['limited']=rnd(limited.mean(0))
                if tag=='sustain':assert np.allclose(limited,(t.c-t.y)[a:b],atol=1.e-8,rtol=0)
        pieces.append(z)
    x=H[1].q[0,:6]-H[0].q[0,:6]
    return dict(cases=out,delta_deg=rnd(np.rad2deg(x),4),start_gap_mm=rnd(np.linalg.norm(H[1].x[0]-H[0].x[0])),
      views=analyze(local_dir),motions=pieces,matched_start=start,maxerr=cf['maxerr'],control=cf['control'],
      trunk=cf['checks'],weights=cf['files'])
if __name__=='__main__':
    result=summarize(sys.argv[1],sys.argv[2],Path(sys.argv[3]))
    print(json.dumps(result,allow_nan=False,sort_keys=True))
