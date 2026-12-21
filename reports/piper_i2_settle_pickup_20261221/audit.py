"""Fixed-observation audit of I2 pickup. Inputs are local to the private policy archive."""
from pathlib import Path
import sys,json
sys.dont_write_bytecode=True
s=Path(sys.argv[1]).resolve()
logs=s.parent/'policy_runs'
cache=s.parent.parent/'offline_diagnostics/i2_ode_wrist_20261216/cache'
sys.path.insert(0,str(s))
from i1_eef_ik import fk

from pathlib import Path
import sys,os,json,math,datetime,hashlib
from collections import Counter
import numpy as np
import cv2
sys.dont_write_bytecode=True
cv2.setNumThreads(1)
runs=['20261221_125006','20261221_125412','20261221_125531','20261221_125656','20261221_125826','20261217_205040']
def readlines(p):
    with Path(p).open('rb')as f:return [json.loads(u)for u in f if u.strip()]
def zhash(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def npconv(x):
    if isinstance(x,(np.integer,np.floating,np.bool_)):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    raise ValueError(type(x))
def output(x):print(json.dumps(x,default=npconv,ensure_ascii=False,allow_nan=False))
def gettrial(i):
    file,=logs.glob(runs[i]+'_*I2-*.jsonl')
    return file
def flip(a):return np.flatnonzero(a[1:]!=a[:-1])+1
def bjt(t):return datetime.datetime.fromtimestamp(t/1e9,datetime.timezone(datetime.timedelta(hours=8))).strftime('%H:%M:%S.%f')[:-3]
class Trial:
    def __init__(self,i):
        self.i=i
        self.file=gettrial(i)
        self.d=self.file.with_suffix('')
        self.log=readlines(self.file)
        self.start,=[j for j in self.log if j['event']=='start']
        self.end=self.log[-1]
        self.t0=self.start['mono_ns']
        self.wall=self.log[0]['wall_ns']+self.t0-self.log[0]['mono_ns']
        self.sent=[j for j in self.log if j.get('sent')]
        self.n=len(self.sent)
        self.duration=(self.end['mono_ns']-self.t0)/1e9
        self.t=np.array([(j['mono_ns']-self.t0)/1e9 for j in self.sent])
        self.m,self.q,self.p,self.out=[np.array([j[k]for j in self.sent])for k in ['measured_at_send','q','p','sent']]
        self.cmd=self.out[:,6].astype(int)
        self.w=self.m[:,6]
        self.current=np.array([j['gripper_at_image']['current_ma']for j in self.sent])
        self.xyz,self.R=fk(self.m[:,:6])
        self.xq,self.Rq=fk(self.q[:,:6])
        self.xp,self.Rp=fk(self.p[:,:6])
        self.change=flip(self.cmd)
        self.oa=int([j for j in self.change if self.cmd[j]==55][-1 if i!=5 else 0])
        self.a=int([j for j in self.change if self.cmd[j]==5 and j<self.oa][-1])
        self.c=next((int(j)for j in self.change if self.cmd[j]==30),None)
        self.r=next((int(j)for j in self.change if self.c and j>self.c and self.cmd[j]==55),None)
        self.low=self.oa+int(np.argmin(self.xyz[self.oa:(self.r or self.n),2]))
        self._loaded=False
    def inputs(self):
        z=readlines(self.d/'inputs.jsonl')
        self.inps={u['stamp']:u for u in z if u.get('mode_at_query')=='execute'}
        self.rows=[self.inps[j['stamp']]for j in self.sent]
        self.pl=[u['plan']for u in self.rows]
        if self.i<5:
            self.scores=np.array([j['jaw_logits']for j in self.pl])
            self.stage=np.array([j['m6_stage']for j in self.pl])
            self.phases=np.array([j['settle_phase']for j in self.pl])
            self.mix=np.array([j['settle_weights']for j in self.pl])
        self._loaded=True
        return self
    def image(self,j,small=False):
        p=self.d/self.sent[j]['images']['model' if small else 'scene']
        img=cv2.imread(str(p))
        assert img is not None
        return img

def top(bgr):
    b,g,r=bgr[49:97,36:91].astype(float).transpose(2,0,1)
    mask=((r-b>17)&(r>g+3)&(g>b+5)&(r>62)).astype('uint8')
    _,_,comp,pts=cv2.connectedComponentsWithStats(mask,8)
    choices=[(n,x+36,y+49) for (_,_,wi,he,n),(x,y) in zip(comp[1:],pts[1:]) if 22<n<=300 and wi<20 and he<21]
    return max(choices)[1:] if choices else (np.nan,np.nan)
def model_pos(u):
    return np.c_[np.ones(len(u)),np.array(u)-[75,72]]@norm['beta']
def firstgoal(f):
    src=[]
    for z in f.rows[0]['window']:
        m=cv2.imread(str(f.d/z['images']['model']))
        src.append(top(m[:,:192]))
    v=np.array(src)
    seen=v[np.isfinite(v).all(1)]
    uv=np.median(seen,0) if len(seen)else norm['uv']
    return uv,len(seen),model_pos(uv[None])[0]
def closest(f,p):
    return np.linalg.norm(f.xyz[:,:2]-p,axis=1)
def closemargin(f):
    return f.scores[:,0]-f.scores[:,1:].max(1)
def stepinfo(f,j):
    return [j,round(f.t[j],3),*f.xyz[j].round(1),round(f.w[j],2),f.cmd[j],f.current[j],f.stage[j],f.scores[j].round(2)]
def cfgread():
    cfg=json.loads((s/'profiles.json').read_bytes())[json.loads(gettrial(0).open('rb').readline())['task']]
    for name in ('cube_m3','settle_transition','settle_held','approach','retain_step','jaw_step'):
        src=cfg[name]
        for k,hashval in (src['sha256'].items() if isinstance(src['sha256'],dict)else [('',src['sha256'])]):
            assert zhash(s.parent/src['path']/k)==hashval
    return cfg
cfg=cfgread()
norm=dict(np.load(s.parent/cfg['cube_m3']['path']/'norm.npz'))

def tilt(r):
    return np.degrees(np.arccos(np.clip(-r[...,2,2],-1,1)))
def yaw(r):
    return np.degrees(np.arctan2(-r[...,1,0],-r[...,0,0]))
def crossing(w,i,end,target=50):
    inds=np.arange(i,end)
    valid=inds[w[inds]>=target]
    return int(valid[0])if len(valid) else None
def pose7(p,r):
    return np.concatenate([p,tilt(r)[...,None],yaw(r)[...,None]],axis=-1)
def phasesdemo(b,E):
    pts,R=fk(b['state'][:,:6])
    z=pose7(pts,R)
    ii=[]
    for e in E:
        h,r,c,o,t=trans(b,e)
        j=crossing(b['state'][:,6],r,c)
        hh=r+int(np.argmax(pts[r:c,2]))
        k=next((idx for idx in range(j,c)if pts[idx,1]<20),c)
        l=next((idx for idx in range(hh,c)if pts[idx,2]<=20),c)
        ii.append([h,r,j,k,l,c,hh])
    ii=np.array(ii)
    return ii,z[ii]
def phases(f):
    stop=f.c+1 if f.c else f.n
    j=crossing(f.w,f.oa,stop)
    if j is None:return None
    # Peak only considered up to first entry to the low region or the end of the approach.
    k=next((idx for idx in range(j,stop)if f.xyz[idx,1]<20),None)
    l=None if k is None else next((idx for idx in range(k,stop)if f.xyz[idx,2]<=20),None)
    hh=f.oa+int(np.argmax(f.xyz[f.oa:(l+1 if l is not None else stop),2]))
    return j,k,l,hh

def dataset():
    return {k:np.load(cache/(k+'.npy'),mmap_mode='r')for k in ('state','command','gripper_valid','gap_after','stamps_ns','images')}
def entries():
    return [j for j in json.loads((cache/'metadata.json').read_bytes())['episodes']if j['split']=='train']
def trans(b,e):
    ok=np.flatnonzero(b['gripper_valid'][e['start']:e['stop']])+e['start']
    return ok[flip(b['command'][ok,6]>=50)]

def wood(rgb,cut=16):
    # 192x144 RGB wrist view. Ignore tray rim and use the warm, compact patch nearest the fingers.
    r,g,b=rgb[57:,18:175].astype(float).transpose(2,0,1)
    raw=((r-b>cut)&(r>g-2)&(g>b+5)&(r>35)).astype(np.uint8)
    a=cv2.morphologyEx(cv2.morphologyEx(raw,cv2.MORPH_CLOSE,np.ones((4,4),np.uint8)),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,lab,bb,cents=cv2.connectedComponentsWithStats(a,8)
    choices=[]
    for k in range(1,n):
        x,y,w,h,m=map(int,bb[k]);u,v=cents[k]+[18,57]
        if not (320<m<3350 and 14<=w<=74 and 11<=h<=65 and m/(w*h)>.36):continue
        choices.append([m,round(u,2),round(v,2),x+18,y+57,w,h])
    return sorted(choices,reverse=True)[0]if choices else None
def see(f,j,cut=16):return wood(f.image(j,True)[:,192:,::-1],cut)
def distances(w):return math.hypot(w[1]-106,w[2]-121) if w else np.inf
def span(a):return np.percentile(np.asarray(a),[10,50,90],axis=0).round(2)

def refstats():
    b=dataset();e=entries()
    rows=[]
    uvrow=[]
    for t in e:
        h,r,c,o,l=trans(b,t)
        p=fk(b['state'][[h,r,c,o],:6])[0]
        rgb=b['images'][t['start']:t['start']+8,0].transpose(0,2,3,1)
        uv=np.array([top(im[:,:,::-1])for im in rgb])
        valid=uv[np.isfinite(uv).all(1)]
        v=np.median(valid,axis=0)if len(valid)else norm['uv']
        g=model_pos(v[None])[0]
        wr=wood(b['images'][c,1].transpose(1,2,0),12)
        bbox=wr[1:3]if wr else [np.nan]*2
        sc=(int(b['stamps_ns'][c])-int(b['stamps_ns'][r]))/1e9
        rows.append([*p[0],*p[1],*p[2],*p[3],*v,len(valid),*g,*bbox,sc,b['state'][c,6],np.median(b['state'][c+10:o-5,6])])
    return np.array(rows)

def qround(x):return np.round(np.asarray(x),3)
def toptile(f,j):return top(f.image(j,True)[:,:192])
def rel(a):return [float(u)for u in qround(a)]
def measurement(f,j):
    obj=see(f,j,12)
    return dict(index=j,t_sec=round(float(f.t[j]),3),xyz_tilt_yaw=pose7(f.xyz[j],f.R[j]).round(2),
                actual_mm=round(f.w[j],3),target_mm=f.cmd[j],mA=f.current[j],
                center=obj[1:3]if obj else None)
def scorecard(f):
    assert f.end['event']=='end'
    day=f.i<5
    frame_times=np.array([u['stamp']for u in f.rows])
    seq=np.array([[[x['cameras'][role]['sequence']for role in ['external','wrist']]for x in u['window']]for u in f.rows])
    assert seq.shape==(f.n,8,2)
    skew=np.array([r['skew_ns']for r in f.rows])/1e6
    gaps=(np.diff(seq,axis=1)!=1).any((1,2))
    lag=np.array([(r['mono_ns']-r['stamp'])/1e6 for r in f.sent])
    assert np.all(np.diff(frame_times)>0)
    uv,n,g=firstgoal(f)
    since=f.oa+1;stop=f.c+1 if f.c is not None else f.n
    writes=[[j,k['pika_17_dispatch']['sent_mm']]for j,k in enumerate(f.sent)if k.get('pika_write_sent')]
    t0=f.sent[f.oa]['pika_17_dispatch']['usb_written_ns']
    def first(th):
        j=crossing(f.w,f.oa,stop,th)
        if j is None:return None
        return round((f.sent[j]['measured_at_send_ns']['gripper_ns']-t0)/1e9,3)
    m=dict(i=f.i+1,start=bjt(f.wall),duration=round(f.duration,3),profile=f.log[0]['task'],n=f.n,
        sha256=zhash(f.file),input_sha256=zhash(f.d/'inputs.jsonl'),widths=[[j,round(f.t[j],3),f.cmd[j]]for j in [0,*f.change]],
        writes=writes,handle_release=f.oa,cube_close=f.c,actual_20_s=first(20),actual_50_s=first(50),
        extra_predictions=len(f.inps)-f.n,stop_ack='已收到从臂 STOP 反馈'in f.end['detail'],
        reason=f.end['detail'].split('；')[0],continuous_windows=int(sum(~gaps)),
        new_frame_discontinuities=(np.diff(seq[:,-1],axis=0)!=1).any(1).sum(),
        lag_ms=np.percentile(lag,[50,95,100]).round(2),skew_p95_ms=round(np.percentile(skew,95),3),
        initial_position_px=qround(uv),initial_detected=n,approx_goal_mm=qround(g),
        release=measurement(f,f.oa),before_release_width_mm=round(f.w[f.oa],2),
        measured_range_mm=np.round([f.w.min(),f.w.max()],3),initial_joints_deg=np.round(np.rad2deg(f.m[0,:6]),3))
    if day:
        assert f.log[0]['policy']==cfg and f.log[0]['gripper_transport']['opcode']=='0x17'
        assert np.array_equal(f.p[:,6],f.cmd)and all(r['pika_17_dispatch']['intent_mm']==f.cmd[j]for j,r in enumerate(f.sent))
        assert not any(r.get('missing_state_indices')for r in f.pl)
        assert np.array_equal(np.array([u['p'][:]for u in f.rows]),f.p)
        compare=f.scores.argmax(1)
        gap=closemargin(f)
        j=since+int(gap[since:stop].argmax())
        proposal=fk(np.array([u['sustain_proposal']for u in f.pl[since:]]))[0]
        d=np.linalg.norm(proposal-f.xp[since:],axis=1)
        m.update(qualifying=len(d),max_settle_difference_mm=float(d.max()),sustain_min=float(f.mix[since:,2].min()),
            predicted_close_hold_open=np.bincount(compare[since:stop],minlength=3),
            closest_to_close_index=j,closest_time_s=round(f.t[j],3),best_margin=round(gap[j],4),
            closest_scores=f.scores[j].round(4),closest_stage=f.stage[j],peak_frame=measurement(f,j),
            last_sent=measurement(f,f.n-1),min_x_after_release=round(f.xyz[since:,0].min(),1))
    phase=phases(f)
    if phase is not None:
        j,k,l,hh=phase
        m.update(open50=measurement(f,j))
        if k is not None:m.update(transfer=measurement(f,k))
        if l is not None:
            m.update(low=measurement(f,l),arc_peak=measurement(f,hh),x_minus_goal_at_low=round(f.xyz[l,0]-g[0],2),
                delta_xy_low=qround(f.xyz[l,:2]-g),lag_around_low_ms=np.percentile(lag[hh:stop],[50,95,100]).round(2))
            if day:
                tag=f.c or m['closest_to_close_index']
                x=np.arange(hh,tag+1)
                prev=np.linalg.norm(f.xq[x,:2]-g,axis=1)
                tgt=fk(f.out[x,:6])[0]
                d1=np.linalg.norm(f.xp[x,:2]-g,axis=1)
                d2=np.linalg.norm(tgt[:,:2]-g,axis=1)
                m.update(usability=dict(n=len(x),mean_xy_gain=round((prev-d1).mean(),3),toward=(prev>d1).sum(),
                    toward_sent=(prev>d2).sum(),max_exec_change_mm=round(np.linalg.norm(tgt-f.xp[x],axis=1).max(),3),
                    yaw_delta=round(yaw(f.R[tag])-yaw(f.R[l]),2),after_low_x_progress=round(f.xyz[tag,0]-f.xyz[l,0],1),
                    remaining_xy_at_vote=round(np.linalg.norm(f.xyz[tag,:2]-g),2),
                    latency_p95=round(np.percentile(lag[x],95),3),max_period_ms=round(np.diff(f.t[x]).max()*1e3,2)))
    if f.c is not None:
        j=f.c
        tx=f.sent[j]['pika_17_dispatch']['usb_written_ns']
        h=np.flatnonzero(f.t>=f.t[j]+.5)[0]
        end=np.flatnonzero(f.t>=f.t[j]+1.5)[0]
        a=np.arange(h,end)
        target=f.w[j:]
        m.update(close=measurement(f,j),width_half_to_1p5=span(f.w[a]),current_abs_median=np.median(abs(f.current[a])),
            feedback_0p5=measurement(f,h),height_change_after_1p5=round(f.xyz[end,2]-f.xyz[j,2],2),
            delay_to_38_ms=round((f.sent[j+np.flatnonzero(target<38)[0]]['measured_at_send_ns']['gripper_ns']-tx)*1e-6,2))
    return m

def reference():
    b=dataset();E=entries()
    assert len(E)==len({e['episode_id']for e in E})==50 and all(len(trans(b,e))==5 for e in E)
    ix,pose=phasesdemo(b,E)
    assert all(k[-1]<k[4]<=k[5]for k in ix)
    raw=refstats()
    a=pose[:,4,:2]-raw[:,15:17]
    period=(b['stamps_ns'][ix[:,2]].astype(float)-b['stamps_ns'][ix[:,1]].astype(float))/1e9
    cmd=raw[:,17:19]
    cut={}
    for c in (12,16,20):
        val=[wood(b['images'][j,1].transpose(1,2,0),c)for j in ix[:,5]]
        valid=[u[1:3]for u in val if u is not None]
        cut[str(c)]=dict(n=len(valid),center=span(valid))
    return dict(n=len(E),meta=zhash(cache/'metadata.json'),counts=[len(E),len(ix),int(np.sum(raw[:,14]==8))],
            summary_pose=span(pose),seconds=span(period),actual_50_s_max=round(period.max(),3),
            opening_at_cube=span(raw[:,20]),after_close=span(raw[:,21]),uv=span(raw[:,12:14]),
            initial_px_range=np.stack([raw[:,12:14].min(0),raw[:,12:14].max(0)]).round(3),
            from_release_to_close=span(raw[:,19]),cube_at_command=span(cmd),
            low_x_range=np.round([pose[:,4,0].min(),pose[:,4,0].max()],2),
            grip_center_test=cut,relative_descent_xy=span(a),relative_x_range=rel([a[:,0].min(),a[:,0].max()]),
            target_map_error_mm=span(np.linalg.norm(pose[:,5,:2]-raw[:,15:17],axis=1)),
            excursion_mm=span(np.linalg.norm(a,axis=1)),count_low_before_close=(ix[:,4]<ix[:,5]).sum())

def tray(bgr):
    b,g,r=bgr.astype(float).transpose(2,0,1)
    raw=((r-g>23)&(r-b>15)&(r>95)&(b>=g-4)).astype(np.uint8)
    raw=cv2.morphologyEx(raw,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,lab,boxes,centers=cv2.connectedComponentsWithStats(raw)
    cand=[(m,*p)for (x,y,w,h,m),p in zip(boxes[1:],centers[1:])if 80<p[0]<149 and 44<p[1]<100 and m>350]
    return max(cand)if cand else [0,np.nan,np.nan]
def scene_comparison():
    b=dataset();E=entries()
    demo=np.array([[*tray(b['images'][e['start'],0].transpose(1,2,0)[:,:,::-1]),*top(b['images'][e['start'],0].transpose(1,2,0)[:,:,::-1])]for e in E])
    a=demo[:,3:]-demo[:,1:3]
    results=[]
    for i in range(6):
        f=Trial(i).inputs()
        first=f.image(0,True)[:,:192]
        g=np.array(tray(first))
        center,n,goal=firstgoal(f)
        result=dict(i=i+1,initial=rel(center),tray=rel(g),relative=rel(center-g[1:]))
        results.append(result)
    return dict(trays=span(demo),offsets=span(a),limits=[a.min(0).round(2),a.max(0).round(2)],runs=results)

def details():
    records=[]
    for i in range(6):
        f=Trial(i).inputs()
        k=scorecard(f)
        for key in ('release','last_sent','peak_frame','transfer','open50','arc_peak','low','feedback_0p5','close'):
            if key in k and key not in ('close',):k[key].pop('center',None)
        if i in (0,2,4,5):
            vote=f.c or k['closest_to_close_index']
            obs=[see(f,vote,cut) for cut in (12,16,20)]
            k['sensitivity']=[obj[1:3]if obj else None for obj in obs]
            k['vote_index']=int(vote)
            k['initial_tray_center']=rel(tray(f.image(0,True)[:,:192])[1:])
            k['top_pair']=[rel(toptile(f,j))for j in ([400,540]if i==0 else [400,560]if i==2 else [600,720]if i==4 else [320,340])]
        if i==2:
            changed=f.c+1
            k.update(end_held_stage_windows=int(np.sum(f.stage[changed:]==5)),end_held_goals=int(np.sum(f.cmd[changed:]==30)),
                    after_close_count=f.n-changed,post_close_s=round(f.duration-f.t[f.c],3),
                    post_close_peak_z=round(f.xyz[changed:,2].max(),3),end_close_width=round(f.w[-1],3))
        if i==3:
            k['trace']=dict(index=f.oa,widths=np.round(f.w[f.oa:],4),gap_after_release=round((f.end['mono_ns']-f.sent[f.oa]['pika_17_dispatch']['usb_written_ns'])/1e6,2),
                history_exists=(f.d/'pika_motor_history.json').is_file(),flag=bool(cfg.get('wrist_approach')),last_state_status=f.sent[-1]['gripper_at_image']['status'])
        records.append(k)
    return records
def collect():
    sc=scene_comparison()
    files=['i1_eef_ik.py','runner.py','bus.py','i1_native_can.py','i2_cube_m3.py','ready_predictor.py','profiles.json','settle_predictor.py','retain_predictor.py','sustain_predictor.py']
    output(dict(demos=reference(),records=details(),framecheck=sc,station={k:zhash(s/k)for k in files}))
if __name__=='__main__':collect()
