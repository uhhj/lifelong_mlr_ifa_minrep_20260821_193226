"""Private records and fixed-observation tests. No connection to robot devices."""
from pathlib import Path
import numpy as np,json,base64,zlib
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent/'piper_i2_jointview_release_20261221'))
from fk25 import fk
def private(k):
    v=json.loads(Path('private40_'+k+'.out').read_bytes())
    if v.startswith('"'):v=json.loads(v)
    return json.loads(zlib.decompress(base64.b64decode(v)))
traces=private('runs')
class Trial:
    def __init__(self,i):
        r=self.r=traces[i];self.i=i+1;self.y=y=r['rows'];self.n=len(y);self.t0=r['start']['mono_ns']
        h=lambda k:np.array([z[k] for z in y],float)
        self.month=r["wall"][11:19]
        self.a=h('measured_at_send');self.q=h('q');self.p=h('p');self.u=h('sent')
        self.x,self.rot=fk(self.a[:,:6])
        self.fx=fk(self.q[:,:6])[0];self.px=fk(self.p[:,:6])[0];self.ux=fk(self.u[:,:6])[0]
        self.w=self.a[:,6];self.goal=self.u[:,6];self.ch=np.where(np.diff(self.goal)!=0)[0]+1
        self.t=self.sec(h('mono_ns'));self.cam=self.sec(h('stamp'))
        self.g=self.sec(np.array([z['measured_at_send_ns']['gripper_ns'] for z in y],dtype=np.int64))
        self.gt=self.sec(np.array([z['grip']['stamp_ns'] for z in y],dtype=np.int64))
        self.us=self.sec(np.array([z['usb'].get('usb_written_ns')or self.t0 for z in y],dtype=np.int64))
        self.ma=np.array([z['grip']['current_ma'] for z in y])
        self.phase=self.plan('m6_stage');self.jaw=self.plan('jaw_logits');self.arm=self.plan('arm_model')
        self.active=self.plan('pick4_active',False);self.stage=self.plan('settle_phase');self.hw=self.plan('settle_hold')
        self.sw=self.plan('settle_weights')
        self.d=self.t[-1]
        self.mode=self.plan('handoff_mode')
        self.ms=(self.t-self.cam)*1000
        self.pms=(h('predicted_ns')-h('stamp'))*1.e-6
        self.pickscore=np.array([v['plan'].get('pick4_logits',[np.nan,np.nan])for v in y])
        self.in_action=np.flatnonzero(self.active)

        self.c=self.first(self.goal==5)
        self.o=self.first(self.goal==55,self.c or 0)if self.c!=None else None
        self.pu=self.first(self.goal==30)
        self.op=self.first(self.goal==55,self.pu) if self.pu else None
        self.re=self.first(self.goal==5,self.op) if self.op else None
        self.ho=self.first(self.active)
        self.cl=self.plan('quiet_class',-1)
        self.sendage=self.sec(np.array([z['measured_at_send_ns']['joint_last_ns']for z in y]))
        self.fault=[z for z in r['events']if z['event']=='target_guard_fault']
        self.end=self.sec(r['final']['mono_ns'])
        self.motor=np.array(r['motor']['rows'],dtype=float)if r.get('motor') else None
        if self.motor is not None:self.motor[:,0]=self.sec(self.motor[:,0])
    def plan(self,key,other=None):
        return np.array([u['plan'].get(key,other)for u in self.y])
    def sec(self,t):return (t-self.t0)*1.e-9
    def first(self,q,j=0):return next((int(x)for x in np.flatnonzero(q) if x>=j),None)
    def runs(self,value):
        return [(j,round(self.t[j],3),z) for j,z in enumerate(value)if not j or value[j-1]!=z]

U={i+1:Trial(i)for i in range(len(traces))}

from collections import Counter
quiet=[1,3,4,10];payload=quiet+[13,14,15]
cn=private('can')
def rnd(x,n=2):return np.asarray(x).round(n).tolist()
def bands(x,t,a,b):
    grid=np.arange(a,b-.0005,.005)
    value=np.stack([np.interp(grid,t,col)for col in np.atleast_2d(x.T)],1)
    n=len(grid);w=np.hanning(n)
    z=value-np.column_stack((grid,np.ones(n)))@np.polyfit(grid,value,1)
    f=np.fft.rfftfreq(n,.005)
    ps=2*abs(np.fft.rfft(z*w[:,None],axis=0))**2/(n*(w**2).sum())
    return np.sqrt(ps[(f>=4)&(f<=10)].sum(0))
def dat(i,key):
    h=np.array(cn[str(i)][hex(key)],float)
    return h[:,0]/1.e6,h[:,1:]
def can(i):
    data=[dat(i,k) for k in range(0x2a5,0x2a8)]
    t=data[0][0]
    v=np.asarray([np.interp(t,t1,r)for t1,y in data for r in y.T]).T/1000.
    return t,v,fk(np.deg2rad(v))[0]

def previous_feedback():
    v=json.loads(Path('z37_feedback.out').read_bytes())
    if v.startswith('"'):v=json.loads(v)
    old=json.loads(zlib.decompress(base64.b64decode(v)))
    for j,x in enumerate(old,13):
        assert x['start']==U[j].t0 and x['stop']==U[j].r['final']['mono_ns']
        offset=x["wall_2a5_us"]
        for addr in ('0x2a5','0x2a6','0x2a7'):
            a=np.array(x['data'][addr])
            assert len(a)==len(offset)
            a[:,0]=np.array(x['wall_2a5_us'])
            cn.setdefault(str(j),{})[addr]=a
previous_feedback()

import cv2,hashlib
from functools import lru_cache
cv2.setNumThreads(1)
@lru_cache(1)
def bank(g):
    return private('cv'+str(g))
def scene(i):
    return bank(3*((i-1)//3))[(i-1)%3]
def image(i,j):
    a=scene(i);j=j%a['n'];view=a['view']
    return cv2.imdecode(np.frombuffer(base64.b64decode(view[str(j)]),np.uint8),1)
def closest(i,j):
    return min(map(int,scene(i)['view']),key=lambda k:abs(k-j))
def find_roi(src,target,rect,search):
    x,y,w,h=rect;x0,y0,x1,y1=search
    match=cv2.matchTemplate(target[y0:y1,x0:x1],src[y:y+h,x:x+w],cv2.TM_CCOEFF_NORMED)
    _,v,_,(x2,y2)=cv2.minMaxLoc(match)
    return [int(x2+x0-x),int(y2+y0-y),v]
def status(i):
    a=scene(i); v=image(i,0);w=image(i,-1)
    rects=[(290,102,40,46),(302,116,28,28),(307,87,50,60),(300,16,62,50)]
    return [find_roi(v,w,r,(225,0,412,243)) for r in rects]
def read_rim(i):
    a=scene(i);r=a['rim']
    ids=np.array([z[0] for z in r]);arr=np.asarray([z[1]for z in r])
    t=U[i].cam[ids];x=arr[:,:,0]
    z=x-np.stack([np.polyval(np.polyfit(t,y,1),t)for y in x.T],axis=1)
    y=np.median(z,axis=1)
    return dict(samples=len(t),min_contrast=float(arr[:,:,1].min()),rms_px=float(np.std(y)),ptp_px=float(np.ptp(y)),rms_band_px=float(bands(y,t,t[0],t[-1])[0]))
def gaps(i):
    a=scene(i)
    z=np.array([[v[1]if v[1]is not None else np.nan for v in l]for l in a['gap']])
    out=np.full(len(z),np.nan);m=np.isfinite(z).sum(1)>=2
    out[m]=np.nanmedian(z[m],axis=1)
    return out

def rounded(x):
    if isinstance(x,dict):return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,(tuple,np.ndarray,list)):return [rounded(v) for v in x]
    if isinstance(x,(float,np.floating)):return round(float(x),6)
    if isinstance(x,np.integer):return int(x)
    if isinstance(x,np.bool_):return bool(x)
    return x

def band_values(q,x,t,a,b):
    assert t[0]<=a and t[-1]>=b
    joints=bands(q,t,a,b)
    xyz=bands(x,t,a,b)
    return dict(total=float(np.linalg.norm(joints)),joints=joints.tolist(),x=float(xyz[0]),xyz=xyz.tolist())
def jitter(i):
    u=U[i]
    if i<15:
        t,y,g=can(i)
    else:t,y,g=u.sendage,np.degrees(u.a[:,:6]),u.x
    outputs={}
    moments=dict(approach=(.3,3.8))
    if u.pu:
        p=u.t[u.pu];h=u.t[u.c];o=u.t[u.op]
        moments.update(grasp=(p-.6,p+.4),lift=(p,p+3),reach=(p-2,p),pull=(h,h+3),drop=(o-.6,o+.4))
    for event,(a,b) in moments.items():
        if b>min(t[-1],u.t[-1]):continue
        m=(u.t>=a)&(u.t<b)
        outputs[event]=dict(span=[a,b],feedback=band_values(y,g,t,a,b),cmd=band_values(np.degrees(u.u[:,:6]),u.ux,u.t,a,b),
            sampled=band_values(np.degrees(u.a[:,:6]),u.x,u.sendage,a,b),
            raw=band_values(np.degrees(u.p[:,:6]),u.px,u.t,a,b),
            hz=m.sum()/(b-a),ms=np.percentile(u.ms[m],[50,95,100]).tolist())
    return outputs
def release_rows(u,i):
    p,o=u.pu,u.op
    tm=u.t[o]
    a=u.t[o]
    finish=next((j for j in u.ch if j>o),u.n)
    def f(pred):
        return next((int(j)for j in np.flatnonzero(pred) if o<=j<=finish),None)
    mov=f(u.w>=u.w[o]+1.5)
    wide=f(u.w>=50)
    pred=u.px[:,2]-u.fx[:,2]
    if i in quiet:
        pr=np.array([a['plan']['quiet_prob']or [1,0,0,0]for a in u.y])
        away=f(pr.argmax(1)==2)
    else:away=None
    def firstN(mask,k,lo,hi):
        return next((j for j in range(lo,hi-k+1)if all(mask[j:j+k])),None)
    up=firstN(pred>2,3,o,u.n)
    write=u.us[o]
    assert u.y[o]['pika_write_sent']
    if i<15:
        t,v,x=can(i)
    else:t,v,x=u.sendage,np.degrees(u.a[:,:6]),u.x
    pre=(t>=tm-.05)&(t<=tm+.04)
    x0=np.median(x[pre],0)
    if i==15:x0=u.x[o]
    z=x[:,2]-x0[2]
    j=firstN(z>2,5 if i<15 else 2,np.searchsorted(t,a),np.searchsorted(t,min(a+4.,u.end)))
    return (tm,write,mov,wide,away,up,None if j is None else t[j],x0,t,x,finish)

def pose_prior(u):
    # Nominal reference only, from the training-set fit. Coefficients stay private.
    cp=json.loads(Path('private40_prior.json').read_bytes())
    j=max(j for j in u.ch if j<u.pu and u.goal[j]==55)
    return np.asarray(cp['bias'])[:3]+(u.fx[j,1]-cp['mu'][0])/cp['sig'][0]*np.array(cp['beta'][0])[:3]
def offsets(i):
    u=U[i]
    tm,write,mov,wide,away,up,j,x0,t,x,finish=release_rows(u,i)
    poss=pose_prior(u)
    seen={1:(620,624),3:(548,553),4:(581,587),10:(585,589),15:(489,499)}
    v=dict(request=u.op,write=write,pick=u.pu,pick_time=u.us[u.pu],prior_dist=np.linalg.norm(poss[:2]-x0[:2]),
        z_over=x0[2]-poss[2],reference_x=x0[0],start_mm=u.w[u.op],close_interval=finish-u.op,
        first_close_after=u.us[finish]-write,delay_1_5=None if mov is None else u.g[mov]-write,
        to50=None if wide is None else u.g[wide]-write,refresh=[u.us[k]-write for k in range(u.op,finish) if u.y[k]['m5_open_event']=='refresh'],
        up_pred=up,depart_phase=away,width50=wide,actual_rise=None if j is None else j-write,
        motion_500=x[np.searchsorted(t,write+.50)]-x0,stop_s=u.end,last_width=u.w[-1])
    if i in seen:
        a,b=seen[i];cue=u.cam[b]
        ids=(t>write)&(t<=cue)
        delta=x[ids]-x0
        peak=float(np.linalg.norm(delta[:,:2],axis=1).max())
        z0=np.median(x[(t>=cue-.1)&(t<=cue),2])
        if i!=15:
            look=np.where((t>=write+.25)&(t<=cue+.05))[0]
            z0=np.median(x[look[-20:],2])
        zi=next(k for k in np.where(t>=cue)[0] if np.all(x[k:k+5,2]>z0+2))

        first=np.flatnonzero((u.t>=write)&(u.t<write+4)&((u.px[:,2]-u.fx[:,2])>2))[0]
        v.update(near=a,free=b,near_s=u.cam[a]-write,free_s=cue-write,
            rise_from_local=t[zi]-write,first_up_request=first,up_time=u.t[first]-write,
            rise_margin_ms=(j-cue)*1000,peak_xy=peak,min_z=delta[:,2].min(),max_z=delta[:,2].max(),
            remaining_push=30-u.us[max(u.ch)] if i in quiet else None,above_fifty_first=wide,open_good=True)
    else:
        v.update(open_good=False,old_peak=u.w[u.op:finish+1].max())
    return v
def p5(i):
    u=U[i]
    tau,v=dat(i,0x2a7)
    m,mot=dat(i,0x255)
    f=u.fault
    end=u.sec(f[0]['mono_ns'])if f else u.end
    idx=np.where((tau[:-1]>=0)&(tau[1:]<end))[0]
    cur=abs(mot[:,1]);active=(m>=0)&(m<end)
    k=idx[np.argmax(abs(np.diff(v[:,0])[idx]))]
    r=dict(before_fault=bool(f),max_step=abs(v[k+1,0]-v[k,0])/1000.,peak_current=cur[active].max(),max_speed=abs(mot[active,0]).max(),
        alert_s=float(np.sum(cur[active]>3500)*.01),errors=cn[str(i)]['errors'])
    if f:
        ax=f[0]['axes'][0]
        r.update(pre_command=ax['previous'],measured=ax['measured'],unsent=ax['predicted'],tracking=ax['gap'],limit=ax['tracking_limit'],
            at_ms=(tau[k+1]-end)*1000,jump_pair=v[k:k+2,0]/1000.,interval_ms=(tau[k+1]-tau[k])*1000,
            prior_goals=np.degrees(u.u[-4:,4]),motor_step=np.max(abs(np.diff(mot[active,2]))),
            duration=end,can_delay=cn[str(i)]['delay_quantiles_us'][:4])
    return r
def outline(i):
    u=U[i]; profile=u.r['profile'];p=u.r['policy']
    b=dict(role=p,start=u.r['wall'],n=u.n,t=u.end,frames_valid=all(len(r['history'])==8 and all(np.all(np.diff(q)==1)for q in r['seq'])for r in u.y),
        stop='已收到从臂 STOP' in u.r['final']['detail'],sig=[u.r[k]for k in ('sha','inputs','motor_hash')],end=u.r['final']['detail'].split('；')[0],
        changes=[[j,u.t[j],u.goal[j]]for j in u.ch],phases=dict(Counter(u.arm.tolist())),
        latency=np.percentile(u.ms,[50,95,100]),invalid=int(np.sum((u.q[:,6]<0)|(u.q[:,6]>60))),
        enter=u.ho,init_mm=u.q[0,6],p5=p5(i)if i<=12 else None)
    if i<=12:
        assert [profile['quiet']['step'],profile['duration'],profile['gripper_close_mm'],profile['field_m6']['cube_mm'],profile['gripper_open_mm'],profile['gripper_transport']]==[2100,30,5,30,55,'pika_usb17']
        b['before5']=not np.any(u.cl>=0)
        b['max_joint_step']=float(np.max(abs(np.rad2deg(np.diff(u.u[:,:6],axis=0)))))
        b['motor_outliers']=[(a[0],a[1],a[4])for a in u.motor if abs(a[4])>100000]
        b['arm_y4']=np.interp(4,u.t,u.x[:,1]);b['arm_z5']=np.interp(5,u.t,u.x[:,2])
        b['jaw_margin_range']=np.percentile((u.jaw[:,0]-u.jaw[:,1])[(u.t>3.5)&(u.t<=min(5.5,u.t[u.c]if u.c else 5.5))],[0,100])
        if u.c is not None:
            e=u.o or u.n-1
            b.update(first=u.c,first_mm=u.w[u.c],first_wait=u.t[e]-u.t[u.c],
                first_final_width=u.w[e],first_low=np.min(u.w[u.c:e+1]),precontact_xyz=u.x[u.c])
    return b

def load_stats(i):
    u=U[i]
    t=u.t
    m,v=dat(i,0x255);r,d=dat(i,0x265)
    f=u.sec(u.fault[0]['mono_ns'])if u.fault else u.end
    r0=r[d[:,5]==164]
    band=(m>=0)&(m<f)
    curr=np.abs(v[:,1])
    sec=(m>=f-1.)&(m<f)
    grip=(u.t>f-1.)&(u.t<f)
    start=grip.nonzero()[0][0]
    delta=(u.px-u.fx)[grip]
    sent=(u.ux-u.x)[grip]
    return dict(total_s=f,tick=np.median(np.diff(m)),status=[int(k)for k in np.unique(d[:,5])],
      status_a4_ms=float(1.e3*(r0[0]-f))if len(r0)else None,reported_a4=len(r0),
      stop_after_guard_ms=(u.end-f)*1000 if u.fault else None,
      seconds_high=np.sum(band&(curr>=10000))*.01,window_n=len(delta),pred_down=int((delta[:,2]<0).sum()),
      cmd_down=int((sent[:,2]<0).sum()),median_step=np.median(delta,0),sent_median=np.median(sent,0),
      real_change=u.x[-1]-u.x[start],median_ma=np.median(curr[sec]),max_ma=np.max(curr[band]),
      median_j5_delta_deg=np.median(np.rad2deg((u.u-u.a)[grip,4])),
      goal5=u.goal[-1],sent_pre=np.rad2deg(u.u[-1,4]),end_obs=np.rad2deg(u.a[-1,4]))

def observation():
    raw,held=private('obs1')
    i=1;u=U[i]
    assert raw['branch']=='raw'and held['branch']=='hold'
    assert raw['sha']==held['sha']==u.r['sha'] and raw['pixels']==held['pixels']
    assert all(np.array_equal(raw['out'][j],r['p'])for j,r in enumerate(u.y))
    assert np.array_equal(raw['out'][:625],held['out'][:625])
    seq=np.asarray(held['out'])
    o=np.asarray(raw['out'])
    parent=np.array(raw['parent'])
    verify=np.flatnonzero(np.any(np.abs(parent-o)>1e-7,axis=1))
    assert verify[0]>=u.ho
    fault=u.motor[:,1]<0
    bad=np.flatnonzero(fault)
    pre=u.motor[bad[0]-1];after=u.motor[bad[-1]+1]
    assert pre[1]==held['sub']
    assert u.q[625,6]==u.motor[bad[0],1]
    return dict(oob=[int(v) for v in bad],raw_mm=u.q[625,6],raw_current=u.ma[625],raw_position=u.motor[bad[0],2],
        last_mm=pre[1],next_mm=after[1],clamp_ms=(u.us[626]-u.us[625])*1000,real_min_width=np.min(u.w[625:638]),
        sample_interval_ms=(after[0]-pre[0])*1e3,windows=held['replace'],old=raw['changes'],held=held['changes'],
        pixels=raw['pixels'],reproduced=raw['n'],prefix=held['same_prefix'],first_difference=int(verify[0]),
        cmd625=[o[625,6],seq[625,6]],raw_phase=np.argmax(dict(raw['probs'])[625]),altered_phase=np.argmax(dict(held['probs'])[625]),
        stage5_frames=int((u.cl>=0).sum()),parent_grip=o[u.pu,6]==parent[u.pu,6],
        max_error=raw['max_diff'],initial_handoff=u.ho,
        projected_shift=np.linalg.norm(fk(o[625:626,:6])[0]-fk(seq[625:626,:6])[0]))
def front(i,reference):
    u=U[i];d=image(i,0)
    a=scene(i)
    assert a['n']==u.n
    handle=find_roi(reference,d,(720,127,84,160),(640,46,960,380))
    overhead=find_roi(reference,d,(230,78,122,78),(170,40,425,200))
    tray=find_roi(reference,d,(827,35,150,135),(640,0,1200,320))
    out=dict(handle=handle,overhead=overhead,tray=tray,sha=a['hash'],cameras=a['meta'])
    if i in payload:
        gap=gaps(i);k=u.pu
        valid=gap[k-14:k+10]
        out.update(opening_px=np.nanmedian(valid),opening_n=int(np.isfinite(valid).sum()),rim=read_rim(i))
    if i in quiet+[15]:
        end=image(i,-1)
        probes=[find_roi(d,end,r,(225,0,412,243))for r in [(290,102,40,46),(302,116,28,28),(307,87,50,60)]]
        out.update(end_panel=probes,last_travel=[u.x[u.ch[-1],1],u.x[-1,1]],last_dy=(u.px-u.fx)[-1,1])
    return out
def main():
    base=image(1,0)
    delta=np.ptp(np.stack([np.degrees(U[i].q[0,:6])for i in range(1,13)]),0)
    data={'episodes':{i:outline(i)for i in U},'start_span':delta,'observation':observation(),
        'can_coverage':cn['bounds'],'drives':{i:load_stats(i)for i in range(1,13)}}
    vis={i:front(i,base)for i in U}
    mot={i:jitter(i)for i in payload}
    place={i:offsets(i)for i in payload}
    print(json.dumps(rounded(dict(data=data,visual=vis,jitter=mot,release=place)),allow_nan=False,ensure_ascii=False))

def spectrum(x,t,a,b,low,high):
    grid=np.arange(a,b-.0005,.005)
    value=np.stack([np.interp(grid,t,col)for col in np.atleast_2d(x.T)],1)
    n=len(grid);w=np.hanning(n)
    z=value-np.column_stack((grid,np.ones(n)))@np.polyfit(grid,value,1)
    f=np.fft.rfftfreq(n,.005)
    ps=2*abs(np.fft.rfft(z*w[:,None],axis=0))**2/(n*(w**2).sum())
    return np.sqrt(ps[(f>=low)&(f<=high)].sum(0))
def check_align():
    result={}
    for i in range(1,13):
        u=U[i]
        v=u.sendage
        m=[]
        for iz,key in enumerate((0x2a5,0x2a6,0x2a7)):
            t,q=dat(i,key)
            level=np.rad2deg(u.a[:,iz*2:iz*2+2])
            k=np.searchsorted(t,v+.000050)-1
            err=np.max(abs(level-q[k,:2]/1000.),1)
            m.append([int((err>.00001).sum()),float(np.max(err)),float(np.max(abs(t[k]-v))*1.e3)])
        result[i]=dict(matches_by_pair=m,skew_ms=np.percentile(np.abs([r['skew'] for r in u.y])*1.e-6,[50,95,100]).tolist(),last_mm=u.w[-1],cmd_count=cn[str(i)]['counts']['0x157'])
    return result

def confirm():
    # Each guard value here is a retrospective measurement only.
    out=check_align()
    for i in range(1,15):
        u=U[i]
        t,y,g=can(i)
        b=out.setdefault(i,{})
        t0=u.t
        e=u.sec(u.fault[0]['mono_ns'])if u.fault else u.end
        b['predictor_enter_s']=t0[u.ho]if u.ho else None
        b['pregrasp_jitter']=jitter(i)['approach']['feedback']['total']
        b['approach_hz']=jitter(i)['approach']['hz']
        b['median_approach_age_ms']=float(np.median(u.ms[(t0>=.3)&(t0<3.8)]))
        b['early_z']=np.interp([3.,4.,4.5,5.],t,g[:,2])
        if i<13:
            m,w=dat(i,0x255)
            band=np.where((m>=0)&(m<e)&(np.abs(w[:,1])>=10000))[0]
            segs=np.split(band,np.where(np.diff(band)>1)[0]+1)
            b['highest_load_intervals']=[[float(m[seg[0]]),float(m[seg[-1]]),len(seg)]for seg in segs if len(seg)]
            b['sustained_high_s']=max([m[seg[-1]]-m[seg[0]] for seg in segs if len(seg)]or [0])
            b['first5_cmd_mm']=u.goal[0]
        if i not in [1,3,4,10,13,14]:continue
        z={}
        for tag,t1,t2 in [('handle',.3,3.8),('grasp',u.t[u.pu]-.6,u.t[u.pu]+.4),('carry',u.t[u.pu],u.t[u.pu]+3),('place',u.t[u.op]-.6,u.t[u.op]+.4)]:
            z[tag]=[np.linalg.norm(spectrum(y,t,t1,t2,f1,f2))for f1,f2 in [(3,8),(4,10),(6,12)]]
        b['spectrum']=z
        if i in quiet:
            cue={1:624,3:553,4:587,10:589}[i]
            b['open_event_skew_ms']=abs(u.y[cue]['skew'])*1e-6
            b['local_margin_ms']=1000*(offsets(i)['rise_from_local']-offsets(i)['free_s'])
            b['final_release_requests_s']=u.us[u.ch]-u.us[u.op]
    return rounded(out)

if __name__=='__main__':
    if '--cross' in sys.argv:print(json.dumps(confirm(),allow_nan=False))
    else:main()
