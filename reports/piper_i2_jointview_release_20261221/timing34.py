"""Compare camera-relative extension, inferred goals, serial-write times and measured response."""
from metrics34 import *
gapdb=private('gap')
def getgap(i):
 r=Trial(i)
 data=np.full((r.n,3),np.nan)
 for j,row in gapdb[i]['samples']:
    data[j]=[w[1] if w[1] else np.nan for w in row]
 return data

def smooth(i):
    r=Trial(i)
    cells=getgap(i);z=np.full(r.n,np.nan)
    k=np.flatnonzero((cells>0).sum(1)>=2)
    z[k]=np.nanmedian(cells[k],axis=1)
    def med(y):return np.nanmedian(y) if np.isfinite(y).sum()>=3 else np.nan
    return z,np.array([med(z[max(0,j-5):j+1]) for j in range(len(z))])
def arrival(i,stop):
    # Retrospective relative reference only, not a policy or physical stop.
    r=Trial(i);raw,w=smooth(i)
    val=w[stop];out={}
    for pct in (85,90,95):
        limit=.01*pct*val
        j=next(a for a in range(6,stop+1) if w[a]>=limit and np.isfinite(raw[a]) and (raw[a-5:a+1]>=limit-1).sum()>=3)
        until=r.us[stop] if i!=2 else r.sec(r.r['final']['mono_ns'])
        out[str(pct)]=dict(index=j,seconds=round(float(r.cam[j]),4),remaining=round(float(until-r.cam[j]),4))
    return dict(end_px=round(float(val),3),arrivals=out,scene_digest=gapdb[i]['hash'])
def response(i,j,k):
    r=Trial(i)
    assert (r.goal[j],r.goal[k])==(5,55)
    assert r.us[j] and r.us[k]
    assert r.us[k]>r.us[j] and np.all(r.goal[j:k]==5)
    ans=dict(episode=i+1,close=round(float(r.us[j]),5),release=round(float(r.us[k]),5),held=round(float(r.us[k]-r.us[j]),5),
        at_open_mm=round(float(r.w[k]),4),at_open_ma=float(np.median(r.ma[k-20:k])),
        processing_to_usb_ms=round(float((r.us[k]-r.t[k])*1.e3),4),
        effector_y_mm=round(float(r.x[k,1]),3),nominal_pull=round(float(r.x[j:k,1].max()-r.x[k,1]),3))
    for name,value in [('plus_one',r.w[k]+1),('above_15',15),('above_20',20),('above_50',50)]:
        n=r.first(r.w>=value,k)
        ans[name]=None if n is None else dict(index=n,s=round(float(r.g[n]),5),lag=round(float(r.g[n]-r.us[k]),5))
    return ans
def sample(i):
    r=Trial(i);y=r.y
    assert all(v['sent'][6]==v['usb']['intent_mm']for v in y)
    if i<3:assert all(v['p'][6]==v['sent'][6]for v in y)
    else:assert all(v['p'][6]==v['sent'][6]or (v['p'][6]==5 and v['sent'][6]==30)for v in y)
    assert all((np.diff(v['seq'],axis=1)==1).all() for v in y)
    entry=dict(id=i+1,time=r.month,n=r.n,elapsed=round(r.sec(r.r['final']['mono_ns']),4),
        profile=r.r['policy'],source=r.r['sha'],inputs=r.r['inputs'],motor_hash=r.r['motor_hash'],
        commanded=[[int(j),round(float(r.t[j]),4),int(r.goal[j])] for j in [0,*r.ch]],
        writes=[[int(j),round(float(r.us[j]),5),int(r.goal[j])] for j,v in enumerate(y)if v['pika_write_sent']],
        pick4=int(np.sum(r.active)),stop_ack='已收到从臂 STOP 反馈'in r.r['final']['detail'],end_mm=round(float(r.w[-1]),3))
    if i==0:
        ev=r.r['events'][0];a=np.asarray(r.r['motor']['rows']);ix=r.sec(a[:,0])>=r.us[0]
        assert len(r.r['events'])==1 and ev['width_mm']>100
        db=images()
        pixels=[]
        for j in [0,16,30,42]:
            g=get(db,0,j)[:,640:]
            vals=[]
            for pos in [388,400,420]:
                black=g[pos:pos+3].mean((0,2))<54
                vals.append(int(np.flatnonzero(black[360:])[0]+360-np.flatnonzero(black[:345])[-1]-1))
            pixels.append([j,int(np.median(vals))])
        entry['feedback']=dict(last_image=round(ev['gripper_at_image']['width_mm'],3),out_of_range=round(ev['width_mm'],3),
            width0=round(float(r.w[0]),3),position_rad=[float(a[ix,2][0]),float(a[ix,2][-1])],wrist_gap_px=pixels)
    if i in (1,2,3):
        stop={1:560,2:898,3:210}[i]
        v=arrival(i,stop);entry.update(v)
        x0=v['arrivals']['90']['index']
        if i in (1,2):
            late=slice(x0,stop+(i==2))
            delay=(r.t-r.cam)[late]*1e3
            nearest=r.jaw[late]
            margin=nearest[:,2]-nearest[:,:2].max(1)
            n=len(r.t[late])
            assert np.all(nearest.argmax(1)==1) and np.all(r.goal[late]==5)
            assert np.all(r.arm[late]=='settle_held') and not r.active[late].any()
            assert np.allclose(r.p[late,:6],r.u[late,:6],rtol=0,atol=1e-12)
            entry['plateau']=dict(n=n,hold_choices=int((nearest.argmax(1)==1).sum()),
               gap_margin_max=round(float(margin.max()),5),gap_margin_med=round(float(np.median(margin)),5),
               median_ma=int(np.median(r.ma[late])),latency_ms=np.percentile(delay,[50,95,100]).round(3).tolist(),
               max_interval_ms=round(float(1e3*np.max(np.diff(r.t[late]))),3),
               min_sustain=round(float(r.sw[late,2].min()),6),cue_max=float(r.hw[late].max()),
               dy_med=round(float(np.median(r.ux[late,1]-r.x[late,1])),4),
               delta_y=round(float(r.x[x0,1]-r.x[stop,1]),3))
    if i==1:
        k=r.first(r.active)
        assert k==561 and r.us[600]>r.us[560]>0
        entry.update(edge=r.jaw[560].round(5).tolist(),handoff=round(float(r.t[k]),5),
                 refresh_lag=round(float(r.us[600]-r.us[560]),4),width_at_refresh=round(float(r.w[600]),2),
                 first_after_open=int(np.sum((r.w[k:624]<50))),
                 mm_at_end=round(float(r.w[-1]),3),lift_mm=round(float(r.x[788:,2].max()-r.x[788,2]),2),
                 after_final_s=round(float(30-r.us[788]),3),elapsed_to_open=round(float(r.g[624]-r.cam[300]),4))
    if i==2:
        z=int(np.where(np.any(r.a[:,:6]!=r.a[-1,:6],1))[0][-1]+1)
        assert z==437
        entry.update(fixed=dict(index=z,duration=round(float(r.t[-1]-r.t[z]),4),first=round(float(r.t[z]),4),
          feedback_count=len(set(v['measured_at_send_ns']['joint_last_ns']for v in y[z:])),
          median_width=round(float(np.median(r.w[z:])),4),median_ma=int(np.median(r.ma[z:])),
          arm_span=np.ptp(r.x[z:],axis=0).round(4).tolist(),dy_med=round(float(np.median(r.ux[z:,1]-r.x[z:,1])),4)))
    return entry
def analyze():
    obs=[sample(i)for i in range(4)]
    transfer=[response(i,j,k)for i,j,k in [(1,140,560),(3,126,210),(4,143,298),(5,126,324),(6,122,272),(8,174,482)]]
    return dict(observations=obs,loaded=transfer,early_retry=response(2,135,189))
if __name__=='__main__':print(json.dumps(analyze(),allow_nan=False))
