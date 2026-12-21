"""Paired replay of each command. No bus/device is constructed. All physical results are recorded only."""
from multi4 import *
from field_cache import path,lines
from i1_native_can import bounded_i1_target
from i2_m6_motion import coordinated,split_goal
from i2_m5_motion import blend_target
from bus import TargetGuardFault
from runner import pika_binary_goal
MM=np.asarray([5.,30.,55.])
SPANS={0:(391,431,461),2:(357,399,455),4:(577,610,674),5:(280,347,360)}
GRID=np.array([[x,y] for x in np.arange(-10,11,2)for y in np.arange(-10,11,2) if x*x+y*y<=100])
def numerical(req,obs,prev,dt,q):
    val=bounded_i1_target(req,obs,prev,dt,b3_tracking=True,arm_only=True)
    return coordinated(prev,blend_target(req,prev,val,0.),q,req,0.)
def arm_projection(b,d,out,recursive=False):
    prev=None;prev_jaw=None;projected=[];err=None
    for j,(axes,code) in enumerate(zip(out['axes'],out['code'])):
        obs=b['meas'][j].tolist();req=axes.tolist()+[float(MM[code])];q=b['q'][j].tolist()
        if prev is None or not recursive:prev=b['previous'][j].tolist()
        try:
            y=numerical(req,obs,prev,float(b['dt'][j]),q)
        except TargetGuardFault as e:
            err=dict(index=j,details=[[v['axis'],round(v['gap'],4),v['tracking_limit']]for v in e.violations])
            if not recursive:raise
            break
        code4=4 if d['active'][j]and code==1 else int(d['route'][j])
        goal=split_goal(pika_binary_goal(profile,req[6],obs[6]),prev_jaw,code4,30.)
        assert goal==req[6],(j,code4,goal,req[6])
        prev=y+[goal];prev_jaw=goal
        projected.append(prev)
    return np.array(projected),err
def physical(b,p):
    obs=pose(array(b['q'])[:,:6]);return pose(p[:,:6])-obs
def stat(k,f,q,goal,dynamic=None):
    a=q[k,:2];z=f[k,:2]
    def gain(g):return radius(a-g)-radius(z-g)
    inc=gain(goal);r=measure(inc)
    v=f[k]-q[k]
    pert=np.array([np.sum(gain(goal+u)>0)for u in GRID])
    r.update(down=int(sum(v[:,2]<0)),dz=round(float(v[:,2].mean()),4),dx=round(float(v[:,0].mean()),4),dy=round(float(v[:,1].mean()),4),
       distance=round(float(radius(v[:,:3]).mean()),4),range=[int(np.min(pert)),int(np.max(pert))],positive_x=int(sum(v[:,0]>0)))
    if dynamic is not None:r['moving']=int(sum(gain(dynamic[k])>0))
    return r
def collect_model(d,b,out):
    y,err=arm_projection(b,d,out);assert err is None
    walk,err2=arm_projection(b,d,out,True)
    return {'raw':pose(out['axes']),'step':pose(y[:,:6])},dict(
        projected=len(y),recursive=len(walk),fault=err2,events=switches(out['code']),
        axes=digest(out['axes']),jaw=digest(out['code']),projection=digest(y)),y
def stage_stat(b,d,out):
    sel=d['active'];idx=np.flatnonzero(sel);w=MM[out['code']]
    if not len(idx):return {}
    y=physical(b,out['axes'])
    meas=array(b['meas'])
    first=idx[0]
    opened=idx[meas[idx,6]>=50];slow=idx[idx<opened[0]]if len(opened) else idx
    rz=out['axes'][idx]-d['q'][idx]
    x=d['x']
    prob=out['probs'][idx,1]
    return dict(begin=int(first),n=len(idx),end=int(idx[-1]),
        early=int(len(slow)),early_s=round(float(b['seconds'][slow[-1]]-b['seconds'][first]),5)if len(slow)else 0.,
        early_mm=np.mean(y[slow,:3],0).round(3)if len(slow)else None,
        opening_proposal=y[first,:3].round(3),max_abs_deg=round(float(np.rad2deg(np.max(abs(rz)))),5),
        peak_jaw=round(float(prob.max()),6),peak_row=int(idx[prob.argmax()]),
        next_widths=np.unique(w[idx]).tolist())
def trial(i,d,b,m):
    take=infer(m,d)
    base=dict(axes=d['base'],code=d['goal'],probs=np.zeros((len(d['goal']),3)))
    before=np.flatnonzero(d['active'])
    n=len(d['q']);prefix=before[0]if len(before)else n
    assert np.array_equal(take['axes'][:prefix],base['axes'][:prefix])and np.array_equal(take['code'][:prefix],base['code'][:prefix])
    u,old,osent=collect_model(d,b,base)
    v,new,nsent=collect_model(d,b,take)
    original=array(b['recorded'])
    assert np.array_equal(osent[:prefix],nsent[:prefix])
    if i<5:assert np.max(abs(original-osent))<1.e-10
    res=dict(trial=i+1,n=n,previous=old,fourth=new,prefix=int(prefix),same_prefix=True,active=stage_stat(b,d,take),
          matched_recording=i<5,span={},intervention=i==1,feedback_end=i==3)
    x=d['x'];q=pose(array(b['q'])[:,:6])
    if i in SPANS:
        start,low,near=SPANS[i]
        goal=x[0,12:14].astype(float)
        if i==5:
            logrows=[z for z in lines(path(i))if z.get('sent')]
            actual=pose(array(b['meas'])[:,:6])
            goal=actual[360,:2]
            orig=dict(raw=pose(np.asarray([z['p']for z in logrows])[:,:6]),step=pose(original[:,:6]))
            res['observed_m7']=[[int(j),int(original[j,6])]for j in [0,*changes(original[:,6])]]
        opts={'previous':u,'fourth':v}
        if i==5:opts['m7']=orig
        res['section']=[start,low,near]
        res['goal_type']='measured_m7_close'if i==5 else 'top_at_start'
        for label,keys in [('approach',np.arange(start,low)),('low',np.arange(low,min(low+20,near+1))),('until_peak',np.arange(low,near+1))]:
            res['span'][label]={key:{target:stat(keys,f,q,goal,x[:,14:16])for target,f in ds.items()}for key,ds in opts.items()}
        res['vote']=dict(index=near,xy_wrist=x[near,17:19].round(2),score=round(float(take['probs'][near,1]),7),
              estimated_gap=round(float(np.linalg.norm(q[near,:2]-goal)),3),old_mm=MM[base['code'][near]],new_mm=MM[take['code'][near]])
    if i==2:
        forced=infer(m,d,455)
        start=455;rel=np.flatnonzero((forced['code']==2)&(np.arange(n)>start))
        assert len(rel)
        stop=rel[0]
        assert (base['code'][start:]==1).all()
        turn=pose(forced['axes'])
        k=np.arange(stop,min(stop+20,n))
        f1=stat(k,turn,q,x[0,12:14],x[:,14:16])
        zz=arm_projection(b,d,forced)[0]
        res['empty_probe']=dict(forced=start,open=int(stop),prior_held=int(n-start-1),
            nominal_s=round(float(b['seconds'][stop]-b['seconds'][start]),5),
            width_image=round(float(x[stop,42]),4),width_send=round(float(b['meas'][stop,6]),4),
            next_20=f1,projected=stat(k,pose(zz[:,:6]),q,x[0,12:14]),later_close=int(sum(forced['code'][stop:]==1)),remaining=int(n-stop),
            decisions=switches(forced['code']),next_delay=float(d['time'][stop]-d['time'][start]))
    if i==5:
        t0,t1=np.flatnonzero(take['code']==1)[[0,-1]]
        s0,s1=np.flatnonzero(original[:,6]==30.)[[0,-1]]
        res['m7_actions']=dict(closed=[int(t0),int(t1)+1],original=[int(s0),int(s1)+1],
            hold=sum(take['code'][t0:t1+1]==1),close_lag=round(float(b['seconds'][t0]-b['seconds'][s0]),4),
            release_lag=round(float(b['seconds'][t1+1]-b['seconds'][s1+1]),4),
            loaded_release=int(np.sum(take['code'][t0:s1+1]==2)),reclose=int(np.sum(take['code'][t1+1:]==1)),
            motion={})
        for label,k in [('settle',np.arange(365,375)),('lift',np.arange(375,401)),('carry',np.arange(401,474))]:
            res['m7_actions']['motion'][label]={}
            for method,ds in opts.items():
                delta=ds['raw'][k,:3]-q[k,:3];step=ds['step'][k,:3]-q[k,:3]
                res['m7_actions']['motion'][label][method]=dict(n=len(k),rise=int(sum(delta[:,2]>0)),step_rise=int(sum(step[:,2]>0)),
                     mean_z=float(delta[:,2].mean()),norm=float(radius(delta).mean()),lateral=float(radius(delta[:,:2]).mean()))
        x2=x.copy();x2[340:405,35:43]=55.
        res['m7_actions']['fixed55_newhead_only']=switches(infer(m,dict(d,x=x2))['code'])
    return res,take,nsent
def collect():
    seed(44,False);m=final_model();summary=[]
    for i,d,b in samples():
        report,r,sent=trial(i,d,b,m)
        for k in ('previous','fourth'):log(i+1,k,report[k]['events'],report[k]['fault'])
        summary.append(report)
        pack('fourth_'+str(i),{k:torch.from_numpy(z)for k,z in dict(r,sent=sent).items()})
    assert sum(r['n']for r in summary)==4074
    save('paired4',dict(name=readj('locked_evidence')['selected'],records=summary))
    log('PASS paired')
if __name__=='__main__':collect()
