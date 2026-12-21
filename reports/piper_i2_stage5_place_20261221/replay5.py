"""Archived-input paired predictions. All new target streams below are offline only.
Raw predictions, chronological dispatch emulation and independent one-step tests are different products."""
from transport5 import *
def arcs(b,q):
    t=b['t'];grasp=anchors(b)[1]
    z=pose(q[:,:6]);a=[]
    for name,(lo,hi) in dict(transition=(t[np.flatnonzero(b['jointview'])[0]],t[grasp]),
          grasp=(t[grasp]-.60,t[grasp]+.40),rise=(t[grasp],t[grasp]+1.3),
          payload=(t[grasp],t[grasp]+3.)).items():
        if hi>t[len(q)-1]:continue
        p=energy(t[:len(q)],np.c_[z[:,:3],np.rad2deg(q[:,:6])],lo,hi)
        a.append((name,dict(x=p[0],xyz=np.linalg.norm(p[:3]),joints=p[3:],total_deg=np.linalg.norm(p[3:]))))
    return dict(a)
def displacement(d,aim):
    along=(aim[:,:2]*d[:,:2]).sum(1)/(np.linalg.norm(aim[:,:2],axis=1)+1.e-10)
    return dict(n=len(d),toward=int(sum(along>0)),away=int(sum(along<0)),proj=np.mean(along),
           xyz=np.mean(d[:,:3],axis=0),down=int(sum(d[:,2]<0)),rms=np.sqrt(np.mean((d[:,:3]**2).sum(1))),
           lateral=int(sum(d[:,0]<0)),press=int(sum(d[:,2]<-2)),lift=int(sum(d[:,2]>2)))
def band(b,v,x,sl,previous=False):
    pos=pose(b['q'][sl,:6])
    start=pose(b['sent'][sl-1,:6])if previous else pos
    return displacement(pose(v[sl,:6])-start,x['goal'][sl]-pos)
def predictions(i,b,v,x,window):
    act=np.array(v[:,6])
    a0,a1=window
    t=b['t'];p=x['pick']
    opens=np.flatnonzero((np.arange(len(t))>p)&(act==55))
    first=int(opens[0])if len(opens)else None
    bumps=[];last=None
    for j in range(p,len(act)):
        if act[j]!=last:
            bumps.append([int(j),t[j],int(act[j])]);last=act[j]
    item=dict(open=first,events=bumps,requested55=int(sum(act[a0:a1]==55)),
         hold30=int(sum(act[a0:a1]==30)),push5=int(sum(act[a0:a1]==5)),end=act[-1])
    if first!=None:
        z=np.flatnonzero((np.arange(len(t))>=first)&(b['q'][:,6]>=50))
        stop=int(z[0]) if len(z)else len(t)
        h=np.arange(first,stop)
        item.update(xyz_when=pose(b['q'][[first],:6])[0,:3],before_open_s=t[first]-t[a0],width=b['q'][first,6],
             premature_end=int(np.sum(act[h]!=55)),duration_wait=t[min(stop,len(t)-1)]-t[first])
        if len(h):
            item['wait']=band(b,v,x,h)
        if stop<len(t):
            h=np.arange(stop,min(stop+15,len(t)))
            item.update(after=band(b,v,x,h),clear=stop,prior_to_clear=int(np.sum((act[:stop]==5)&(np.arange(stop)>p))),
             remain55=(np.flatnonzero((act!=55)&(np.arange(len(t))>first))[0]-first)if np.any(act[first:]!=55)else len(t)-first)
    return item
def old_decisions(i,b):
    from i2_m6_motion import coordinated
    from i2_m5_motion import blend_target
    rec,_=sent_rows(i)
    u=one_steps(b,b['live'])
    prev=b['initial']
    for j,w in enumerate(rec):
        a=w['i1_plan']['m5_weight']
        y=blend_target(w['p'],prev.tolist(),u[j,:6].tolist(),a)
        u[j,:6]=coordinated(prev.tolist(),y,w['q'],w['p'],a)
        u[j,6]=split_goal(55 if w['p'][6]>=50 else 5,prev[6]if j else None,w['i1_plan']['m6_stage'],30)
        prev=b['sent'][j]
    return u
def compare(i,net,adapter=None,prefix='counter'):
    b=cached(i);x=field_data(b);stability=get('stability')['design'];a=get('transport')['cases'][i]
    u,v=a['at'],a['end'];pr=np.arange(u,v)
    z=composed(b,x,net,stability)if adapter is None else adapter[0](b,x,net)
    p=z['smoothed'];fresh,ms=follow(algorithm(net)if adapter is None else adapter[1](),b)
    first=int(np.flatnonzero(b['jointview'])[0]);pick=x['pick']
    assert np.array_equal(p[:first],b['p'][:first])
    assert np.array_equal(z['unsmoothed'][:pick+1],b['p'][:pick+1])
    assert np.array_equal(p[:pick+1,6],b['p'][:pick+1,6])
    assert set(p[:,6])<={5,30,55}
    assert np.isfinite(p).all()
    native=cumulative(b,b['p'])[0]
    if i<2:assert np.max(abs(native-b['sent']))<2.e-6
    raw=z['unsmoothed'];y,fault=cumulative(b,p)
    y0,fail0=cumulative(b,raw)
    one={k:one_steps(b,h)for k,h in dict(parent=b['p'],new=p).items()}
    independent=old_decisions(i,b)
    err=abs(independent-b['sent']);emit('archive agreement',i,np.max(err),np.unravel_index(err.argmax(),err.shape));assert np.max(err)<.000001
    old=b['p'];s={}
    for name,ix in [('first',np.arange(u,u+1)),('requested',pr),('after',np.arange(v,min(v+30,len(p)))),
        ('last_approach',np.arange(u-18,u)),('window',np.arange(u-18,min(u+30,len(p))))]:
        s[name]={k:band(b,w,x,ix)for k,w in dict(archive=b['live'],parent=old,candidate=raw,final=p).items()}
        s[name].update({k+'_oneshot':band(b,w,x,ix,True)for k,w in one.items()})
    history={k:arcs(b,w)for k,w in dict(measured=b['meas'],actual=b['sent'],parent=native,
         raw=raw,filtered=p,emulated=y,emulated_no_filter=y0).items()}
    jawcheck=jaw(b,i,p,x)
    a1=pose(b['q'][:,:6])
    out1=dict(id=i,source=get('record'+str(i))['inputs'],n=len(p),actual=[u,v],hand=x['hand'],grasp=pick,begin=first,
         to_target=x['goal'][0,:3],observed=a1[u,:3],minimum_recorded_xy=np.min(np.linalg.norm(a1[pick:,:2]-x['goal'][pick:,:2],axis=1)),
         error_when=np.linalg.norm(a1[u,:2]-x['goal'][0,:2]),step_hist=dict(identical_before=True,same_grip_to_pick=True,
             jaws_equal=bool(np.array_equal(p[:,6],fresh[:,6])),stream=abs(fresh-p).max(),post_ms=np.percentile(ms[pick+1:],[50,95,99,100])),
         single_error=np.max(abs(independent-b['sent'])),native=fault,native_no_filter=fail0,actions=s,oscillation=history,
         changes={k:predictions(i,b,r,x,(u,v))for k,r in [('archive',np.c_[b['live'][:,:6],b['sent'][:,6]]),('parent',old),('proposed',p)]},jaw=jawcheck,
         closure_error=np.linalg.norm(pose(y[[pick],:6])[0,:3]-pose(native[[pick],:6])[0,:3]),
         candidate_sha=digest(p),old_sha=digest(old),first_joint_step=np.abs(np.rad2deg(np.diff(p[:,:6],axis=0))).max())
    fp=D/f'{prefix}{i}.npz'
    np.savez(fp,final=p,candidate=raw,head=z['delta'],probs=z['probs'],indices=z['ix'],one_effect=one['new'],chrono=y)
    emit(i,round(out1['minimum_recorded_xy'],2),out1['changes']['proposed']['events'],fault,round(abs(fresh-p).max(),7),
        jawcheck['mismatched'],out1['actions']['requested']['final']['toward'])
    return out1
def main():
    init()
    assert state()['config']==get('audit')['config']
    n=restore()
    result=[compare(i,n)for i in range(3)]
    out('replay',dict(choice=sha(D/'choice.json'),records=result))
    emit('DONE')
if __name__=='__main__':main()
