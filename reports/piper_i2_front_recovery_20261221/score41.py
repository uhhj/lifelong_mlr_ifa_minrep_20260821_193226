"""Evaluate held-out I2 openings and correction coverage. All synthetic labels are offline only."""
from proposal41 import *
from exit41 import source,provision
from paired41 import normalset,restored
from motion41 import extra
from track41 import track
from seal41 import manifest
def arrival(y,r,i,m,idx):
    events=[]
    for e in range(8):
        z=np.flatnonzero((i==e)&m&(y>0))
        if not len(z):events.append(None);continue
        j=z[0]
        events.append(dict(row=int(r[j]),remaining=float(idx[j])))
    n=sum(e is not None for e in events)
    return dict(n=n,events=events,mae=np.mean([abs(e['row'])for e in events if e]),remaining_max=max(e['remaining']for e in events if e))
@torch.inference_mode()
def gain(sp,nets):
    a=source(sp)
    x=torch.tensor(a['features']).float()
    y=torch.tensor(a['progress']).float()
    orig=cal1()(x,y,x[:,22].contiguous())[:,0].numpy()
    v=data('visual_'+sp)['pt']
    z=strengthen(nets['calibration'],x,y,v).numpy()
    mask=(a['close']>1)&a['mask']&(a['rel']<20)
    rows={}
    for w in (0.,.5,1.,1.25,1.5,1.75,2.,2.5):
        trial=arrival(orig+w*z,a['rel'],a['ep'],mask,a['proxy'][:,4]-a['progress'])
        rows[str(w)]=trial if w in (0.,1.5) else {k:v for k,v in trial.items() if k!='events'}
    # Additional natural-pull/empty-pull stress under the same held-out fold.
    xx,yy,wt,ids,groups,a=provision(sp,4781 if sp=='test'else 4823)
    r=nets['calibration'](xx).argmax(1).numpy()
    return rows,{str(k):dict(n=int(np.sum(groups==k)),proposed=int(r[groups==k].sum()))for k in range(1,5)}
@torch.inference_mode()
def performance(sp):
    if sp=='test':
        m=manifest();saved=get('selection')
        assert all(saved[k]==v for k,v in m.items())
    a,v,x=first(sp)
    w=best();nets=heads(w)
    sx=shift(x[a['j0']],data('origin')['beta'])[a['e']]
    z=nets['recovery'](torch.tensor(available(x,sx))).argmax(1).numpy()
    m=a['mask']&(a['c']<=0)
    c=np.array([np.flatnonzero((a['e']==i)&(a['code']==0)&a['mask'])[0] for i in range(8)])
    near,offset=normalset(sp)
    real=restored(sp,4701 if sp=='val'else 4702,500)
    ex,ey=extra(sp,4511 if sp=='val' else 4512,500)
    servo_delta=nets['arm'](ex)[:,2:]
    err=(servo_delta-ey).abs().mean().item()
    # Geometric cross-check of reprojected motion on image pairs, held out from the local fit.
    A=data('projection')['A']
    j=np.arange(3,len(x));k=j-3
    mask=(a['j'][j]-a['j'][k]==3)&(a['e'][j]==a['e'][k])&m[j]&(a['c'][j]>=-28)&m[k]&(v[j,4]>.65)&(v[k,4]>.65)
    jj=j[mask];kk=k[mask]
    dx=(x[jj,:6]-x[kk,:6])@A;ds=v[jj,:3]-v[kk,:3]
    sign=((dx*ds).sum(1)>0)
    residual=np.linalg.norm(dx-ds,axis=1)
    # Synthetic missed grips and successful approaches are different checks.
    if sp=='val':ctx=data('ctx_val')
    else:
        tmp=fit_data(sp,4133)
        put('front_test',**tmp)
        ctx=compose(sp,4369)
    impact=nets['recovery'](torch.tensor(ctx['x'])).argmax(1).numpy()
    nz=ctx['y']==1
    holds=ctx['y']==0
    b,stress=gain(sp,nets)
    return dict(episodes=len(c),valid=int(a['mask'].sum()),windows=len(x),
        first_close_kept=int((z[c]==0).sum()),close_margin=a['c'][c],
        preclose_n=int(m.sum()),preclose_changed=int(z[m].sum()),near_n=len(near),
        near_changed=int(nets['recovery'](near).argmax(1).sum()),
        aligned_displaced_n=len(offset),aligned_displaced_keep=int((nets['recovery'](offset).argmax(1)==0).sum()),
        augmented_healthy=len(real),augmented_keep=int((nets['recovery'](real).argmax(1)==0).sum()),
        correction_recall=float(impact[nz].mean()),correction_count=int(nz.sum()),disturbance=float(impact[holds].mean()),normal_count=int(holds.sum()),
        direction_n=len(jj),direction_ok=int(sign.sum()),projection_med=np.median(residual),projection_p90=np.percentile(residual,90),
        synthetic_mae=err,release=b,aux_stress=stress)
if __name__=='__main__':
    torch.set_num_threads(2)
    for sp in sys.argv[1:]:
        y=performance(sp)
        save('eval_'+sp,y)
        emit(sp,{k:v for k,v in y.items() if k not in ('release','aux_stress')})
        emit(sp,y['release']['1.5'])
    emit('COMPLETE')
