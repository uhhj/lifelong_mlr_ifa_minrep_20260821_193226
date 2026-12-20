"""Paired comparison on the same observations. No trajectories are run on a robot."""
from exact_fields import field,project
from compare_val import selected
from phase_run import *
from bus import TargetGuardFault
def candidate(b,model):
    geo=measure(arr(b['x']),bands(arr(b['wrist'])))
    z=chrono(model,b,geo)
    st=arr(b['steady']);su=arr(b['sustain'])
    old=moves(b);new=moves(b,z)
    co=arr(b['code']);cn=arr(z['code'])
    opened=np.flatnonzero(co==0)[0]
    assert np.array_equal(co[:opened+1],cn[:opened+1])
    assert np.array_equal(old[:opened],new[:opened])
    assert int(z['active'].sum())==len(co)-opened
    w=arr(z['prob'])[:,ORIGINAL]
    blend=np.where(arr(z['active'])[:,None],st+(su-st)*w[:,None],st)
    return z,dict(immediate=(old,co),blend=(blend,co),contact=(new,cn))
def project_all(b,p,mm,loop):
    m=arr(b['meas']);last=arr(b['previous']);o=arr(b['q']);dt=arr(b['dt'])
    y=[];failed=[]
    prior=last[0].tolist()
    for i,x in enumerate(p):
        prev=prior if loop else last[i].tolist()
        try:
            u=project(x.tolist()+[float(mm[i])],m[i].tolist(),prev,float(dt[i]),o[i].tolist())
        except (TargetGuardFault,ValueError) as e:
            if not failed:log('projection ended',i,loop,str(e)[:160])
            failed.append(i)
            if loop:
                y.extend([[np.nan]*6 for _ in range(len(p)-i)])
                break
            y.append([np.nan]*6)
            continue
        y.append(u[:6]);prior=list(u[:6])+[float(mm[i])]
    return np.asarray(y,dtype=float),failed
def positioned(x):
    valid=np.isfinite(x).all(axis=1)
    result=np.full((len(x),3),np.nan)
    if valid.any():result[valid]=pos(x[valid])
    return result
def stats(u):
    n=len(u);u=u[np.isfinite(u).all(1)]
    if len(u)==0:return dict(n=0,source=n)
    x,y,z=u.T
    return dict(n=len(u),source=n,mean=u.mean(0).round(5),p90=np.percentile(abs(u),90,axis=0).round(5),
        ab=abs(u).mean(0).round(5),extreme=abs(u).max(0).round(5),
        inward=int(sum(y>2)),out=int(sum(y< -2)),forward=int(sum(y>0)),side=int(sum(abs(x)>2)),
        up=int(sum(z>2)),down=int(sum(z< -2)))
def first(x,start,stop):
    j=np.flatnonzero(x[start:stop])
    return int(j[0]+start)if len(j)else None
def regions(i,b):
    co=arr(b['code']);gap=arr(b['q'][:,6]);n=len(co)
    c=first(co==0,0,n)
    touch=first(gap<16,c,n)
    lost=first(gap<6,c,n)if i!=4 else None
    end=lost if i!=4 else 210
    out=dict(start=[0,c],first6=[c,c+6],closing=[c,touch],low=[touch,end])
    if i==2:out.update(load=[136,143],last=[143,144])
    if i==4:out.update(load=[140,210],established=[153,210],rest=[210,n],cube=[360,474],push=[527,n])
    if lost is not None:out.update(loss=[lost,n],loss_first=[lost,min(n,lost+8)])
    return out
def one(i,b,model,prefix=''):
    z,vs=candidate(b,model)
    span=regions(i,b)
    raw=arr(b['q'][:,:6]);t=arr(b['seconds'])
    previous=arr(b['previous'][:,:6]);ms=arr(b['meas'][:,:6]);old=pos(raw)
    c=span['closing'][0];u=span['closing'][1]
    res={};control={}
    for key,(req,code)in vs.items():
        mm=WIDTH[code]
        tx,err=project_all(b,req,mm,False)
        forward,exc=project_all(b,req,mm,True)
        if i<4 and key=='immediate':
            assert not err and not exc
            assert abs(tx-arr(b['recorded'][:,:6])).max()<1.e-9 and abs(forward-tx).max()<1.e-9
        cmd=pos(req)-old;d=positioned(tx)-pos(previous);carried=np.diff(positioned(forward),axis=0,prepend=pos(previous[:1]))
        report=dict(stat={k:stats(cmd[a:h])for k,(a,h)in span.items()},
              one={k:stats(d[a:h])for k,(a,h)in span.items()},
              carry={k:stats(carried[a:h])for k,(a,h)in span.items()},
              decisions=switches(torch.from_numpy(code),b['ep']==0),
              one_faults=err,carry_faults=exc,counts=[int((mm==s).sum())for s in [5,30,55]])
        k=first(cmd[:,1]<-2.,c,span['low'][1])
        report.update(strong=k,delay_ms=round(1.e3*(t[k]-t[c]),3)if k!=None else None,
            touch_pred=(pos(forward[u])-pos(previous[c])).round(5) if u is not None and np.isfinite(forward[u]).all()else None)
        if 'loss'in span:
            start,n=span['loss'];j=first(code==2,start,n)
            report.update(reopen=j,loss_count=n-start,reopen_ms=round(1.e3*(t[j]-t[start]),3)if j!=None else None,
                open_loss=int(sum(code[start:]==2)),cube_loss=int(sum(code[start:]==1)),repeat=int(sum(np.diff(code[start:])!=0)))
        if i==2:
            report['last8']=dict(y=cmd[136:144,1].round(4),width=mm[136:144])
        res[key]=report
        control[key]=torch.from_numpy(req)
    p=arr(z['prob'])
    detail={k:dict(weights=p[a:h].mean(0).round(6),winner=np.bincount(p[a:h].argmax(1),minlength=5),
              first=p[a].round(5),last=p[h-1].round(5))
        for k,(a,h)in span.items()if a<h}
    info=dict(n=len(raw),index=i,spans=span,summary=res,phase=detail,pre_identical=c,
        eq_primary=int((arr(b['code'])==arr(z['code'])).sum()),raw_touch=old[u].round(3),
        start=old[c].round(3),times=np.round([t[c],t[u]],5))
    cache=pack(prefix+'private_decisions%d.pt'%i,dict(model=z,directions=control))
    info['private']=cache
    return info
def decisions(i,prefix=''):
    p=D/(prefix+'private_decisions%d.pt'%i)
    assert sha(p)==read(D/(prefix+'fixed.json'))[i]['private']
    return load(p)
def run():
    seed();m=selected()
    out=[]
    for i in range(5):
        b=field(i)
        item=one(i,b,m);out.append(item)
        s=item['summary']
        log(i,item['spans'],[(k,t['stat']['closing']['mean'][1],t.get('reopen'),t.get('open_loss'),len(t['one_faults']),t['carry_faults'])for k,t in s.items()],s['contact']['decisions'][:14])
        save('fixed.json',out)
    audit()
    log('PASS')
if __name__=='__main__':run()
