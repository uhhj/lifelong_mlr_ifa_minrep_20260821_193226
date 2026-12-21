"""Use demonstration validation only. Test how well a causal filter preserves an undisturbed
motion and rejects an additive oscillation. This is a reference-signal test, not a robot."""
from stage5 import *
from response5 import *
from scipy.signal import lfilter
def runs(sp):
    a=banks();s=demo(sp)
    for k,e in enumerate(items(sp)):
        edges0=edges(a,e);j=array(s['idx'])
        use=(array(s['ep'])==k)&array(s['valid'])&(j>=edges0[1])&(j<=edges0[4])
        ix=j[use]
        for block in np.split(ix,np.where((np.diff(ix)!=1)|a['gap_after'][ix[:-1]].astype(bool))[0]+1):
            if len(block)<14:continue
            q=a['state'][block,:6].astype(float)
            t=(a['stamps_ns'][block]-a['stamps_ns'][block[0]])*1.e-9
            if np.diff(t).min()<=0:raise ValueError('time')
            yield q,t,k
def weight(sel):
    n,lag,adv=sel
    w=np.zeros(n+lag)
    w[:n]=1/n
    if lag:
        z=adv*(n-1)/(2*n*lag)
        w[:n]+=z;w[lag:]-=z
    return w
def compare(sel,segments):
    w=weight(sel)
    err=[];turn=[];aerr=[];gap=[];advance=[]
    for q,t,i in segments:
        y=lfilter(w,[1.],q-q[:1],axis=0)+q[:1]
        start=10
        v=pose(q)
        z=pose(y)
        err.append(np.linalg.norm((z-v)[start:,:3],axis=1))
        aerr.append(np.linalg.norm(np.rad2deg((y-q)[start:]),axis=1))
        direction=v[start:,:3]-v[start-3:-3,:3]
        attempt=z[start:,:3]-v[start-3:-3,:3]
        norm=np.linalg.norm(direction,axis=1)
        good=norm>2
        turn.extend((np.sum(direction[good]*attempt[good],1)<0).tolist())
        advance.extend((np.sum(direction[good]*attempt[good],1)/norm[good]**2).tolist())
    loss=np.percentile(np.concatenate(err),[50,90,95])
    band=np.concatenate([abs(response(sel,np.linspace(5.,9.,81),fs))for fs in (26,28,30)])
    low=abs(response(sel,np.linspace(0,2.,31),29))
    amp=np.sqrt(np.mean(band**2))
    horizon=np.mean(w*np.arange(len(w)))*len(w)
    score=loss[0]+.48*loss[-1]+6*amp+3.0*(low.max()-1)+.5*horizon+20*np.mean(turn)
    return dict(choice=sel,clean_position_mm=loss,joint_deg_p95=np.percentile(np.concatenate(aerr),95),
     reverse=np.mean(turn),progress=np.median(advance),synthetic_gain=amp,slow_peak=low.max(),
     ramp_lag=horizon,score=score)
def select():
    init();state()
    data=list(runs('val'))
    assert len(set(t[2] for t in data))==8
    args=[[1,0,0]]+[[n,l,a]for n in [3,4,5,6]for l in [3,4,5,6]for a in [0.,.45,.7,.9,1.]]
    results=[compare(v,data) for v in args]
    order=sorted(results,key=lambda h:h['score'])
    sel=order[0]['choice']
    out('response',dict(best=order[0],raw=results[0],box=min((r for r in results if r['choice'][2]==0 and r['choice'][0]>1),key=lambda r:r['score']),segments=len(data),n=sum(len(v[0])for v in data),candidates=len(args),leaderboard=order[:6]))
    emit('selected',order[0])
    test=list(runs('test'))
    t=compare(sel,test)
    assert len(set(r[2]for r in test))==8
    out('response_test',t)
    emit('test',t)
if __name__=='__main__':select()
