"""D35, held-out camera interventions. Only archived observations and targets."""
from ad_replay import *
from eef4geo import compose
from eef4eval import _indexed
p=next(p for p in runner.PROFILES.values() if p.get('task')=='I1' and p.get('group')=='D')
m=runner.load_policy(p)
plans=c.plan('test')
ids=_indexed(c,'test',plans)
assert len(plans)==8
groups={}
for j,(plan,indices) in enumerate(zip(plans,ids)):
    lo,hi=plan['lo'],plan['hi']
    sl=slice(lo,hi)
    evt=binary_events(c.command[sl,6],c.gripper_valid[sl],c.gap_after[sl],3)
    close,release=evt['close'],evt['release']
    assert 8<close<release
    for i in indices:
        k=int(i)-lo
        if k+7<close-8:phase='approach'
        elif k<close+4:phase='grasp'
        elif k+7<release-8:phase='carry'
        elif k<release+4:phase='release'
        else:phase='after'
        progress=(k-close)/(release-close) if phase=='carry' else (k/close if phase=='approach' else (k-close if phase=='grasp' else k-release))
        groups.setdefault(phase,[]).append((j,int(i),progress))
def med(a):return float(np.median(a))
def stats(a):
    return [round(float(x),5) for x in np.percentile(a,[50,90,100])]
def compare(phase,items):
    js,ii,_=map(np.array,zip(*items))
    n=len(items)
    def hist(j,i):return c.history(plans[j],i-plans[j]['lo'])
    x=np.stack([hist(j,i) for j,i,_ in items])
    alt=[]
    for j,i,v in items:
        k=(j+1)%8
        donor=min((z for z in items if z[0]==k),key=lambda z:abs(z[2]-v))
        alt.append(hist(*donor[:2]))
    alt=np.stack(alt)
    init=np.stack([hist(j,plans[j]['lo']) for j in js])
    q=c.state[ii,:6].astype(float)
    gt=fk(c.command[ii+7,:6].astype(float))[0]
    def predict(h):
        raw=np.concatenate([net.local_actions(m.model,h[i:i+8]) for i in range(0,n,8)])
        a,b=compose(q,raw[:,-1,:6])
        return a,b,raw[:,:,6]
    base,rot,w=predict(x)
    norm=lambda a:np.linalg.norm(a,axis=-1)
    err=norm(base-gt)
    report=dict(n=n,original_error=stats(err),episodes=len(set(js.tolist())))
    for mode,src in [('swap',alt),('initial',init)]:
        for cam,name in enumerate(['top','wrist']):
            h=x.copy()
            h[:,:,cam]=src[:,:,cam]
            a,b,d=predict(h)
            e=norm(a-gt)
            shift=norm(a-base)
            report[mode+'_'+name]=dict(shift=stats(shift),xy=stats(norm((a-base)[:,:2])),rot=stats(rotation_deg(b,rot)),
                jaw=stats(abs(d-w).mean(1)),flip=int(((w<50)!=(d<50)).any(1).sum()),
                error=stats(e),mean_error_delta=float(np.mean(e-err)),
                episode_delta=[round(float(np.mean((e-err)[js==j])),5) for j in range(8)],
                gt1=int((shift>1).sum()),gt5=int((shift>5).sum()))
    return report
print(json.dumps({k:compare(k,v) for k,v in groups.items()},allow_nan=False))
