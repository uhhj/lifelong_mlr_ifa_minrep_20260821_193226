"""Continuously weight the joint correction by its band-limited innovation power.
Fit the per-coordinate noise floor from demonstrations, not the field histories."""
from jitter5 import *
from unity5 import filter_run
def basis(n):
    m=np.arange(n)
    # Project out translation and constant velocity in each causal window.
    X=np.stack([np.ones(n),m,m*m],1)
    P=np.eye(n)-X@np.linalg.pinv(X)
    return (np.exp(2j*np.pi*np.outer(np.linspace(5.,9.,7),m)/29)@P)/n
def filtered(a):
    return np.lib.stride_tricks.sliding_window_view(a,12,axis=0)
def power(h):
    d=h@basis(12).T
    return (np.abs(d)**2).mean(-1)
class Adaptive:
    def __init__(self,spec):
        self.f=Smoother(spec['weights']);self.x=[];self.norm=np.array(spec['floor'])
        self.b=basis(12);self.mix=spec['mix'];self.vel=spec['vel']
    def apply(self,q,t):
        q=np.asarray(q[:6]);t=np.asarray(t[:6]);y=self.f.apply(q,t)
        if not self.x:self.x=[q]*12
        self.x=[q]+self.x[:-1]
        g=np.stack(self.x,1)
        e=(abs(g@self.b.T)**2).mean(-1)
        m=(e/(e+self.norm+self.vel*(t-q)**2))**self.mix
        return t+(y-t)*m
def simulate(q,p,spec):
    n=len(q);b=np.vstack([np.tile(q[:1],(11,1)),q])
    en=power(filtered(b))
    m=(en/(en+spec['floor']+spec['vel']*(p-q)**2))**spec['mix']
    return p+(filter_run(q,p,spec['weights'])-p)*m
def val(spec,sets):
    clean=[];dx=[];ratio=[];direction=[]
    for q,t,_ in sets:
        base=q[:-3];tar=q[3:]
        u=pose(tar);v=pose(base)
        pred=pose(simulate(base,tar,spec))
        m=(u-v)
        den=(m**2).sum(1)
        i=den>4.
        r=((pred-v)*m).sum(1)[i]/den[i]
        direction.extend(r<0)
        ratio.extend(r)
        clean.extend(np.linalg.norm((pred-u)[10:,:3],axis=1))
        for freq in (5.5,6.5,7.5,8.5):
            phase=np.arange(6)*.58
            noise=np.deg2rad(np.sin(2*np.pi*t[:-3,None]*freq+phase)*np.array([.12,.32,.20,.28,.60,.22]))
            sim=simulate(base+noise,tar+noise,spec)
            dx.append(np.mean(np.linalg.norm(sim[12:]-tar[12:],axis=1))/np.mean(np.linalg.norm(noise[12:],axis=1)))
    out1=np.percentile(clean,[50,90,95])
    return dict(mm=out1,stress=np.mean(dx),progress=np.median(ratio),reverse=np.mean(direction),
        score=out1[0]+.3*out1[2]+5*np.mean(dx)+15*np.mean(direction))
def select():
    init()
    train=list(runs('train'));valset=list(runs('val'))
    pw=np.concatenate([power(filtered(s[0]))for s in train])
    floor=np.percentile(pw,85,axis=0)
    args=[]
    balanced=np.array(get('smooth')['selected']['weights'])
    balanced[1]/=balanced[1].sum()
    for tag,weight in [('unity',get('unity')['selected']['weights']),('balanced',balanced)]:
        for mag in (.5,1,2,4):
            for vel in (.0003,.0015,.005):
                for mix in (1.,1.5):
                    v=dict(weights=weight,tag=tag,floor=floor*mag,mix=mix,vel=vel)
                    args.append(dict(val(v,valset),design=v))
    args.sort(key=lambda a:a['score'])
    return dict(best=args[0],count=len(args),floor=floor,board=args[:4],balanced=min((a for a in args if a['design']['tag']=='balanced'),key=lambda x:x['score']))
def trial(i,spec):
    b=cached(i);ref=dispatch(b,b['p'])
    if i<2:assert np.max(abs(ref-b['sent']))<1.e-5
    old=summarize(b,ref)
    p=b['p'].copy()
    f=Adaptive(spec)
    for j in np.flatnonzero(b['jointview']):p[j,:6]=f.apply(b['q'][j],p[j])
    assert np.array_equal(p[:,6],b['p'][:,6])
    try:nxt=dispatch(b,p)
    except Exception as e:
        if not hasattr(e,'step'):raise
        emit('mismatch',i,e.step,str(e))
        return dict(inconsistent=True,frame=e.step,message=str(e))
    s=summarize(b,nxt)
    err=np.linalg.norm(fk(nxt[:,:6])[0]-fk(ref[:,:6])[0],axis=1)
    s.update(deviation_mm=np.percentile(err[b['jointview']],[50,95,100]),close_mm=err[s['close']],
        arm_error=np.max(np.rad2deg(abs(nxt[:,:6]-b['meas'][:,:6]))),unchanged_before=bool(np.array_equal(nxt[:s['start']],ref[:s['start']])))
    emit('case',i,[(k,round(old['bands'][k]['X'],3),round(s['bands'][k]['X'],3)) for k in old['bands']],s['rise'],s['close_mm'],s['arm_error'])
    return dict(base=old,corrected=s)
def main():
    init();state();u=select()
    out('adaptive_val',u);emit('selected',u['best'])
    spec=u['best']['design']
    rec=[trial(i,spec) for i in range(3)]
    if any('inconsistent'in v for v in rec):out('adaptive_attempt',rec);return
    v=val(spec,list(runs('test')))
    out('stability',dict(design=spec,val=u['best'],test=v,records=rec))
    emit('PASS',v)
if __name__=='__main__':main()
