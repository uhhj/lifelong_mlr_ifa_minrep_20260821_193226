"""Joint minimization for current position and displacement, with identity DC response on both.
This is a linear estimate blended using history energy, without an action threshold."""
from coherence5 import *
from unity5 import model as fit_ab
def parms():
    ref=get('stability')['design']
    tr=list(runs('train'))
    z=np.concatenate([np.c_[roll(q[:-3],12),roll(q[3:]-q[:-3],12)]for q,_,_ in tr if len(q)>=15])
    z[:,:12]-=z[:,:1];z=np.rad2deg(z)
    cov=z.T@z/len(z)
    d=np.concatenate([power(filtered(q[3:]-q[:-3]))for q,_,_ in tr if len(q)>=15])
    floor=np.percentile(d,85,axis=0)
    for sig in [.2,.36,.55,.85,1.35,2.2]:
        for penalty in [.25,1.,2.,4.,10.,20.]:
            ab=fit_ab(cov,12,sig,penalty,0.)
            assert np.allclose(ab.sum(1),1.)
            for sensor in [.35,1.]:
                for disp in [.03,.12,.44,1.4]:
                    yield dict(ref,d_floor=floor,d_weight=disp,weights=ab,q_weight=sensor,from_cov=[sig,penalty])
def mix(c,s):
    q,d,p,r,a,b=c
    f=np.asarray(s['floor']);g=np.asarray(s['d_floor'])
    w=np.asarray(s['weights'])
    y=a@w[0]+b@w[1]
    energy=p/f+s['d_weight']*r/g
    m=(energy/(energy+s['q_weight']+s['vel']*d*d/f))**s['mix']
    return q+d+(y-q-d)*m
class Joint:
    def __init__(self,spec):
        self.s=spec;self.q=None;self.freq=basis(12).T
    def apply(self,q,t):
        q=np.asarray(q[...,:6]if isinstance(q,np.ndarray)else q[:6],float);t=np.asarray(t,float)[...,:6];d=t-q
        if self.q is None:
            self.q=np.repeat(q[...,None],12,-1);self.d=np.repeat(d[...,None],12,-1)
        else:
            self.q[...,1:]=self.q[...,:-1].copy();self.q[...,0]=q
            self.d[...,1:]=self.d[...,:-1].copy();self.d[...,0]=d
        a,b=self.q,self.d
        p=(np.abs(a@self.freq)**2).mean(-1);r=(np.abs(b@self.freq)**2).mean(-1)
        return mix((q,d,p,r,a,b),self.s)
def grade(s,x):
    p=mix(x[:6],s)
    r=loss(p,*x[6:])
    e=r['rms'];p=r['clean']
    # Penalize data distortion and inability to reject the injected action component.
    r['combined']=p[0]+.21*p[1]+3.*e[1]+5.*e[2]+5.*e[3]+30*r['reverse']
    return r
def full(u,p,s):
    v=p.copy();j=np.flatnonzero(u['jointview'])[0]
    v[j:,:6]=mix(channels(u['q'][j:,:6],p[j:,:6],12),s)
    return v
def probe(s,name):
    from replay5 import arcs
    outv=[]
    for i in range(3):
        b=cached(i);u=np.load(D/f'counter{i}.npz')
        p=u['candidate'];now=full(b,p,s)
        j=np.flatnonzero(b['jointview'])[0]
        obj=Joint(s)
        test=np.stack([obj.apply(q,a)for q,a in zip(b['q'][j:],p[j:])])
        assert np.max(abs(test-now[j:,:6]))<1.e-8
        a,check=cumulative(b,now);band=arcs(b,a)
        outv.append(dict(native=check,emulated=band,raw=arcs(b,now)))
        emit(i,check,[(k,float(round(d['x'],3)),float(round(d['total_deg'],3)))for k,d in band.items()])
    out(name,outv)
def pick():
    init()
    x=validation('val')
    w=list(parms());stats=[dict(grade(t,x),spec=t)for t in w]
    stats.sort(key=lambda r:r['combined'])
    best=stats[0];s=best['spec']
    out('joint_val',dict(val=best,top=stats[:5],original=reference(x),count=len(w)))
    emit('validation',s['from_cov'],s['q_weight'],s['d_weight'],best['clean'],np.round(best['rms'],2))
    y=validation('test')
    out('joint_test',dict(original=reference(y),new=grade(s,y)))
    probe(s,'joint_archive')
if __name__=='__main__':pick()
