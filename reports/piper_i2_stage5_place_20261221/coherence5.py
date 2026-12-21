"""Joint position and displacement have different noise. Reconcile both continuously.
Only the training set determines covariance scales. Selection uses noisy validation copies only."""
from stream5 import *
from adaptive5 import basis,filtered,power
from unity5 import roll,frequency,runs
def learn(b,n,sig,reg):
    z=np.concatenate([roll(q[3:]-q[:-3],n)for q,_,_ in b])
    z=np.rad2deg(z-z[:,:1])
    h=z.T@z/len(z)
    omega=2j*np.pi*np.linspace(4.,12.,101)[:,None]*np.arange(n)[None]/29.
    spec=(np.exp(omega).conj().T@np.exp(omega)).real/len(omega)
    x=h+sig*sig*(spec+reg*np.eye(n))
    w=np.linalg.solve(x,np.ones(n))
    return w/w.sum()
def win(x,n):
    z=np.vstack([np.repeat(x[:1],n-1,0),x])
    return np.lib.stride_tricks.sliding_window_view(z,n,axis=0)[:,:,::-1]
def channels(q,t,n):
    p=t-q
    y=win(q,12);z=win(p,12)
    return (q,p,power(y),power(z),y,z[:,:,:n])
def transfer(v,s):
    q,d,p,r,a,b=v
    f=np.asarray(s['floor']);g=np.asarray(s['d_floor'])
    u=np.asarray(s['weights'][0]);w=np.asarray(s['motion'])
    s0=p/f+s['cross']*r/g
    s1=r/g+s['cross']*p/f
    alpha=(s0/(s0+1.+s['vel']*d*d/f))**s['mix']
    beta=(s1/(s1+s['ratio']))**s['trend']
    return q+(a@u-q)*alpha+d+(b@w-d)*beta
class Coherent:
    def __init__(self,spec):
        self.s=spec;self.q=None
        self.freq=basis(12).T;self.u=np.asarray(spec['weights'][0]);self.w=np.asarray(spec['motion'])
    def apply(self,q,t):
        q=np.asarray(q[:6]);t=np.asarray(t[:6]);d=t-q
        if self.q is None:
            self.q=np.tile(q[:,None],(1,12));self.d=np.tile(d[:,None],(1,12))
        else:
            self.q[:,1:]=self.q[:,:-1].copy();self.q[:,0]=q
            self.d[:,1:]=self.d[:,:-1].copy();self.d[:,0]=d
        a,b=self.q,self.d
        p=(np.abs(a@self.freq)**2).mean(-1);r=(np.abs(b@self.freq)**2).mean(-1)
        return transfer((q,d,p,r,a,b[:,:len(self.w)]),self.s)
def presets():
    def h(q,d,v):
        return np.rad2deg(q)
    train=list(runs('train'));ref=get('stability')['design']
    d=np.concatenate([power(filtered(q[3:]-q[:-3])) for q,_,_ in train if len(q)>=15])
    floor=np.percentile(d,80,axis=0)
    for n in [6,8,10,12]:
        for noise in [.35,.85,1.6,3.]:
            w=learn(train,n,noise,.25)
            for boost in [.35,1.]:
                for cross in [.25,1.]:
                    for speed in [.25,1.]:
                        yield dict(ref,d_floor=floor*boost,cross=cross,ratio=speed,trend=1.,motion=w,
                                   noise=noise,boost=boost,n=n)
def validation(sp):
    np.random.seed(586);col=[]
    for k,(z,t,_)in enumerate(runs(sp)):
        if len(z)<17:continue
        q=z[:-3];u=z[3:];t=t[:-3,None]
        ix=np.arange(len(q))
        a=np.sin(2*np.pi*t*([5.3,6.1,7.3,8.2][k%4])+np.arange(6)*.58)
        b=np.sin(2*np.pi*t*([7.,5.5,8.,6.5][k%4])+np.arange(6)*.37+.5)
        h=np.deg2rad(np.array([.15,.33,.24,.35,.62,.24]))
        for w,gain,kind in [(q,0.,0),(q+a*h,0.,1),(q+a*h,1.,2),(q,1.,3)]:
            v=w+(u-q)+gain*h*(2.*b-a*.80)
            s=channels(w,v,12)
            col.append((*[j[11:]for j in s],q[11:],u[11:],np.full(len(q)-11,kind)))
    return [np.vstack([r[i]for r in col])if i<8 else np.concatenate([r[i]for r in col])for i in range(9)]
def metric(x,v):
    q,d,g,h,a,b,truth,u,tag=x
    p=transfer((q,d,g,h,a,b[:,:,:v['n']]),v)
    return loss(p,truth,u,tag)
def loss(p,truth,u,tag):
    both=tag==0
    s=pose(truth[both]);t=pose(u[both]);m=pose(p[both])
    norm=np.linalg.norm((t-s),axis=1)
    e=np.percentile(np.linalg.norm((t-m)[:,:3],axis=1),[50,95])
    idx=norm>2
    proj=np.sum((t-s)*(m-s),1)[idx]/norm[idx]**2
    r=np.sum(np.square(np.rad2deg(p-u)),1)
    levels=[np.sqrt(r[tag==j].mean())for j in range(4)]
    score=e[0]+.3*e[1]+3.*levels[2]+2.1*levels[3]+1.6*levels[1]+10.*np.mean(proj<0)
    return dict(score=score,clean=e,rms=levels,reverse=np.mean(proj<0),progress=np.median(proj))
def reference(x):
    q,d,g,h,a,b,truth,u,tag=x
    spec=get('stability')['design'];p=np.asarray(spec['floor'])
    m=(g/(g+p+spec['vel']*d*d))**spec['mix']
    w=np.asarray(spec['weights'])
    return loss(q+d+m*(a@w[0]+b@w[1]-q-d),truth,u,tag)
def smooth2(u,p,s):
    obj=Coherent(s)
    v=p.copy()
    for j in range(np.flatnonzero(u['jointview'])[0],len(p)):
        v[j,:6]=obj.apply(u['q'][j],p[j])
    return v
def main():
    init()
    x=validation('val')
    choices=list(presets())
    outv=[dict(metric(x,s),spec=s)for s in choices]
    outv.sort(key=lambda y:y['score'])
    v=dict(val=outv[0],count=len(outv),original=reference(x),leaders=outv[:5],locked=sha(D/'choice.json'))
    out('coherent_val',v)
    emit('VAL',v['original'],v['val']['clean'],v['val']['rms'])
    s=v['val']['spec'];y=validation('test')
    emit('CROSSCHECK',metric(y,s))
    out('coherent_test',dict(first=reference(y),next=metric(y,s)))
    from replay5 import arcs
    r=[]
    for i in range(3):
        b=cached(i);u=np.load(D/f'counter{i}.npz')
        p=u['candidate'];now=smooth2(b,p,s)
        j=np.flatnonzero(b['jointview'])[0]
        test=transfer(channels(b['q'][j:,:6],p[j:,:6],s['n']),s)
        assert abs(test-now[j:,:6]).max()<1.e-9
        a,check=cumulative(b,now);band=arcs(b,a)
        entry=dict(native=check,emulated=band,raw=arcs(b,now))
        r.append(entry)
        emit(i,check,[(k,round(d['x'],3),round(d['total_deg'],3))for k,d in band.items()])
    out('coherent_archive',r)
    emit('DONE')
if __name__=='__main__':main()
