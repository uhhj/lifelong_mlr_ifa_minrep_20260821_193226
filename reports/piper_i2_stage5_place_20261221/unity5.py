"""Use overlapping estimates of position and motion instead of low-passing absolute targets alone.
JointView was fitted to +3 observed positions. Use this training horizon to learn causal
filter coefficients from the clean training sequences. Only past state/target pairs are inputs."""
from stage5 import *
from broad5 import runs,frequency
from scipy.signal import lfilter

class Smoother:
    def __init__(self,spec):
        self.a,self.b=np.asarray(spec,float)
        self.hist=[]
    def apply(self,q,target):
        q=np.asarray(q[:6],float);t=np.asarray(target[:6],float)
        v=np.stack([q,t-q])
        if not self.hist:self.hist=[v]*len(self.a)
        self.hist=[v]+self.hist[:-1]
        h=np.stack(self.hist)
        return self.a@h[:,0]+self.b@h[:,1]
def filter_run(q,p,ab):
    a,b=ab
    v=p-q
    return (lfilter(a,[1.],q-q[0],axis=0)+q[0]+lfilter(b,[1.],v-v[0],axis=0)+v[0]*sum(b))
def roll(q,n):
    return np.lib.stride_tricks.sliding_window_view(q,n,axis=0).reshape(-1,n)[:,::-1]
def model(cov,n,sig,disp,lag):
    t=np.arange(n,dtype=float)
    m=np.exp(2j*np.pi*np.linspace(4.8,13.7,100)[None,:,None]*t[None,None,:]/np.linspace(26.,30.,7)[:,None,None]).reshape(-1,n)
    noise=(m.T@m.conj()/len(m)).real
    mat=cov.copy()
    mat[:n,:n]+=sig**2*(noise+.05*np.eye(n))
    mat[n:,n:]+=sig**2*disp*(noise+.48*np.eye(n))
    a=np.r_[np.ones(n),np.zeros(n)]
    b=np.r_[-t,np.full(n,3.)-t*0.]
    c=np.stack([a,b,np.r_[t,0*t]],1)
    bias=cov[:,0]+cov[:,n]
    return np.linalg.solve(np.block([[mat,c],[c.T,np.zeros((3,3))]]),np.r_[bias,1.,3.-lag,lag])[:-3].reshape(2,n)
def test(ab,vset):
    a,b=ab
    g=np.linspace(0.,14.5,160)
    gain=max(abs(frequency(a,g,29)))
    def amp(x):return np.sqrt(np.mean(np.concatenate([abs(frequency(x,np.linspace(5.,9.,80),s))**2 for s in (26,28,30)])))
    reject=amp(a);d_amp=amp(b)
    est=[];turn=[];ratio=[];ang=[]
    for q,t,_ in vset:
        base=q[:-3];target=q[3:];o=filter_run(base,target,ab)
        f=pose(o);u=pose(target);z=pose(base)
        n=np.linalg.norm(u-z,axis=1)
        ix=(np.arange(len(n))>=6)&(n>2)
        est.extend(np.linalg.norm((u-f)[6:,:3],axis=1))
        ang.extend(np.linalg.norm(np.rad2deg((target-o)[6:]),axis=1))
        projection=((f-z)*(u-z)).sum(1)[ix]/n[ix]**2
        turn.extend(projection<0)
        ratio.extend(projection)
    p=np.percentile(est,[50,90,95])
    score=p[0]+.4*p[-1]+8*reject+4*(gain-1)+20*np.mean(turn)+1.*d_amp
    return dict(clean_mm=p,angle95=np.percentile(ang,95),progress=np.median(ratio),reverse=np.mean(turn),
          gain=gain,jitter=reject,action_jitter=d_amp,score=score,weights=ab)
def select():
    init();state()
    train=list(runs('train'));val=list(runs('val'))
    assert len(set(x[2]for x in train))==50
    rows=[]
    for n in (4,5,6,7,8,9,10,12):
        z=np.concatenate([np.c_[roll(q[:-3],n),roll(q[3:]-q[:-3],n)]for q,_,_ in train])
        z[:,:n]-=z[:,:1]
        z=np.rad2deg(z);cov=z.T@z/len(z)
        for sig in (.12,.22,.35,.52,.9):
            for lag in (.0,.15,.3,.45):
                for d in (.03,.14,.36):
                    ab=model(cov,n,sig,d,lag)
                    rows.append(dict(test(ab,val),n=n,signal=sig,penalty=d,lag=lag))
    rows.sort(key=lambda a:a['score'])
    base=test(np.ones((2,1)),val)
    fir=get('broad')['best']['choice']
    previous=test(np.array([fir,fir]),val)
    out('unity',dict(selected=rows[0],candidates=len(rows),top=rows[:4],raw=base,broad=previous,options=[min((r for r in rows if r['lag']==l and r['n']==n),key=lambda x:x['score']) for l in (0.,.3,.45)for n in (5,7,9)]))
    emit('validation',rows[0])
    emit('comparisons',previous['score'],base['score'])
if __name__=='__main__':select()
