"""Short-horizon response sensitivity. Fit only earlier disjoint histories.
Reuse the previous kernel definition and check both sensor fingerprints.
"""
from common_stage import *
from scipy.optimize import nnls
from archive_features import lines
BASE=O/'i2_steady_pull_20261220'
def rnd(z):return np.asarray(z).round(4).tolist()
def norm(a):return np.linalg.norm(a,axis=1)
LAGS=np.arange(1,242,5,dtype=np.int64)

class Trace:
    def __init__(self,commands,segment):
        self.segment=segment
        self.n=len(commands)
        self.t=ts=np.array([r['mono_ns']for r in commands],np.int64)
        self.stamp=np.array([r['stamp']for r in commands],np.int64)
        assert (np.diff(ts)>0).all() and (self.stamp<=ts).all()
        self.u,self.q,self.m=[np.array([r[k][:6]for r in commands],float)
                                for k in ('sent','q','measured_at_send')]
        self.rows=commands
        self.look=[]
        for at in [self.stamp,ts]:
            ids=np.searchsorted(ts,at[:,None]-LAGS*1_000_000,side='right')-1
            assert np.all(ids<np.arange(self.n)[:,None])
            self.look.append(ids)
        a,b=segment
        assert min(self.look[0][a].min(),self.look[1][a].min())>=0
        assert b<=self.n
    def windows(self,steps,segment=None):
        a,b=segment or self.segment
        return np.arange(a,min(b-steps+1,self.n-steps))
    def signal(self,j):
        return self.q if j==0 else self.m
    def design(self,j,ids):
        ind=self.look[j][ids]
        assert ind.min()>=0
        return self.u[ind]


def samples(split):
    expected=['1301b205a2db6ab36fb64e649b5e31f332b9f5ee55d26ecf209635009874518b','eac62708521d98787f58fa826afc5e172b8b5853dee3425a55f975667f6e72de']
    p=BASE/(split+'_events.json')
    assert sha(p)==expected[['train','val'].index(split)]
    exclude={a[1]for a in read(D/'lock.json')['records']}
    out=[]
    for g in read(p):
        f,=(WD/'policy_runs').glob('20261217_'+g['tag']+'_*I2-*.jsonl')
        assert sha(f)==g['source'] and g['source'] not in exclude
        rows=[r for r in lines(f) if r.get('sent')]
        a,_,k,_,op,*_=g['landmarks']
        out.append(Trace(rows,(k,op)))
    return out
def kernel(train):
    # Fit an independent nonnegative, unit-mass causal kernel per sensor and joint.
    # Include the final approach and closure as the pull alone has little excitation.
    weights=[];out=[]
    for j in (0,1):
        xs=[];ys=[]
        for bank in train:
            a,b=bank.segment
            idx=np.arange(max(20,a-60),b)
            x=bank.design(j,idx)
            y=bank.signal(j)[idx]
            xs.append(x-y[:,None])
            ys.append(y)
        X=np.concatenate(xs)
        w=[]
        for k in range(6):
            arr=np.vstack([X[:,:,k],.004*np.eye(len(LAGS)),np.full((1,len(LAGS)),100.)])
            v=nnls(arr,np.r_[np.zeros(len(arr)-1),100.],maxiter=2000)[0]
            w.append(v/v.sum())
        f=np.stack(w,1)
        assert np.allclose(f.sum(0),1.) and np.all(f>=0)
        weights.append(f)
        out.append(dict(rows=len(X),mean_age_ms=rnd(LAGS@f),fingerprint=hashlib.sha256(f.tobytes()).hexdigest()))
    return weights,out

def displacement(a,b):
    return fk(b)[0]-fk(a)[0]

def calibration(groups,weights,steps):
    results={}
    for j,field in enumerate(('image','send')):
        errors=[];observed=[];age=[];zero=[]
        for b in groups:
            ix=b.windows(steps)
            if not len(ix):continue
            current=b.signal(j)[ix]
            end=b.signal(j)[ix+steps]
            step=((b.design(j,ix+steps)-b.design(j,ix))*weights[j]).sum(1)
            true=displacement(current,end)
            errors.append(displacement(current+step,end))
            observed.append(true)
            age.extend((b.t[ix+steps]-b.t[ix])/1.e6)
            zero.extend(norm(true))
        e=np.vstack(errors);truth=np.vstack(observed)
        dr=norm(e)
        results[field]=dict(n=len(dr),time_ms=rnd(np.percentile(age,[10,50,90])),
               abs_xyz=rnd(abs(e).mean(0)),err_mm=rnd(np.percentile(dr,[50,90])),
               stationary_err_mm=rnd(np.percentile(zero,[50,90])),rms=rnd(np.mean(dr**2)**.5),
               observed_mean=rnd(truth.mean(0)))
    return results


def prepare():
    fit=samples('train');val=samples('val')
    w,fit_info=kernel(fit)
    assert fit_info==read(BAL/'sustain_field.json')['kernel']
    summary=dict(n=[len(fit),len(val)],info=fit_info,held=[calibration(val,w,n)for n in [3,6]])
    wt=torch.as_tensor(np.stack(w))
    summary['hash']=pack('response_private.pt',dict(w=wt))
    save('response.json',summary)
    print('PASS',summary['n'],summary['held'][1]['send'])
def response():
    p=D/'response_private.pt'
    assert sha(p)==read(D/'response.json')['hash']
    w=load(p)['w'].numpy()
    assert np.all(w>=0) and np.allclose(w.sum(1),1.)
    return w
if __name__=='__main__':prepare()
