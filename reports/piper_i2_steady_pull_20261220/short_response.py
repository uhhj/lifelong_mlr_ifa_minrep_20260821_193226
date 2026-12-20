"""Offline command-response sensitivity over three and six calls. No force model."""
from memory_replay import *
from support import source as historical
from scipy.optimize import nnls
from motion_history import describe
from scipy.spatial.transform import Rotation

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
    groups=read(D/(split+'_events.json'))
    assert [g['tag']for g in groups]==(ON if split=='train'else HOLD)
    out=[]
    for g in groups:
        f=historical(g['tag'])
        assert sha(f)==g['source'] and g['source'] not in {i[1]for i in SOURCES}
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

def forecast(b,ar,weights,steps,mode,segment):
    ix=b.windows(steps,segment)
    if not len(ix):return None
    steps_n=len(ix)
    delta_u=np.zeros((steps_n,steps,6))
    ids=np.arange(steps_n)
    # Identical past commands up to each starting point. Only the future
    # joint increments are replayed. The two policies see the same real images.
    previous=b.u[ix-1]
    q=b.q[ix]
    m=b.m[ix]
    ok=np.ones(steps_n,dtype=bool)
    ends=numpy(ar['p'])[:,:6]-b.q
    assert not numpy(ar['m5']).any()
    for h in range(steps):
        now=ix+h
        req=q+ends[now]
        u=[]
        for z,row in enumerate(now):
            actual=b.rows[row]['measured_at_send']
            dt=(b.t[row]-b.t[row-1])/1.e9
            last=previous[z].tolist()+[b.rows[row-1]['sent'][6]]
            y=req[z].tolist()+[float(ar['p'][row,6])]
            obs=m[z].tolist()+[actual[6]]
            capture=q[z].tolist()+[b.rows[row]['q'][6]]
            try:
                arm=bounded_i1_target(y,obs,last,dt,b3_tracking=True,arm_only=True)
            except (TargetGuardFault,ValueError):
                ok[z]=False;u.append(previous[z]);continue
            u.append(coordinated(last,blend_target(y,last,arm,0.),capture,y,0.))
        previous=np.array(u)[:,:6]
        delta_u[:,h]=previous-b.u[now]
        values=[]
        for j in range(2):
            sig=b.signal(j)
            at=now+1
            look=b.look[j][at]-ix[:,None]
            assert look.max()<=h
            altered=np.where((look>=0)[:,:,None],delta_u[ids[:,None],np.maximum(look,0)],0.)
            if mode=='anchored':
                # The response model starts at the actual two joint samples.
                src=sig[ix]
                altered+=b.design(j,at)-b.design(j,ix)
            else:
                # Leave the actual shared external displacement in both paths.
                assert mode=='paired'
                src=sig[at]
            values.append(src+(altered*weights[j]).sum(1))
        q,m=values
    return dict(measured=displacement(b.m[ix],m),command=displacement(b.u[ix-1],previous),
                delta=displacement(b.m[ix+steps],m),sensor=b.m[ix+steps],ok=ok)

def report(which):
    train=samples('train');valid=samples('val')
    w,f=kernel(train)
    meta=read(D/(which+'_comparison_private.json'))['profiles']
    rec=[Recorded(i)for i in range(6)]
    traces=[Trace(z.sent,g['windows']['gripped'])for z,g in zip(rec,meta)]
    ar=[[cache(k,i)for i in range(6)]for k in ('baseline',which)]
    result=dict(name=which,train=len(train),val=len(valid),fit=f,checks={},simulation={})
    for steps in [3,6]:
        result['checks'][str(steps)]={tag:calibration(g,w,steps)for tag,g in [
                      ('val',valid),('five',traces[:5]),('m7',traces[5:])]}
        for mode in ['anchored','paired']:
            pack={};memo={}
            for name in ('hold','middle','sides','empty','opening','reference'):
                old=[];new=[]
                for i,seg in BOOK[name]:
                    for j,temp in enumerate((old,new)):
                        key=i,seg,j
                        if key not in memo:
                            memo[key]=forecast(traces[i],ar[j][i],w,steps,mode,meta[i]['windows'][seg])
                        v=memo[key]
                        if v is None:continue
                        if not j and i<5 and mode=='paired':
                            assert np.max(abs(v['delta'][v['ok']]))<1e-7
                        temp.append(v)
                def stack(z,field):return np.concatenate([u[field]for u in z])
                a,b=stack(old,'ok'),stack(new,'ok')
                common=a&b
                check=dict(total=len(a),errors=[count(~a),count(~b)])
                for key,vals in [('steady',old),('candidate',new)]:
                    check[key]=[describe(stack(vals,field)[common])for field in ['measured','command']]
                pack[name]=check
            result['simulation'][mode+'_'+str(steps)]=pack
            print(mode,steps,pack['hold'],flush=True)
    assert unchanged()
    save('response_summary.json',result)
    print('PASS',flush=True)
if __name__=='__main__':
    init(False)
    report(*sys.argv[1:])
