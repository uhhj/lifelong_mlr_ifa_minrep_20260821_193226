"""Offline I2 fifth-stage package. One learned classifier, one causal estimator, one set of forecasts.
No equipment access, threshold changes, fixed delays, command vetoes or UI registration."""
from preserve5 import blended,combine_residual
from final5 import *
from verify5 import recordings,projection,equipment
class Residual(Joint):
    def apply(self,q,t):
        self.raw=np.array(t[:6],float,copy=True)
        return super().apply(q,t)
class Place(Final):
    def reset(self):
        super().reset();self.filter=Residual(self.spec)
    def step(self,*args):
        u=super().step(*args)
        if self.prob is not None:
            u[:6]=combine_residual(u[:6],self.filter.raw,self.prob)
        return u
class OfflinePredictor(Five):
    def __init__(self):
        self.model=Handoff(cfg);self.candidate=Place();self.reset()
def audit_frames(i,model):
    model.reset();b=cached(i);x=field_data(b)
    pred=blended(b,x,restore())['smoothed']
    pixels=hashlib.sha256()
    output=[];lat=[];post=[];base=[]
    for j,(_,args,r,q)in enumerate(scanlog(i)):
        pixels.update(args[0].tobytes())
        t=time.perf_counter_ns()
        p=model.predict(args)
        lat.append((time.perf_counter_ns()-t)*1.e-6);post.append(model.extra)
        base.append(model.raw);output.append(p)
        if j%400==0:emit(i,j,round(lat[-1],2))
    output=np.asarray(output)
    assert pixels.hexdigest()==get('record'+str(i))['pixels']
    diff=abs(output-pred).max();same=np.array_equal(output[:,6],pred[:,6])
    delta=abs(np.array(base)-b['p']).max()
    assert diff<.00001 and same and delta<.000002
    a,f=cumulative(b,pred);v,g=cumulative(b,output)
    assert f==g and f['ok']
    native=abs(a-v).max();assert native<.00001
    assert np.array_equal(b['p'][:,6][:x['pick']+1],output[:x['pick']+1,6])
    lat=np.asarray(lat);post=np.asarray(post)
    obs=dict(n=len(lat),pixels=pixels.hexdigest(),inputs=INP[i],log=HASH[i],base=delta,stream=diff,jaw_same=same,native=native,
           dispatch=f,warm_ms=np.percentile(lat[1:],[50,95,99,100]),post_ms=np.percentile(post,[50,95,99,100]),
           after_grasp_ms=np.percentile(post[x['pick']+1:],[50,95,99,100]),initial_ms=lat[0],
           all_over_150=int(np.sum(lat>150)),candidate=digest(output),vector=digest(pred))
    emit('verified',i,diff,native,f,obs['warm_ms'])
    out('release_forward_'+str(i),obs)
    return obs
def main():
    init();pkg=equipment();r=get('consistency')
    assert r['wins'] and r['package']==pkg['package']
    if sys.argv[1]=='predict':
        mdl=OfflinePredictor()
        rec=[audit_frames(i,mdl)for i in range(3)]
        assert state()['config']==get('audit')['config']and hashes()==get('audit')['artifacts']
        out('release_forward',dict(package=pkg['package'],records=rec,memory_mib=torch.cuda.max_memory_reserved()/2**20))
    elif sys.argv[1]=='score':
        recordings(blended,Place,'release','chosen')
        projection(combine_residual,'release','release')
    else:raise ValueError('predict or score')
    emit('DONE')
if __name__=='__main__':main()
