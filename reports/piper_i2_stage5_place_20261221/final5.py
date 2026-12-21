"""Frozen fifth-stage adapter and chronological replay, strictly offline.
It exposes predictions only. It neither opens devices nor writes to the console."""
from history5 import *
from package5 import Five,BUNDLE
from observed5 import HASH,INP
from transport5 import split_goal
KEY='quiet2100_eight'
def seal():
    assert get('bundle')['package']==sha(D/(BUNDLE+'.pt'))
    payload=unpack(D/(BUNDLE+'.pt'))
    assert payload['hashes']==hashes() and payload['stage']==state()
    assert payload['choice']['sha']==get('choice')['sha']
    filt=get('joint_val')['val']['spec'];est=get('history_val')
    assert est['head']==sha(D/'choice.json') and est['motion']==sha(D/'joint_val.json')
    payload.update(smoother=filt,velocity=est['best']['spec'],history=sha(D/'history_val.json'))
    dst=D/(KEY+'.pt')
    assert not dst.exists()
    sig=put(KEY,payload)
    out('sealed',dict(head=payload['choice']['sha'],step=payload['choice']['step'],package=sig,
        parent=get('bundle')['package'],base=payload['hashes'],status='offline',settings=payload['stage']['settings'],
        size=dst.stat().st_size,selection=est['head'],filter=est['motion'],history=sha(D/'history_val.json'),
        source={f:sha(D/f)for f in ['final5.py','stage5.py','history5.py','joint5.py','skill5.py','stream5.py','package5.py']}))
class Final(Online):
    def __init__(self):
        f=D/(KEY+'.pt');assert sha(f)==get('sealed')['package']
        v=unpack(f);self.mat=np.asarray(v['velocity']['coef'])
        n=Skill(np.zeros(248,'f'),np.ones(248,'f'),v['vision'],.23)
        n.load_state_dict(v['net'],strict=True)
        n.eval().requires_grad_(False)
        assert v['compress']==sha(J/'compression.pt')
        super().__init__(n,v['smoother'],v['prior'])
    def reset(self):
        super().reset();self.filter=Joint(self.spec)
    @torch.inference_mode()
    def step(self,arr,wrist,x,core,scores,active,alpha,q):
        u=np.array(arr,float,copy=True);q=np.asarray(q,float)[:6]
        if self.last==5 and u[6]==55 and self.goal is None:self.hand=pose(q[None])[0]
        self.last=u[6]
        if self.goal is not None:
            h=history(x)
            both=np.concatenate([h[0,[0,4,7],:6],history_view(h,self.mat)[0],np.asarray(core)[None]])
            tr=pose(both);past=tr[:6].reshape(2,3,6)
            low=flow_input(torch.from_numpy(x),self.norm)
            vis=np.c_[low,vis_input(wrist)[None]]
            f=pack_input(past,np.repeat(h[:,:,6],2,0),np.tile(self.goal,(2,1)),
                np.tile(tr[-1]-tr[2],(2,1)),np.tile(scores,(2,1)),np.array([self.c]*2),np.repeat(vis,2,0))
            arms,logits=self.net(torch.from_numpy(f))
            # Same categorical decision under the original measured features.
            d,c,s=decide(arms[1:2],logits[:1])
            self.prob=s[0].numpy();self.c=int(c[0])
            a=decode(h[:,-1,:6],d.numpy())[0]
            u[:6]+=(alpha if active else 1.)*(a-np.asarray(core));u[6]=MM[self.c]
        elif active and u[6]==30:self.goal=anchored(self.hand,self.anchors)
        if active:self.active=True
        if self.active:u[:6]=self.filter.apply(q,u[:6])
        return u
class Pipeline(Five):
    def __init__(self):
        self.model=Handoff(cfg)
        self.candidate=Final()
        self.reset()
def final_output(b,x,net):
    return combine(b,x,net,get('joint_val')['val']['spec'],get('history_val')['best']['spec'])
def audit(i,model):
    b=cached(i);x=field_data(b);v=final_output(b,x,restore());p=v['smoothed']
    assert np.array_equal(p[:,6],np.load(D/f'counter{i}.npz')['final'][:,6])
    model.reset();raw=[];fresh=[];tim=[];cost=[];pixels=hashlib.sha256()
    for j,(_,args,r,u)in enumerate(scanlog(i)):
        pixels.update(args[0].tobytes())
        t=time.perf_counter_ns();a=model.predict(args)
        tim.append((time.perf_counter_ns()-t)*1.e-6)
        cost.append(model.extra)
        fresh.append(a);raw.append(model.raw)
        if j%400==0:emit(i,j,round(tim[-1],2))
    fresh=np.array(fresh);tim=np.asarray(tim)
    assert pixels.hexdigest()==get('record'+str(i))['pixels']
    bdiff=np.max(abs(np.asarray(raw)-b['p']));dd=np.max(abs(fresh-p))
    u,f=cumulative(b,fresh);y,f1=cumulative(b,p)
    mm=bool(np.array_equal(fresh[:,6],p[:,6]))
    assert bdiff<.000002 and mm and dd<.00001 and f==f1
    er=abs(u-y).max()
    assert er<.00001
    ans=dict(n=len(tim),pixels=pixels.hexdigest(),inputs=INP[i],log=HASH[i],base=bdiff,stream=dd,jaw_same=mm,
             native=er,dispatch=f,warm_ms=np.percentile(tim[1:],[50,95,99,100]),post_ms=np.percentile(cost,[50,95,99,100]),
             initial_ms=tim[0],all_over_150=int(np.sum(tim>150)),candidate=digest(fresh))
    emit('result',i,bdiff,dd,er,mm,f,ans['warm_ms'])
    out('sealed_forward_'+str(i),ans)
    return ans
def main():
    init()
    if not (D/'sealed.json').exists():seal()
    model=Pipeline()
    v=[audit(i,model)for i in range(3)]
    assert hashes()==get('audit')['artifacts']and state()['config']==get('audit')['config']
    out('final_forward',dict(records=v,package=get('sealed')['package'],memory_mib=torch.cuda.max_memory_reserved()/2**20))
    emit('DONE')
if __name__=='__main__':main()
