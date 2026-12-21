"""Offline only. Combine frozen Handoff and the selected readout without installing or writing any policy."""
from transport5 import *
from observed5 import INP
BUNDLE='i2_quiet_stage5'
def bundle():
    v=get('choice')
    assert v['source']==sha(D/'audit.json') and v['anchors']==sha(D/'center.json') and v['stability']==sha(D/'stability.json')
    assert get('audit')['artifacts']==hashes()
    assert state()['config']==get('audit')['config']
    assert all(sha(D/(k+'.json'))==y for k,y in v['valid'].items())
    f=model_file(v['tag'],v['step']);assert sha(f)==v['sha']
    obj=unpack(f)
    payload=dict(net=obj['net'],vision=obj['vision'],choice=v,hashes=hashes(),prior=get('center')['fit'],
             smoother=get('stability')['design'],compress=sha(J/'compression.pt'),stage=state(),duration=30,mm=[5,30,55])
    assert not (D/(BUNDLE+'.pt')).exists()
    sig=put(BUNDLE,payload)
    meta=dict(head=v['sha'],step=v['step'],package=sig,profile=state(),base=hashes(),
             data=get('audit')['groups']['train']['demo'],validation=sha(D/'choice.json'),
             volume=(D/(BUNDLE+'.pt')).stat().st_size,parameters=sum(x.numel()for x in restore().parameters()))
    out('bundle',meta)
    return meta
def load_stream():
    f=D/(BUNDLE+'.pt');assert sha(f)==get('bundle')['package']
    p=unpack(f)
    net=Skill(np.zeros(248,'f'),np.ones(248,'f'),p['vision'],.23)
    net.load_state_dict(p['net'],strict=True)
    net.eval().requires_grad_(False)
    assert p['compress']==sha(J/'compression.pt')
    return Online(net,p['smoother'],p['prior'])
class Five:
    def __init__(self):
        self.model=Handoff(cfg)
        self.candidate=load_stream()
        self.reset()
    def reset(self):
        self.model.reset_history();self.candidate.reset()
        self.raw=None;self.last_goal=None
    @torch.inference_mode()
    def predict(self,args):
        self.raw=self.model.predict_window(*args)
        tr=self.model.trace
        assert tr['ready']and not tr['missing_state_indices']
        t=time.perf_counter_ns()
        x=self.model.first._input()[0][0].reshape(1,-1).detach().cpu().numpy()
        q=args[1]['q']
        p=self.candidate.step(self.raw,args[0][-1,1],x,tr.get('pick4_parent_target',self.raw[:6]),tr['jaw_logits'],
               tr['pick4_active'],tr.get('pick4_blend',0.),q)
        phase=tr['m6_stage']if self.candidate.prob is None else {30:5,55:6,5:7}[int(p[6])]
        code=split_goal(5 if p[6]<50 else 55,self.last_goal,phase,30)
        self.last_goal=code
        assert code==p[6]
        self.extra=(time.perf_counter_ns()-t)*1.e-6
        return p
def compare(f,i):
    f.reset();ref=cached(i)
    old=np.load(D/f'counter{i}.npz')['final']
    z=[];p=[];speed=[];post=[];pixels=hashlib.sha256()
    for j,(_,args,r,u)in enumerate(scanlog(i)):
        pixels.update(args[0].tobytes())
        t=time.perf_counter_ns()
        action=f.predict(args)
        speed.append((time.perf_counter_ns()-t)*1.e-6);post.append(f.extra)
        z.append(f.raw);p.append(action)
        if j%350==0:emit(i,j,round(speed[-1],3))
    speed=np.asarray(speed)
    v=np.asarray(p)
    base=float(np.max(abs(np.asarray(z)-ref['p'])))
    assert pixels.hexdigest()==get('record'+str(i))['pixels']
    diff=abs(v-old)
    eq=bool(np.array_equal(old[:,6],v[:,6]))
    native,result=cumulative(ref,v)
    emit('comparison',i,base,np.max(diff),eq,result)
    assert base<2.e-6 and diff.max()<1.e-5 and eq
    q=np.load(D/f'counter{i}.npz')['chrono']
    assert q.shape==native.shape
    d=abs(q-native).max()
    assert d<1.e-5
    warm=speed[1:]
    out0=dict(n=len(p),pixels=pixels.hexdigest(),inputs=INP[i],log=HASH[i],base=base,stream=diff.max(),jaw_same=eq,native=d,dispatch=result,
         warm_ms=np.percentile(warm,[50,95,99,100]),post_ms=np.percentile(post,[50,95,99,100]),initial_ms=speed[0],
         all_over_150=int(np.sum(speed>150)),warm_over_150=int(np.sum(warm>150)),candidate=digest(v))
    out('forward_'+str(i),out0)
    return out0
def main():
    init()
    if not (D/'bundle.json').exists():bundle()
    model=Five()
    report=[]
    for i in range(3):report.append(compare(model,i))
    meta=get('bundle')
    assert meta['profile']==state()and meta['base']==hashes()
    out('e2e',dict(package=meta['package'],records=report,memory_mib=torch.cuda.max_memory_reserved()/2**20))
    emit('DONE')
if __name__=='__main__':main()
