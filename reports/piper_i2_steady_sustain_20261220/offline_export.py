"""Package an offline-only observation-to-decision module and replay every step.
The two arm experts are resolved by content, without updating a live profile.
"""
from candidate import *
from staged_replay import archive,ARMS,select_targets,changes
class Delta(nn.Module):
    def __init__(self,m):
        super().__init__()
        self.correction=m
    def forward(self,x,stage,t,state,route,raw):
        dx=correction(self.correction.step(x,stage),state)
        z=torch.stack([raw[:,0]+dx,raw[:,1],raw[:,2]],1)
        goal=apply(z.argmax(1),state[:,0],route)
        return advance(state,goal,t,x[:,-1]*1.e3),route,z
class Jaw(nn.Module):
    def __init__(self,r,delta):
        super().__init__()
        self.parent=r.teacher
        self.delta=delta
    def forward(self,x,stage,t,state):
        _,route,raw=self.parent(x,stage,t,state)
        return self.delta(x,stage,t,state,route,raw)
class Offline:
    def __init__(self,model):
        self.model=model.eval()
        self.state=torch.zeros((1,52),device='cuda')
        self.x=torch.zeros(1,4158,device='cuda')
        self.f=torch.zeros(1,149,device='cuda')
        self.t=torch.zeros(1,device='cuda')
        self.reset()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.jit.optimized_execution(False):
            with torch.cuda.stream(stream):
                for _ in range(4):self.fn()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):self.values=self.fn()
    def reset(self):
        self.state.zero_();self.state[:,0].fill_(2.)
        self.transferred=False
    def fn(self):return self.model(self.x,self.f,self.t,self.state)
    def predict(self,x,f,t,steady,sustain):
        self.x.copy_(x);self.f.copy_(f);self.t.copy_(t)
        self.graph.replay()
        state,stage,z=self.values
        self.state.copy_(state)
        code=int(state[0,0])
        self.transferred=self.transferred or code==0
        return (sustain if self.transferred else steady),float(WIDTH[code]),z[0].clone()
@torch.inference_mode()
def run():
    seed()
    meta=audit()
    m=final()
    policy=Delta(m).eval().requires_grad_(False)
    sample=archive(0)
    inputs=[sample[k][:1].cuda()for k in ('x','stage','t')]+[torch.zeros(1,52,device='cuda')]
    inputs[-1][:,0]=2
    r=ContextReplay()
    with torch.jit.optimized_execution(False):
        base,route,raw=r.teacher(*inputs)
    inputs.extend([route,raw])
    dest=D/'retain_step.pt'
    if not dest.exists():
        tr=torch.jit.trace(policy,tuple(inputs),check_trace=True).eval()
        tmp=dest.with_suffix('.building')
        tr.save(str(tmp))
        torch.jit.load(str(tmp),map_location='cuda').eval()
        tmp.replace(dest)
    engine=Offline(Jaw(r,torch.jit.load(str(dest),map_location='cuda')))
    eager=Offline(Jaw(r,policy))
    fixed=read(D/'final_fixed.json')
    db=load(D/'final_fixed_private.pt')
    assert sha(D/'final_fixed_private.pt')==fixed['raw']
    verified=[]
    for i,rec in enumerate(fixed['replay']):
        b=archive(i)
        x,f,t=map(go,[b['x'],b['stage'],b['t']])
        engine.reset();eager.reset()
        out=[]
        for j in range(len(x)):
            a,w,z=engine.predict(x[j:j+1],f[j:j+1],t[j:j+1],b['steady'][j],b['sustain'][j])
            ao,wo,zo=eager.predict(x[j:j+1],f[j:j+1],t[j:j+1],b['steady'][j],b['sustain'][j])
            assert wo==w and torch.equal(a,ao)
            out.append((a,w,z,zo))
        arms=torch.stack([a[0]for a in out]).numpy()
        w=np.asarray([a[1]for a in out])
        z=torch.stack([a[2]for a in out])
        assert changes(w)==rec['new']['changes']
        assert np.array_equal(select_targets('refined',b,w),arms)
        assert np.array_equal(db[str(i)+'_new_w'].numpy(),w)
        residual=float((z[:,0]-z[:,1:].amax(1)-db[str(i)+'_new_margin'].cuda()).abs().max())
        single_error=float((z-torch.stack([a[3]for a in out])).abs().max())
        assert single_error<.001
        assert torch.isfinite(z).all()
        verified.append(dict(n=len(w),arm_diff=0,goal_diff=0,batch_margin_error=residual,single_export_error=single_error))
        print(i,len(w),round(residual,7),single_error,flush=True)
    total=sum(a['n']for a in verified)
    assert total==2161 and audit()==meta
    files={str(p.relative_to(O)):sha(p) for p in (STEADY,SUSTAIN,A23,dest,D/'retain_best.pt')}
    export=dict(name='I2-Steady1440-Sustain1560-Retain15',pick=read(D/'final_pick.json')['pick'],model_meta=meta,
        status='offline_only',files=files,gripper='pika_usb17',widths=[5,30,55],duration=30,
        transfer='first predicted drawer close, same decision',verification=verified,n=total,
        frozen_residual_step=sha(dest),code=sha(Path(__file__)))
    assert export['pick']['tag']=='retain' and export['pick']['epoch']==15
    save('offline_bundle.json',export)
    print('PASS EXPORT',total)
if __name__=='__main__':run()
