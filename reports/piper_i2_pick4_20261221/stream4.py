"""Offline one-window fourth phase. No device I/O, watchdog, start action or UI registration."""
from field4 import *
from vision4 import goal_uv,current_target,wrist
from features4 import semantic,xy
class Cursor:
    def __init__(self):
        self.reset()
    def reset(self):
        self.seen=False;self.done=False;self.used=False;self.last=2;self.post=False;self.pick_time=0.
    def route(self,code,part):
        if self.last==1 and code==2:self.done=True
        if code==0:self.seen=True
        if self.seen and self.last==2 and part in (3,4,5)and not self.done:self.used=True
        if code==0:self.used=False
        self.last=code
        self.active=self.used and not self.done
        if not self.active:self.post=False
        return self.active
class Stream:
    def __init__(self,net,cp,norm):
        self.net=net;self.cp=cp;self.norm=norm
        self.reset()
    def reset(self):
        self.c=Cursor();self.initial=None
    def feature(self,x,axes,prior,part,code,ct,h):
        cp=self.cp;norm=self.norm
        z=x.reshape(1,-1).cpu()
        t=(((semantic(z)-cp['mean'])/cp['scale'])@cp['mat']).numpy()
        q=z[0,-56:].numpy().reshape(8,7).astype(float)
        p=pose(np.vstack([q[0,:6],q[7,:6],axes]))
        vv=np.r_[p[1],p[1]-p[0],xy(ct[:2].reshape(1,2),norm)[0],xy(ct[2:4].reshape(1,2),norm)[0],
            ct[4],h,q[:,6]*1000,p[2]-p[1],prior,t[0],(part-3)/2.,float(code==1)]
        return torch.from_numpy(vv.astype('f')[None]),q[-1,:6]
    @torch.inference_mode()
    def step(self,x,tm,axes,prior,part,code,ct,h):
        c=self.c
        if not c.route(code,part):return np.asarray(axes),code,part,None
        f,q=self.feature(x,axes,prior,part,code,ct,h)
        age=float(tm)-c.pick_time if c.post else 0.
        z=self.net(f,torch.tensor([[age]],dtype=torch.float32))[0]
        if c.post:
            delta=z[6:12].numpy()
            blend=float(z[12].sigmoid())
            nxt=2 if z[14]>0 else 1
        else:
            delta=z[:6].numpy()
            blend=0.
            nxt=1 if z[13]>0 else 2
            if nxt==1:c.pick_time=float(tm)
        c.post=nxt==1
        proposed=decode(q[None],delta[None])[0]
        joint=(1.-blend)*proposed+blend*np.asarray(axes)
        return joint,nxt,4 if nxt==1 else part,z.numpy()
    def from_prefix(self,prior_model,pixels,prediction):
        tr=prior_model.trace
        if self.initial is None:self.initial=goal_uv(pixels[:,0],self.norm)
        x,_,tm,state=prior_model.first._input()
        ct=current_target(pixels[-1,0],self.initial,self.norm)
        h=wrist(pixels[-1,1])
        return self.step(x[0],float(tm[0]),prediction[:6],tr['jaw_logits'],int(tr['m6_stage']),int(state[0,0]),ct,h)
def readout():
    cp=load(D/'compression.pt')
    norm=dict(np.load(W/profile['cube_m3']['path']/'norm.npz'))
    return Stream(torch.jit.load(str(D/'pick4_jointview.pt'),map_location='cpu').eval(),cp,norm)
def export():
    seed(301,False);torch.set_num_threads(1)
    mod=final_model()
    w=D/'pick4_jointview.pt'
    net=torch.jit.script(mod)
    if not w.exists():net.save(str(w))
    return readout()
def packed(b,j):
    return b['x'][j],float(b['t'][j]),array(b['axes'][j]),array(b['raw'][j]),int(b['route'][j]),int(b['code'][j]),array(b['top'][j]).astype('f'),array(b['hand'][j])
def compare():
    m=export()
    results=[];ms=[]
    for i,d,b in samples():
        r=load(D/('fourth_%d.pt'%i))
        m.reset();actions=[];codes=[];owners=[];stages=[]
        for j in range(len(d['ep'])):
            t=time.perf_counter_ns()
            q,c,part,z=m.step(*packed(b,j))
            if z is not None:ms.append((time.perf_counter_ns()-t)/1.e6)
            actions.append(q);codes.append(c);owners.append(z is not None);stages.append(part)
        act=np.asarray(actions);owner=np.array(owners)
        assert np.array_equal(owner,d['active'])
        assert np.array_equal(act[~owner],d['base'][~owner])and np.array_equal(codes,array(r['code']))
        err=abs(act-array(r['axes']))
        assert np.max(err)<.00002,(i,np.max(err))
        # Replay a truncation from reset without any subsequent inputs.
        probe=np.flatnonzero(owner);n=int(probe[len(probe)//2]+1)if len(probe)else 7
        m.reset()
        for j in range(n):
            v=m.step(*packed(b,j));assert np.array_equal(v[0],act[j])and v[1]==codes[j]
        results.append(dict(trial=i+1,windows=len(actions),stage4=sum(owner),exact_prefix=int(sum(~owner)),
             max_rad=float(err.max()),max_fk_mm=float(np.max(radius(pose(array(r['axes']))[:,:3]-pose(act)[:,:3]))),jaw=True,causal_reset=n))
        log(results[-1])
    r=readj('locked_evidence')
    disk=D/'pick4_jointview.pt'
    info=dict(model=r['selected'],weights=r['sha'],stream=sha(disk),projection=sha(D/'compression.pt'),bytes=disk.stat().st_size,
              encoder=readj('audit')['encoder'],parents=readj('audit')['frozen'],settings=r['settings'],timing_cpu_ms=np.percentile(ms[5:],[50,95,99]),
              checks=results,installed=False)
    assert sum(x['windows']for x in results)==4074
    save('export4',info)
    log('PASS',info['timing_cpu_ms'])
if __name__=='__main__':compare()
