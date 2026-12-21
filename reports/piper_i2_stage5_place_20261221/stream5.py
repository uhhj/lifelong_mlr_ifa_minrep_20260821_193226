"""Offline composition of the existing four experts with an independent place skill.
All stage transitions use the existing JointView grasp event or the learned outputs.
No actuator, camera or bus objects are created."""
from eval5 import *
from observed5 import cached,events,scanlog,Handoff
from adaptive5 import Adaptive,dispatch,summarize
from jitter5 import energy
from i1_native_can import bounded_i1_target
from bus import TargetGuardFault
def history(x):
    h=x[:,-56:].reshape(-1,8,7).astype(float)
    h[:,:,6]*=1000.
    return h
def travel(q):
    return pose(q[:,[0,4,7],:6].reshape(-1,6)).reshape(-1,3,6)
def anchors(u):
    pick=next(i for i in np.flatnonzero(u['jointview'])if u['p'][i,6]==30)
    w=u['p'][:,6]
    hand=next(i for i in range(pick,0,-1)if w[i]==55 and w[i-1]==5)
    return int(hand),int(pick)
def anchored(h,g):
    assert g['cols']==[1]
    return predict(g,h)
def inputs(u,q,vis):
    h,pick=anchors(u)
    past=travel(q)
    g=anchored(past[h,-1],get('center')['fit'])
    n=len(q)
    obj=dict(hist=past,w=q[:,:,6],goal=np.tile(g,(n,1)),base=pose(u['core'])-past[:,-1],jaw=u['jaw'],vis=vis,
        hand=h,pick=pick,q=q)
    return obj
def field_data(b):
    low=flow_input(torch.from_numpy(b['x']),unpack(J/'compression.pt'))
    vis=np.c_[low,np.stack([vis_input(z)for z in b['scene'][:,1]])]
    return inputs(b,history(b['x']),vis)
def smooth_stream(u,p,spec):
    obj=Adaptive(spec);v=p.copy()
    start=int(np.flatnonzero(u['jointview'])[0])
    for j in range(start,len(v)):
        v[j,:6]=obj.apply(u['q'][j],p[j])
    return v
def composed(u,x,net,stability):
    pick=x['pick'];n=len(u['p']);ix=np.arange(pick+1,n)
    tab=prior_table(net,feature(x))
    d,c,s=autoreg(tab,ix)
    p=u['p'].copy()
    alt=decode(x['q'][ix,-1,:6],d)
    blend=np.where(u['jointview'][ix],u['blend'][ix],1.)
    p[ix,:6]+=blend[:,None]*(alt-u['core'][ix])
    p[ix,6]=MM[c]
    assert np.isfinite(p).all()
    smooth=smooth_stream(u,p,stability)
    return dict(unsmoothed=p,smoothed=smooth,probs=s,delta=d,ix=ix)
class Online:
    """Only one frozen observation and previously produced outputs are read at a time."""
    def __init__(self,net,spec,prior):
        self.net=net;self.spec=spec;self.anchors=prior
        self.norm=unpack(J/'compression.pt')
        self.reset()
    def reset(self):
        self.filter=Adaptive(self.spec)
        self.last=None;self.hand=None;self.active=False;self.goal=None
        self.c=0;self.prob=None
    @torch.inference_mode()
    def step(self,arr,wrist,x,core,scores,active,alpha,q):
        u=np.array(arr,float,copy=True)
        q=np.asarray(q,float)[:6]
        if self.last==5 and u[6]==55 and self.goal is None:self.hand=pose(q[None])[0]
        self.last=u[6]
        if self.goal is not None:
            h=history(x)
            past=travel(h)
            low=flow_input(torch.from_numpy(x),self.norm)
            v=np.c_[low,vis_input(wrist)[None]]
            feat=pack_input(past,h[:,:,6],self.goal[None],pose(np.asarray(core)[None])-past[:,-1],np.asarray(scores)[None],np.array([self.c]),v)
            d,c,s=forward(self.net,feat)
            self.prob=s[0];self.c=int(c[0])
            a=decode(h[:,-1,:6],d)[0]
            u[:6]+=(alpha if active else 1.)*(a-np.asarray(core))
            u[6]=MM[self.c]
        elif active and u[6]==30:
            self.goal=anchored(self.hand,self.anchors)
        if active:self.active=True
        if self.active:u[:6]=self.filter.apply(q,u[:6])
        return u
def one_steps(b,p):
    # Independent single decisions from the observed previous target. Never stitched as a rollout.
    prior=np.vstack([b['initial'],b['sent'][:-1]])
    dt=np.diff(b['t'],prepend=0.)
    y=[]
    for i,v in enumerate(p):
        target=bounded_i1_target(v.tolist(),b['meas'][i].tolist(),prior[i].tolist(),dt[i],b3_tracking=True,arm_only=True)
        y.append(target+[v[6]])
    return np.array(y)
def cumulative(b,p):
    try:
        u=dispatch(b,p)
        return u,dict(ok=True,n=len(u))
    except TargetGuardFault as ex:
        j=ex.step
        z=dispatch(b,p[:j])
        return z,dict(ok=False,n=j,fault=str(ex))
def variant(sp):
    b=bank(sp);u=prefix(sp)
    for e,ix in enumerate(episodes(b)):
        v={k:r[ix] for k,r in u.items()};q=b['q'][ix];v['q']=v['pose']
        t=(b['stamp'][ix]-b['stamp'][ix[0]])*1.e-9;v['t']=t
        x=inputs(v,q,v['visual'])
        yield e,v,x,ix
def restore():
    c=get('choice')
    assert c['sha']==sha(model_file(c['tag'],c['step']))
    return load_net(c['tag'],c['step'])
def algorithm(net):
    return Online(net,get('stability')['design'],get('center')['fit'])
def follow(seq,b):
    a=[];y=[]
    for i,v in enumerate(b['p']):
        args=(v,b['scene'][i,1],b['x'][i:i+1],b['core'][i],b['jaw'][i],b['jointview'][i],b['blend'][i],b['q'][i])
        t=time.perf_counter_ns()
        u=seq.step(*args)
        y.append((time.perf_counter_ns()-t)*1.e-6)
        a.append(u)
    return np.array(a),np.array(y)
if __name__=='__main__':
    init();state()
    n=restore()
    for i in range(3):
        b=cached(i)
        x=field_data(b)
        v=composed(b,x,n,get('stability')['design'])
        p=v['smoothed'];a,t=follow(algorithm(n),b)
        emit(i,x['pick'],x['goal'][0,:3].round(1),events(p[:,6],b['t']),np.max(abs(p-a)),cumulative(b,p)[1],np.percentile(t,[50,95]))
