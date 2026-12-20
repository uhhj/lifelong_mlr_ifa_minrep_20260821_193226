"""Natural and perturbed windows, training-only labels and validation metrics."""
from latent import *

def g(x):
    return torch.as_tensor(x,device='cuda')
def cat(items):
    return torch.cat(items,0)
def rawhead(head,z):
    out=[head.forward_fn(block)for block in z.split(512)]
    return [cat(list(v))for v in zip(*out)]
def modal(mu,logits):
    return mu.gather(1,logits.argmax(1)[:,None,None].expand(-1,1,mu.shape[-1]))[:,0]

class Bank:
    def __init__(self,sp,head):
        zf=OUT/(sp+'_latent.pt')
        assert sha(zf)==read(OUT/(sp+'_latent.json'))['sha']
        b=load(zf);d=index(sp)
        assert b['source_hash']==sig(d['ids'])
        a=numpy(b['ids'])
        self.z=cat([b['z']]+[x['z'] for x in b['aug']]).cuda()
        self.n=len(b['z']);self.napp=len(a)
        n=self.n
        core=np.r_[np.arange(n),np.tile(a,6)]
        self.nat=g(core)
        self.group=g(d['group'][core])
        self.phase=g(d['phase'][core])
        self.kind=g(np.r_[np.zeros(n,np.int64),np.repeat(np.arange(1,7),len(a))])
        self.partner=g(np.r_[np.arange(n),np.tile(numpy(b['near']),6)])
        assert torch.all(self.group[self.partner]==self.group)
        assert (self.phase[self.partner[n:]]>=4).all()
        q=d['q'][core,:6]
        off=np.concatenate([np.zeros((n,6),'f')]+[numpy(x['offset'])for x in b['aug']])
        self.q=q+off
        self.off=g(off);self.u=g(U[:6]).float()
        self.goal=g(d['u'][core,:6]-q).float()
        q0=np.load(C/'state.npy')
        gap=np.load(C/'gap_after.npy')
        good=(~gap[d['end'][:,None]+np.arange(3)].astype(bool)).all(1)
        lead=q0[d['end']+3,:6]-d['q'][:,:6]
        self.future=g(np.where(good[:,None],lead,(d['u']-d['q'])[:,:6])[core]).float()
        self.j=g(jacobian(self.q)).float()
        self.depth=g(fk(q)[0][:,1]).float()
        self.spatial=g(fk(self.q)[0]-fk(q)[0]).float()
        self.clean=np.arange(n)
        self.xyz=fk(self.q)[0]
        self.target_xyz=fk(d['u'][core,:6])[0]
        self.stage_end=g(d['end'][core]-d['edge'][core,0])
        self.final_edge=g(d['end'][core]-d['edge'][core,4])
        with torch.no_grad():
            mu,sd,logits=rawhead(head,self.z)
            self.base=modal(mu,logits)[:,:6]*self.u
            self.bmode=logits.argmax(-1)
            self.blog=logits
            self.bmean=mu[:,:,:6]
        self.valid=(self.phase==0)&(self.stage_end<-4)
    def pool(self,subset):
        natural=(self.kind==0)&(self.group<subset)
        near=natural&self.valid
        other=natural&(self.phase>0)
        last=natural&((self.final_edge>=-12)&(self.final_edge<15))
        aug=(self.kind>0)&(self.group<subset)&self.valid
        return [torch.where(mask)[0]for mask in (near,aug,other,last,natural)]
    def labels(self,strength):
        # Feedback displacement targets remove some instantaneous master lead.
        # Training only. The deployment decoder remains the standard GMM argmax.
        learn=.58*self.goal+.42*self.future
        path=learn-strength*self.off
        target=torch.where(self.valid[:,None],path,.86*self.base+.14*self.goal)
        return target

def metrics(pred,b):
    dx=fk(b.q+pred)[0]-b.xyz
    y=numpy(b.goal)
    actual=b.target_xyz-b.xyz[numpy(b.nat)]
    err=abs(np.rad2deg(pred-y))
    ph=numpy(b.phase)
    plain=numpy(b.kind)==0
    near=plain&numpy(b.valid)
    before=near&(numpy(b.depth)>=60)&(numpy(b.depth)<=110)
    s=near&(numpy(b.depth)>=120)&(numpy(b.depth)<=180)
    synt=(~plain)&numpy(b.valid)
    overshoot=synt&(numpy(b.spatial[:,0])>11)&(numpy(b.depth)>=120)&(numpy(b.depth)<=180)
    yaw=synt&(numpy(b.off[:,5])>np.deg2rad(7))&(numpy(b.depth)>65)
    neg=synt&(numpy(b.spatial[:,0])<-11)&(numpy(b.depth)>=120)&(numpy(b.depth)<=180)
    mid=plain&(ph>0)
    last=plain&(numpy(b.final_edge)>=0)&(numpy(b.final_edge)<15)
    late=last&(actual[:,2]>5.)
    mean=lambda a:float(np.mean(a,dtype=np.float64))
    # Endpoint errors are nominal kinematic errors, distinct from task success.
    ratio=lambda arr:float(np.mean(arr,dtype=np.float64))
    v=dict(n=int(plain.sum()),n_early=int(before.sum()),n_approach=int(near.sum()),
        n_out=int(overshoot.sum()),n_in=int(neg.sum()),n_rot=int(yaw.sum()),n_late=int(late.sum()),
        total_deg=mean(err[plain]),approach_deg=mean(err[near]),late_deg=mean(err[mid]),
        j46_deg=mean(err[near][:,[3,5]]),j6_positive=ratio(pred[before,5]>0),
        j6_early_deg=mean(np.degrees(pred[before,5])),app_mm=mean(np.linalg.norm((dx-actual)[near],axis=1)),
        xz_mm=mean(np.linalg.norm((dx-actual)[s][:,[0,2]],axis=1)),
        app_lift=ratio(dx[s,2]>5.),app_y=ratio(dx[s,1]>0),
        late_lift=ratio(dx[late,2]>5),late_y=ratio(dx[late,1]<0),
        overshoot_x=ratio(dx[overshoot,0]<0),overshoot_down=ratio(dx[overshoot,2]<0),
        overshoot_y=ratio(dx[overshoot,1]>0),overshoot_lift=ratio(dx[overshoot,2]>5.),
        opposite_x=ratio(dx[neg,0]>0),roll_correction=ratio(pred[yaw,5]<0),
        synthetic_mm=mean(np.linalg.norm(dx[synt]-(actual-.32*numpy(b.spatial))[synt],axis=1)),
        return_deg=mean(err[plain&(ph>=4)]),pull_deg=mean(err[plain&(ph==1)]),
        per_phase_deg=[mean(err[plain&(ph==k)])for k in range(6)])
    return v
def score(v):
    # Score defined on held-out demos alone. No field observations used.
    return (v['approach_deg']+v['j46_deg']+.09*v['app_mm']+v['total_deg']+
        2.5*v['late_deg']+.10*v['synthetic_mm']+
        1.8*(1-v['overshoot_x'])+.75*(1-v['opposite_x'])+
        .75*(1-v['roll_correction'])+1.25*v['overshoot_lift']+
        1.0*(1-v['overshoot_down'])+1.25*(1-v['overshoot_y'])+
        1.25*(1-v['late_lift'])+1.5*v['app_lift']+1.-v['app_y'])
@torch.no_grad()
def evaluate(head,b):
    pred=rawhead(head,b.z)
    v=metrics(numpy(modal(pred[0],pred[2])[:,:6]*b.u),b)
    v['score']=score(v)
    return v
