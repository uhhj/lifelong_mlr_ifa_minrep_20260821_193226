"""Local kinematic supervision from independent historical prefixes."""
from windows import *
from support import ON,SHIFT,HOLD,PROBE,ROSTER

def database():
    meta=read(OUT/'support.json')
    assert meta['complete'] and [r['tag']for r in meta['items']]==ROSTER
    out={}
    for r in meta['items']:
        path=OUT/('ref_'+r['tag']+'.pt')
        assert sha(path)==r['export']
        rec=load(path)
        assert rec['hold']==r['held'] and rec['shift']==r['off_path']
        if rec['shift']:assert 'actual' not in rec
        out[r['tag']]=rec
    return out

def median_path(records):
    # Reference curves use only on-path training prefixes.
    grid=np.arange(40,215,dtype=float)
    curves=[]
    for tag in ON:
        a=records[tag];c=a['c']
        q=numpy(a['q'][:c,:6]).astype(float)
        x=fk(q)[0]
        # Soft local averages along Y avoid unstable nearest-frame choices.
        m=np.exp(-.5*((grid[:,None]-x[None,:,1])/3.)**2)
        m/=m.sum(1,keepdims=True)
        curves.append(m@q)
    return grid,np.median(curves,axis=0)
def reference(grid,curve,y):
    return np.stack([np.interp(y,grid,v)for v in curve.T],1)
def inverse(q,step):
    j=jacobian(q)
    weight=np.array([1.,1.,1.,125.,125.,125.])
    a=j*weight[None,:,None]
    v=(step*weight).reshape(-1,6,1)
    return np.linalg.solve(a.transpose(0,2,1)@a+np.eye(6)*12**2,a.transpose(0,2,1)@v)[...,0]

def residual(q,ref):
    x,r=fk(q)
    xx,rr=fk(ref)
    from scipy.spatial.transform import Rotation
    rot=Rotation.from_matrix(r.transpose(0,2,1)@rr).as_rotvec()
    return np.c_[xx-x,rot]

def corrective(q,grid,curve):
    xyz=fk(q)[0]
    y=xyz[:,1]
    qref=reference(grid,curve,y)
    error=residual(q,qref)
    advance=reference(grid,curve,y+5.5)
    speed=residual(qref,advance)
    # A bounded training target for far-away historical contacts. No inference
    # logic, pose limits, phase switching or clipping are added to the policy.
    amount=np.array([38,18,38,.45,.45,.45])
    correction=amount*np.tanh(error/amount)
    geometry=inverse(q,speed)
    offset=inverse(q,correction)
    return geometry,offset,error

class Supplemental:
    def __init__(self,db,hold,head):
        self.grid,self.curve=median_path(db)
        chunks=[];sets=[]
        for tag,a in db.items():
            if a['hold']!=hold:continue
            c=a['c']
            q=numpy(a['q'][:,:6]).astype(float)
            j=np.arange(len(q))
            z=a['z']
            # Labels for accepted prefixes are derived only from feedback and
            # the verified historical target. Stop at the first close command.
            future=np.minimum(j+3,len(q)-1)
            live=numpy(a['stamps'])
            valid=((live[future]-live)<155.e6)&(future==j+3)
            if a['shift']:
                v,o,e=corrective(q,self.grid,self.curve)
                role=np.full(len(q),2)
            else:
                obs=numpy(a['actual'])[:,:6]-q
                lead=q[future]-q
                v=np.where(valid[:,None],.56*lead+.44*obs,obs)
                e=residual(q,reference(self.grid,self.curve,fk(q)[0][:,1]))
                o=np.zeros_like(v)
                role=np.where(j<c-3,0,1)
                if len(q)>400:
                    edge=np.flatnonzero(np.diff(numpy(a['actual'])[:,6])!=0)+1
                    if len(edge)>=4:
                        # Late phase examples anchor the original output. Never
                        # assume all long historical episodes ended successfully.
                        role[edge[3]:]=3
            chunks.append(z)
            sets.append((q,v,o,e,role,np.repeat(int(tag),len(q))))
        z=cat(chunks).cuda()
        q,v,o,e,r,t=map(np.concatenate,zip(*sets))
        self.q=q;self.z=z;self.error=e;self.role=r;self.tags=t
        self.v=g(v).float();self.o=g(o).float();self.j=g(jacobian(q)).float()
        self.kind=g(r)
        self.x=fk(q)[0]
        with torch.no_grad():
            mu,sd,l=rawhead(head,z)
            self.mean=mu[:,:,:6]
            self.logits=l
            self.base=modal(mu,l)[:,:6]*g(U[:6]).float()
    def target(self,gain):
        return torch.where(((self.kind==0)|(self.kind==2))[:,None],self.v+gain*self.o,self.base)

def tracking(pred,ds):
    x=ds.x
    delta=fk(ds.q+pred)[0]-x
    angle=np.degrees(pred)
    on=ds.role==0
    early=on&(x[:,1]>=65)&(x[:,1]<=110)
    contact=on&(x[:,1]>=145)&(x[:,1]<=182)
    off=ds.role==2
    turn=off&(x[:,1]>=105)&(ds.error[:,0]<-10)&(ds.error[:,2]<-5)
    shift=off&(ds.error[:,0]<-10)
    base=ds.role==3
    gt=numpy(ds.v)
    gd=fk(ds.q+gt)[0]-x
    ref=numpy(ds.base)
    def mm(v):return float(np.mean(v,dtype=np.float64))
    def err(t):return np.linalg.norm((delta-gd)[t],axis=1)
    def rate(ix,k):return mm(k[ix])
    return dict(counts=np.bincount(ds.role,minlength=4).tolist(),turn_n=int(turn.sum()),shift_n=int(shift.sum()),
        early_count=int(early.sum()),n_on=int(on.sum()),contact_count=int(contact.sum()),
        j6pos=rate(early,pred[:,5]>0),j6deg=mm(angle[early,5]),
        j46err=mm(abs(np.degrees((pred-gt)[early][:,[3,5]]))),
        on_mm=mm(err(on)),contact_mm=mm(err(contact)),contact_down=rate(contact,delta[:,2]<0),
        on_forward=rate(on,delta[:,1]>0),contact_lift=rate(contact,delta[:,2]>5),
        turn_lift=rate(turn,delta[:,2]>5),turn_x=rate(turn,delta[:,0]<0),
        turn_down=rate(turn,delta[:,2]<0),turn_forward=rate(turn,delta[:,1]>0),
        turn_all=rate(turn,(delta[:,0]<0)&(delta[:,2]<0)&(delta[:,1]>0)),
        shift_x=rate(shift,delta[:,0]<0),
        late_distill_deg=mm(abs(np.degrees((pred-ref)[base]))),
        late_drift_mm=mm(np.linalg.norm((fk(ds.q+ref)[0]-x-delta)[base],axis=1)),
        contact_goal_mm=np.mean(delta[contact],axis=0).tolist(),
        turn_goal_mm=np.mean(delta[turn],axis=0).tolist())

def criterion(v,d):
    # Only original validation demonstrations and a separate set of earlier
    # observations enter this score. No score from the three audit logs enters it.
    return (v['total_deg']+v['approach_deg']+v['late_deg']+v['j46_deg']*.6+
        .10*v['app_mm']+v['app_lift']+1.-v['late_lift']+
        .18*d['on_mm']+.12*d['contact_mm']+.35*d['j46err']+
        1.8*(1-d['turn_all'])+.6*(1.-d['turn_down'])+
        1.-d['shift_x']+1.0*(1.-d['contact_down'])+d['contact_lift']+
        .7*d['j6pos']+d['turn_lift']+.65*d['late_distill_deg']+
        .045*d['late_drift_mm']+.3*(1-v['overshoot_x']))
