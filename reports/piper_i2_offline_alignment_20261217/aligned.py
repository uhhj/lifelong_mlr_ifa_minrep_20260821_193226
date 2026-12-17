"""Offline I2 residual policy. No interface to actuator or live sensors."""
from common import *
from scipy.special import expit, softmax
from scipy.optimize import minimize

def contact_design(v,width):
    # RBF width coordinates and a compressed spatial wrist silhouette.
    pad=v[:,:330].reshape(-1,5,3,11,2).mean((2,4)).reshape(len(v),-1)
    enc=np.exp(-.5*((width[:,None]-np.arange(0,81,5))/5.)**2)
    return np.c_[np.ones(len(v)),2*enc,pad,v[:,330:348]*.4]

def geometry(v,width,xyz):
    return np.c_[contact_design(v,width), (xyz-[210,190,30])/[35,40,22]]

def fit_aux(v,q,stage,ix):
    rng=np.random.default_rng(1217)
    x=fk(q[:,:6])[0]
    pre=np.flatnonzero(stage==0)
    pick=np.flatnonzero(stage==2)
    # Counterfactual misses: empty jaws and closing while displaced in height.
    miss=rng.choice(pre,size=len(pick))
    lifted=x[pick].copy()
    lifted[:,2]+=rng.uniform(30,90,len(pick))
    extra=np.vstack([geometry(v[pick],rng.uniform(4,9,len(pick)),x[pick]),
                     geometry(v[miss],rng.uniform(4,42,len(pick)),x[miss]),
                     geometry(v[pick],q[pick,6],lifted)])
    def fit(design,labels,weight):
        def loss(w):
            z=design@w
            return (weight*(np.logaddexp(0,z)-labels*z)).sum()+w@w, design.T@(weight*(expit(z)-labels))+2*w
        opt=minimize(loss,np.zeros(design.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':400})
        assert opt.success,opt.message
        return opt.x
    src=np.flatnonzero(stage<4)
    base=geometry(v,q[:,6],x)
    design=np.vstack([base[src],extra,geometry(v[pick],rng.uniform(49,71,len(pick)),x[pick])])
    contact=fit(design,np.r_[stage[src]==2,np.zeros(len(extra)+len(pick))],np.ones(len(design)))
    # Eight independent time offsets. Extra weight on both sides of closure onset.
    ids=np.flatnonzero(stage<3)
    target=np.zeros((len(state),8))
    wt=np.ones(len(state))
    for m in marks:
        if m['split']!='train':continue
        j=np.arange(m['start'],m['release'])
        dt=j[:,None]+np.arange(8)
        target[j]=(dt>=m['close'])&(dt<m['release'])
        wt[j]+=3*np.exp(-.5*((j-m['close'])/9.)**2)
    # A closed fist during placement or pushing is not a handle grasp.
    other=np.flatnonzero(stage>=3)
    distractor=geometry(v[other],rng.uniform(49,71,len(other)),x[other])
    extra=np.vstack([extra,distractor])
    z=np.vstack([base[ids],extra])
    weights=np.r_[wt[ix[ids]],np.full(len(extra),.35)]
    jaw=np.array([fit(z,np.r_[target[ix[ids],j],np.zeros(len(extra))],weights) for j in range(8)])
    return contact,jaw

def history_update(total,previous,contact,width,last):
    # Expected sustained contact from adjacent observations, without a binary test.
    return total+previous*contact*np.exp(-abs(width-last)/12.)

def fit_progress(ix,v,q,stage,coef):
    p=expit(geometry(v,q[:,6],fk(q[:,:6])[0])@coef)
    labels=[]
    feats=[]
    for m in marks:
        if m['split']!='train': continue
        ids=np.flatnonzero((ix>=m['start'])&(ix<m['stop']))
        for offset in range(8):
            prev=0.
            total=last=0.
            for a in ids[offset::8]:
                total=history_update(total,prev,p[a],q[a,6],last)
                prev,last=p[a],q[a,6]
                feats.append([1.,np.log1p(total)])
                labels.append(float(stage[a]>=3 or ix[a]>=m['pull50'] and stage[a]==2))
    x,y=np.array(feats),np.array(labels)
    def loss(w):
        z=x@w
        return (np.logaddexp(0,z)-y*z).sum()+w@w,x.T@(expit(z)-y)+2*w
    opt=minimize(loss,np.zeros(2),jac=True,method='BFGS')
    return opt.x

def fit():
    parts=[]
    transitions=np.zeros((8,8))
    for k,m in enumerate(marks):
        if m['split']!='train': continue
        ix=windows(m)
        st=phase(m,ix)
        np.add.at(transitions,(st,phase(m,ix+8)),1.)
        labels=phase(m,ix[:,None]+np.arange(8))
        closed=np.isin(labels,[1,2,4,5,7])
        # Give late alignment examples greater kernel mass.
        weight=1+1.5*np.exp(-.5*((ix-m['close']+6)/10.)**2)
        parts.append((ix,observed(m,ix),st,closed,weight))
    assert len(parts)==50
    ix,v,stage,closed,weight=map(np.concatenate,zip(*parts))
    x,r=fk(state[ix,:6])
    future=fk(state[ix[:,None]+np.arange(1,9),:6])[0]
    coef,aux=fit_aux(v,state[ix],stage,ix)
    progress=fit_progress(ix,v,state[ix],stage,coef)
    print("history",progress)
    mat=transitions/transitions.sum(1,keepdims=True)
    np.savez(root/'aligned.npz',v=v,ix=ix,stage=stage,x=x,r=r,
             width=state[ix,6],move=future-x[:,None],closed=closed,weight=weight,
             mat=mat,aux=aux,coef=coef,progress=progress)
    print(len(ix),np.bincount(stage),mat.round(3))

def inputs(key):
    if key.startswith('field'):
        src=np.load(root/(key+'.npz'))
        return src['ids'],src['state'],src['v']
    ix=np.load(root/f'old_{key}.npz')['ix']
    return ix,state[ix].astype(float),observed(marks[int(key)],ix)

def distance(a,b):
    return ((a*a).sum(1)[:,None]+(b*b).sum(1)-2*(a@b.T)).clip(min=0)

class Memory:
    def __init__(self):
        self.__dict__.update(dict(np.load(root/'aligned.npz')))
        self.pose=np.c_[self.x/[22,22,14],self.r.reshape(-1,9)/.32]
        self.indicator=np.eye(8)[self.stage]
        self.reset()

    def reset(self):
        self.prior=np.eye(8)[0]
        self.total=self.previous=self.last=0.

    def metrics(self,q,v):
        x,r=fk(q[:,:6])
        pose=np.c_[x/[22,22,14],r.reshape(-1,9)/.32]
        contact=expit(geometry(v,q[:,6],x)@self.coef)
        aux=expit(geometry(v,q[:,6],x)@self.aux.T)
        return (x,r,contact,aux,q[:,6],distance(pose,self.pose),
                distance(v[:,:348],self.v[:,:348])/2.8**2,
                distance(v[:,348:],self.v[:,348:])/2.4**2,
                ((q[:,None,6]-self.width)/14.)**2)

    def step(self,z,params):
        x,r,contact,aux,width,dpose,dw,dv,da=z
        wrist,correction,blend,vote=params
        self.total=history_update(self.total,self.previous,contact,width,self.last)
        self.previous,self.last=contact,width
        progress=expit(self.progress@[1.,np.log1p(self.total)])
        # Model outlying poses with a heavy-tailed phase likelihood.
        z2=dpose+wrist*dw+dv+da
        nearest=np.full(8,np.inf)
        np.minimum.at(nearest,self.stage,z2)
        score=-.5*(z2-nearest[self.stage])+np.log(self.weight)
        grasp=contact+(1-contact)*progress
        context=np.r_[1-progress,1-progress,grasp,np.repeat(progress,5)]
        # A learned transition prior and soft contact evidence. Every phase
        # retains support, including returns to alignment after failed contact.
        prior=.97*(self.prior@self.mat)+.03/8
        logp=np.log(prior)+np.log(context+1e-6)-5*np.log1p(nearest/10.)
        logp[2]+=np.log(.012+grasp)
        logp[0]+=np.log(.08+1-contact)
        logp[1]+=np.log(.2+1-contact)
        match=softmax(score+logp[self.stage])
        stage=match@self.indicator
        self.prior=stage
        # Continuous handoff, no minimum dwell, width cutoff or latch.
        post=stage[2]*grasp+stage[3:].sum()
        mean=(match@self.move.reshape(len(match),-1)).reshape(8,3)
        err=match@self.x-x
        precision=1/(1+err@err/42**2)
        world=mean+precision*correction*np.arange(1,9)[:,None]/8*err
        return dict(aux=aux,phase=stage,post=post,contact=contact,delta=world@r,
                    closed=match@self.closed,blend=blend,vote=vote)

    def infer(self,q,v,params):
        self.reset()
        return [self.step(z,params) for z in zip(*self.metrics(q,v))]

def fuse(row,front,back):
    a,p=front
    b,q=back
    alpha=row['post']
    rel=(1-alpha)*a+alpha*b
    rel[:,:3]+=row['blend']*(row['delta']-rel[:,:3])
    prob=(1-alpha)*p+alpha*q
    intent=prob[:,1:3].sum(1)
    aux=row['vote']
    front_vote=aux*row['aux']+(1-aux)*(.68*intent+.32*row['closed'])
    score=(1-alpha)*front_vote+alpha*(.92*intent+.08*row['closed'])
    # Binary argmax, same Pika targets as the source profile.
    binary=np.stack([1-score,score],1).argmax(1)
    labels=np.where(binary,1+prob[:,1:3].argmax(1),3*prob[:,[0,3]].argmax(1))
    return rel,labels

if __name__=='__main__':
    fit()
