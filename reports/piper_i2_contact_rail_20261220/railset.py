"""Use the prior response kernel and train the existing seven-output head."""
from scaled_input import *
from response_data import xyz,Response,record,LIMITS
from short_response import samples,kernel
from actuation_data import prior
from objective_pull import make,state_safe

def mean(v):return float(np.asarray(v,dtype=float).mean())
def hash_arr(a):return hashlib.sha256(np.ascontiguousarray(numpy(a)).tobytes()).hexdigest()
def norms(v):return np.linalg.norm(v,axis=-1)

class Bank:
    h_roll=Response.h_roll
    h_predict=Response.h_predict
    h_metrics=Response.h_metrics
    h_draws=Response.h_draws
    def __init__(self,sp,base):
        self.sp=sp
        b=self.b=load_bank(sp)
        self.n=len(b['q'])
        self.q=numpy(b['h'][:,-1,:6]).astype(float)
        self.pose=gpu(self.q).float()
        self.width=numpy(b['h'][:,-1,6])
        self.loc=fk(self.q)[0]
        self.ty=ty=numpy(b['typ'])
        self.st=st=numpy(b['stage'])
        self.stage=gpu(st)
        self.src=gpu(ty)
        self.back=row=numpy(b['row'])
        self.age=numpy(b['age'])
        self.ok=numpy(b['valid']&b['ok'])[row]
        self.natural=ty<=MISSED
        self.standard=ty==REAL
        self.train=ty==FIELD
        self.held=(st==PULL)&self.ok
        self.empty=(st==FREE)&self.ok
        self.steady=self.held&(ty!=AUG_ON)
        self.pairs=self.held&(ty==AUG_ON)
        self.near=st==APP
        self.later=(st==LATE)|(st==EXIT)
        self.gap=(st==CLOSE)|(st==OPEN)
        self.tests=self.empty&(ty==EMPTY_REAL)
        self.u=gpu(U[:6]).float()
        self.seq=gpu(row)
        self.raw=gpu(cache_z(sp,'original'))
        self.qteacher=b['original'].cuda()
        with torch.no_grad():
            mu,_,l=rawhead(base,self.raw)
            self.before=modal(mu,l)[:,:6]*self.u
            self.mu=mu[:,:,:6]
            self.ref_logits=l
        self.before_mm=geom(self.q,self.q+numpy(self.before))
        self.true=fk(numpy(b['future']))[0]-self.loc[:self.n]
        self.z=self.raw
        self.target()
        self.histories()
    def select(self,name):
        self.z=self.raw if name=='original' else gpu(cache_z(self.sp,name))
        assert self.z.shape==self.raw.shape and torch.isfinite(self.z).all()
    def target(self):
        # Distill unmodified approach and later movement. For pull supervision
        # adopt a local horizontal direction instead of chasing a global height.
        q=self.q;row=self.back;ref=self.before_mm
        want=ref.copy()
        hold=self.held
        native=ref[row]
        x=self.loc
        truth=self.true[row]
        want[hold,0]=0.
        want[hold,2]=0.
        want[hold,1]=.9*native[hold,1]+.10*truth[hold,1]
        want[hold,3:]=.55*native[hold,3:]
        aug=hold&self.pairs
        want[aug,1]=.92*native[aug,1]-.08*6.
        near=self.near&(self.ty==AUG_NEAR)
        # Existing direction takes priority on an approach; use teacher at
        # this perturbed observation for genuine two-sided corrections.
        want[near]=ref[near]
        c=(self.st==CLOSE)&self.ok
        o=(self.st==OPEN)&self.ok
        want[c,0]*=.37;want[c,2]*=.25;want[c,1]=.68*ref[c,1]
        want[c,3:]*=.57
        want[o,:3]*=.18;want[o,3:]*=.34
        # No robot target is copied from an empty closure. Neutral motion
        # is only a training label while grasp has been lost.
        want[self.empty]=0.
        teach=hold|self.empty|c|o
        goal=numpy(self.before).copy()
        k=np.flatnonzero(teach)
        g=inverse(q[k],want[k])
        g+=inverse(q[k]+g,want[k]-geom(q[k],q[k]+g))
        goal[k]=g
        assert np.isfinite(goal).all()
        self.goal=gpu(goal).float()
        self.want=gpu(want).float()
        self.seen=gpu(self.age!=1)
        self.taught=gpu(teach)
        self.j=gpu(jacobian(q)).float()
        self.infield=gpu((self.ty==FIELD)|(self.ty==MISSED))
        self.groups=gpu(np.stack([hold,hold&(x[:,2]<15),hold&(x[:,2]>32.),
                      hold&(x[:,0]<190.),hold&(x[:,0]>231.),
                      hold&(q[:,5]<-1.15),hold&(q[:,5]>-.33)],1)).float()
    def histories(self):
        train=samples('train')
        w,wstat=kernel(train)
        draws=[];batch=[]
        for tag,t in zip(ON if self.sp=='train'else HOLD,train if self.sp=='train'else samples('val')):
            ids=np.flatnonzero(numpy(self.b['group'])==100+ROSTER.index(tag))
            assert len(ids)>=t.segment[1]
            assert np.allclose(self.q[ids],t.q[:len(ids)],atol=.0001)
            ix=t.windows(6)
            seq=ids[ix[:,None]+np.arange(6)]
            assert np.all(self.st[seq]==PULL)
            batch.append(record(t,ix,w));draws.append(seq)
        seq=np.vstack(draws)
        origin,free,observe,dt=[np.concatenate(z)for z in zip(*batch)]
        n=len(seq)
        lim=np.deg2rad(np.array(LIMITS))
        choices=np.flatnonzero(self.pairs&(self.loc[:,1]>100)&(self.loc[:,1]<200)&
                             ((self.q>=lim[:,0])&(self.q<=lim[:,1])).all(1))
        rng=np.random.default_rng(1715 if self.sp=='train'else 1716)
        probe=rng.choice(choices,size=2*n,replace=False)
        ix=rng.integers(0,n,size=len(probe))
        self.true_n=n;self.total_n=n+len(probe)
        self.h_seq=gpu(np.vstack([seq,np.repeat(probe[:,None],6,1)]))
        self.h_zero=gpu(np.vstack([origin,self.q[probe]])).float()
        self.h_free=gpu(np.concatenate([free,np.zeros_like(free[ix])])).float()
        self.h_obs=gpu(np.concatenate([observe,observe[ix]])).float()
        self.h_step=gpu(np.deg2rad(24)*np.clip(np.vstack([dt,dt[ix]]),0,.05)).float()
        self.h_limits=gpu(lim).float()
        self.h_all=gpu(np.arange(self.total_n))
        self.kernel=wstat
        assert np.max(abs(numpy(xyz(self.h_zero.double()))-fk(numpy(self.h_zero.double()))[0]))<1e-7
    def draws(self,steps):
        g=torch.Generator().manual_seed(82173)
        rows=[];facts=[]
        def sample(mask,n,tag):
            pool=torch.as_tensor(np.flatnonzero(mask),dtype=torch.long)
            assert len(pool)>0,tag
            s=pool[torch.randint(len(pool),(steps,n),generator=g)]
            rows.append(s);facts.append((tag,len(pool),n))
            return s
        sample(self.near&self.natural,48,'approach')
        sample(self.near&(self.ty==AUG_NEAR),48,'off_axis')
        sample(self.later&self.natural,78,'later')
        sample(self.later&self.natural&(self.width<9.),24,'later_narrow')
        sample(self.later&(self.ty==AUG_LATE),18,'later_augmented')
        sample(self.ok&self.gap&(self.st==CLOSE),34,'settle')
        sample(self.ok&self.gap&(self.st==OPEN),33,'release')
        sample(self.steady&(self.ty==REAL),40,'pull_demo')
        sample(self.steady&(self.ty==FIELD),46,'pull_archive')
        sample(self.tests,15,'empty_archive')
        # Paired rows are adjacent blocks in every draw, matched by id.
        a=sample(self.pairs&(self.age>1),96,'matched_grip')
        allpairs=np.flatnonzero(self.ty==AUG_OFF)
        ids=self.b['pair'][a]
        alt=torch.from_numpy(allpairs)[ids]
        assert torch.equal(self.b['pair'][alt],ids)
        assert torch.equal(self.b['row'][alt],self.b['row'][a])
        rows.append(alt);facts.append(('matched_empty',len(allpairs),96))
        sample_draw=torch.cat(rows,1).cuda()
        seq_draw=self.h_draws(steps)
        self.schedule=dict(steps=steps,batch=sample_draw.shape[1],sequences=seq_draw.shape[1],
            samples=hash_arr(sample_draw),sequential=hash_arr(seq_draw),pools=facts)
        return sample_draw,seq_draw

if __name__=='__main__':
    prep()
    head=model().policy_head
    for sp in ('val','train'):
        b=Bank(sp,head)
        if sp=='train':b.draws(1800)
        print(sp,'counts',b.n,b.true_n,len(b.q),'empty',int(b.tests.sum()),'natural',int(b.steady.sum()))
        if sp=='train':print(b.schedule)
        print('baseline',b.h_metrics(head)['history']['six'])
    print('PASS',flush=True)
