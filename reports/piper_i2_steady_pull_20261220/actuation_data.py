"""Train through an offline copy of the existing one-step command map."""
from views_data import *
from support import ROSTER,source as origin
from bus import LIMITS,B3_TRACKED_AXES,B3_SLOWDOWN_START,B3_MIN_STEP_FACTOR,JOINT_TRACKING_LIMIT
from i1_native_can import bounded_i1_target

def prior(q,m,last,dt):
    # Return equivalent lower/upper steps and the old directional scale.
    assert tuple(B3_TRACKED_AXES)==tuple(range(6))
    lim=np.deg2rad(np.asarray(LIMITS))
    step=(np.deg2rad(24.)*np.clip(dt,0.,.05))[:,None]
    lo=np.maximum(lim[:,0],last-step)-last
    hi=np.minimum(lim[:,1],last+step)-last
    def scale(w):
        return np.where(w>B3_SLOWDOWN_START,
            np.maximum(B3_MIN_STEP_FACTOR,(JOINT_TRACKING_LIMIT-w)/(JOINT_TRACKING_LIMIT-B3_SLOWDOWN_START)),1.)
    return np.stack((last-q,m-q,lo,hi,scale(m-last),scale(last-m)),1)
def equivalent(v,a):
    prev,obs,lo,hi,negative,positive=[a[:,i]for i in range(6)]
    step=np.minimum(hi,np.maximum(lo,v-prev))
    return prev+step*np.where(step<0,negative,positive)
class Actuation(Disambiguate):
    def __init__(self,orig,sp,head):
        super().__init__(orig,sp,head)
        n=len(self.t);q=self.q
        lag=np.zeros_like(q);advance=np.zeros_like(q)
        dt=np.full(n,.0333)
        real=np.zeros(n,dtype=bool)
        h=read(PRE/'support.json')['items']
        exact=0.;checked=0
        for tag in ON if sp=='train'else HOLD:
            base=ROSTER.index(tag)
            f=origin(tag)
            assert h[base]['source']==sha(f)
            rows=[json.loads(line)for line in f.open('rb') if b'"sent":'in line]
            raw=np.flatnonzero((orig.groups==100+base)&orig.nat)
            length=len(raw)
            qs=np.array([v['q'][:6]for v in rows[:length]])
            assert np.allclose(q[raw],qs,atol=.0001)
            ts=np.array([v['mono_ns']for v in rows[:length]],np.int64)
            m=np.array([v['measured_at_send'][:6]for v in rows[:length]])
            old=np.array([v['sent'][:6]for v in rows[:length]])
            ix=raw[1:]
            dt[ix]=np.diff(ts)/1.e9;real[ix]=True
            lag[ix]=m[1:]-qs[1:]
            advance[ix]=old[:-1]-qs[1:]
            # Validate with independent arbitrary input actions. Nothing here
            # uses any archived actuator target as a motion label.
            mask=(orig.stage[raw][1:]>=CLOSE)&(orig.stage[raw][1:]<=OPEN)
            pick=np.flatnonzero(mask)
            p=qs[1:][pick]+orig.base[ix[pick]]
            realmap=np.array([bounded_i1_target([*list(a),55.],rows[j+1]['measured_at_send'],
                          rows[j]['sent'],dt[ix[j]],b3_tracking=True,arm_only=True)
                          for a,j in zip(p,pick)])
            ab=prior(qs[1:][pick],m[1:][pick],old[:-1][pick],dt[ix[pick]])
            pred=qs[1:][pick]+equivalent(p-qs[1:][pick],ab)
            exact=max(exact,float(abs(realmap-pred).max()))
            checked+=len(pick)
        assert exact<1.e-9
        self.control_sanity=dict(max_abs_rad=exact,checked=checked)
        # Match simulated contact examples to independently measured lag histories.
        # Only their training loss is affected. Inference has no new conditions.
        rng=np.random.default_rng(17165 if sp=='train'else 18069)
        lag_geom=geom(q[real],q[real]+lag[real])
        advance_geom=geom(q[real],q[real]+advance[real])
        self.act=np.zeros(n,dtype=bool)
        self.act[(self.t==PULL)&(self.x[:,1]>94)]=True
        self.act[(self.t==CLOSE)|(self.t==OPEN)]=True
        self.act&=numpy(self.teach)
        for label in (CLOSE,PULL,OPEN):
            rows=np.flatnonzero(self.act&~real&(self.t==label))
            donors=np.flatnonzero(self.t[real]==label)
            select=rng.choice(donors,len(rows))
            # Apply actual 6D observation lags with their paired previous lead
            # in the perturbed frame. Keep signs balanced across the family.
            a=lag_geom[select].copy();b=advance_geom[select].copy()
            sign=rng.choice([-1.,1.],(len(rows),2))
            a[:,[0,2]]*=sign;b[:,[0,2]]*=sign
            lag[rows]=inverse(q[rows],a)
            advance[rows]=inverse(q[rows],b)
            dt[rows]=dt[real][select]
        self.map=prior(q,q+lag,q+advance,dt)
        # Unrealizable synthetic poses do not represent an executed step.
        # Keep their original supervised cost, omit only the simulator term.
        valid_start=(self.map[:,2]<=0).all(1)&(self.map[:,3]>=0).all(1)
        self.act&=valid_start|real
        self.valid=real&self.act
        self.probe=(~real)&self.act
        self.sim=gpu(self.map).float()
        self.match=gpu(self.act)
        self.eval_ids=np.flatnonzero(self.act)
        self.qsend=q+lag
        assert np.isfinite(self.map).all()
    @torch.no_grad()
    def transfer(self,h):
        i=self.eval_ids
        m,_,l=rawhead(h,self.z[gpu(i)])
        v=numpy(modal(m,l)[:,:6]*self.u)
        applied=equivalent(v,self.map[i])
        a=fk(self.q[i]+applied)[0]-fk(self.qsend[i])[0]
        x,y,z=a.T
        out={}
        for name,group in [('logged',self.valid[i]),('augmented',self.probe[i])]:
            for key,label in [('start',CLOSE),('travel',PULL),('exit',OPEN)]:
                valid=(self.t[i]==label)&group
                u,w,r=a[valid].T
                out[name+'_'+key]=dict(n=int(valid.sum()),x=avg(abs(u)),z=avg(abs(r)),y=avg(w),down=avg(r<-2.),
                    up=avg(r>2.),straight=avg((abs(u)<2.)&(abs(r)<2.)&(w<-2.)),out=avg(w<-2.),
                    drag=avg(np.maximum(-w,0.)))
        return out
