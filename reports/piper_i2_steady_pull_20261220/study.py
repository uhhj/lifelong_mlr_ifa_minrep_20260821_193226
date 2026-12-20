"""Same six-axis GMM. Sample schedules and scoring are offline only."""
from targets import *
from windows import modal,rawhead
def gpu(v):return torch.as_tensor(v,device=DEV)
class Samples:
    @torch.no_grad()
    def __init__(self,sp,base):
        b=get(sp)
        path=sp+'_goals'
        assert sha(D/(path+'.pt'))==read(D/(path+'.json'))['sha']
        info=load(D/(path+'.pt'))
        self.FU=info['future'].to(DEV)
        self.info=info;self.b=b
        self.j=info['jac'].to(DEV);self.q=numpy(b['q'])[:,:6].astype(float)
        self.x=fk(self.q)[0];self.stage=numpy(b['stage']);self.row=numpy(b['row'])
        self.src=numpy(b['src']);self.kind=numpy(b['kind'])
        self.nat=self.kind==0
        self.good=numpy(info['active'])
        self.tr=self.good&(~((self.stage==APP)&self.nat))&(self.stage!=LATE)
        self.z=b['z'].float().to(DEV)
        self.u=gpu(U[:6]).float()
        mu,_,l=rawhead(base,self.z)
        self.m0=mu[:,:,:6];self.l0=l;self.anchor=modal(mu,l)[:,:6]*self.u
        self.base=np.array(numpy(self.anchor),float)
        self.xyz0=fk(self.q+self.base)[0]-self.x
        self.kin=info['dq'].to(DEV)
        self.target=info['ref'].to(DEV)
        self.teach=gpu(self.tr)
        self.label=gpu(self.stage)
        self.nominal=gpu(self.nat)
        self.seq=gpu(self.row)
        self.historical=gpu(self.src>0)
        self.groups=numpy(b['group'])
    def pools(self):
        stage=self.stage;src=self.src;raw=self.nat
        parts=[]
        def add(m,n,label,teach=True):
            valid=m&(self.tr if teach else ~self.tr)
            ids=np.flatnonzero(valid)
            assert len(ids)>0,label
            parts.append((ids,n,label))
        a=stage==APP
        add(a&raw&(src==0),10,'demonstrated approach',False)
        add(a&raw&(src==1),15,'previous approach',False)
        add(a&raw&(src==2),8,'previous deviation',False)
        add(a&~raw,14,'lateral probes')
        for tag,n,r,h in [(CLOSE,6,8,8),(PULL,12,14,22),(OPEN,4,8,9),(EXIT,4,4,4)]:
            m=stage==tag
            add(m&raw&(src==0),n,LABELS[tag]+' demo')
            add(m&raw&(src==1),r,LABELS[tag]+' history')
            add(m&~raw,h,LABELS[tag]+' probe')
        add(stage==FREE,8,'synthetic slip')
        add((stage==LATE)&raw&(src==0),14,'later demo',False)
        add((stage==LATE)&raw&(src==1),10,'later history',False)
        return parts
    def batches(self,steps):
        gen=torch.Generator().manual_seed(1977)
        blocks=[]
        for ids,n,_ in self.pools():
            ids=torch.from_numpy(ids)
            blocks.append(ids[torch.randint(len(ids),(steps,n),generator=gen)])
        return torch.cat(blocks,1).to(DEV)
    def make_targets(self,blend):
        # Position targets are learned by the existing policy head, never added to runtime.
        a=self.kin*blend+self.FU*(1-blend)
        v=torch.where(self.teach[:,None],a,self.anchor)
        vec=gpu(geom(self.q,self.q+numpy(v))).float()
        return v,vec

def avg(a):return float(np.mean(a,dtype=np.float64))
def norm(a):return np.linalg.norm(a,axis=1)
def estimates(q,p):
    return fk(q+p)[0]-fk(q)[0]

def assess_delta(samples,rawpred):
    d=samples;q=d.q
    v=estimates(q,rawpred)
    drift=norm(v-d.xyz0);degang=np.mean(abs(np.degrees(rawpred-d.base)),1)
    x,y,z=v.T
    t=d.stage;c=d.nat;demo=d.src==0;ref=d.src==1
    actual=numpy(d.info['step'])[:,:3]
    valid=d.good
    change=numpy(d.info['shift'])
    mark=numpy(d.b['rel'])
    result={}
    def group(m):
        assert m.any()
        def mean(x):return avg(x[m])
        return dict(n=int(m.sum()),x=mean(x),y=mean(y),z=mean(z),xabs=mean(abs(x)),zabs=mean(abs(z)),
             down=mean(z< -2.),lift=mean(z>2.),pull=mean(y<0),fast=mean(y< -2.),
             both=mean((y< -2.)&(abs(x)<2.)&(abs(z)<2.)),
             drag=mean(np.maximum(-y,0)),move=mean(norm(v)),side=mean(abs(x)>2.),
             rise=mean(z>5.),shift=mean(drift),degrees=mean(degang),mae=mean(norm(v-actual)))
    for label,subset in [('demo',demo&c),('history',ref&c),('probe',~c)]:
        suffix='_'+label
        for phase in [CLOSE,PULL,OPEN,EXIT]:
            j=(t==phase)&valid&subset
            if np.any(j):result[LABELS[phase]+suffix]=group(j)
        m=(t==PULL)&valid&subset&(d.x[d.row,1]>100)&(d.x[d.row,1]<180)
        if m.any():result['center'+suffix]=group(m)
    result['free']=group(t==FREE)
    result['past_end']=group((d.kind==8)|(d.kind==9))
    result['approach']=group((t==APP)&c)
    result['late']=group((t==LATE)&c)
    outside=(t==APP)&c&(d.src==2)&(d.x[:,1]>105)
    if outside.any():
        result['offpath']=group(outside)
        result['offpath']['minus_x']=avg(x[outside]<0)
    test=(t==APP)&(~c)
    for method in ['positive','negative']:
        m=test&(change[:,0]>5 if method=='positive' else change[:,0]< -5)
        a=group(m)
        a.update(correct=avg(abs(change[m,0]+x[m])<abs(change[m,0])))
        result[method]=a
    return result
def criterion(r):
    # Held-out demonstrations, independent older records and their perturbations.
    # Reward horizontal accuracy and continuing to pull at the same time.
    hold=0.
    for src,weight in [('demo',.24),('history',.42),('probe',.34)]:
        m=r['center_'+src]
        cl=r['closing_'+src]
        op=r['opening_'+src]
        ex=r['depart_'+src]
        p=r['pull_'+src]
        hold+=weight*(.7*m['xabs']+.72*m['zabs']+1.5*m['down']+1.75*(1-m['fast'])+
            2.35*(1-m['both'])+.48*(1-p['pull'])+.13*p['mae']+
            .46*(cl['xabs']+cl['zabs'])+.13*cl['move']+
            .26*op['drag']+.42*op['zabs']+.35*op['xabs']+.13*ex['mae']+
            .8*(1-ex['lift']))
    pa=r['approach']; late=r['late'];free=r['free'];over=r['past_end']
    before=r['offpath']
    return float(hold+.82*pa['shift']+.48*before['shift']+.34*late['shift']+
          1.4*(1-before['minus_x'])+2.5*pa['rise']+
          .17*free['move']+.19*over['move']+
          1.2*(2-r['positive']['correct']-r['negative']['correct']))
def brief(r):
    return {k:rnd([r[k][p]for p in fields],5)for k,fields in
        [('approach',['shift','rise']),('offpath',['minus_x','shift']),('positive',['correct']),('negative',['correct']),
         ('center_history',['xabs','zabs','y','both']),('center_probe',['xabs','zabs','y','both']),
         ('closing_history',['xabs','zabs']),('opening_history',['drag','zabs']),
         ('depart_history',['lift','mae']),('past_end',['move']),('free',['move']),('late',['shift'])]}
@torch.no_grad()
def validate(head,b):
    head.eval()
    mu,_,l=rawhead(head,b.z)
    v=numpy(modal(mu,l)[:,:6]*b.u)
    measures=assess_delta(b,v)
    return measures,criterion(measures)
