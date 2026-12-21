"""Dedicated aligned hard negatives, using only the 50 existing training demonstrations."""
from fit35 import *
from fit35 import table as first_table
EXTRA=[(q+'_'+v,k,t) for q,k in [('scene',1),('fusion',2),('motion',0)]for t,v in [(1,'regrasp'),(2,'delay')]]
def revised(a,typ,seed):
    base=first_table(a,True,seed)
    rng=np.random.default_rng(seed+73)
    rel=a['rel'];mask=a['mask']&a['hold'];p=a['progress']
    x=a['features'];extra=[];ind=[]
    for case in ['miss','stopped','miss','stopped','short','prefix','short','contact']:
        k=np.flatnonzero(mask&(rel>=-10)&(rel<=2))
        if case=='prefix':k=np.flatnonzero(mask&(rel<-10))
        if case=='short':k=np.flatnonzero(mask&(rel<-3)&(p<a['proxy'][:,4]-21)&(p>5))
        z=x[k].copy();n=len(k)
        direction=np.zeros(n,dtype='f')
        wt=np.full(n,.48,dtype='f')
        if case=='contact':
            k=np.flatnonzero(mask&(rel>=0)&(rel<=2))
            z=x[k].copy();n=len(k)
            direction=np.ones(n,dtype='f')
            wt=np.full(n,.76,dtype='f')
            grip=rng.uniform(8.4,15.9,n)
        elif case=='short':
            grip=rng.uniform(8.3,16.,n)
            wt*=.46
        else:
            grip=rng.uniform(.6,5.2,n);wt*=.90
            if case=='prefix':wt*=.15
        if case!='miss':z[:,3:15]*=rng.choice([0.,0.,.08,.21,.32],(n,1))
        z[:,15:23]=grip[:,None]+rng.normal(0,.12,(n,8))
        ind.append(k)
        extra.append(np.c_[z,p[k],grip,direction,wt])
    base['intent']=np.concatenate([base['intent'],*extra])
    base['ids']=np.concatenate([base['ids'],*ind])
    z=base['exit'].copy()
    if typ==2:
        # Simulate feedback delay while motion and jaw displacement decay. No fixed dwell.
        hold=np.flatnonzero((rel>=-3)&(rel<=6)&a['arm_valid'])
        qs=np.tile(hold,5)
        f=x[qs].copy()
        f[:,3:15]=rng.normal(0.,.15,(len(qs),12))
        grip=rng.uniform(7.4,17.,len(qs))
        f[:,15:23]=grip[:,None]+rng.normal(0,.13,(len(qs),8))
        ext=np.c_[f,p[qs],grip,np.zeros((len(qs),7)),np.ones(len(qs)),np.full(len(qs),4.0)]
        z=np.concatenate([z,ext])
    base['exit']=z
    return base
if __name__=='__main__':
    import fit35
    fit35.table=revised
    for key,k,t in EXTRA:run(key,k,t)
    print('PASS',stamp())
