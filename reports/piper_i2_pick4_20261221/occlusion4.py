"""Resample difficult views from training examples only. Earlier heads are immutable."""
from context4 import *
def augment(variant,x,y,w,rng,src):
    alias={'patch':.42,'joint':.68,'depth':.88}[variant]
    n=len(x)//2
    take=rng.choice(np.flatnonzero((src==1)|(src==3)),n)
    a=x[take].copy()
    signs=rng.uniform(-np.pi,np.pi,n)
    length=rng.uniform(22.,117.,n)
    delta=np.c_[np.cos(signs),np.sin(signs)]*length[:,None]
    a[:,:2]+=delta
    a[:,2]+=rng.uniform(-51.,91.,n)
    a[:,3:6]+=rng.normal(0,[25.,22.,51.],(n,3))
    a[:,14:16]+=rng.normal(0,19.,(n,2))
    a[:,88]=rng.choice([0.,.5,1.,1.5,2.,2.5],n)
    a[:,89]=(rng.uniform(size=n)<.46)
    a[:,49:52]+=rng.normal(0,3.,(n,3))
    a[:,52:88]+=rng.normal(0,.5,(n,36))
    # Missing patch, oversized/distractor patch, and an otherwise aligned-looking patch.
    missing=rng.uniform(size=n)<alias
    a[missing,17:25]=[106.,117.,0.,0.,0.,0.,106.,117.]
    absent=np.flatnonzero(missing)
    a[absent[:len(absent)//2],25:35]=0
    b=~missing
    a[b,17:19]+=rng.normal(0,[27.,16.],(sum(b),2))
    a[b,19:21]*=rng.uniform(.62,1.78,(sum(b),1))
    a[b,21]*=rng.uniform(.24,2.35,sum(b))
    a[:,25:35]*=rng.uniform(.1,1.6,(n,1))
    a[:,35:43]=rng.uniform(48.,68.,(n,1))+rng.normal(0,.3,(n,8))
    # Positive as well as negative partial-visibility supervision, with the same target and pose.
    valid=rng.choice(np.flatnonzero((src<=1)&(y>.5)),n//10)
    c=x[valid].copy()
    c[:,17:25]=[106.,117.,0.,0.,0.,0.,106.,117.]
    c[:,25:35]*=rng.uniform(.1,1.,(len(c),1))
    c[:,35:43]=rng.uniform(50.,67.,(len(c),1))
    return np.concatenate([x,a,c]),np.r_[y,np.zeros(n,'f'),y[valid]],np.r_[w,np.ones(n,'f')*1.35,np.ones(len(c),'f')*.55]
def challenge(m,d,a):
    r=np.flatnonzero(a['offset']==0)
    # Check centered samples, then perturb different parts independently.
    v=d['x'][r].copy()
    v[:,35:43]=55.;v[:,88:90]=[.5,1.]
    keep=run_logits(m,v,np.zeros(len(v)))[:,13]>0
    samples=[]
    for deg in range(0,360,45):
        for tilt in (-36.,36.):
            for dz in (-25.,0.,35.):
                u=v.copy();u[:,:2]+=np.array([np.cos(np.radians(deg)),np.sin(np.radians(deg))])*49.
                u[:,2]+=dz;u[:,5]+=tilt
                u[:,17:25]=[106.,117.,0.,0.,0.,0.,106.,117.]
                u[:,88]=2.
                if dz<=0:u[:,25:35]=0.
                samples.append(u)
    x=np.vstack(samples)
    return dict(occluded=len(x),wrong=int(np.sum(run_logits(m,x,np.zeros(len(x)))[:,13]>0)),
        centered=len(v),positive=int(sum(keep)))
def choose_final():
    seed(5334,False);d,a=bank('val');d=cues(d)
    original=readj('selected')['selected']
    out=readj('occluded_val')['candidates']
    out[original]=readj('context_val')['candidates'][original]
    meta={}
    for k,v in out.items():
        assert sha(D/(k+'.pt'))==v['sha']
        trial=challenge(getmodel(k),d,a)
        score2=round(v['score']-12.*trial['wrong']/trial['occluded']+3.*trial['positive']/trial['centered'],6)
        meta[k]=dict(score=score2,paired=v['score'],sha=v['sha'],probe=trial)
        log(k,score2,trial)
    winner=max(meta,key=lambda k:meta[k]['score'])
    save('locked4',dict(selected=winner,selection='validation only after initial diagnostic replay',sha=meta[winner]['sha'],
        assessment=meta,first=original,settings=readj('audit')['settings'],sources={p.name:sha(p)for p in sorted(D.glob('*.py'))}))
    log('selected',winner)
if __name__=='__main__':
    train_close(augment=augment)
    judge_more(['patch','joint','depth'],'occluded_val')
    choose_final()
