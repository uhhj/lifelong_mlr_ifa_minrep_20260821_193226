"""Fourth-stage closure robustness under skipped decisions. Old shadow features are retained."""
from occlusion4 import *
def skipped(variant,x,y,w,rng,src):
    xx,lab,ww=augment('patch',x,y,w,rng,src)
    d,a=bank('train');v=cues(d)['x']
    # Examples start after a missed transition, or after a delayed actuator acknowledgement.
    # Sample only observed, valid contact/early lift within the original command segment.
    good=a['clean']&(a['offset']>=2)&(a['offset']<21)&(d['goal']==1)
    n=len(xx)//10
    take=rng.choice(np.flatnonzero(good),n)
    p=v[take].copy()
    p[:,17:19]+=rng.normal(0,1.65,(n,2))
    p[:,52:88]+=rng.normal(0,.35,(n,36))
    p[:,49:52]+=rng.normal(0,.7,(n,3))
    partial=rng.uniform(size=n)<.33
    p[partial,35:43]=rng.uniform(51.,65.,(sum(partial),1))
    p[:,6:12]+=rng.normal(0,1.5,(n,6))
    # Matched negatives retain the loaded-looking width but move the projected object to the side.
    q=p.copy()
    dxy=rng.uniform(28.,70.,n);theta=rng.uniform(-np.pi,np.pi,n)
    shift=np.c_[np.cos(theta),np.sin(theta)]*dxy[:,None]
    for j in [17,23]:q[:,j:j+2]+=shift[:,::-1]
    q[:,25:35]*=rng.uniform(.01,.78,(n,1))
    count=rng.uniform(size=n)<.52
    q[count,:2]+=shift[count]
    gain={'late':.25,'pickup':.60,'keep':1.0}[variant]
    return np.vstack([xx,p,q]),np.r_[lab,np.ones(n,'f'),np.zeros(n,'f')],np.r_[ww,np.full(n,gain,'f'),np.full(n,.74,'f')]
def check_skip(m,d,a):
    out=[]
    for r in phase_episodes(d['ep']):
        loc=a['offset'][r]
        logits=run_logits(m,d['x'][r],np.zeros(len(r)))[:,13]
        # Open state evaluated at the next saved window. Only this new readout is probed.
        for skip in (3,6,9,12,15,18):
            rows=np.flatnonzero(loc>=skip)
            if len(rows):
                sub=rows[:5]
                out.append(bool(np.any(logits[sub]>0)))
    return dict(n=len(out),resume=int(sum(out)))
def decide():
    seed(8362,False)
    d,a=bank('val');d=cues(d)
    m0=readj('locked4')['selected']
    rows=readj('resumed_val')['candidates'];rows[m0]=readj('occluded_val')['candidates'][m0]
    final={}
    for k,v in rows.items():
        m=getmodel(k);miss=challenge(m,d,a);late=check_skip(m,d,a)
        rank=round(v['score']-12.*miss['wrong']/miss['occluded']+3.*miss['positive']/miss['centered']+12.*late['resume']/late['n'],6)
        final[k]=dict(score=rank,sha=v['sha'],probe=miss,late=late,paired=v['score'])
        log(k,rank,miss,late)
    winner=max(final,key=lambda k:final[k]['score'])
    save('locked_resume',dict(selected=winner,selection='validation ranking after a test failure diagnostic',sha=final[winner]['sha'],
      assessment=final,original=m0,settings=readj('audit')['settings'],sources={p.name:sha(p)for p in sorted(D.glob('*.py'))}))
    log('selected',winner)
if __name__=='__main__':
    train_close(augment=skipped,variants=[('late',.73,.025),('pickup',.73,.025),('keep',.73,.025)])
    judge_more(['late','pickup','keep'],'resumed_val')
    decide()
