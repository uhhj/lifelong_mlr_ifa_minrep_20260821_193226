"""Separate target-to-target displacements from intent and tracking residuals."""
from memory_replay import *

def describe(v):
    x,y,z=v.T
    return [len(v),count(z<-2),count(abs(x)>2),count(z>2),count(y<-2),
            count((y<-2)&(abs(x)<2)&(abs(z)<2)),rnd(v.mean(0)),rnd(abs(v).mean(0))]

def endpoint(a,b,m):
    # From the command before the first row through the last row inclusive.
    assert 0<a<b
    base=m[a-1:b]
    return base[-1]-base[0]

def rest(rec,ar,ids):
    # Hypothetical synchronous response. The mapping and elapsed time stay intact.
    # Apply to one frame only. No propagation or substitution for live feedback.
    x=[]
    for j in ids:
        q=rec.sent[j]['q']
        dt=(rec.sent[j]['mono_ns']-rec.sent[j-1]['mono_ns'])/1e9
        goal=numpy(ar['p'][j]).tolist()
        w=float(ar['m5'][j])
        part=bounded_i1_target(goal,q,q,dt,b3_tracking=True,arm_only=True)
        x.append(coordinated(q,blend_target(goal,q,part,w),q,goal,w))
    return np.asarray(x)

def run(which):
    meta=read(D/(which+'_comparison_private.json'))['profiles']
    memory=read(D/(which+'_memory.json'))['result']
    out={}
    for key,name in [('baseline','steady'),(which,'candidate')]:
        episodes=[];bank=[]
        for i,profile in enumerate(meta):
            rec=Recorded(i);ar=cache(key,i)
            seq,err=carried(rec,ar)
            assert err==memory[name]['episodes'][i]['fail']
            actual=np.asarray([v['sent']for v in rec.sent])
            if i<5 and name=='steady':
                assert err is None and np.max(abs(actual-seq))<1e-10
            current=np.asarray([v['measured_at_send']for v in rec.sent])
            q=np.asarray([v['q']for v in rec.sent])
            fixed,last=projected(rec,ar)
            x=fk(seq[:,:6])[0];m=fk(current[:,:6])[0]
            direct=fk(fixed[:,:6])[0]-fk(last[:,:6])[0]
            residual=x-m[:len(seq)]
            stages={};collection={}
            for seg in ('closing','gripped','middle','slip','opening50'):
                if seg not in profile['windows']:continue
                a,b=profile['windows'][seg]
                assert 0<a<b<=len(seq)
                ix=np.arange(a,b)
                drift=endpoint(a,b,m)
                move=endpoint(a,b,x)
                change=endpoint(a,b,residual)
                assert np.allclose(move,drift+change,atol=1e-7,rtol=0)
                path=x[a-1:b]-x[a-1]
                d=np.diff(path,axis=0)
                assert np.allclose(d.sum(0),move)
                if name=='steady' and i<5:
                    assert np.max(abs(d-direct[ix]))<1e-8
                stages[seg]=dict(n=len(ix),from_prior=rnd(move),feedback=rnd(drift),residual=rnd(change),
                      minimum_z=rnd(path[:,2].min()),max_abs_x=rnd(abs(path[:,0]).max()),
                      initial=rnd(path[min(3,len(ix))]))
                collection[seg]={'fixed':direct[ix],'diff':d,
                  'aligned':fk(rest(rec,ar,ix))[0]-fk(q[ix,:6])[0],
                  'three':path[3:]-path[:-3],'six':path[6:]-path[:-6]}
            bank.append(collection)
            episodes.append(stages)
        stats={}
        for section,labels in BOOK.items():
            stats[section]={}
            for mark in ['fixed','diff','aligned','three','six']:
                a=np.concatenate([bank[i][k][mark] for i,k in labels])
                stats[section][mark]=describe(a)
        out[name]=dict(episodes=episodes,stats=stats)
    assert unchanged()
    save('motion_history.json',dict(selected=which,results=out))
    print('PASS',which,flush=True)

if __name__=='__main__':
    init(False)
    run(*sys.argv[1:])
