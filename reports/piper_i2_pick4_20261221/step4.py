"""Why fixed previous commands can disagree with the policy. Offline differences only."""
from field4 import *
from itertools import product
def counts(i,d,b,m):
    r=infer(m,d);obs=pose(array(b['q'])[:,:6])
    start,stop,_=SPANS[i]
    g=d['x'][0,12:14]if i!=5 else pose(array(b['meas'])[:,:6])[360,:2]
    step=arm_projection(b,d,r)[0]
    walk,fault=arm_projection(b,d,r,True)
    predicted=pose(r['axes']);target=pose(step[:,:6]);eff=pose(walk[:,:6])
    realref=pose(array(b['previous'])[:,:6]);v=np.arange(start,stop)
    def delta(x):return radius(obs[v,:2]-g)-radius(x[v,:2]-g)
    saved=delta(target);raw=delta(predicted);before=delta(realref);rec=delta(eff)
    # Separate inherited reference from component-wise conversion.
    rel=target[v,:3]-realref[v,:3]
    ambiguous=(saved<=0)&(raw>0.)
    fail=v[ambiguous]
    dat=dict(n=len(v),nonpositive=int((saved<=0).sum()),was_going_away=sum(ambiguous&(before<=0.)),
        correct_relative=sum(ambiguous&(saved>before)),rec_toward=int(sum(rec>0)),
        rec_fault=fault,indices=fail.tolist(),avg_gain=float(saved.mean()),rec_gain=float(rec.mean()))
    if len(fail):
        dat['inherited_mm']=float(np.mean(before[ambiguous]))
        dat['correction_mm']=float(np.mean((saved-before)[ambiguous]))
        dat['remaining_mm']=float(np.mean(saved[ambiguous]))
        # Use the same observation in place of the stored reference, for sensitivity only.
        rebase=[]
        for j in fail:
            q=b['q'][j].tolist();m0=b['meas'][j].tolist();req=r['axes'][j].tolist()+[55.]
            rr=numerical(req,m0,m0,float(b['dt'][j]),q)
            rebase.append(rr)
        dat['measured_reference_toward']=sum(radius(pose(rebase)[:,:2]-g)<radius(obs[fail,:2]-g))
    u=np.arange(stop,min(stop+20,SPANS[i][2]+1))
    dat.update(rec_low_down=int(sum(eff[u,2]<obs[u,2])),rec_low_n=len(u),rec_descent_down=int(sum(eff[v,2]<obs[v,2])))
    return dat
def context_shift(m):
    rows={}
    for i,d,b in samples():
        if i not in SPANS:continue
        rows[str(i+1)]=counts(i,d,b,m)
        log(i+1,rows[str(i+1)])
    save('previous4',rows)
if __name__=='__main__':
    seed(44,False);context_shift(final_model())
