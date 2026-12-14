"""Paired replay under recorded observations. No hardware and no feedback synthesis."""
import time
import torch
from core import *


def score(goals,poses,orig,clock,band,replan,stamp):
    first=next((i for i,g in enumerate(goals) if g==5),None)
    if first is None:
        return dict(commands=events(goals),closed=False)
    changes=events(goals)
    opens=[i-1 for i,w in changes if i>first+1 and w==55]
    reclose=[i for i,w in changes if i>first+1 and w==5]
    j=opens[0] if opens else None
    end=j if j is not None else len(goals)
    pos=xyz(np.array(poses))
    out=dict(commands=changes,closed=True,close=first+1,first_release=None if j is None else j+1,
        reversals=len(reclose),boundary=sum(int(replan[u-1]) for u in reclose),
        max_pre_release_arm_change=r(np.max(abs(np.asarray(poses)[:end,:6]-np.asarray(orig)[:end,:6]))))
    if j is not None:
        out.update(from_band_s=None if band is None else r(clock[j]-clock[band-1]),
            to_last_s=r(clock[-1]-clock[j]),until_reclose_s=r(clock[(reclose[0]-1) if reclose else -1]-clock[j]),
            release_position=vec(stamp[j]-stamp[first]),stable_55=not reclose and len(goals)-j>=6,
            logged_target_mm=r(orig[j][-1]))
        # Summarize directions of the first few complete re-plans after release.
        steps=[s for s in range(j,len(poses)-7) if replan[s] and sum(replan[s:s+8])==1][:4]
        out['replan_delta']=[vec(pos[s+7]-stamp[s]) for s in steps]
    return out


def run(model,f,n):
    a,b,c=get(f)
    model.reset_history()
    goals=[];pred=[];retry=[];ms=[];prob=[];replan=[]
    raw=[x['p'] for x in c]
    q=np.array([x['q'] for x in c])
    clock=np.array([(z['stamp']-b[0]['stamp'])*1.e-9 for z in b])
    weights=[];widths=[];changes=[]
    from i1_native_can import bounded_i1_target
    last=b[0]['sent']
    problem=None
    worst=0.
    for j,item,row,args in archive(f):
        start=time.perf_counter_ns()
        p=model.predict_window(*args)
        ms.append((time.perf_counter_ns()-start)*1.e-6)
        t=model.trace
        assert t['ready'] and t['recomputed']==item['plan']['recomputed']
        assert p[-1] in (5.,55.) and np.isfinite(p).all()
        if j and problem is None:
            worst=max(worst,float(np.rad2deg(np.max(np.abs(np.array(last[:6])-row['measured_at_send'][:6])))))
            dt=(b[j]['mono_ns']-b[j-1]['mono_ns'])*1e-9
            try:
                last=list(bounded_i1_target(p,row['measured_at_send'],last,dt,b3_tracking=True,arm_only=True))+[p[-1]]
            except Exception as exc:
                problem=[j+1,type(exc).__name__,str(exc)[:90]]
        if t['recomputed']:
            weight=t['grasp'].get('retreat_weight',0.)
            weights.append(weight)
            if weight:
                delta=xyz(model.chunk[-1])-xyz(q[j])
                changes.append([j+1,r(q[j,6]),r(weight),vec(delta)])
        goals.append(int(p[-1]))
        pred.append(p)
        replan.append(t['recomputed'])
        if t['grasp'].get('retry'):
            retry.append(j+1)
        prob.append(r(t.get('release_score',0.)))
    # Prior independent paired-view annotations enter evaluation only.
    bands=[None,121,125,113,113,113,129,None,None,121,121]
    band=bands[n-1]
    old=[v['pika_target_mm'] for v in b]
    assert old==[v[6] for v in raw]
    assert events(old)==read(ROOT/'baseline.json')[n-1]['commands']
    summary=lambda g,p:score(g,p,raw,clock,band,replan,xyz(q))
    before=summary(old,raw)
    after=summary(goals,pred)
    compare=np.linalg.norm(xyz(np.array(pred))-xyz(np.asarray(raw)),axis=1)
    first=next((i for i,v in enumerate(goals) if v!=old[i]),len(goals))
    assert np.allclose(np.asarray(pred)[:first,:6],np.asarray(raw)[:first,:6],atol=1e-6,rtol=0)
    after_wide=[d for i,w,wt,d in changes if w>=50][:3]
    return dict(health=problem,max_follow_deg=r(worst),retreat_weight_max=r(max(weights)),
        first_blocks=changes[:4],mean_after_wide=vec(np.mean(after_wide,axis=0)) if after_wide else None,
        run=n,time=wall(a[0],b[0]),n=len(b),band=band,log_sha=digest(f),
        inputs_sha=digest(f.with_suffix('')/'inputs.jsonl'),old=before,new=after,
        retry=retry,original_retry=[i+1 for i,x in enumerate(c) if x['plan']['grasp'].get('retry')],
        timing_ms=vec(np.percentile(ms,[50,95,99])),max_position_diff=r(np.max(compare)),
        max_release_score=max(prob),intent_diff_first=first+1 if first<len(pred) else None)


@torch.inference_mode()
def main(station):
    setup(station)
    from finish import FinishPredictor
    torch.set_num_threads(2)
    model=FinishPredictor(profile(station))
    assert model.graph and model.post.graph
    assert model.targets.tolist()==model.post.targets.tolist()==[55,5,5,55]
    result=[]
    for n,f in enumerate(select(station),1):
        e=run(model,f,n)
        result.append(e)
        save(ROOT/'final.json',result)
        print(n,e['new']['commands'],e['new'].get('release_position'),e['retry'],e['health'],flush=True)
    assert hashes(station)==read(ROOT/'station_before.json')
    print('unchanged',len(hashes(station)))

if __name__=='__main__':main(Path(sys.argv[1]))
