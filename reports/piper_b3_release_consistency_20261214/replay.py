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
            original_gap_mm=r(orig[j][-1]))
        # Summarize directions of the first few complete re-plans after release.
        steps=[s for s in range(j,len(poses)-7) if replan[s]][:4]
        out['replan_delta']=[vec(pos[s+7]-stamp[s]) for s in steps]
    return out


def run(model,f,n):
    a,b,c=get(f)
    model.reset_history()
    goals=[];pred=[];retry=[];ms=[];prob=[];replan=[]
    raw=[x['p'] for x in c]
    q=np.array([x['q'] for x in c])
    clock=np.array([(z['stamp']-b[0]['stamp'])*1.e-9 for z in b])
    for j,item,row,args in archive(f):
        start=time.perf_counter_ns()
        p=model.predict_window(*args)
        ms.append((time.perf_counter_ns()-start)*1.e-6)
        t=model.trace
        assert t['ready'] and t['recomputed']==item['plan']['recomputed']
        assert p[-1] in (5.,55.) and np.isfinite(p).all()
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
    return dict(run=n,time=wall(a[0],b[0]),n=len(b),band=band,log_sha=digest(f),
        inputs_sha=digest(f.with_suffix('')/'inputs.jsonl'),old=before,new=after,
        retry=retry,original_retry=[i+1 for i,x in enumerate(c) if x['plan']['grasp'].get('retry')],
        timing_ms=vec(np.percentile(ms,[50,95,99])),max_position_diff=r(np.max(compare)),
        max_release_score=max(prob),intent_diff_first=first+1 if first<len(pred) else None)


@torch.inference_mode()
def main(station):
    setup(station)
    from candidate import ReleasePredictor
    torch.set_num_threads(2)
    model=ReleasePredictor(profile(station))
    assert model.graph and model.post.graph
    assert model.targets.tolist()==model.post.targets.tolist()==[55,5,5,55]
    result=[]
    for n,f in enumerate(select(station),1):
        e=run(model,f,n)
        result.append(e)
        save(ROOT/'replay.json',result)
        print(n,e['new']['commands'],e['new'].get('release_position'),e['retry'],flush=True)
    assert hashes(station)==read(ROOT/'station_before.json')
    print('unchanged',len(hashes(station)))

if __name__=='__main__':main(Path(sys.argv[1]))
