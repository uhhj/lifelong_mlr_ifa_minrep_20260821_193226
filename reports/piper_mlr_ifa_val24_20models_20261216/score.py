"""Read only validation outputs. Keep raw arrays in the original private directory."""
from pathlib import Path
import json
import hashlib
import sys
import numpy as np
from timing import gripper, timings


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def nll64(batch, y, mask):
    # Independent float64 evaluation of the masked Gaussian-mixture density.
    m, s, w = (batch[k].astype(float) for k in ['mu','sigma','logits'])
    assert np.all(s>0)
    p = -.5*((y[:,None,:]-m)/s)**2 - np.log(s) - .5*np.log(2*np.pi)
    arm = p[:,:,:6].sum(2)
    all_terms = arm + np.where(mask[:,None],p[:,:,6],0.)
    norm = np.logaddexp.reduce(w,axis=1)
    total = norm - np.logaddexp.reduce(w+all_terms,axis=1)
    arm_nll = norm - np.logaddexp.reduce(w+arm,axis=1)
    return total, arm_nll


def episode(e, x, err, aux, nll, nllarm, ctrl, ref):
    q,a,mask,rows,ns = [ref[k][x] for k in ('q','a','mask','row','ns')]
    times = gripper(q[:,6],a[:,6],ctrl[x,6],mask,rows,ns)
    assert len(ns)==e['count'] and np.all(np.diff(ns)>0)
    return dict(task=e['task'], time=e['episode'][9:15], n=len(ns),
                nll_sum=float(nll[x].sum()) if nll is not None else None,
                arm_nll_sum=float(nllarm[x].sum()) if nllarm is not None else None,
                axis_abs_sum=np.abs(err[x]).sum(0).tolist(), axis_sq_sum=(err[x]**2).sum(0).tolist(),
                expectation_abs_sum=float(np.abs(aux[x]).sum()),
                grip_mm_abs_sum=float(np.abs(ctrl[x,6][mask]-a[mask,6]).sum()),
                **times)


def scores(records, **extra):
    n=sum(e['n'] for e in records)
    def avg(k):
        return sum(e[k] for e in records)/n if records[0][k] is not None else None
    axes = np.sum([e['axis_abs_sum'] for e in records],axis=0)/n
    mse = np.sum([e['axis_sq_sum'] for e in records],axis=0)/n
    valid = sum(e['valid'] for e in records)
    events = [x for e in records for x in e['events']]
    extra_switch = sum(len(e['extra']) for e in records)
    def good(e):
        return e['initial_match'] and not e['extra'] and all(
            x['delta_ms'] is not None and abs(x['delta_ms'])<=100 for x in e['events'])
    return dict(n=n,episodes=len(records),
                mean_marginal_sd_deg=avg('sd_deg_sum')/6 if 'sd_deg_sum' in records[0] else None,
                joint_coverage90_pct=100*sum(r['inside90']for r in records)/(6*n) if 'inside90' in records[0] else None,nll=avg('nll_sum'),arm_nll=avg('arm_nll_sum'),
                mae=float(np.mean(axes)),rmse=float(np.sqrt(mse.mean())),axes=axes.tolist(),
                expectation_mae=avg('expectation_abs_sum')/6,valid=valid,
                grip_mae=sum(e['grip_mm_abs_sum'] for e in records)/valid,
                state_accuracy=100*(1-sum(e['incorrect'] for e in records)/valid),
                close=timings([x for x in events if x['direction']=='close']),
                open=timings([x for x in events if x['direction']=='open']),
                total=timings(events),excess=extra_switch,
                extra_close=sum(x['direction']=='close' for e in records for x in e['extra']),
                extra_open=sum(x['direction']=='open' for e in records for x in e['extra']),
                all_within_100_and_no_extra=sum(good(e) for e in records),**extra)


def analyze(directory,partial=False):
    read=lambda name:json.loads((directory/name).read_bytes())
    meta=read('inventory.json')
    assert digest(directory/'reference.npz')==meta['reference_sha256']
    ref=dict(np.load(directory/'reference.npz',allow_pickle=False))
    state=ref['q'].astype(float)
    target=ref['a'].astype(float)
    units=ref['units'].astype(float)
    mask=ref['mask']
    y=(ref['a']-ref['q'])/ref['units']
    y[~mask,6]=0
    assert y.shape==(4392,7) and int(mask.sum())==4293
    info=meta['episodes']
    assert len(info)==24
    names=['B1','I1','B3']
    splits={name:[e['id'] for e in info if e['task']==name] for name in names}
    assert all(len(ids)==8 for ids in splits.values())
    splits['all']=list(range(24))
    scores_by_epoch={}
    per_ep={}
    nll_recheck={}
    epochs=[4,7,10,13,16,19,22,28,31,40,49,52,58,61,70,79,85,91,97,100]
    if not partial:
        done=read('completed.json')
        assert done['epochs']==epochs and done['windows']==4392
        assert len(done['prediction_files'])==20
        assert all(digest(directory/k)==v for k,v in done['prediction_files'].items())
    for e in [0]+epochs:
        if e==0:
            ctrl=backup=state
            loss=armloss=None
        else:
            path=directory/f'val_{e:03d}.npz'
            if partial and not path.exists():
                continue
            raw=dict(np.load(path,allow_pickle=False))
            assert np.array_equal(raw['mask'],mask) and np.array_equal(y,raw['target'])
            loss=raw['nll'].astype(float)
            check,armloss=nll64(raw,y.astype(float),mask)
            assert np.allclose(loss,check,atol=2e-4,rtol=3e-5)
            nll_recheck[e]=float(np.max(np.abs(loss-check)))
            cov=coverage64(raw,y.astype(float))
            prob=np.exp(raw['logits'].astype(float))
            prob/=prob.sum(1,keepdims=True)
            means=raw['mu'][:,:,:6].astype(float)
            variance=raw['sigma'][:,:,:6].astype(float)**2
            avg=(means*prob[:,:,None]).sum(1)
            spread=np.sqrt(((variance+(means-avg[:,None,:])**2)*prob[:,:,None]).sum(1))
            spread=np.rad2deg(spread*units[:6])
            assert np.allclose(avg,raw['expectation'][:,:6],atol=1e-6)
            point=raw['mu'][np.arange(len(state)),raw['logits'].argmax(1)]
            assert np.array_equal(point,raw['point'])
            ctrl=state+units*point
            backup=state+units*raw['expectation']
        err=np.rad2deg(ctrl[:,:6]-target[:,:6])
        other=np.rad2deg(backup[:,:6]-target[:,:6])
        rec=[episode(a,ref['ep']==a['id'],err,other,loss,armloss,ctrl,ref) for a in info]
        if e:
            for j,item in enumerate(rec):
                item['inside90']=int(cov[ref['ep']==j].sum())
                item['sd_deg_sum']=float(spread[ref['ep']==j].sum())
        assert sum(len(r['events']) for r in rec)==47
        per_ep[str(e)]=rec
        scores_by_epoch[str(e)]={}
        for group,ids in splits.items():
            relevant=np.isin(ref['ep'],ids)
            tail={}
            if e:
                z=loss[relevant]
                tail['nll_median']=float(np.median(z))
                tail['nll_p99']=float(np.percentile(z,99))
                tail['nll_max']=float(z.max())
                tail['nll_trim_top1']=float(np.sort(z)[:-int(np.ceil(.01*len(z)))].mean())
            scores_by_epoch[str(e)][group]=scores([rec[i]for i in ids],**tail)
    return scores_by_epoch,per_ep,nll_recheck


def coverage64(raw, y):
    # The marginal mixture CDF at each held-out joint target. No Gaussian approximation.
    from math import erf, sqrt
    m,s,w = (raw[k].astype(float) for k in ['mu','sigma','logits'])
    weights = np.exp(w-np.logaddexp.reduce(w,axis=1,keepdims=True))
    z = ((y[:,None,:6]-m[:,:,:6])/s[:,:,:6]) / sqrt(2.)
    erf64 = np.fromiter(map(erf,z.ravel()),float,count=z.size).reshape(z.shape)
    cdf = ((1.+erf64)*.5*weights[:,:,None]).sum(axis=1)
    return ((cdf >= .05) & (cdf <= .95)).sum(axis=1)


def main():
    directory=Path(sys.argv[1]).resolve()
    results,episodes,checks=analyze(directory)
    for key,rows in episodes.items():
        if key=='0':
            continue
        assert checks[int(key)] < .01
    output=dict(metrics=results,episode_scores=episodes,fp64_max_error=checks)
    (directory/'scores.json').write_text(json.dumps(output,ensure_ascii=False,allow_nan=False,
                                          separators=(',',':'))+'\n')
    print(json.dumps(dict(scored=list(results),recheck=checks)))


if __name__=='__main__':
    main()
