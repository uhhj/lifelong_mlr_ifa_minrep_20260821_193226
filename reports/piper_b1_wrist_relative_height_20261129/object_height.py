"""Estimate object-relative grasp height from the frozen overhead registration and successful contacts."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch

from relative_height import HERE,PRIVATE,HEIGHT,WRIST,get_context,tool_arrays,first,classify,read,sha,write,labels


def training_point(ip,m,rec,c):
    ok,q,cmd,t,_,pose=tool_arrays(rec,ip,m)
    if c is None:
        _,ref=labels(cmd,t)
        c=ref["close"]
    if c is None or c<2:
        return None
    confirmed=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(ok&(q[:,6]<=49),3).all(1))
    near=confirmed[(confirmed>=c)&(confirmed<=c+45)]
    if not len(near) or not ok[c-2:c+1].all():
        return None
    j=int(near[0])
    return [*pose[j],float(pose[c-2:c+1,2].max())]


def estimate(points, query):
    # The same wooden block sits on the table. Nearby successful grasp sites
    # have the strongest evidence for its required tool-centre height.
    delta=np.linalg.norm(points[:,:2]-query,axis=1)
    weights=np.exp(-.5*(delta/35.)**2)
    assert weights.sum()>1e-8
    z=float(np.average(points[:,2],weights=weights))
    for _ in range(5):
        robust=np.minimum(1.,4./np.maximum(abs(points[:,2]-z),1e-8))
        z=float(np.average(points[:,2],weights=weights*robust))
    return z,float(delta.min())


def fit_surface(samples):
    a=np.array(list(samples.values()))
    rel=np.array([estimate(a[np.arange(len(a))!=i],p[:2])[0] for i,p in enumerate(a)])
    err=abs(a[:,2]-rel)
    # One maximum over the expert's three close-onset samples per trajectory.
    guard=float(np.percentile(a[:,3]-rel,90))
    return dict(n=len(a),width_mm=35.,onset_bound_mm=guard,quantile=90,
                loo_abs_median_mm=float(np.median(err)),loo_abs_p90_mm=float(np.percentile(err,90)),
                onset_margin_median_mm=float(np.median(a[:,3]-rel)))


@torch.inference_mode()
def run():
    ip,m,prior=get_context()
    from basis import rows
    from b1_placement import B1Placement
    spec=read(HEIGHT/"calibration.json")
    source=read(ip.root/"selection.json")
    recent=read(PRIVATE/"training.json")["labels"]
    older_path=ip.edge/"view_geometry.json"
    newer_path=ip.work/"offline_diagnostics/b1_vision_contrasts_20261124/final.json"
    maps=dict(archive=np.array(read(older_path)["archive_matrix"]),regression=np.array(read(newer_path)["geometry"]["table_map"]))
    archived_uv=read(ip.work/"offline_diagnostics/b1_gate_frame_review_20261129/frame_close_private.json")
    recs=[(e,r,None) for e,r in rows("train")]
    new=[]
    for e in source["ranking"]:
        k=e["id"]
        if k in recent and recent[k]["close"] is not None:
            f=ip.work/"batches/B1_20261123"/e["source"]
            assert sha(f/"alignment.jsonl")==e["alignment_sha256"]
            new.append((k,ip.rp.load_record(f,e["first"]),recent[k]["close"]))
    groups={}
    receipts={}
    samples={}
    for g,entries in (("archive",recs),("regression",new)):
        assert not {ep for ep,_,_ in entries}.intersection(prior["cases"][g])
        known={e:training_point(ip,m,r,c) for e,r,c in entries}
        samples[g]={e:v for e,v in known.items() if v is not None}
        receipts[g]=fit_surface(samples[g])
    write("surface_training_private.json",samples)
    write("surface_fit.json",dict(groups=receipts,model_inputs_sha=sha(HERE/"surface_training_private.json"),
        overhead_maps={"archive":sha(older_path),"regression":sha(newer_path)},frame_origin=sha(WRIST/"outcomes.json")))
    raw=read(WRIST/"frame_private.json")
    extended={}
    for g in ("archive","regression"):
        points=np.array(list(samples[g].values()))
        case={}
        extended[g]={}
        f=spec["fit_counts"][g]
        band=(f["min_mm"],f["max_mm"])
        for e,rec in ip.subjects(g):
            good,stamps,_,_,pose,_,contact,_=ip.recorded(rec,m)
            book={}
            if g=="archive":
                book={r["frame"]:r["wood_uv"] for r in archived_uv[e]}
            heatmap={}
            def xy(i):
                if i not in book:
                    for j in range(i-7,i+1):
                        if j not in heatmap:
                            heatmap[j]=m.heatmap(ip.rp.imaging(rec,j,"overhead"))
                    u=m.aligner.det.positions(torch.stack([heatmap[j] for j in range(i-7,i+1)]).mean(0))[0]
                    book[i]=u.detach().cpu().numpy().tolist()
                pixel=book[i]
                assert pixel is not None
                return np.r_[pixel,1.]@maps[g]
            sequence=[]
            limit=receipts[g]["onset_bound_mm"]
            for r in raw[g][e]:
                i=r["frame"]
                assert r["stamp"]==stamps[i] and good[i]
                value=None
                okay=False
                nearest=None
                if r["supplement"]:
                    x=xy(i)
                    assert np.linalg.norm(x-pose[i,:2])<=20.0001
                    z,nearest=estimate(points,x)
                    value=float(pose[i,2]-z)
                    okay=bool(value<=limit)
                sequence.append(dict(**r,relative_mm=value,relative_ok=okay,closest_cal_xy_mm=nearest,
                    expert_relative_mm=float(pose[i,2]-pose[contact,2])))
            extended[g][e]=sequence
            t=prior["cases"][g][e]["anchor"]
            a=first(B1Placement,sequence,pose,band,False)
            b=first(B1Placement,sequence,pose,band,True)
            assert a==prior["cases"][g][e]["new_frame"] and (b is None or a is not None and b>=a)
            def out(i):
                if i is None:return None
                r=next(s for s in sequence if s["frame"]==i)
                return dict(frame=i,offset=i-t,relative_mm=r["relative_mm"],
                    expert_relative_mm=r["expert_relative_mm"],near=r["near"])
            case[e]=dict(anchor=t,old=out(a),new=out(b),old_class=classify(a,t),new_class=classify(b,t))
        groups[g]=case
    assert all(sha(ip.live/f)==v for f,v in prior["identity"]["guard"].items())
    changes={g:dict(Counter(r["old_class"]+"->"+r["new_class"] for r in case.values())) for g,case in groups.items()}
    write("surface_outcomes.json",dict(groups=groups,changes=changes,surface_fit_sha=sha(HERE/"surface_fit.json"),
          absolute_height_sha=sha(HEIGHT/"calibration.json"),policy_identity=prior["identity"]))
    write("surface_frames_private.json",extended)
    print("OBJECT_HEIGHT_DONE",receipts,changes,flush=True)


if __name__=="__main__":
    run()
